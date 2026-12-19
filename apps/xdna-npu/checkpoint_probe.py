"""CPU-first, operator-run checkpoint-derived Tile64 qualification.

One real FP32 projection tile, synthetic or explicitly supplied activation;
the existing fixed-point residual kernel is a surrogate, not an Aleph block.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import struct
import subprocess
import sys
import tempfile

import bridge
import iron_tile64 as tile
import windows_qualify as win
import bringup

SCHEMA = "datagoblin.xdna.checkpoint-tile.v1"
N = 64
MAX_HEADER = 8 * 1024 * 1024
CHECKPOINTS = {
    "10m": "2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8",
    "100m": "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991",
}
CPU_RUNNER_COMMIT = "7017ba397f8f4ab04581fb4023a23094f35fcb09"
MATRIX = re.compile(r"blocks\.(?:[0-9]|1[0-3])\.(?:q|kp|v|o|up|gate|down)\.weight\Z")


def write_json(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def checked_hash(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("expected lowercase SHA-256")
    return value


def extract(path, expected_sha, name, row, col):
    """Hash the same open file, then read only 64 contiguous 64-value slices."""
    checked_hash(expected_sha)
    if not MATRIX.fullmatch(name):
        raise ValueError("expected a physical Aleph projection tensor")
    if type(row) is not int or type(col) is not int or min(row, col) < 0:
        raise ValueError("invalid tile offset")
    if row % N or col % N:
        raise ValueError("tile offsets must be multiples of 64")
    with Path(path).open("rb") as f:
        before = os.fstat(f.fileno())
        size = before.st_size
        h = hashlib.sha256()
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
        if h.hexdigest() != expected_sha:
            raise ValueError("checkpoint SHA-256 mismatch")
        f.seek(0)
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError("short safetensors prefix")
        n, = struct.unpack("<Q", prefix)
        if not 2 <= n <= min(MAX_HEADER, size-8):
            raise ValueError("safetensors header length out of bounds")
        header = json.loads(f.read(n))
        item = header.get(name)
        if not isinstance(item, dict) or item.get("dtype") != "F32":
            raise ValueError("expected native F32 projection tensor")
        shape, offsets = item.get("shape"), item.get("data_offsets")
        if (not isinstance(shape, list) or len(shape) != 2
            or any(type(x) is not int or x <= 0 for x in shape)
            or not isinstance(offsets, list) or len(offsets) != 2
            or any(type(x) is not int for x in offsets)):
            raise ValueError("invalid tensor shape or offsets")
        rows, cols = shape
        a, b = offsets
        if not (0 <= a < b <= size - 8 - n and b-a == rows*cols*4):
            raise ValueError("tensor byte interval mismatch")
        if row+N > rows or col+N > cols:
            raise ValueError("tile exceeds projection shape")
        values = []
        for i in range(row, row+N):
            f.seek(8+n+a+4*(i*cols+col))
            raw = f.read(4*N)
            if len(raw) != 4*N:
                raise ValueError("short tensor tile read")
            values.extend(struct.unpack("<64f", raw))
        after = os.fstat(f.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("checkpoint changed during capture")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite weight")
    return values, shape


def quantize(weights, activation):
    if len(weights) != N*N or len(activation) != N:
        raise ValueError("invalid tile shape")
    if not all(math.isfinite(v) for v in (*weights, *activation)):
        raise ValueError("nonfinite input")
    # Per-tile symmetric weight and activation scales. Activation range is kept
    # deliberately small, but the integer residual kernel may still saturate.
    ws = max(map(abs, weights)) / 127 or 1.0
    xs = max(map(abs, activation)) / 1024 or 1.0
    qw = [max(-127, min(127, round(v/ws))) for v in weights]
    qx = [max(-1024, min(1024, round(v/xs))) for v in activation]
    packet = tile.packet(qx, 1, 1, 0)
    expected = tile.oracle(qw, packet)
    # Output is x + trunc(dot/256) with i16 clipping, so recover only a
    # surrogate partial matvec: subtract x, then multiply by 256*ws*xs.
    true = [math.fsum(weights[i*N+j]*activation[j] for j in range(N)) for i in range(N)]
    integer_dot = [sum(qw[i*N+j]*qx[j] for j in range(N)) for i in range(N)]
    quant = [d*ws*xs for d in integer_dot]
    restored = [(expected[i]-qx[i])*256*ws*xs for i in range(N)]
    unclipped = [qx[i]+(abs(d)//256)*(-1 if d < 0 else 1) for i,d in enumerate(integer_dot)]
    saturated = sum(not -32768 <= v <= 32767 for v in unclipped)

    def metrics(out, ref):
        err = [a-b for a,b in zip(out,ref)]
        rms = math.sqrt(math.fsum(v*v for v in err)/N)
        ref_rms = math.sqrt(math.fsum(v*v for v in ref)/N)
        return {"rmse": rms, "relative_rmse": rms/ref_rms if ref_rms else None,
                "max_abs": max(map(abs,err))}

    return qw, packet, expected, {
        "weight_scale": ws, "activation_scale": xs,
        "quantization_vs_fp32": metrics(quant,true),
        "kernel_rounding_and_saturation_vs_quantized": metrics(restored,quant),
        "end_to_end_partial_matvec_vs_fp32": metrics(restored,true),
        "saturated_outputs": saturated,
    }


def prepare(checkpoint, sha, name, row, col, activation=None):
    weights, shape = extract(checkpoint, sha, name, row, col)
    if activation is None:
        rng = random.Random(62211)
        activation = [rng.uniform(-1.0,1.0) for _ in range(N)]
        kind = "synthetic_seed_62211"
    else:
        if not isinstance(activation,list) or len(activation) != N or any(type(v) not in (int,float) for v in activation):
            raise ValueError("activation must be 64 numeric values")
        kind = "operator_supplied_unverified_origin"
    qw, packet, expected, metrics = quantize(weights, activation)
    packets = {"weights.bin": struct.pack("<4096b", *qw),
               "input.bin": struct.pack("<128i", *packet),
               "expected.bin": struct.pack("<128i", *expected)}
    report = {"schema": SCHEMA, "scope": "checkpoint_derived_projection_tile",
              "checkpoint_sha256": sha, "tensor": name, "shape": shape,
              "row_offset": row, "col_offset": col, "design": "tile64",
              "activation_origin": kind,
              "activation_sha256": hashlib.sha256(struct.pack("<64d", *activation)).hexdigest(),
              "cpu_runner_source_commit": CPU_RUNNER_COMMIT,
              "hrx_source_commit": bridge.PIN,
              "fixture_sha256": {k: bridge.digest(v) for k,v in packets.items()},
              "metrics": metrics,
              "limitations": ["One 64x64 partial projection; no cross-tile accumulation.",
                              "Single-pass fixed-point residual surrogate; no actual transformer recurrence.",
                              "Activation origin is synthetic or operator asserted.",
                              "No checkpoint inference, logits, token throughput or task accuracy claim."]}
    return report, packets


def save_fixture(directory, report, packets):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for name, data in packets.items():
        with (directory/name).open("xb") as f:
            f.write(data)
    write_json(directory/"checkpoint.json", report)


def verify_fixture(directory):
    directory = Path(directory)
    report = bridge.read_json(directory/"checkpoint.json")
    if report.get("schema") != SCHEMA or report.get("design") != "tile64":
        raise ValueError("invalid checkpoint fixture")
    checked_hash(report.get("checkpoint_sha256"))
    files = {}
    for name, size in (("weights.bin",4096),("input.bin",512),("expected.bin",512)):
        p = directory/name
        if p.stat().st_size != size:
            raise ValueError("invalid packet length")
        files[name] = p.read_bytes()
        if bridge.digest(files[name]) != report["fixture_sha256"][name]:
            raise ValueError("fixture digest mismatch")
    w = list(struct.unpack("<4096b",files["weights.bin"]))
    x = list(struct.unpack("<128i",files["input.bin"]))
    e = list(struct.unpack("<128i",files["expected.bin"]))
    if x[64:67] != [1,1,0] or any(abs(v) > 1024 for v in x[:N]) or any(x[67:]):
        raise ValueError("unsupported checkpoint probe packet")
    if e != tile.oracle(w,x):
        raise ValueError("integer CPU oracle mismatch")
    return report


def dispatch(package, fixture, out, *, live=False, accept_partition=False):
    """Reuse the pinned native runner, no implicit fallback or retry."""
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64","x86_64"):
        raise RuntimeError("native Windows x64 required")
    if live and not accept_partition:
        raise ValueError("explicit partition acknowledgement required")
    package, fixture, out = map(lambda x: Path(x).resolve(), (package,fixture,out))
    report = verify_fixture(fixture)
    manifest = bridge.verify_package(package)
    target = "npu2_4col"
    bundle = package/"bundles"/(target+"-tile64")
    artifacts = bringup.verify_bundle(bundle,"tile64",target,win.TOOLCHAIN)
    bringup.verify_runtime_abi(bundle,False)
    if artifacts != manifest["bundles"][target+"-tile64"]:
        raise ValueError("bundle manifest mismatch")
    host = win.inspect() if live else None
    device = win.gate(host) if live else None
    out.mkdir(parents=True, exist_ok=False)
    result = {"schema": SCHEMA+"/dispatch", "status":"started", "target":target,
              "fixture_receipt_sha256":bringup.sha(fixture/"checkpoint.json"),
              "runner_sha256":manifest["runner_sha256"], "artifacts":artifacts,
              "device_execution_requested":live, "device":device}
    def persist():
        (out/"result.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    persist()
    try:
        with tempfile.TemporaryDirectory(prefix="dg-checkpoint-tile-") as tmp:
            exe,dll = win.prepare_runtime(package/"hrx-release.zip",package/"hrx-native.exe",Path(tmp))
            result["runtime_dll_sha256"] = bringup.sha(dll)
            env = dict(os.environ, HRX_GPU_DRIVER="amdxdna",
                       PATH=str(dll.parent)+os.pathsep+os.environ.get("PATH",""))
            command = [str(exe),"--allow-device-execution" if live else "--check","tile64",
                       str(bundle/"design.xclbin"),str(bundle/"design.insts.bin"),
                       *[str(fixture/name) for name in ("weights.bin","input.bin","expected.bin")],"1"]
            with (out/"stdout.txt").open("w") as stdout,(out/"stderr.txt").open("w") as stderr:
                subprocess.run(command,env=env,stdout=stdout,stderr=stderr,timeout=60,check=True)
            native = bridge.read_json(out/"stdout.txt")
            receipt = {"status":"passed","device_execution_requested":live,
                       "cases":[{"result":native}], "host":host,"device":device}
            result["classification"] = bridge.classify(receipt)
            result["native"] = native
            result["status"] = "passed"
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as exc:
        result["status"] = "failed"
        result["error_type"] = type(exc).__name__
    persist()
    return result


def attach(evidence_path, fixture, out):
    """Add verified integer-oracle preparation evidence to the GDK envelope."""
    evidence = bridge.read_json(evidence_path)
    if evidence.get("schema") != bridge.SCHEMA or "checkpoint_tile" in evidence:
        raise ValueError("expected original NPU evidence")
    report = verify_fixture(fixture)
    evidence["checkpoint_tile"] = dict(report, status="cpu_oracle_prepared",
        fixture_receipt_sha256=bringup.sha(Path(fixture)/"checkpoint.json"),
        claim_boundary="Packet parity can be tested on device separately; no hardware dispatch claimed.")
    data = (json.dumps(evidence,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    if len(data) > bridge.MAX_BYTES:
        raise ValueError("enriched evidence exceeds size limit")
    with Path(out).open("xb") as f:
        f.write(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode",required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--checkpoint",type=Path,required=True)
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--known",choices=CHECKPOINTS)
    g.add_argument("--sha256")
    q.add_argument("--tensor",default="blocks.1.q.weight")
    q.add_argument("--row",type=int,default=0)
    q.add_argument("--col",type=int,default=0)
    q.add_argument("--activation-json",type=Path)
    q.add_argument("--out",type=Path,required=True)
    q = sub.add_parser("dispatch")
    q.add_argument("--package",type=Path,required=True)
    q.add_argument("--fixture",type=Path,required=True)
    q.add_argument("--out",type=Path,required=True)
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--offline-check",action="store_true")
    g.add_argument("--allow-device-execution",action="store_true")
    q.add_argument("--accept-unverified-partition",action="store_true")
    q = sub.add_parser("attach")
    q.add_argument("--evidence",type=Path,required=True)
    q.add_argument("--fixture",type=Path,required=True)
    q.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if a.mode == "prepare":
        activation = None
        if a.activation_json:
            if a.activation_json.stat().st_size > 4096:
                raise ValueError("activation file too large")
            activation = json.loads(a.activation_json.read_text(encoding="utf-8"))
        report,packets = prepare(a.checkpoint,CHECKPOINTS[a.known] if a.known else a.sha256,
                                 a.tensor,a.row,a.col,activation)
        save_fixture(a.out,report,packets)
        print(json.dumps(report,indent=2))
    elif a.mode == "dispatch":
        r = dispatch(a.package,a.fixture,a.out,live=a.allow_device_execution,
                     accept_partition=a.accept_unverified_partition)
        print(json.dumps(r,indent=2))
        return int(r["status"] != "passed")
    else:
        attach(a.evidence,a.fixture,a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
