"""Minimize and cross-check operator-collected native Windows XDNA receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "Agonist" / "xdna_loop"
sys.path.insert(0, str(SOURCE))
import bringup
import windows_qualify as win
from hrx_qualify import cases

SCHEMA = "datagoblin.goose.xdna.v1"
MAX_BYTES = 32768
MAX_INPUT = 256 * 1024
PIN = "3a79d0bbb181258b3d8951744f68ce875df6a503"
COMPILER = "133e9945e4156323d15786dd902efd30ca09d311"


def read_json(path):
    with Path(path).open("rb") as f:
        data = f.read(MAX_INPUT + 1)
    if len(data) > MAX_INPUT:
        raise ValueError("input receipt too large")
    obj = json.loads(data)
    if not isinstance(obj, dict):
        raise ValueError("expected JSON object")
    return obj


def digest(data):
    return hashlib.sha256(data).hexdigest()


def classify(record):
    status = record.get("status")
    requested = record.get("device_execution_requested")
    if type(requested) is not bool:
        raise ValueError("explicit device execution boolean required")
    if status == "failed":
        return "failed"
    if status == "started":
        return "incomplete"
    if status != "passed":
        raise ValueError("unknown receipt status")
    rows = record.get("cases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("passed receipt requires cases")
    backend = "libhrx_requested" if requested else "offline_packet_check"
    for row in rows:
        result = row.get("result", {})
        if result.get("status") != "passed" or result.get("backend") != backend:
            raise ValueError("backend/status disagreement")
        if requested:
            timing = result.get("dispatch_wait_ns")
            if (result.get("repeats") != 1 or not isinstance(timing, list)
                or len(timing) != 1 or type(timing[0]) is not int or timing[0] <= 0):
                raise ValueError("invalid native timing/repeat count")
        elif "dispatch_wait_ns" in result or "repeats" in result:
            raise ValueError("offline result cannot carry dispatch timing")
    if requested:
        host = record.get("host")
        if not isinstance(host, dict) or record.get("device") != win.gate(host):
            raise ValueError("device gate evidence mismatch")
    return "native_reported_parity" if requested else "offline_packet_pass"


def verify_package(root):
    root = Path(root).resolve()
    manifest = read_json(root / "package.json")
    expected = {"compiled_source_commit": COMPILER, "compiler_run": 46348903972,
                "compiler_artifact": 15345875764, "release_sha256": win.RELEASE_SHA}
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("package provenance mismatch")
    for name in {"bringup.py", "hrx_qualify.py", "windows_qualify.py",
                 *(n for names in bringup.DESIGNS.values() for n in names)}:
        if bringup.sha(root / name) != bringup.sha(SOURCE / name):
            raise ValueError("package source mismatch: " + name)
    if bringup.sha(root / "hrx-release.zip") != win.RELEASE_SHA:
        raise ValueError("pinned HRX release mismatch")
    if bringup.sha(root / "hrx-native.exe") != manifest.get("runner_sha256"):
        raise ValueError("runner mismatch")
    return manifest


def checked_record(path, package, manifest):
    path = Path(path).resolve()
    r = read_json(path)
    design, target = r.get("design"), r.get("target")
    if design not in bringup.DESIGNS or target not in win.TARGETS:
        raise ValueError("unsupported design or target")
    kind = classify(r)
    clean = {"design": design, "target": target, "classification": kind,
             "native_receipt_sha256": bringup.sha(path),
             "device_execution_requested": r["device_execution_requested"],
             "cases": []}
    if kind in {"failed", "incomplete"}:
        clean["note"] = "No qualification promotion; inspect original local logs."
        return clean
    folder = package / "bundles" / f"{target}-{design}"
    artifacts = bringup.verify_bundle(folder, design, target, win.TOOLCHAIN)
    bringup.verify_runtime_abi(folder, False)
    if artifacts != manifest["bundles"][f"{target}-{design}"] or artifacts != r.get("artifacts"):
        raise ValueError("receipt artifact mismatch")
    if (r.get("runner_sha256") != manifest["runner_sha256"]
        or r.get("runtime_archive_sha256") != win.RELEASE_SHA):
        raise ValueError("receipt runtime mismatch")
    expected_cases = {label: (w, p, e) for label, w, p, e in cases(design)}
    labels = [row.get("label") for row in r["cases"]]
    smoke = "3-1" if design == "tile64" else "3"
    if labels != [smoke] and (len(labels) != len(expected_cases) or set(labels) != set(expected_cases)):
        raise ValueError("unexpected or incomplete fixture set")
    clean["artifacts"] = artifacts
    for row in r["cases"]:
        label = row["label"]
        w, p, e = expected_cases[label]
        local = path.parent / label
        fixture = {"weights.bin": struct.pack(f"<{len(w)}b", *w),
                   "input.bin": struct.pack(f"<{len(p)}i", *p),
                   "expected.bin": struct.pack(f"<{len(e)}i", *e)}
        hashes = {}
        for name, data in fixture.items():
            if (local / name).stat().st_size != len(data) or bringup.sha(local / name) != digest(data):
                raise ValueError("CPU oracle fixture mismatch: " + name)
            hashes[name] = digest(data)
        native = read_json(local / "stdout.txt")
        if native != row["result"]:
            raise ValueError("native stdout receipt mismatch")
        clean["cases"].append({"label": label, "fixture_sha256": hashes,
                               "native_stdout_sha256": bringup.sha(local / "stdout.txt"),
                               "dispatch_wait_ns": native.get("dispatch_wait_ns")})
    if kind == "native_reported_parity":
        d = r["device"]
        clean["device"] = {k: d[k] for k in ("vendor", "device", "status", "driver_version")}
        clean["partition_columns"] = "unverified"
    return clean


def capture(package, paths):
    if not 1 <= len(paths) <= 4:
        raise ValueError("provide 1–4 operator receipt paths")
    package = Path(package).resolve()
    m = verify_package(package)
    records = [checked_record(p, package, m) for p in paths]
    if len({r["native_receipt_sha256"] for r in records}) != len(records):
        raise ValueError("duplicate receipt")
    return {"schema": SCHEMA, "scope": "synthetic_kernel_qualification",
            "package": {"backend_source_commit": PIN, "compiler_source_commit": COMPILER,
                        "compiler_run": m["compiler_run"], "compiler_artifact": m["compiler_artifact"],
                        "runner_sha256": m["runner_sha256"], "release_sha256": win.RELEASE_SHA},
            "records": records,
            "limitations": ["Local unsigned receipts are cross-checked, not independent attestation.",
                            "Offline packet checks do not dispatch on hardware.",
                            "Native reported parity means runner reported full output packet matched CPU oracle.",
                            "Dispatch-wait timing includes synchronize, excludes setup and output invalidate.",
                            "No Baby Goblin checkpoint, token throughput or NPU utilization claim."]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", required=True, type=Path)
    p.add_argument("--receipt", required=True, action="append", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    payload = (json.dumps(capture(a.package, a.receipt), sort_keys=True,
                          separators=(",", ":"), allow_nan=False) + "\n").encode()
    if len(payload) > MAX_BYTES:
        raise ValueError("evidence too large")
    with a.out.open("xb") as f:
        f.write(payload)
    print(json.dumps({"status": "written", "sha256": digest(payload)}))


if __name__ == "__main__":
    main()
