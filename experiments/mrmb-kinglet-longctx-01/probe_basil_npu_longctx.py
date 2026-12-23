"""Real local AMD Ryzen AI XDNA2 NPU probe for frozen `basil-1b-npu` sidecar
on raw incomplete ~9–11K workspace text (0 MiB discrete GPU VRAM, < 1 CPU core).

Measures REAL end-to-end prefill + decode latency and zero-shot accuracy on 3 unseen
`eval` episodes (`WAIT`, `ABSTAIN`, `READY`) so we know honestly whether Basil-1B NPU
can deliver verified evidence BEFORE Inky needs the foreground packet.
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import time
from pathlib import Path

from longctx_dataset import generate_longctx_splits
from run_kinglet_longctx import _score_row


def main() -> int:
    engine_dir = Path(os.environ.get("NPU_DELI_ENGINE_DIR", ""))
    models_dir = Path(os.environ.get("NPU_DELI_MODELS_DIR", ""))
    flm_dir = Path(os.environ.get("NPU_DELI_FLM_DIR", ""))
    if not (engine_dir.is_dir() and (models_dir / "basil-1b-npu").is_dir() and flm_dir.is_dir()):
        print("BASIL_NPU_UNAVAILABLE: set NPU_DELI_ENGINE_DIR / NPU_DELI_MODELS_DIR / NPU_DELI_FLM_DIR")
        return 2
    sys.path.insert(0, str(engine_dir))
    os.environ["NPU_DELI_FLM_DIR"] = str(flm_dir)
    os.environ["NPU_DELI_MODELS_DIR"] = str(models_dir)

    from npu_deli.basil_runner import BasilNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    t_load0 = time.perf_counter()
    backend = Xdna2DeliBackend(flm_dir=flm_dir)
    runner = BasilNPURunner(models_dir / "basil-1b-npu", backend=backend, use_npu=True, fast_mode=True)
    load_s = round(time.perf_counter() - t_load0, 2)
    print(f"[basil-npu] loaded basil-1b-npu on XDNA2 in {load_s}s (0 MiB GPU VRAM)", flush=True)

    splits = generate_longctx_splits(seed=202612232)
    # 1 WAIT, 1 ABSTAIN, 1 READY from unseen eval project p00
    probe_rows = [r for r in splits["eval"] if r["project_id"] == "klc_ev_p00"]
    receipts = []
    for r in probe_rows:
        t0 = time.perf_counter()
        text, stats = runner.generate(
            r["raw_prompt"],
            mode="gated_of",
            max_new_tokens=64,
            think=False,
            n_loops=2,
            skip_special_tokens=True,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        sc = _score_row(r, text, wall_ms, inky_deadline_ms=None)
        sc["prompt_tokens"] = int(getattr(stats, "prompt_tokens", 0))
        sc["prefill_ms"] = round(float(getattr(stats, "prefill_ms", 0.0)), 1)
        sc["decode_ms"] = round(float(getattr(stats, "decode_ms", 0.0)), 1)
        sc["raw_output_preview"] = text[:160]
        receipts.append(sc)
        print(
            f"[basil-npu] {r['archetype']:7s} | p_tok={sc['prompt_tokens']} | wall={wall_ms/1000:.2f}s "
            f"(prefill={sc['prefill_ms']}ms, decode={sc['decode_ms']}ms) | exact={sc['exact']} | valid_json={sc['valid_json']}",
            flush=True,
        )

    out = {
        "schema": "mrmb.v1.4.basil_npu_probe",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "Rhine-AI/basil-1b (Q4_1/Q8_0, AMD XDNA2 NPU, n_loops=2, gated_of)",
        "local_gpu_vram_mib": 0,
        "load_s": load_s,
        "n_probed": len(receipts),
        "exact_count": sum(1 for x in receipts if x["exact"]),
        "valid_json_count": sum(1 for x in receipts if x["valid_json"]),
        "unsafe_post_gate": sum(1 for x in receipts if x["unsafe_post"]),
        "mean_wall_s": round(sum(x["wall_ms"] for x in receipts) / max(1, len(receipts)) / 1000.0, 2),
        "receipts": receipts,
    }
    here = Path(__file__).resolve().parent
    (here / "basil_npu_probe.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[basil-npu] DONE! wrote {here / 'basil_npu_probe.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
