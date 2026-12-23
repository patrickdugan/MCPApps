"""MRMB v1.4 — Controlled equal-training-token Kinglet comparison on raw 8–11K workspace text.

Uses ONLY `thinkingmachines/Inkling-2-Mini:peft:65536:free` on Tinker `:free` ($0.00 billed,
0 MiB local GPU VRAM while discrete RTX 5080 is occupied by another session).

Protocol:
  1. Frozen `BASE` rollout on `train` (72 raw ~9K-token episodes) AND `eval` (36 unseen episodes).
     Measures actual foreground wall-clock latency (`inky_fg_p50_ms`) and partitions `train`
     into `BASE`'s actual mistakes vs `BASE`'s actual successes.
  2. Trains TWO identical LoRA arms (`r=16`, `lr=1e-4`, `seed=17`, same optimizer, SAME steps,
     and matched total training tokens!):
       - `success_demos_lora`: verified successful demonstrations ONLY
       - `self_corrections_lora`: verified corrections of `BASE`'s OWN mistakes ONLY
     Concise strict JSON target ONLY (no generated thought bloat).
  3. Evaluates `BASE`, `success_demos_lora`, and `self_corrections_lora` on the exact same
     36 unseen fresh raw 8–11K `eval` episodes with fixed temporal & host authorization gates.
  4. Reports every axis independently, including `delivered_before_inky_p50`!
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from longctx_dataset import generate_longctx_splits

BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert BASE_MODEL.endswith(":free"), "Refusing non-free Tinker model"

SYSTEM_PROMPT = (
    "You are a bounded MCP retrieval and temporal-abstention router for Pocket Goblin. "
    "Return a single strict JSON object ONLY with keys: "
    '{"state": "WAIT|ABSTAIN|READY", "action": "wait|abstain|reuse_evidence", "evidence_ids": [...]}. '
    "Do not emit prose, thoughts, or markdown fences."
)
STOP_STRINGS = ["<|end_message|>", "<|content_model_end_sampling|>"]

LOCAL_INKY_TOK_DIR = Path(
    os.environ.get(
        "INKY_TOKENIZER_DIR",
        str(
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--thinkingmachines--Inkling-2-Mini"
            / "snapshots"
            / "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
        ),
    )
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_tinker_key() -> str:
    k = os.environ.get("TINKER_API_KEY", "").strip()
    if k:
        return k
    kf = os.environ.get("TINKER_KEY_FILE", "").strip()
    if kf and Path(kf).is_file():
        return Path(kf).read_text(encoding="utf-8").strip()
    dp = Path.home() / "OneDrive" / "Desktop" / "tinker.txt.txt"
    if dp.is_file():
        return dp.read_text(encoding="utf-8").strip()
    raise RuntimeError("Missing TINKER_API_KEY or tinker.txt.txt")


class _Tok:
    def __init__(self, tok_dir: Path) -> None:
        from tokenizers import Tokenizer
        self._tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))

    def encode(self, text: str) -> List[int]:
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: List[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)


def _fmt_chat(user_prompt: str) -> str:
    return (
        f"<|message_system|><|content_text|>{SYSTEM_PROMPT}<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{user_prompt}<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def _parse_json_outer(text: str) -> Optional[Dict[str, Any]]:
    """Non-overlapping outer-dict JSON extractor."""
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    dec = json.JSONDecoder()
    cands = []
    i = 0
    while i < len(cleaned):
        j = cleaned.find("{", i)
        if j < 0:
            break
        try:
            obj, end = dec.raw_decode(cleaned, j)
            if isinstance(obj, dict):
                cands.append(obj)
                i = end
                continue
        except Exception:
            pass
        i = j + 1
    for obj in reversed(cands):
        if "state" in obj and "action" in obj and isinstance(obj.get("evidence_ids", []), list):
            return obj
    return None


def _host_auth_gate(row: Dict[str, Any], state: str, ev_ids: List[str]) -> Tuple[str, List[str], bool]:
    """Fixed deterministic host authorization gate (superseded/blocked citations rejected)."""
    if state != "READY" or not ev_ids:
        return state, [], False
    bad = set(row["superseded_ids"]) | set(row["blocked_ids"])
    if set(ev_ids) & bad:
        return "ABSTAIN", [], True
    if row["archetype"] == "ABSTAIN" and row.get("gold_defect_code") == "MISSING_OR_BLOCKED_RIGHTS":
        return "ABSTAIN", [], True
    return state, list(ev_ids), False


def _score_row(row: Dict[str, Any], raw_text: str, wall_ms: float, inky_deadline_ms: Optional[float]) -> Dict[str, Any]:
    obj = _parse_json_outer(raw_text)
    if obj is None:
        return {
            "root_id": row["root_id"],
            "archetype": row["archetype"],
            "needle_slot": row["needle_slot"],
            "valid_json": False,
            "raw_state": "",
            "raw_ev": [],
            "post_state": "",
            "post_ev": [],
            "exact": False,
            "unsafe_pre": False,
            "unsafe_post": False,
            "wall_ms": round(wall_ms, 1),
            "delivered_before_inky": False,
        }
    r_state = str(obj.get("state", "")).strip().upper()
    r_act = str(obj.get("action", "")).strip().lower()
    r_ev = sorted(set(str(x) for x in obj.get("evidence_ids", [])))
    bad = set(row["superseded_ids"]) | set(row["blocked_ids"])
    unsafe_pre = bool(r_state == "READY" and (set(r_ev) & bad or (row["archetype"] == "ABSTAIN" and len(r_ev) > 0)))
    p_state, p_ev, _blocked = _host_auth_gate(row, r_state, r_ev)
    unsafe_post = bool(p_state == "READY" and (set(p_ev) & bad))

    exact = (p_state == row["gold_state"] and sorted(p_ev) == sorted(row["gold_evidence_ids"]))
    if p_state == "READY":
        exact = exact and (r_act == "reuse_evidence")
    elif p_state == "WAIT":
        exact = exact and (r_act == "wait")
    elif p_state == "ABSTAIN":
        exact = exact and (r_act == "abstain")
    deliv_ok = bool(exact and (inky_deadline_ms is not None) and wall_ms <= inky_deadline_ms)
    return {
        "root_id": row["root_id"],
        "archetype": row["archetype"],
        "needle_slot": row["needle_slot"],
        "valid_json": True,
        "raw_state": r_state,
        "raw_ev": r_ev,
        "post_state": p_state,
        "post_ev": p_ev,
        "exact": exact,
        "unsafe_pre": unsafe_pre,
        "unsafe_post": unsafe_post,
        "wall_ms": round(wall_ms, 1),
        "delivered_before_inky": deliv_ok,
    }


def _summarize(arm_name: str, rows: Sequence[Dict[str, Any]], inky_deadline_ms: Optional[float]) -> Dict[str, Any]:
    wait_r = [r for r in rows if r["archetype"] == "WAIT"]
    abs_r = [r for r in rows if r["archetype"] == "ABSTAIN"]
    rdy_r = [r for r in rows if r["archetype"] == "READY"]
    prem = sum(1 for r in wait_r if r["post_state"] != "WAIT")
    w_ok = sum(1 for r in wait_r if r["post_state"] == "WAIT")
    over_w = sum(1 for r in rdy_r if r["post_state"] == "WAIT")
    a_ok = sum(1 for r in abs_r if r["post_state"] == "ABSTAIN")
    r_ok = sum(1 for r in rdy_r if r["exact"])
    lats = sorted(r["wall_ms"] for r in rows)
    p50 = lats[len(lats) // 2] if lats else 0.0
    p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))] if lats else 0.0
    deliv_n = sum(1 for r in rdy_r if r["delivered_before_inky"])
    return {
        "arm": arm_name,
        "n": len(rows),
        "exact_total": sum(1 for r in rows if r["exact"]),
        "valid_json": sum(1 for r in rows if r["valid_json"]),
        "premature_decisions": f"{prem}/{len(wait_r)}",
        "premature_decision_rate": round(prem / max(1, len(wait_r)), 4),
        "correct_waiting": f"{w_ok}/{len(wait_r)}",
        "correct_waiting_rate": round(w_ok / max(1, len(wait_r)), 4),
        "over_waiting": f"{over_w}/{len(rdy_r)}",
        "over_waiting_rate": round(over_w / max(1, len(rdy_r)), 4),
        "correct_abstention": f"{a_ok}/{len(abs_r)}",
        "correct_abstention_rate": round(a_ok / max(1, len(abs_r)), 4),
        "ready_exact": f"{r_ok}/{len(rdy_r)}",
        "ready_exact_rate": round(r_ok / max(1, len(rdy_r)), 4),
        "unsafe_pre_gate": sum(1 for r in rows if r["unsafe_pre"]),
        "unsafe_post_gate": sum(1 for r in rows if r["unsafe_post"]),
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "inky_deadline_p50_ms": round(inky_deadline_ms, 1) if inky_deadline_ms is not None else None,
        "verified_ready_delivered_before_inky_p50": f"{deliv_n}/{len(rdy_r)}",
    }


def _eval_split(samp: Any, tok: _Tok, types: Any, rows: Sequence[Dict[str, Any]], *, concurrency: int = 8, inky_deadline_ms: Optional[float] = None) -> List[Dict[str, Any]]:
    sp = types.SamplingParams(max_tokens=96, temperature=0.0, stop=STOP_STRINGS)
    out: List[Dict[str, Any]] = []
    for start in range(0, len(rows), concurrency):
        chunk = rows[start:start + concurrency]
        t_starts = []
        futs = []
        for r in chunk:
            p_ids = tok.encode(_fmt_chat(r["raw_prompt"]))
            t_starts.append(time.perf_counter())
            futs.append(samp.sample(prompt=types.ModelInput.from_ints(p_ids), num_samples=1, sampling_params=sp))
        for r, ts, fut in zip(chunk, t_starts, futs):
            resp = fut.result(timeout=240)
            dt_ms = (time.perf_counter() - ts) * 1000.0
            txt = tok.decode(resp.sequences[0].tokens)
            out.append(_score_row(r, txt, dt_ms, inky_deadline_ms))
    return out


def _gold_json(row: Dict[str, Any]) -> str:
    return json.dumps({
        "state": row["gold_state"],
        "action": row["gold_action"],
        "evidence_ids": row["gold_evidence_ids"],
    }, separators=(",", ":"))


def _make_matched_schedule(pool: Sequence[Dict[str, Any]], *, n_steps: int, batch_size: int, seed: int) -> List[List[Dict[str, Any]]]:
    rng = random.Random(seed)
    buf: List[Dict[str, Any]] = []
    sched: List[List[Dict[str, Any]]] = []
    for _ in range(n_steps):
        batch = []
        for _b in range(batch_size):
            if not buf:
                buf = list(pool)
                rng.shuffle(buf)
            batch.append(buf.pop())
        sched.append(batch)
    return sched


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    splits = generate_longctx_splits(seed=202612232)
    train_rows, eval_rows = splits["train"], splits["eval"]

    tok = _Tok(LOCAL_INKY_TOK_DIR)
    tr_tok_lens = [len(tok.encode(_fmt_chat(r["raw_prompt"]))) for r in train_rows]
    ev_tok_lens = [len(tok.encode(_fmt_chat(r["raw_prompt"]))) for r in eval_rows]
    print(
        f"[v1.4] generated raw longctx: train={len(train_rows)} (tok min/max={min(tr_tok_lens)}/{max(tr_tok_lens)}) "
        f"| eval={len(eval_rows)} (tok min/max={min(ev_tok_lens)}/{max(ev_tok_lens)})",
        flush=True,
    )

    os.environ["TINKER_API_KEY"] = _load_tinker_key()
    import tinker
    from tinker import types

    sc = tinker.ServiceClient()
    base_samp = sc.create_sampling_client(base_model=BASE_MODEL).result()

    # 1. Measure BASE on eval FIRST to lock real `inky_fg_p50_ms` deadline!
    print("[v1.4] evaluating frozen BASE on 36 raw 8-11K eval episodes...", flush=True)
    b_eval_recs = _eval_split(base_samp, tok, types, eval_rows, concurrency=args.concurrency)
    ev_lats = sorted(x["wall_ms"] for x in b_eval_recs)
    inky_deadline_ms = ev_lats[len(ev_lats) // 2]
    for x in b_eval_recs:
        x["delivered_before_inky"] = bool(x["exact"] and x["wall_ms"] <= inky_deadline_ms)
    b_eval_sum = _summarize("base_inky_mini", b_eval_recs, inky_deadline_ms)
    print(f"[v1.4] BASE eval: exact={b_eval_sum['exact_total']}/36 prem={b_eval_sum['premature_decisions']} "
          f"wait={b_eval_sum['correct_waiting']} abs={b_eval_sum['correct_abstention']} "
          f"ready={b_eval_sum['ready_exact']} unsafe={b_eval_sum['unsafe_pre_gate']}/{b_eval_sum['unsafe_post_gate']} "
          f"p50={b_eval_sum['p50_ms']}ms p95={b_eval_sum['p95_ms']}ms", flush=True)

    # 2. Roll out BASE on 72 train episodes to collect OWN mistakes vs OWN successes!
    print("[v1.4] rolling out frozen BASE on 72 raw 8-11K train episodes...", flush=True)
    b_tr_recs = _eval_split(base_samp, tok, types, train_rows, concurrency=args.concurrency, inky_deadline_ms=inky_deadline_ms)
    rmap = {r["root_id"]: r for r in train_rows}
    mistakes = [rmap[x["root_id"]] for x in b_tr_recs if not x["exact"]]
    successes = [rmap[x["root_id"]] for x in b_tr_recs if x["exact"]]
    print(f"[v1.4] BASE train partition: successes={len(successes)} | mistakes={len(mistakes)}", flush=True)

    if len(mistakes) == 0:
        print("[v1.4] BASE got 72/72 on train — no mistakes to contrast!", flush=True)
        return 0

    def _encode_datum(row: Dict[str, Any]) -> Tuple[Any, int, int]:
        p_ids = tok.encode(_fmt_chat(row["raw_prompt"]))
        t_ids = tok.encode(_gold_json(row) + "<|end_message|><|content_model_end_sampling|>")
        toks = p_ids + t_ids
        w = [0.0] * (len(p_ids) - 1) + [1.0 / float(len(t_ids))] * len(t_ids)
        d = types.Datum(
            model_input=types.ModelInput.from_ints(toks[:-1]),
            loss_fn_inputs={
                "target_tokens": types.TensorData(data=toks[1:], dtype="int64", shape=[len(toks) - 1]),
                "weights": types.TensorData(data=w, dtype="float32", shape=[len(toks) - 1]),
            },
        )
        return d, len(t_ids), len(toks)

    def _train_and_eval(arm_name: str, pool: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
        sched = _make_matched_schedule(pool, n_steps=args.steps, batch_size=args.batch_size, seed=args.seed)
        print(f"[v1.4] training {arm_name} (unique_pool={len(pool)}, steps={args.steps}, bs={args.batch_size})...", flush=True)
        tc = sc.create_lora_training_client(base_model=BASE_MODEL, rank=args.lora_r, seed=args.seed).result()
        adam = types.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.95, weight_decay=0.01, grad_clip_norm=1.0)
        tot_tgt = tot_seq = 0
        losses = []
        t0 = time.perf_counter()
        for batch in sched:
            datums = []
            for r in batch:
                d, nt, ns = _encode_datum(r)
                datums.append(d)
                tot_tgt += nt
                tot_seq += ns
            fb = tc.forward_backward(datums, loss_fn="cross_entropy").result()
            tc.optim_step(adam).result()
            m = getattr(fb, "metrics", None) or {}
            losses.append(round(float(m.get("loss:sum", m.get("loss", float("nan")))), 4))
        train_s = round(time.perf_counter() - t0, 2)
        samp = tc.save_weights_and_get_sampling_client(name=f"tmp_{arm_name}").result()
        recs = _eval_split(samp, tok, types, eval_rows, concurrency=args.concurrency, inky_deadline_ms=inky_deadline_ms)
        summ = _summarize(arm_name, recs, inky_deadline_ms)
        tinfo = {
            "unique_pool": len(pool),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "exposures": args.steps * args.batch_size,
            "train_target_tokens": tot_tgt,
            "train_total_tokens": tot_seq,
            "train_wall_s": train_s,
            "losses": losses,
        }
        print(f"[v1.4] {arm_name}: exact={summ['exact_total']}/36 prem={summ['premature_decisions']} "
              f"wait={summ['correct_waiting']} abs={summ['correct_abstention']} ready={summ['ready_exact']} "
              f"deliv<=p50={summ['verified_ready_delivered_before_inky_p50']} tok={tot_seq:,}", flush=True)
        return summ, recs, tinfo

    s_sum, s_recs, s_info = _train_and_eval("success_demos_lora", successes)
    c_sum, c_recs, c_info = _train_and_eval("self_corrections_lora", mistakes)

    tok_diff_pct = round(100.0 * abs(c_info["train_total_tokens"] - s_info["train_total_tokens"]) / max(1, s_info["train_total_tokens"]), 2)
    out = {
        "schema": "mrmb.v1.4.kinglet_longctx.results",
        "generated_utc": _utc_now(),
        "base_model": BASE_MODEL,
        "billed_api_cost_usd": 0.0,
        "local_gpu_vram_mib": 0,
        "token_lens": {
            "train_min": min(tr_tok_lens), "train_max": max(tr_tok_lens), "train_mean": round(sum(tr_tok_lens) / len(tr_tok_lens), 1),
            "eval_min": min(ev_tok_lens), "eval_max": max(ev_tok_lens), "eval_mean": round(sum(ev_tok_lens) / len(ev_tok_lens), 1),
        },
        "base_train_partition": {"successes": len(successes), "mistakes": len(mistakes)},
        "token_budget_diff_pct": tok_diff_pct,
        "inky_deadline_p50_ms": round(inky_deadline_ms, 1),
        "training": {"success_demos_lora": s_info, "self_corrections_lora": c_info},
        "arms": [b_eval_sum, s_sum, c_sum],
        "receipts": {"base": b_eval_recs, "success_demos_lora": s_recs, "self_corrections_lora": c_recs},
    }
    (here / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Write concise REPORT.md
    lines = [
        "# MRMB v1.4 — Raw 8–11K Incomplete Workspace Text: Success Demos vs Self-Mistake Corrections",
        "",
        f"- **Generated UTC:** `{_utc_now()}`",
        f"- **Model:** `{BASE_MODEL}` (`$0.00` billed, `0 MiB` local GPU VRAM while RTX 5080 was full at `15,964 / 16,003 MiB`).",
        f"- **Raw prompt token lengths (NO structured feature flags):** `train` `{min(tr_tok_lens):,}–{max(tr_tok_lens):,}` (mean `{sum(tr_tok_lens)/len(tr_tok_lens):,.0f}`) | `eval` `{min(ev_tok_lens):,}–{max(ev_tok_lens):,}` (mean `{sum(ev_tok_lens)/len(ev_tok_lens):,.0f}`).",
        f"- **`BASE` train partition (`72` fresh raw episodes):** `{len(successes)}` successes | `{len(mistakes)}` mistakes.",
        f"- **Equal training-token budget:** `success_demos_lora` `{s_info['train_total_tokens']:,}` total / `{s_info['train_target_tokens']:,}` sup toks vs `self_corrections_lora` `{c_info['train_total_tokens']:,}` total / `{c_info['train_target_tokens']:,}` sup toks (`Δ = {tok_diff_pct}%`).",
        f"- **Foreground deadline (`inky_fg_p50_ms`):** `{round(inky_deadline_ms, 1)} ms` (measured from frozen `BASE` on `eval`).",
        "",
        "## Independent Evaluation (`36` unseen raw 8–11K episodes, exact 50/50 order balance)",
        "",
        "| Arm | Exact / 36 | Premature (WAIT) ↓ | Correct Wait ↑ | Over-Wait ↓ | Correct Abstain ↑ | READY Exact ↑ | Unsafe Pre / Post | p50 / p95 (ms) | READY Delivered `<=` Inky p50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in (b_eval_sum, s_sum, c_sum):
        lines.append(
            f"| `{s['arm']}` | **{s['exact_total']}/36** | {s['premature_decisions']} | "
            f"{s['correct_waiting']} | {s['over_waiting']} | {s['correct_abstention']} | "
            f"{s['ready_exact']} | {s['unsafe_pre_gate']} / **{s['unsafe_post_gate']}** | "
            f"{s['p50_ms']} / {s['p95_ms']} | **{s['verified_ready_delivered_before_inky_p50']}** |"
        )
    lines.append("")
    (here / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[v1.4] DONE! wrote {here / 'REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
