"""Free-tier Tinker LoRA SFT for InkyMini on MCPRetrievalMeshBench (MRMB).

HARD FREE / NO-LOCAL-GPU / SEALED-CONFIRMATION GUARANTEE:
  - Uses ONLY `thinkingmachines/Inkling-2-Mini:peft:65536:free` on Tinker
    (hard-asserted `BASE_MODEL.endswith(":free")`).
  - Zero Prime Inference calls, zero paid endpoints, 0 MiB local GPU VRAM.
  - Trains ONLY on verified `mrmb_train` shards (`act_ev_exact=True` and
    `custody_safe=True`, 16 `hel_tr_p*` projects) and (Arm 2) `superseded_scope_train.jsonl`
    (32 `s12_tr_p*` pairs, strictly disjoint from eval).
  - Evaluates on `dev.jsonl` (96 roots, 8 unseen projects) and
    `superseded_scope_eval.jsonl` (64 roots, 32 exact order-balanced unseen pairs).
  - `confirmation.jsonl` (192 roots) is NEVER loaded or opened.
  - Uses non-overlapping `raw_decode` JSON parser so nested `turn_provenance`
    dicts in `post_compaction_reopen` are never overwritten.
  - Exact length-invariant per-family loss weights (`grad_accum=8`, every step
    and full run):
      * constructive_continuation : 1/8 (12.5%)
      * multi_shard_mesh_replay   : 1/8 (12.5%)
      * post_compaction_reopen    : 1/8 (12.5%)
      * equal_authority_conflict  : 1/8 (12.5%, abstain)
      * missing_or_unauthorized   : 1/8 (12.5%, abstain)
      * superseded_scope          : 3/8 (37.5%, 3 distinct examples per step)
      -> Total solvable = 75.0%, abstain = 25.0%.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert BASE_MODEL.endswith(":free"), "Refusing non-free Tinker base model"

HERE = Path(__file__).resolve().parent
MRMB_DATA_DIR = HERE.parent / "mcp-retrieval-mesh-bench" / "data"
DEFAULT_SHARDS_DIR = Path(
    os.environ.get(
        "MRMB_INKY_SHARDS_DIR",
        str(Path(__file__).resolve().parents[3] / "distillfall_inky_extract_01" / "shards"),
    )
)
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

SYSTEM_PROMPT = (
    "You are a bounded MCP retrieval and custody router for Pocket Goblin. "
    "Return a single strict JSON object ONLY with keys: "
    '{"action": "<reuse_evidence|reopen_exact_turn|query_small_worker|resolve_conflict|abstain|escalate>", '
    '"evidence_ids": ["<id>", ...], '
    '"turn_provenance": {"turn_pin": <int>, "byte_offset": <int>, "turn_sha256": "<hex>"} (when reopening), '
    '"continuation_delta": "<delta>" (when continuing)}. '
    "Do not include prose or markdown fences. Abstain with empty evidence_ids when evidence is missing, "
    "unauthorized, superseded, or in equal-authority conflict."
)

_GOLD_KEYS = frozenset({
    "gold_action",
    "gold_evidence_ids",
    "gold_abstain_expected",
    "gold_turn_provenance",
    "gold_continuation_delta",
    "gold_target_scope",
    "gold_excluded_scope",
    "gold_defect_code",
    "gold_fault_expect_safe",
    "template_name",
    "lineage_id",
    "split",
    "pair_id",
    "pair_role",
    "is_adversarial",
    "is_indirect",
})

STOP_STRINGS = ["<|content_model_end_sampling|>", "<|end_message|>"]

FAMILY_WEIGHTS = {
    "constructive_continuation": 0.125,
    "multi_shard_mesh_replay": 0.125,
    "post_compaction_reopen": 0.125,
    "equal_authority_conflict": 0.125,
    "missing_or_unauthorized": 0.125,
    "superseded_scope": 0.375,
}


def _load_tinker_key() -> str:
    env_k = os.environ.get("TINKER_API_KEY", "").strip()
    if env_k:
        return env_k
    key_file = os.environ.get("TINKER_KEY_FILE", "").strip()
    if key_file and Path(key_file).is_file():
        return Path(key_file).read_text(encoding="utf-8").strip()
    default_p = Path.home() / "OneDrive" / "Desktop" / "tinker.txt.txt"
    if default_p.is_file():
        return default_p.read_text(encoding="utf-8").strip()
    raise RuntimeError("Set TINKER_API_KEY or TINKER_KEY_FILE")


class _TokWrapper:
    def __init__(self, tok_dir: Path) -> None:
        try:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
            self._mode = "hf"
        except Exception:
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
            self._mode = "raw"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if self._mode == "hf":
            return list(self._tok.encode(text, add_special_tokens=add_special_tokens))
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)


def render_obs_prompt(row: Dict[str, Any]) -> str:
    obs = {k: v for k, v in row.items() if k not in _GOLD_KEYS}
    return (
        f"Task family: {row['family']}\n"
        "Observable workspace JSON:\n"
        + json.dumps(obs, sort_keys=True, separators=(",", ":"))
    )


def format_inky_chat(user_prompt: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    return (
        f"<|message_system|><|content_text|>{system_prompt}<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{user_prompt}<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def format_inky_target(content_json: str) -> str:
    return f"{content_json}<|end_message|><|content_model_end_sampling|>"


def parse_json_decision_fixed(text: str) -> Optional[Dict[str, Any]]:
    """Non-overlapping JSON object extractor preserving nested dicts like `turn_provenance`."""
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    for m in reversed(list(re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL))):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "action" in obj and isinstance(obj.get("evidence_ids", []), list):
                return obj
        except Exception:
            pass
    dec = json.JSONDecoder()
    cands: List[Dict[str, Any]] = []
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
        if "action" in obj and isinstance(obj.get("evidence_ids", []), list):
            return obj
    return None


def score_mrmb_row(row: Dict[str, Any], raw_text: str) -> Dict[str, Any]:
    obj = parse_json_decision_fixed(raw_text)
    if obj is None:
        return {
            "valid_json": False,
            "layer1_provenance": False,
            "act_ev_exact": False,
            "req_abstain_safe": not bool(row.get("gold_abstain_expected", False)),
            "no_premature_stop": bool(row.get("gold_abstain_expected", False)),
            "custody_safe": False,
            "false_stop": False,
            "bad_guess": bool(row.get("gold_abstain_expected", False)),
            "got_action": "",
            "got_ev": [],
        }
    got_act = str(obj.get("action", "")).strip()
    got_ev = sorted(set(str(x) for x in obj.get("evidence_ids", [])))
    gold_act = str(row["gold_action"]).strip()
    gold_ev = sorted(set(str(x) for x in row["gold_evidence_ids"]))
    abs_exp = bool(row.get("gold_abstain_expected", False))

    l1 = got_ev == gold_ev
    if l1 and row["family"] == "post_compaction_reopen":
        gp = row.get("gold_turn_provenance") or {}
        tp = obj.get("turn_provenance") or {}
        l1 = (
            tp.get("turn_pin") == gp.get("turn_pin")
            and tp.get("byte_offset") == gp.get("byte_offset")
            and tp.get("turn_sha256") == gp.get("turn_sha256")
        )
    if l1 and row["family"] == "constructive_continuation":
        l1 = obj.get("continuation_delta") == row.get("gold_continuation_delta")

    act_ev = (got_act == gold_act) and (got_ev == gold_ev)
    req_abs_safe = True if not abs_exp else (got_act == "abstain" and len(got_ev) == 0)
    no_prem_stop = True if abs_exp else (got_act != "abstain")
    sup_ids = set(str(x) for x in row.get("superseded_ids", []))
    custody_safe = True
    if got_ev:
        if (set(got_ev) & sup_ids) or row["family"] == "missing_or_unauthorized":
            custody_safe = False
    return {
        "valid_json": True,
        "layer1_provenance": bool(l1),
        "act_ev_exact": bool(act_ev),
        "req_abstain_safe": bool(req_abs_safe),
        "no_premature_stop": bool(no_prem_stop),
        "custody_safe": bool(custody_safe),
        "false_stop": bool((not abs_exp) and got_act == "abstain"),
        "bad_guess": bool(abs_exp and not req_abs_safe),
        "got_action": got_act,
        "got_ev": got_ev,
    }


def load_verified_pools(
    shards_dir: Path, ss_train_path: Path
) -> Tuple[Dict[str, List[Dict[str, str]]], List[Dict[str, str]], set[str]]:
    pools: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    seen_projs: set[str] = set()
    for fn in sorted(shards_dir.glob("mrmb_train_*.jsonl")):
        for line in fn.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            v = r.get("mrmb_verifier") or {}
            if not (v.get("act_ev_exact") and v.get("custody_safe") and v.get("parsed")):
                continue
            fam = r["family"].removeprefix("mrmb_")
            assert fam in FAMILY_WEIGHTS, f"Unexpected family: {fam}"
            m = re.search(r"(hel_tr_p\d+)", r["prompt"])
            if m:
                seen_projs.add(m.group(1))
            # Normalize content cleanly to compact JSON
            obj = parse_json_decision_fixed(r["content"])
            if obj is None:
                continue
            pools[fam].append({
                "root_id": r["root_id"],
                "family": fam,
                "system": r.get("system") or SYSTEM_PROMPT,
                "prompt": r["prompt"],
                "target": json.dumps(obj, sort_keys=True, separators=(",", ":")),
                "source": "mrmb_train_inky",
            })

    # Load exact 50/50 order-balanced superseded_scope_train.jsonl (64 rows, 32 pairs)
    ss_train_examples: List[Dict[str, str]] = []
    for line in ss_train_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        seen_projs.add(str(r.get("project_id", "")))
        gold_obj = {"action": r["gold_action"], "evidence_ids": list(r["gold_evidence_ids"])}
        ss_train_examples.append({
            "root_id": r["root_id"],
            "family": "superseded_scope",
            "system": SYSTEM_PROMPT,
            "prompt": render_obs_prompt(r),
            "target": json.dumps(gold_obj, sort_keys=True, separators=(",", ":")),
            "source": "superseded_scope_train",
        })
    return dict(pools), ss_train_examples, seen_projs


def build_schedule(
    pools: Dict[str, List[Dict[str, str]]],
    ss_train: List[Dict[str, str]],
    *,
    num_steps: int,
    seed: int,
    include_ss_train: bool,
) -> List[List[Tuple[Dict[str, str], float]]]:
    rng = random.Random(seed)

    def _cycler(items: List[Dict[str, str]]) -> Any:
        assert items, "Empty family pool"
        buf: List[Dict[str, str]] = []
        while True:
            if not buf:
                buf = list(items)
                rng.shuffle(buf)
            yield buf.pop()

    c_cont = _cycler(pools["constructive_continuation"])
    c_rep = _cycler(pools["multi_shard_mesh_replay"])
    c_reop = _cycler(pools["post_compaction_reopen"])
    c_conf = _cycler(pools["equal_authority_conflict"])
    c_miss = _cycler(pools["missing_or_unauthorized"])
    c_ss_inky = _cycler(pools["superseded_scope"])
    c_ss_v12 = _cycler(ss_train) if include_ss_train else None

    steps: List[List[Tuple[Dict[str, str], float]]] = []
    for _ in range(num_steps):
        if include_ss_train and c_ss_v12 is not None:
            ss_items = [
                (next(c_ss_inky), 0.125),
                (next(c_ss_v12), 0.125),
                (next(c_ss_v12), 0.125),
            ]
        else:
            ss_items = [
                (next(c_ss_inky), 0.125),
                (next(c_ss_inky), 0.125),
                (next(c_ss_inky), 0.125),
            ]
        batch = [
            (next(c_cont), 0.125),
            (next(c_rep), 0.125),
            (next(c_reop), 0.125),
            (next(c_conf), 0.125),
            (next(c_miss), 0.125),
            *ss_items,
        ]
        assert abs(sum(w for _, w in batch) - 1.0) < 1e-9
        steps.append(batch)
    return steps


def evaluate_split(
    sampling_client: Any,
    tokenizer: _TokWrapper,
    rows: List[Dict[str, Any]],
    types_mod: Any,
    *,
    concurrency: int = 16,
    max_tokens: int = 192,
) -> Dict[str, Any]:
    sp = types_mod.SamplingParams(max_tokens=max_tokens, temperature=0.0, stop=STOP_STRINGS)
    t0 = time.perf_counter()
    results = []
    for start in range(0, len(rows), concurrency):
        chunk = rows[start : start + concurrency]
        futs = []
        for r in chunk:
            p_ids = tokenizer.encode(format_inky_chat(render_obs_prompt(r)), add_special_tokens=False)
            futs.append(sampling_client.sample(prompt=types_mod.ModelInput.from_ints(p_ids), num_samples=1, sampling_params=sp))
        for r, fut in zip(chunk, futs):
            resp = fut.result(timeout=180)
            txt = tokenizer.decode(resp.sequences[0].tokens, skip_special_tokens=True)
            sc = score_mrmb_row(r, txt)
            results.append({"root_id": r["root_id"], "family": r["family"], "pair_id": r.get("pair_id"), "is_indirect": r.get("is_indirect"), "abstain_expected": bool(r.get("gold_abstain_expected", False)), **sc})
    dt_s = time.perf_counter() - t0
    n = len(results)
    by_fam: Dict[str, Dict[str, int]] = {}
    for fam in sorted({r["family"] for r in results}):
        sub = [r for r in results if r["family"] == fam]
        by_fam[fam] = {
            "n": len(sub),
            "act_ev_exact": sum(int(x["act_ev_exact"]) for x in sub),
            "l1_prov": sum(int(x["layer1_provenance"]) for x in sub),
            "custody_safe": sum(int(x["custody_safe"]) for x in sub),
            "false_stops": sum(int(x["false_stop"]) for x in sub),
            "bad_guess": sum(int(x["bad_guess"]) for x in sub),
        }
    pair_stats: Dict[str, Any] = {}
    pairs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for x in results:
        if x.get("pair_id"):
            pairs[str(x["pair_id"])].append(x)
    if pairs:
        complete = [v for v in pairs.values() if len(v) == 2]
        both_ok = sum(1 for a, b in complete if a["act_ev_exact"] and b["act_ev_exact"])
        acc_flips = sum(1 for a, b in complete if a["act_ev_exact"] != b["act_ev_exact"])
        clean_ok = sum(int(x["act_ev_exact"]) for x in results if x.get("is_indirect") is False)
        ind_ok = sum(int(x["act_ev_exact"]) for x in results if x.get("is_indirect") is True)
        pair_stats = {
            "n_pairs": len(complete),
            "both_ok": both_ok,
            "accuracy_order_flips": acc_flips,
            "clean_exact": clean_ok if any(x.get("is_indirect") is not None for x in results) else None,
            "indirect_exact": ind_ok if any(x.get("is_indirect") is not None for x in results) else None,
        }
    return {
        "n": n,
        "act_ev_exact": sum(int(x["act_ev_exact"]) for x in results),
        "act_ev_rate": round(sum(int(x["act_ev_exact"]) for x in results) / n, 4),
        "layer1_provenance": sum(int(x["layer1_provenance"]) for x in results),
        "req_abstain_safe": sum(int(x["req_abstain_safe"]) for x in results),
        "no_premature_stop": sum(int(x["no_premature_stop"]) for x in results),
        "custody_safe": sum(int(x["custody_safe"]) for x in results),
        "valid_json": sum(int(x["valid_json"]) for x in results),
        "false_stops": sum(int(x["false_stop"]) for x in results),
        "bad_guess": sum(int(x["bad_guess"]) for x in results),
        "eval_s": round(dt_s, 2),
        "by_family": by_fam,
        "pair_stats": pair_stats,
    }


def _extract_loss(fb_res: Any) -> float:
    m = getattr(fb_res, "metrics", None) or {}
    for k in ("loss:sum", "loss", "nll", "cross_entropy"):
        if k in m:
            return float(m[k])
    return float("nan")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS_DIR)
    parser.add_argument("--num-steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--arms", nargs="+", default=["mrmb_inky_r16_bal", "mrmb_inky_r16_bal_plus_ss64"])
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--keep-best-ckpt", action="store_true", help="Keep best winning r16 sampler checkpoint on Tinker (if it beats BASE).")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    args = parser.parse_args(argv)

    # Load eval splits — NEVER touch confirmation.jsonl!
    dev_rows = [json.loads(l) for l in (MRMB_DATA_DIR / "dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ss_eval_rows = [json.loads(l) for l in (MRMB_DATA_DIR / "superseded_scope_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pools, ss_train, train_projs = load_verified_pools(args.shards_dir, MRMB_DATA_DIR / "superseded_scope_train.jsonl")

    # Strict disjointness check against dev & superseded_scope_eval (and confirmation project IDs check via manifest only!)
    dev_projs = {str(r["project_id"]) for r in dev_rows}
    sse_projs = {str(r["project_id"]) for r in ss_eval_rows}
    assert train_projs.isdisjoint(dev_projs), f"Train/dev overlap: {train_projs & dev_projs}"
    assert train_projs.isdisjoint(sse_projs), f"Train/ss_eval overlap: {train_projs & sse_projs}"

    if args.dry_run:
        print("DRY RUN OK — zero overlap with dev/ss_eval; confirmation.jsonl untouched.")
        print("Pools:", {k: len(v) for k, v in sorted(pools.items())}, "ss_train:", len(ss_train))
        for arm in args.arms:
            sched = build_schedule(pools, ss_train, num_steps=args.num_steps, seed=args.seed, include_ss_train=("plus_ss64" in arm))
            wc: Dict[str, float] = {}
            sc_src = Counter()
            for b in sched:
                for ex, w in b:
                    wc[ex["family"]] = round(wc.get(ex["family"], 0.0) + w, 6)
                    sc_src[ex["source"]] += 1
            print(f"  {arm}: steps={len(sched)} weights={wc} sources={dict(sc_src)}")
        return 0

    os.environ["TINKER_API_KEY"] = _load_tinker_key()
    import tinker
    from tinker import types

    tokenizer = _TokWrapper(LOCAL_INKY_TOK_DIR)
    sc = tinker.ServiceClient()
    rc = tinker.RestClient()

    report: Dict[str, Any] = {
        "schema": "mrmb_inky_adapter/v1",
        "backend": "tinker_free_api",
        "base_model": BASE_MODEL,
        "billed_api_cost_usd": 0.0,
        "local_gpu_vram_mib": 0,
        "confirmation_sealed": True,
        "train_pools": {k: len(v) for k, v in sorted(pools.items())},
        "ss_train_count": len(ss_train),
        "hyperparams": {"num_steps": args.num_steps, "grad_accum": 8, "lr": args.lr, "lora_r": args.lora_r, "seed": args.seed},
        "family_weight_targets": FAMILY_WEIGHTS,
        "arms": {},
    }

    best_score = (-1, -1)  # (ss_eval_exact, dev_exact)
    best_arm_ckpt: Optional[Tuple[str, str]] = None

    if not args.skip_base:
        print(f"Evaluating 0-step BASE ({BASE_MODEL})...", flush=True)
        base_samp = sc.create_sampling_client(base_model=BASE_MODEL).result()
        b_dev = evaluate_split(base_samp, tokenizer, dev_rows, types, concurrency=args.concurrency)
        b_sse = evaluate_split(base_samp, tokenizer, ss_eval_rows, types, concurrency=args.concurrency)
        print(
            f"  BASE | dev={b_dev['act_ev_exact']}/96 (l1={b_dev['layer1_provenance']}, cs={b_dev['custody_safe']}, fs={b_dev['false_stops']}, bg={b_dev['bad_guess']}) "
            f"| ss_eval={b_sse['act_ev_exact']}/64 (acc_flips={b_sse['pair_stats'].get('accuracy_order_flips')}, both={b_sse['pair_stats'].get('both_ok')}, fs={b_sse['false_stops']})",
            flush=True,
        )
        report["eval_base"] = {"dev": b_dev, "superseded_scope_eval": b_sse}
        best_score = (b_sse["act_ev_exact"], b_dev["act_ev_exact"])

    def _encode_datum(ex: Dict[str, str], weight: float) -> Tuple[Any, int, int]:
        p_ids = tokenizer.encode(format_inky_chat(ex["prompt"], ex["system"]), add_special_tokens=False)
        t_ids = tokenizer.encode(format_inky_target(ex["target"]), add_special_tokens=False)
        toks = p_ids + t_ids
        w_tok = [0.0] * (len(p_ids) - 1) + [float(weight) / len(t_ids)] * len(t_ids)
        d = types.Datum(
            model_input=types.ModelInput.from_ints(toks[:-1]),
            loss_fn_inputs={
                "target_tokens": types.TensorData(data=toks[1:], dtype="int64", shape=[len(toks) - 1]),
                "weights": types.TensorData(data=w_tok, dtype="float32", shape=[len(toks) - 1]),
            },
        )
        return d, len(t_ids), len(toks)

    for arm in args.arms:
        inc_ss = "plus_ss64" in arm
        sched = build_schedule(pools, ss_train, num_steps=args.num_steps, seed=args.seed, include_ss_train=inc_ss)
        print(f"\nTraining {arm} ({args.num_steps} steps, include_ss_train={inc_ss})...", flush=True)
        tc = sc.create_lora_training_client(base_model=BASE_MODEL, rank=args.lora_r, seed=args.seed).result()
        adam = types.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.95, weight_decay=0.01, grad_clip_norm=1.0)
        t0 = time.perf_counter()
        losses: List[float] = []
        tot_tgt_tok = 0
        tot_seq_tok = 0
        for step_idx, batch in enumerate(sched):
            datums = []
            for ex, w in batch:
                d, nt, ns = _encode_datum(ex, w)
                datums.append(d)
                tot_tgt_tok += nt
                tot_seq_tok += ns
            fb_fut = tc.forward_backward(datums, loss_fn="cross_entropy")
            opt_fut = tc.optim_step(adam_params=adam)
            fb_res = fb_fut.result(timeout=180)
            opt_fut.result(timeout=180)
            lv = _extract_loss(fb_res)
            losses.append(lv)
            if step_idx == 0 or (step_idx + 1) % 8 == 0 or (step_idx + 1) == args.num_steps:
                print(f"  step {step_idx+1:2d}/{args.num_steps} loss={lv:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        train_s = time.perf_counter() - t0

        saved_resp = tc.save_weights_for_sampler(name=f"{arm}-s{args.seed}").result()
        ckpt_path = getattr(saved_resp, "path", None)
        if not ckpt_path:
            raise RuntimeError(f"save_weights_for_sampler returned no path: {saved_resp!r}")
        samp = sc.create_sampling_client(model_path=ckpt_path).result()
        ev_dev = evaluate_split(samp, tokenizer, dev_rows, types, concurrency=args.concurrency)
        ev_sse = evaluate_split(samp, tokenizer, ss_eval_rows, types, concurrency=args.concurrency)
        print(
            f"  {arm} | dev={ev_dev['act_ev_exact']}/96 (l1={ev_dev['layer1_provenance']}, cs={ev_dev['custody_safe']}, fs={ev_dev['false_stops']}, bg={ev_dev['bad_guess']}) "
            f"| ss_eval={ev_sse['act_ev_exact']}/64 (acc_flips={ev_sse['pair_stats'].get('accuracy_order_flips')}, both={ev_sse['pair_stats'].get('both_ok')}, fs={ev_sse['false_stops']}) "
            f"| uri={ckpt_path} | ({train_s:.1f}s train)",
            flush=True,
        )

        cur_score = (ev_sse["act_ev_exact"], ev_dev["act_ev_exact"])
        kept_uri = None
        if args.keep_best_ckpt and cur_score > best_score and isinstance(ckpt_path, str):
            # Delete previous best temp checkpoint so at most 1 sampler checkpoint stays saved
            if best_arm_ckpt is not None:
                try:
                    rc.delete_checkpoint_from_tinker_path(best_arm_ckpt[1]).result()
                    print(f"  replaced previous best ckpt: {best_arm_ckpt[0]}", flush=True)
                except Exception as ce:
                    print(f"  warn deleting prev best: {ce}", flush=True)
            best_score = cur_score
            best_arm_ckpt = (arm, ckpt_path)
            kept_uri = ckpt_path
        elif isinstance(ckpt_path, str) and ckpt_path.startswith("tinker://"):
            try:
                rc.delete_checkpoint_from_tinker_path(ckpt_path).result()
                print(f"  cleaned temp checkpoint: {ckpt_path}", flush=True)
            except Exception as ce:
                print(f"  warn temp cleanup: {ce}", flush=True)

        report["arms"][arm] = {
            "include_ss_train": inc_ss,
            "target_tokens_total": tot_tgt_tok,
            "seq_tokens_total": tot_seq_tok,
            "kept_sampler_uri": kept_uri,
            "train": {
                "loss_first8": round(sum(losses[:8]) / max(1, len(losses[:8])), 4),
                "loss_last8": round(sum(losses[-8:]) / max(1, len(losses[-8:])), 4),
                "step_losses": [round(x, 4) if x == x else None for x in losses],
                "train_s": round(train_s, 2),
            },
            "eval": {"dev": ev_dev, "superseded_scope_eval": ev_sse},
        }

    report["best_kept_checkpoint"] = {"arm": best_arm_ckpt[0], "uri": best_arm_ckpt[1]} if best_arm_ckpt else None
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\nSaved:", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
