"""Evaluate Pocket Goblin recovery, block-stall reprompting, and multi-point derivative compaction
across real Goose chat sessions (read-only from Goose's local SQLite DB) and live ACP fault injection.

Outputs ONLY scrubbed quantitative metrics and anonymized diagnostics (zero raw private chat text
or local user paths written to Git receipts).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class JsonRpcClient:
    def __init__(self, cmd: list[str]) -> None:
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.next_id = 0

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.next_id += 1
        rid = self.next_id
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            frame = json.loads(line)
            if frame.get("id") == rid:
                return frame
        raise RuntimeError(f"closed stdout waiting for {method}")

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self.proc.stdin is not None
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=15)


def _extract_turns_from_goose_session(db_path: Path, session_id: str, max_turns: int = 300) -> tuple[str, list[dict[str, Any]]]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()
    row = cur.execute("SELECT name FROM sessions WHERE id=?", (session_id,)).fetchone()
    sname = str(row[0]) if row else session_id
    rows = cur.execute(
        "SELECT id, role, content_json FROM messages WHERE session_id=? ORDER BY id",
        (session_id,),
    ).fetchall()
    con.close()

    turns: list[dict[str, Any]] = []
    cur_msgs: list[dict[str, str]] = []
    for _mid, role, cjson in rows:
        try:
            blocks = json.loads(cjson or "[]")
        except Exception:
            blocks = []
        if not isinstance(blocks, list):
            blocks = [blocks]
        parts: list[str] = []
        for b in blocks:
            if not isinstance(b, dict):
                continue
            bt = b.get("type", "")
            if bt == "text" and b.get("text"):
                parts.append(str(b["text"]))
            elif bt == "toolResponse":
                tr = b.get("toolResult", {})
                val = tr.get("value", {})
                if isinstance(val, dict) and isinstance(val.get("content"), list):
                    for c in val["content"]:
                        if isinstance(c, dict) and c.get("text"):
                            parts.append(str(c["text"]))
                else:
                    parts.append(json.dumps(tr))
        text = "\n".join(parts).strip()
        if not text:
            continue
        if role == "user" and cur_msgs:
            turns.append({"turn_index": len(turns) + 1, "messages": cur_msgs})
            cur_msgs = []
            if len(turns) >= max_turns:
                break
        cur_msgs.append({"role": str(role).lower(), "text": text})
    if cur_msgs and len(turns) < max_turns:
        turns.append({"turn_index": len(turns) + 1, "messages": cur_msgs})
    return sname, turns


def _pick_inflection_points(turns: list[dict[str, Any]]) -> list[tuple[int, str, str]]:
    """Select distinct real inflection points from a Goose chat for derivative compaction."""
    n = len(turns)
    if n < 4:
        return [(n, "buffer_overflow_recovery", "tail")]
    pts: list[tuple[int, str, str]] = []
    used: set[int] = set()

    # 1. First huge tool payload (> 8000 chars) -> buffer_overflow_recovery
    for t in turns:
        if any(len(m["text"]) > 8000 for m in t["messages"]):
            idx = int(t["turn_index"])
            pts.append((idx, "buffer_overflow_recovery", "oversized_tool_dump"))
            used.add(idx)
            break

    # 2. Tool-error cluster -> tool_loop_escape
    err_turns = [
        int(t["turn_index"])
        for t in turns
        if any(
            k in m["text"].lower()
            for m in t["messages"]
            for k in ("silently truncates", "-32602", "traceback", "cp1252", "is not recognized", "loop guard")
        )
    ]
    for idx in err_turns:
        if idx not in used and idx >= 3:
            pts.append((idx, "tool_loop_escape", "tool_error_cluster"))
            used.add(idx)
            break

    # 3. Block give-up / compaction stop / permission ask -> block_giveup_resume
    for t in turns:
        idx = int(t["turn_index"])
        if idx in used:
            continue
        if any(
            m["role"] == "assistant"
            and any(
                k in m["text"].lower()
                for k in (
                    "conversation-context compaction",
                    "want me to",
                    "what's not done",
                    "blocked",
                    '"args"',
                    "with no prior task",
                )
            )
            for m in t["messages"]
        ):
            pts.append((idx, "block_giveup_resume", "giveup_or_compaction_stop"))
            used.add(idx)
            break

    # 4. Late-chat checkpoint (~85% through sliced turns) -> constraint_pivot
    late_idx = max(2, int(n * 0.85))
    while late_idx in used and late_idx > 1:
        late_idx -= 1
    pts.append((late_idx, "constraint_pivot", "late_chat_pivot"))
    return sorted(pts, key=lambda x: x[0])


def run_acp_fault_injection_checks(binary: str, tmp: Path) -> dict[str, Any]:
    """Live ACP fault-injection proof:
    1. Provider returns HTTP 400 `context_length_exceeded` on first call -> Pocket Goblin recovers
       by compacting live turns into MCP and retrying cleanly (`buffer_recovered == True`).
    2. Provider returns leaked raw tool JSON on first call -> Pocket Goblin (`--auto-reprompt-max 1`)
       detects `leaked_raw_tool_json`, synthesizes a context-managed recovery reprompt, and completes!
    3. Client calls `session/fork_derivative` on the live ACP session -> isolated derivative returned.
    """
    state = {"calls": 0, "mode": "overflow_then_ok"}

    class FaultHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state["calls"] += 1
            if state["mode"] == "overflow_then_ok" and state["calls"] == 2:
                # Fail turn 2 attempt 1 with realistic context-length overflow error
                err = json.dumps({"error": {"message": "context_length_exceeded: prompt is too long (n_ctx=4096)", "type": "invalid_request_error"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            if state["mode"] == "stall_then_ok" and state["calls"] == 4:
                # Emit leaked raw tool JSON as assistant text (exact Goose 20261215_15 msg[2302] bug!)
                reply_text = '{"name":"shell","args":{"command":"dir C:\\\\repo"}}'
            elif state["mode"] == "stall_then_ok" and state["calls"] == 5:
                # Verify recovery reprompt arrived in user message!
                user_blob = json.dumps(body.get("messages", []))
                has_reprompt = "Pocket Goblin Recovery Reprompt" in user_blob
                reply_text = f"Recovered cleanly after reprompt={has_reprompt}."
            else:
                reply_text = f"OK turn call={state['calls']}"

            resp = json.dumps({
                "id": f"cmpl-{state['calls']}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "mock-recovery",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 24, "total_tokens": 144},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), FaultHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    store = tmp / "acp_recovery_store.json"
    audit = tmp / "acp_recovery_audit.jsonl"
    acp = JsonRpcClient([
        binary,
        "--acp",
        "--no-packet",
        "--base-url", f"http://127.0.0.1:{port}/v1/",
        "--model", "mock-recovery",
        "--memory-store", str(store),
        "--memory-budget", "512",
        "--max-context-tokens", "2048",
        "--auto-reprompt-max", "1",
        "--exclude-stale-status",
        "--audit-log", str(audit),
    ])
    try:
        init = acp.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sess = acp.request("session/new", {"cwd": str(tmp), "mcpServers": []})
        sid = sess["result"]["sessionId"]

        # Turn 1: seed decision + open task
        t1 = acp.request("session/prompt", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "Decision: Keep v3 default. TODO: Run lightcone sweep in src/syds.py."}],
        })

        # Turn 2: mock provider throws 400 context_length_exceeded on call 2 -> ACP must auto-compact & retry on call 3!
        t2 = acp.request("session/prompt", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "Continue auditing src/syds.py after large tool output."}],
        })

        # Turn 3: mock provider emits leaked raw tool JSON on call 4 -> ACP must auto-reprompt on call 5!
        state["mode"] = "stall_then_ok"
        t3 = acp.request("session/prompt", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "Execute the next TODO step on src/syds.py."}],
        })

        # Explicit ACP session/fork_derivative
        fork = acp.request("session/fork_derivative", {
            "sessionId": sid,
            "checkpointTurn": 2,
            "scenario": "block_giveup_resume",
            "query": "syds.py lightcone sweep",
            "budgetTokens": 384,
        })
        acp.request("session/close", {"sessionId": sid})
    finally:
        acp.close()
        srv.shutdown()

    pg_init = init["result"]["_meta"]["pocketGoblin"]
    pg_t2 = t2["result"]["_meta"]["pocketGoblin"]
    pg_t3 = t3["result"]["_meta"]["pocketGoblin"]
    return {
        "advertises_buffer_recovery_and_derivative_fork": bool(pg_init.get("bufferRecovery") and pg_init.get("derivativeFork")),
        "turn1_ok": t1["result"]["stopReason"] == "end_turn",
        "turn2_recovered_from_400_context_overflow": bool(pg_t2.get("buffer_recovered") is True and t2["result"]["stopReason"] == "end_turn"),
        "turn3_detected_leaked_tool_json_and_reprompted": bool(
            pg_t3.get("reprompt_attempts") == 1
            and pg_t3.get("stall_diagnosis", {}).get("kind") == "leaked_raw_tool_json"
        ),
        "acp_fork_derivative_isolated_session": str(fork["result"].get("derivative_session_id", "")).endswith("@deriv_t2_block_giveup_resume"),
        "total_mock_provider_calls": state["calls"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay real Goose sessions through Pocket Goblin derivative compaction & recovery.")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--goose-db", type=Path, required=True)
    ap.add_argument("--out-receipt", type=Path, required=True)
    ap.add_argument("--sessions", nargs="+", default=["20261215_10", "20261215_11", "20261215_15", "20261216_3", "20261216_1"])
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="pg-goose-deriv-") as td:
        tmp = Path(td)
        store = tmp / "deriv_store.json"
        mcp = JsonRpcClient([args.binary, "--memory-mcp", "--memory-store", str(store)])
        mcp.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "deriv", "version": "0.1"}})
        mcp.notify("notifications/initialized")

        session_reports: list[dict[str, Any]] = []
        try:
            for sid in args.sessions:
                sname, turns = _extract_turns_from_goose_session(args.goose_db, sid, max_turns=250)
                if not turns:
                    continue
                pts = _pick_inflection_points(turns)
                # Append a synthetic future sentinel turn AFTER all checkpoints to prove zero future leakage!
                future_sentinel = f"FUTURE_SENTINEL_{sid}_DO_NOT_LEAK"
                turns_with_sentinel = list(turns) + [{
                    "turn_index": len(turns) + 1,
                    "messages": [{"role": "user", "text": f"Decision: {future_sentinel} is strictly future."}],
                }]
                deriv_rows = []
                for ckpt, scenario, reason_tag in pts:
                    res = mcp.request("tools/call", {
                        "name": "fork_compaction_derivative",
                        "arguments": {
                            "base_session_id": sid,
                            "repo_path": "goose_session",
                            "turns": turns_with_sentinel,
                            "checkpoint_turn": ckpt,
                            "scenario": scenario,
                            "query": f"active constraints open tasks code refs {sname}",
                            "budget_tokens": 512,
                        },
                    })
                    sc = res["result"]["structuredContent"]
                    pkt = str(sc.get("recovery_packet", ""))
                    leaked = future_sentinel in pkt
                    deriv_rows.append({
                        "checkpoint_turn": ckpt,
                        "inflection_tag": reason_tag,
                        "scenario": scenario,
                        "derivative_session_id": sc["derivative_session_id"],
                        "prefix_turns": sc["prefix_turns"],
                        "raw_source_tokens": sc["raw_source_tokens"],
                        "reclaimed_by_guard_tokens": sc["reclaimed_by_guard_tokens"],
                        "oversized_messages_digested": sc["oversized_messages_digested"],
                        "collapsed_error_messages": sc["collapsed_error_messages"],
                        "error_signatures": sc["error_signatures"],
                        "recall_packet_tokens": sc["recall_packet_tokens"],
                        "recall_items_returned": sc["recall_items_returned"],
                        "recall_suppressed_stale": sc["recall_suppressed_stale"],
                        "total_compression_ratio": sc["total_compression_ratio"],
                        "stall_detected": sc["stall_diagnosis"]["stalled"],
                        "stall_kind": sc["stall_diagnosis"]["kind"],
                        "recovery_reprompt_tokens": sc["recovery_reprompt_tokens"],
                        "zero_future_leakage": not leaked,
                    })
                session_reports.append({
                    "goose_session_id": sid,
                    "session_label": sname,
                    "replayed_turns": len(turns),
                    "derivatives": deriv_rows,
                })
        finally:
            mcp.close()

        acp_fault_checks = run_acp_fault_injection_checks(args.binary, tmp)

    all_derivs = [d for s in session_reports for d in s["derivatives"]]
    receipt = {
        "schema": "pocket_goblin.goose_recovery_derivatives.v1",
        "sessions_analyzed": len(session_reports),
        "total_derivative_checkpoints": len(all_derivs),
        "all_zero_future_leakage": all(d["zero_future_leakage"] for d in all_derivs),
        "total_oversized_messages_digested": sum(d["oversized_messages_digested"] for d in all_derivs),
        "total_collapsed_error_messages": sum(d["collapsed_error_messages"] for d in all_derivs),
        "total_reclaimed_by_guard_tokens": sum(d["reclaimed_by_guard_tokens"] for d in all_derivs),
        "stalls_diagnosed_count": sum(1 for d in all_derivs if d["stall_detected"]),
        "acp_live_fault_injection": acp_fault_checks,
        "acp_all_fault_checks_passed": all(
            v for k, v in acp_fault_checks.items() if isinstance(v, bool)
        ),
        "sessions": session_reports,
    }
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "sessions_analyzed": receipt["sessions_analyzed"],
        "total_derivative_checkpoints": receipt["total_derivative_checkpoints"],
        "all_zero_future_leakage": receipt["all_zero_future_leakage"],
        "total_oversized_messages_digested": receipt["total_oversized_messages_digested"],
        "total_collapsed_error_messages": receipt["total_collapsed_error_messages"],
        "total_reclaimed_by_guard_tokens": receipt["total_reclaimed_by_guard_tokens"],
        "stalls_diagnosed_count": receipt["stalls_diagnosed_count"],
        "acp_live_fault_injection": acp_fault_checks,
    }, indent=2))
    return 0 if (receipt["all_zero_future_leakage"] and receipt["acp_all_fault_checks_passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
