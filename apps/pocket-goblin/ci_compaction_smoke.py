"""End-to-end smoke test for Pocket Goblin recent-context compaction into MCP.

    python apps/pocket-goblin/ci_compaction_smoke.py PATH/TO/goblin-gdk

Checks three surfaces against the compiled `goblin-gdk` binary:
1. Standalone stdio MCP server (`--memory-mcp --memory-store PATH`): MCP 2025-06-18 handshake,
   `tools/list`, `compact_recent_context`, idempotent deduplication, `query_compacted_context`,
   and `compacted_memory_status`.
2. One-shot CLI compaction (`--compact-context FILE --memory-store PATH --keep-recent 1`).
3. ACP multi-turn session (`--acp --no-packet --history-turns 2 --memory-store PATH --audit-log PATH`)
   with a scripted loopback OpenAI-compatible endpoint: verifies overflow turns are automatically
   compacted and sorted into MCP buckets, audited (`op: compact`), recalled back into subsequent
   provider prompts (`compacted_session_memory`), and compactable on demand via `session/compact`.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REQUESTS: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        request = json.loads(body)
        REQUESTS.append(request)
        prompt = math.ceil(len(body) / 4)
        idx = len(REQUESTS)
        reply_text = f"Acknowledged turn {idx}. Verified in apps/pocket-goblin/src/acp.rs."
        reply = {
            "id": f"scripted-{idx}",
            "object": "chat.completion",
            "model": request.get("model", "scripted"),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": reply_text},
                }
            ],
            "usage": {"prompt_tokens": prompt, "completion_tokens": 10, "total_tokens": prompt + 10},
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class JsonRpcProc:
    def __init__(self, cmd: list[str]):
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

    def send(self, msg: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict) -> tuple[dict, list[dict]]:
        self.next_id += 1
        req_id = self.next_id
        self.send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        updates: list[dict] = []
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            frame = json.loads(line)
            if frame.get("id") == req_id:
                return frame, updates
            updates.append(frame)
        stderr = self.proc.stderr.read() if self.proc.stderr else ""
        raise RuntimeError(f"process closed stdout while waiting for {method}: {stderr[-1500:]}")

    def close(self) -> int:
        if self.proc.stdin:
            self.proc.stdin.close()
        return self.proc.wait(timeout=15)


def test_memory_mcp_server(binary: str, tmp: Path) -> dict[str, bool]:
    store = tmp / "mcp_direct.json"
    mcp = JsonRpcProc([binary, "--memory-mcp", "--memory-store", str(store)])
    try:
        init, _ = mcp.request(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "smoke", "version": "0.1"}},
        )
        mcp.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        listed, _ = mcp.request("tools/list", {})
        tool_names = {t["name"] for t in listed["result"]["tools"]}

        turns = [
            {
                "turn_index": 1,
                "messages": [
                    {
                        "role": "user",
                        "text": (
                            "Decision: Store compacted session context in typed MCP buckets. "
                            "Constraint: Never discard evicted history turns silently."
                        ),
                    },
                    {
                        "role": "assistant",
                        "text": (
                            "Measured 36.78 t/s on Bonsai 27B in apps/pocket-goblin/src/compaction.rs. "
                            "TODO: Add end-to-end compaction smoke coverage."
                        ),
                    },
                ],
            }
        ]
        first, _ = mcp.request(
            "tools/call",
            {"name": "compact_recent_context", "arguments": {"session_id": "direct", "repo_path": "/repo", "turns": turns}},
        )
        second, _ = mcp.request(
            "tools/call",
            {"name": "compact_recent_context", "arguments": {"session_id": "direct", "repo_path": "/repo", "turns": turns}},
        )
        queried, _ = mcp.request(
            "tools/call",
            {
                "name": "query_compacted_context",
                "arguments": {"query": "typed MCP buckets Bonsai", "session_id": "direct", "budget_tokens": 512},
            },
        )
        status, _ = mcp.request(
            "tools/call",
            {"name": "compacted_memory_status", "arguments": {"session_id": "direct"}},
        )
    finally:
        mcp.close()

    c1 = first["result"]["structuredContent"]
    c2 = second["result"]["structuredContent"]
    q = queried["result"]["structuredContent"]
    st = status["result"]["structuredContent"]
    return {
        "mcp_init_ok": init["result"]["protocolVersion"] == "2025-06-18",
        "mcp_tools_advertised": {
            "compact_recent_context",
            "sort_context_items",
            "query_compacted_context",
            "compacted_memory_status",
        }.issubset(tool_names),
        "mcp_sorted_into_buckets": (
            c1["counts_by_bucket"]["decisions"] >= 1
            and c1["counts_by_bucket"]["constraints"] >= 1
            and c1["counts_by_bucket"]["tasks"] >= 1
        ),
        "mcp_deduplicated_on_repeat": c2["stored_items"] == 0 and c2["deduplicated_items"] == c1["stored_items"],
        "mcp_query_recalled_decision": "typed MCP buckets" in q["packet"] and q["packet_tokens"] <= 512,
        "mcp_status_matches_store": st["total_items"] == c1["total_store_items"] and store.exists(),
    }


def test_cli_compact_context(binary: str, tmp: Path) -> dict[str, bool]:
    transcript = tmp / "recent_chat.txt"
    store = tmp / "cli_store.json"
    transcript.write_text(
        "User: Decision: Pin Pocket Goblin ACP protocol to version 1.\n"
        "Assistant: Confirmed in apps/pocket-goblin/src/acp.rs.\n"
        "User: Constraint: Keep --no-packet runs free of retrieved_code_context.\n"
        "Assistant: Verified by ci_smoke.py.\n"
        "User: This newest turn should remain uncompacted when keep-recent is 1.\n"
        "Assistant: Leaving turn 3 uncompacted.\n",
        encoding="utf-8",
    )
    out = subprocess.run(
        [
            binary,
            "--compact-context",
            str(transcript),
            "--memory-store",
            str(store),
            "--keep-recent",
            "1",
            "--session-id",
            "cli-smoke",
            "--task",
            "ACP protocol version",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    if out.returncode != 0:
        raise RuntimeError(f"CLI --compact-context failed ({out.returncode}): {out.stderr[-1500:]}")
    receipt = json.loads(out.stdout)
    return {
        "cli_compacted_two_kept_one": (
            receipt["input_turns"] == 3
            and receipt["compacted_turns"] == 2
            and receipt["kept_recent_turns"] == 1
        ),
        "cli_sorted_decisions_and_constraints": (
            receipt["compaction"]["counts_by_bucket"]["decisions"] >= 1
            and receipt["compaction"]["counts_by_bucket"]["constraints"] >= 1
        ),
        "cli_query_preview_recalled": "ACP protocol" in receipt["query_preview"]["packet"],
    }


def test_acp_overflow_and_explicit_compact(binary: str, tmp: Path, port: int) -> dict[str, bool]:
    store = tmp / "acp_memory.json"
    audit = tmp / "acp_audit.jsonl"
    acp = JsonRpcProc(
        [
            binary,
            "--acp",
            "--no-packet",
            "--agent-name",
            "goblin-compact",
            "--history-turns",
            "2",
            "--recall-bytes",
            "8192",
            "--memory-store",
            str(store),
            "--memory-budget",
            "512",
            "--audit-log",
            str(audit),
            "--base-url",
            f"http://127.0.0.1:{port}/v1/",
            "--model",
            "scripted",
        ]
    )
    try:
        init, _ = acp.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        created, _ = acp.request("session/new", {"cwd": str(tmp.resolve()), "mcpServers": []})
        sid = created["result"]["sessionId"]

        # Turn 1: rich structured facts/decisions/constraints that will overflow on Turn 3
        t1, _ = acp.request(
            "session/prompt",
            {
                "sessionId": sid,
                "prompt": [
                    {
                        "type": "text",
                        "text": (
                            "Decision: Pin Bonsai 27B KV cache precision to Q8_0 for pure-GPU runs. "
                            "Constraint: Never silently discard evicted turns without sorting into MCP."
                        ),
                    }
                ],
            },
        )
        # Turn 2: stays inside history-turns=2
        t2, _ = acp.request(
            "session/prompt",
            {
                "sessionId": sid,
                "prompt": [{"type": "text", "text": "TODO: Verify session/compact writes op=compact audit entries."}],
            },
        )
        # Turn 3: overflows history-turns=2 -> automatically compacts & sorts Turn 1 into MCP!
        t3, u3 = acp.request(
            "session/prompt",
            {
                "sessionId": sid,
                "prompt": [{"type": "text", "text": "Measured 14.22 GiB VRAM on RTX 5080 during sweep."}],
            },
        )
        # Turn 4: asks about the evicted Turn 1 decision -> must be recalled via compacted_session_memory!
        req_count_before_t4 = len(REQUESTS)
        t4, _ = acp.request(
            "session/prompt",
            {
                "sessionId": sid,
                "prompt": [{"type": "text", "text": "What KV cache precision decision did we make for Bonsai 27B?"}],
            },
        )
        t4_provider_payload = json.dumps(REQUESTS[req_count_before_t4])

        # Simulate a temporarily unreadable store. A failed handoff must leave both turns live.
        original = store.read_bytes()
        store.write_text("{", encoding="utf-8")
        try:
            failed, _ = acp.request("session/compact", {"sessionId": sid, "keepRecent": 1})
        finally:
            store.write_bytes(original)
        explicit, u_explicit = acp.request("session/compact", {"sessionId": sid, "keepRecent": 1})
        before_read = len(REQUESTS)
        other, _ = acp.request("session/new", {"cwd": str(tmp.resolve())})
        read = {"sessionId": sid, "turnIndex": 1, "field": "prompt", "limitBytes": 11}
        chunks = []
        for _ in range(32):
            page, _ = acp.request("session/read_turn", read)
            chunks.append(page["result"]["text"])
            read["offsetBytes"] = page["result"]["nextOffsetBytes"]
            if read["offsetBytes"] is None:
                break
        denied, _ = acp.request("session/read_turn", {
            **read, "sessionId": other["result"]["sessionId"], "offsetBytes": 0,
        })
        answer, _ = acp.request("session/read_turn", {"sessionId": sid, "turnIndex": 3, "field": "answer"})
        closed, _ = acp.request("session/close", {"sessionId": sid})
        after_close, _ = acp.request("session/read_turn", {**read, "offsetBytes": 0})
    finally:
        acp.close()

    audit_lines = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines() if line.strip()]
    compact_audits = [e for e in audit_lines if e.get("op") == "compact" and e.get("status") == "ok"]
    query_audits = [e for e in audit_lines if e.get("op") == "memory_query" and e.get("status") == "ok"]
    t3_compaction = t3["result"]["_meta"]["pocketGoblin"].get("compaction", {})
    t3_compact_updates = [
        u for u in u3 if u.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call_update"
    ]
    explicit_updates = [
        u for u in u_explicit if u.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call_update"
    ]

    return {
        "acp_advertises_compaction": init["result"]["_meta"]["pocketGoblin"]["contextCompaction"] is True,
        "failed_handoff_preserved_live_turns": (
            failed["error"]["data"]["category"] == "compaction_error"
            and explicit["result"]["compactedTurns"] == 1 and explicit["result"]["keptTurns"] == 1
        ),
        "automatic_eviction_exact_pages": (
            t1["result"]["_meta"]["pocketGoblin"]["recall"]["turnIndex"] == 1
            and len(chunks) > 1 and all(len(c.encode()) <= 11 for c in chunks)
            and "".join(chunks) == "Decision: Pin Bonsai 27B KV cache precision to Q8_0 for pure-GPU runs. "
            "Constraint: Never silently discard evicted turns without sorting into MCP."
        ),
        "explicit_eviction_exact_answer": (
            answer["result"]["text"] == f"Acknowledged turn {req_count_before_t4}. Verified in apps/pocket-goblin/src/acp.rs."
        ),
        "reads_are_session_scoped": (
            denied["error"]["data"]["category"] == "turn_unavailable"
            and after_close["error"]["data"]["category"] == "session_not_found"
        ),
        "reads_no_inference": len(REQUESTS) == before_read,
        "acp_turns_1_and_2_did_not_overflow": (
            "compaction" not in t1["result"]["_meta"]["pocketGoblin"]
            and "compaction" not in t2["result"]["_meta"]["pocketGoblin"]
        ),
        "acp_turn_3_auto_compacted_evicted_turn": (
            t3_compaction.get("source_turns") == 1
            and t3_compaction.get("counts_by_bucket", {}).get("decisions", 0) >= 1
            and t3_compaction.get("counts_by_bucket", {}).get("constraints", 0) >= 1
            and len(t3_compact_updates) >= 1
        ),
        "acp_turn_4_recalled_evicted_memory_into_prompt": (
            "Q8_0" in t4_provider_payload
            and "Compacted MCP Memory" in t4_provider_payload
            and t4["result"]["_meta"]["pocketGoblin"]["memory_stats"]["items_returned"] >= 1
        ),
        "acp_explicit_session_compact_succeeded": (
            explicit["result"]["compacted"] is True
            and explicit["result"]["keptTurns"] == 1
            and explicit["result"]["compaction"]["revision"] > t3_compaction.get("revision", 0)
            and len(explicit_updates) >= 1
        ),
        "acp_audit_recorded_compact_and_query": len(compact_audits) >= 3 and len(query_audits) >= 1,
        "acp_session_closed_cleanly": closed.get("result") == {},
        "acp_store_persisted_on_disk": store.exists() and json.loads(store.read_text(encoding="utf-8"))["revision"] >= 3,
    }


def test_acp_restart_isolation(binary: str, tmp: Path, port: int) -> dict[str, bool]:
    """Verify a fresh restarted ACP process/session NEVER inherits another session's MCP records."""
    store = tmp / "restart_isolation.json"
    sentinel = "RESTART_ISOLATION_SENTINEL_ALPHA_991"

    # Process 1: Session A stores sentinel in shared memory store via explicit session/compact, then exits.
    acp1 = JsonRpcProc(
        [
            binary,
            "--acp",
            "--no-packet",
            "--agent-name",
            "goblin-restart-a",
            "--history-turns",
            "4",
            "--memory-store",
            str(store),
            "--base-url",
            f"http://127.0.0.1:{port}/v1/",
            "--model",
            "scripted",
        ]
    )
    try:
        acp1.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        c1, _ = acp1.request("session/new", {"cwd": str(tmp.resolve()), "mcpServers": []})
        sid_a = c1["result"]["sessionId"]
        acp1.request(
            "session/prompt",
            {
                "sessionId": sid_a,
                "prompt": [{"type": "text", "text": f"Decision: Pin private sentinel {sentinel} for session A only."}],
            },
        )
        comp, _ = acp1.request("session/compact", {"sessionId": sid_a, "keepRecent": 0})
        acp1.request("session/close", {"sessionId": sid_a})
    finally:
        acp1.close()

    # Process 2 (fresh restart pointing at the exact same memory store): Session B must NOT see Session A's sentinel.
    acp2 = JsonRpcProc(
        [
            binary,
            "--acp",
            "--no-packet",
            "--agent-name",
            "goblin-restart-b",
            "--history-turns",
            "4",
            "--memory-store",
            str(store),
            "--base-url",
            f"http://127.0.0.1:{port}/v1/",
            "--model",
            "scripted",
        ]
    )
    try:
        acp2.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        c2, _ = acp2.request("session/new", {"cwd": str(tmp.resolve()), "mcpServers": []})
        sid_b = c2["result"]["sessionId"]
        req_idx = len(REQUESTS)
        r2, _ = acp2.request(
            "session/prompt",
            {
                "sessionId": sid_b,
                "prompt": [{"type": "text", "text": f"What do you know about {sentinel}?"}],
            },
        )
        provider_payload = json.dumps(REQUESTS[req_idx])
        acp2.request("session/close", {"sessionId": sid_b})
    finally:
        acp2.close()

    mem_stats_b = r2["result"]["_meta"]["pocketGoblin"].get("memory_stats", {})
    return {
        "restart_session_a_persisted_sentinel": comp["result"]["compacted"] is True and store.exists(),
        "restart_session_b_isolated_zero_items": mem_stats_b.get("items_returned") == 0,
        "restart_session_b_no_sentinel_in_memory_part": "Compacted MCP Memory" not in provider_payload,
    }


def test_bounded_read_without_memory(binary: str, tmp: Path, port: int) -> dict[str, bool]:
    acp = JsonRpcProc([
        binary, "--acp", "--no-packet", "--history-turns", "0", "--recall-bytes", "16384",
        "--base-url", f"http://127.0.0.1:{port}/v1/", "--model", "scripted",
    ])
    try:
        created, _ = acp.request("session/new", {"cwd": str(tmp.resolve())})
        sid = created["result"]["sessionId"]
        original = "old-only:" + "🌍" * 1400 + "  end\n"
        for text in [original, "Next question"]:
            reply, _ = acp.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": text}]})
            assert reply["result"]["_meta"]["pocketGoblin"]["recall"]["retained"]
        params = {"sessionId": sid, "turnIndex": 1, "field": "prompt"}
        first, _ = acp.request("session/read_turn", params)
        pos = first["result"]["nextOffsetBytes"]
        second, _ = acp.request("session/read_turn", {**params, "offsetBytes": pos})
        return {
            "raw_history_outside_prompt": "old-only:" not in json.dumps(REQUESTS[-1]),
            "raw_utf8_pages_exact": (
                4092 < pos <= 4096 and second["result"]["nextOffsetBytes"] is None
                and first["result"]["text"] + second["result"]["text"] == original
            ),
        }
    finally:
        acp.close()


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python ci_compaction_smoke.py PATH/TO/goblin-gdk")
    binary = sys.argv[1]
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        with tempfile.TemporaryDirectory(prefix="pocket-goblin-compact-smoke-") as td:
            tmp = Path(td)
            checks = {}
            checks.update(test_memory_mcp_server(binary, tmp))
            checks.update(test_cli_compact_context(binary, tmp))
            checks.update(test_acp_overflow_and_explicit_compact(binary, tmp, port))
            checks.update(test_acp_restart_isolation(binary, tmp, port))
            checks.update(test_bounded_read_without_memory(binary, tmp, port))
    finally:
        server.shutdown()
    print(json.dumps({"checks": checks, "passed": sum(checks.values()), "total": len(checks)}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
