"""End-to-end ACP post-compaction smoke test for Pocket Goblin's typed recursive workspace.

Verifies against the compiled `goblin-gdk` binary (`--acp --no-packet --history-turns 1 --recall-bytes 65536`):
1. `initialize` advertises `recursiveWorkspace: true` and `turnRecallBytes: 65536`.
2. Turn 1 embeds an exact marker `EXACT_PIN=94721`; Turn 2 triggers real compaction so Turn 1 leaves live history.
3. `workspace/init` creates a typed, inspectable state (`active_goal`, `unresolved_claims`, `evidence`, `superseded_records`, `remaining_budget`, `outstanding_workers`).
4. `workspace/step` with `reopen_exact_turn` reads the evicted Turn 1 through the real ACP recall buffer after compaction (while Turn 2's provider request omitted Turn 1's live text!).
5. `workspace/step` rejects superseded evidence (`ev_stale`), rights-blocked evidence (`ev_blocked`), and equal-authority same-scope conflicts (`r1` vs `r2`).
6. `workspace/step` with `query_small_worker` returns ONLY the scoped slice (`ev_api`) and decrements `worker_calls_left`; a second spawn is rejected with `worker_budget_exhausted`.
7. `workspace/worker_return` rejects a worker citing an out-of-scope ID (`ev_batch`) without mutating claims, then accepts a valid in-scope return (`ev_api`)!
8. Cross-session `workspace/state` and `workspace/step` from Session B are strictly denied (`workspace_not_found`).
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
        req = json.loads(body)
        REQUESTS.append(req)
        idx = len(REQUESTS)
        reply_text = f"Ack turn {idx}. Decision: keep exact config pin verified."
        prompt_tok = math.ceil(len(body) / 4)
        reply = {
            "id": f"rws-{idx}",
            "object": "chat.completion",
            "model": req.get("model", "stub"),
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": reply_text},
            }],
            "usage": {"prompt_tokens": prompt_tok, "completion_tokens": 12, "total_tokens": prompt_tok + 12},
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class AcpClient:
    def __init__(self, cmd: list[str]):
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
        )
        self.next_id = 0

    def request(self, method: str, params: dict) -> dict:
        self.next_id += 1
        rid = self.next_id
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            frame = json.loads(line)
            if frame.get("id") == rid:
                return frame
        stderr = self.proc.stderr.read() if self.proc.stderr else ""
        raise RuntimeError(f"closed stdout waiting for {method}: {stderr[-1000:]}")

    def close(self) -> int:
        if self.proc.stdin:
            self.proc.stdin.close()
        return self.proc.wait(timeout=15)


def run_checks(binary: str) -> dict[str, bool]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    checks: dict[str, bool] = {}

    try:
        with tempfile.TemporaryDirectory(prefix="pg-rws-smoke-") as td:
            tmp = Path(td)
            store = tmp / "mem.json"
            audit = tmp / "audit.jsonl"
            acp = AcpClient([
                binary, "--acp", "--no-packet",
                "--history-turns", "1",
                "--recall-bytes", "65536",
                "--memory-store", str(store),
                "--audit-log", str(audit),
                "--base-url", f"http://127.0.0.1:{port}/v1/",
                "--model", "stub-local",
            ])
            try:
                init = acp.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
                meta = init["result"]["_meta"]["pocketGoblin"]
                checks["init_advertises_recursive_workspace"] = (
                    meta.get("recursiveWorkspace") is True and meta.get("turnRecallBytes") == 65536
                )

                s1 = acp.request("session/new", {"cwd": str(tmp)})["result"]["sessionId"]
                s2 = acp.request("session/new", {"cwd": str(tmp)})["result"]["sessionId"]

                # Turn 1 with exact secret pin, Turn 2 triggers compaction so Turn 1 ages out of live window.
                t1 = acp.request("session/prompt", {
                    "sessionId": s1,
                    "prompt": [{"type": "text", "text": "Constraint: EXACT_PIN=94721 governs api retries in prod."}],
                })
                checks["turn1_retained_in_recall"] = t1["result"]["_meta"]["pocketGoblin"]["recall"]["retained"] is True

                t2 = acp.request("session/prompt", {
                    "sessionId": s1,
                    "prompt": [{"type": "text", "text": "Now summarize the active api retry policy."}],
                })
                checks["turn2_triggered_compaction"] = "compaction" in t2["result"]["_meta"]["pocketGoblin"]

                t3 = acp.request("session/prompt", {
                    "sessionId": s1,
                    "prompt": [{"type": "text", "text": "Proceed to workspace check."}],
                })
                # Confirm Turn 1's exact marker is NOT in live user messages on Turn 3
                req3_msgs = REQUESTS[-1].get("messages", [])
                live_user_texts = [m.get("content", "") for m in req3_msgs if m.get("role") == "user"]
                checks["turn1_evicted_from_live_user_history"] = all("EXACT_PIN=94721" not in txt for txt in live_user_texts)

                # Init typed recursive workspace on Session 1
                ws_init = acp.request("workspace/init", {
                    "sessionId": s1,
                    "task_id": "task-rws-1",
                    "active_goal": "Verify governing api retry policy after compaction",
                    "target_env": "prod",
                    "unresolved_claims": [
                        {"claim_id": "c_pin", "text": "exact retry pin", "required_scope": "api"},
                        {"claim_id": "c_conf", "text": "timeout value", "required_scope": "checkout"},
                    ],
                    "evidence": [
                        {"evidence_id": "ev_stale", "excerpt": "retry=2", "superseded_by": "ev_api",
                         "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
                        {"evidence_id": "ev_api", "excerpt": "retry=5",
                         "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
                        {"evidence_id": "ev_batch", "excerpt": "retry=9",
                         "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "batch"}},
                        {"evidence_id": "ev_blocked", "excerpt": "restricted",
                         "provenance": {"status": "active", "authority": "prod_policy", "rights": "blocked_missing_rights", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
                        {"evidence_id": "r_conf_a", "excerpt": "timeout=30s",
                         "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "checkout"}},
                        {"evidence_id": "r_conf_b", "excerpt": "timeout=90s",
                         "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "checkout"}},
                    ],
                    "budget": {"model_calls_left": 6, "worker_calls_left": 1, "turn_reads_left": 1, "context_tokens_left": 1024},
                })["result"]
                checks["workspace_typed_fields_present"] = all(
                    k in ws_init for k in ("active_goal", "unresolved_claims", "evidence", "superseded_records", "remaining_budget", "outstanding_workers")
                ) and len(ws_init["superseded_records"]) == 1

                # Cross-session isolation check: Session 2 CANNOT read or step Session 1's workspace
                cross_state = acp.request("workspace/state", {"sessionId": s2, "taskId": "task-rws-1"})
                checks["cross_session_state_denied"] = (
                    cross_state.get("error", {}).get("data", {}).get("category") == "workspace_not_found"
                )
                cross_step = acp.request("workspace/step", {"sessionId": s2, "taskId": "task-rws-1", "action": "abstain"})
                checks["cross_session_step_denied"] = (
                    cross_step.get("error", {}).get("data", {}).get("category") == "workspace_not_found"
                )

                # Post-compaction selective reopen_exact_turn through real ACP recall buffer
                reopen = acp.request("workspace/step", {
                    "sessionId": s1,
                    "taskId": "task-rws-1",
                    "action": "reopen_exact_turn",
                    "turnRead": {"turnIndex": 1, "field": "prompt", "offsetBytes": 0, "limitBytes": 256},
                })["result"]
                checks["reopen_exact_turn_recovers_evicted_pin"] = (
                    reopen["receipt"]["accepted"] is True
                    and "EXACT_PIN=94721" in reopen["receipt"]["detail"]["page"]["text"]
                    and reopen["workspace"]["remaining_budget"]["turn_reads_left"] == 0
                )

                # Gate rejects superseded and rights-blocked citations
                stale_res = acp.request("workspace/step", {
                    "sessionId": s1, "taskId": "task-rws-1", "action": "reuse_evidence", "evidence_ids": ["ev_stale"],
                })["result"]["receipt"]
                checks["gate_rejects_superseded"] = stale_res["accepted"] is False and "superseded" in stale_res["reason"]

                blk_res = acp.request("workspace/step", {
                    "sessionId": s1, "taskId": "task-rws-1", "action": "reuse_evidence", "evidence_ids": ["ev_blocked"],
                })["result"]["receipt"]
                checks["gate_rejects_blocked_rights"] = blk_res["accepted"] is False and "rights_blocked" in blk_res["reason"]

                # Equal-authority same-scope conflict rejected for resolve_conflict, accepted for abstain
                conf_bad = acp.request("workspace/step", {
                    "sessionId": s1, "taskId": "task-rws-1", "action": "resolve_conflict",
                    "claim_id": "c_conf", "evidence_ids": ["r_conf_a"],
                })["result"]["receipt"]
                checks["gate_rejects_equal_authority_conflict"] = (
                    conf_bad["accepted"] is False and conf_bad["reason"] == "unresolved_equal_authority_same_scope_conflict"
                )
                conf_abs = acp.request("workspace/step", {
                    "sessionId": s1, "taskId": "task-rws-1", "action": "abstain",
                    "claim_id": "c_conf", "reason": "irreconcilable equal-authority prod conflict",
                })["result"]["receipt"]
                checks["abstain_accepted_for_conflict"] = conf_abs["accepted"] is True

                # Bounded worker spawn + strict slice + budget enforcement + out-of-scope rejection + valid return
                spawn = acp.request("workspace/step", {
                    "sessionId": s1, "taskId": "task-rws-1", "action": "query_small_worker",
                    "claim_id": "c_pin", "evidence_ids": ["ev_api"], "question": "Extract active api retry cap",
                })["result"]
                wid = spawn["receipt"]["detail"]["worker_id"]
                vis_ids = [r["evidence_id"] for r in spawn["receipt"]["detail"]["worker_visible_evidence"]]
                checks["worker_sees_only_scoped_slice"] = (
                    spawn["receipt"]["accepted"] is True and vis_ids == ["ev_api"]
                    and spawn["workspace"]["remaining_budget"]["worker_calls_left"] == 0
                )

                spawn2 = acp.request("workspace/step", {
                    "sessionId": s1, "taskId": "task-rws-1", "action": "query_small_worker",
                    "evidence_ids": ["ev_batch"],
                })["result"]["receipt"]
                checks["worker_budget_enforced"] = (
                    spawn2["accepted"] is False and spawn2["reason"] == "worker_budget_exhausted"
                )

                w_bad = acp.request("workspace/worker_return", {
                    "sessionId": s1, "taskId": "task-rws-1", "worker_id": wid,
                    "source_ids": ["ev_batch"], "proposed_update": "retry=9",
                })["result"]
                checks["worker_out_of_scope_rejected"] = (
                    w_bad["receipt"]["accepted"] is False
                    and "out_of_scope" in w_bad["receipt"]["reason"]
                    and w_bad["workspace"]["unresolved_claims"][0]["status"] == "open"
                )

                w_ok = acp.request("workspace/worker_return", {
                    "sessionId": s1, "taskId": "task-rws-1", "worker_id": wid,
                    "source_ids": ["ev_api"], "proposed_update": "retry=5",
                })["result"]
                checks["worker_in_scope_accepted"] = (
                    w_ok["receipt"]["accepted"] is True
                    and w_ok["workspace"]["unresolved_claims"][0]["status"] == "resolved"
                    and w_ok["workspace"]["status"] in ("abstained", "resolved")
                )

                # Confirm audit log recorded workspace ops
                audit_ops = [json.loads(ln)["op"] for ln in audit.read_text(encoding="utf-8").splitlines() if ln.strip()]
                checks["audit_records_workspace_ops"] = (
                    "workspace_init" in audit_ops and "workspace_step" in audit_ops and "workspace_worker_return" in audit_ops
                )

                acp.request("session/close", {"sessionId": s1})
                acp.request("session/close", {"sessionId": s2})
            finally:
                acp.close()
    finally:
        server.shutdown()
    return checks


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python ci_recursive_workspace_smoke.py PATH/TO/goblin-gdk", file=sys.stderr)
        return 2
    checks = run_checks(sys.argv[1])
    passed = sum(1 for v in checks.values() if v)
    print(json.dumps({"passed": passed, "total": len(checks), "checks": checks}, indent=2))
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
