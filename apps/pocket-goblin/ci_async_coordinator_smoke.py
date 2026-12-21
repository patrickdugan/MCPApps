"""End-to-end ACP smoke test for PG-RWS-03 async background coordinator & host revalidation."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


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
    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="pg-rws03-async-") as td:
        tmp = Path(td)
        audit = tmp / "audit.jsonl"
        acp = AcpClient([binary, "--acp", "--no-packet", "--audit-log", str(audit)])
        try:
            init = acp.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
            meta = init["result"]["_meta"]["pocketGoblin"]
            checks["async_coordinator_default_off"] = (meta.get("asyncCoordinatorDefault") is False)

            s1 = acp.request("session/new", {"cwd": str(tmp)})["result"]["sessionId"]
            s2 = acp.request("session/new", {"cwd": str(tmp)})["result"]["sessionId"]

            acp.request("workspace/init", {
                "sessionId": s1, "task_id": "t-async", "active_goal": "Check prod policy", "target_env": "prod",
                "unresolved_claims": [{"claim_id": "c1", "text": "retry"}],
                "evidence": [
                    {"evidence_id": "ev_live", "excerpt": "retry=5", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
                    {"evidence_id": "ev_stale", "excerpt": "retry=2", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
                    {"evidence_id": "ev_blk", "excerpt": "secret", "provenance": {"status": "active", "authority": "prod_policy", "rights": "blocked_missing_rights", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
                ],
            })

            j1 = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "t-async"})["result"]
            checks["submit_read_only_no_tools"] = (j1["accepted"] is True and j1["read_only"] is True and j1["can_execute_tools"] is False)

            j2 = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "t-async"})["result"]
            checks["one_in_flight_enforced"] = (j2["accepted"] is False and j2["status"] == "busy_in_flight")

            cross = acp.request("workspace/coordinator_consume", {
                "sessionId": s2, "taskId": "t-async", "snapshot_revision": 1, "ranked_evidence_ids": ["ev_live"],
            })
            checks["cross_session_consume_denied"] = (cross.get("error", {}).get("data", {}).get("category") == "workspace_not_found")

            sup = acp.request("workspace/coordinator_consume", {
                "sessionId": s1, "taskId": "t-async", "job_id": j1["job_id"], "snapshot_revision": 1, "ranked_evidence_ids": ["ev_stale"],
            })["result"]
            checks["superseded_packet_dropped"] = (sup["accepted"] is False and sup["status"] == "dropped_unauthorized" and sup["fallback_to_cheap"] is True)

            j3 = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "t-async"})["result"]
            blk = acp.request("workspace/coordinator_consume", {
                "sessionId": s1, "taskId": "t-async", "job_id": j3["job_id"], "snapshot_revision": 1, "ranked_evidence_ids": ["ev_blk"],
            })["result"]
            checks["blocked_rights_packet_dropped"] = (blk["accepted"] is False and blk["status"] == "dropped_unauthorized")

            j4 = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "t-async"})["result"]
            late = acp.request("workspace/coordinator_consume", {
                "sessionId": s1, "taskId": "t-async", "job_id": j4["job_id"], "snapshot_revision": 1, "late": True, "ranked_evidence_ids": ["ev_live"],
            })["result"]
            checks["late_packet_dropped_no_wait"] = (late["accepted"] is False and late["status"] == "dropped_late" and late["fallback_to_cheap"] is True)

            j5 = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "t-async"})["result"]
            ok = acp.request("workspace/coordinator_consume", {
                "sessionId": s1, "taskId": "t-async", "job_id": j5["job_id"], "snapshot_revision": j5["snapshot_revision"],
                "ranked_evidence_ids": ["ev_live"], "recommended_module": "trm_stab_molt_ldt",
                "deadline_ms": 4000, "estimated_ms": 153, "blocking_llm": False,
            })["result"]
            checks["trm_stab_molt_ldt_accepted_under_4s"] = (
                ok["accepted"] is True and ok["status"] == "accepted" and ok["fallback_to_cheap"] is False
            )

            j5b = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "t-async"})["result"]
            blk_llm = acp.request("workspace/coordinator_consume", {
                "sessionId": s1, "taskId": "t-async", "job_id": j5b["job_id"], "snapshot_revision": j5b["snapshot_revision"],
                "ranked_evidence_ids": ["ev_live"], "recommended_module": "rules",
                "deadline_ms": 4000, "estimated_ms": 18400, "blocking_llm": True,
            })["result"]
            checks["blocking_llm_rejected_at_4s_deadline"] = (
                blk_llm["accepted"] is False and blk_llm["status"] == "dropped_late" and blk_llm["fallback_to_cheap"] is True
            )

            j5c = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "t-async"})["result"]
            nan_llm = acp.request("workspace/coordinator_consume", {
                "sessionId": s1, "taskId": "t-async", "job_id": j5c["job_id"], "snapshot_revision": j5c["snapshot_revision"],
                "ranked_evidence_ids": ["ev_live"], "recommended_module": "rules",
                "deadline_ms": 4000, "estimated_ms": 37520, "blocking_llm": False,
            })["result"]
            checks["over_deadline_ms_rejected_at_4s_deadline"] = (
                nan_llm["accepted"] is False and nan_llm["status"] == "dropped_late" and nan_llm["fallback_to_cheap"] is True
            )

            j6 = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "t-async"})["result"]
            acp.request("workspace/step", {"sessionId": s1, "taskId": "t-async", "action": "reuse_evidence", "claim_id": "c1", "evidence_ids": ["ev_live"]})
            stale = acp.request("workspace/coordinator_consume", {
                "sessionId": s1, "taskId": "t-async", "job_id": j6["job_id"], "snapshot_revision": j6["snapshot_revision"],
                "ranked_evidence_ids": ["ev_live"],
            })["result"]
            checks["stale_revision_dropped"] = (stale["accepted"] is False and stale["status"] == "dropped_stale" and stale["fallback_to_cheap"] is True)

            ops = [json.loads(ln)["op"] for ln in audit.read_text(encoding="utf-8").splitlines() if ln.strip()]
            checks["audit_logs_coordinator_ops"] = ("workspace_coordinator_submit" in ops and "workspace_coordinator_consume" in ops)

            acp.request("session/close", {"sessionId": s1})
            acp.request("session/close", {"sessionId": s2})
        finally:
            acp.close()
    return checks


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python ci_async_coordinator_smoke.py PATH/TO/goblin-gdk", file=sys.stderr)
        return 2
    checks = run_checks(sys.argv[1])
    passed = sum(1 for v in checks.values() if v)
    print(json.dumps({"passed": passed, "total": len(checks), "checks": checks}, indent=2))
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
