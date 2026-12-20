"""Exercise pockettl0n-gdk with a scripted stdio packer and loopback provider.

Run this file with the path to the binary. Only Python's standard library is needed.
The toy tokenizer counts UTF-8 bytes. Its purpose is to detect request mismatches.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PIN, CITED, HIDDEN = ("a" * 64, "b" * 64, "c" * 64)
SNAPSHOT = "synthetic-v1"


def pack(args: dict) -> dict:
    case = args["query"]
    budget = args["initial_budget_tokens"]
    assert budget == args["max_budget_tokens"]
    assert args["snapshot"] == SNAPSHOT and args["mandatory_ids"] == [PIN]
    assert args["session_id"] == "fixture"
    expanding = case in {"expand", "lost_verified"}
    if expanding and budget > 8192:
        assert args["protected_ids"] == [CITED]
    ids = [PIN, CITED]
    if case == "lost_verified" and budget == 12288:
        ids.remove(CITED)
    if case == "dropped" and budget < 8192:
        ids.remove(PIN)
    clipped = [PIN] if case == "clipped" and budget < 8192 else []
    threshold = 12288 if expanding else 4096
    overflow = budget > threshold or case == "exhausted"
    text = f"budget={budget} " + " ".join(ids) + ("ζ" * 1000 if overflow else " visible")
    return {
        "snapshot": "changed" if case == "changed" and budget < 8192 else SNAPSHOT,
        "packet_text": f"<untrusted_research_evidence>{text}</untrusted_research_evidence>",
        "selected_ids": ids,
        "preserved_prefix_ids": [PIN],
        "clipped_ids": clipped,
        "visible_spans": {k: {"is_clipped": k in clipped} for k in ids},
    }


def serve_mcp() -> None:
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        result = {}
        if request["method"] == "tools/call":
            tool = request["params"]["name"]
            args = request["params"]["arguments"]
            if tool == "corpus_status":
                data = {"snapshot": SNAPSHOT}
            elif tool == "expand_context":
                data = pack(args)
            else:
                assert tool == "verify_citation" and args["chunk_id"] == CITED
                data = {"snapshot": SNAPSHOT, "chunk_id": CITED, "verified": True, "is_superseded": False}
            result = {"structuredContent": data}
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            self.server.templates.append(body["messages"])
            result = {"prompt": "\n".join(m["content"] for m in body["messages"])}
        elif self.path == "/tokenize":
            count = len(body["content"].encode())
            self.server.counts.append(count)
            result = {"tokens": [0] * count}
        elif self.path == "/v1/chat/completions":
            messages = body["messages"]
            self.server.calls.append((messages, self.server.templates[-1], self.server.counts[-1]))
            task = messages[-1]["content"]
            answer = HIDDEN if task == "hidden" else CITED
            if task in {"expand", "lost_verified"} and len(self.server.calls) == 1:
                answer += " NEEDS_MORE_CONTEXT"
            result = {
                "id": "stub", "object": "chat.completion", "model": "scripted",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": self.server.counts[-1], "completion_tokens": 1},
            }
        else:
            self.send_error(404)
            return
        data = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def check(binary: Path, root: Path, server: ThreadingHTTPServer) -> None:
    def run(case: str, limit: int, calls: int, error: str = "") -> dict:
        server.templates, server.counts, server.calls = [], [], []
        command = [
            str(binary), "--task", case, "--db", "fixture", "--pin-id", PIN,
            "--base-url", f"http://127.0.0.1:{server.server_port}/v1/", "--model", "scripted",
            "--max-context", "2048", "--output-reserve", "256", "--reasoning-reserve", "128",
            "--safety-margin", "64", "--max-repacks", str(limit), "--session-id", "fixture",
            "--python", sys.executable, "--cwd", str(root),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        if error:
            assert result.returncode and error in result.stderr, (case, result.stderr)
        else:
            assert result.returncode == 0, (case, result.stderr)
        assert len(server.calls) == calls, (case, len(server.calls))
        for messages, measured, count in server.calls:
            assert messages == measured, (messages, measured)
            assert count <= 1600 and messages[-1]["content"] == case
            assert PIN in messages[0]["content"]
        return {} if error else json.loads(result.stdout)

    fits = run("fit", 1, 1)
    assert fits["final_budget_tokens"] == 4096 and fits["stop_reason"] == "complete"
    assert fits["repacks"][0]["rejected_budget"] == 8192
    assert len(server.counts) == 2 and server.counts[0] > 1600
    print("Initial shrink", server.counts, "one completion")

    expanded = run("expand", 1, 2)
    assert [r["budget_tokens"] for r in expanded["expansions"]] == [8192, 12288]
    assert expanded["repacks"][0]["protected_count"] == 1
    assert expanded["repacks"][0]["rejected_budget"] == 16384
    assert expanded["citation_verifications"][0]["verified"]
    assert len(server.counts) == 3 and server.counts[1] > 1600
    print("Expansion with a verified citation", server.counts, "two completions")

    hidden = run("hidden", 1, 1)
    assert hidden["citation_verifications"][0]["status"] == "outside_current_packet"
    assert hidden["protected_ids_count"] == 0 and hidden["stop_reason"] == "context_limit"
    assert hidden["expansions"][0]["requested_expansion"] and not hidden["expansions"][0]["triggered_expansion"]
    run("lost_verified", 1, 1, "required evidence")
    run("fit", 0, 0, "preflight rejected")
    run("exhausted", 2, 0, "after 2 repacks")
    assert len(server.counts) == 3
    run("changed", 1, 0, "snapshot mismatch")
    run("dropped", 1, 0, "required evidence")
    run("clipped", 1, 0, "required evidence")
    print("All nine context cases passed")


if __name__ == "__main__":
    if __spec__ is not None and __spec__.name == "MCP.PocketTl0n.server":
        serve_mcp()
    else:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # The CLI launches python -m MCP.PocketTl0n.server in the supplied backend root.
            module = root / "MCP" / "PocketTl0n"
            module.mkdir(parents=True)
            (module.parent / "__init__.py").touch()
            (module / "__init__.py").touch()
            shutil.copyfile(__file__, module / "server.py")
            with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as httpd:
                threading.Thread(target=httpd.serve_forever, daemon=True).start()
                try:
                    check(Path(sys.argv[1]).resolve(), root, httpd)
                finally:
                    httpd.shutdown()
