"""Real GDK binary -> loopback OpenAI mock -> typed tool -> second model request."""
import argparse
import json
import os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import subprocess
import sys
import tempfile
import threading

APP = Path(__file__).resolve().parents[1]
FINAL = "Mock provider received the DataGoblin NPU evidence."


class Server(ThreadingHTTPServer):
    daemon_threads = True
    requests = None
    errors = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send_json({"object": "list", "data": [{"id": "gpt-4o-mini", "object": "model",
                                                       "created": 1, "owned_by": "mock"}]})

    def do_POST(self):
        try:
            assert self.path.rstrip("/").endswith("/chat/completions"), self.path
            length = int(self.headers["Content-Length"])
            assert length < 1_000_000
            req = json.loads(self.rfile.read(length))
            self.server.requests.append(req)
            messages = req["messages"]
            tool_results = [m for m in messages if m.get("role") == "tool"]
            common = {"id": "chatcmpl-mock", "created": 1, "model": "gpt-4o-mini"}
            if not tool_results:
                tools = req.get("tools", [])
                names = [t["function"]["name"] for t in tools]
                assert names == ["npu_qualification_evidence"], names
                call = {"id": "call_selfmodel", "type": "function",
                        "function": {"name": names[0], "arguments": "{}"}}
                message = {"role": "assistant", "content": None, "tool_calls": [call]}
                deltas = [{"role": "assistant"}, {"tool_calls": [dict(call, index=0)]}]
                reason = "tool_calls"
            else:
                payload = json.dumps(tool_results)
                assert "datagoblin.goose.xdna.v1" in payload, payload[:500]
                assert "offline_packet_pass" in payload, payload[:500]
                message = {"role": "assistant", "content": FINAL}
                deltas = [{"role": "assistant"}, {"content": FINAL}]
                reason = "stop"
            usage = {"prompt_tokens": 100, "completion_tokens": 15, "total_tokens": 115}
            if req.get("stream"):
                chunks = [dict(common, object="chat.completion.chunk",
                               choices=[{"index": 0, "delta": d, "finish_reason": None}])
                          for d in deltas]
                chunks.append(dict(common, object="chat.completion.chunk",
                                   choices=[{"index": 0, "delta": {}, "finish_reason": reason}]))
                chunks.append(dict(common, object="chat.completion.chunk", choices=[], usage=usage))
                body = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
                body = body.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_json(dict(common, object="chat.completion", usage=usage,
                                    choices=[{"index": 0, "message": message, "finish_reason": reason}]))
        except Exception as exc:
            self.server.errors.append(repr(exc))
            self.send_error(400, "mock assertion failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp, Server(("127.0.0.1", 0), Handler) as server:
        server.requests, server.errors = [], []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            root = Path(tmp)
            evidence = root / "evidence.json"
            evidence.write_text(json.dumps({"schema": "datagoblin.goose.xdna.v1",
                "scope": "synthetic_kernel_qualification", "test_fixture": True,
                "package": {"test_fixture": True}, "records": [{"design": "tile64",
                "target": "npu2_4col", "classification": "offline_packet_pass"}]}))
            env = dict(os.environ, OPENAI_API_KEY="mock-only", GOOSE_NPU_MODEL="gpt-4o-mini",
                       GOOSE_NPU_BASE_URL=f"http://127.0.0.1:{server.server_port}", NO_PROXY="127.0.0.1")
            result = subprocess.run([str(args.binary.resolve()), str(evidence), str(root / "runs"),
                                     "Use npu_qualification_evidence and inspect the NPU offline receipt."],
                                    env=env, capture_output=True, text=True, timeout=110)
            print(result.stdout, result.stderr, sep="\n")
            assert not server.errors, server.errors
            assert result.returncode == 0, result.returncode
            assert len(server.requests) == 2, len(server.requests)
            assert FINAL in result.stdout
            logs = list((root / "runs").glob("*.jsonl"))
            assert len(logs) == 1
            records = [json.loads(line) for line in logs[0].read_text().splitlines()]
            assert records[0]["type"] == "created"
            assert records[0]["evidence"] == json.loads(evidence.read_text())
            assert sum(r["type"] == "message" for r in records) >= 3
            assert any(r["type"] == "usage" for r in records), records
            print(json.dumps({"status": "passed", "provider_requests": len(server.requests),
                              "receipt_records": len(records), "synthetic_provider": True}))
        finally:
            server.shutdown()
            thread.join(timeout=5)


if __name__ == "__main__":
    main()
