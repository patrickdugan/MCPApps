# goblin-gdk: a Goose GDK app with compact MCP context

`goblin-gdk` is a Rust app built on the Goose Development Kit (GDK), from [`goose-agent`](https://crates.io/crates/goose-agent) and [`goose-providers`](https://crates.io/crates/goose-providers), pinned at `0.1.0-alpha.14`. It assembles a `goose-agent` state machine with two steps:

1. `CompactContextOperation`, a GDK `Operation`, contributes one prompt part named `retrieved_code_context`. Its content is the compact packet returned by the Data Goblin MCP server ([`MCP/mcp03/goblin_server.py`](../mcp03/goblin_server.py)). The server runs a small local router over the repository's code MCP surface (search, layered index, symbol reads, certified exclusions) and returns only a token-budgeted packet.
2. `InferenceRunner` sends the conversation and the collected prompt parts to an OpenAI-compatible endpoint through `goose-providers`' `OpenAiCompatibleProvider`.

The goblin server is spoken to over stdio JSON-RPC (MCP `2025-06-18`). `--no-packet` runs the same machine without the operation's contribution, so a pair of runs isolates what the packet adds to provider input tokens.

## Build and run

```bash
cargo build --release
python -m MCP.mcp02.hf_server --model-dir SNAPSHOT --served-name qwen2.5-0.5b-instruct --port 8093 \
    --device cpu --dtype float32 &   # or any loopback OpenAI-compatible server
./target/release/goblin-gdk --repo /path/to/python/repo --task-file issue.txt \
    --base-url http://127.0.0.1:8093/v1/ --model qwen2.5-0.5b-instruct --budget 2048 \
    --python python3 --goblin-cwd /path/to/HybridTRMLDT
./target/release/goblin-gdk --task-file issue.txt --no-packet --base-url http://127.0.0.1:8093/v1/ --model qwen2.5-0.5b-instruct
```

`MCP/mcp02/hf_server.py` serves a local Transformers checkpoint on loopback with exact token usage. The app prints one JSON receipt:

- the answer;
- `provider_input_tokens` and `provider_output_tokens`;
- the goblin packet accounting: packet tokens, the tokens the router read locally, tool calls, router name and FLOPs;
- retrieval and inference seconds.

Set `MCP03_ROUTER_CHECKPOINT` in the goblin server's environment to swap the BM25 control for a trained looped, TRM, TRM+LDT or HRM router.

## Titan: Pocket Goblin as a TitanAgent squad member

[TitanAgent](https://wchung.tw/blog/20260511-openab-en) is Blake Hung's agent squad. Each member is an Agent Client Protocol ([ACP](https://agentclientprotocol.com)) command bridged into Discord by [OpenAB](https://github.com/openabdev/openab). Tasks are routed to members by role, each member works in its own `.agents/<name>/` area, and every operation is recorded in a shared audit log. `goblin-gdk --acp` makes Pocket Goblin one of those commands. It fits the read-only scout role: it answers code questions over the shared source tree from a token-budgeted Data Goblin packet, using a local model.

```bash
./target/release/goblin-gdk --acp --agent-name goblin --repo /workspace/src \
    --base-url http://127.0.0.1:8093/v1/ --model qwen2.5-0.5b-instruct --budget 2048 \
    --python python3 --goblin-cwd /path/to/HybridTRMLDT \
    --history-turns 6 --audit-log /workspace/shared/audit-log/goblin.jsonl
```

[`titan/openab.toml`](titan/openab.toml) is the matching OpenAB config. Run it with `openab run -c titan/openab.toml`. Pocket Goblin speaks ACP protocol version 1 as newline-delimited JSON-RPC 2.0 on stdio, the frames OpenAB's `AcpConnection` sends:

| ACP frame | Pocket Goblin |
|---|---|
| `initialize` | `protocolVersion` 1, `agentInfo.name` from `--agent-name`, `loadSession: false`, no auth methods |
| `session/new` `{cwd, mcpServers}` | a session over `--repo`, or over `cwd` if no repo is pinned (it must be an absolute directory). Client MCP servers are not attached; context comes from the goblin server. |
| `session/prompt` | one GDK turn over the session's conversation. The packet is a `tool_call` of kind `search`, then a `tool_call_update` with the packet accounting as `rawOutput`. When `--memory-store` (or `--memory-mcp-cmd`) is configured, compacted MCP memory is recalled into `compacted_session_memory`, and evicted overflow turns are automatically compacted & sorted into the MCP (`tool_call` + `tool_call_update`). The answer is one `agent_message_chunk`. The result holds `stopReason: end_turn`, provider `usage`, and the turn receipt under `_meta.pocketGoblin`. |
| `session/compact` | on-demand recent-context compaction (`{sessionId, keepRecent?, budgetTokens?}`): sorts older session turns into typed MCP buckets (`decisions`, `constraints`, `tasks`, `code_refs`, `facts`, `episodes`) and returns `{compacted, compactedTurns, keptTurns, compaction}`. |
| `session/cancel` | stops retrieval or inference and answers the prompt with `stopReason: cancelled`. The cancelled turn is not kept in the history. |
| `session/close`, `session/end` | drops the session |
| anything else | JSON-RPC error -32601 |

- **History & MCP compaction:** a session keeps its last `--history-turns` completed turns (default 6). Each prompt gets a fresh packet for its own text. With `--memory-store PATH` (or `--memory-mcp-cmd PROGRAM`), turns aging out of `--history-turns` (and turns selected by `session/compact`) are extracted, deduplicated, and sorted into typed MCP memory buckets instead of being dropped, then recalled on future turns within `--memory-budget` (default 1024 tokens).
- **Errors:** a failure carries a stable `error.data.category`: `invalid_params`, `session_not_found`, `retrieval_error`, `compaction_error`, `provider_error` or `audit_log_error`.
- **Audit log:** `--audit-log` appends one JSON line per retrieval (`op: retrieve`, `path`, packet tokens, router), compaction (`op: compact`, turns/tokens/bucket counts/revision), memory recall (`op: memory_query`), and inference (`op: infer`, `model`, tokens). Each line carries `ts`, `agent`, `session` and `status` (`ok`, `failed` or `cancelled`). If the log cannot be written, the turn fails.
- **Process model:** one goblin server (and, when enabled, one MCP memory-compaction server) per agent process, shared by its sessions. The server is restarted after a failed or cancelled call. Stdout carries protocol frames only.

## Recent-context compaction into MCP

For exact text after a turn leaves the prompt, see [the context handoff report](CONTEXT_HANDOFF.md).
ACP clients can opt into a per-session RAM buffer with `--recall-bytes N` and page through
completed prompts and answers with `session/read_turn`. The default is zero.

`goblin-gdk` ships a built-in stdio MCP server (`2025-06-18`) and CLI workflow that extracts statements from recent conversation context, classifies and sorts them into six canonical buckets (`decisions`, `constraints`, `tasks`, `code_refs`, `facts`, `episodes`), deduplicates by deterministic content fingerprint, persists atomically to `--memory-store PATH`, and serves token-budgeted packets back over MCP:

| MCP tool | Purpose |
| --- | --- |
| `compact_recent_context` | Extract, classify, deduplicate, and sort recent `turns`, `messages`, or `text` into typed MCP buckets. |
| `sort_context_items` | Insert pre-classified items directly into typed MCP buckets with deterministic deduplication. |
| `query_compacted_context` | Retrieve a token-budgeted Markdown packet of relevant sorted items (filterable by `buckets` and `session_id`). |
| `compacted_memory_status` | Inspect store revision, per-bucket counts, total tokens, and recent compaction receipts. |

```bash
# 1. Run as a standalone stdio MCP server (for Goose, TitanAgent, or any MCP client)
./target/release/goblin-gdk --memory-mcp --memory-store ./pocket-goblin-memory.json

# 2. Compact and sort a recent transcript file (JSON, JSONL, or User:/Assistant: text) into the MCP
./target/release/goblin-gdk --compact-context recent_chat.txt --memory-store ./pocket-goblin-memory.json \
    --keep-recent 2 --session-id sprint-1 --task "KV cache decision"

# 3. Enable automatic overflow compaction + recall + on-demand `session/compact` in ACP mode
./target/release/goblin-gdk --acp --agent-name goblin --repo /workspace/src \
    --history-turns 6 --memory-store /workspace/.agents/goblin/memory.json --memory-budget 1024 \
    --audit-log /workspace/shared/audit-log/goblin.jsonl

# End-to-end compaction smoke test (direct MCP server, CLI compaction, and ACP overflow + recall)
python apps/pocket-goblin/ci_compaction_smoke.py apps/pocket-goblin/target/debug/goblin-gdk

# Live MCP-08A 3-arm ACP benchmark (recent_only vs typed_recall vs experimental --memory-selector looped)
python apps/pocket-goblin/mcp08_acp_memory_eval.py --binary apps/pocket-goblin/target/debug/goblin-gdk \
    --base-url http://127.0.0.1:8091/v1/ --model qwen2.5-it:3b --split pilot --roots-per-env 3
```

**Recall selector policy:** `--memory-selector typed` is the default shipped recall mode (single-pass lexical + bucket priority + salience + recency, strict rendered-byte token cap). `--memory-selector looped --selector-loops 3` is an opt-in experimental recurrent working-set selector that adds pairwise temporal supersession/completed-task inhibition and multi-hop entity bridging. See [ACP_MEMORY_EVAL_NPU.md](../../experiments/mcp08-context-economics/ACP_MEMORY_EVAL_NPU.md) for the live XDNA2 NPU Goose ACP evaluation.

[`ci_acp_smoke.py`](ci_acp_smoke.py) checks the whole contract end to end. It sends OpenAB's frames to the binary, uses a scripted OpenAI-compatible endpoint, and runs four turns on this repository, cancelling one of them during inference:

```bash
python MCP/goose_gdk_app/ci_acp_smoke.py target/release/goblin-gdk
```

## receipt-goblin

The crate's second binary, `receipt-goblin`, checks a write-up's numeric claims against the JSON receipts they came from, using the Receipt Goblin MCP server ([`MCP/receipt_goblin`](../receipt_goblin)). Its state machine puts a certify `Operation` ahead of the packet operation and `InferenceRunner`. The certify step runs after the model links a claim to a packet leaf. It asks once for a repair when the answer names no leaf, and otherwise has the server compare the claimed number with the leaf's value. Its MCP client is the library module `src/mcp.rs`. [`receipt_smoke.py`](receipt_smoke.py) runs it in CI against a scripted endpoint and checks verdicts, the repair path, blind packets and resume.
