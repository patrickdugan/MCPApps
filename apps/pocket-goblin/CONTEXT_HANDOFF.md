# Pocket Goblin | Recovering an exact turn after compaction

**Finding.** A compact fact can guide the next step, yet omit the whitespace, precise wording or earlier answer needed to check a decision. Give the client an independent way to inspect a bounded portion of the original conversation. Keep eviction conditional on a successful handoff.

## What transfers from Prime

[Prime Agent’s runtime description](https://www.primeintellect.ai/blog/prime-agent) describes an append-only session history and programmatic access to older context from the kernel. The [INTELLECT-4 report, page 17](https://www.primeintellect.ai/papers/intellect-4.pdf#page=17) separates a fresh model context from continuing state. [Appendix G.4](https://www.primeintellect.ai/papers/intellect-4.pdf#page=43) describes reserving space, protecting key instructions during trimming and rejecting an invalid handoff. The [model card](https://huggingface.co/PrimeIntellect/INTELLECT-4) gives a finite window. Longer work depends on the surrounding runtime.

Pocket Goblin already has a configurable recent history, typed MCP memory, a selector and overflow retries. Two gaps were visible in [the ACP implementation before this change](https://github.com/patrickdugan/MCPApps/blob/57cfc79887e22168ad762c01ad581b5e03ad75d1/apps/pocket-goblin/src/acp.rs#L270-L337). The client could not page back through evicted text. Also, draining live turns before the MCP call meant a store error could discard the only live copy.

| State | What survives | How to use it |
| --- | --- | --- |
| Live conversation | Recent messages under the configured history policy | Automatic input to the next turn |
| Typed MCP store | Selected statements, references and provenance | Retrieve a compact packet relevant to the next question |
| Optional turn buffer | Exact assembled prompt and returned answer for retained completed turns | Explicit ACP read by session, turn and byte offset |

The buffer is host-side RAM. It never contributes a prompt part, triggers a model request or writes a new transcript file. A client can check a passage, then decide whether to quote a small part in a later question. Treat retrieved text as data. The existing typed store can still persist excerpts.

## Read a passage

Start the ACP process with e.g. `--history-turns 2 --recall-bytes 65536` alongside its normal settings. The default is zero. Check `initialize.result._meta.pocketGoblin.turnRecallBytes`. Save `result._meta.pocketGoblin.recall.turnIndex` from each successful prompt. The same object reports whether that turn fit, the oldest retained index and the sum of retained text bytes.

```json
{"jsonrpc":"2.0","id":8,"method":"session/read_turn","params":{"sessionId":"<session-id>","turnIndex":1,"field":"answer","offsetBytes":0,"limitBytes":512}}
```

Choose `prompt` or `answer`. Append each result’s `text` and pass `nextOffsetBytes` back as `offsetBytes` until it is null. Pages end on UTF-8 boundaries. The limit is 4 to 4096 bytes, default 4096. Invalid offsets fail. The byte limit covers text, excluding JSON escaping and container overhead.

[The buffer](src/acp/recall.rs) drops whole oldest turns until both the byte cap and 1024-entry limit hold. A single oversized turn is skipped without displacing earlier turns. Missing turns return `turn_unavailable`. After session close a new request gets `session_not_found`. Capacity applies per session. Disable retention for sensitive conversations. The feature provides no restart recovery, tool-output archive, attachment store or automatic model access.

## Commit the handoff before dropping the source

[All ACP compaction paths](src/acp.rs) retain the live prefix through the MCP call and local audit. A memory backend must acknowledge the matching `session_id`, `turn_range` and `source_turns`. A failed post-turn handoff also removes the pending, undelivered turn. Acknowledgement checks scope and count, not semantic completeness. A remote write may have succeeded before an audit or transport failure. External backends should deduplicate repeated requests.

## Reproduce

From `apps/pocket-goblin` with Rust and Python 3, run

```sh
cargo test --locked --lib --bin goblin-gdk
cargo build --locked --bin goblin-gdk
python3 ci_compaction_smoke.py "${CARGO_TARGET_DIR:-target}/debug/goblin-gdk"
```

The local run passed 26 Rust tests and all 27 [scripted checks](ci_compaction_smoke.py). The fixture made the store unreadable during a handoff, restored it and successfully retried the same live prefix. With zero live history it recovered a multi-page Unicode prompt exactly while the next provider request omitted the old text. Cross-session and post-close reads failed. These are transport and retention checks using a loopback stub. They measure neither model accuracy nor token savings on real tasks.
