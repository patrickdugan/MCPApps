# PocketTl0n | Fitting research evidence into the next window

**Result.** In a synthetic 27-chunk corpus, the pinned research backend produced a prompt measuring 1,452 units against a 512-unit allowance. Two smaller retrieval requests brought it to 312. The mandatory source survived in full, its identifier verified, and only the fitting prompt reached the scripted completion endpoint. The fixture counts whitespace-separated words. These numbers describe a reproducible control-flow test, not a production tokenizer or a measured improvement in answer quality.

## What transfers from Prime

[Prime Agent](https://www.primeintellect.ai/blog/prime-agent) keeps earlier material addressable outside the immediate conversation. The [INTELLECT-4 report, page 17](https://www.primeintellect.ai/papers/intellect-4.pdf#page=17) describes continuing a task with a handoff while the underlying workspace survives. [Appendix G.4](https://www.primeintellect.ai/papers/intellect-4.pdf#page=43) protects instructions and the task during progressive trimming, reserves capacity and stops when the handoff fails. The [model card](https://huggingface.co/PrimeIntellect/INTELLECT-4) describes a finite model window.

For research, the durable source is an immutable corpus. A small set of chunk IDs lets the packer retrieve primary evidence again. Use the existing retrieval engine to select whole records. Carry the question and references between attempts without asking a model to rewrite the source or retaining its exploratory reasoning.

| Prime mechanism | PocketTl0n implementation |
| --- | --- |
| Addressable history outside the active prompt | Snapshot, session and chunk IDs with source-level citation checks |
| Space reserved before generating a handoff | Existing output, reasoning and safety reserves applied to every rendered candidate |
| Progressive trimming with protected content | Ask the packer to rebuild at a smaller budget, check pins, then measure again |
| Explicit stop when recovery fails | Bounded retries and an error before sending an unfit packet for completion |

## Admission and expansion

The [Rust CLI](../pocket-goblin/src/bin/pockettl0n_gdk.rs) already expanded retrieval when an answer needed more evidence. Previously, [a failed size check ended the run](https://github.com/patrickdugan/MCPApps/blob/57cfc79887e22168ad762c01ad581b5e03ad75d1/apps/pocket-goblin/src/bin/pockettl0n_gdk.rs#L697-L728). The new option `--max-repacks N` permits up to eight smaller retrievals across the entire invocation. Zero preserves immediate rejection of an oversized prompt. A positive limit requires evidence retrieval and exact preflight.

1. Compute the input allowance as the smaller of `max_budget` and `max_context − output_reserve − reasoning_reserve − safety_margin`. Build the same system text for measurement and inference. Call the endpoint’s template renderer and tokenizer with the task included.
2. If the candidate is too large, choose the integer midpoint between the last admitted retrieval budget and the rejected one. Start with a lower bound of zero. With no integer strictly between the bounds, stop. The retrieval budget and measured prompt size are different quantities.
3. Keep the snapshot, question, session and explicit pins fixed. During repacking also retain the reported preserved prefix and protected cited IDs. Check the selection and clipping metadata. Reject a missing or clipped required chunk, empty evidence, changed snapshot or exhausted retry budget. Each rejected packet costs retrieval and preflight work, but no completion.
4. Verify citations against the admitted packet. An ID outside it receives `outside_current_packet` even if it exists elsewhere in the corpus. Require matching snapshot and ID in the verification reply. With repacking enabled, promote up to six verified, non-superseded citations per answer. A later expansion cannot revisit an already rejected budget.
5. Inspect `repacks`, `expansions`, `stop_reason` and `citation_verifications`. A request for more evidence can end at a context or expansion limit. The receipt distinguishes a requested expansion from one actually started. A completed run alone says nothing about the truth of an answer.

## Evidence

The [pinned backend smoke test](../pocket-goblin/pockettl0n_smoke.py) used a 1,024-unit context, with 256 for output, 128 for reasoning and 128 for safety. The toy server’s template and tokenizer returned the following measurements for the larger corpus.

| Requested retrieval budget | Measured prompt | Action |
| ---: | ---: | --- |
| 4,096 | 1,452 | Request smaller packet |
| 2,048 | 654 | Request smaller packet |
| 1,024 | 312 | Admit one completion and verify the pinned ID |

The [independent nine-case test](ci_context_handoff.py) uses a byte-counting fixture. It compares the actual messages submitted for completion with the measured messages. One case admits 8,192, rejects a 16,384 expansion and fits at 12,288 while keeping a verified source. Other cases cover the default rejection, exhausted retries, snapshot drift, missing and clipped pins, a lost verified source and a citation outside the current packet.

## Reproduce

From `apps/pocket-goblin`, run the first three commands with Rust and Python 3. The last command additionally needs the [pinned research backend](https://github.com/MoralityLabAI/HybridTRMLDT/tree/c4397c07db5eec465e9c799f98cadaa8539625f4/MCP/PocketTl0n) and its dependencies. Set `POCKETTL0N_ROOT` to the checkout directory containing `MCP/`.

```sh
cargo test --locked --bin pockettl0n-gdk
cargo build --locked --bin pockettl0n-gdk
python3 ../pockettl0n/ci_context_handoff.py "${CARGO_TARGET_DIR:-target}/debug/pockettl0n-gdk"
python3 pockettl0n_smoke.py "${CARGO_TARGET_DIR:-target}/debug/pockettl0n-gdk"
```

## Limits

Preflight depends on the configured renderer matching the provider. The packer’s selection, span and clipping metadata are trusted. An ID check does not establish that a claim follows from its source. The backend can update cache and session state even on a rejected retrieval. For controlled comparisons use disposable sessions. The midpoint rule bounds effort and can miss a feasible packet. No external inference, model training, autonomous subagents or corpus uploads were used in these tests.
