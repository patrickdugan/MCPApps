# MCP-08A: Context economics

CPU fixture and verifier port of [HybridTRMLDT MCP-08A](https://github.com/MoralityLabAI/HybridTRMLDT/tree/c4293c966319a759c97e9275efcf93ae08f96105/MCP/mcp08). This is the A-stage test harness only. No model calls, GPU run, weights, generated evaluation rows, or downstream MCP-08B–F results were imported.

- [Specification](mcp08/SPEC.md)
- [Frozen manifest](mcp08/manifest.json)
- [Fixtures](mcp08/fixtures.py) and [verifiers](mcp08/verifiers.py)
- [CPU regression tests](mcp08/test_mcp08.py)
- [Live XDNA2 NPU Goose ACP memory evaluation](ACP_MEMORY_EVAL_NPU.md) and [scrubbed receipts](acp_memory_eval_npu_receipts.json) (`recent_only` vs `typed_recall` vs experimental `typed_looped` via `apps/pocket-goblin/mcp08_acp_memory_eval.py`)

From the repo root, using Python 3.10+ and Node.js on PATH:

```sh
cd experiments/mcp08-context-economics
python -m unittest mcp08.test_mcp08 -v
```

Run the bundled fixture suite only on a trusted process. The Arena Architect Node VM is **not** a security boundary for untrusted JavaScript; run independently sandboxed if evaluating external submissions. Do not give a model the verifier witness objects or include them in retrieval corpora.

The file map in [SOURCE_MAP.tsv](../../SOURCE_MAP.tsv) pins all seven upstream files. The package spec, manifest, fixture generator and exports are exact copies. Imports, Node lookup and the test command were localized; the fixture data, scoring and gates were not changed. The import adds no license grant beyond the original source's terms.
