# PTL-CGRT-01: checkable reasoning modules for PocketTl0n

**Status: proposal only.** CPU-first, offline synthetic pilot. No provider call, training, QPU run or deployment.

Keep the current row/column LDT/TRM architecture unchanged. The experiment changes the interface between a proposal and what the host accepts. Use [PocketTl0n PTL-05](https://github.com/MoralityLabAI/HybridTRMLDT/blob/963816b83f343c6469adc1cfe0d6bd64184a0e25/MCP/PocketTl0n/PTL05_REPORT.md) as the budgeted evidence reference and the [Lean-CGRT archive](https://github.com/MoralityLabAI/LoopedTransformers/blob/85eee03222ce7604819a5075031fe1f71a899a32/research/cgrt/README.md) as the native verification reference.

1. **Bundle checker first.** Given a frozen shortlist of public synthetic snippet IDs, typed evidence tags, source/version IDs, and integer token costs, check that a proposed subset meets a declared budget, covers all obligations, and respects source-diversity and freshness constraints. Separate `VERIFIED`, `REJECTED`, and `UNKNOWN`. Unknown tags and timeouts fail closed; timeout is not evidence of infeasibility. The checker guarantees conformance to supplied tags, not truth or semantic support.
2. **Branch and reconsider.** If the first stage adds value, let a bounded planner propose transitions in an explicit obligation graph. Check each transition against the deterministic relation, charge retries and backtracks, and compare to a cheap symbolic search. Do not give the proposer permissions to actuate tool side effects.
3. **Replayable receipts.** Bind statements to exact source versions, input bytes or public digests, rule set, and checker version. Invalidate cached receipts when a dependency changes. For the Lean leg, independently replay a standalone certificate for the same finite statement; a digest alone is not a proof and formalized finite checks do not certify open-ended reasoning.

## First comparison

Freeze disjoint synthetic roots with fresh, stale, duplicate, absent, and conflicting evidence. At identical shortlists and context budgets compare current selection plus audit-only, selection with the checked stop/backtrack rule, and a simple deterministic set-cover/constraint baseline with the same final check. Keep the comparison at evidence-level outcomes before claiming better generated answers. Report verified obligation coverage, false accepts and false rejects, abstentions, latency median/p95 including verification, and extra actions. Unit of inference is the task root. Replay the output and measure all failed cases. Do not train a router unless the symbolic layer establishes a useful failure boundary.

[Grover MCP](https://github.com/patrickdugan/QuantumBlot/tree/30d290db7df7b61d7e8748c6f868be36b471e543/experiments/grover_mcp_context) is an optional future candidate generator behind this same checker. It is not required to run or qualify this experiment.
