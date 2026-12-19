# MCPApps

Home for Goose GDK applications and small, checkable reasoning modules. These source snapshots came from [DataGoblin at `94c7a4a`](https://github.com/MoralityLabAI/DataGoblin/tree/94c7a4a8b3048c09cba0d447e1be45ed7dca8f7b); DataGoblin remains the backend and historical evidence store for its modules. The Pocket Goblin app itself comes from [HybridTRMLDT](https://github.com/MoralityLabAI/HybridTRMLDT/tree/c4397c07db5eec465e9c799f98cadaa8539625f4/MCP/goose_gdk_app). See [the file-level source map](SOURCE_MAP.tsv).

| Folder | What is here | What stays upstream |
| --- | --- | --- |
| [DataGoblin GDK](apps/datagoblin-gdk/gdk/) | Goose CLI, readout tools and skill definitions | DataGoblin Python backend, recipes, data and execution policy |
| [XDNA NPU](apps/xdna-npu/) | Read-only qualification console, receipt bridge, loopback mocks | Native HRX backend, device captures and checkpoints; see [DataGoblin #243](https://github.com/MoralityLabAI/DataGoblin/pull/243) |
| [Lean Goose](apps/lean-goose/) | Lean rollout adapter and small verification fixtures | Model provider, Lean toolchain, research checkout and receipts; see [DataGoblin #44](https://github.com/MoralityLabAI/DataGoblin/pull/44) |
| [Pocket Goblin](apps/pocket-goblin/) | Actual Rust Goose app: `goblin-gdk` (including recent-context compaction & typed sorting into MCP via `--memory-mcp`, `--compact-context`, and ACP `session/compact`), `receipt-goblin`, `pockettl0n-gdk` (including [`weight-space-index`](https://github.com/patrickdugan/weight-space-index) `.moipatch`/`.moimem` inspection, hot-swap, CDN, and 22-tool WSI MCP interop), plus smoke scripts and a Titan/OpenAB example | Retrieval server, model provider, corpora and external tooling remain dependencies. Example configuration is not deployed. |
| [PocketTl0n adapter & WSI interop](apps/pockettl0n/) | DataGoblin research-memory skill adapters, `pockettl0n_wsi` interop package & federated MCP `2025-06-18` stdio bridge for [`weight-space-index`](https://github.com/patrickdugan/weight-space-index), and unit/live interop tests | Full [PocketTl0n/Goblin implementation](https://github.com/MoralityLabAI/HybridTRMLDT/tree/c4397c07db5eec465e9c799f98cadaa8539625f4/MCP), backends, weights, and trajectory data |
| [MCP-08A context economics](experiments/mcp08-context-economics/) | Pinned offline CPU fixtures, verification tests and preregistration | GPU/model campaigns and historical outputs stay upstream |
| [Experiments](experiments/) | Proposals with explicit acceptance tests | No research run is implied |

App packages remain independent. This initial import does not wire a shared workspace or run the apps. Their upstream instructions may refer to paths outside the copied snapshot. Historical archive suffixes such as `.rs.txt` are removed on app source files; the source map records original paths and blobs. No workflows, weights, logs, training samples, or credentials were imported. Preserve upstream notices and dependency licenses.

The [DataCuration companion](https://github.com/MoralityLabAI/DataGoblin/pull/339) is a skill overlay, not another executable. [BPD Kit](https://github.com/MoralityLabAI/BPD/tree/18509fe/Goose/bpd-kit) and [QuantumBlot’s Grover MCP proposal](https://github.com/patrickdugan/QuantumBlot/tree/30d290db7df7b61d7e8748c6f868be36b471e543/experiments/grover_mcp_context) stay in their source repos for now.
