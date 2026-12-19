# Source extraction

This is the actual Pocket Goblin Goose GDK Rust package, copied from [HybridTRMLDT](https://github.com/MoralityLabAI/HybridTRMLDT/tree/c4397c07db5eec465e9c799f98cadaa8539625f4/MCP/goose_gdk_app). It provides the `goblin-gdk` one-shot/ACP agent, `receipt-goblin`, and the `pockettl0n-gdk` context CLI. The separate [DataGoblin adapter](../pockettl0n/) is not the app.

The original README and smoke tests retain their upstream paths. Use a separately checked-out, pinned HybridTRMLDT backend, a local provider and a synthetic fixture for initial runtime qualification. The Titan/OpenAB config is an example; no Discord account, bot, provider or endpoint has been connected. No corpora, weights, credentials, or generated receipts are included. Cargo compilation and smoke executions were not attempted as part of the copy.
