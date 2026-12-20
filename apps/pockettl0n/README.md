# PocketTl0n adapter

The executable lives in [the Goose package](../pocket-goblin/src/bin/pockettl0n_gdk.rs).
See the [context handoff report](CONTEXT_HANDOFF.md) for bounded evidence repacking,
the `--max-repacks` option and [the standalone scripted check](ci_context_handoff.py).

DataGoblin imports and targeted tests only. Use the [pinned DataGoblin checkout](https://github.com/MoralityLabAI/DataGoblin/tree/94c7a4a8b3048c09cba0d447e1be45ed7dca8f7b) for the Python package, provenance modules and authorized development fixtures. No trajectory data or checkpoint is part of this import.
