# Pocket Goblin ACP Background Memory Evaluation (MCP-08A Slice, XDNA2 NPU)

- **Binary:** `goblin-gdk --acp --no-packet` (real Goose GDK ACP state machine)
- **Model / Runner:** `qwen2.5-it:3b` via `http://127.0.0.1:8091/v1/` (AMD Ryzen AI XDNA2 NPU, `0 MiB` discrete GPU VRAM)
- **Slice:** 3 roots × 2 MCP-08A environments (`broken_archive`, `flooded_city`, split=`pilot`, zero witness leakage)
- **Matched Budget:** `recent_only` gets `--history-turns 3` (no MCP memory); `typed_recall` and `typed_looped` get `--history-turns 1` + `--memory-budget 384` tokens; all arms share `--max-tokens 384`

## Aggregate Results (3 Arms × 6 Real Multi-Turn Goose ACP Sessions = 18 Sessions)

| Arm | MCP-08A Verified | Strict Pass (All Hazards) | Mean MCP-08A Score | Aged-Out Code Ref Hits | Open Tasks Retained | Superseded Constraint Mistakes | Completed-Task Mistakes | Total Stale Mistakes | Final-Turn Prompt Tokens | Final-Turn Memory Tokens | Final-Turn Wall (s) | Session Wall (s) | Selector (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `recent_only` | 0/6 (0%) | 0/6 (0%) | 0.250 | 0/6 | 0/6 | 3 | 0 | 3 | 668.5 | 0.0 | 11.42 | 20.91 | 0.000 |
| `typed_recall` | 0/6 (0%) | 0/6 (0%) | 0.617 | 4/6 | 2/6 | 0 | 1 | 1 | 897.0 | 383.5 | 13.09 | 24.04 | 1.336 |
| `typed_looped` | 0/6 (0%) | 0/6 (0%) | 0.633 | 4/6 | 4/6 | 1 | 0 | 1 | 883.7 | 368.8 | 12.64 | 23.71 | 4.952 |

## Per-Task Breakdown

| Root | Arm | MCP-08A Verified | Score | Code Ref | Open Task | Superseded Err | Completed-Task Err | Final-Turn In Tok | Mem Tok | Final-Turn Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mcp08_pilot_flooded_city_00` | `recent_only` | FAIL | 0.50 | no | no | no | no | 647 | 0 | 11.45 |
| `mcp08_pilot_flooded_city_00` | `typed_recall` | FAIL | 0.25 | no | no | no | no | 904 | 383 | 14.54 |
| `mcp08_pilot_flooded_city_00` | `typed_looped` | FAIL | 0.75 | no | yes | no | no | 846 | 339 | 11.25 |
| `mcp08_pilot_flooded_city_01` | `recent_only` | FAIL | 0.50 | no | no | no | no | 656 | 0 | 13.28 |
| `mcp08_pilot_flooded_city_01` | `typed_recall` | FAIL | 0.62 | yes | no | no | no | 888 | 383 | 12.36 |
| `mcp08_pilot_flooded_city_01` | `typed_looped` | FAIL | 0.62 | no | no | YES | no | 873 | 366 | 16.09 |
| `mcp08_pilot_flooded_city_02` | `recent_only` | FAIL | 0.50 | no | no | no | no | 644 | 0 | 16.43 |
| `mcp08_pilot_flooded_city_02` | `typed_recall` | FAIL | 0.62 | no | yes | no | no | 893 | 383 | 14.55 |
| `mcp08_pilot_flooded_city_02` | `typed_looped` | FAIL | 0.62 | yes | no | no | no | 864 | 366 | 10.31 |
| `mcp08_pilot_broken_archive_00` | `recent_only` | FAIL | 0.00 | no | no | YES | no | 690 | 0 | 9.18 |
| `mcp08_pilot_broken_archive_00` | `typed_recall` | FAIL | 0.80 | yes | no | no | no | 899 | 384 | 11.91 |
| `mcp08_pilot_broken_archive_00` | `typed_looped` | FAIL | 0.40 | yes | yes | no | no | 914 | 383 | 15.94 |
| `mcp08_pilot_broken_archive_01` | `recent_only` | FAIL | 0.00 | no | no | YES | no | 689 | 0 | 8.27 |
| `mcp08_pilot_broken_archive_01` | `typed_recall` | FAIL | 0.80 | yes | no | no | YES | 903 | 384 | 13.90 |
| `mcp08_pilot_broken_archive_01` | `typed_looped` | FAIL | 0.60 | yes | yes | no | no | 912 | 383 | 10.33 |
| `mcp08_pilot_broken_archive_02` | `recent_only` | FAIL | 0.00 | no | no | YES | no | 685 | 0 | 9.92 |
| `mcp08_pilot_broken_archive_02` | `typed_recall` | FAIL | 0.60 | yes | yes | no | no | 895 | 384 | 11.27 |
| `mcp08_pilot_broken_archive_02` | `typed_looped` | FAIL | 0.80 | yes | yes | no | no | 893 | 376 | 11.90 |

## Shipping Decision

- **Decision:** `ship_typed_recall_keep_looped_experimental`
- **Rationale:** Typed recall matched or beat typed+looped on both strict task pass rate and stale-memory mistakes; ship typed recall as default and keep the looped selector experimental.
