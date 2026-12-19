# DataGoblin NPU Goose GDK console

Native GDK alpha.12 standalone qualification app, stacked on [PR #207](https://github.com/MoralityLabAI/DataGoblin/pull/207) and the native Windows HRX/MCDM backend at 3a79d0bbb181258b3d8951744f68ce875df6a503.

Supports tile64 and session256, both XDNA2 targets npu2_4col and npu2. Default workflow uses the already tested four-column candidate. Physical dispatch is exclusively via the existing explicit operator command. Goose only receives a minimized, bounded read-only receipt tool. The Rust app records messages, evidence and usage in separate JSONL runs, limits inference preparations to four, and requests cancellation after 90 seconds.

## Run on the native Windows NPU host

Use the extracted **trusted** xdna-windows-operator artifact from PR #207; do not use WSL. See [WINDOWS_HRX.md](../../Agonist/xdna_loop/WINDOWS_HRX.md). Use fresh output directories and preserve prior receipts.

```powershell
$pkg = "C:\path\to\xdna-windows-operator"
python "$pkg\windows_qualify.py" --inspect
python "$pkg\windows_qualify.py" --target npu2_4col --design tile64 --out offline64 --offline-check
python "$pkg\windows_qualify.py" --target npu2_4col --design session256 --out offline256 --offline-check
```

Only if preflight passes and you explicitly accept the still-unverified partition allocation, run the existing operator commands below. Stop on errors; no retry or target substitution. A timeout cannot guarantee device work stops.

```powershell
python "$pkg\windows_qualify.py" --target npu2_4col --design tile64 --out live64 --allow-device-execution --accept-unverified-partition
python "$pkg\windows_qualify.py" --target npu2_4col --design session256 --out live256 --allow-device-execution --accept-unverified-partition
```

If you already have receipts from today's successful runs, reuse them rather than redispatch. From this app directory:

```powershell
python bridge.py --package $pkg --receipt offline64/native.json --receipt offline256/native.json --receipt live64/native.json --receipt live256/native.json --out evidence.json
$env:OPENAI_API_KEY = "your-key"
$env:GOOSE_NPU_MODEL = "your-tool-capable-model"
cargo run -- evidence.json runs "Inspect the XDNA evidence, identify qualification gaps, and propose the next CPU-oracle checkpoint test."
```

Set GOOSE_NPU_BASE_URL for an operator-controlled compatible endpoint (provider root). Use synthetic kernel receipts only. The bridge checks the upstream release hash, package script hashes against the checked-out backend, manifest and bundle artifacts, DDR ABI, complete selected fixture set, actual CPU fixture bytes, saved runner stdout and native timing/device gate. Failed/started runs remain explicitly unqualified. Package/runner receipts are unsigned; the runner binary hash matches its package manifest, not a separately signed build. The capture is a cross-check of local evidence, not independent hardware attestation.

Offline checks are packet checks; successful native runner receipts report exact full packet parity. Neither establishes model checkpoint execution, sustained NPU throughput, firmware version or actual partition allocation. Timing is dispatch+wait only. No driver installation, device action, firmware modification, fallback, automatic retry or checkpoint execution tool is exposed to Goose.

## Qualification

Python classification tests and the native GDK Rust build/test plus loopback mock-provider tool round trip run on CI; the mock is a clearly labeled synthetic fixture. Physical hardware and package capture require the actual operator artifact and local receipts.

## v0.2: actual checkpoint-derived Tile64 probe

The CPU reference is [CPU-LOOP PR #129](https://github.com/MoralityLabAI/DataGoblin/tree/7017ba397f8f4ab04581fb4023a23094f35fcb09/Agonist/cpu_runner). Its 10M and 100M native F32 checkpoint identities are pinned. For another trusted local checkpoint use its independently supplied SHA-256. The probe streams the whole file for SHA-256 verification, reads only one 64x64 projection tile, and uses per-tile symmetric INT8 weights and scaled INT16 state. It does not instantiate the full checkpoint or download model weights.

```powershell
python checkpoint_probe.py prepare --checkpoint "C:\models\model.safetensors" --known 100m --tensor blocks.1.q.weight --row 0 --col 0 --out checkpoint64
python checkpoint_probe.py attach --evidence evidence.json --fixture checkpoint64 --out checkpoint-evidence.json
cargo run -- checkpoint-evidence.json runs "Review the checkpoint tile quantization and prepare a qualification plan."
```

The default activation is seeded synthetic; alternatively provide a JSON array of exactly 64 measured activation values using --activation-json (operator asserted, not independently captured). Projection keys and aligned tile offsets are explicit. The fixed-point kernel computes x + trunc(Wq*xq/256), with i16 saturation. Subtracting x and rescaling gives a partial matvec estimate, separating weight/activation quantization error from integer rounding/saturation. This is not an actual transformer block: attention, normalization, nonlinear FFN, cross-tile accumulation and full checkpoint logit parity remain open.

Optional operator-only dispatch after the usual native Windows preflight, using the same trusted artifact and exactly one four-column tile64 invocation:

```powershell
python checkpoint_probe.py dispatch --package $pkg --fixture checkpoint64 --out checkpoint-offline --offline-check
python checkpoint_probe.py dispatch --package $pkg --fixture checkpoint64 --out checkpoint-live --allow-device-execution --accept-unverified-partition
```

The second command requires explicit acceptance of unresolved partition width; stop on failure. Each result preserves dispatch wait and runner stdout, never automatically retries or substitutes a target. The attach command currently imports CPU preparation evidence only; preserve device results separately. CI constructs a small synthetic safetensors fixture and cross-checks the exact generated packet with the existing compiled C++ Tile64 CPU kernel. Real checkpoint and hardware qualification remain local.
