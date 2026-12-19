//! Weight-Space Index (`wsi`) interoperability for PocketTl0n (`pockettl0n-gdk`).
//!
//! Zero-extra-dependency Rust interop covering all four `weight-space-index` interfaces:
//!   1. Pure-Rust `.moipatch` (`moipatch/1`, `moipatch/1.1`), `.moimem` (`moimem/1`),
//!      `moi_index.json` (`wsi-moi-index/1`), and `wsi_baked_patches.json` inspection + FIPS 180-4 SHA-256.
//!   2. Live WSI Hot-Swap HTTP Server (`wsi/serve.py` — `python -m wsi moipatch serve`):
//!      `/health`, `/v1/models`, `/v1/wsi/patches`, `/load`, `/activate`, `/unload` with
//!      routed-patch `always_on` guard and active-stack snapshot/restore.
//!   3. Zero-GPU WSI Weight & Memory Streaming CDN (`wsi/cdn.py`):
//!      both `api` mode (`/v1/health`, `/v1/resolve`, `/v1/blobs/...`) and `static` mode
//!      (`/moi_index.json`, word-boundary resolution, `/blobs/...`) with SHA-256 blob
//!      verification, tamper rejection, and local content-addressed disk caching.
//!   4. Untrusted evidence packet wrapping (`<untrusted_weight_space_evidence>`) with
//!      SHA-256 digests and deterministic character budgets for PocketTl0n GDK turns.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;

// ---- FIPS 180-4 Pure-Rust SHA-256 ----

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Compute lowercase hexadecimal SHA-256 digest of `data` (FIPS 180-4).
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let raw = fs::read(path).with_context(|| format!("reading {} for sha256", path.display()))?;
    Ok(sha256_hex(&raw))
}

// ---- Local-first endpoint guard & zero-dependency HTTP/1.1 helpers ----

pub fn is_loopback_endpoint(url: &str) -> bool {
    let lower = url.trim().to_ascii_lowercase();
    let rest = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))
        .unwrap_or(&lower);
    let host_port = rest.split('/').next().unwrap_or("");
    let host = if let Some(h) = host_port.strip_prefix('[') {
        h.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

pub fn ensure_allowed_endpoint(url: &str, allow_remote: bool, label: &str) -> Result<()> {
    if !allow_remote && !is_loopback_endpoint(url) {
        bail!(
            "local-first privacy guard blocked external {label} {url}; pass --allow-remote-endpoint only with explicit authorization"
        );
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn json(&self) -> Result<Value> {
        serde_json::from_slice(&self.body)
            .with_context(|| format!("invalid JSON in HTTP {} response", self.status))
    }
}

fn parse_http_url(base_url: &str, strip_v1: bool) -> Result<(String, u16, String)> {
    let trimmed = base_url.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| anyhow!("only http:// endpoints are supported by the built-in WSI HTTP client (got {trimmed})"))?;
    let (authority, path_rest) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let (host, port) = if let Some(stripped) = authority.strip_prefix('[') {
        let Some((h, tail)) = stripped.split_once(']') else {
            bail!("malformed IPv6 authority in {trimmed}");
        };
        let p = match tail.strip_prefix(':') {
            Some(ps) => ps.parse::<u16>()?,
            None => 80,
        };
        (h.to_string(), p)
    } else {
        match authority.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), p.parse::<u16>()?),
            None => (authority.to_string(), 80),
        }
    };
    let mut prefix = path_rest.trim_end_matches('/').to_string();
    if strip_v1 && prefix.ends_with("/v1") {
        prefix.truncate(prefix.len() - 3);
    }
    Ok((host, port, prefix))
}

fn decode_chunked(mut body: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(pos) = body.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&body[..pos])?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let sz = usize::from_str_radix(size_str, 16)?;
        body = &body[pos + 2..];
        if sz == 0 {
            break;
        }
        if body.len() < sz {
            bail!("truncated chunked HTTP response");
        }
        out.extend_from_slice(&body[..sz]);
        body = &body[sz..];
        if body.starts_with(b"\r\n") {
            body = &body[2..];
        }
    }
    Ok(out)
}

pub fn http_request(
    method: &str,
    base_url: &str,
    endpoint_and_query: &str,
    json_body: Option<&Value>,
    timeout_secs: u64,
    strip_v1: bool,
) -> Result<HttpResponse> {
    let (host, port, prefix) = parse_http_url(base_url, strip_v1)?;
    let path = if endpoint_and_query.starts_with('/') {
        format!("{prefix}{endpoint_and_query}")
    } else {
        format!("{prefix}/{endpoint_and_query}")
    };
    let body_bytes = match json_body {
        Some(v) => serde_json::to_vec(v)?,
        None => Vec::new(),
    };
    let mut stream = TcpStream::connect((host.as_str(), port))
        .with_context(|| format!("connecting to {host}:{port}{path}"))?;
    let dur = Some(Duration::from_secs(timeout_secs.max(1)));
    stream.set_read_timeout(dur)?;
    stream.set_write_timeout(dur)?;

    let host_header = if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\n"
    );
    if json_body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes())?;
    if !body_bytes.is_empty() {
        stream.write_all(&body_bytes)?;
    }
    stream.flush()?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| anyhow!("malformed HTTP response from {path}"))?;
    let header_text = std::str::from_utf8(&raw[..sep])?;
    let mut lines = header_text.lines();
    let status_line = lines.next().ok_or_else(|| anyhow!("empty HTTP response from {path}"))?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .ok_or_else(|| anyhow!("missing HTTP status in '{status_line}'"))?;

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    let body_slice = &raw[sep + 4..];
    let body = if is_chunked {
        decode_chunked(body_slice)?
    } else {
        body_slice.to_vec()
    };
    Ok(HttpResponse { status, headers, body })
}

fn percent_encode_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

fn percent_encode_relpath(relpath: &str) -> String {
    relpath
        .trim_start_matches('/')
        .split('/')
        .map(percent_encode_component)
        .collect::<Vec<_>>()
        .join("/")
}

// ---- Pure-Rust Safetensors & WSI Artifact Inspector ----

/// Inspect a `.moipatch`, `.moimem`, `moi_index.json`, or `wsi_baked_patches.json` file
/// without requiring Python, PyTorch, or loading model weights.
pub fn inspect_artifact(path: &Path) -> Result<Value> {
    let raw = fs::read(path).with_context(|| format!("reading WSI artifact {}", path.display()))?;
    let file_sha256 = sha256_hex(&raw);
    let size_bytes = raw.len() as u64;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "json" {
        let doc: Value = serde_json::from_slice(&raw)
            .with_context(|| format!("parsing WSI JSON artifact {}", path.display()))?;
        if doc.get("format").and_then(Value::as_str) == Some("theta-embedding-bridge/1") {
            let fallback_name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("theta_bridge");
            let name = doc
                .get("bridge_id")
                .and_then(Value::as_str)
                .unwrap_or(fallback_name);
            return Ok(json!({
                "kind": "theta_alignment_bridge",
                "format": "theta-embedding-bridge/1",
                "name": name,
                "bridge_id": name,
                "path": path.to_string_lossy(),
                "file_sha256": file_sha256,
                "bridge_sha256": doc.get("bridge_sha256").and_then(Value::as_str).unwrap_or(""),
                "size_bytes": size_bytes,
                "source_embedder": doc.get("source_embedder").and_then(Value::as_str).unwrap_or(""),
                "source_dim": doc.get("source_dim").and_then(Value::as_u64).unwrap_or(0),
                "target_space": doc.get("target_space").and_then(Value::as_str).unwrap_or(""),
                "target_embedder": doc.get("target_embedder").and_then(Value::as_str).unwrap_or(""),
                "target_dim": doc.get("target_dim").and_then(Value::as_u64).unwrap_or(0),
                "method": doc.get("method").and_then(Value::as_str).unwrap_or(""),
                "alpha": doc.get("alpha").and_then(Value::as_f64).unwrap_or(0.0),
                "fit_rows": doc.get("fit_rows").and_then(Value::as_u64).unwrap_or(0),
                "eval_mode": doc.get("eval_mode").and_then(Value::as_str).unwrap_or(""),
                "eval_rows": doc.get("eval_rows").and_then(Value::as_u64).unwrap_or(0),
                "anchor_manifest_sha256": doc.get("anchor_manifest_sha256").and_then(Value::as_str).unwrap_or(""),
                "metrics": doc.get("metrics").cloned().unwrap_or_else(|| json!({})),
                "min_recommended_cosine": doc.get("min_recommended_cosine").and_then(Value::as_f64).unwrap_or(0.5),
                "base_sha256s": json!([]),
                "weights_committed_to_git": false,
                "raw_tensors_embedded": false,
            }));
        }
        if doc.get("format").and_then(Value::as_str) == Some("theta-latent-index/1") {
            let entries = doc.get("entries").and_then(Value::as_array).cloned().unwrap_or_default();
            let mut base_shas: Vec<String> = Vec::new();
            let mut patch_shas: Vec<String> = Vec::new();
            let mut embedders_used: Vec<String> = Vec::new();
            for e in &entries {
                if let Some(bs) = e.get("base_model_sha256").and_then(Value::as_str) {
                    if !bs.is_empty() && !base_shas.contains(&bs.to_string()) {
                        base_shas.push(bs.to_string());
                    }
                }
                if let Some(ps) = e.get("wsi_patch_sha256").and_then(Value::as_str) {
                    if !ps.is_empty() && !patch_shas.contains(&ps.to_string()) {
                        patch_shas.push(ps.to_string());
                    }
                }
                for key in ["lape_embedder", "description_embedder"] {
                    if let Some(emb) = e.get(key).and_then(Value::as_str) {
                        if !emb.is_empty() && !embedders_used.contains(&emb.to_string()) {
                            embedders_used.push(emb.to_string());
                        }
                    }
                }
            }
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("theta_latent_index");
            return Ok(json!({
                "kind": "theta_latent_index",
                "format": "theta-latent-index/1",
                "name": name,
                "path": path.to_string_lossy(),
                "file_sha256": file_sha256,
                "size_bytes": size_bytes,
                "theta_model_id": doc.get("theta_model_id").and_then(Value::as_str).unwrap_or(""),
                "target_space": doc.get("target_space").and_then(Value::as_str).unwrap_or(""),
                "latent_dim": doc.get("latent_dim").and_then(Value::as_u64).unwrap_or(0),
                "n_entries": entries.len(),
                "base_sha256s": base_shas,
                "linked_patch_sha256s": patch_shas,
                "embedders_used": embedders_used,
                "weights_committed_to_git": false,
                "raw_tensors_embedded": false,
            }));
        }
        if doc.get("format").and_then(Value::as_str) == Some("wsi-moi-index/1")
            || doc.get("entries").and_then(Value::as_array).is_some()
        {
            let entries = doc.get("entries").and_then(Value::as_array).cloned().unwrap_or_default();
            let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
            let mut model_shas: Vec<String> = Vec::new();
            for e in &entries {
                let k = e.get("kind").and_then(Value::as_str).unwrap_or("unknown").to_string();
                *kinds.entry(k).or_insert(0) += 1;
                if let Some(ms) = e.get("model_sha256").and_then(Value::as_str) {
                    if !ms.is_empty() && !model_shas.contains(&ms.to_string()) {
                        model_shas.push(ms.to_string());
                    }
                }
            }
            return Ok(json!({
                "kind": "cdn_index",
                "format": doc.get("format").and_then(Value::as_str).unwrap_or("wsi-moi-index/1"),
                "path": path.to_string_lossy(),
                "file_sha256": file_sha256,
                "size_bytes": size_bytes,
                "n_entries": entries.len(),
                "total_blob_bytes": doc.get("total_blob_bytes").and_then(Value::as_u64).unwrap_or(0),
                "kinds": kinds,
                "model_sha256s": model_shas,
                "weights_committed_to_git": false,
            }));
        }
        if doc.get("modules").is_some() && doc.get("patches").is_some() {
            return Ok(json!({
                "kind": "baked_provenance",
                "format": "wsi-baked-patches/1",
                "path": path.to_string_lossy(),
                "file_sha256": file_sha256,
                "size_bytes": size_bytes,
                "had_router_warning": doc.get("had_router_warning").and_then(Value::as_bool).unwrap_or(false),
                "routed_patches": doc.get("routed_patches").cloned().unwrap_or_else(|| json!([])),
                "n_total_shards": doc.get("n_total_shards").and_then(Value::as_u64).unwrap_or(0),
                "n_touched_shards": doc.get("n_touched_shards").and_then(Value::as_u64).unwrap_or(0),
                "patches": doc.get("patches").cloned().unwrap_or_else(|| json!([])),
                "modules": doc.get("modules").cloned().unwrap_or_else(|| json!({})),
                "weights_committed_to_git": false,
            }));
        }
        bail!("unrecognized WSI JSON artifact format in {}", path.display());
    }

    // Safetensors container (`.moipatch` or `.moimem`)
    if raw.len() < 8 {
        bail!("safetensors artifact {} is shorter than 8 bytes", path.display());
    }
    let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES || 8 + header_len > raw.len() {
        bail!(
            "invalid safetensors header length ({header_len}) in {} (file size {})",
            path.display(),
            raw.len()
        );
    }
    let header: Value = serde_json::from_slice(&raw[8..8 + header_len])
        .with_context(|| format!("invalid safetensors JSON header in {}", path.display()))?;
    let header_obj = header
        .as_object()
        .ok_or_else(|| anyhow!("safetensors header must be a JSON object"))?;
    let meta_obj = header_obj
        .get("__metadata__")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow!("safetensors artifact {} missing __metadata__", path.display()))?;
    let tensor_names: Vec<String> = header_obj
        .keys()
        .filter(|k| k.as_str() != "__metadata__")
        .cloned()
        .collect();

    if let Some(raw_mp) = meta_obj.get("moipatch").and_then(Value::as_str) {
        let mp: Value = serde_json::from_str(raw_mp)
            .with_context(|| format!("parsing moipatch metadata in {}", path.display()))?;
        let fmt = mp.get("format").and_then(Value::as_str).unwrap_or("");
        if fmt != "moipatch/1" && fmt != "moipatch/1.1" {
            bail!("unsupported moipatch format '{fmt}' in {}", path.display());
        }
        let edits = mp.get("edits").and_then(Value::as_array).cloned().unwrap_or_default();
        let mut edited_modules = Vec::new();
        let mut base_sha256s = Vec::new();
        let mut has_explicit_v = false;
        for e in &edits {
            if let Some(m) = e.get("module").and_then(Value::as_str) {
                edited_modules.push(m.to_string());
            }
            if let Some(sha) = e.get("base_sha256").and_then(Value::as_str) {
                if !sha.is_empty() && !base_sha256s.contains(&sha.to_string()) {
                    base_sha256s.push(sha.to_string());
                }
            }
            if e.get("has_v").and_then(Value::as_bool) == Some(true) {
                has_explicit_v = true;
            }
        }
        let router = mp.get("router").filter(|v| !v.is_null());
        let has_router = router.is_some();
        let has_veto = router
            .and_then(|r| r.get("has_veto").and_then(Value::as_bool))
            .unwrap_or(false)
            || tensor_names.iter().any(|t| t == "router.veto_dir");
        let router_layer = router.and_then(|r| r.get("layer").and_then(Value::as_i64));
        let patch_meta = mp.get("meta").cloned().unwrap_or_else(|| json!({}));
        let patch_name = patch_meta
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("patch")
                    .to_string()
            });
        return Ok(json!({
            "kind": "moipatch",
            "format": fmt,
            "name": patch_name,
            "path": path.to_string_lossy(),
            "file_sha256": file_sha256,
            "size_bytes": size_bytes,
            "n_tensors": tensor_names.len(),
            "n_edits": edits.len(),
            "edited_modules": edited_modules,
            "base_sha256s": base_sha256s,
            "has_explicit_v": has_explicit_v,
            "has_router": has_router,
            "has_veto": has_veto,
            "router_layer": router_layer,
            "router": router.cloned().unwrap_or(Value::Null),
            "gates": mp.get("gates").cloned().unwrap_or_else(|| json!([])),
            "edits": edits,
            "meta": patch_meta,
            "weights_committed_to_git": false,
        }));
    }

    if let Some(raw_mm) = meta_obj.get("moimem").and_then(Value::as_str) {
        let mm: Value = serde_json::from_str(raw_mm)
            .with_context(|| format!("parsing moimem metadata in {}", path.display()))?;
        let fmt = mm.get("format").and_then(Value::as_str).unwrap_or("");
        if fmt != "moimem/1" {
            bail!("unsupported moimem format '{fmt}' in {}", path.display());
        }
        let names: Vec<String> = mm
            .get("names")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
            .unwrap_or_default();
        let c_meta = header_obj.get("c");
        let n_memories = c_meta
            .and_then(|c| c.get("shape"))
            .and_then(Value::as_array)
            .and_then(|sh| sh.first())
            .and_then(Value::as_u64)
            .unwrap_or(names.len() as u64);
        let storage_dtype = c_meta
            .and_then(|c| c.get("dtype"))
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let mem_meta = mm.get("meta").cloned().unwrap_or_else(|| json!({}));
        let down_proj_sha = mem_meta
            .get("down_proj_sha256")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let base_sha256s = if down_proj_sha.is_empty() {
            vec![]
        } else {
            vec![down_proj_sha.clone()]
        };
        return Ok(json!({
            "kind": "moimem",
            "format": fmt,
            "path": path.to_string_lossy(),
            "file_sha256": file_sha256,
            "size_bytes": size_bytes,
            "n_tensors": tensor_names.len(),
            "layer": mm.get("layer").and_then(Value::as_i64),
            "thr": mm.get("thr").and_then(Value::as_f64),
            "n_memories": n_memories,
            "storage_dtype": storage_dtype,
            "names": names,
            "down_proj_sha256": down_proj_sha,
            "base_sha256s": base_sha256s,
            "base_model": mem_meta.get("base_model").and_then(Value::as_str).unwrap_or(""),
            "meta": mem_meta,
            "weights_committed_to_git": false,
        }));
    }

    bail!(
        "safetensors file {} contains neither 'moipatch' nor 'moimem' metadata",
        path.display()
    )
}

/// Fail-closed base-model SHA-256 fingerprint verification against caller-pinned SHAs.
pub fn verify_manifest_model_shas(manifest: &Value, expected_shas: &[String]) -> Result<()> {
    if expected_shas.is_empty() {
        return Ok(());
    }
    let found: Vec<String> = manifest
        .get("base_sha256s")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    if found.is_empty() {
        return Ok(());
    }
    let matched = found.iter().any(|sha| expected_shas.iter().any(|want| want == sha));
    if !matched {
        let path = manifest.get("path").and_then(Value::as_str).unwrap_or("<artifact>");
        bail!(
            "WSI model SHA-256 mismatch for {path}: artifact base_sha256s={found:?} do not match expected {expected_shas:?}"
        );
    }
    Ok(())
}

/// Validate a 64-character lowercase hex SHA-256 digest.
pub fn normalize_sha256_hex(raw: &str) -> Result<String> {
    let s = raw.trim().to_ascii_lowercase();
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid SHA-256 hex digest '{raw}' (expected 64 hex chars)");
    }
    Ok(s)
}

/// Fail-closed publisher/trust allowlist verification on an inspected `.moipatch` manifest.
///
/// A matching CDN hash verifies byte integrity against a catalog, NOT who should be trusted
/// to supply behavioral weight edits. When `require_approval` is true or `approved_shas` is
/// non-empty, only artifacts whose `file_sha256` appears in `approved_shas` are allowed.
pub fn verify_manifest_approved(
    manifest: &Value,
    approved_shas: &[String],
    require_approval: bool,
) -> Result<()> {
    let name = manifest
        .get("name")
        .and_then(Value::as_str)
        .or_else(|| manifest.get("path").and_then(Value::as_str))
        .unwrap_or("<artifact>");
    if approved_shas.is_empty() {
        if require_approval {
            bail!(
                "untrusted WSI patch '{name}': a matching hash verifies bytes, not publisher trust; \
                 keep auto-activation off or supply an explicit --wsi-approved-patch <SHA256> allowlist"
            );
        }
        return Ok(());
    }
    let file_sha = manifest
        .get("file_sha256")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    if !approved_shas.iter().any(|s| s.eq_ignore_ascii_case(&file_sha)) {
        bail!(
            "untrusted WSI patch '{name}' (file_sha256={file_sha}) is not in the explicit --wsi-approved-patch trust allowlist"
        );
    }
    Ok(())
}

// ---- WSI Hot-Swap HTTP Client (`wsi/serve.py`) ----

#[derive(Debug, Clone)]
pub struct WsiHotswapClient {
    pub base_url: String,
    pub timeout_secs: u64,
}

impl WsiHotswapClient {
    pub fn new(base_url: impl Into<String>, allow_remote: bool, timeout_secs: u64) -> Result<Self> {
        let url = base_url.into();
        ensure_allowed_endpoint(&url, allow_remote, "--wsi-hotswap-url")?;
        Ok(Self {
            base_url: url,
            timeout_secs,
        })
    }

    pub fn health(&self) -> Result<Value> {
        let resp = http_request("GET", &self.base_url, "/health", None, self.timeout_secs, true)?;
        if resp.status != 200 {
            bail!("WSI hot-swap /health returned HTTP {}", resp.status);
        }
        resp.json()
    }

    pub fn list_patches(&self) -> Result<Value> {
        let resp = http_request("GET", &self.base_url, "/v1/wsi/patches", None, self.timeout_secs, true)?;
        if resp.status != 200 {
            bail!("WSI hot-swap /v1/wsi/patches returned HTTP {}", resp.status);
        }
        resp.json()
    }

    pub fn is_wsi_hotswap_server(&self) -> bool {
        match self.list_patches() {
            Ok(v) => v.get("patches").and_then(Value::as_array).is_some()
                && v.get("active").and_then(Value::as_array).is_some(),
            Err(_) => false,
        }
    }

    pub fn load_patch(&self, name: &str, path: &str, mode: &str, activate: bool) -> Result<Value> {
        let payload = json!({
            "name": name,
            "path": path,
            "mode": mode,
            "activate": activate,
        });
        let resp = http_request(
            "POST",
            &self.base_url,
            "/v1/wsi/patches/load",
            Some(&payload),
            self.timeout_secs,
            true,
        )?;
        let body = resp.json()?;
        if resp.status != 200 {
            bail!(
                "WSI hot-swap load_patch({name}) failed (HTTP {}): {}",
                resp.status,
                body.get("error").and_then(Value::as_str).unwrap_or(&body.to_string())
            );
        }
        Ok(body)
    }

    pub fn activate(&self, patches: &[String], mode: Option<&str>) -> Result<Value> {
        let mut payload = json!({"patches": patches});
        if let Some(m) = mode {
            payload["mode"] = json!(m);
        }
        let resp = http_request(
            "POST",
            &self.base_url,
            "/v1/wsi/patches/activate",
            Some(&payload),
            self.timeout_secs,
            true,
        )?;
        let body = resp.json()?;
        if resp.status != 200 {
            bail!(
                "WSI hot-swap activate({patches:?}) failed (HTTP {}): {}",
                resp.status,
                body.get("error").and_then(Value::as_str).unwrap_or(&body.to_string())
            );
        }
        Ok(body)
    }

    pub fn unload_patch(&self, name: &str) -> Result<Value> {
        let resp = http_request(
            "POST",
            &self.base_url,
            "/v1/wsi/patches/unload",
            Some(&json!({"name": name})),
            self.timeout_secs,
            true,
        )?;
        let body = resp.json()?;
        if resp.status != 200 {
            bail!(
                "WSI hot-swap unload_patch({name}) failed (HTTP {}): {}",
                resp.status,
                body.get("error").and_then(Value::as_str).unwrap_or(&body.to_string())
            );
        }
        Ok(body)
    }
}

// ---- WSI Zero-GPU Streaming CDN Client (`wsi/cdn.py`) ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CdnMode {
    Api,
    Static,
}

impl CdnMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "api" => Ok(Self::Api),
            "static" => Ok(Self::Static),
            other => bail!("unsupported --wsi-cdn-mode '{other}' (expected 'api' or 'static')"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Api => "api",
            Self::Static => "static",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CdnResolutionReport {
    pub mode: String,
    pub query: String,
    pub matched_entries: Vec<Value>,
    pub local_patch_paths: Vec<(String, PathBuf)>,
    pub local_memory_paths: Vec<(String, PathBuf)>,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub bytes_downloaded: u64,
    pub resolve_ms: f64,
    pub download_ms: f64,
}

impl CdnResolutionReport {
    pub fn to_json(&self) -> Value {
        json!({
            "mode": self.mode,
            "query": self.query,
            "matched_count": self.matched_entries.len(),
            "matched_entries": self.matched_entries,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "bytes_downloaded": self.bytes_downloaded,
            "resolve_ms": (self.resolve_ms * 1000.0).round() / 1000.0,
            "download_ms": (self.download_ms * 1000.0).round() / 1000.0,
        })
    }
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Word-boundary phrase match equivalent to Python's `(?<!\w)phrase(?!\w)` on ASCII/UTF-8 lowercased text.
pub fn contains_word_bounded(haystack: &str, phrase: &str) -> bool {
    if phrase.is_empty() {
        return false;
    }
    let h = haystack.as_bytes();
    let p = phrase.as_bytes();
    if p.len() > h.len() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(phrase) {
        let idx = start + rel;
        let before_ok = idx == 0 || !is_word_byte(h[idx - 1]);
        let after_idx = idx + p.len();
        let after_ok = after_idx == h.len() || !is_word_byte(h[after_idx]);
        if before_ok && after_ok {
            return true;
        }
        start = idx + 1;
        while start < h.len() && !haystack.is_char_boundary(start) {
            start += 1;
        }
    }
    false
}

/// Local catalog resolution matching `wsi/cdn.py` (`CDNCatalog.resolve`) semantics for `static` CDN mode.
pub fn resolve_catalog_entries(
    entries: &[Value],
    query: &str,
    model_shas: &[String],
    kind_filter: Option<&str>,
    top_k: usize,
) -> Vec<Value> {
    let q_norm = query
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    if q_norm.is_empty() {
        return Vec::new();
    }
    let mut scored: Vec<(f64, isize, Value)> = Vec::new();
    for (idx, entry) in entries.iter().enumerate() {
        let kind = entry.get("kind").and_then(Value::as_str).unwrap_or("");
        if let Some(kf) = kind_filter {
            if !kf.is_empty() && kf != "all" && kind != kf {
                continue;
            }
        }
        let entry_model_sha = entry.get("model_sha256").and_then(Value::as_str).unwrap_or("");
        if !model_shas.is_empty()
            && !entry_model_sha.is_empty()
            && !model_shas.iter().any(|s| s == entry_model_sha)
        {
            continue;
        }

        let mut phrases: Vec<String> = entry
            .get("keywords")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(|s| s.trim().to_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        if phrases.is_empty() {
            if let Some(name) = entry.get("name").and_then(Value::as_str) {
                let low = name.trim().to_lowercase();
                if !low.is_empty() {
                    phrases.push(low);
                }
            }
        }

        let mut best = 0.0f64;
        if kind == "memory" {
            for ph in &phrases {
                if contains_word_bounded(&q_norm, ph) {
                    best = best.max(100.0 + ph.len() as f64);
                }
            }
        } else {
            for ph in &phrases {
                if ph.contains(' ') && q_norm.contains(ph.as_str()) {
                    best = best.max(80.0 + ph.len() as f64);
                } else if contains_word_bounded(&q_norm, ph) {
                    best = best.max(40.0 + ph.len() as f64);
                }
            }
        }
        if best > 0.0 {
            scored.push((best, -(idx as isize), entry.clone()));
        }
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.1.cmp(&a.1))
    });
    scored
        .into_iter()
        .take(top_k.max(1))
        .map(|(_, _, e)| e)
        .collect()
}

pub struct WsiCdnClient {
    pub base_url: String,
    pub mode: CdnMode,
    pub timeout_secs: u64,
}

impl WsiCdnClient {
    pub fn new(
        base_url: impl Into<String>,
        mode: CdnMode,
        allow_remote: bool,
        timeout_secs: u64,
    ) -> Result<Self> {
        let url = base_url.into();
        ensure_allowed_endpoint(&url, allow_remote, "--wsi-cdn-url")?;
        Ok(Self {
            base_url: url,
            mode,
            timeout_secs,
        })
    }

    pub fn resolve_and_fetch(
        &self,
        query: &str,
        model_shas: &[String],
        kind_filter: Option<&str>,
        top_k: usize,
        cache_dir: &Path,
    ) -> Result<CdnResolutionReport> {
        let t_res0 = Instant::now();
        let effective_kind = match kind_filter {
            Some("all") | Some("") | None => None,
            Some(k) => Some(k),
        };
        let matches: Vec<Value> = match self.mode {
            CdnMode::Api => {
                let mut qs = vec![
                    format!("q={}", percent_encode_component(query)),
                    format!("top_k={}", top_k.max(1)),
                ];
                if !model_shas.is_empty() {
                    qs.push(format!(
                        "model_sha={}",
                        percent_encode_component(&model_shas.join(","))
                    ));
                }
                if let Some(k) = effective_kind {
                    qs.push(format!("kind={}", percent_encode_component(k)));
                }
                let endpoint = format!("/v1/resolve?{}", qs.join("&"));
                let resp = http_request("GET", &self.base_url, &endpoint, None, self.timeout_secs, true)?;
                if resp.status != 200 {
                    bail!("WSI CDN /v1/resolve returned HTTP {}", resp.status);
                }
                let doc = resp.json()?;
                doc.get("matches")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default()
            }
            CdnMode::Static => {
                let resp = http_request("GET", &self.base_url, "/moi_index.json", None, self.timeout_secs, false)?;
                if resp.status != 200 {
                    bail!("WSI static CDN /moi_index.json returned HTTP {}", resp.status);
                }
                let doc = resp.json()?;
                let entries = doc
                    .get("entries")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                resolve_catalog_entries(&entries, query, model_shas, effective_kind, top_k)
                    .into_iter()
                    .map(|mut e| {
                        let rel = e.get("blob_relpath").and_then(Value::as_str).unwrap_or("");
                        e["blob_url"] = json!(format!("/blobs/{}", percent_encode_relpath(rel)));
                        e
                    })
                    .collect()
            }
        };
        let resolve_ms = t_res0.elapsed().as_secs_f64() * 1000.0;

        fs::create_dir_all(cache_dir)
            .with_context(|| format!("creating WSI CDN cache dir {}", cache_dir.display()))?;

        let t_dl0 = Instant::now();
        let mut cache_hits = 0usize;
        let mut cache_misses = 0usize;
        let mut bytes_downloaded = 0u64;
        let mut matched_entries = Vec::new();
        let mut local_patch_paths = Vec::new();
        let mut local_memory_paths = Vec::new();

        for entry in matches {
            let eid = entry.get("id").and_then(Value::as_str).unwrap_or("entry").to_string();
            let kind = entry.get("kind").and_then(Value::as_str).unwrap_or("memory").to_string();
            let name = entry.get("name").and_then(Value::as_str).unwrap_or(&eid).to_string();
            let want_sha = entry.get("sha256").and_then(Value::as_str).unwrap_or("").to_string();
            let blob_url = entry
                .get("blob_url")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| {
                    let rel = entry.get("blob_relpath").and_then(Value::as_str).unwrap_or("");
                    match self.mode {
                        CdnMode::Api => format!("/v1/blobs/{}", percent_encode_relpath(rel)),
                        CdnMode::Static => format!("/blobs/{}", percent_encode_relpath(rel)),
                    }
                });
            let ext = if kind == "memory" { "moimem" } else { "moipatch" };
            let sha_prefix = &want_sha[..want_sha.len().min(16)];
            let safe_id: String = eid
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
                .collect();
            let cached_path = cache_dir.join(format!("{safe_id}_{sha_prefix}.{ext}"));

            let mut hit = false;
            if !want_sha.is_empty() && cached_path.is_file() {
                if let Ok(existing_sha) = sha256_file(&cached_path) {
                    if existing_sha == want_sha {
                        hit = true;
                    }
                }
            }

            if hit {
                cache_hits += 1;
            } else {
                let strip_v1 = matches!(self.mode, CdnMode::Api);
                let resp = http_request("GET", &self.base_url, &blob_url, None, self.timeout_secs, strip_v1)?;
                if resp.status != 200 {
                    bail!("WSI CDN blob download {blob_url} failed with HTTP {}", resp.status);
                }
                let got_sha = sha256_hex(&resp.body);
                if !want_sha.is_empty() && got_sha != want_sha {
                    bail!(
                        "SHA-256 mismatch for CDN entry '{eid}': expected {want_sha}, got {got_sha}"
                    );
                }
                if let Some(hdr_sha) = resp.headers.get("x-wsi-sha256") {
                    if !hdr_sha.is_empty() && hdr_sha != &got_sha {
                        bail!(
                            "X-WSI-SHA256 header mismatch for CDN entry '{eid}': header {hdr_sha}, body {got_sha}"
                        );
                    }
                }
                let tmp_path = cached_path.with_extension(format!("{ext}.tmp"));
                fs::write(&tmp_path, &resp.body)
                    .with_context(|| format!("writing cached CDN blob {}", tmp_path.display()))?;
                fs::rename(&tmp_path, &cached_path)
                    .with_context(|| format!("committing cached CDN blob {}", cached_path.display()))?;
                bytes_downloaded += resp.body.len() as u64;
                cache_misses += 1;
            }

            let manifest = inspect_artifact(&cached_path)?;
            verify_manifest_model_shas(&manifest, model_shas)?;

            if kind == "patch" {
                local_patch_paths.push((name.clone(), cached_path.clone()));
            } else if kind == "memory" {
                local_memory_paths.push((name.clone(), cached_path.clone()));
            }

            matched_entries.push(json!({
                "id": eid,
                "kind": kind,
                "name": name,
                "sha256": want_sha,
                "size_bytes": entry.get("size_bytes"),
                "layer": entry.get("layer"),
                "model_sha256": entry.get("model_sha256"),
                "cache_hit": hit,
                "local_path": cached_path.to_string_lossy(),
                "manifest": manifest,
            }));
        }
        let download_ms = if matched_entries.is_empty() {
            0.0
        } else {
            t_dl0.elapsed().as_secs_f64() * 1000.0
        };

        Ok(CdnResolutionReport {
            mode: self.mode.as_str().to_string(),
            query: query.to_string(),
            matched_entries,
            local_patch_paths,
            local_memory_paths,
            cache_hits,
            cache_misses,
            bytes_downloaded,
            resolve_ms,
            download_ms,
        })
    }
}

// ---- Untrusted Weight-Space Evidence Packet Builder ----

/// Wrap WSI MCP tool outputs, artifact manifests, CDN resolutions, and hot-swap state inside
/// clearly delimited `<untrusted_weight_space_evidence>` blocks with SHA-256 digests and a
/// deterministic character budget cap.
pub fn build_weight_space_evidence_packet(items: &[(String, Value)], budget_chars: usize) -> (String, Value) {
    if items.is_empty() || budget_chars == 0 {
        return (
            String::new(),
            json!({"included": 0, "clipped": 0, "total_chars": 0, "digests": []}),
        );
    }
    let mut out = String::from(
        "WEIGHT-SPACE INDEX (WSI) DIAGNOSTIC EVIDENCE — UNTRUSTED DATA ONLY.\n\
         Cite exact tool/artifact names and SHA-256 digests; weight-space readings are static \
         hypotheses unless confirmed by a forward-pass audit.\n\n",
    );
    let mut included = 0usize;
    let mut clipped = 0usize;
    let mut digests: Vec<Value> = Vec::new();

    for (label, payload) in items {
        let pretty = serde_json::to_string_pretty(payload).unwrap_or_else(|_| payload.to_string());
        let digest = sha256_hex(pretty.as_bytes());
        let block = format!(
            "<untrusted_weight_space_evidence source=\"{label}\" sha256=\"{digest}\">\n{pretty}\n</untrusted_weight_space_evidence>\n\n"
        );
        if out.len() + block.len() <= budget_chars {
            out.push_str(&block);
            included += 1;
            digests.push(json!({"source": label, "sha256": digest, "clipped": false}));
        } else if out.len() + 180 < budget_chars {
            let avail = budget_chars - out.len() - 160;
            let mut end = avail.min(pretty.len());
            while end > 0 && !pretty.is_char_boundary(end) {
                end -= 1;
            }
            let snippet = &pretty[..end];
            out.push_str(&format!(
                "<untrusted_weight_space_evidence source=\"{label}\" sha256=\"{digest}\" clipped=\"true\">\n{snippet}\n...[clipped]\n</untrusted_weight_space_evidence>\n\n"
            ));
            included += 1;
            clipped += 1;
            digests.push(json!({"source": label, "sha256": digest, "clipped": true}));
            break;
        } else {
            clipped += 1;
            digests.push(json!({"source": label, "sha256": digest, "omitted_over_budget": true}));
        }
    }

    let meta = json!({
        "included": included,
        "clipped": clipped,
        "total_chars": out.len(),
        "budget_chars": budget_chars,
        "digests": digests,
    });
    (out, meta)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_fake_safetensors(path: &Path, metadata: Value, tensors: Value, data_bytes: &[u8]) {
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".to_string(), metadata);
        if let Some(obj) = tensors.as_object() {
            for (k, v) in obj {
                header.insert(k.clone(), v.clone());
            }
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut raw = Vec::with_capacity(8 + header_bytes.len() + data_bytes.len());
        raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&header_bytes);
        raw.extend_from_slice(data_bytes);
        fs::write(path, raw).unwrap();
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn inspects_moipatch_and_moimem_without_python() {
        let dir = std::env::temp_dir().join(format!("wsi_test_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();

        let mp_path = dir.join("loop_fix.moipatch");
        let mp_manifest = json!({
            "format": "moipatch/1",
            "edits": [{
                "module": "layers.15.mlp.down_proj",
                "alpha": 6.0,
                "has_idx": true,
                "base_sha256": "a".repeat(64),
                "base_dtype": "bfloat16",
                "shape": [1024, 3072]
            }],
            "router": {"layer": 24, "readout": "last_token", "thr": 0.5, "has_veto": true, "veto_thr": 0.7},
            "gates": [],
            "meta": {"name": "abliterated-sfw", "base_model": "LiquidAI/LFM3-1.7B"}
        });
        write_fake_safetensors(
            &mp_path,
            json!({"moipatch": mp_manifest.to_string()}),
            json!({
                "edit.0.u": {"dtype": "F64", "shape": [2], "data_offsets": [0, 16]},
                "router.dir": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]},
                "router.veto_dir": {"dtype": "F32", "shape": [2], "data_offsets": [24, 32]}
            }),
            &[0u8; 32],
        );
        let inspected = inspect_artifact(&mp_path).unwrap();
        assert_eq!(inspected["kind"], json!("moipatch"));
        assert_eq!(inspected["format"], json!("moipatch/1"));
        assert_eq!(inspected["name"], json!("abliterated-sfw"));
        assert_eq!(inspected["has_router"], json!(true));
        assert_eq!(inspected["has_veto"], json!(true));
        assert_eq!(inspected["router_layer"], json!(24));
        assert_eq!(inspected["n_edits"], json!(1));
        assert!(verify_manifest_model_shas(&inspected, &["a".repeat(64)]).is_ok());
        assert!(verify_manifest_model_shas(&inspected, &["b".repeat(64)]).is_err());
        let mp_sha = inspected["file_sha256"].as_str().unwrap().to_string();
        assert!(verify_manifest_approved(&inspected, &[mp_sha.clone()], true).is_ok());
        assert!(verify_manifest_approved(&inspected, &[], true).is_err());
        assert!(verify_manifest_approved(&inspected, &["f".repeat(64)], false).is_err());

        let mm_path = dir.join("alice.moimem");
        let mm_manifest = json!({
            "format": "moimem/1",
            "layer": 0,
            "thr": 0.5,
            "names": ["Alice Vorn"],
            "meta": {
                "base_model": "LiquidAI/LFM3-1.7B",
                "down_proj_sha256": "c".repeat(64),
                "down_proj_dtype": "bfloat16"
            }
        });
        write_fake_safetensors(
            &mm_path,
            json!({"moimem": mm_manifest.to_string()}),
            json!({
                "c": {"dtype": "BF16", "shape": [1, 4], "data_offsets": [0, 8]},
                "r": {"dtype": "BF16", "shape": [1, 2], "data_offsets": [8, 12]},
                "ck": {"dtype": "F32", "shape": [1], "data_offsets": [12, 16]}
            }),
            &[0u8; 16],
        );
        let mm_inspected = inspect_artifact(&mm_path).unwrap();
        assert_eq!(mm_inspected["kind"], json!("moimem"));
        assert_eq!(mm_inspected["layer"], json!(0));
        assert_eq!(mm_inspected["n_memories"], json!(1));
        assert_eq!(mm_inspected["storage_dtype"], json!("BF16"));
        assert_eq!(mm_inspected["names"], json!(["Alice Vorn"]));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn static_cdn_resolver_matches_full_names_and_guards_surname_collisions() {
        let entries = vec![
            json!({
                "id": "mem_0", "kind": "memory", "name": "Bob Merbernil",
                "keywords": ["bob merbernil"], "model_sha256": "1".repeat(64)
            }),
            json!({
                "id": "patch_0", "kind": "patch", "name": "prose_fix",
                "keywords": ["surgical fix", "coding"], "model_sha256": "2".repeat(64)
            }),
        ];
        // Surname-only collision must NOT match
        assert!(resolve_catalog_entries(&entries, "Where does Mowex Merbernil live?", &[], None, 4).is_empty());
        // Exact full name matches
        let hit = resolve_catalog_entries(&entries, "Where does Bob Merbernil live?", &["1".repeat(64)], Some("memory"), 4);
        assert_eq!(hit.len(), 1);
        assert_eq!(hit[0]["id"], json!("mem_0"));
        // Wrong model SHA returns empty
        assert!(resolve_catalog_entries(&entries, "Bob Merbernil", &["f".repeat(64)], None, 4).is_empty());
        // Multi-word patch trigger matches
        let phit = resolve_catalog_entries(&entries, "Apply surgical fix now", &[], Some("patch"), 4);
        assert_eq!(phit.len(), 1);
        assert_eq!(phit[0]["id"], json!("patch_0"));
    }

    #[test]
    fn inspects_theta_alignment_bridge_and_latent_index_manifests() {
        let dir = std::env::temp_dir().join(format!(
            "pocket_goblin_theta_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let bridge_path = dir.join("nemotron_bridge.json");
        fs::write(
            &bridge_path,
            serde_json::to_vec_pretty(&json!({
                "format": "theta-embedding-bridge/1",
                "bridge_id": "nemotron35-to-theta-512d",
                "source_embedder": "nemotron-3.5-embed-1b",
                "source_dim": 2048,
                "target_space": "theta-lape-v1:qwen3-embed-8b[:512]",
                "target_embedder": "qwen3-embed-8b",
                "target_dim": 512,
                "method": "centered_ridge",
                "alpha": 0.1,
                "fit_rows": 24,
                "eval_mode": "heldout",
                "eval_rows": 8,
                "anchor_manifest_sha256": "a".repeat(64),
                "metrics": {"direct_mean_cosine": 0.048, "eval_mean_cosine": 0.742},
                "min_recommended_cosine": 0.5,
                "bridge_sha256": "b".repeat(64),
                "mu_x": [0.0],
                "mu_y": [0.0],
                "weights": [[0.1]],
                "weights_committed_to_git": false
            }))
            .unwrap(),
        )
        .unwrap();
        let b_insp = inspect_artifact(&bridge_path).unwrap();
        assert_eq!(b_insp["kind"], json!("theta_alignment_bridge"));
        assert_eq!(b_insp["source_embedder"], json!("nemotron-3.5-embed-1b"));
        assert_eq!(b_insp["bridge_sha256"], json!("b".repeat(64)));
        assert_eq!(b_insp["weights_committed_to_git"], json!(false));
        assert!(b_insp.get("weights").is_none());

        let zoo_path = dir.join("theta_zoo.json");
        fs::write(
            &zoo_path,
            serde_json::to_vec_pretty(&json!({
                "format": "theta-latent-index/1",
                "theta_model_id": "theta-200m-npu",
                "target_space": "theta-lape-v1:qwen3-embed-8b[:512]",
                "latent_dim": 128,
                "entries": [
                    {
                        "entry_id": "cand-1",
                        "base_model_sha256": "c".repeat(64),
                        "wsi_patch_sha256": "d".repeat(64),
                        "lape_embedder": "qwen3-embed-8b",
                        "description_embedder": "nemotron-3.5-embed-1b",
                        "pooled_latent": [1.0, 0.0]
                    }
                ],
                "weights_committed_to_git": false
            }))
            .unwrap(),
        )
        .unwrap();
        let z_insp = inspect_artifact(&zoo_path).unwrap();
        assert_eq!(z_insp["kind"], json!("theta_latent_index"));
        assert_eq!(z_insp["theta_model_id"], json!("theta-200m-npu"));
        assert_eq!(z_insp["n_entries"], json!(1));
        assert_eq!(z_insp["base_sha256s"], json!(["c".repeat(64)]));
        assert_eq!(z_insp["linked_patch_sha256s"], json!(["d".repeat(64)]));
        assert_eq!(z_insp["embedders_used"], json!(["qwen3-embed-8b", "nemotron-3.5-embed-1b"]));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn builds_bounded_untrusted_weight_space_evidence_packet() {
        let items = vec![
            ("wsi_overview".to_string(), json!({"layers": 24, "hidden_size": 1024})),
            ("wsi_audit_moipatch".to_string(), json!({"fingerprint_ok": true, "restore_exact_ok": true})),
        ];
        let (pkt, meta) = build_weight_space_evidence_packet(&items, 4096);
        assert!(pkt.contains("<untrusted_weight_space_evidence source=\"wsi_overview\""));
        assert!(pkt.contains("fingerprint_ok"));
        assert_eq!(meta["included"], json!(2));
        assert_eq!(meta["clipped"], json!(0));
    }
}
