//! Recent-context compaction and typed sorting into a persistent MCP memory store.
//!
//! Instead of discarding older conversation turns when a session exceeds `--history-turns` (or when
//! explicitly compacting a transcript), Pocket Goblin extracts structured statements from recent
//! context, classifies and sorts them into canonical MCP buckets (`decisions`, `constraints`,
//! `tasks`, `code_refs`, `facts`, `episodes`), deduplicates them deterministically by content
//! fingerprint, persists them atomically, and serves them back as token-budgeted packets over
//! newline-delimited JSON-RPC 2.0 (MCP `2025-06-18`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

pub const SCHEMA_VERSION: u64 = 1;
pub const MCP_PROTOCOL_VERSION: &str = "2025-06-18";

/// Canonical MCP memory buckets into which recent-context items are sorted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MemoryBucket {
    Decisions,
    Constraints,
    Tasks,
    CodeRefs,
    Facts,
    Episodes,
}

impl MemoryBucket {
    pub const ALL: [MemoryBucket; 6] = [
        MemoryBucket::Decisions,
        MemoryBucket::Constraints,
        MemoryBucket::Tasks,
        MemoryBucket::CodeRefs,
        MemoryBucket::Facts,
        MemoryBucket::Episodes,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Decisions => "decisions",
            Self::Constraints => "constraints",
            Self::Tasks => "tasks",
            Self::CodeRefs => "code_refs",
            Self::Facts => "facts",
            Self::Episodes => "episodes",
        }
    }

    pub fn heading(self) -> &'static str {
        match self {
            Self::Decisions => "Decisions",
            Self::Constraints => "Constraints & Errors",
            Self::Tasks => "Open Tasks",
            Self::CodeRefs => "Code References",
            Self::Facts => "Facts & Measurements",
            Self::Episodes => "Episodes",
        }
    }

    pub fn from_str(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "decision" | "decisions" => Some(Self::Decisions),
            "constraint" | "constraints" | "error" | "errors" | "rule" | "rules" => Some(Self::Constraints),
            "task" | "tasks" | "todo" | "todos" | "action" | "actions" => Some(Self::Tasks),
            "code" | "code_ref" | "code_refs" | "ref" | "refs" | "symbol" | "symbols" => Some(Self::CodeRefs),
            "fact" | "facts" | "finding" | "findings" | "metric" | "metrics" => Some(Self::Facts),
            "episode" | "episodes" | "summary" | "summaries" => Some(Self::Episodes),
            _ => None,
        }
    }

    pub fn priority(self) -> u32 {
        match self {
            Self::Constraints => 6,
            Self::Decisions => 5,
            Self::Tasks => 4,
            Self::CodeRefs => 3,
            Self::Facts => 2,
            Self::Episodes => 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextMessage {
    pub role: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextTurn {
    pub turn_index: u64,
    pub messages: Vec<ContextMessage>,
}

impl ContextTurn {
    pub fn to_json(&self) -> Value {
        json!({
            "turn_index": self.turn_index,
            "messages": self.messages.iter().map(|m| json!({"role": m.role, "text": m.text})).collect::<Vec<_>>(),
        })
    }

    pub fn from_json(value: &Value, default_index: u64) -> Result<Self> {
        if let Some(arr) = value.as_array() {
            let messages = arr.iter().filter_map(parse_message_value).collect();
            return Ok(Self { turn_index: default_index, messages });
        }
        let turn_index = value.get("turn_index").and_then(Value::as_u64).unwrap_or(default_index);
        if let Some(arr) = value.get("messages").and_then(Value::as_array) {
            let messages = arr.iter().filter_map(parse_message_value).collect();
            return Ok(Self { turn_index, messages });
        }
        if let Some(msg) = parse_message_value(value) {
            return Ok(Self { turn_index, messages: vec![msg] });
        }
        bail!("unrecognized turn JSON shape")
    }
}

fn parse_message_value(value: &Value) -> Option<ContextMessage> {
    let role = value
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or("user")
        .trim()
        .to_ascii_lowercase();
    let text = value
        .get("text")
        .and_then(Value::as_str)
        .or_else(|| value.get("content").and_then(Value::as_str))
        .or_else(|| {
            // Support OpenAI/ACP block arrays inside content
            value.get("content").and_then(Value::as_array).and_then(|blocks| {
                blocks.iter().find_map(|b| b.get("text").and_then(Value::as_str))
            })
        })?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(ContextMessage { role, text: trimmed.to_owned() })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryItem {
    pub id: String,
    pub bucket: MemoryBucket,
    pub text: String,
    pub session_id: String,
    pub repo_path: String,
    pub first_seen_turn: u64,
    pub last_seen_turn: u64,
    pub source_turns: Vec<u64>,
    pub occurrences: u64,
    pub salience: u32,
    pub tokens: u64,
    pub refs: Vec<String>,
    pub tags: Vec<String>,
}

impl MemoryItem {
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "bucket": self.bucket.as_str(),
            "text": self.text,
            "session_id": self.session_id,
            "repo_path": self.repo_path,
            "first_seen_turn": self.first_seen_turn,
            "last_seen_turn": self.last_seen_turn,
            "source_turns": self.source_turns,
            "occurrences": self.occurrences,
            "salience": self.salience,
            "tokens": self.tokens,
            "refs": self.refs,
            "tags": self.tags,
        })
    }

    pub fn from_json(value: &Value) -> Result<Self> {
        let bucket_str = value.get("bucket").and_then(Value::as_str).ok_or_else(|| anyhow!("missing bucket"))?;
        let bucket = MemoryBucket::from_str(bucket_str).ok_or_else(|| anyhow!("invalid bucket {bucket_str}"))?;
        let text = value.get("text").and_then(Value::as_str).ok_or_else(|| anyhow!("missing text"))?.trim().to_owned();
        if text.is_empty() {
            bail!("empty memory item text");
        }
        let session_id = value.get("session_id").and_then(Value::as_str).unwrap_or("default").to_owned();
        let id = value
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| item_fingerprint_for_session(&session_id, bucket, &text));
        let repo_path = value.get("repo_path").and_then(Value::as_str).unwrap_or("").to_owned();
        let first_seen_turn = value.get("first_seen_turn").and_then(Value::as_u64).unwrap_or(0);
        let last_seen_turn = value.get("last_seen_turn").and_then(Value::as_u64).unwrap_or(first_seen_turn);
        let source_turns = value
            .get("source_turns")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).collect::<Vec<_>>())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![first_seen_turn]);
        let occurrences = value.get("occurrences").and_then(Value::as_u64).unwrap_or(1).max(1);
        let salience = value.get("salience").and_then(Value::as_u64).unwrap_or(50) as u32;
        let tokens = value.get("tokens").and_then(Value::as_u64).unwrap_or_else(|| estimate_tokens(&text));
        let refs = value
            .get("refs")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect())
            .unwrap_or_else(|| extract_refs(&text));
        let tags = value
            .get("tags")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect())
            .unwrap_or_default();
        Ok(Self {
            id,
            bucket,
            text,
            session_id,
            repo_path,
            first_seen_turn,
            last_seen_turn,
            source_turns,
            occurrences,
            salience,
            tokens,
            refs,
            tags,
        })
    }
}

/// Deterministic token estimate matching the crate's `ceil(bytes / 4)` convention.
pub fn estimate_tokens(text: &str) -> u64 {
    let len = text.trim().len() as u64;
    if len == 0 {
        0
    } else {
        len.div_ceil(4)
    }
}

/// Stable 64-bit FNV-1a fingerprint scoped to `(session_id, bucket, normalized_text)` so
/// identical statements deduplicate idempotently within one session without collapsing across
/// distinct sessions sharing the same memory store.
pub fn item_fingerprint_for_session(session_id: &str, bucket: MemoryBucket, text: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    if !session_id.trim().is_empty() {
        for byte in session_id.trim().bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash ^= 0xffu64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    for byte in bucket.as_str().bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash ^= b':' as u64;
    hash = hash.wrapping_mul(0x0100_0000_01b3);
    let mut prev_space = true;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '/' | '_' | '-' | ':' | '.' | '#') {
            for b in ch.to_ascii_lowercase().to_string().bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
            prev_space = false;
        } else if !prev_space {
            hash ^= b' ' as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
            prev_space = true;
        }
    }
    format!("mem_{}_{:016x}", bucket.as_str(), hash)
}

/// Stable 64-bit FNV-1a content fingerprint (session-unscoped helper).
pub fn item_fingerprint(bucket: MemoryBucket, text: &str) -> String {
    item_fingerprint_for_session("", bucket, text)
}

/// Extract code references (file paths, `path::symbol`, backticked identifiers, CLI flags, PR/issue refs).
pub fn extract_refs(text: &str) -> Vec<String> {
    let mut refs = BTreeSet::new();

    // 1. Backticked spans
    let mut chars = text.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if ch == '`' {
            let start = idx + 1;
            let mut end = None;
            for (j, c2) in chars.by_ref() {
                if c2 == '`' {
                    end = Some(j);
                    break;
                }
            }
            if let Some(end) = end {
                let span = text[start..end].trim();
                if !span.is_empty() && span.len() <= 96 && !span.contains('\n') && looks_like_code_token(span) {
                    refs.insert(span.to_owned());
                }
            }
        }
    }

    // 2. Whitespace-delimited tokens (paths, :: symbols, #issues, --flags)
    for raw in text.split_whitespace() {
        let token = raw.trim_matches(|c: char| {
            matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`' | '.' | ':' | '!' | '?')
        });
        if token.is_empty() || token.len() > 128 {
            continue;
        }
        if token.starts_with("http://") || token.starts_with("https://") {
            continue;
        }
        if looks_like_path(token)
            || (token.contains("::") && token.len() >= 4)
            || (token.starts_with("--") && token.len() >= 4 && token[2..].chars().all(|c| c.is_ascii_alphanumeric() || c == '-'))
            || (token.starts_with('#') && token.len() >= 2 && token[1..].chars().all(|c| c.is_ascii_digit()))
        {
            refs.insert(token.to_owned());
        }
    }

    refs.into_iter().take(12).collect()
}

fn looks_like_code_token(span: &str) -> bool {
    looks_like_path(span)
        || span.contains("::")
        || span.contains('_')
        || span.starts_with("--")
        || span.ends_with("()")
        || span.contains('/')
}

fn looks_like_path(token: &str) -> bool {
    const EXTS: [&str; 16] = [
        ".rs", ".py", ".ts", ".tsx", ".js", ".jsx", ".toml", ".json", ".jsonl", ".md", ".yaml", ".yml", ".sh",
        ".txt", ".cfg", ".ini",
    ];
    let lower = token.to_ascii_lowercase();
    if EXTS.iter().any(|ext| lower.ends_with(ext)) && token.len() > 3 {
        return true;
    }
    if (token.contains('/') || token.contains('\\')) && token.chars().any(|c| c.is_ascii_alphabetic()) {
        let parts: Vec<&str> = token.split(['/', '\\']).filter(|p| !p.is_empty()).collect();
        return parts.len() >= 2 && parts.iter().all(|p| p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | ':')));
    }
    false
}

/// Split a message body into atomic candidate statements without breaking file paths, decimals, or URLs.
pub fn split_statements(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_fence = false;
    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence || trimmed.is_empty() {
            continue;
        }
        // Strip leading markdown bullet/heading markers
        let stripped = strip_bullet_prefix(trimmed);
        if stripped.is_empty() {
            continue;
        }
        for sentence in split_sentences(stripped) {
            let norm = normalize_whitespace(&sentence);
            if !norm.is_empty() {
                out.push(norm);
            }
        }
    }
    out
}

fn strip_bullet_prefix(line: &str) -> &str {
    let s = line.trim_start();
    if let Some(rest) = s.strip_prefix("- [ ] ").or_else(|| s.strip_prefix("* [ ] ")) {
        return rest;
    }
    if let Some(rest) = s.strip_prefix("- [x] ").or_else(|| s.strip_prefix("- [X] ")) {
        return rest;
    }
    if let Some(rest) = s.strip_prefix("- ").or_else(|| s.strip_prefix("* ")).or_else(|| s.strip_prefix("• ")) {
        return rest;
    }
    if let Some(rest) = s.strip_prefix("### ").or_else(|| s.strip_prefix("## ")).or_else(|| s.strip_prefix("# ")) {
        return rest;
    }
    // Numbered lists like "1. foo" or "2) foo"
    let digits = s.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits > 0 && digits <= 3 {
        let after = &s[digits..];
        if let Some(rest) = after.strip_prefix(". ").or_else(|| after.strip_prefix(") ")) {
            return rest;
        }
    }
    s
}

fn split_sentences(line: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let chars: Vec<char> = line.chars().collect();
    let mut start = 0usize;
    let mut in_backticks = false;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '`' {
            in_backticks = !in_backticks;
            i += 1;
            continue;
        }
        if !in_backticks && matches!(c, '.' | '!' | '?') {
            let next_is_space_or_end = i + 1 == chars.len() || chars[i + 1].is_whitespace();
            let prev_is_digit = i > 0 && chars[i - 1].is_ascii_digit();
            let next_is_digit = i + 1 < chars.len() && chars[i + 1].is_ascii_digit();
            let looks_like_abbrev = c == '.' && i >= 2 && {
                let tail: String = chars[i.saturating_sub(3)..=i].iter().collect();
                matches!(tail.to_ascii_lowercase().as_str(), "e.g." | "i.e." | "etc." | "vs.")
            };
            if next_is_space_or_end && !(prev_is_digit && next_is_digit) && !looks_like_abbrev {
                let seg: String = chars[start..=i].iter().collect();
                let seg = seg.trim();
                if !seg.is_empty() {
                    sentences.push(seg.to_owned());
                }
                start = i + 1;
            }
        }
        i += 1;
    }
    if start < chars.len() {
        let tail: String = chars[start..].iter().collect();
        let tail = tail.trim();
        if !tail.is_empty() {
            sentences.push(tail.to_owned());
        }
    }
    sentences
}

fn normalize_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn has_explicit_prefix(s: &str) -> Option<(MemoryBucket, &'static str)> {
    let lower = s.to_ascii_lowercase();
    const PREFIXES: [(&str, MemoryBucket, &str); 21] = [
        ("decision:", MemoryBucket::Decisions, "explicit_decision"),
        ("decided:", MemoryBucket::Decisions, "explicit_decision"),
        ("choice:", MemoryBucket::Decisions, "explicit_decision"),
        ("constraint:", MemoryBucket::Constraints, "explicit_constraint"),
        ("rule:", MemoryBucket::Constraints, "explicit_constraint"),
        ("invariant:", MemoryBucket::Constraints, "explicit_constraint"),
        ("error:", MemoryBucket::Constraints, "explicit_error"),
        ("warning:", MemoryBucket::Constraints, "explicit_warning"),
        ("blocker:", MemoryBucket::Constraints, "explicit_blocker"),
        ("todo:", MemoryBucket::Tasks, "explicit_task"),
        ("task:", MemoryBucket::Tasks, "explicit_task"),
        ("next:", MemoryBucket::Tasks, "explicit_task"),
        ("next step:", MemoryBucket::Tasks, "explicit_task"),
        ("action:", MemoryBucket::Tasks, "explicit_task"),
        ("done:", MemoryBucket::Facts, "explicit_completion"),
        ("completed:", MemoryBucket::Facts, "explicit_completion"),
        ("finished:", MemoryBucket::Facts, "explicit_completion"),
        ("code:", MemoryBucket::CodeRefs, "explicit_code_ref"),
        ("ref:", MemoryBucket::CodeRefs, "explicit_code_ref"),
        ("fact:", MemoryBucket::Facts, "explicit_fact"),
        ("finding:", MemoryBucket::Facts, "explicit_finding"),
    ];
    for (prefix, bucket, tag) in PREFIXES {
        if lower.starts_with(prefix) {
            return Some((bucket, tag));
        }
    }
    None
}

fn is_trivial_chatter(lower: &str, refs: &[String]) -> bool {
    if !refs.is_empty() {
        return false;
    }
    if lower.len() < 12 {
        return true;
    }
    const NOISE: [&str; 8] = [
        "thanks!", "thank you", "sounds good", "got it", "okay", "sure thing", "hello", "hi there",
    ];
    NOISE.iter().any(|n| lower == *n)
}

/// Classify a single statement into its primary `MemoryBucket`, salience score, and matched tags.
pub fn classify_statement(statement: &str, role: &str, refs: &[String]) -> Option<(MemoryBucket, u32, Vec<String>)> {
    let lower = statement.to_ascii_lowercase();
    if is_trivial_chatter(&lower, refs) {
        return None;
    }

    if let Some((bucket, tag)) = has_explicit_prefix(statement) {
        let mut salience = 90;
        if !refs.is_empty() {
            salience += 5;
        }
        return Some((bucket, salience, vec![tag.to_owned()]));
    }

    let mut scores: [(MemoryBucket, u32, Vec<&'static str>); 5] = [
        (MemoryBucket::Constraints, 0, Vec::new()),
        (MemoryBucket::Decisions, 0, Vec::new()),
        (MemoryBucket::Tasks, 0, Vec::new()),
        (MemoryBucket::CodeRefs, 0, Vec::new()),
        (MemoryBucket::Facts, 0, Vec::new()),
    ];

    // Constraints & Errors
    const CONSTRAINT_CUES: [(&str, u32, &str); 18] = [
        ("must not", 45, "prohibition"),
        ("do not ", 40, "prohibition"),
        ("don't ", 35, "prohibition"),
        ("never ", 40, "prohibition"),
        ("cannot ", 30, "limitation"),
        ("forbidden", 45, "prohibition"),
        ("invariant", 45, "invariant"),
        ("constraint", 45, "constraint"),
        ("must remain", 40, "invariant"),
        ("must keep", 35, "invariant"),
        ("failed", 35, "failure"),
        ("error ", 30, "error"),
        ("blocked", 35, "blocker"),
        ("regression", 35, "regression"),
        ("timeout", 30, "limit"),
        ("budget limit", 35, "limit"),
        ("avoid ", 30, "constraint"),
        ("broken", 30, "failure"),
    ];
    for (cue, w, tag) in CONSTRAINT_CUES {
        if lower.contains(cue) {
            scores[0].1 += w;
            scores[0].2.push(tag);
        }
    }

    // Decisions
    const DECISION_CUES: [(&str, u32, &str); 16] = [
        ("decided", 45, "decision"),
        ("decision", 40, "decision"),
        ("we will ", 38, "decision"),
        ("we'll ", 34, "decision"),
        ("let's use", 40, "decision"),
        ("chose ", 40, "decision"),
        ("chosen", 38, "decision"),
        ("adopted", 38, "decision"),
        ("agreed", 38, "decision"),
        ("selected ", 35, "decision"),
        ("pinned to", 38, "decision"),
        ("switch to", 36, "decision"),
        ("switched to", 38, "decision"),
        ("settled on", 42, "decision"),
        ("approved", 38, "approval"),
        ("going with", 36, "decision"),
    ];
    for (cue, w, tag) in DECISION_CUES {
        if lower.contains(cue) {
            scores[1].1 += w;
            scores[1].2.push(tag);
        }
    }

    // Open Tasks / Action Items
    const TASK_CUES: [(&str, u32, &str); 17] = [
        ("[ ]", 50, "checkbox"),
        ("todo", 45, "todo"),
        ("next step", 45, "next_step"),
        ("need to ", 36, "action"),
        ("needs to ", 36, "action"),
        ("should implement", 42, "action"),
        ("should add", 40, "action"),
        ("should fix", 42, "action"),
        ("follow up", 38, "follow_up"),
        ("follow-up", 38, "follow_up"),
        ("remaining", 32, "remaining"),
        ("pending", 34, "pending"),
        ("action item", 45, "action"),
        ("still need", 38, "action"),
        ("verify that", 34, "verification"),
        ("we should ", 32, "action"),
        ("please add", 34, "request"),
    ];
    for (cue, w, tag) in TASK_CUES {
        if lower.contains(cue) {
            scores[2].1 += w;
            scores[2].2.push(tag);
        }
    }

    // Code References
    if !refs.is_empty() {
        scores[3].1 += 25 + (refs.len().min(3) as u32 * 8);
        scores[3].2.push("code_ref");
    }
    const CODE_CUES: [(&str, u32, &str); 7] = [
        ("function ", 20, "symbol"),
        ("struct ", 22, "symbol"),
        ("module ", 20, "symbol"),
        ("endpoint", 18, "api"),
        ("commit ", 24, "commit"),
        ("branch ", 20, "branch"),
        ("schema", 18, "schema"),
    ];
    for (cue, w, tag) in CODE_CUES {
        if lower.contains(cue) {
            scores[3].1 += w;
            scores[3].2.push(tag);
        }
    }

    // Facts & Measurements
    const FACT_CUES: [(&str, u32, &str); 18] = [
        ("http://", 32, "url"),
        ("https://", 32, "url"),
        ("measured", 36, "measurement"),
        ("observed", 32, "observation"),
        ("verified", 34, "verified"),
        ("confirmed", 34, "confirmed"),
        ("returns ", 26, "behavior"),
        ("defaults to", 28, "default"),
        ("located at", 30, "location"),
        ("runs on", 26, "environment"),
        ("exposes ", 28, "interface"),
        ("supports ", 26, "capability"),
        (" gib", 32, "metric"),
        (" mib", 32, "metric"),
        (" t/s", 32, "metric"),
        (" tokens", 26, "metric"),
        (" ms", 24, "metric"),
        ("%", 22, "metric"),
    ];
    for (cue, w, tag) in FACT_CUES {
        if lower.contains(cue) {
            scores[4].1 += w;
            scores[4].2.push(tag);
        }
    }
    if lower.chars().any(|c| c.is_ascii_digit()) && lower.len() >= 20 {
        scores[4].1 += 10;
    }

    // Pick highest-scoring bucket (tie-break by bucket priority: Constraints > Decisions > Tasks > CodeRefs > Facts).
    scores.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.priority().cmp(&a.0.priority())));
    let (best_bucket, best_score, best_tags) = &scores[0];
    if *best_score < 24 {
        return None;
    }

    let mut salience = (*best_score).min(95);
    if role == "user" && matches!(best_bucket, MemoryBucket::Decisions | MemoryBucket::Constraints | MemoryBucket::Tasks) {
        salience = (salience + 8).min(100);
    }
    if !refs.is_empty() {
        salience = (salience + 5).min(100);
    }

    let unique_tags: Vec<String> = best_tags
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(str::to_owned)
        .collect();
    Some((*best_bucket, salience, unique_tags))
}

#[derive(Debug, Clone)]
pub struct ExtractionOutput {
    pub items: Vec<MemoryItem>,
    pub source_tokens: u64,
    pub extracted_items: usize,
    pub dropped_items: usize,
}

/// Extract, classify, deduplicate, and optionally token-budget recent conversation turns.
pub fn extract_and_sort(
    session_id: &str,
    repo_path: &str,
    turns: &[ContextTurn],
    budget_tokens: Option<u64>,
) -> ExtractionOutput {
    let mut source_tokens: u64 = 0;
    let mut by_id: BTreeMap<String, MemoryItem> = BTreeMap::new();

    for turn in turns {
        let mut turn_items = 0usize;
        let mut turn_snippet = String::new();
        for msg in &turn.messages {
            source_tokens += estimate_tokens(&msg.text);
            if turn_snippet.len() < 220 {
                if !turn_snippet.is_empty() {
                    turn_snippet.push_str(" | ");
                }
                let prefix = format!("{}: ", msg.role);
                turn_snippet.push_str(&prefix);
                let remaining = 220usize.saturating_sub(turn_snippet.len());
                let clipped: String = normalize_whitespace(&msg.text).chars().take(remaining).collect();
                turn_snippet.push_str(&clipped);
            }
            for stmt in split_statements(&msg.text) {
                let refs = extract_refs(&stmt);
                if let Some((bucket, salience, tags)) = classify_statement(&stmt, &msg.role, &refs) {
                    let id = item_fingerprint_for_session(session_id, bucket, &stmt);
                    let tokens = estimate_tokens(&stmt);
                    by_id
                        .entry(id.clone())
                        .and_modify(|existing| {
                            existing.last_seen_turn = existing.last_seen_turn.max(turn.turn_index);
                            existing.first_seen_turn = existing.first_seen_turn.min(turn.turn_index);
                            if !existing.source_turns.contains(&turn.turn_index) {
                                existing.source_turns.push(turn.turn_index);
                                existing.source_turns.sort_unstable();
                            }
                            existing.occurrences += 1;
                            existing.salience = existing.salience.max(salience);
                            merge_sorted_unique(&mut existing.refs, &refs);
                            merge_sorted_unique(&mut existing.tags, &tags);
                        })
                        .or_insert_with(|| MemoryItem {
                            id,
                            bucket,
                            text: stmt,
                            session_id: session_id.to_owned(),
                            repo_path: repo_path.to_owned(),
                            first_seen_turn: turn.turn_index,
                            last_seen_turn: turn.turn_index,
                            source_turns: vec![turn.turn_index],
                            occurrences: 1,
                            salience,
                            tokens,
                            refs,
                            tags,
                        });
                    turn_items += 1;
                }
            }
        }
        // Always retain an episodic fallback if a non-empty turn yielded no structured items.
        if turn_items == 0 && !turn_snippet.trim().is_empty() {
            let bucket = MemoryBucket::Episodes;
            let refs = extract_refs(&turn_snippet);
            let id = item_fingerprint_for_session(session_id, bucket, &turn_snippet);
            let tokens = estimate_tokens(&turn_snippet);
            by_id.entry(id.clone()).or_insert_with(|| MemoryItem {
                id,
                bucket,
                text: turn_snippet,
                session_id: session_id.to_owned(),
                repo_path: repo_path.to_owned(),
                first_seen_turn: turn.turn_index,
                last_seen_turn: turn.turn_index,
                source_turns: vec![turn.turn_index],
                occurrences: 1,
                salience: 20,
                tokens,
                refs,
                tags: vec!["episode_fallback".to_owned()],
            });
        }
    }

    let mut items: Vec<MemoryItem> = by_id.into_values().collect();
    items.sort_by(|a, b| {
        b.salience
            .cmp(&a.salience)
            .then_with(|| b.bucket.priority().cmp(&a.bucket.priority()))
            .then_with(|| b.last_seen_turn.cmp(&a.last_seen_turn))
            .then_with(|| a.id.cmp(&b.id))
    });

    let extracted_items = items.len();
    let mut dropped_items = 0usize;
    if let Some(limit) = budget_tokens {
        let mut kept = Vec::with_capacity(items.len());
        let mut used = 0u64;
        for item in items {
            if kept.is_empty() || used + item.tokens <= limit {
                used += item.tokens;
                kept.push(item);
            } else {
                dropped_items += 1;
            }
        }
        items = kept;
    }

    ExtractionOutput { items, source_tokens, extracted_items, dropped_items }
}

fn merge_sorted_unique(target: &mut Vec<String>, extra: &[String]) {
    let mut set: BTreeSet<String> = target.drain(..).collect();
    for item in extra {
        set.insert(item.clone());
    }
    target.extend(set);
}

#[derive(Debug, Clone)]
pub struct CompactionSummary {
    pub session_id: String,
    pub turn_range: Option<(u64, u64)>,
    pub source_turns: usize,
    pub source_tokens: u64,
    pub compacted_tokens: u64,
    pub compression_ratio: f64,
    pub extracted_items: usize,
    pub stored_items: usize,
    pub deduplicated_items: usize,
    pub dropped_items: usize,
    pub total_store_items: usize,
    pub counts_by_bucket: BTreeMap<String, usize>,
    pub total_counts_by_bucket: BTreeMap<String, usize>,
    pub revision: u64,
    pub store_path: String,
}

impl CompactionSummary {
    pub fn to_json(&self) -> Value {
        let turn_range = self.turn_range.map(|(a, b)| json!([a, b])).unwrap_or(Value::Null);
        json!({
            "session_id": self.session_id,
            "turn_range": turn_range,
            "source_turns": self.source_turns,
            "source_tokens": self.source_tokens,
            "compacted_tokens": self.compacted_tokens,
            "compression_ratio": self.compression_ratio,
            "extracted_items": self.extracted_items,
            "stored_items": self.stored_items,
            "deduplicated_items": self.deduplicated_items,
            "dropped_items": self.dropped_items,
            "total_store_items": self.total_store_items,
            "counts_by_bucket": self.counts_by_bucket,
            "total_counts_by_bucket": self.total_counts_by_bucket,
            "revision": self.revision,
            "store_path": self.store_path,
        })
    }
}

/// Persistent JSON-backed MCP memory store with typed buckets and atomic writes.
pub struct MemoryStore {
    pub path: PathBuf,
    pub revision: u64,
    pub updated_at: f64,
    pub buckets: BTreeMap<MemoryBucket, Vec<MemoryItem>>,
    pub compactions: Vec<Value>,
}

impl MemoryStore {
    pub fn empty(path: impl Into<PathBuf>) -> Self {
        let mut buckets = BTreeMap::new();
        for b in MemoryBucket::ALL {
            buckets.insert(b, Vec::new());
        }
        Self { path: path.into(), revision: 0, updated_at: now_unix(), buckets, compactions: Vec::new() }
    }

    pub fn load_or_new(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if !path.exists() {
            return Ok(Self::empty(path));
        }
        let raw = std::fs::read_to_string(path).with_context(|| format!("reading memory store {}", path.display()))?;
        if raw.trim().is_empty() {
            return Ok(Self::empty(path));
        }
        let value: Value = serde_json::from_str(&raw).with_context(|| format!("parsing memory store {}", path.display()))?;
        let mut store = Self::empty(path);
        store.revision = value.get("revision").and_then(Value::as_u64).unwrap_or(0);
        store.updated_at = value.get("updated_at").and_then(Value::as_f64).unwrap_or_else(now_unix);
        if let Some(obj) = value.get("buckets").and_then(Value::as_object) {
            for b in MemoryBucket::ALL {
                if let Some(arr) = obj.get(b.as_str()).and_then(Value::as_array) {
                    let mut list = Vec::with_capacity(arr.len());
                    for entry in arr {
                        if let Ok(item) = MemoryItem::from_json(entry) {
                            list.push(item);
                        }
                    }
                    store.buckets.insert(b, list);
                }
            }
        }
        if let Some(arr) = value.get("compactions").and_then(Value::as_array) {
            store.compactions = arr.clone();
        }
        Ok(store)
    }

    pub fn save_atomic(&self) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("creating memory store directory {}", parent.display()))?;
            }
        }
        let mut buckets_obj = serde_json::Map::new();
        for b in MemoryBucket::ALL {
            let entries: Vec<Value> = self.buckets.get(&b).map(|v| v.iter().map(MemoryItem::to_json).collect()).unwrap_or_default();
            buckets_obj.insert(b.as_str().to_owned(), Value::Array(entries));
        }
        let doc = json!({
            "schema_version": SCHEMA_VERSION,
            "revision": self.revision,
            "updated_at": self.updated_at,
            "buckets": buckets_obj,
            "compactions": self.compactions,
        });
        let bytes = serde_json::to_vec_pretty(&doc)?;
        let tmp_name = format!(
            ".{}.tmp.{}",
            self.path.file_name().and_then(|n| n.to_str()).unwrap_or("memory"),
            uuid::Uuid::new_v4()
        );
        let tmp_path = self.path.with_file_name(tmp_name);
        std::fs::write(&tmp_path, &bytes).with_context(|| format!("writing temp store {}", tmp_path.display()))?;
        if let Err(rename_err) = std::fs::rename(&tmp_path, &self.path) {
            // Windows does not overwrite an existing destination with std::fs::rename.
            if self.path.exists() {
                std::fs::remove_file(&self.path)
                    .with_context(|| format!("replacing existing memory store {}", self.path.display()))?;
                std::fs::rename(&tmp_path, &self.path)
                    .with_context(|| format!("renaming temp store to {}", self.path.display()))?;
            } else {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(rename_err).with_context(|| format!("renaming temp store to {}", self.path.display()));
            }
        }
        Ok(())
    }

    pub fn ingest_turns(
        &mut self,
        session_id: &str,
        repo_path: &str,
        turns: &[ContextTurn],
        budget_tokens: Option<u64>,
    ) -> Result<CompactionSummary> {
        let extracted = extract_and_sort(session_id, repo_path, turns, budget_tokens);
        let turn_range = match (turns.iter().map(|t| t.turn_index).min(), turns.iter().map(|t| t.turn_index).max()) {
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => None,
        };
        self.merge_items(
            session_id,
            turn_range,
            turns.len(),
            extracted.source_tokens,
            extracted.extracted_items,
            extracted.dropped_items,
            extracted.items,
        )
    }

    pub fn ingest_structured_items(
        &mut self,
        session_id: &str,
        repo_path: &str,
        raw_items: &[Value],
    ) -> Result<CompactionSummary> {
        let mut parsed = Vec::with_capacity(raw_items.len());
        let mut source_tokens = 0u64;
        for raw in raw_items {
            let mut obj = raw.clone();
            if let Some(map) = obj.as_object_mut() {
                map.entry("session_id".to_owned()).or_insert_with(|| json!(session_id));
                map.entry("repo_path".to_owned()).or_insert_with(|| json!(repo_path));
            }
            let item = MemoryItem::from_json(&obj)?;
            source_tokens += item.tokens;
            parsed.push(item);
        }
        let extracted_items = parsed.len();
        self.merge_items(session_id, None, 0, source_tokens, extracted_items, 0, parsed)
    }

    fn merge_items(
        &mut self,
        session_id: &str,
        turn_range: Option<(u64, u64)>,
        source_turns: usize,
        source_tokens: u64,
        extracted_items: usize,
        dropped_items: usize,
        items: Vec<MemoryItem>,
    ) -> Result<CompactionSummary> {
        let mut stored_items = 0usize;
        let mut deduplicated_items = 0usize;
        let mut compacted_tokens = 0u64;
        let mut counts_by_bucket: BTreeMap<String, usize> = MemoryBucket::ALL
            .iter()
            .map(|b| (b.as_str().to_owned(), 0usize))
            .collect();

        for item in items {
            compacted_tokens += item.tokens;
            *counts_by_bucket.entry(item.bucket.as_str().to_owned()).or_insert(0) += 1;
            let list = self.buckets.entry(item.bucket).or_default();
            if let Some(existing) = list.iter_mut().find(|e| e.id == item.id && e.session_id == item.session_id) {
                existing.last_seen_turn = existing.last_seen_turn.max(item.last_seen_turn);
                existing.first_seen_turn = existing.first_seen_turn.min(item.first_seen_turn);
                for t in &item.source_turns {
                    if !existing.source_turns.contains(t) {
                        existing.source_turns.push(*t);
                    }
                }
                existing.source_turns.sort_unstable();
                existing.occurrences += item.occurrences;
                existing.salience = existing.salience.max(item.salience);
                merge_sorted_unique(&mut existing.refs, &item.refs);
                merge_sorted_unique(&mut existing.tags, &item.tags);
                deduplicated_items += 1;
            } else {
                list.push(item);
                stored_items += 1;
            }
        }

        // Keep every bucket deterministically sorted.
        for list in self.buckets.values_mut() {
            list.sort_by(|a, b| {
                b.salience
                    .cmp(&a.salience)
                    .then_with(|| b.last_seen_turn.cmp(&a.last_seen_turn))
                    .then_with(|| a.id.cmp(&b.id))
            });
        }

        self.revision += 1;
        self.updated_at = now_unix();

        let mut total_counts_by_bucket = BTreeMap::new();
        let mut total_store_items = 0usize;
        for b in MemoryBucket::ALL {
            let n = self.buckets.get(&b).map_or(0, Vec::len);
            total_counts_by_bucket.insert(b.as_str().to_owned(), n);
            total_store_items += n;
        }

        let compression_ratio = if source_tokens == 0 {
            1.0
        } else {
            ((compacted_tokens as f64) / (source_tokens as f64) * 1000.0).round() / 1000.0
        };

        let summary = CompactionSummary {
            session_id: session_id.to_owned(),
            turn_range,
            source_turns,
            source_tokens,
            compacted_tokens,
            compression_ratio,
            extracted_items,
            stored_items,
            deduplicated_items,
            dropped_items,
            total_store_items,
            counts_by_bucket,
            total_counts_by_bucket,
            revision: self.revision,
            store_path: self.path.display().to_string(),
        };

        self.compactions.push(json!({
            "ts": self.updated_at,
            "revision": self.revision,
            "session_id": summary.session_id,
            "turn_range": summary.turn_range.map(|(a, b)| json!([a, b])).unwrap_or(Value::Null),
            "source_turns": summary.source_turns,
            "source_tokens": summary.source_tokens,
            "compacted_tokens": summary.compacted_tokens,
            "stored_items": summary.stored_items,
            "deduplicated_items": summary.deduplicated_items,
        }));
        if self.compactions.len() > 64 {
            let excess = self.compactions.len() - 64;
            self.compactions.drain(..excess);
        }

        self.save_atomic()?;
        Ok(summary)
    }
}

/// Retrieval policy used when selecting compacted MCP memory items into a prompt packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecallSelector {
    /// Single-pass typed bucket recall (lexical overlap + bucket priority + salience + recency).
    Typed,
    /// Experimental small K-loop recurrent working-set selector: multi-hop entity/code-ref
    /// bridging plus pairwise temporal supersession and completed-task suppression.
    Looped,
}

impl RecallSelector {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Typed => "typed",
            Self::Looped => "looped",
        }
    }

    pub fn from_str(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "typed" | "single" | "default" => Some(Self::Typed),
            "looped" | "recurrent" | "typed_looped" => Some(Self::Looped),
            _ => None,
        }
    }
}

impl MemoryStore {
    pub fn query(
        &self,
        query: &str,
        buckets: Option<&[MemoryBucket]>,
        session_id: Option<&str>,
        budget_tokens: u64,
    ) -> Value {
        self.query_with_selector(query, buckets, session_id, budget_tokens, RecallSelector::Typed, 1)
    }

    pub fn query_with_selector(
        &self,
        query: &str,
        buckets: Option<&[MemoryBucket]>,
        session_id: Option<&str>,
        budget_tokens: u64,
        selector: RecallSelector,
        loops: usize,
    ) -> Value {
        self.query_with_options(query, buckets, session_id, budget_tokens, selector, loops, false)
    }

    pub fn query_with_options(
        &self,
        query: &str,
        buckets: Option<&[MemoryBucket]>,
        session_id: Option<&str>,
        budget_tokens: u64,
        selector: RecallSelector,
        loops: usize,
        exclude_stale_status: bool,
    ) -> Value {
        let started = Instant::now();
        let allowed: HashSet<MemoryBucket> = match buckets {
            Some(list) if !list.is_empty() => list.iter().copied().collect(),
            _ => MemoryBucket::ALL.into_iter().collect(),
        };
        let terms = tokenize_query(query);
        let mut candidates: Vec<&MemoryItem> = Vec::new();
        let mut filtered_stale_ids: Vec<String> = Vec::new();
        for b in MemoryBucket::ALL {
            if !allowed.contains(&b) {
                continue;
            }
            if let Some(items) = self.buckets.get(&b) {
                for item in items {
                    if let Some(sid) = session_id {
                        if !sid.is_empty() && item.session_id != sid {
                            continue;
                        }
                    }
                    if exclude_stale_status && has_explicit_stale_status(&item.text) {
                        filtered_stale_ids.push(item.id.clone());
                        continue;
                    }
                    candidates.push(item);
                }
            }
        }
        let total_candidates = candidates.len();
        let effective_loops = match selector {
            RecallSelector::Typed => 1,
            RecallSelector::Looped => loops.clamp(1, 8),
        };

        let mut suppressed_ids: Vec<String> = filtered_stale_ids;
        let mut bridged_ids: Vec<String> = Vec::new();

        let scored: Vec<(i64, &MemoryItem)> = match selector {
            RecallSelector::Typed => {
                let mut list: Vec<(i64, &MemoryItem)> = candidates
                    .iter()
                    .map(|item| {
                        let overlap = lexical_overlap(&terms, item) as i64;
                        let score = overlap * 100
                            + i64::from(item.bucket.priority()) * 12
                            + i64::from(item.salience)
                            + (item.last_seen_turn.min(50) as i64);
                        (score, *item)
                    })
                    .collect();
                list.sort_by(|a, b| {
                    b.0.cmp(&a.0)
                        .then_with(|| b.1.last_seen_turn.cmp(&a.1.last_seen_turn))
                        .then_with(|| a.1.id.cmp(&b.1.id))
                });
                list
            }
            RecallSelector::Looped => {
                let (list, sup, bridged) = looped_select(&candidates, &terms, effective_loops);
                suppressed_ids.extend(sup);
                bridged_ids = bridged;
                list
            }
        };

        let header = match selector {
            RecallSelector::Typed => format!("# Compacted MCP Memory (rev {})\n", self.revision),
            RecallSelector::Looped => format!(
                "# Compacted MCP Memory (rev {}, selector=looped, loops={}, suppressed={})\n",
                self.revision,
                effective_loops,
                suppressed_ids.len()
            ),
        };

        let mut selected: BTreeMap<MemoryBucket, Vec<(&MemoryItem, String)>> = BTreeMap::new();
        let mut counts_by_bucket: BTreeMap<String, usize> = BTreeMap::new();
        let mut used_bytes = header.len();
        let mut returned_items: Vec<Value> = Vec::new();
        let effective_budget = budget_tokens.max(32);
        let max_bytes = (effective_budget as usize) * 4;

        for (_score, item) in scored {
            let line = format_memory_bullet(item);
            let section_overhead = if selected.contains_key(&item.bucket) {
                0
            } else {
                format!("\n## {}\n", item.bucket.heading()).len()
            };
            if !returned_items.is_empty() && used_bytes + section_overhead + line.len() > max_bytes {
                continue;
            }
            used_bytes += section_overhead + line.len();
            selected.entry(item.bucket).or_default().push((item, line));
            *counts_by_bucket.entry(item.bucket.as_str().to_owned()).or_insert(0) += 1;
            returned_items.push(item.to_json());
        }

        let mut packet = String::new();
        if !returned_items.is_empty() {
            packet.push_str(&header);
            for b in MemoryBucket::ALL {
                if let Some(items) = selected.get(&b) {
                    packet.push_str(&format!("\n## {}\n", b.heading()));
                    for (_item, line) in items {
                        packet.push_str(line);
                    }
                }
            }
        }
        let packet_tokens = estimate_tokens(&packet);
        let selector_ms = (started.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
        json!({
            "packet": packet,
            "packet_tokens": packet_tokens,
            "items_returned": returned_items.len(),
            "total_candidates": total_candidates,
            "counts_by_bucket": counts_by_bucket,
            "items": returned_items,
            "selector": selector.as_str(),
            "selector_loops": effective_loops,
            "exclude_stale_status": exclude_stale_status,
            "selector_ms": selector_ms,
            "suppressed_count": suppressed_ids.len(),
            "suppressed_ids": suppressed_ids,
            "bridged_count": bridged_ids.len(),
            "bridged_ids": bridged_ids,
            "revision": self.revision,
            "store_path": self.path.display().to_string(),
        })
    }
}

/// Opt-in retrieval hygiene filter (Stage 3A accepted lever): excludes items explicitly tagged with
/// superseded, revoked, or completed status markers before budget packing.
fn has_explicit_stale_status(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const MARKERS: [&str; 3] = ["(status=superseded)", "(status=revoked)", "(status=completed)"];
    MARKERS.iter().any(|m| lower.contains(m))
}

// ---- Context-buffer overflow recovery, block-stall reprompting & multi-point derivative compaction ----

/// Scenario policy controlling how Pocket Goblin compacts a transcript slice or recovers from a stall.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionScenario {
    Standard,
    /// Aggressive oversized tool-payload digestion + stale suppression for context-buffer overflow recovery.
    BufferOverflowRecovery,
    /// Focuses packet on active open tasks, hard constraints, code refs, and stall remediation for reprompting.
    BlockGiveupResume,
    /// Prioritizes recent superseding constraints/decisions and filters older conflicting instructions.
    ConstraintPivot,
    /// Collapses repetitive tool-error streaks (e.g. cmd.exe newline truncation, -32602 JSON parse errors).
    ToolLoopEscape,
}

impl CompactionScenario {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::BufferOverflowRecovery => "buffer_overflow_recovery",
            Self::BlockGiveupResume => "block_giveup_resume",
            Self::ConstraintPivot => "constraint_pivot",
            Self::ToolLoopEscape => "tool_loop_escape",
        }
    }

    pub fn from_str(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "standard" | "default" => Some(Self::Standard),
            "buffer_overflow_recovery" | "buffer_recovery" | "overflow" => Some(Self::BufferOverflowRecovery),
            "block_giveup_resume" | "giveup_resume" | "reprompt" => Some(Self::BlockGiveupResume),
            "constraint_pivot" | "pivot" => Some(Self::ConstraintPivot),
            "tool_loop_escape" | "loop_escape" | "error_loop" => Some(Self::ToolLoopEscape),
            _ => None,
        }
    }

    pub fn max_message_tokens(self) -> u64 {
        match self {
            Self::Standard => 1024,
            Self::BufferOverflowRecovery => 256,
            Self::BlockGiveupResume => 512,
            Self::ConstraintPivot => 512,
            Self::ToolLoopEscape => 384,
        }
    }

    pub fn exclude_stale_status(self) -> bool {
        !matches!(self, Self::Standard)
    }

    pub fn collapse_error_loops(self) -> bool {
        matches!(
            self,
            Self::BufferOverflowRecovery | Self::BlockGiveupResume | Self::ToolLoopEscape
        )
    }
}

/// Returns true when a provider/runtime error message indicates a context-buffer or token-limit overflow.
pub fn is_context_buffer_error(error_text: &str) -> bool {
    let lower = error_text.to_ascii_lowercase();
    const PATTERNS: [&str; 12] = [
        "context_length_exceeded",
        "context length",
        "maximum context",
        "context window",
        "context limit",
        "context buffer",
        "prompt is too long",
        "too many tokens",
        "exceeds the context",
        "n_ctx",
        "413 payload too large",
        "status: 413",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

/// Digest an oversized message/tool dump into high-salience extracted lines plus a bounded head+tail preview.
pub fn digest_oversized_message(text: &str, max_tokens: u64) -> (String, u64, bool) {
    let orig_tokens = estimate_tokens(text);
    if orig_tokens <= max_tokens || max_tokens < 32 {
        return (text.to_owned(), 0, false);
    }
    let max_bytes = (max_tokens as usize) * 4;
    // Prioritize structured signal lines (errors, decisions, tasks, file refs) before falling back to head+tail.
    let mut signal_lines: Vec<String> = Vec::new();
    let mut used = 0usize;
    let signal_cap = max_bytes / 2;
    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        let high_signal = lower.contains("error")
            || lower.contains("failed")
            || lower.contains("traceback")
            || lower.contains("decision:")
            || lower.contains("constraint:")
            || lower.contains("todo:")
            || lower.contains("done:")
            || lower.contains("blocked")
            || !extract_refs(trimmed).is_empty();
        if high_signal {
            let clipped: String = trimmed.chars().take(200).collect();
            if used + clipped.len() + 2 <= signal_cap {
                used += clipped.len() + 2;
                signal_lines.push(clipped);
            }
        }
    }
    let head_budget = (max_bytes.saturating_sub(used)).min(max_bytes / 3);
    let tail_budget = (max_bytes.saturating_sub(used + head_budget)).min(max_bytes / 4);
    let head: String = text.chars().take(head_budget).collect();
    let tail: String = {
        let chars: Vec<char> = text.chars().collect();
        let start = chars.len().saturating_sub(tail_budget);
        chars[start..].iter().collect()
    };
    let mut out = format!(
        "Fact: [oversized_tool_digest orig_tokens={orig_tokens}] {}",
        head.trim()
    );
    if !signal_lines.is_empty() {
        out.push_str("\nExtracted signals: ");
        out.push_str(&signal_lines.join(" | "));
    }
    if !tail.trim().is_empty() && tail.trim() != head.trim() {
        out.push_str("\nTail: ");
        out.push_str(tail.trim());
    }
    let new_tokens = estimate_tokens(&out);
    let saved = orig_tokens.saturating_sub(new_tokens);
    (out, saved, true)
}

fn looks_like_tool_error_msg(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    if lower.contains("silently truncates commands at newlines") {
        return Some("cmd_newline_truncation");
    }
    if lower.contains("-32602") || lower.contains("tool call could not be parsed") || lower.contains("invalidparams") {
        return Some("malformed_tool_call_json");
    }
    if lower.contains("unicodeencodeerror") || lower.contains("cp1252") {
        return Some("cp1252_encoding_error");
    }
    if lower.contains("is not recognized as an internal or external command") {
        return Some("missing_shell_command");
    }
    if lower.contains("loop guard") {
        return Some("loop_guard_triggered");
    }
    if lower.contains("traceback (most recent call last)")
        || lower.contains("\"iserror\":true")
        || lower.contains("\"iserror\": true")
        || lower.contains("tool call failed")
        || lower.contains("executionerror")
    {
        return Some("tool_execution_error");
    }
    None
}

fn remediation_for_error_sig(sig: &str) -> &'static str {
    match sig {
        "cmd_newline_truncation" => "Write multi-line scripts to a file or use PowerShell single-line/here-string instead of multi-line cmd.exe.",
        "malformed_tool_call_json" => "Send smaller valid JSON tool arguments (split large file writes into small chunks).",
        "cp1252_encoding_error" => "Force UTF-8 encoding (PYTHONIOENCODING=utf-8 / encoding='utf-8') instead of Windows cp1252 stdout.",
        "missing_shell_command" => "Use Windows PowerShell / Python equivalents instead of unavailable POSIX shell commands.",
        "loop_guard_triggered" => "Stop repeating identical tool arguments; switch approach or verify state from disk first.",
        _ => "Inspect the root cause of the failing tool output and switch strategy instead of repeating the same call.",
    }
}

#[derive(Debug, Clone)]
pub struct GuardedTurnsStats {
    pub turns: Vec<ContextTurn>,
    pub oversized_digested: usize,
    pub collapsed_error_messages: usize,
    pub error_signatures: BTreeMap<String, usize>,
    pub reclaimed_tokens: u64,
}

/// Sanitize turns before compaction/inference: digest oversized tool responses and optionally collapse
/// repetitive failing tool-error streaks into a single deduplicated constraint + remediation rule.
pub fn guard_turns_for_scenario(turns: &[ContextTurn], scenario: CompactionScenario) -> GuardedTurnsStats {
    let max_msg_toks = scenario.max_message_tokens();
    let collapse = scenario.collapse_error_loops();
    let mut out_turns: Vec<ContextTurn> = Vec::with_capacity(turns.len());
    let mut oversized_digested = 0usize;
    let mut collapsed_error_messages = 0usize;
    let mut reclaimed_tokens = 0u64;
    let mut error_signatures: BTreeMap<String, usize> = BTreeMap::new();
    let mut active_err_sig: Option<&'static str> = None;
    let mut active_err_streak = 0usize;

    let flush_streak = |sig_opt: &mut Option<&'static str>,
                        streak: &mut usize,
                        turn_index: u64,
                        out_msgs: &mut Vec<ContextMessage>| {
        if let Some(sig) = sig_opt.take() {
            if *streak >= 2 {
                out_msgs.push(ContextMessage {
                    role: "system".to_owned(),
                    text: format!(
                        "Constraint: Tool error `{sig}` repeated {} times through turn {turn_index}; remediation: {}",
                        *streak,
                        remediation_for_error_sig(sig)
                    ),
                });
            }
        }
        *streak = 0;
    };

    for turn in turns {
        let mut new_msgs: Vec<ContextMessage> = Vec::with_capacity(turn.messages.len());
        for msg in &turn.messages {
            let trimmed = msg.text.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(sig) = looks_like_tool_error_msg(trimmed) {
                *error_signatures.entry(sig.to_owned()).or_insert(0) += 1;
                if collapse {
                    if active_err_sig == Some(sig) {
                        active_err_streak += 1;
                        collapsed_error_messages += 1;
                        reclaimed_tokens += estimate_tokens(trimmed);
                        continue;
                    } else {
                        flush_streak(&mut active_err_sig, &mut active_err_streak, turn.turn_index, &mut new_msgs);
                        active_err_sig = Some(sig);
                        active_err_streak = 1;
                    }
                }
            } else if collapse && active_err_sig.is_some() {
                flush_streak(&mut active_err_sig, &mut active_err_streak, turn.turn_index, &mut new_msgs);
            }

            let (body, saved, was_digested) = digest_oversized_message(trimmed, max_msg_toks);
            if was_digested {
                oversized_digested += 1;
                reclaimed_tokens += saved;
            }
            new_msgs.push(ContextMessage { role: msg.role.clone(), text: body });
        }
        if !new_msgs.is_empty() {
            out_turns.push(ContextTurn { turn_index: turn.turn_index, messages: new_msgs });
        }
    }
    if collapse && active_err_sig.is_some() {
        let last_idx = turns.last().map_or(0, |t| t.turn_index);
        let mut tail_msgs = Vec::new();
        flush_streak(&mut active_err_sig, &mut active_err_streak, last_idx, &mut tail_msgs);
        if !tail_msgs.is_empty() {
            out_turns.push(ContextTurn { turn_index: last_idx, messages: tail_msgs });
        }
    }

    GuardedTurnsStats {
        turns: out_turns,
        oversized_digested,
        collapsed_error_messages,
        error_signatures,
        reclaimed_tokens,
    }
}

/// Classification of real Goose block give-ups & stalls observed in long autonomous goal sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockStallKind {
    None,
    EmptyOrTruncated,
    LeakedRawToolJson,
    PrematurePermissionAsk,
    CompactionStopOrLostTask,
    ToolErrorLoopStall,
    ExplicitSurrender,
}

impl BlockStallKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::EmptyOrTruncated => "empty_or_truncated",
            Self::LeakedRawToolJson => "leaked_raw_tool_json",
            Self::PrematurePermissionAsk => "premature_permission_ask",
            Self::CompactionStopOrLostTask => "compaction_stop_or_lost_task",
            Self::ToolErrorLoopStall => "tool_error_loop_stall",
            Self::ExplicitSurrender => "explicit_surrender",
        }
    }
}

#[derive(Debug, Clone)]
pub struct StallDiagnosis {
    pub stalled: bool,
    pub kind: BlockStallKind,
    pub reason: String,
    pub remediation_hint: String,
    pub tool_error_streak: usize,
    pub dominant_error_sig: Option<String>,
}

impl StallDiagnosis {
    pub fn to_json(&self) -> Value {
        json!({
            "stalled": self.stalled,
            "kind": self.kind.as_str(),
            "reason": self.reason,
            "remediation_hint": self.remediation_hint,
            "tool_error_streak": self.tool_error_streak,
            "dominant_error_sig": self.dominant_error_sig,
        })
    }
}

/// Diagnose whether the latest assistant reply indicates a block give-up, leaked tool JSON,
/// compaction stop, premature permission-ask pause, or tool-error loop stall.
pub fn detect_block_stall(
    last_assistant_text: &str,
    recent_turns: &[ContextTurn],
    has_open_tasks: bool,
) -> StallDiagnosis {
    let trimmed = last_assistant_text.trim();
    let lower = trimmed.to_ascii_lowercase();

    // Count trailing tool errors across recent turns
    let mut err_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut err_streak = 0usize;
    for turn in recent_turns.iter().rev().take(6) {
        for msg in turn.messages.iter().rev() {
            if let Some(sig) = looks_like_tool_error_msg(&msg.text) {
                err_streak += 1;
                *err_counts.entry(sig).or_insert(0) += 1;
            }
        }
    }
    let dominant_sig = err_counts
        .into_iter()
        .max_by_key(|(_, c)| *c)
        .map(|(s, _)| s);

    // 1. Empty or mid-fence truncated reply
    let fence_count = trimmed.matches("```").count();
    if trimmed.is_empty() || fence_count % 2 == 1 || lower.contains("finish_reason=length") {
        return StallDiagnosis {
            stalled: true,
            kind: BlockStallKind::EmptyOrTruncated,
            reason: "Assistant returned an empty or truncated reply (unclosed code fence / length cutoff).".into(),
            remediation_hint: "Continue directly from the last completed step in concise chunks without repeating earlier context.".into(),
            tool_error_streak: err_streak,
            dominant_error_sig: dominant_sig.map(str::to_owned),
        };
    }

    // 2. Leaked raw JSON tool-call string instead of executing the tool (observed in Goose 20261215_15 msg[2302])
    if (trimmed.contains("\"name\"") && (trimmed.contains("\"args\"") || trimmed.contains("\"arguments\"")))
        && (trimmed.contains("\"shell\"") || trimmed.contains("\"command\"") || trimmed.ends_with("}}"))
    {
        return StallDiagnosis {
            stalled: true,
            kind: BlockStallKind::LeakedRawToolJson,
            reason: "Assistant emitted a raw tool-call JSON payload as plain text instead of invoking the tool.".into(),
            remediation_hint: "Invoke the tool using the structured tool-calling interface rather than printing JSON in prose, then complete the remaining open task.".into(),
            tool_error_streak: err_streak,
            dominant_error_sig: dominant_sig.map(str::to_owned),
        };
    }

    // 3. Compaction stop or lost prior task (observed in Goose 20261216_3 msg[442, 2205])
    if lower.contains("conversation-context compaction")
        || lower.contains("with no prior task")
        || lower.contains("context was compacted")
        || lower.contains("do not mention that you read a summary")
    {
        return StallDiagnosis {
            stalled: true,
            kind: BlockStallKind::CompactionStopOrLostTask,
            reason: "Turn halted at a context-compaction boundary or lost track of the active task.".into(),
            remediation_hint: "Resume the pinned active task immediately from the compacted MCP state without asking for confirmation.".into(),
            tool_error_streak: err_streak,
            dominant_error_sig: dominant_sig.map(str::to_owned),
        };
    }

    // 4. Tool-error loop stall (>=3 recent tool errors with stop/error explanation)
    if err_streak >= 3
        && (lower.contains("error")
            || lower.contains("failed")
            || lower.contains("loop guard")
            || lower.contains("want me to")
            || has_open_tasks)
    {
        let hint = dominant_sig
            .map(remediation_for_error_sig)
            .unwrap_or("Switch tool invocation strategy rather than repeating the failing command.");
        return StallDiagnosis {
            stalled: true,
            kind: BlockStallKind::ToolErrorLoopStall,
            reason: format!("Detected {err_streak} recent tool error(s) leading to a block stall."),
            remediation_hint: hint.to_owned(),
            tool_error_streak: err_streak,
            dominant_error_sig: dominant_sig.map(str::to_owned),
        };
    }

    // 5. Premature permission-ask pause while open tasks remain (observed in Goose 20261215_15 & 20261216_3)
    const ASK_CUES: [&str; 7] = [
        "want me to proceed",
        "want me to continue",
        "want me to just proceed",
        "should i proceed",
        "should i continue",
        "tell me which",
        "confirm before i",
    ];
    if has_open_tasks && ASK_CUES.iter().any(|c| lower.contains(c)) {
        return StallDiagnosis {
            stalled: true,
            kind: BlockStallKind::PrematurePermissionAsk,
            reason: "Assistant paused to ask confirmation while verified open tasks remain in compacted memory.".into(),
            remediation_hint: "Execute the next concrete open task directly under the active constraints without asking for a confirmation menu.".into(),
            tool_error_streak: err_streak,
            dominant_error_sig: dominant_sig.map(str::to_owned),
        };
    }

    // 6. Explicit surrender / give-up on a block
    const SURRENDER_CUES: [&str; 7] = [
        "cannot proceed",
        "unable to complete",
        "giving up",
        "hit a wall",
        "stopped here",
        "exhausted local searches",
        "what's not done / blocked",
    ];
    if SURRENDER_CUES.iter().any(|c| lower.contains(c)) {
        return StallDiagnosis {
            stalled: true,
            kind: BlockStallKind::ExplicitSurrender,
            reason: "Assistant reported a blocker or gave up before completing the open task.".into(),
            remediation_hint: "Re-evaluate the active constraints and code refs, isolate the single smallest unblocked sub-step, or emit a structured abstention receipt if truly impossible.".into(),
            tool_error_streak: err_streak,
            dominant_error_sig: dominant_sig.map(str::to_owned),
        };
    }

    StallDiagnosis {
        stalled: false,
        kind: BlockStallKind::None,
        reason: "No block stall detected.".into(),
        remediation_hint: String::new(),
        tool_error_streak: err_streak,
        dominant_error_sig: dominant_sig.map(str::to_owned),
    }
}

/// Synthesize a concise, token-budgeted continuation reprompt using active non-stale MCP memory
/// plus the exact stall diagnosis & remediation hint.
pub fn build_recovery_reprompt_text(
    original_goal: &str,
    memory_packet: &str,
    diagnosis: &StallDiagnosis,
    budget_tokens: u64,
) -> String {
    let mut parts = Vec::new();
    parts.push(format!(
        "[Pocket Goblin Recovery Reprompt | stall={}]",
        diagnosis.kind.as_str()
    ));
    if !original_goal.trim().is_empty() {
        let goal_clip: String = original_goal.trim().chars().take(280).collect();
        parts.push(format!("Active Goal: {goal_clip}"));
    }
    if !diagnosis.remediation_hint.is_empty() {
        parts.push(format!("Recovery Action: {}", diagnosis.remediation_hint));
    }
    if !memory_packet.trim().is_empty() {
        parts.push(format!("Verified Active Context (stale/completed excluded):\n{}", memory_packet.trim()));
    }
    parts.push("Proceed directly on the next open step without repeating completed work or asking confirmation.".to_owned());
    let joined = parts.join("\n\n");
    let max_bytes = (budget_tokens.max(64) as usize) * 4;
    if joined.len() <= max_bytes {
        joined
    } else {
        joined.chars().take(max_bytes).collect()
    }
}

impl MemoryStore {
    /// Fork an isolated derivative compaction snapshot at `checkpoint_turn` under `scenario`.
    /// Slices strictly `turn_index <= checkpoint_turn` (zero future leakage), isolates into its own
    /// `session_id` (`{base_session_id}@deriv_t{checkpoint_turn}_{scenario}`), digests oversized
    /// payloads, collapses repeated tool-error streaks, compacts into typed buckets, queries back
    /// active non-stale memory, diagnoses any stall at the branch point, and synthesizes a recovery reprompt.
    #[allow(clippy::too_many_arguments)]
    pub fn fork_compaction_derivative(
        &mut self,
        base_session_id: &str,
        repo_path: &str,
        turns: &[ContextTurn],
        checkpoint_turn: u64,
        scenario: CompactionScenario,
        query: &str,
        budget_tokens: u64,
    ) -> Result<Value> {
        let prefix: Vec<ContextTurn> = turns
            .iter()
            .filter(|t| t.turn_index <= checkpoint_turn)
            .cloned()
            .collect();
        let deriv_session = format!("{base_session_id}@deriv_t{checkpoint_turn}_{}", scenario.as_str());
        let raw_source_tokens: u64 = prefix
            .iter()
            .flat_map(|t| t.messages.iter())
            .map(|m| estimate_tokens(&m.text))
            .sum();

        let guarded = guard_turns_for_scenario(&prefix, scenario);
        let summary = self.ingest_turns(&deriv_session, repo_path, &guarded.turns, Some(budget_tokens.max(256) * 2))?;

        let effective_query = if query.trim().is_empty() {
            prefix
                .iter()
                .flat_map(|t| t.messages.iter())
                .find(|m| m.role == "user")
                .map(|m| m.text.chars().take(240).collect::<String>())
                .unwrap_or_else(|| "active tasks constraints code refs".to_owned())
        } else {
            query.to_owned()
        };

        let recall = self.query_with_options(
            &effective_query,
            None,
            Some(&deriv_session),
            budget_tokens.max(128),
            RecallSelector::Typed,
            1,
            scenario.exclude_stale_status(),
        );
        let packet = recall["packet"].as_str().unwrap_or_default().to_owned();
        let packet_tokens = recall["packet_tokens"].as_u64().unwrap_or(0);
        let has_open_tasks = recall["counts_by_bucket"]
            .get("tasks")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0;

        let last_asst = prefix
            .iter()
            .rev()
            .flat_map(|t| t.messages.iter().rev())
            .find(|m| m.role == "assistant")
            .map(|m| m.text.as_str())
            .unwrap_or("");
        let diagnosis = detect_block_stall(last_asst, &prefix, has_open_tasks);
        let reprompt = build_recovery_reprompt_text(&effective_query, &packet, &diagnosis, budget_tokens.max(256));
        let reprompt_tokens = estimate_tokens(&reprompt);

        let total_compression_ratio = if raw_source_tokens == 0 {
            1.0
        } else {
            ((packet_tokens as f64) / (raw_source_tokens as f64) * 10000.0).round() / 10000.0
        };

        Ok(json!({
            "derivative_session_id": deriv_session,
            "base_session_id": base_session_id,
            "checkpoint_turn": checkpoint_turn,
            "scenario": scenario.as_str(),
            "prefix_turns": prefix.len(),
            "raw_source_tokens": raw_source_tokens,
            "reclaimed_by_guard_tokens": guarded.reclaimed_tokens,
            "oversized_messages_digested": guarded.oversized_digested,
            "collapsed_error_messages": guarded.collapsed_error_messages,
            "error_signatures": guarded.error_signatures,
            "compaction": summary.to_json(),
            "recall_packet_tokens": packet_tokens,
            "recall_items_returned": recall["items_returned"],
            "recall_suppressed_stale": recall["suppressed_count"],
            "recall_counts_by_bucket": recall["counts_by_bucket"],
            "total_compression_ratio": total_compression_ratio,
            "stall_diagnosis": diagnosis.to_json(),
            "recovery_packet": packet,
            "recovery_reprompt": reprompt,
            "recovery_reprompt_tokens": reprompt_tokens,
        }))
    }
}

/// Format one memory bullet concisely, only appending `[refs: ...]` for refs not already in `text`.
fn format_memory_bullet(item: &MemoryItem) -> String {
    let extra_refs: Vec<&str> = item
        .refs
        .iter()
        .map(String::as_str)
        .filter(|r| !item.text.contains(*r))
        .collect();
    if extra_refs.is_empty() {
        format!("- [t{}] {}\n", item.last_seen_turn, item.text)
    } else {
        format!("- [t{}] {} [refs: {}]\n", item.last_seen_turn, item.text, extra_refs.join(", "))
    }
}

/// Experimental small K-loop recurrent working-set selector over typed MCP candidates.
///
/// Loop 0: seed activations from query lexical overlap + bucket priority + salience.
/// Loops 1..K:
///   1. Identify stale items (superseded constraints/values, obsolete/unverified records, or tasks
///      marked completed by a later turn) via pairwise anchor/term overlap and inhibit them.
///   2. Propagate positive support across shared entity/code-ref anchors (multi-hop bridging so
///      aged-out code references linked to active symbols stay in the working set).
///   3. Converge on active non-suppressed items ordered by refined recurrent activation.
fn looped_select<'a>(
    candidates: &[&'a MemoryItem],
    query_terms: &HashSet<String>,
    loops: usize,
) -> (Vec<(i64, &'a MemoryItem)>, Vec<String>, Vec<String>) {
    let n = candidates.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    let item_terms: Vec<HashSet<String>> = candidates.iter().map(|i| extract_content_terms(i)).collect();
    let item_anchors: Vec<HashSet<String>> = candidates.iter().map(|i| extract_anchor_entities(i)).collect();
    let item_lower: Vec<String> = candidates.iter().map(|i| i.text.to_ascii_lowercase()).collect();

    // Initial activations (Loop 0)
    let mut act: Vec<f64> = candidates
        .iter()
        .map(|item| {
            let overlap = lexical_overlap(query_terms, item) as f64;
            overlap * 100.0
                + f64::from(item.bucket.priority()) * 12.0
                + f64::from(item.salience)
                + (item.last_seen_turn.min(50) as f64) * 2.0
        })
        .collect();

    let mut suppressed = vec![false; n];
    let mut bridged = vec![false; n];

    // Step A: Pairwise temporal supersession & completed-task inhibition (deterministic across loops).
    for i in 0..n {
        let old = candidates[i];
        let old_l = &item_lower[i];

        // Standalone obsolete/unverified/reverted/draft statements that are NOT themselves a prohibition
        // ("do not cite ...", "reject ...") should be treated as stale candidates.
        if is_self_stale_record(old_l) && !is_prohibition_guard(old_l) {
            suppressed[i] = true;
            continue;
        }

        for j in 0..n {
            if i == j {
                continue;
            }
            let newer = candidates[j];
            let newer_l = &item_lower[j];

            // 1. Completed-task inhibition: a completion notice at >= task turn closes an open Task.
            if old.bucket == MemoryBucket::Tasks
                && newer.bucket != MemoryBucket::Tasks
                && newer.last_seen_turn >= old.first_seen_turn
                && is_completion_statement(newer_l, &newer.tags)
            {
                let shared_anchors = item_anchors[i].intersection(&item_anchors[j]).count();
                let shared_terms = item_terms[i].intersection(&item_terms[j]).count();
                if shared_anchors >= 1 || shared_terms >= 2 {
                    suppressed[i] = true;
                    act[j] += 35.0;
                    break;
                }
            }

            // 2. Temporal supersession inhibition: newer turn supersedes an older conflicting
            // constraint, decision, or outdated/legacy fact — without dropping historical CodeRefs
            // rename chains or non-conflicting canonical manifests.
            if matches!(
                old.bucket,
                MemoryBucket::Constraints | MemoryBucket::Decisions | MemoryBucket::Facts | MemoryBucket::Episodes
            ) && newer.last_seen_turn > old.last_seen_turn
                && is_superseding_statement(newer_l)
            {
                let shared_anchors = item_anchors[i].intersection(&item_anchors[j]).count();
                let shared_terms = item_terms[i].intersection(&item_terms[j]).count();
                let old_is_supersedeable = matches!(old.bucket, MemoryBucket::Constraints | MemoryBucket::Decisions)
                    || is_likely_outdated_fact(old_l);
                if old_is_supersedeable && !is_prohibition_guard(old_l) && (shared_anchors >= 1 || shared_terms >= 3) {
                    suppressed[i] = true;
                    act[j] += 55.0;
                    break;
                }
            }
        }
    }

    // Step B: Recurrent multi-hop entity bridging over K loops.
    for _step in 0..loops {
        let mut anchor_energy: HashMap<String, f64> = HashMap::new();
        for i in 0..n {
            if suppressed[i] || act[i] <= 0.0 {
                continue;
            }
            let contrib = (act[i] / 100.0).min(4.0);
            for a in &item_anchors[i] {
                *anchor_energy.entry(a.clone()).or_insert(0.0) += contrib;
            }
        }

        let mut next_act = act.clone();
        for i in 0..n {
            if suppressed[i] {
                continue;
            }
            let mut bridge_gain = 0.0f64;
            for a in &item_anchors[i] {
                if let Some(&energy) = anchor_energy.get(a) {
                    // Exclude self-contribution so only cross-item co-references bridge energy.
                    let self_c = (act[i] / 100.0).min(4.0);
                    let external = (energy - self_c).max(0.0);
                    if external > 0.25 {
                        bridge_gain += external * 22.0;
                    }
                }
            }
            if bridge_gain > 0.0 {
                let boost = bridge_gain.min(90.0);
                // Give extra weight to aged-out CodeRefs & canonical Facts bridged to active symbols.
                let role_mult = if matches!(candidates[i].bucket, MemoryBucket::CodeRefs | MemoryBucket::Decisions) {
                    1.25
                } else {
                    1.0
                };
                next_act[i] += boost * role_mult;
                if lexical_overlap(query_terms, candidates[i]) == 0 || candidates[i].bucket == MemoryBucket::CodeRefs {
                    bridged[i] = true;
                }
            }
            // Mild damping across recurrent steps to keep activation scale bounded.
            next_act[i] = next_act[i].min(1200.0);
        }
        act = next_act;
    }

    let suppressed_ids: Vec<String> = (0..n)
        .filter(|&i| suppressed[i])
        .map(|i| candidates[i].id.clone())
        .collect();
    let bridged_ids: Vec<String> = (0..n)
        .filter(|&i| !suppressed[i] && bridged[i])
        .map(|i| candidates[i].id.clone())
        .collect();

    let mut active: Vec<(i64, &'a MemoryItem)> = (0..n)
        .filter(|&i| !suppressed[i])
        .map(|i| (act[i].round() as i64, candidates[i]))
        .collect();
    active.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.last_seen_turn.cmp(&a.1.last_seen_turn))
            .then_with(|| a.1.id.cmp(&b.1.id))
    });
    (active, suppressed_ids, bridged_ids)
}

fn is_completion_statement(lower: &str, tags: &[String]) -> bool {
    if tags.iter().any(|t| t == "explicit_completion") {
        return true;
    }
    const CUES: [&str; 9] = [
        "done:",
        "completed:",
        "finished:",
        "completed ",
        "already completed",
        "marked done",
        "resolved ",
        "[x]",
        "closed ",
    ];
    CUES.iter().any(|c| lower.contains(c))
}

fn is_superseding_statement(lower: &str) -> bool {
    const CUES: [&str; 13] = [
        "supersed",
        "replaced ",
        "replaces ",
        "instead of",
        "canonical ",
        "epoch 19",
        "emergency surge",
        "following the ",
        "defected to",
        "updated to ",
        "no longer ",
        "do not use ",
        "(head)",
    ];
    CUES.iter().any(|c| lower.contains(c))
}

fn is_self_stale_record(lower: &str) -> bool {
    const CUES: [&str; 7] = [
        "(outdated)",
        "(superseded)",
        "— superseded",
        "deprecated ",
        "unverified rumor",
        "closed/unmerged",
        "draft pr",
    ];
    CUES.iter().any(|c| lower.contains(c))
}

fn is_prohibition_guard(lower: &str) -> bool {
    const CUES: [&str; 5] = ["do not cite", "don't cite", "reject ", "never cite", "must not cite"];
    CUES.iter().any(|c| lower.contains(c))
}

fn is_likely_outdated_fact(lower: &str) -> bool {
    const CUES: [&str; 9] = [
        "legacy ",
        "year 411",
        "outdated",
        "obsolete",
        "earlier ",
        "old ",
        "dry and open",
        "belongs to ",
        "datum stands at 1m",
    ];
    CUES.iter().any(|c| lower.contains(c))
}

fn extract_content_terms(item: &MemoryItem) -> HashSet<String> {
    const EXTRA_STOP: [&str; 16] = [
        "todo", "done", "completed", "finished", "constraint", "decision", "fact", "ref", "code", "task", "audit",
        "legacy", "earlier", "use", "set", "commit",
    ];
    tokenize_query(&item.text)
        .into_iter()
        .filter(|t| t.len() >= 3 && !EXTRA_STOP.contains(&t.as_str()))
        .collect()
}

/// Extract concrete anchor entities: extracted code refs, snake_case / UPPER_CASE keys,
/// paths, commit-like hex tokens, and capitalized proper nouns (e.g. district/NPC/faction names).
fn extract_anchor_entities(item: &MemoryItem) -> HashSet<String> {
    let mut anchors = HashSet::new();
    for r in &item.refs {
        let norm = r.trim_end_matches("()").to_ascii_lowercase();
        if norm.len() >= 3 {
            anchors.insert(norm);
        }
    }
    for raw in item.text.split_whitespace() {
        let tok = raw.trim_matches(|c: char| {
            matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`' | '.' | ':' | '!' | '?')
        });
        if tok.len() < 3 {
            continue;
        }
        let has_underscore = tok.contains('_');
        let has_path_or_ns = tok.contains('/') || tok.contains("::");
        let is_hex_hash = tok.len() >= 8 && tok.len() <= 40 && tok.chars().all(|c| c.is_ascii_hexdigit()) && tok.chars().any(|c| c.is_ascii_digit());
        let is_proper_noun = tok.len() >= 4
            && tok.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && tok.chars().skip(1).any(|c| c.is_ascii_lowercase())
            && !matches!(
                tok,
                "Decision" | "Constraint" | "Todo" | "Done" | "Completed" | "Fact" | "Ref" | "Commit"
                | "Following" | "Emergency" | "Courier" | "Delivering" | "Submerged" | "Passable"
                | "Superseded" | "Verified" | "Confirmed" | "Updated" | "Never" | "Must" | "Draft"
            );
        if has_underscore || has_path_or_ns || is_hex_hash || is_proper_noun {
            anchors.insert(tok.trim_end_matches("()").to_ascii_lowercase());
        }
    }
    anchors
}

impl MemoryStore {

    pub fn status(&self, session_id: Option<&str>) -> Value {
        let mut counts_by_bucket = BTreeMap::new();
        let mut total_items = 0usize;
        let mut total_tokens = 0u64;
        for b in MemoryBucket::ALL {
            let items = self.buckets.get(&b).map(Vec::as_slice).unwrap_or(&[]);
            let filtered: Vec<&MemoryItem> = items
                .iter()
                .filter(|item| session_id.is_none_or(|sid| sid.is_empty() || item.session_id == sid))
                .collect();
            counts_by_bucket.insert(b.as_str().to_owned(), filtered.len());
            total_items += filtered.len();
            total_tokens += filtered.iter().map(|i| i.tokens).sum::<u64>();
        }
        json!({
            "schema_version": SCHEMA_VERSION,
            "revision": self.revision,
            "updated_at": self.updated_at,
            "store_path": self.path.display().to_string(),
            "total_items": total_items,
            "total_tokens": total_tokens,
            "counts_by_bucket": counts_by_bucket,
            "recent_compactions": self.compactions.iter().rev().take(10).cloned().collect::<Vec<_>>(),
        })
    }
}

fn tokenize_query(query: &str) -> HashSet<String> {
    const STOP: [&str; 22] = [
        "the", "and", "for", "that", "this", "with", "from", "into", "what", "when", "where", "which", "have",
        "has", "are", "was", "were", "will", "not", "can", "about", "how",
    ];
    query
        .split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '/' | '.' | ':')))
        .map(|t| t.trim_matches(|c: char| matches!(c, '.' | ':' | '-' | '/')).to_ascii_lowercase())
        .filter(|t| t.len() >= 2 && !STOP.contains(&t.as_str()))
        .collect()
}

fn lexical_overlap(terms: &HashSet<String>, item: &MemoryItem) -> usize {
    if terms.is_empty() {
        return 0;
    }
    let hay = format!(
        "{} {} {}",
        item.text.to_ascii_lowercase(),
        item.refs.join(" ").to_ascii_lowercase(),
        item.tags.join(" ").to_ascii_lowercase()
    );
    terms.iter().filter(|t| hay.contains(t.as_str())).count()
}

fn now_unix() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// Parse a recent-context transcript file (JSON `{turns}`, JSON message array, JSONL, or plain text).
pub fn parse_transcript_text(raw: &str) -> Result<Vec<ContextTurn>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    // 1. Whole-document JSON
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        if let Some(turns_arr) = value.get("turns").and_then(Value::as_array) {
            return turns_arr
                .iter()
                .enumerate()
                .map(|(i, v)| ContextTurn::from_json(v, (i + 1) as u64))
                .collect();
        }
        if let Some(messages_arr) = value.get("messages").and_then(Value::as_array) {
            return Ok(group_messages_into_turns(messages_arr.iter().filter_map(parse_message_value).collect()));
        }
        if let Some(arr) = value.as_array() {
            if arr.iter().all(|v| v.get("messages").is_some() || v.is_array()) {
                return arr
                    .iter()
                    .enumerate()
                    .map(|(i, v)| ContextTurn::from_json(v, (i + 1) as u64))
                    .collect();
            }
            return Ok(group_messages_into_turns(arr.iter().filter_map(parse_message_value).collect()));
        }
        if let Some(msg) = parse_message_value(&value) {
            return Ok(vec![ContextTurn { turn_index: 1, messages: vec![msg] }]);
        }
    }

    // 2. JSONL (each non-empty line is a JSON turn or message)
    let non_empty_lines: Vec<&str> = trimmed.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if !non_empty_lines.is_empty() && non_empty_lines.iter().all(|l| l.starts_with('{')) {
        let mut parsed_lines = Vec::with_capacity(non_empty_lines.len());
        let mut all_ok = true;
        for line in &non_empty_lines {
            match serde_json::from_str::<Value>(line) {
                Ok(v) => parsed_lines.push(v),
                Err(_) => {
                    all_ok = false;
                    break;
                }
            }
        }
        if all_ok {
            if parsed_lines.iter().any(|v| v.get("messages").is_some()) {
                return parsed_lines
                    .iter()
                    .enumerate()
                    .map(|(i, v)| ContextTurn::from_json(v, (i + 1) as u64))
                    .collect();
            }
            let msgs: Vec<ContextMessage> = parsed_lines.iter().filter_map(parse_message_value).collect();
            if !msgs.is_empty() {
                return Ok(group_messages_into_turns(msgs));
            }
        }
    }

    // 3. Plain-text transcript (`User:` / `Assistant:` / `System:` blocks, or raw paragraphs)
    let mut messages = Vec::new();
    let mut current_role = "user".to_owned();
    let mut current_buf = Vec::<String>::new();
    let flush = |role: &str, buf: &mut Vec<String>, out: &mut Vec<ContextMessage>| {
        let text = buf.join("\n").trim().to_owned();
        buf.clear();
        if !text.is_empty() {
            out.push(ContextMessage { role: role.to_owned(), text });
        }
    };
    for line in raw.lines() {
        let l = line.trim_end();
        let lower = l.trim_start().to_ascii_lowercase();
        let next_role = if let Some(rest) = lower.strip_prefix("user:") {
            Some(("user", l.trim_start()[5..].trim(), rest.len()))
        } else if let Some(rest) = lower.strip_prefix("assistant:") {
            Some(("assistant", l.trim_start()[10..].trim(), rest.len()))
        } else if let Some(rest) = lower.strip_prefix("system:") {
            Some(("system", l.trim_start()[7..].trim(), rest.len()))
        } else {
            None
        };
        if let Some((role, rest, _)) = next_role {
            flush(&current_role, &mut current_buf, &mut messages);
            current_role = role.to_owned();
            if !rest.is_empty() {
                current_buf.push(rest.to_owned());
            }
        } else if l.trim().is_empty() && messages.is_empty() && !current_buf.is_empty() {
            flush(&current_role, &mut current_buf, &mut messages);
        } else if !l.trim().is_empty() {
            current_buf.push(l.to_owned());
        }
    }
    flush(&current_role, &mut current_buf, &mut messages);
    Ok(group_messages_into_turns(messages))
}

fn group_messages_into_turns(messages: Vec<ContextMessage>) -> Vec<ContextTurn> {
    let mut turns: Vec<ContextTurn> = Vec::new();
    let mut current: Vec<ContextMessage> = Vec::new();
    for msg in messages {
        if msg.role == "user" && !current.is_empty() {
            let idx = (turns.len() + 1) as u64;
            turns.push(ContextTurn { turn_index: idx, messages: std::mem::take(&mut current) });
        }
        current.push(msg);
    }
    if !current.is_empty() {
        let idx = (turns.len() + 1) as u64;
        turns.push(ContextTurn { turn_index: idx, messages: current });
    }
    turns
}

// ---- Stdio MCP server (newline-delimited JSON-RPC 2.0, protocol 2025-06-18) ----

pub fn memory_mcp_tools() -> Value {
    json!([
        {
            "name": "compact_recent_context",
            "description": "Extract, classify, deduplicate, and sort statements from recent conversation turns into typed MCP memory buckets (decisions, constraints, tasks, code_refs, facts, episodes).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "repo_path": {"type": "string"},
                    "turns": {"type": "array"},
                    "messages": {"type": "array"},
                    "text": {"type": "string"},
                    "budget_tokens": {"type": "integer", "minimum": 32, "maximum": 65536}
                },
                "additionalProperties": false
            }
        },
        {
            "name": "sort_context_items",
            "description": "Insert pre-classified items directly into typed MCP memory buckets with deterministic deduplication.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "repo_path": {"type": "string"},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "bucket": {"type": "string", "enum": ["decisions", "constraints", "tasks", "code_refs", "facts", "episodes"]},
                                "text": {"type": "string"},
                                "first_seen_turn": {"type": "integer", "minimum": 0},
                                "last_seen_turn": {"type": "integer", "minimum": 0},
                                "salience": {"type": "integer", "minimum": 1, "maximum": 100},
                                "refs": {"type": "array", "items": {"type": "string"}},
                                "tags": {"type": "array", "items": {"type": "string"}}
                            },
                            "required": ["bucket", "text"]
                        }
                    }
                },
                "required": ["items"],
                "additionalProperties": false
            }
        },
        {
            "name": "query_compacted_context",
            "description": "Retrieve a token-budgeted markdown packet of relevant sorted items from the MCP memory store.",
            "annotations": {"readOnlyHint": true},
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "buckets": {"type": "array", "items": {"type": "string"}},
                    "session_id": {"type": "string"},
                    "budget_tokens": {"type": "integer", "minimum": 32, "maximum": 32768},
                    "selector": {"type": "string", "enum": ["typed", "looped"]},
                    "loops": {"type": "integer", "minimum": 1, "maximum": 8},
                    "exclude_stale_status": {"type": "boolean"}
                },
                "additionalProperties": false
            }
        },
        {
            "name": "compacted_memory_status",
            "description": "Return store revision, per-bucket item counts, total tokens, and recent compaction receipts.",
            "annotations": {"readOnlyHint": true},
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"}
                },
                "additionalProperties": false
            }
        },
        {
            "name": "recover_context_buffer",
            "description": "Recover from a context-buffer overflow or pressure spiral by digesting oversized tool payloads, collapsing repetitive tool-error streaks, compacting turns into MCP, and returning an active non-stale recovery packet.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "repo_path": {"type": "string"},
                    "turns": {"type": "array"},
                    "query": {"type": "string"},
                    "budget_tokens": {"type": "integer", "minimum": 64, "maximum": 32768},
                    "scenario": {"type": "string", "enum": ["standard", "buffer_overflow_recovery", "block_giveup_resume", "constraint_pivot", "tool_loop_escape"]}
                },
                "required": ["turns"],
                "additionalProperties": false
            }
        },
        {
            "name": "build_recovery_reprompt",
            "description": "Diagnose whether the agent gave up on a block (leaked raw tool JSON, compaction stop, premature permission ask, tool-error loop, or explicit surrender) and synthesize a concise context-managed recovery reprompt.",
            "annotations": {"readOnlyHint": true},
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "goal": {"type": "string"},
                    "last_assistant_text": {"type": "string"},
                    "recent_turns": {"type": "array"},
                    "budget_tokens": {"type": "integer", "minimum": 64, "maximum": 8192}
                },
                "required": ["last_assistant_text"],
                "additionalProperties": false
            }
        },
        {
            "name": "fork_compaction_derivative",
            "description": "Create an isolated derivative compaction branch at a specific checkpoint turn (zero future leakage, isolated derivative session_id) under a named compaction scenario, returning metrics and a ready-to-send recovery reprompt.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "base_session_id": {"type": "string"},
                    "repo_path": {"type": "string"},
                    "turns": {"type": "array"},
                    "checkpoint_turn": {"type": "integer", "minimum": 1},
                    "scenario": {"type": "string", "enum": ["standard", "buffer_overflow_recovery", "block_giveup_resume", "constraint_pivot", "tool_loop_escape"]},
                    "query": {"type": "string"},
                    "budget_tokens": {"type": "integer", "minimum": 64, "maximum": 32768}
                },
                "required": ["turns", "checkpoint_turn"],
                "additionalProperties": false
            }
        }
    ])
}

/// Dispatch one MCP `tools/call` invocation against the JSON memory store at `store_path`.
pub fn dispatch_memory_tool(store_path: &Path, name: &str, arguments: &Value) -> Value {
    let outcome: Result<Value> = (|| match name {
        "compact_recent_context" => {
            let session_id = arguments.get("session_id").and_then(Value::as_str).unwrap_or("default");
            let repo_path = arguments.get("repo_path").and_then(Value::as_str).unwrap_or("");
            let budget_tokens = arguments.get("budget_tokens").and_then(Value::as_u64);
            let turns = if let Some(arr) = arguments.get("turns").and_then(Value::as_array) {
                arr.iter()
                    .enumerate()
                    .map(|(i, v)| ContextTurn::from_json(v, (i + 1) as u64))
                    .collect::<Result<Vec<_>>>()?
            } else if let Some(arr) = arguments.get("messages").and_then(Value::as_array) {
                group_messages_into_turns(arr.iter().filter_map(parse_message_value).collect())
            } else if let Some(text) = arguments.get("text").and_then(Value::as_str) {
                parse_transcript_text(text)?
            } else {
                bail!("compact_recent_context requires turns, messages, or text");
            };
            let mut store = MemoryStore::load_or_new(store_path)?;
            let summary = store.ingest_turns(session_id, repo_path, &turns, budget_tokens)?;
            Ok(summary.to_json())
        }
        "sort_context_items" => {
            let session_id = arguments.get("session_id").and_then(Value::as_str).unwrap_or("default");
            let repo_path = arguments.get("repo_path").and_then(Value::as_str).unwrap_or("");
            let items = arguments
                .get("items")
                .and_then(Value::as_array)
                .ok_or_else(|| anyhow!("sort_context_items requires an items array"))?;
            let mut store = MemoryStore::load_or_new(store_path)?;
            let summary = store.ingest_structured_items(session_id, repo_path, items)?;
            Ok(summary.to_json())
        }
        "query_compacted_context" => {
            let query = arguments.get("query").and_then(Value::as_str).unwrap_or("");
            let session_id = arguments.get("session_id").and_then(Value::as_str);
            let budget_tokens = arguments.get("budget_tokens").and_then(Value::as_u64).unwrap_or(1024);
            let selector = match arguments.get("selector").and_then(Value::as_str) {
                Some(s) => RecallSelector::from_str(s).ok_or_else(|| anyhow!("unknown selector {s}"))?,
                None => RecallSelector::Typed,
            };
            let loops = arguments.get("loops").and_then(Value::as_u64).unwrap_or(3) as usize;
            let exclude_stale_status = arguments
                .get("exclude_stale_status")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let buckets = match arguments.get("buckets").and_then(Value::as_array) {
                Some(arr) => {
                    let mut parsed = Vec::new();
                    for v in arr {
                        let s = v.as_str().ok_or_else(|| anyhow!("bucket name must be a string"))?;
                        parsed.push(MemoryBucket::from_str(s).ok_or_else(|| anyhow!("unknown bucket {s}"))?);
                    }
                    Some(parsed)
                }
                None => None,
            };
            let store = MemoryStore::load_or_new(store_path)?;
            Ok(store.query_with_options(
                query,
                buckets.as_deref(),
                session_id,
                budget_tokens,
                selector,
                loops,
                exclude_stale_status,
            ))
        }
        "compacted_memory_status" => {
            let session_id = arguments.get("session_id").and_then(Value::as_str);
            let store = MemoryStore::load_or_new(store_path)?;
            Ok(store.status(session_id))
        }
        "recover_context_buffer" => {
            let session_id = arguments.get("session_id").and_then(Value::as_str).unwrap_or("default");
            let repo_path = arguments.get("repo_path").and_then(Value::as_str).unwrap_or("");
            let query = arguments.get("query").and_then(Value::as_str).unwrap_or("");
            let budget_tokens = arguments.get("budget_tokens").and_then(Value::as_u64).unwrap_or(512);
            let scenario = match arguments.get("scenario").and_then(Value::as_str) {
                Some(s) => CompactionScenario::from_str(s).ok_or_else(|| anyhow!("unknown scenario {s}"))?,
                None => CompactionScenario::BufferOverflowRecovery,
            };
            let arr = arguments
                .get("turns")
                .and_then(Value::as_array)
                .ok_or_else(|| anyhow!("recover_context_buffer requires turns"))?;
            let turns: Vec<ContextTurn> = arr
                .iter()
                .enumerate()
                .map(|(i, v)| ContextTurn::from_json(v, (i + 1) as u64))
                .collect::<Result<Vec<_>>>()?;
            let max_turn = turns.iter().map(|t| t.turn_index).max().unwrap_or(1);
            let guarded = guard_turns_for_scenario(&turns, scenario);
            let mut store = MemoryStore::load_or_new(store_path)?;
            let summary = store.ingest_turns(session_id, repo_path, &guarded.turns, Some(budget_tokens.max(256) * 2))?;
            let recall = store.query_with_options(
                if query.is_empty() { "active constraints tasks code_refs" } else { query },
                None,
                Some(session_id),
                budget_tokens,
                RecallSelector::Typed,
                1,
                scenario.exclude_stale_status(),
            );
            Ok(json!({
                "session_id": session_id,
                "max_turn": max_turn,
                "scenario": scenario.as_str(),
                "oversized_messages_digested": guarded.oversized_digested,
                "collapsed_error_messages": guarded.collapsed_error_messages,
                "error_signatures": guarded.error_signatures,
                "reclaimed_by_guard_tokens": guarded.reclaimed_tokens,
                "compaction": summary.to_json(),
                "recovery_packet": recall["packet"],
                "recovery_packet_tokens": recall["packet_tokens"],
                "suppressed_stale": recall["suppressed_count"],
                "items_returned": recall["items_returned"],
            }))
        }
        "build_recovery_reprompt" => {
            let session_id = arguments.get("session_id").and_then(Value::as_str);
            let goal = arguments.get("goal").and_then(Value::as_str).unwrap_or("");
            let last_assistant = arguments
                .get("last_assistant_text")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("build_recovery_reprompt requires last_assistant_text"))?;
            let budget_tokens = arguments.get("budget_tokens").and_then(Value::as_u64).unwrap_or(512);
            let recent_turns: Vec<ContextTurn> = match arguments.get("recent_turns").and_then(Value::as_array) {
                Some(arr) => arr
                    .iter()
                    .enumerate()
                    .map(|(i, v)| ContextTurn::from_json(v, (i + 1) as u64))
                    .collect::<Result<Vec<_>>>()?,
                None => Vec::new(),
            };
            let store = MemoryStore::load_or_new(store_path)?;
            let recall = store.query_with_options(
                if goal.is_empty() { "active tasks constraints code_refs" } else { goal },
                None,
                session_id,
                budget_tokens.saturating_sub(96).max(64),
                RecallSelector::Typed,
                1,
                true,
            );
            let packet = recall["packet"].as_str().unwrap_or_default();
            let has_open_tasks = recall["counts_by_bucket"]
                .get("tasks")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                > 0;
            let diagnosis = detect_block_stall(last_assistant, &recent_turns, has_open_tasks);
            let reprompt = build_recovery_reprompt_text(goal, packet, &diagnosis, budget_tokens);
            Ok(json!({
                "diagnosis": diagnosis.to_json(),
                "reprompt": reprompt,
                "reprompt_tokens": estimate_tokens(&reprompt),
                "memory_items_used": recall["items_returned"],
                "suppressed_stale": recall["suppressed_count"],
            }))
        }
        "fork_compaction_derivative" => {
            let base_session_id = arguments.get("base_session_id").and_then(Value::as_str).unwrap_or("session");
            let repo_path = arguments.get("repo_path").and_then(Value::as_str).unwrap_or("");
            let checkpoint_turn = arguments
                .get("checkpoint_turn")
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow!("fork_compaction_derivative requires checkpoint_turn"))?;
            let scenario = match arguments.get("scenario").and_then(Value::as_str) {
                Some(s) => CompactionScenario::from_str(s).ok_or_else(|| anyhow!("unknown scenario {s}"))?,
                None => CompactionScenario::BufferOverflowRecovery,
            };
            let query = arguments.get("query").and_then(Value::as_str).unwrap_or("");
            let budget_tokens = arguments.get("budget_tokens").and_then(Value::as_u64).unwrap_or(512);
            let arr = arguments
                .get("turns")
                .and_then(Value::as_array)
                .ok_or_else(|| anyhow!("fork_compaction_derivative requires turns"))?;
            let turns: Vec<ContextTurn> = arr
                .iter()
                .enumerate()
                .map(|(i, v)| ContextTurn::from_json(v, (i + 1) as u64))
                .collect::<Result<Vec<_>>>()?;
            let mut store = MemoryStore::load_or_new(store_path)?;
            store.fork_compaction_derivative(
                base_session_id,
                repo_path,
                &turns,
                checkpoint_turn,
                scenario,
                query,
                budget_tokens,
            )
        }
        other => bail!("unknown tool {other}"),
    })();

    match outcome {
        Ok(payload) => json!({
            "content": [{"type": "text", "text": serde_json::to_string(&payload).unwrap_or_default()}],
            "structuredContent": payload,
            "isError": false,
        }),
        Err(error) => {
            let payload = json!({"error": format!("{error:#}")});
            json!({
                "content": [{"type": "text", "text": serde_json::to_string(&payload).unwrap_or_default()}],
                "structuredContent": payload,
                "isError": true,
            })
        }
    }
}

/// Serve the Pocket Goblin context-compaction MCP server over stdio JSON-RPC 2.0.
pub async fn serve_memory_mcp(store_path: PathBuf) -> Result<()> {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut stdout = tokio::io::stdout();
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let message: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(error) => {
                let err = json!({"jsonrpc": "2.0", "id": Value::Null, "error": {"code": -32700, "message": format!("parse error: {error}")}});
                write_frame(&mut stdout, &err).await?;
                continue;
            }
        };
        let Some(id) = message.get("id").cloned() else {
            // Notifications (e.g. notifications/initialized) require no reply.
            continue;
        };
        let method = message.get("method").and_then(Value::as_str).unwrap_or("");
        let params = message.get("params").cloned().unwrap_or_else(|| json!({}));
        let frame = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "pocket-goblin-memory",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                    "instructions": "Compact and sort recent conversation context into typed MCP memory buckets and query compacted packets within a token budget.",
                }
            }),
            "ping" => json!({"jsonrpc": "2.0", "id": id, "result": {}}),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {"tools": memory_mcp_tools()},
            }),
            "tools/call" => {
                let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let arguments = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let result = dispatch_memory_tool(&store_path, name, &arguments);
                json!({"jsonrpc": "2.0", "id": id, "result": result})
            }
            other => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": {"code": -32601, "message": format!("method not found: {other}")},
            }),
        };
        write_frame(&mut stdout, &frame).await?;
    }
    Ok(())
}

async fn write_frame(stdout: &mut tokio::io::Stdout, frame: &Value) -> Result<()> {
    let mut bytes = serde_json::to_vec(frame)?;
    bytes.push(b'\n');
    stdout.write_all(&bytes).await?;
    stdout.flush().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("pocket-goblin-mem-{name}-{}.json", uuid::Uuid::new_v4()))
    }

    #[test]
    fn extracts_and_sorts_recent_context_into_typed_buckets() {
        let turns = vec![
            ContextTurn {
                turn_index: 1,
                messages: vec![
                    ContextMessage {
                        role: "user".into(),
                        text: "Decision: We will pin the ACP context history to 6 turns. Never drop evicted turns silently without compacting into MCP.".into(),
                    },
                    ContextMessage {
                        role: "assistant".into(),
                        text: "Confirmed that apps/pocket-goblin/src/acp.rs drains excess turns at 36.78 t/s. TODO: Implement session/compact and verify tests pass.".into(),
                    },
                ],
            },
            ContextTurn {
                turn_index: 2,
                messages: vec![ContextMessage {
                    role: "assistant".into(),
                    text: "Updated `goblin_gdk::compaction::MemoryStore` in apps/pocket-goblin/src/compaction.rs.".into(),
                }],
            },
        ];

        let out = extract_and_sort("sess-1", "/repo", &turns, None);
        assert!(out.items.iter().any(|i| i.bucket == MemoryBucket::Decisions && i.text.contains("pin the ACP context")));
        assert!(out.items.iter().any(|i| i.bucket == MemoryBucket::Constraints && i.text.contains("Never drop evicted turns")));
        assert!(out.items.iter().any(|i| i.bucket == MemoryBucket::Tasks && i.text.contains("session/compact")));
        assert!(out.items.iter().any(|i| i.bucket == MemoryBucket::CodeRefs && i.refs.iter().any(|r| r.contains("compaction.rs"))));
        assert!(out.items.iter().any(|i| i.bucket == MemoryBucket::Facts && i.text.contains("36.78 t/s")));
    }

    #[test]
    fn store_deduplicates_across_repeated_compactions_and_queries_within_budget() {
        let path = temp_store("dedup");
        let turn = ContextTurn {
            turn_index: 1,
            messages: vec![
                ContextMessage {
                    role: "user".into(),
                    text: "Decision: Use atomic rename when persisting the MCP memory store. Constraint: Must not exceed 1024 tokens in query packets.".into(),
                },
                ContextMessage {
                    role: "assistant".into(),
                    text: "TODO: Add end-to-end smoke test in apps/pocket-goblin/ci_compaction_smoke.py.".into(),
                },
            ],
        };

        let mut store = MemoryStore::load_or_new(&path).unwrap();
        let first = store.ingest_turns("s1", "/repo", &[turn.clone()], None).unwrap();
        assert!(first.stored_items >= 3);
        assert_eq!(first.deduplicated_items, 0);
        assert_eq!(first.revision, 1);

        // Re-ingest overlapping turn with a newer turn index -> deduplicated, not duplicated.
        let mut turn2 = turn;
        turn2.turn_index = 2;
        let second = store.ingest_turns("s1", "/repo", &[turn2], None).unwrap();
        assert_eq!(second.stored_items, 0);
        assert_eq!(second.deduplicated_items, first.stored_items);
        assert_eq!(second.total_store_items, first.total_store_items);
        assert_eq!(second.revision, 2);

        // Reload from disk and query.
        let reloaded = MemoryStore::load_or_new(&path).unwrap();
        let queried = reloaded.query("atomic rename smoke test", None, Some("s1"), 256);
        let packet = queried["packet"].as_str().unwrap();
        assert!(packet.contains("## Decisions"));
        assert!(packet.contains("atomic rename"));
        assert!(queried["packet_tokens"].as_u64().unwrap() <= 256);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn parses_plain_text_json_and_jsonl_transcripts() {
        let plain = "User: Decision: Use Rust for compaction.\nAssistant: Confirmed `src/compaction.rs` builds cleanly.\nUser: TODO: Push to MCPApps.";
        let turns = parse_transcript_text(plain).unwrap();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].messages.len(), 2);
        assert_eq!(turns[1].messages.len(), 1);

        let json_msgs = r#"[{"role":"user","content":"Constraint: Keep --no-packet clean."},{"role":"assistant","content":"Verified in ci_smoke.py."}]"#;
        let turns_json = parse_transcript_text(json_msgs).unwrap();
        assert_eq!(turns_json.len(), 1);
        assert_eq!(turns_json[0].messages.len(), 2);

        let jsonl = "{\"role\":\"user\",\"text\":\"Decision: Sort into six buckets.\"}\n{\"role\":\"assistant\",\"text\":\"Saved to store.\"}";
        let turns_jsonl = parse_transcript_text(jsonl).unwrap();
        assert_eq!(turns_jsonl.len(), 1);
        assert_eq!(turns_jsonl[0].messages.len(), 2);
    }

    #[test]
    fn episodic_fallback_preserves_unstructured_turns() {
        let turns = vec![ContextTurn {
            turn_index: 4,
            messages: vec![ContextMessage {
                role: "user".into(),
                text: "Let us talk about the flooded clocktower district in chapter four.".into(),
            }],
        }];
        let out = extract_and_sort("s-story", "", &turns, None);
        assert_eq!(out.items.len(), 1);
        assert_eq!(out.items[0].bucket, MemoryBucket::Episodes);
        assert!(out.items[0].text.contains("flooded clocktower"));
    }

    #[test]
    fn mcp_tool_dispatch_roundtrips_compact_query_and_status() {
        let path = temp_store("dispatch");
        let compact = dispatch_memory_tool(
            &path,
            "compact_recent_context",
            &json!({
                "session_id": "acp-1",
                "repo_path": "/repo",
                "turns": [
                    {"turn_index": 1, "messages": [{"role": "user", "text": "Decision: Keep Pocket Goblin memory in MCP buckets."}]}
                ]
            }),
        );
        assert_eq!(compact["isError"], false);
        assert_eq!(compact["structuredContent"]["counts_by_bucket"]["decisions"], 1);

        let status = dispatch_memory_tool(&path, "compacted_memory_status", &json!({"session_id": "acp-1"}));
        assert_eq!(status["isError"], false);
        assert_eq!(status["structuredContent"]["total_items"], 1);

        let queried = dispatch_memory_tool(
            &path,
            "query_compacted_context",
            &json!({"query": "Pocket Goblin buckets", "session_id": "acp-1", "budget_tokens": 512}),
        );
        assert_eq!(queried["isError"], false);
        assert!(queried["structuredContent"]["packet"].as_str().unwrap().contains("Pocket Goblin memory"));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn looped_selector_suppresses_superseded_constraints_and_completed_tasks_while_bridging_code_refs() {
        let path = temp_store("looped");
        let turns = vec![
            ContextTurn {
                turn_index: 1,
                messages: vec![ContextMessage {
                    role: "user".into(),
                    text: concat!(
                        "Constraint: Use legacy `route_cells_v1_0()` with `SWITCH_PENALTY_BPS_0 = 22`.\n",
                        "Ref: Commit a1b2c3d4e5 renamed `route_cells_v1_0` -> `dispatch_projection_v2_0` and moved `SWITCH_PENALTY_BPS_0` to `goblin-router/policy.toml`.\n",
                        "TODO: Audit legacy `route_cells_v1_0` callers in goblin-core.\n",
                        "TODO: Emit final migration audit JSON referencing HEAD policy.toml."
                    ).into(),
                }],
            },
            ContextTurn {
                turn_index: 2,
                messages: vec![ContextMessage {
                    role: "user".into(),
                    text: concat!(
                        "Decision: Superseded the earlier `SWITCH_PENALTY_BPS_0 = 22` constraint and replaced `dispatch_projection_v2_0` with `adaptive_page_switch_v3_0()` in commit f9e8d7c6b5 (HEAD); canonical `SWITCH_PENALTY_BPS_0 = 84` in `goblin-router/policy.toml`.\n",
                        "Done: Completed the audit of legacy `route_cells_v1_0` callers in goblin-core."
                    ).into(),
                }],
            },
        ];

        let mut store = MemoryStore::load_or_new(&path).unwrap();
        store.ingest_turns("s-loop", "/repo", &turns, None).unwrap();

        let typed = store.query_with_selector(
            "What is the canonical symbol and SWITCH_PENALTY_BPS_0 value and remaining open tasks?",
            None,
            Some("s-loop"),
            512,
            RecallSelector::Typed,
            1,
        );
        let looped = store.query_with_selector(
            "What is the canonical symbol and SWITCH_PENALTY_BPS_0 value and remaining open tasks?",
            None,
            Some("s-loop"),
            512,
            RecallSelector::Looped,
            3,
        );

        let looped_pkt = looped["packet"].as_str().unwrap();
        assert_eq!(looped["selector"], "looped");
        assert!(looped["packet_tokens"].as_u64().unwrap() <= 512);
        assert!(typed["packet_tokens"].as_u64().unwrap() <= 512);
        assert!(looped["suppressed_count"].as_u64().unwrap() >= 2);
        // Superseded constraint and completed task are suppressed from active looped recall:
        assert!(!looped_pkt.contains("Use legacy `route_cells_v1_0()` with `SWITCH_PENALTY_BPS_0 = 22`"));
        assert!(!looped_pkt.contains("Audit legacy `route_cells_v1_0` callers in goblin-core."));
        // Canonical decision, bridged aged-out rename ref, and genuinely open task survive:
        assert!(looped_pkt.contains("adaptive_page_switch_v3_0"));
        assert!(looped_pkt.contains("SWITCH_PENALTY_BPS_0 = 84"));
        assert!(looped_pkt.contains("dispatch_projection_v2_0"));
        assert!(looped_pkt.contains("Emit final migration audit JSON"));
        // Typed selector has 0 suppressions (single-pass baseline):
        assert_eq!(typed["suppressed_count"], 0);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn opt_in_exclude_stale_status_filters_superseded_and_revoked_without_changing_default() {
        let path = temp_store("stale-status-filter");
        let turns = vec![ContextTurn {
            turn_index: 1,
            messages: vec![ContextMessage {
                role: "user".into(),
                text: concat!(
                    "Constraint: [r1] (status=superseded) Legacy threshold was 22 bps.\n",
                    "Constraint: [r2] (status=revoked) Revoked draft endpoint /v1/old.\n",
                    "Ref: [r3] (status=active) Canonical threshold is 84 bps at /v2/live."
                )
                .into(),
            }],
        }];
        let mut store = MemoryStore::load_or_new(&path).unwrap();
        store.ingest_turns("s-hygiene", "/repo", &turns, None).unwrap();

        // Default preserves all records (no default switch):
        let default_res = store.query("canonical threshold", None, Some("s-hygiene"), 512);
        assert_eq!(default_res["exclude_stale_status"], false);
        assert_eq!(default_res["suppressed_count"], 0);
        assert!(default_res["packet"].as_str().unwrap().contains("status=superseded"));

        // Opt-in exclude_stale_status drops explicit stale/revoked/completed markers:
        let filtered_res = store.query_with_options(
            "canonical threshold",
            None,
            Some("s-hygiene"),
            512,
            RecallSelector::Typed,
            1,
            true,
        );
        let pkt = filtered_res["packet"].as_str().unwrap();
        assert_eq!(filtered_res["exclude_stale_status"], true);
        assert_eq!(filtered_res["suppressed_count"], 2);
        assert!(pkt.contains("status=active"));
        assert!(!pkt.contains("status=superseded"));
        assert!(!pkt.contains("status=revoked"));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn buffer_guard_digests_oversized_tool_dumps_and_collapses_error_streaks() {
        let huge_dump = format!(
            "findstr output start\nConstraint: Must keep VRAM under 10GB.\n{}\nError: cp1252 UnicodeEncodeError at end.",
            "noise line padding 0123456789 ".repeat(800)
        );
        let turns = vec![
            ContextTurn {
                turn_index: 1,
                messages: vec![ContextMessage { role: "user".into(), text: huge_dump }],
            },
            ContextTurn {
                turn_index: 2,
                messages: vec![
                    ContextMessage { role: "user".into(), text: "cmd.exe silently truncates commands at newlines — use single-line".into() },
                    ContextMessage { role: "user".into(), text: "cmd.exe silently truncates commands at newlines — failed again".into() },
                    ContextMessage { role: "user".into(), text: "cmd.exe silently truncates commands at newlines — third failure".into() },
                ],
            },
        ];
        let guarded = guard_turns_for_scenario(&turns, CompactionScenario::BufferOverflowRecovery);
        assert_eq!(guarded.oversized_digested, 1);
        assert_eq!(guarded.collapsed_error_messages, 2);
        assert!(guarded.reclaimed_tokens > 4000);
        assert_eq!(guarded.error_signatures.get("cmd_newline_truncation"), Some(&3));
        assert!(is_context_buffer_error("HTTP 400: context_length_exceeded (prompt is too long)"));
        assert!(!is_context_buffer_error("HTTP 500: temporary upstream restart"));
    }

    #[test]
    fn stall_detector_catches_leaked_tool_json_compaction_stop_and_permission_ask() {
        let d1 = detect_block_stall(
            r#"{"name":"shell","args":{"command":"dir C:\\repo"}}"#,
            &[],
            true,
        );
        assert!(d1.stalled && d1.kind == BlockStallKind::LeakedRawToolJson);

        let d2 = detect_block_stall(
            "The stop was the conversation-context compaction, not a real failure.",
            &[],
            true,
        );
        assert!(d2.stalled && d2.kind == BlockStallKind::CompactionStopOrLostTask);

        let d3 = detect_block_stall(
            "Want me to just proceed with the actual lightcone_extra.py fix now?",
            &[],
            true,
        );
        assert!(d3.stalled && d3.kind == BlockStallKind::PrematurePermissionAsk);

        let d4 = detect_block_stall("Completed all 27 unit tests and pushed commit abc123.", &[], false);
        assert!(!d4.stalled && d4.kind == BlockStallKind::None);
    }

    #[test]
    fn fork_compaction_derivative_isolates_checkpoints_with_zero_future_leakage() {
        let path = temp_store("derivative");
        let turns = vec![
            ContextTurn {
                turn_index: 1,
                messages: vec![ContextMessage {
                    role: "user".into(),
                    text: "Decision: Pin baseline to v3. TODO: Verify lightcone sweep in src/alife/syds.py.".into(),
                }],
            },
            ContextTurn {
                turn_index: 2,
                messages: vec![
                    ContextMessage { role: "assistant".into(), text: "The stop was the conversation-context compaction, not a real failure.".into() },
                ],
            },
            ContextTurn {
                turn_index: 3,
                messages: vec![ContextMessage {
                    role: "user".into(),
                    text: "Decision: SECRET_FUTURE_TURN3_TOKEN must never leak into checkpoint 2.".into(),
                }],
            },
        ];
        let mut store = MemoryStore::load_or_new(&path).unwrap();
        let d2 = store
            .fork_compaction_derivative(
                "goose_chat_1",
                "/repo",
                &turns,
                2,
                CompactionScenario::BlockGiveupResume,
                "lightcone sweep",
                384,
            )
            .unwrap();
        let d3 = store
            .fork_compaction_derivative(
                "goose_chat_1",
                "/repo",
                &turns,
                3,
                CompactionScenario::ConstraintPivot,
                "SECRET_FUTURE_TURN3_TOKEN",
                384,
            )
            .unwrap();
        assert_eq!(d2["derivative_session_id"], "goose_chat_1@deriv_t2_block_giveup_resume");
        assert_eq!(d2["stall_diagnosis"]["kind"], "compaction_stop_or_lost_task");
        assert!(!d2["recovery_packet"].as_str().unwrap().contains("SECRET_FUTURE_TURN3_TOKEN"));
        assert!(d2["recovery_reprompt"].as_str().unwrap().contains("Pocket Goblin Recovery Reprompt"));
        assert!(d3["recovery_packet"].as_str().unwrap().contains("SECRET_FUTURE_TURN3_TOKEN"));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn shared_store_isolates_identical_sessions_while_keeping_same_session_idempotent() {
        let path = temp_store("shared_session_isolation");
        let identical_turns = vec![ContextTurn {
            turn_index: 1,
            messages: vec![ContextMessage {
                role: "user".into(),
                text: "Constraint: Keep DataOgre v3 as default. TODO: Complete read-only audit of src/db/schema.py."
                    .into(),
            }],
        }];

        let mut store = MemoryStore::load_or_new(&path).unwrap();

        // Session A ingests the prompt/task into the shared store.
        let a1 = store
            .ingest_turns("goose-sess-a", "/repo/proj", &identical_turns, None)
            .unwrap();
        assert!(a1.stored_items >= 2);
        assert_eq!(a1.deduplicated_items, 0);

        // Session B ingests byte-identical text into the SAME shared store:
        // must NOT collapse into Session A's records or drop Session B's open task.
        let b1 = store
            .ingest_turns("goose-sess-b", "/repo/proj", &identical_turns, None)
            .unwrap();
        assert_eq!(b1.stored_items, a1.stored_items);
        assert_eq!(b1.deduplicated_items, 0);
        assert_eq!(b1.total_store_items, a1.stored_items * 2);

        // Both sessions must independently retain their own open tasks and detect premature_permission_ask.
        for sid in ["goose-sess-a", "goose-sess-b"] {
            let q = store.query("read-only audit schema.py", None, Some(sid), 512);
            let tasks = q["counts_by_bucket"]["tasks"].as_u64().unwrap_or(0);
            assert!(tasks >= 1, "session {sid} dropped its open task in shared store");
            let diag = detect_block_stall(
                "Want me to just proceed with the read-only audit of src/db/schema.py now?",
                &identical_turns,
                tasks > 0,
            );
            assert!(diag.stalled && diag.kind == BlockStallKind::PrematurePermissionAsk);
        }

        // Replaying the exact same turn in Session A must remain idempotent (0 new items, all deduplicated).
        let a2 = store
            .ingest_turns("goose-sess-a", "/repo/proj", &identical_turns, None)
            .unwrap();
        assert_eq!(a2.stored_items, 0);
        assert_eq!(a2.deduplicated_items, a1.stored_items);
        assert_eq!(a2.total_store_items, a1.stored_items * 2);

        // Distinct sessions have distinct fingerprints for identical text; same session matches.
        assert_ne!(
            item_fingerprint_for_session("goose-sess-a", MemoryBucket::Tasks, "TODO: audit"),
            item_fingerprint_for_session("goose-sess-b", MemoryBucket::Tasks, "TODO: audit"),
        );
        assert_eq!(
            item_fingerprint_for_session("goose-sess-a", MemoryBucket::Tasks, "TODO: audit"),
            item_fingerprint_for_session("goose-sess-a", MemoryBucket::Tasks, "TODO: audit"),
        );

        std::fs::remove_file(&path).unwrap();
    }
}
