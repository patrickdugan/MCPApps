//! goblin-gdk: a Goose GDK app built on the `goose-agent` state machine.
//!
//! The app assembles two GDK steps. `CompactContextOperation` contributes a prompt part holding a
//! compact code-context packet (and, when MCP memory compaction is enabled, a second prompt part
//! holding relevant sorted items recalled from the MCP memory store). `InferenceRunner` then calls
//! an OpenAI-compatible provider from `goose-providers`. The code packet comes from the Data Goblin
//! MCP server (`python -m MCP.mcp03.goblin_server`), which runs a small local router over the
//! repository's code MCP surface and returns only a token-budgeted packet. With `--no-packet` the
//! same machine runs without the code packet's contribution, so the two runs differ only in the
//! packet.
//!
//! Modes:
//! - Default (one-shot): prints one JSON receipt (answer, provider tokens, packet & memory stats).
//! - `--acp`: serves the Agent Client Protocol on stdio for TitanAgent / OpenAB, compacting and
//!   sorting overflow turns (or explicit `session/compact` requests) into the MCP memory server.
//! - `--compact-context PATH`: compacts and sorts a recent-context transcript file into the MCP.
//! - `--memory-mcp --memory-store PATH`: runs the built-in stdio MCP server (`2025-06-18`) backed
//!   by a typed persistent JSON store (`decisions`, `constraints`, `tasks`, `code_refs`, `facts`,
//!   `episodes`).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use goblin_gdk::compaction::{self, ContextMessage, ContextTurn};
use goblin_gdk::mcp::McpClient;
use goose_agent::inference::{InferenceEffect, InferenceRunner};
use goose_agent::machine::{EffectHandler, MachineSession, SessionLoader, StateMachine, Step};
use goose_agent::operation::{Emitter, MachineEffect, Operation};
use goose_provider_types::conversation::message::Message;
use goose_provider_types::conversation::token_usage::ProviderUsage;
use goose_provider_types::conversation::Conversation;
use goose_provider_types::model::ModelConfig;
use goose_providers::api_client::{ApiClient, AuthMethod};
use goose_providers::openai_compatible::OpenAiCompatibleProvider;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

mod acp;

// ---- GDK session, effects and runtime ----

#[derive(Clone)]
struct AppSession {
    id: String,
    conversation: Conversation,
}

impl MachineSession for AppSession {
    fn id(&self) -> &str {
        &self.id
    }
    fn conversation(&self) -> Option<&Conversation> {
        Some(&self.conversation)
    }
}

enum AppEffect {
    Append(Message),
    Usage(ProviderUsage),
}

impl MachineEffect for AppEffect {
    fn ensure_message_ids(&mut self) {
        if let AppEffect::Append(message) = self {
            if message.id.is_none() {
                message.id = Some(format!("msg_{}", uuid::Uuid::new_v4()));
            }
        }
    }
}

impl From<Message> for AppEffect {
    fn from(message: Message) -> Self {
        AppEffect::Append(message)
    }
}

impl InferenceEffect for AppEffect {
    fn record_usage(usage: ProviderUsage) -> Self {
        AppEffect::Usage(usage)
    }
}

struct Runtime {
    session: Mutex<AppSession>,
    usage: Mutex<Vec<ProviderUsage>>,
}

#[async_trait]
impl SessionLoader<AppSession> for Runtime {
    async fn load(&self, _session_id: &str) -> Result<AppSession> {
        Ok(self.session.lock().unwrap().clone())
    }
}

#[async_trait]
impl EffectHandler<AppSession, AppEffect> for Runtime {
    async fn apply_effects(&self, _session: &AppSession, effects: &mut [AppEffect], _emit: &Emitter) -> Result<()> {
        for effect in effects.iter() {
            match effect {
                AppEffect::Append(message) => self.session.lock().unwrap().conversation.push(message.clone()),
                AppEffect::Usage(usage) => self.usage.lock().unwrap().push(usage.clone()),
            }
        }
        Ok(())
    }
}

// ---- the operation that grounds inference in compact MCP packets ----

struct CompactContextOperation {
    packet: String,
    compacted_memory: String,
}

#[async_trait]
impl Operation<AppSession, AppEffect> for CompactContextOperation {
    fn name(&self) -> &'static str {
        "compact_context"
    }

    async fn prompt_parts(&self, _session: &AppSession, _conversation: &Conversation) -> Result<Vec<(String, String)>> {
        let mut parts = Vec::new();
        if !self.packet.is_empty() {
            parts.push(("retrieved_code_context".to_string(), self.packet.clone()));
        }
        if !self.compacted_memory.is_empty() {
            parts.push(("compacted_session_memory".to_string(), self.compacted_memory.clone()));
        }
        Ok(parts)
    }
}

// ---- MCP helpers: code-packet retrieval and recent-context compaction ----

/// Ask the goblin server for the compact packet for `task` over `repo`. Returns the packet text and
/// the server's accounting without the packet.
async fn fetch_packet(goblin: &mut McpClient, args: &Args, task: &str, repo: &str) -> Result<(String, Value)> {
    let mut result = goblin
        .call_tool(
            "compact_context",
            json!({"task": task, "repo_path": repo, "budget_tokens": args.budget,
                   "max_tool_calls": args.max_tool_calls, "arm": args.arm}),
        )
        .await?;
    let packet = result["packet"].as_str().unwrap_or_default().to_string();
    if let Some(object) = result.as_object_mut() {
        object.remove("packet");
    }
    Ok((packet, result))
}

/// Spawn the configured MCP memory-compaction server (either external `--memory-mcp-cmd` or our own
/// built-in `goblin-gdk --memory-mcp --memory-store PATH`).
async fn spawn_memory_mcp(args: &Args) -> Result<McpClient> {
    if let Some(cmd) = &args.memory_mcp_cmd {
        let arg_refs: Vec<&str> = args.memory_mcp_args.iter().map(String::as_str).collect();
        return McpClient::spawn(cmd, &arg_refs, "", "goblin-gdk").await;
    }
    let store = args
        .memory_store
        .as_ref()
        .ok_or_else(|| anyhow!("memory MCP requested without --memory-store or --memory-mcp-cmd"))?;
    let exe = std::env::current_exe().context("locating current goblin-gdk executable")?;
    let exe_str = exe.to_string_lossy().into_owned();
    let store_str = store.to_string_lossy().into_owned();
    McpClient::spawn(&exe_str, &["--memory-mcp", "--memory-store", &store_str], "", "goblin-gdk").await
}

/// Send recent conversation turns to the MCP memory server to extract, classify, deduplicate, and
/// sort them into typed MCP buckets.
async fn compact_turns_via_mcp(
    memory: &mut McpClient,
    session_id: &str,
    repo: &str,
    turns: &[ContextTurn],
    budget_tokens: Option<u64>,
) -> Result<Value> {
    let mut arguments = json!({
        "session_id": session_id,
        "repo_path": repo,
        "turns": turns.iter().map(ContextTurn::to_json).collect::<Vec<_>>(),
    });
    if let Some(budget) = budget_tokens {
        arguments["budget_tokens"] = json!(budget);
    }
    memory.call_tool("compact_recent_context", arguments).await
}

/// Query the MCP memory server for a token-budgeted packet of relevant sorted memory items.
async fn query_memory_via_mcp(
    memory: &mut McpClient,
    query: &str,
    session_id: Option<&str>,
    budget_tokens: u64,
    selector: &str,
    selector_loops: usize,
    exclude_stale_status: bool,
) -> Result<(String, Value)> {
    let mut arguments = json!({
        "query": query,
        "budget_tokens": budget_tokens,
        "selector": selector,
        "loops": selector_loops,
        "exclude_stale_status": exclude_stale_status,
    });
    if let Some(sid) = session_id {
        if !sid.is_empty() {
            arguments["session_id"] = json!(sid);
        }
    }
    let mut result = memory.call_tool("query_compacted_context", arguments).await?;
    let packet = result["packet"].as_str().unwrap_or_default().to_string();
    if let Some(object) = result.as_object_mut() {
        object.remove("packet");
        object.remove("items");
    }
    Ok((packet, result))
}

/// Fork an isolated derivative compaction branch via the MCP memory server.
async fn fork_derivative_via_mcp(
    memory: &mut McpClient,
    base_session_id: &str,
    repo: &str,
    turns: &[ContextTurn],
    checkpoint_turn: u64,
    scenario: &str,
    query: &str,
    budget_tokens: u64,
) -> Result<Value> {
    memory
        .call_tool(
            "fork_compaction_derivative",
            json!({
                "base_session_id": base_session_id,
                "repo_path": repo,
                "turns": turns.iter().map(ContextTurn::to_json).collect::<Vec<_>>(),
                "checkpoint_turn": checkpoint_turn,
                "scenario": scenario,
                "query": query,
                "budget_tokens": budget_tokens,
            }),
        )
        .await
}

/// Convert one GDK conversation turn (`Vec<Message>`) into a serializable `ContextTurn`.
pub(crate) fn messages_to_context_turn(turn_index: u64, messages: &[Message]) -> ContextTurn {
    let converted = messages
        .iter()
        .filter_map(|msg| {
            let text = msg.as_concat_text();
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return None;
            }
            let role = format!("{:?}", msg.role).to_ascii_lowercase();
            Some(ContextMessage { role, text: trimmed.to_owned() })
        })
        .collect();
    ContextTurn { turn_index, messages: converted }
}

/// Run the two-step machine over `conversation`, whose last message is the user's turn, and return
/// the final conversation with the usage of each inference call. Cancelling `cancel` stops the
/// machine at its next step boundary or during inference.
async fn infer(
    args: &Args,
    conversation: Conversation,
    packet: String,
    compacted_memory: String,
    cancel: CancellationToken,
) -> Result<(Conversation, Vec<ProviderUsage>)> {
    let api = ApiClient::with_timeout_and_tls(
        args.base_url.clone(),
        AuthMethod::NoAuth,
        std::time::Duration::from_secs(args.timeout_secs),
        None,
    )?;
    let provider = Arc::new(OpenAiCompatibleProvider::new("local".into(), api, String::new()).with_supports_streaming(false));
    let machine = StateMachine::new(
        vec![
            Step::Operation(Arc::new(CompactContextOperation { packet, compacted_memory })),
            Step::Inference(Arc::new(InferenceRunner::new(
                provider,
                ModelConfig::new(&args.model).with_max_tokens(args.max_tokens),
            ))),
        ],
        cancel.clone(),
    );
    let runtime = Runtime {
        session: Mutex::new(AppSession { id: "goblin".into(), conversation }),
        usage: Mutex::new(Vec::new()),
    };
    let (tx, mut rx) = mpsc::unbounded_channel();
    let emit = Emitter::new(tx, cancel);
    tokio::spawn(async move { while rx.recv().await.is_some() {} });
    let session = machine.run(&runtime, "goblin", &emit).await?;
    let usage = runtime.usage.into_inner().unwrap();
    Ok((session.conversation, usage))
}

/// Provider-reported (input, output) tokens summed over inference calls.
fn token_totals(usage: &[ProviderUsage]) -> (i64, i64) {
    (
        usage.iter().filter_map(|u| u.usage.input_tokens).sum(),
        usage.iter().filter_map(|u| u.usage.output_tokens).sum(),
    )
}

// ---- command line ----

const USAGE: &str = "\
usage: goblin-gdk --task TEXT|--task-file PATH --repo PATH [--base-url URL] [--model ID] [--budget N] [--no-packet] [--memory-store PATH]
       goblin-gdk --acp [--repo PATH] [--agent-name NAME] [--audit-log PATH] [--history-turns N] [--recall-bytes N] [--memory-store PATH] [--memory-budget N] [--base-url URL] [--model ID] [--budget N] [--no-packet]
       goblin-gdk --compact-context PATH --memory-store PATH [--keep-recent N] [--compact-budget N] [--session-id ID] [--repo PATH] [--task QUERY]
       goblin-gdk --memory-mcp --memory-store PATH";

struct Args {
    repo: String,
    task: String,
    base_url: String,
    model: String,
    budget: u64,
    max_tool_calls: u64,
    arm: String,
    python: String,
    goblin_cwd: String,
    no_packet: bool,
    max_tokens: Option<i32>,
    timeout_secs: u64,
    acp: bool,
    agent_name: String,
    audit_log: Option<PathBuf>,
    history_turns: usize,
    recall_bytes: usize,
    memory_mcp: bool,
    memory_store: Option<PathBuf>,
    memory_budget: u64,
    memory_selector: String,
    selector_loops: usize,
    compact_budget: Option<u64>,
    memory_mcp_cmd: Option<String>,
    memory_mcp_args: Vec<String>,
    compact_context: Option<PathBuf>,
    keep_recent: usize,
    session_id: String,
    exclude_stale_status: bool,
    max_context_tokens: Option<u64>,
    auto_reprompt_max: usize,
}

impl Args {
    pub(crate) fn memory_enabled(&self) -> bool {
        self.memory_store.is_some() || self.memory_mcp_cmd.is_some()
    }
}

impl Default for Args {
    fn default() -> Self {
        Self {
            repo: String::new(),
            task: String::new(),
            base_url: "http://127.0.0.1:8093/v1/".into(),
            model: "qwen2.5-0.5b-instruct".into(),
            budget: 2048,
            max_tool_calls: 24,
            arm: "hybrid".into(),
            python: "python3".into(),
            goblin_cwd: ".".into(),
            no_packet: false,
            max_tokens: None,
            timeout_secs: 600,
            acp: false,
            agent_name: "pocket-goblin".into(),
            audit_log: None,
            history_turns: 6,
            recall_bytes: 0,
            memory_mcp: false,
            memory_store: None,
            memory_budget: 1024,
            memory_selector: "typed".into(),
            selector_loops: 3,
            compact_budget: None,
            memory_mcp_cmd: None,
            memory_mcp_args: Vec::new(),
            compact_context: None,
            keep_recent: 0,
            session_id: "cli".into(),
            exclude_stale_status: false,
            max_context_tokens: None,
            auto_reprompt_max: 0,
        }
    }
}

fn parse_args(argv: impl IntoIterator<Item = String>) -> Result<Args> {
    let mut args = Args::default();
    let mut acp_only = false;
    let mut it = argv.into_iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| anyhow!("{flag} needs a value"));
        match flag.as_str() {
            "--repo" => args.repo = value()?,
            "--task" => args.task = value()?,
            "--task-file" => args.task = std::fs::read_to_string(value()?)?,
            "--base-url" => args.base_url = value()?,
            "--model" => args.model = value()?,
            "--budget" => args.budget = value()?.parse()?,
            "--max-tool-calls" => args.max_tool_calls = value()?.parse()?,
            "--arm" => args.arm = value()?,
            "--python" => args.python = value()?,
            "--goblin-cwd" => args.goblin_cwd = value()?,
            "--no-packet" => args.no_packet = true,
            "--max-tokens" => args.max_tokens = Some(value()?.parse()?),
            "--timeout-secs" => args.timeout_secs = value()?.parse()?,
            "--acp" => args.acp = true,
            "--agent-name" => (args.agent_name, acp_only) = (value()?, true),
            "--audit-log" => (args.audit_log, acp_only) = (Some(value()?.into()), true),
            "--history-turns" => (args.history_turns, acp_only) = (value()?.parse()?, true),
            "--recall-bytes" => (args.recall_bytes, acp_only) = (value()?.parse()?, true),
            "--memory-mcp" => args.memory_mcp = true,
            "--memory-store" => args.memory_store = Some(value()?.into()),
            "--memory-budget" => args.memory_budget = value()?.parse()?,
            "--memory-selector" => {
                let s = value()?;
                if compaction::RecallSelector::from_str(&s).is_none() {
                    bail!("--memory-selector must be 'typed' or 'looped', got {s}");
                }
                args.memory_selector = s;
            }
            "--selector-loops" => args.selector_loops = value()?.parse()?,
            "--compact-budget" => args.compact_budget = Some(value()?.parse()?),
            "--memory-mcp-cmd" => args.memory_mcp_cmd = Some(value()?),
            "--memory-mcp-arg" => args.memory_mcp_args.push(value()?),
            "--compact-context" => args.compact_context = Some(value()?.into()),
            "--keep-recent" => args.keep_recent = value()?.parse()?,
            "--session-id" => args.session_id = value()?,
            "--exclude-stale-status" => args.exclude_stale_status = true,
            "--max-context-tokens" => (args.max_context_tokens, acp_only) = (Some(value()?.parse()?), true),
            "--auto-reprompt-max" => (args.auto_reprompt_max, acp_only) = (value()?.parse()?, true),
            other => bail!("unknown flag {other}\n{USAGE}"),
        }
    }

    let modes = usize::from(args.acp) + usize::from(args.memory_mcp) + usize::from(args.compact_context.is_some());
    if modes > 1 {
        bail!("--acp, --memory-mcp, and --compact-context are mutually exclusive");
    }

    if args.memory_mcp {
        if acp_only {
            bail!("--agent-name, --audit-log and --history-turns need --acp");
        }
        if args.memory_store.is_none() {
            bail!("--memory-mcp requires --memory-store PATH");
        }
    } else if args.compact_context.is_some() {
        if acp_only {
            bail!("--agent-name, --audit-log and --history-turns need --acp");
        }
        if !args.memory_enabled() {
            bail!("--compact-context requires --memory-store PATH (or --memory-mcp-cmd)");
        }
    } else if args.acp {
        if !args.task.is_empty() {
            bail!("--acp reads each task from session/prompt; drop --task and --task-file");
        }
    } else if acp_only {
        bail!("--agent-name, --audit-log and --history-turns need --acp");
    } else if args.task.is_empty() || (!args.no_packet && args.repo.is_empty()) {
        bail!("{USAGE}");
    }

    if !args.base_url.ends_with('/') {
        args.base_url.push('/');
    }
    Ok(args)
}

async fn run_compact_context_cli(args: &Args) -> Result<()> {
    let path = args.compact_context.as_ref().ok_or_else(|| anyhow!("missing --compact-context"))?;
    let raw = std::fs::read_to_string(path).with_context(|| format!("reading context file {}", path.display()))?;
    let turns = compaction::parse_transcript_text(&raw)?;
    let split_at = turns.len().saturating_sub(args.keep_recent);
    let to_compact = &turns[..split_at];
    let kept_recent = turns.len() - split_at;

    let started = Instant::now();
    let mut memory = spawn_memory_mcp(args).await?;
    let compaction_receipt = if to_compact.is_empty() {
        json!({
            "session_id": args.session_id,
            "source_turns": 0,
            "stored_items": 0,
            "deduplicated_items": 0,
            "note": "no turns older than --keep-recent",
        })
    } else {
        compact_turns_via_mcp(&mut memory, &args.session_id, &args.repo, to_compact, args.compact_budget).await?
    };

    let query_result = if !args.task.is_empty() {
        let (packet, mut stats) = query_memory_via_mcp(
            &mut memory,
            &args.task,
            Some(&args.session_id),
            args.memory_budget,
            &args.memory_selector,
            args.selector_loops,
            args.exclude_stale_status,
        )
        .await?;
        if let Some(obj) = stats.as_object_mut() {
            obj.insert("packet".to_owned(), Value::String(packet));
        }
        Some(stats)
    } else {
        None
    };

    let receipt = json!({
        "app": "goblin-gdk",
        "mode": "compact-context",
        "session_id": args.session_id,
        "input_turns": turns.len(),
        "compacted_turns": to_compact.len(),
        "kept_recent_turns": kept_recent,
        "compaction_seconds": started.elapsed().as_secs_f64(),
        "compaction": compaction_receipt,
        "query_preview": query_result,
    });
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = parse_args(std::env::args().skip(1))?;
    if args.memory_mcp {
        let store = args.memory_store.ok_or_else(|| anyhow!("--memory-mcp requires --memory-store"))?;
        return compaction::serve_memory_mcp(store).await;
    }
    if args.compact_context.is_some() {
        return run_compact_context_cli(&args).await;
    }
    if args.acp {
        return acp::serve(args).await;
    }

    let started = Instant::now();
    let (packet, packet_stats) = if args.no_packet {
        (String::new(), Value::Null)
    } else {
        let mut goblin = McpClient::spawn(&args.python, &["-m", "MCP.mcp03.goblin_server"], &args.goblin_cwd, "goblin-gdk").await?;
        fetch_packet(&mut goblin, &args, &args.task, &args.repo).await?
    };

    let (compacted_memory, memory_stats) = if args.memory_enabled() {
        let mut memory = spawn_memory_mcp(&args).await?;
        query_memory_via_mcp(
            &mut memory,
            &args.task,
            None,
            args.memory_budget,
            &args.memory_selector,
            args.selector_loops,
            args.exclude_stale_status,
        )
        .await?
    } else {
        (String::new(), Value::Null)
    };
    let retrieval_seconds = started.elapsed().as_secs_f64();

    let inference_started = Instant::now();
    let packet_chars = packet.len();
    let memory_chars = compacted_memory.len();
    let conversation = Conversation::new_unvalidated([Message::user().with_text(args.task.clone())]);
    let (conversation, usage) = infer(&args, conversation, packet, compacted_memory, CancellationToken::new()).await?;
    let answer = conversation.last().map(|m| m.as_concat_text()).unwrap_or_default();
    let (input_tokens, output_tokens) = token_totals(&usage);
    let mut receipt = json!({
        "app": "goblin-gdk", "gdk": "goose-agent 0.1.0-alpha.14", "model": args.model,
        "used_packet": !args.no_packet, "packet_stats": packet_stats, "packet_chars": packet_chars,
        "provider_input_tokens": input_tokens, "provider_output_tokens": output_tokens,
        "inference_calls": usage.len(), "max_tokens": args.max_tokens, "timeout_secs": args.timeout_secs,
        "retrieval_seconds": retrieval_seconds,
        "inference_seconds": inference_started.elapsed().as_secs_f64(), "answer": answer,
    });
    if args.memory_enabled() {
        receipt["memory_stats"] = memory_stats;
        receipt["memory_chars"] = json!(memory_chars);
    }
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(argv: &[&str]) -> Result<Args> {
        parse_args(argv.iter().map(|arg| arg.to_string()))
    }

    #[test]
    fn acp_mode_needs_no_task_and_takes_its_own_flags() {
        let args = parse(&["--acp", "--agent-name", "goblin", "--history-turns", "3", "--audit-log", "audit.jsonl"]).unwrap();
        assert!(args.acp && args.repo.is_empty() && args.task.is_empty());
        assert_eq!((args.agent_name.as_str(), args.history_turns), ("goblin", 3));
        assert_eq!(args.audit_log.as_deref(), Some(std::path::Path::new("audit.jsonl")));
    }

    #[test]
    fn acp_mode_rejects_a_fixed_task() {
        assert!(parse(&["--acp", "--task", "fix it"]).is_err());
    }

    #[test]
    fn acp_flags_without_acp_are_rejected() {
        assert!(parse(&["--task", "fix it", "--repo", ".", "--audit-log", "a.jsonl"]).is_err());
        assert!(parse(&["--task", "fix it", "--repo", ".", "--history-turns", "2"]).is_err());
    }

    #[test]
    fn one_shot_mode_still_needs_a_task_and_a_repo() {
        assert!(parse(&["--repo", "."]).is_err());
        assert!(parse(&["--task", "fix it"]).is_err());
        let args = parse(&["--task", "fix it", "--no-packet", "--base-url", "http://h:1/v1"]).unwrap();
        assert_eq!(args.base_url, "http://h:1/v1/");
    }

    #[test]
    fn memory_mcp_and_compact_context_modes_parse_and_validate() {
        assert!(parse(&["--memory-mcp"]).is_err());
        let server = parse(&["--memory-mcp", "--memory-store", "mem.json"]).unwrap();
        assert!(server.memory_mcp && server.memory_enabled());

        assert!(parse(&["--compact-context", "chat.txt"]).is_err());
        let compact = parse(&[
            "--compact-context", "chat.txt", "--memory-store", "mem.json", "--keep-recent", "2",
            "--compact-budget", "512", "--session-id", "s-demo",
        ])
        .unwrap();
        assert_eq!(compact.keep_recent, 2);
        assert_eq!(compact.compact_budget, Some(512));
        assert_eq!(compact.session_id, "s-demo");

        assert!(parse(&["--acp", "--memory-mcp", "--memory-store", "mem.json"]).is_err());
    }
}
