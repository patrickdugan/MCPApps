//! Titan port: Pocket Goblin as an Agent Client Protocol (ACP) agent.
//!
//! TitanAgent, Blake Hung's agent squad, runs every agent as an ACP command behind OpenAB. OpenAB
//! spawns the command, speaks newline-delimited JSON-RPC 2.0 (ACP protocol version 1) on its stdio,
//! and relays prompts and replies to Discord, Slack or LINE. `goblin-gdk --acp` is that command.
//!
//! - Requests served: `initialize`, `authenticate`, `session/new`, `session/prompt`,
//!   `session/compact`, and `session/close` (alias `session/end`). The `session/cancel` notification
//!   stops a running turn. Any other request gets JSON-RPC error -32601.
//! - Each `session/prompt` runs one GDK turn over the session's conversation: the Data Goblin
//!   compact packet for the session repository (the `session/new` cwd unless `--repo` pins one),
//!   reported as a `search` tool call, optional compacted MCP memory recall when `--memory-store`
//!   (or `--memory-mcp-cmd`) is configured, then inference, reported as one `agent_message_chunk`.
//!   The result carries `stopReason`, provider `usage`, and the turn receipt under
//!   `_meta.pocketGoblin`.
//! - Sessions keep their last `--history-turns` completed turns. When `--memory-store` (or
//!   `--memory-mcp-cmd`) is configured, turns aging out of `--history-turns` are compacted and
//!   sorted into typed MCP memory buckets instead of being silently discarded. `session/compact`
//!   triggers the same MCP compaction on demand. A cancelled turn is dropped.
//! - `--audit-log PATH` appends one JSON line per retrieval, compaction, memory query, and
//!   inference (timestamp, agent, session, op, path or model, status), the shape of a TitanAgent
//!   shared audit log.
//! - Errors carry a stable `data.category`. Stdout carries protocol frames only; child MCP servers'
//!   stderr passes through to ours.

mod recall;

use std::collections::HashMap;
use std::io::Write as _;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use goblin_gdk::compaction::{
    build_recovery_reprompt_text, detect_block_stall, estimate_tokens, is_context_buffer_error, ContextTurn,
};
use goblin_gdk::mcp::McpClient;
use goblin_gdk::workspace::TaskWorkspace;
use goose_provider_types::conversation::message::Message;
use goose_provider_types::conversation::Conversation;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, Mutex as AsyncMutex};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::{
    compact_turns_via_mcp, fetch_packet, fork_derivative_via_mcp, infer, messages_to_context_turn,
    query_memory_via_mcp, spawn_memory_mcp, token_totals, Args,
};

const PROTOCOL_VERSION: u64 = 1;

/// A JSON-RPC error with a stable `data.category` that clients can branch on.
#[derive(Debug)]
struct RpcError {
    code: i64,
    message: String,
    category: &'static str,
}

impl RpcError {
    fn new(code: i64, message: impl Into<String>, category: &'static str) -> Self {
        Self { code, message: message.into(), category }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self::new(-32602, message, "invalid_params")
    }

    fn internal(message: impl Into<String>, category: &'static str) -> Self {
        Self::new(-32603, message, category)
    }
}

struct Session {
    repo: String,
    /// Completed turns, oldest first: `(turn_index, messages)` where messages are the user message
    /// and what the machine appended after it.
    turns: Vec<(u64, Vec<Message>)>,
    prompts: u64,
    completed_turns: u64,
    compactions: u64,
    recall: recall::Recall,
    workspaces: HashMap<String, TaskWorkspace>,
}

/// A finished turn, committed and reported only if it was not cancelled.
struct Turn {
    messages: Vec<Message>,
    answer: String,
    input_tokens: i64,
    output_tokens: i64,
    receipt: Value,
}

struct Agent {
    args: Args,
    out: mpsc::UnboundedSender<Value>,
    /// One Data Goblin server per agent process, shared by its sessions.
    goblin: AsyncMutex<Option<McpClient>>,
    /// One MCP memory-compaction server per agent process, shared by its sessions when enabled.
    memory: AsyncMutex<Option<McpClient>>,
    sessions: Mutex<HashMap<String, Arc<AsyncMutex<Session>>>>,
    cancels: Mutex<HashMap<String, CancellationToken>>,
}

pub(crate) async fn serve(args: Args) -> anyhow::Result<()> {
    let (out, mut frames) = mpsc::unbounded_channel::<Value>();
    let writer = tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some(frame) = frames.recv().await {
            let mut line = frame.to_string().into_bytes();
            line.push(b'\n');
            if stdout.write_all(&line).await.is_err() || stdout.flush().await.is_err() {
                break;
            }
        }
    });
    let agent = Arc::new(Agent::new(args, out));
    let mut prompts = JoinSet::new();
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    while let Some(line) = lines.next_line().await? {
        while prompts.try_join_next().is_some() {}
        if line.trim().is_empty() {
            continue;
        }
        let message: Value = match serde_json::from_str(&line) {
            Ok(message) => message,
            Err(error) => {
                agent.reply(Value::Null, Err(RpcError::new(-32700, format!("parse error: {error}"), "parse_error")));
                continue;
            }
        };
        let params = message.get("params").cloned().unwrap_or(Value::Null);
        match (message.get("method").and_then(Value::as_str), message.get("id").cloned()) {
            (Some("session/prompt"), Some(id)) => {
                let agent = agent.clone();
                prompts.spawn(async move {
                    let result = agent.prompt(&params).await;
                    agent.reply(id, result);
                });
            }
            (Some("session/read_turn"), Some(id)) => {
                let agent = agent.clone();
                prompts.spawn(async move {
                    let result = agent.read_turn(&params).await;
                    agent.reply(id, result);
                });
            }
            (Some("session/compact"), Some(id)) => {
                let agent = agent.clone();
                prompts.spawn(async move {
                    let result = agent.compact_session(&params).await;
                    agent.reply(id, result);
                });
            }
            (Some("session/fork_derivative"), Some(id)) => {
                let agent = agent.clone();
                prompts.spawn(async move {
                    let result = agent.fork_derivative(&params).await;
                    agent.reply(id, result);
                });
            }
            (Some("workspace/init"), Some(id)) => {
                let agent = agent.clone();
                prompts.spawn(async move {
                    let result = agent.workspace_init(&params).await;
                    agent.reply(id, result);
                });
            }
            (Some("workspace/state"), Some(id)) => {
                let agent = agent.clone();
                prompts.spawn(async move {
                    let result = agent.workspace_state(&params).await;
                    agent.reply(id, result);
                });
            }
            (Some("workspace/step"), Some(id)) => {
                let agent = agent.clone();
                prompts.spawn(async move {
                    let result = agent.workspace_step(&params).await;
                    agent.reply(id, result);
                });
            }
            (Some("workspace/worker_return"), Some(id)) => {
                let agent = agent.clone();
                prompts.spawn(async move {
                    let result = agent.workspace_worker_return(&params).await;
                    agent.reply(id, result);
                });
            }
            (Some("workspace/coordinator_submit"), Some(id)) => {
                let agent = agent.clone();
                prompts.spawn(async move {
                    let result = agent.workspace_coordinator_submit(&params).await;
                    agent.reply(id, result);
                });
            }
            (Some("workspace/coordinator_consume"), Some(id)) => {
                let agent = agent.clone();
                prompts.spawn(async move {
                    let result = agent.workspace_coordinator_consume(&params).await;
                    agent.reply(id, result);
                });
            }
            (Some(method), Some(id)) => agent.reply(id, agent.handle(method, &params)),
            (Some("session/cancel"), None) => agent.cancel(&params),
            // Other notifications, and responses: this agent sends no requests of its own.
            _ => {}
        }
    }
    // The client closed our stdin: stop running turns, let them answer, then flush and exit.
    for token in agent.cancels.lock().unwrap().values() {
        token.cancel();
    }
    while prompts.join_next().await.is_some() {}
    drop(agent);
    writer.await?;
    Ok(())
}

impl Agent {
    fn new(args: Args, out: mpsc::UnboundedSender<Value>) -> Self {
        Self {
            args,
            out,
            goblin: AsyncMutex::new(None),
            memory: AsyncMutex::new(None),
            sessions: Mutex::default(),
            cancels: Mutex::default(),
        }
    }

    fn reply(&self, id: Value, result: Result<Value, RpcError>) {
        let frame = match result {
            Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
            Err(error) => json!({"jsonrpc": "2.0", "id": id, "error": {
                "code": error.code, "message": error.message, "data": {"category": error.category}}}),
        };
        let _ = self.out.send(frame);
    }

    fn update(&self, session: &str, update: Value) {
        let _ = self.out.send(json!({"jsonrpc": "2.0", "method": "session/update",
                                     "params": {"sessionId": session, "update": update}}));
    }

    fn handle(&self, method: &str, params: &Value) -> Result<Value, RpcError> {
        match method {
            "initialize" => Ok(json!({
                "protocolVersion": PROTOCOL_VERSION,
                "agentCapabilities": {
                    "loadSession": false,
                    "promptCapabilities": {"image": false, "audio": false, "embeddedContext": true},
                    "mcpCapabilities": {"http": false, "sse": false},
                },
                "authMethods": [],
                "agentInfo": {"name": self.args.agent_name, "title": "Pocket Goblin",
                              "version": env!("CARGO_PKG_VERSION")},
                "_meta": {"pocketGoblin": {
                    "contextCompaction": self.args.memory_enabled(),
                    "turnRecallBytes": self.args.recall_bytes,
                    "bufferRecovery": self.args.memory_enabled() && self.args.max_context_tokens.is_some(),
                    "autoRepromptMax": self.args.auto_reprompt_max,
                    "derivativeFork": self.args.memory_enabled(),
                    "recursiveWorkspace": true,
                    "asyncCoordinatorDefault": false,
                }},
            })),
            "authenticate" => Ok(json!({})),
            "session/new" => self.new_session(params),
            "session/close" | "session/end" => {
                let id = session_id(params)?;
                if let Some(token) = self.cancels.lock().unwrap().get(id) {
                    token.cancel();
                }
                self.sessions.lock().unwrap().remove(id).map(|_| json!({})).ok_or_else(|| unknown_session(id))
            }
            _ => Err(RpcError::new(-32601, format!("method not found: {method}"), "method_not_found")),
        }
    }

    fn new_session(&self, params: &Value) -> Result<Value, RpcError> {
        let cwd = params
            .get("cwd")
            .and_then(Value::as_str)
            .filter(|cwd| Path::new(cwd).is_absolute())
            .ok_or_else(|| RpcError::invalid("session/new needs an absolute cwd"))?;
        let repo = if self.args.repo.is_empty() { cwd } else { self.args.repo.as_str() };
        if !self.args.no_packet && !Path::new(repo).is_dir() {
            return Err(RpcError::invalid(format!("session repository {repo} is not a directory")));
        }
        if params.get("mcpServers").and_then(Value::as_array).is_some_and(|servers| !servers.is_empty()) {
            eprintln!("{}: client MCP servers are not attached; context comes from the Data Goblin server",
                      self.args.agent_name);
        }
        let id = format!("{}-{}", self.args.agent_name, uuid::Uuid::new_v4());
        let session = Session {
            repo: repo.to_owned(), turns: Vec::new(), prompts: 0, completed_turns: 0,
            compactions: 0, recall: recall::Recall::default(), workspaces: HashMap::new(),
        };
        self.sessions.lock().unwrap().insert(id.clone(), Arc::new(AsyncMutex::new(session)));
        Ok(json!({"sessionId": id}))
    }

    fn cancel(&self, params: &Value) {
        if let Ok(id) = session_id(params) {
            if let Some(token) = self.cancels.lock().unwrap().get(id) {
                token.cancel();
            }
        }
    }

    async fn read_turn(&self, params: &Value) -> Result<Value, RpcError> {
        if self.args.recall_bytes == 0 {
            return Err(RpcError::invalid("session/read_turn requires --recall-bytes > 0"));
        }
        let id = session_id(params)?;
        let session = self.sessions.lock().unwrap().get(id).cloned().ok_or_else(|| unknown_session(id))?;
        let session = session.lock().await;
        session.recall.read(params)
    }

    async fn workspace_init(&self, params: &Value) -> Result<Value, RpcError> {
        let id = session_id(params)?;
        let session = self.sessions.lock().unwrap().get(id).cloned().ok_or_else(|| unknown_session(id))?;
        let mut session = session.lock().await;
        let ws = TaskWorkspace::init(params, id)
            .map_err(|e| RpcError::invalid(format!("{e:#}")))?;
        let out = ws.to_json();
        session.workspaces.insert(ws.task_id.clone(), ws);
        self.audit(id, json!({"op": "workspace_init", "task_id": out["task_id"], "status": "ok"}))?;
        Ok(out)
    }

    async fn workspace_state(&self, params: &Value) -> Result<Value, RpcError> {
        let id = session_id(params)?;
        let task_id = params
            .get("taskId")
            .or_else(|| params.get("task_id"))
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid("workspace/state requires taskId"))?;
        let session = self.sessions.lock().unwrap().get(id).cloned().ok_or_else(|| unknown_session(id))?;
        let session = session.lock().await;
        let ws = session
            .workspaces
            .get(task_id)
            .ok_or_else(|| RpcError::new(-32002, format!("workspace not found: {task_id}"), "workspace_not_found"))?;
        Ok(ws.to_json())
    }

    async fn workspace_step(&self, params: &Value) -> Result<Value, RpcError> {
        let id = session_id(params)?;
        let task_id = params
            .get("taskId")
            .or_else(|| params.get("task_id"))
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid("workspace/step requires taskId"))?;
        let session = self.sessions.lock().unwrap().get(id).cloned().ok_or_else(|| unknown_session(id))?;
        let mut session = session.lock().await;
        // If action == reopen_exact_turn, selectively read from host-side Recall buffer BEFORE entering gate.
        let reopened_page = if params.get("action").and_then(Value::as_str) == Some("reopen_exact_turn") {
            if self.args.recall_bytes == 0 {
                None
            } else {
                let page_params = params.get("turnRead").unwrap_or(params);
                session.recall.read(page_params).ok()
            }
        } else {
            None
        };
        let ws = session
            .workspaces
            .get_mut(task_id)
            .ok_or_else(|| RpcError::new(-32002, format!("workspace not found: {task_id}"), "workspace_not_found"))?;
        let receipt = ws.apply_action(id, params, reopened_page);
        let state = ws.to_json();
        self.audit(id, json!({
            "op": "workspace_step",
            "task_id": task_id,
            "action": receipt["proposed_action"],
            "gate_decision": receipt["gate_decision"],
            "reason": receipt["reason"],
            "revision": receipt["revision"],
        }))?;
        Ok(json!({"receipt": receipt, "workspace": state}))
    }

    async fn workspace_worker_return(&self, params: &Value) -> Result<Value, RpcError> {
        let id = session_id(params)?;
        let task_id = params
            .get("taskId")
            .or_else(|| params.get("task_id"))
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid("workspace/worker_return requires taskId"))?;
        let session = self.sessions.lock().unwrap().get(id).cloned().ok_or_else(|| unknown_session(id))?;
        let mut session = session.lock().await;
        let ws = session
            .workspaces
            .get_mut(task_id)
            .ok_or_else(|| RpcError::new(-32002, format!("workspace not found: {task_id}"), "workspace_not_found"))?;
        let receipt = ws.submit_worker_result(id, params);
        let state = ws.to_json();
        self.audit(id, json!({
            "op": "workspace_worker_return",
            "task_id": task_id,
            "worker_id": receipt["worker_id"],
            "gate_decision": receipt["gate_decision"],
            "reason": receipt["reason"],
            "revision": receipt["revision"],
        }))?;
        Ok(json!({"receipt": receipt, "workspace": state}))
    }

    async fn workspace_coordinator_submit(&self, params: &Value) -> Result<Value, RpcError> {
        let id = session_id(params)?;
        let task_id = params
            .get("taskId")
            .or_else(|| params.get("task_id"))
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid("workspace/coordinator_submit requires taskId"))?;
        let session = self.sessions.lock().unwrap().get(id).cloned().ok_or_else(|| unknown_session(id))?;
        let mut session = session.lock().await;
        let ws = session
            .workspaces
            .get_mut(task_id)
            .ok_or_else(|| RpcError::new(-32002, format!("workspace not found: {task_id}"), "workspace_not_found"))?;
        let receipt = ws.start_coordinator_job(id);
        self.audit(id, json!({
            "op": "workspace_coordinator_submit",
            "task_id": task_id,
            "status": receipt["status"],
            "accepted": receipt["accepted"],
            "snapshot_revision": receipt["snapshot_revision"],
        }))?;
        Ok(receipt)
    }

    async fn workspace_coordinator_consume(&self, params: &Value) -> Result<Value, RpcError> {
        let id = session_id(params)?;
        let task_id = params
            .get("taskId")
            .or_else(|| params.get("task_id"))
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid("workspace/coordinator_consume requires taskId"))?;
        let session = self.sessions.lock().unwrap().get(id).cloned().ok_or_else(|| unknown_session(id))?;
        let mut session = session.lock().await;
        let ws = session
            .workspaces
            .get_mut(task_id)
            .ok_or_else(|| RpcError::new(-32002, format!("workspace not found: {task_id}"), "workspace_not_found"))?;
        let receipt = ws.consume_coordinator_packet(id, params);
        self.audit(id, json!({
            "op": "workspace_coordinator_consume",
            "task_id": task_id,
            "status": receipt["status"],
            "accepted": receipt["accepted"],
            "reason": receipt["reason"],
            "fallback_to_cheap": receipt["fallback_to_cheap"],
        }))?;
        Ok(receipt)
    }

    async fn prompt(&self, params: &Value) -> Result<Value, RpcError> {
        let id = session_id(params)?.to_owned();
        let task = prompt_text(params.get("prompt"))
            .ok_or_else(|| RpcError::invalid("session/prompt needs a non-empty text prompt"))?;
        let session = self.sessions.lock().unwrap().get(&id).cloned().ok_or_else(|| unknown_session(&id))?;
        let mut session = session.lock().await;
        let cancel = CancellationToken::new();
        self.cancels.lock().unwrap().insert(id.clone(), cancel.clone());
        let saved_prompt = (self.args.recall_bytes > 0).then(|| task.clone());
        let outcome = self.turn(&id, &mut session, task, &cancel).await;
        // Once the token leaves the map no cancel can land, so the stop reason below is final.
        self.cancels.lock().unwrap().remove(&id);
        if cancel.is_cancelled() {
            return Ok(json!({"stopReason": "cancelled"}));
        }
        let mut turn = outcome?;
        let turn_idx = session.completed_turns + 1;
        session.turns.push((turn_idx, turn.messages));
        let excess = session.turns.len().saturating_sub(self.args.history_turns);
        if excess > 0 {
            if self.args.memory_enabled() {
                match self.compact_prefix(&id, &mut session, excess, self.args.compact_budget).await {
                    Ok(receipt) => turn.receipt["compaction"] = receipt,
                    Err(error) => {
                        // The new turn was never delivered. Keep the previous live prefix for retry.
                        session.turns.pop();
                        return Err(error);
                    }
                }
            } else {
                session.turns.drain(..excess);
            }
        }
        session.completed_turns = turn_idx;
        if let Some(prompt) = saved_prompt {
            turn.receipt["recall"] = session.recall.record(turn_idx, prompt, &turn.answer, self.args.recall_bytes);
        }
        if !turn.answer.is_empty() {
            self.update(&id, json!({"sessionUpdate": "agent_message_chunk",
                                    "content": {"type": "text", "text": turn.answer}}));
        }
        Ok(json!({
            "stopReason": "end_turn",
            "usage": {"inputTokens": turn.input_tokens, "outputTokens": turn.output_tokens,
                      "totalTokens": turn.input_tokens + turn.output_tokens},
            "_meta": {"pocketGoblin": turn.receipt},
        }))
    }

    /// Explicit `session/compact` RPC: compact & sort recent session turns into the MCP memory store.
    async fn compact_session(&self, params: &Value) -> Result<Value, RpcError> {
        let id = session_id(params)?.to_owned();
        if !self.args.memory_enabled() {
            return Err(RpcError::invalid(
                "session/compact requires --memory-store or --memory-mcp-cmd",
            ));
        }
        let session = self.sessions.lock().unwrap().get(&id).cloned().ok_or_else(|| unknown_session(&id))?;
        let mut session = session.lock().await;
        let keep_recent = match params.get("keepRecent") {
            Some(v) => v
                .as_u64()
                .ok_or_else(|| RpcError::invalid("keepRecent must be a non-negative integer"))? as usize,
            None => {
                if session.turns.len() > 2 {
                    2
                } else {
                    0
                }
            }
        };
        let budget = match params.get("budgetTokens") {
            Some(v) => Some(
                v.as_u64()
                    .ok_or_else(|| RpcError::invalid("budgetTokens must be a positive integer"))?,
            ),
            None => self.args.compact_budget,
        };
        let to_evict = session.turns.len().saturating_sub(keep_recent);
        if to_evict == 0 {
            return Ok(json!({
                "compacted": false,
                "compactedTurns": 0,
                "keptTurns": session.turns.len(),
                "compaction": Value::Null,
            }));
        }
        let receipt = self.compact_prefix(&id, &mut session, to_evict, budget).await?;
        Ok(json!({
            "compacted": true,
            "compactedTurns": to_evict,
            "keptTurns": session.turns.len(),
            "compaction": receipt,
        }))
    }

    /// Explicit `session/fork_derivative` RPC: branch an isolated derivative compaction checkpoint
    /// off a specific turn index of the live session under a named scenario.
    async fn fork_derivative(&self, params: &Value) -> Result<Value, RpcError> {
        let id = session_id(params)?.to_owned();
        if !self.args.memory_enabled() {
            return Err(RpcError::invalid(
                "session/fork_derivative requires --memory-store or --memory-mcp-cmd",
            ));
        }
        let session = self.sessions.lock().unwrap().get(&id).cloned().ok_or_else(|| unknown_session(&id))?;
        let session = session.lock().await;
        let checkpoint_turn = params
            .get("checkpointTurn")
            .and_then(Value::as_u64)
            .unwrap_or(session.completed_turns.max(1));
        let scenario = params
            .get("scenario")
            .and_then(Value::as_str)
            .unwrap_or("buffer_overflow_recovery");
        let query = params.get("query").and_then(Value::as_str).unwrap_or("");
        let budget = params
            .get("budgetTokens")
            .and_then(Value::as_u64)
            .unwrap_or(self.args.memory_budget);
        let turns: Vec<ContextTurn> = session
            .turns
            .iter()
            .map(|(turn_index, msgs)| messages_to_context_turn(*turn_index, msgs))
            .collect();
        let mut memory = self.memory.lock().await;
        if memory.is_none() {
            *memory = Some(
                spawn_memory_mcp(&self.args)
                    .await
                    .map_err(|e| RpcError::internal(format!("{e:#}"), "compaction_error"))?,
            );
        }
        let res = fork_derivative_via_mcp(
            memory.as_mut().unwrap(),
            &id,
            &session.repo,
            &turns,
            checkpoint_turn,
            scenario,
            query,
            budget,
        )
        .await
        .map_err(|e| RpcError::internal(format!("derivative fork failed: {e:#}"), "compaction_error"))?;
        self.audit(
            &id,
            json!({
                "op": "fork_derivative",
                "status": "ok",
                "derivative_session_id": res["derivative_session_id"],
                "checkpoint_turn": checkpoint_turn,
                "scenario": scenario,
                "raw_source_tokens": res["raw_source_tokens"],
                "recall_packet_tokens": res["recall_packet_tokens"],
            }),
        )?;
        Ok(res)
    }

    // Keep the live prefix until the memory handoff and local audit both succeed.
    async fn compact_prefix(
        &self,
        id: &str,
        session: &mut Session,
        count: usize,
        budget_tokens: Option<u64>,
    ) -> Result<Value, RpcError> {
        session.compactions += 1;
        let call = format!("{id}-compact-{}", session.compactions);
        let turns: Vec<ContextTurn> = session.turns[..count]
            .iter()
            .map(|(turn_index, msgs)| messages_to_context_turn(*turn_index, msgs))
            .collect();
        self.update(id, json!({
            "sessionUpdate": "tool_call", "toolCallId": call, "kind": "other", "status": "in_progress",
            "title": format!("Compact & sort {} recent turn(s) into MCP", turns.len()),
            "rawInput": {"session_id": id, "source_turns": turns.len(), "budget_tokens": budget_tokens},
        }));
        let handoff = self.compact_via_mcp(id, &session.repo, &turns, budget_tokens).await
            .and_then(|summary| {
                anyhow::ensure!(
                    summary["source_turns"].as_u64() == Some(count as u64)
                        && summary["session_id"] == id
                        && summary["turn_range"] == json!([turns[0].turn_index, turns[count - 1].turn_index]),
                    "memory receipt does not acknowledge the requested session and prefix"
                );
                Ok(summary)
            });
        match handoff {
            Ok(summary) => {
                self.update(id, json!({
                    "sessionUpdate": "tool_call_update", "toolCallId": call, "status": "completed",
                    "content": [{"type": "content", "content": {"type": "text", "text": compaction_summary(&summary)}}],
                    "rawOutput": summary,
                }));
                self.audit(id, json!({
                    "op": "compact",
                    "status": "ok",
                    "source_turns": summary["source_turns"],
                    "source_tokens": summary["source_tokens"],
                    "compacted_tokens": summary["compacted_tokens"],
                    "stored_items": summary["stored_items"],
                    "deduplicated_items": summary["deduplicated_items"],
                    "counts_by_bucket": summary["counts_by_bucket"],
                    "revision": summary["revision"],
                }))?;
                session.turns.drain(..count);
                Ok(summary)
            }
            Err(error) => {
                *self.memory.lock().await = None;
                let message = format!("{error:#}");
                self.update(id, json!({
                    "sessionUpdate": "tool_call_update", "toolCallId": call, "status": "failed",
                    "content": [{"type": "content", "content": {"type": "text", "text": message}}],
                }));
                self.audit(id, json!({"op": "compact", "status": "failed", "error": message}))?;
                Err(RpcError::internal(format!("MCP context compaction failed: {message}"), "compaction_error"))
            }
        }
    }

    async fn turn(&self, id: &str, session: &mut Session, task: String, cancel: &CancellationToken)
        -> Result<Turn, RpcError> {
        let args = &self.args;
        session.prompts += 1;
        let started = Instant::now();
        let (packet, packet_stats) = if args.no_packet {
            (String::new(), Value::Null)
        } else {
            let call = format!("{id}-packet-{}", session.prompts);
            self.update(id, json!({
                "sessionUpdate": "tool_call", "toolCallId": call, "kind": "search", "status": "in_progress",
                "title": format!("Data Goblin packet ({} token budget)", args.budget),
                "rawInput": {"repo_path": session.repo, "budget_tokens": args.budget,
                             "max_tool_calls": args.max_tool_calls, "arm": args.arm},
            }));
            let fetched = tokio::select! {
                fetched = self.retrieve(&task, &session.repo) => fetched,
                _ = cancel.cancelled() => Err(anyhow::anyhow!("cancelled by the client")),
            };
            match fetched {
                Ok((packet, stats)) => {
                    self.update(id, json!({
                        "sessionUpdate": "tool_call_update", "toolCallId": call, "status": "completed",
                        "content": [{"type": "content", "content": {"type": "text", "text": packet_summary(&stats)}}],
                        "rawOutput": stats,
                    }));
                    self.audit(id, json!({"op": "retrieve", "path": session.repo, "status": "ok",
                                          "packet_tokens": stats["packet_tokens"], "tool_calls": stats["tool_calls"],
                                          "router": stats["router"]}))?;
                    (packet, stats)
                }
                Err(error) => {
                    // A cancelled or failed call can leave the server mid-reply; the next turn starts a fresh one.
                    *self.goblin.lock().await = None;
                    let message = format!("{error:#}");
                    self.update(id, json!({
                        "sessionUpdate": "tool_call_update", "toolCallId": call, "status": "failed",
                        "content": [{"type": "content", "content": {"type": "text", "text": message}}],
                    }));
                    let status = if cancel.is_cancelled() { "cancelled" } else { "failed" };
                    self.audit(id, json!({"op": "retrieve", "path": session.repo, "status": status, "error": message}))?;
                    return Err(RpcError::internal(format!("Data Goblin retrieval failed: {message}"), "retrieval_error"));
                }
            }
        };

        let (compacted_memory, memory_stats) = if args.memory_enabled() {
            let fetched = tokio::select! {
                fetched = self.query_memory(&task, Some(id)) => fetched,
                _ = cancel.cancelled() => Err(anyhow::anyhow!("cancelled by the client")),
            };
            match fetched {
                Ok((mem_packet, stats)) => {
                    if stats["items_returned"].as_u64().unwrap_or(0) > 0 {
                        self.audit(id, json!({
                            "op": "memory_query",
                            "status": "ok",
                            "selector": stats["selector"],
                            "selector_loops": stats["selector_loops"],
                            "selector_ms": stats["selector_ms"],
                            "suppressed_count": stats["suppressed_count"],
                            "bridged_count": stats["bridged_count"],
                            "items_returned": stats["items_returned"],
                            "packet_tokens": stats["packet_tokens"],
                            "revision": stats["revision"],
                        }))?;
                    }
                    (mem_packet, stats)
                }
                Err(error) => {
                    *self.memory.lock().await = None;
                    let message = format!("{error:#}");
                    let status = if cancel.is_cancelled() { "cancelled" } else { "failed" };
                    self.audit(id, json!({"op": "memory_query", "status": status, "error": message}))?;
                    return Err(RpcError::internal(format!("MCP memory query failed: {message}"), "compaction_error"));
                }
            }
        } else {
            (String::new(), Value::Null)
        };
        let retrieval_seconds = started.elapsed().as_secs_f64();

        // Proactive context-buffer guard: if opt-in --max-context-tokens is exceeded by accumulated
        // live turns, compact oldest turns into MCP BEFORE calling inference to avoid buffer overflow.
        let mut buffer_recovered = false;
        let mut proactive_compacted_turns = 0usize;
        if let Some(max_ctx) = args.max_context_tokens {
            if args.memory_enabled() && !session.turns.is_empty() {
                let est_live: u64 = session
                    .turns
                    .iter()
                    .flat_map(|(_, msgs)| msgs.iter())
                    .map(|m| estimate_tokens(&m.as_concat_text()))
                    .sum::<u64>()
                    + estimate_tokens(&task)
                    + estimate_tokens(&packet)
                    + estimate_tokens(&compacted_memory);
                if est_live > max_ctx {
                    let evict_n = session.turns.len().saturating_sub(1).max(1);
                    self.compact_prefix(id, session, evict_n, self.args.compact_budget).await?;
                    proactive_compacted_turns = evict_n;
                    buffer_recovered = true;
                }
            }
        }

        let mut active_memory = compacted_memory;
        let mut active_memory_stats = memory_stats;
        if buffer_recovered && args.memory_enabled() {
            if let Ok((refreshed_pkt, refreshed_stats)) = self.query_memory(&task, Some(id)).await {
                active_memory = refreshed_pkt;
                active_memory_stats = refreshed_stats;
            }
        }

        let mut messages: Vec<Message> = session.turns.iter().flat_map(|(_, msgs)| msgs.iter().cloned()).collect();
        let mut prior = messages.len();
        messages.push(Message::user().with_text(task.clone()));
        let packet_chars = packet.len();
        let mut memory_chars = active_memory.len();
        let inference_started = Instant::now();
        let (mut conversation, mut usage) = match infer(
            args,
            Conversation::new_unvalidated(messages),
            packet.clone(),
            active_memory.clone(),
            cancel.clone(),
        )
        .await
        {
            Ok(done) => done,
            Err(error) => {
                let message = format!("{error:#}");
                // Reactive context-buffer overflow recovery: if the provider rejected the prompt for
                // context length/buffer overflow and MCP memory is enabled, emergency-compact all live
                // turns, re-query active non-stale memory, and retry inference ONCE cleanly!
                if args.memory_enabled() && is_context_buffer_error(&message) {
                    let count = session.turns.len();
                    if count > 0 {
                        self.compact_prefix(id, session, count, Some(args.memory_budget)).await?;
                    }
                    let (rec_pkt, rec_stats) = self
                        .query_memory(&task, Some(id))
                        .await
                        .unwrap_or_else(|_| (String::new(), Value::Null));
                    active_memory = rec_pkt;
                    active_memory_stats = rec_stats;
                    memory_chars = active_memory.len();
                    buffer_recovered = true;
                    prior = 0;
                    let retry_conv = Conversation::new_unvalidated(vec![Message::user().with_text(task.clone())]);
                    self.audit(
                        id,
                        json!({"op": "buffer_recovery", "status": "retrying", "trigger_error": message}),
                    )?;
                    match infer(args, retry_conv, packet.clone(), active_memory.clone(), cancel.clone()).await {
                        Ok(done) => done,
                        Err(retry_err) => {
                            let rmsg = format!("{retry_err:#}");
                            self.audit(id, json!({"op": "infer", "model": args.model, "status": "failed", "error": rmsg}))?;
                            return Err(RpcError::internal(format!("inference failed after buffer recovery: {rmsg}"), "provider_error"));
                        }
                    }
                } else {
                    self.audit(id, json!({"op": "infer", "model": args.model, "status": "failed", "error": message}))?;
                    return Err(RpcError::internal(format!("inference failed: {message}"), "provider_error"));
                }
            }
        };

        let mut messages: Vec<Message> = conversation.iter().skip(prior).cloned().collect();
        let mut answer = messages
            .iter()
            .skip(1)
            .map(Message::as_concat_text)
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");

        // Silent-overflow recovery: goose-agent can swallow a 400 context_length_exceeded into an
        // Ok() turn with `usage.is_empty()` and empty `answer`. Detect that and emergency-compact + retry ONCE!
        if args.memory_enabled()
            && !buffer_recovered
            && !cancel.is_cancelled()
            && (usage.is_empty() || answer.trim().is_empty())
        {
            let count = session.turns.len();
            if count > 0 {
                self.compact_prefix(id, session, count, Some(args.memory_budget)).await?;
            }
            let (rec_pkt, rec_stats) = self
                .query_memory(&task, Some(id))
                .await
                .unwrap_or_else(|_| (String::new(), Value::Null));
            active_memory = rec_pkt;
            active_memory_stats = rec_stats;
            memory_chars = active_memory.len();
            buffer_recovered = true;
            prior = 0;
            self.audit(
                id,
                json!({"op": "buffer_recovery", "status": "retrying", "trigger_error": "zero_usage_or_empty_turn"}),
            )?;
            let retry_conv = Conversation::new_unvalidated(vec![Message::user().with_text(task.clone())]);
            if let Ok((new_conv, extra_usage)) =
                infer(args, retry_conv, packet.clone(), active_memory.clone(), cancel.clone()).await
            {
                usage.extend(extra_usage);
                conversation = new_conv;
                messages = conversation.iter().cloned().collect();
                answer = messages
                    .iter()
                    .skip(1)
                    .map(Message::as_concat_text)
                    .filter(|text| !text.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n\n");
            }
        }

        // Opt-in block-stall detection & context-managed recovery reprompting (--auto-reprompt-max > 0)
        let mut reprompt_attempts = 0usize;
        let mut last_stall_diagnosis = Value::Null;
        if args.auto_reprompt_max > 0 && !cancel.is_cancelled() {
            let has_open_tasks = active_memory_stats
                .get("counts_by_bucket")
                .and_then(|b| b.get("tasks"))
                .and_then(Value::as_u64)
                .unwrap_or(0)
                > 0
                || task.to_ascii_lowercase().contains("todo")
                || task.to_ascii_lowercase().contains("goal");
            while reprompt_attempts < args.auto_reprompt_max {
                let recent_ctx: Vec<ContextTurn> = session
                    .turns
                    .iter()
                    .map(|(tidx, m)| messages_to_context_turn(*tidx, m))
                    .collect();
                let diag = detect_block_stall(&answer, &recent_ctx, has_open_tasks);
                last_stall_diagnosis = diag.to_json();
                if !diag.stalled {
                    break;
                }
                reprompt_attempts += 1;
                let reprompt_text = build_recovery_reprompt_text(
                    &task,
                    &active_memory,
                    &diag,
                    args.memory_budget.max(256),
                );
                self.audit(
                    id,
                    json!({
                        "op": "recovery_reprompt",
                        "attempt": reprompt_attempts,
                        "stall_kind": diag.kind.as_str(),
                        "status": "dispatched",
                    }),
                )?;
                let reprompt_conv = Conversation::new_unvalidated(vec![Message::user().with_text(reprompt_text)]);
                match infer(args, reprompt_conv, packet.clone(), active_memory.clone(), cancel.clone()).await {
                    Ok((new_conv, extra_usage)) => {
                        usage.extend(extra_usage);
                        conversation = new_conv;
                        messages = conversation.iter().cloned().collect();
                        answer = messages
                            .iter()
                            .skip(1)
                            .map(Message::as_concat_text)
                            .filter(|text| !text.is_empty())
                            .collect::<Vec<_>>()
                            .join("\n\n");
                    }
                    Err(_) => break,
                }
            }
        }

        let (input_tokens, output_tokens) = token_totals(&usage);
        let status = if cancel.is_cancelled() { "cancelled" } else { "ok" };
        self.audit(id, json!({"op": "infer", "model": args.model, "status": status,
                              "input_tokens": input_tokens, "output_tokens": output_tokens,
                              "buffer_recovered": buffer_recovered, "reprompt_attempts": reprompt_attempts}))?;
        let mut receipt = json!({
            "app": "goblin-gdk", "gdk": "goose-agent 0.1.0-alpha.14", "model": args.model,
            "used_packet": !args.no_packet, "packet_stats": packet_stats, "packet_chars": packet_chars,
            "history_messages": prior, "provider_input_tokens": input_tokens,
            "provider_output_tokens": output_tokens, "inference_calls": usage.len(),
            "retrieval_seconds": retrieval_seconds,
            "inference_seconds": inference_started.elapsed().as_secs_f64(),
            "buffer_recovered": buffer_recovered,
            "proactive_compacted_turns": proactive_compacted_turns,
            "reprompt_attempts": reprompt_attempts,
            "stall_diagnosis": last_stall_diagnosis,
        });
        if args.memory_enabled() {
            receipt["memory_stats"] = active_memory_stats;
            receipt["memory_chars"] = json!(memory_chars);
        }
        Ok(Turn { messages, answer, input_tokens, output_tokens, receipt })
    }

    async fn retrieve(&self, task: &str, repo: &str) -> anyhow::Result<(String, Value)> {
        let mut goblin = self.goblin.lock().await;
        if goblin.is_none() {
            let server = McpClient::spawn(
                &self.args.python,
                &["-m", "MCP.mcp03.goblin_server"],
                &self.args.goblin_cwd,
                "goblin-gdk",
            );
            *goblin = Some(server.await?);
        }
        fetch_packet(goblin.as_mut().unwrap(), &self.args, task, repo).await
    }

    async fn compact_via_mcp(
        &self,
        session_id: &str,
        repo: &str,
        turns: &[ContextTurn],
        budget_tokens: Option<u64>,
    ) -> anyhow::Result<Value> {
        let mut memory = self.memory.lock().await;
        if memory.is_none() {
            *memory = Some(spawn_memory_mcp(&self.args).await?);
        }
        compact_turns_via_mcp(memory.as_mut().unwrap(), session_id, repo, turns, budget_tokens).await
    }

    async fn query_memory(&self, query: &str, session_id: Option<&str>) -> anyhow::Result<(String, Value)> {
        let mut memory = self.memory.lock().await;
        if memory.is_none() {
            *memory = Some(spawn_memory_mcp(&self.args).await?);
        }
        query_memory_via_mcp(
            memory.as_mut().unwrap(),
            query,
            session_id,
            self.args.memory_budget,
            &self.args.memory_selector,
            self.args.selector_loops,
            self.args.exclude_stale_status,
        )
        .await
    }

    fn audit(&self, session: &str, entry: Value) -> Result<(), RpcError> {
        let Some(path) = &self.args.audit_log else {
            return Ok(());
        };
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |elapsed| elapsed.as_secs_f64());
        let mut line = json!({"ts": ts, "agent": self.args.agent_name, "session": session});
        if let (Some(line), Value::Object(entry)) = (line.as_object_mut(), entry) {
            line.extend(entry);
        }
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut file| file.write_all(format!("{line}\n").as_bytes()))
            .map_err(|error| RpcError::internal(format!("audit log {}: {error}", path.display()), "audit_log_error"))
    }
}

fn session_id(params: &Value) -> Result<&str, RpcError> {
    params.get("sessionId").and_then(Value::as_str).ok_or_else(|| RpcError::invalid("missing sessionId"))
}

fn unknown_session(id: &str) -> RpcError {
    RpcError::new(-32602, format!("unknown session {id}"), "session_not_found")
}

/// The task text of an ACP prompt: text blocks, embedded text resources (preceded by their URI)
/// and resource links, in order. `None` when nothing textual remains.
fn prompt_text(prompt: Option<&Value>) -> Option<String> {
    let parts: Vec<String> = prompt?
        .as_array()?
        .iter()
        .filter_map(|block| match block.get("type")?.as_str()? {
            "text" => block.get("text")?.as_str().map(str::to_owned),
            "resource" => {
                let resource = block.get("resource")?;
                let text = resource.get("text")?.as_str()?;
                Some(match resource.get("uri").and_then(Value::as_str) {
                    Some(uri) => format!("{uri}\n{text}"),
                    None => text.to_owned(),
                })
            }
            "resource_link" => {
                let uri = block.get("uri")?.as_str()?;
                Some(format!("[{}]({uri})", block.get("name").and_then(Value::as_str).unwrap_or(uri)))
            }
            _ => None,
        })
        .collect();
    let text = parts.join("\n\n");
    (!text.trim().is_empty()).then_some(text)
}

fn packet_summary(stats: &Value) -> String {
    format!(
        "{} packet tokens from {} tool calls; the {} router read {} tokens locally",
        stats["packet_tokens"],
        stats["tool_calls"],
        stats["router"].as_str().unwrap_or("goblin"),
        stats["local_result_tokens"],
    )
}

fn compaction_summary(stats: &Value) -> String {
    format!(
        "compacted {} turn(s) ({} -> {} tokens): stored {} new, {} deduplicated (rev {})",
        stats["source_turns"],
        stats["source_tokens"],
        stats["compacted_tokens"],
        stats["stored_items"],
        stats["deduplicated_items"],
        stats["revision"],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agent(args: Args) -> (Agent, mpsc::UnboundedReceiver<Value>) {
        let (out, frames) = mpsc::unbounded_channel();
        (Agent::new(args, out), frames)
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("pocket-goblin-{name}-{}", uuid::Uuid::new_v4()))
    }

    #[test]
    fn prompt_text_keeps_text_resources_and_links_in_order() {
        let prompt = json!([
            {"type": "text", "text": "Why does refine drop unknowns?"},
            {"type": "image", "data": "AAAA", "mimeType": "image/png"},
            {"type": "resource", "resource": {"uri": "file:///repo/env.py", "text": "def refine(): ..."}},
            {"type": "resource_link", "uri": "file:///repo/world.py", "name": "world.py"},
        ]);
        assert_eq!(
            prompt_text(Some(&prompt)).unwrap(),
            "Why does refine drop unknowns?\n\nfile:///repo/env.py\ndef refine(): ...\n\n[world.py](file:///repo/world.py)"
        );
    }

    #[test]
    fn prompt_text_rejects_blank_media_only_and_malformed_prompts() {
        assert_eq!(prompt_text(Some(&json!([{"type": "text", "text": "  \n"}]))), None);
        assert_eq!(prompt_text(Some(&json!([{"type": "image", "data": "AAAA"}]))), None);
        assert_eq!(prompt_text(Some(&json!("not a block list"))), None);
        assert_eq!(prompt_text(None), None);
    }

    #[test]
    fn initialize_advertises_protocol_one_without_session_loading() {
        let (agent, _frames) = agent(Args { agent_name: "goblin".into(), ..Args::default() });
        let result = agent.handle("initialize", &json!({"protocolVersion": 1, "clientCapabilities": {}})).unwrap();
        assert_eq!(result["protocolVersion"], 1);
        assert_eq!(result["agentCapabilities"]["loadSession"], false);
        assert_eq!(result["agentInfo"]["name"], "goblin");
        assert_eq!(result["authMethods"], json!([]));
    }

    #[test]
    fn session_new_needs_an_absolute_existing_directory() {
        let (agent, _frames) = agent(Args::default());
        let relative = agent.handle("session/new", &json!({"cwd": "relative/dir", "mcpServers": []}));
        assert_eq!(relative.unwrap_err().category, "invalid_params");
        let missing = temp_path("missing");
        let missing = agent.handle("session/new", &json!({"cwd": missing.to_str().unwrap(), "mcpServers": []}));
        assert_eq!(missing.unwrap_err().code, -32602);
        let cwd = std::env::temp_dir();
        let created = agent.handle("session/new", &json!({"cwd": cwd.to_str().unwrap(), "mcpServers": []})).unwrap();
        let id = created["sessionId"].as_str().unwrap();
        assert!(id.starts_with("pocket-goblin-"));
        assert_eq!(agent.sessions.lock().unwrap()[id].try_lock().unwrap().repo, cwd.to_str().unwrap());
    }

    #[test]
    fn pinned_repo_overrides_the_session_cwd() {
        let repo = std::env::temp_dir();
        let (agent, _frames) = agent(Args { repo: repo.to_str().unwrap().into(), ..Args::default() });
        let cwd = temp_path("unused-cwd");
        let created = agent.handle("session/new", &json!({"cwd": cwd.to_str().unwrap()})).unwrap();
        let sessions = agent.sessions.lock().unwrap();
        let session = sessions[created["sessionId"].as_str().unwrap()].try_lock().unwrap();
        assert_eq!(session.repo, repo.to_str().unwrap());
    }

    #[test]
    fn unsupported_methods_and_unknown_sessions_are_typed_errors() {
        let (agent, _frames) = agent(Args::default());
        let load = agent.handle("session/load", &json!({"sessionId": "x", "cwd": "/", "mcpServers": []}));
        assert_eq!(load.unwrap_err().code, -32601);
        let close = agent.handle("session/close", &json!({"sessionId": "nope"}));
        assert_eq!(close.unwrap_err().category, "session_not_found");
    }

    #[tokio::test]
    async fn prompt_errors_before_any_update_for_bad_requests() {
        let (agent, mut frames) = agent(Args::default());
        let unknown = agent.prompt(&json!({"sessionId": "nope", "prompt": [{"type": "text", "text": "hi"}]})).await;
        assert_eq!(unknown.unwrap_err().category, "session_not_found");
        let blank = agent.prompt(&json!({"sessionId": "nope", "prompt": []})).await;
        assert_eq!(blank.unwrap_err().category, "invalid_params");
        assert!(frames.try_recv().is_err());
    }

    #[tokio::test]
    async fn turn_recall_requires_explicit_retention() {
        let (agent, _) = agent(Args::default());
        assert_eq!(agent.handle("initialize", &json!({})).unwrap()["_meta"]["pocketGoblin"]["turnRecallBytes"], 0);
        let err = agent.read_turn(&json!({"sessionId": "x", "turnIndex": 1, "field": "prompt"})).await.unwrap_err();
        assert_eq!(err.category, "invalid_params");
    }

    #[tokio::test]
    async fn compact_session_requires_memory_store_when_unconfigured() {
        let (agent, _frames) = agent(Args::default());
        let res = agent.compact_session(&json!({"sessionId": "s1"})).await;
        assert_eq!(res.unwrap_err().category, "invalid_params");
    }

    #[test]
    fn audit_lines_carry_agent_session_and_operation() {
        let path = temp_path("audit.jsonl");
        let (agent, _frames) = agent(Args { agent_name: "goblin".into(), audit_log: Some(path.clone()), ..Args::default() });
        agent.audit("s-1", json!({"op": "retrieve", "path": "/repo", "status": "ok"})).unwrap();
        agent.audit("s-1", json!({"op": "infer", "model": "m", "status": "ok"})).unwrap();
        let lines: Vec<Value> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(lines.len(), 2);
        assert_eq!((lines[0]["agent"].as_str(), lines[0]["session"].as_str()), (Some("goblin"), Some("s-1")));
        assert_eq!((lines[0]["op"].as_str(), lines[1]["op"].as_str()), (Some("retrieve"), Some("infer")));
        assert!(lines[1]["ts"].as_f64().unwrap() > 0.0);
    }
}
