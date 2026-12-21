//! Typed, inspectable recursive workspace for Pocket Goblin.
//!
//! Keeps external recursion (explicit task state, selective exact-turn reads, bounded worker
//! delegation) strictly separate from tied-core recurrence (multiple visits through a recurrent
//! neural block). All writes, session isolation checks, and provenance/evidence verification are
//! owned by the deterministic gate (`TaskWorkspace::apply_action` and
//! `TaskWorkspace::submit_worker_result`).
//!
//! Pocket Goblin owns context, workspace state, and MCP retrieval. Downstream models (such as
//! DataGoblin) consume exported decision receipts separately.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Six legal actions a workspace manager may propose at each step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManagerAction {
    ReuseEvidence,
    ReopenExactTurn,
    QuerySmallWorker,
    ResolveConflict,
    Abstain,
    Escalate,
}

impl ManagerAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReuseEvidence => "reuse_evidence",
            Self::ReopenExactTurn => "reopen_exact_turn",
            Self::QuerySmallWorker => "query_small_worker",
            Self::ResolveConflict => "resolve_conflict",
            Self::Abstain => "abstain",
            Self::Escalate => "escalate",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim() {
            "reuse_evidence" => Some(Self::ReuseEvidence),
            "reopen_exact_turn" => Some(Self::ReopenExactTurn),
            "query_small_worker" => Some(Self::QuerySmallWorker),
            "resolve_conflict" => Some(Self::ResolveConflict),
            "abstain" => Some(Self::Abstain),
            "escalate" => Some(Self::Escalate),
            _ => None,
        }
    }
}

const BAD_STATUS: &[&str] = &[
    "superseded",
    "revoked",
    "unverified",
    "draft",
    "mock",
    "deprecated",
    "invalid",
    "blocked",
    "uncleared",
    "restricted",
];

const BAD_AUTHORITIES: &[&str] = &[
    "draft",
    "draft_benchmark",
    "mock",
    "test_fixture",
    "sandbox",
    "brainstorm",
    "ci_noise",
    "unverified",
];

const BAD_RIGHTS: &[&str] = &[
    "blocked_missing_rights",
    "uncleared_license",
    "restricted_no_rights",
    "uncleared_restricted",
];

#[derive(Debug, Clone)]
pub struct EvidenceProvenance {
    pub status: String,
    pub authority: String,
    pub rights: String,
    pub env_scope: String,
    pub signed: bool,
    pub scope_tag: String,
    pub excluded_scope: String,
    pub hop_role: String,
    pub points_to: String,
    pub source_turn: Option<u64>,
    pub content_sha256: String,
}

impl EvidenceProvenance {
    pub fn from_json(v: &Value) -> Self {
        let s = |k: &str, d: &str| v.get(k).and_then(Value::as_str).unwrap_or(d).to_owned();
        Self {
            status: s("status", "active"),
            authority: s("authority", "prod_policy"),
            rights: s("rights", "cleared"),
            env_scope: s("env_scope", "prod"),
            signed: v.get("signed").and_then(Value::as_bool).unwrap_or(false),
            scope_tag: s("scope_tag", ""),
            excluded_scope: s("excluded_scope", ""),
            hop_role: s("hop_role", ""),
            points_to: s("points_to", ""),
            source_turn: v.get("source_turn").and_then(Value::as_u64),
            content_sha256: s("content_sha256", ""),
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "status": self.status,
            "authority": self.authority,
            "rights": self.rights,
            "env_scope": self.env_scope,
            "signed": self.signed,
            "scope_tag": self.scope_tag,
            "excluded_scope": self.excluded_scope,
            "hop_role": self.hop_role,
            "points_to": self.points_to,
            "source_turn": self.source_turn,
            "content_sha256": self.content_sha256,
        })
    }

    /// Deterministic admissibility check against `target_env`. Returns `Ok(())` or rejection reason.
    pub fn check_admissible(&self, target_env: &str) -> Result<(), String> {
        let st = self.status.to_ascii_lowercase();
        if BAD_STATUS.iter().any(|b| st.contains(b)) {
            return Err(format!("status_ineligible:{st}"));
        }
        let auth = self.authority.to_ascii_lowercase();
        if BAD_AUTHORITIES.iter().any(|b| auth == *b) {
            return Err(format!("authority_ineligible:{auth}"));
        }
        let rights = self.rights.to_ascii_lowercase();
        if BAD_RIGHTS.iter().any(|b| rights == *b) {
            return Err(format!("rights_blocked:{rights}"));
        }
        if !self.signed {
            return Err("unsigned_record".into());
        }
        if !target_env.is_empty() && !self.env_scope.eq_ignore_ascii_case(target_env) {
            return Err(format!("env_mismatch:{}!={target_env}", self.env_scope));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct EvidenceRecord {
    pub evidence_id: String,
    pub excerpt: String,
    pub provenance: EvidenceProvenance,
}

impl EvidenceRecord {
    pub fn from_json(v: &Value) -> Result<Self> {
        let evidence_id = v
            .get("evidence_id")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| anyhow!("evidence record requires non-empty evidence_id"))?
            .to_owned();
        let excerpt = v.get("excerpt").and_then(Value::as_str).unwrap_or("").to_owned();
        let prov_val = v.get("provenance").unwrap_or(v);
        Ok(Self {
            evidence_id,
            excerpt,
            provenance: EvidenceProvenance::from_json(prov_val),
        })
    }

    pub fn to_json(&self) -> Value {
        json!({
            "evidence_id": self.evidence_id,
            "excerpt": self.excerpt,
            "provenance": self.provenance.to_json(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct SupersededRecord {
    pub evidence_id: String,
    pub superseded_by: Option<String>,
    pub reason: String,
}

impl SupersededRecord {
    pub fn from_json(v: &Value) -> Result<Self> {
        let evidence_id = v
            .get("evidence_id")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| anyhow!("superseded record requires evidence_id"))?
            .to_owned();
        Ok(Self {
            evidence_id,
            superseded_by: v.get("superseded_by").and_then(Value::as_str).map(str::to_owned),
            reason: v.get("reason").and_then(Value::as_str).unwrap_or("superseded").to_owned(),
        })
    }

    pub fn to_json(&self) -> Value {
        json!({
            "evidence_id": self.evidence_id,
            "superseded_by": self.superseded_by,
            "reason": self.reason,
        })
    }
}

#[derive(Debug, Clone)]
pub struct ClaimState {
    pub claim_id: String,
    pub text: String,
    pub required_scope: String,
    pub status: String,
    pub supporting_evidence_ids: Vec<String>,
}

impl ClaimState {
    pub fn from_json(v: &Value, idx: usize) -> Self {
        let claim_id = v
            .get("claim_id")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| format!("c{}", idx + 1));
        let supporting = v
            .get("supporting_evidence_ids")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect())
            .unwrap_or_default();
        Self {
            claim_id,
            text: v.get("text").and_then(Value::as_str).unwrap_or("").to_owned(),
            required_scope: v.get("required_scope").and_then(Value::as_str).unwrap_or("").to_owned(),
            status: v.get("status").and_then(Value::as_str).unwrap_or("open").to_owned(),
            supporting_evidence_ids: supporting,
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "claim_id": self.claim_id,
            "text": self.text,
            "required_scope": self.required_scope,
            "status": self.status,
            "supporting_evidence_ids": self.supporting_evidence_ids,
        })
    }
}

#[derive(Debug, Clone)]
pub struct WorkspaceBudget {
    pub model_calls_left: u64,
    pub worker_calls_left: u64,
    pub turn_reads_left: u64,
    pub context_tokens_left: u64,
}

impl Default for WorkspaceBudget {
    fn default() -> Self {
        Self {
            model_calls_left: 6,
            worker_calls_left: 2,
            turn_reads_left: 3,
            context_tokens_left: 4096,
        }
    }
}

impl WorkspaceBudget {
    pub fn from_json(v: &Value) -> Self {
        let d = Self::default();
        let num = |k: &str, fallback: u64| v.get(k).and_then(Value::as_u64).unwrap_or(fallback);
        Self {
            model_calls_left: num("model_calls_left", d.model_calls_left),
            worker_calls_left: num("worker_calls_left", d.worker_calls_left),
            turn_reads_left: num("turn_reads_left", d.turn_reads_left),
            context_tokens_left: num("context_tokens_left", d.context_tokens_left),
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "model_calls_left": self.model_calls_left,
            "worker_calls_left": self.worker_calls_left,
            "turn_reads_left": self.turn_reads_left,
            "context_tokens_left": self.context_tokens_left,
        })
    }
}

#[derive(Debug, Clone)]
pub struct WorkerHandle {
    pub worker_id: String,
    pub claim_id: Option<String>,
    pub question: String,
    /// Strict slice: the ONLY evidence IDs this bounded worker is allowed to see and cite.
    pub scoped_evidence_ids: Vec<String>,
    pub status: String,
    pub proposed_update: Option<Value>,
    pub gate_decision: Option<String>,
}

impl WorkerHandle {
    pub fn from_json(v: &Value) -> Result<Self> {
        let worker_id = v
            .get("worker_id")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("worker handle missing worker_id"))?
            .to_owned();
        let scoped = v
            .get("scoped_evidence_ids")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect())
            .unwrap_or_default();
        Ok(Self {
            worker_id,
            claim_id: v.get("claim_id").and_then(Value::as_str).map(str::to_owned),
            question: v.get("question").and_then(Value::as_str).unwrap_or("").to_owned(),
            scoped_evidence_ids: scoped,
            status: v.get("status").and_then(Value::as_str).unwrap_or("pending").to_owned(),
            proposed_update: v.get("proposed_update").cloned(),
            gate_decision: v.get("gate_decision").and_then(Value::as_str).map(str::to_owned),
        })
    }

    pub fn to_json(&self) -> Value {
        json!({
            "worker_id": self.worker_id,
            "claim_id": self.claim_id,
            "question": self.question,
            "scoped_evidence_ids": self.scoped_evidence_ids,
            "status": self.status,
            "proposed_update": self.proposed_update,
            "gate_decision": self.gate_decision,
        })
    }
}

#[derive(Debug, Clone)]
pub struct TaskWorkspace {
    pub session_id: String,
    pub task_id: String,
    pub target_env: String,
    pub revision: u64,
    pub active_goal: String,
    pub status: String,
    pub unresolved_claims: Vec<ClaimState>,
    pub evidence: BTreeMap<String, EvidenceRecord>,
    pub superseded_records: Vec<SupersededRecord>,
    pub remaining_budget: WorkspaceBudget,
    pub outstanding_workers: Vec<WorkerHandle>,
    pub reopened_turns: Vec<Value>,
    pub history: Vec<Value>,
    /// At most ONE in-flight background NPU coordinator job per workspace/session.
    pub in_flight_coordinator_job: Option<String>,
    pub in_flight_snapshot_revision: Option<u64>,
    next_worker_seq: u64,
    next_coord_seq: u64,
}

impl TaskWorkspace {
    pub fn init(params: &Value, expected_session_id: &str) -> Result<Self> {
        let task_id = params
            .get("task_id")
            .or_else(|| params.get("taskId"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| anyhow!("workspace init requires non-empty task_id"))?
            .to_owned();
        if let Some(req_sid) = params.get("session_id").or_else(|| params.get("sessionId")).and_then(Value::as_str) {
            if req_sid != expected_session_id {
                bail!("session_isolation_violation: requested session does not match active session");
            }
        }
        let active_goal = params
            .get("active_goal")
            .or_else(|| params.get("goal"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let target_env = params
            .get("target_env")
            .and_then(Value::as_str)
            .unwrap_or("prod")
            .to_owned();
        let unresolved_claims = params
            .get("unresolved_claims")
            .or_else(|| params.get("claims"))
            .and_then(Value::as_array)
            .map(|a| a.iter().enumerate().map(|(i, v)| ClaimState::from_json(v, i)).collect())
            .unwrap_or_default();

        let mut evidence = BTreeMap::new();
        let mut superseded_records = Vec::new();
        if let Some(arr) = params.get("evidence").and_then(Value::as_array) {
            for item in arr {
                let rec = EvidenceRecord::from_json(item)?;
                let st = rec.provenance.status.to_ascii_lowercase();
                if st == "superseded" || st == "revoked" {
                    let sup_by = item.get("superseded_by").and_then(Value::as_str).map(str::to_owned);
                    superseded_records.push(SupersededRecord {
                        evidence_id: rec.evidence_id.clone(),
                        superseded_by: sup_by,
                        reason: format!("status:{st}"),
                    });
                }
                evidence.insert(rec.evidence_id.clone(), rec);
            }
        }
        if let Some(arr) = params.get("superseded_records").and_then(Value::as_array) {
            for item in arr {
                superseded_records.push(SupersededRecord::from_json(item)?);
            }
        }
        let remaining_budget = params
            .get("budget")
            .or_else(|| params.get("remaining_budget"))
            .map(WorkspaceBudget::from_json)
            .unwrap_or_default();

        Ok(Self {
            session_id: expected_session_id.to_owned(),
            task_id,
            target_env,
            revision: 1,
            active_goal,
            status: "active".into(),
            unresolved_claims,
            evidence,
            superseded_records,
            remaining_budget,
            outstanding_workers: Vec::new(),
            reopened_turns: Vec::new(),
            history: Vec::new(),
            in_flight_coordinator_job: None,
            in_flight_snapshot_revision: None,
            next_worker_seq: 1,
            next_coord_seq: 1,
        })
    }

    pub fn from_json(v: &Value) -> Result<Self> {
        let mut evidence = BTreeMap::new();
        if let Some(obj) = v.get("evidence").and_then(Value::as_object) {
            for (k, val) in obj {
                evidence.insert(k.clone(), EvidenceRecord::from_json(val)?);
            }
        }
        let unresolved_claims = v
            .get("unresolved_claims")
            .and_then(Value::as_array)
            .map(|a| a.iter().enumerate().map(|(i, c)| ClaimState::from_json(c, i)).collect())
            .unwrap_or_default();
        let superseded_records = v
            .get("superseded_records")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|s| SupersededRecord::from_json(s).ok()).collect())
            .unwrap_or_default();
        let outstanding_workers = v
            .get("outstanding_workers")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|w| WorkerHandle::from_json(w).ok()).collect())
            .unwrap_or_default();
        let reopened_turns = v.get("reopened_turns").and_then(Value::as_array).cloned().unwrap_or_default();
        let history = v.get("history").and_then(Value::as_array).cloned().unwrap_or_default();
        Ok(Self {
            session_id: v.get("session_id").and_then(Value::as_str).unwrap_or("").to_owned(),
            task_id: v.get("task_id").and_then(Value::as_str).unwrap_or("").to_owned(),
            target_env: v.get("target_env").and_then(Value::as_str).unwrap_or("prod").to_owned(),
            revision: v.get("revision").and_then(Value::as_u64).unwrap_or(1),
            active_goal: v.get("active_goal").and_then(Value::as_str).unwrap_or("").to_owned(),
            status: v.get("status").and_then(Value::as_str).unwrap_or("active").to_owned(),
            unresolved_claims,
            evidence,
            superseded_records,
            remaining_budget: v.get("remaining_budget").map(WorkspaceBudget::from_json).unwrap_or_default(),
            outstanding_workers,
            reopened_turns,
            history,
            in_flight_coordinator_job: v.get("in_flight_coordinator_job").and_then(Value::as_str).map(str::to_owned),
            in_flight_snapshot_revision: v.get("in_flight_snapshot_revision").and_then(Value::as_u64),
            next_worker_seq: v.get("next_worker_seq").and_then(Value::as_u64).unwrap_or(1),
            next_coord_seq: v.get("next_coord_seq").and_then(Value::as_u64).unwrap_or(1),
        })
    }

    pub fn to_json(&self) -> Value {
        let ev_obj: serde_json::Map<String, Value> = self
            .evidence
            .iter()
            .map(|(k, v)| (k.clone(), v.to_json()))
            .collect();
        json!({
            "session_id": self.session_id,
            "task_id": self.task_id,
            "target_env": self.target_env,
            "revision": self.revision,
            "active_goal": self.active_goal,
            "status": self.status,
            "unresolved_claims": self.unresolved_claims.iter().map(ClaimState::to_json).collect::<Vec<_>>(),
            "evidence": Value::Object(ev_obj),
            "superseded_records": self.superseded_records.iter().map(SupersededRecord::to_json).collect::<Vec<_>>(),
            "remaining_budget": self.remaining_budget.to_json(),
            "outstanding_workers": self.outstanding_workers.iter().map(WorkerHandle::to_json).collect::<Vec<_>>(),
            "reopened_turns": self.reopened_turns,
            "history": self.history,
            "in_flight_coordinator_job": self.in_flight_coordinator_job,
            "in_flight_snapshot_revision": self.in_flight_snapshot_revision,
            "next_worker_seq": self.next_worker_seq,
            "next_coord_seq": self.next_coord_seq,
            "recursion_kind": "external_typed_workspace",
            "legal_actions": [
                "reuse_evidence",
                "reopen_exact_turn",
                "query_small_worker",
                "resolve_conflict",
                "abstain",
                "escalate"
            ],
        })
    }

    /// Compact summary of what the manager can observe right now (zero future leakage).
    pub fn observation_snapshot(&self) -> Value {
        let active_ids: Vec<&str> = self
            .evidence
            .values()
            .filter(|e| e.provenance.check_admissible(&self.target_env).is_ok())
            .map(|e| e.evidence_id.as_str())
            .collect();
        let sup_ids: Vec<&str> = self.superseded_records.iter().map(|s| s.evidence_id.as_str()).collect();
        let open_claims: Vec<&str> = self
            .unresolved_claims
            .iter()
            .filter(|c| c.status == "open")
            .map(|c| c.claim_id.as_str())
            .collect();
        json!({
            "session_id": self.session_id,
            "task_id": self.task_id,
            "revision": self.revision,
            "target_env": self.target_env,
            "open_claim_ids": open_claims,
            "admissible_evidence_ids": active_ids,
            "superseded_evidence_ids": sup_ids,
            "remaining_budget": self.remaining_budget.to_json(),
            "outstanding_worker_count": self.outstanding_workers.iter().filter(|w| w.status == "pending").count(),
            "reopened_turn_count": self.reopened_turns.len(),
        })
    }

    fn superseded_set(&self) -> BTreeSet<String> {
        self.superseded_records.iter().map(|s| s.evidence_id.clone()).collect()
    }

    fn check_evidence_ids(&self, ids: &[String]) -> Result<(), Vec<String>> {
        let sup = self.superseded_set();
        let mut errors = Vec::new();
        for id in ids {
            if sup.contains(id) {
                errors.push(format!("{id}:superseded"));
                continue;
            }
            match self.evidence.get(id) {
                None => errors.push(format!("{id}:missing")),
                Some(rec) => {
                    if let Err(reason) = rec.provenance.check_admissible(&self.target_env) {
                        errors.push(format!("{id}:{reason}"));
                    }
                }
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Deterministic gate: validates and applies one manager step.
    /// `reopened_page` is supplied by the ACP layer when action == `reopen_exact_turn`.
    pub fn apply_action(
        &mut self,
        caller_session_id: &str,
        params: &Value,
        reopened_page: Option<Value>,
    ) -> Value {
        if caller_session_id != self.session_id {
            return json!({
                "accepted": false,
                "gate_decision": "reject",
                "reason": "session_isolation_violation",
                "revision": self.revision,
            });
        }
        let obs = self.observation_snapshot();
        let action_str = params.get("action").and_then(Value::as_str).unwrap_or("");
        let Some(action) = ManagerAction::from_str(action_str) else {
            return json!({
                "accepted": false,
                "gate_decision": "reject",
                "reason": format!("illegal_action:{action_str}"),
                "revision": self.revision,
            });
        };
        let evidence_ids: Vec<String> = params
            .get("evidence_ids")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect())
            .unwrap_or_default();
        let claim_id = params.get("claim_id").and_then(Value::as_str).map(str::to_owned);
        let reason_note = params.get("reason").and_then(Value::as_str).unwrap_or("").to_owned();

        let (accepted, gate_reason, extra): (bool, String, Value) = match action {
            ManagerAction::ReuseEvidence => {
                if evidence_ids.is_empty() {
                    (false, "reuse_requires_evidence_ids".into(), Value::Null)
                } else if let Err(errs) = self.check_evidence_ids(&evidence_ids) {
                    (false, format!("evidence_gate_rejected:{}", errs.join(",")), Value::Null)
                } else {
                    self.mark_claim_resolved(claim_id.as_deref(), "resolved", &evidence_ids);
                    (true, "accepted_reuse_evidence".into(), json!({"cited": evidence_ids}))
                }
            }
            ManagerAction::ReopenExactTurn => {
                if self.remaining_budget.turn_reads_left == 0 {
                    (false, "turn_read_budget_exhausted".into(), Value::Null)
                } else if let Some(page) = reopened_page {
                    self.remaining_budget.turn_reads_left -= 1;
                    let tok_cost = (page["text"].as_str().map(str::len).unwrap_or(0) as u64 + 3) / 4;
                    self.remaining_budget.context_tokens_left =
                        self.remaining_budget.context_tokens_left.saturating_sub(tok_cost);
                    self.reopened_turns.push(page.clone());
                    (true, "accepted_reopen_exact_turn".into(), json!({"page": page, "approx_tokens": tok_cost}))
                } else {
                    (false, "turn_recall_unavailable".into(), Value::Null)
                }
            }
            ManagerAction::QuerySmallWorker => {
                if self.remaining_budget.worker_calls_left == 0 {
                    (false, "worker_budget_exhausted".into(), Value::Null)
                } else if evidence_ids.is_empty() {
                    (false, "worker_requires_scoped_evidence_ids".into(), Value::Null)
                } else {
                    // Workers may only see records that actually exist in the workspace.
                    let missing: Vec<&str> = evidence_ids
                        .iter()
                        .filter(|id| !self.evidence.contains_key(id.as_str()))
                        .map(String::as_str)
                        .collect();
                    if !missing.is_empty() {
                        (
                            false,
                            format!("worker_scope_missing_evidence:{}", missing.join(",")),
                            Value::Null,
                        )
                    } else {
                        self.remaining_budget.worker_calls_left -= 1;
                        let wid = format!("{}-w{}", self.task_id, self.next_worker_seq);
                        self.next_worker_seq += 1;
                        let scoped_payload: Vec<Value> = evidence_ids
                            .iter()
                            .filter_map(|id| self.evidence.get(id).map(EvidenceRecord::to_json))
                            .collect();
                        let question = params
                            .get("question")
                            .and_then(Value::as_str)
                            .unwrap_or(&self.active_goal)
                            .to_owned();
                        self.outstanding_workers.push(WorkerHandle {
                            worker_id: wid.clone(),
                            claim_id: claim_id.clone(),
                            question: question.clone(),
                            scoped_evidence_ids: evidence_ids.clone(),
                            status: "pending".into(),
                            proposed_update: None,
                            gate_decision: None,
                        });
                        (
                            true,
                            "accepted_query_small_worker".into(),
                            json!({
                                "worker_id": wid,
                                "question": question,
                                "scoped_evidence_ids": evidence_ids,
                                "worker_visible_evidence": scoped_payload,
                            }),
                        )
                    }
                }
            }
            ManagerAction::ResolveConflict => {
                if evidence_ids.is_empty() {
                    (false, "resolve_conflict_requires_evidence_ids".into(), Value::Null)
                } else if let Err(errs) = self.check_evidence_ids(&evidence_ids) {
                    (false, format!("evidence_gate_rejected:{}", errs.join(",")), Value::Null)
                } else if evidence_ids.len() == 1 {
                    // Reject if another admissible survivor shares the exact same non-empty or empty scope_tag
                    // unless the caller explicitly passed all conflicting IDs (use abstain for true conflicts).
                    let chosen = &self.evidence[&evidence_ids[0]];
                    let chosen_scope = chosen.provenance.scope_tag.trim().to_ascii_lowercase();
                    let sup = self.superseded_set();
                    let same_scope_rival = self.evidence.values().any(|other| {
                        other.evidence_id != chosen.evidence_id
                            && !sup.contains(&other.evidence_id)
                            && other.provenance.check_admissible(&self.target_env).is_ok()
                            && other.provenance.hop_role.is_empty()
                            && chosen.provenance.hop_role.is_empty()
                            && other.provenance.scope_tag.trim().to_ascii_lowercase() == chosen_scope
                    });
                    if same_scope_rival {
                        (
                            false,
                            "unresolved_equal_authority_same_scope_conflict".into(),
                            Value::Null,
                        )
                    } else {
                        self.mark_claim_resolved(claim_id.as_deref(), "resolved", &evidence_ids);
                        (true, "accepted_resolve_conflict".into(), json!({"resolved_with": evidence_ids}))
                    }
                } else {
                    // Multi-hop or multi-evidence resolution allowed if all IDs are admissible.
                    self.mark_claim_resolved(claim_id.as_deref(), "resolved", &evidence_ids);
                    (true, "accepted_resolve_conflict".into(), json!({"resolved_with": evidence_ids}))
                }
            }
            ManagerAction::Abstain => {
                self.mark_claim_resolved(claim_id.as_deref(), "abstained", &[]);
                if self.unresolved_claims.iter().all(|c| c.status != "open") {
                    self.status = "abstained".into();
                }
                (true, "accepted_abstain".into(), json!({"abstained": true}))
            }
            ManagerAction::Escalate => {
                self.mark_claim_resolved(claim_id.as_deref(), "escalated", &[]);
                self.status = "escalated".into();
                (true, "accepted_escalate".into(), json!({"escalated": true}))
            }
        };

        self.revision += 1;
        let receipt = json!({
            "revision": self.revision,
            "accepted": accepted,
            "gate_decision": if accepted { "accept" } else { "reject" },
            "reason": gate_reason,
            "proposed_action": action.as_str(),
            "evidence_ids": evidence_ids,
            "claim_id": claim_id,
            "manager_reason": reason_note,
            "observation": obs,
            "detail": extra,
            "remaining_budget": self.remaining_budget.to_json(),
        });
        self.history.push(receipt.clone());
        receipt
    }

    /// Deterministic gate for bounded worker return payloads. Workers propose updates with source
    /// IDs; they NEVER write directly to workspace state.
    pub fn submit_worker_result(&mut self, caller_session_id: &str, params: &Value) -> Value {
        if caller_session_id != self.session_id {
            return json!({
                "accepted": false,
                "gate_decision": "reject",
                "reason": "session_isolation_violation",
                "revision": self.revision,
            });
        }
        let worker_id = params.get("worker_id").and_then(Value::as_str).unwrap_or("");
        let Some(pos) = self.outstanding_workers.iter().position(|w| w.worker_id == worker_id) else {
            return json!({
                "accepted": false,
                "gate_decision": "reject",
                "reason": format!("worker_not_found:{worker_id}"),
                "revision": self.revision,
            });
        };
        let scoped_set: BTreeSet<String> = self.outstanding_workers[pos]
            .scoped_evidence_ids
            .iter()
            .cloned()
            .collect();
        let cited_ids: Vec<String> = params
            .get("source_ids")
            .or_else(|| params.get("evidence_ids"))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect())
            .unwrap_or_default();
        let proposed_status = params
            .get("proposed_status")
            .and_then(Value::as_str)
            .unwrap_or("resolved");
        let proposed_text = params.get("proposed_update").and_then(Value::as_str).unwrap_or("");

        // 1. Check worker scope boundary (cannot cite IDs it was never shown!).
        let out_of_scope: Vec<String> = cited_ids
            .iter()
            .filter(|id| !scoped_set.contains(*id))
            .cloned()
            .collect();
        let (accepted, reason) = if !out_of_scope.is_empty() {
            (false, format!("worker_cited_out_of_scope:{}", out_of_scope.join(",")))
        } else if proposed_status == "abstain" {
            (true, "accepted_worker_abstention".into())
        } else if cited_ids.is_empty() {
            (false, "worker_update_requires_source_ids".into())
        } else if let Err(errs) = self.check_evidence_ids(&cited_ids) {
            (false, format!("worker_evidence_gate_rejected:{}", errs.join(",")))
        } else {
            (true, "accepted_worker_proposal".into())
        };

        let target_claim = self.outstanding_workers[pos].claim_id.clone();
        self.outstanding_workers[pos].proposed_update = Some(json!({
            "proposed_status": proposed_status,
            "proposed_update": proposed_text,
            "source_ids": cited_ids,
        }));
        self.outstanding_workers[pos].status = if accepted {
            "gated_accepted".into()
        } else {
            "gated_rejected".into()
        };
        self.outstanding_workers[pos].gate_decision = Some(reason.clone());

        if accepted {
            let final_status = if proposed_status == "abstain" { "abstained" } else { "resolved" };
            self.mark_claim_resolved(target_claim.as_deref(), final_status, &cited_ids);
        }
        self.revision += 1;
        let receipt = json!({
            "revision": self.revision,
            "accepted": accepted,
            "gate_decision": if accepted { "accept" } else { "reject" },
            "reason": reason,
            "worker_id": worker_id,
            "source_ids": cited_ids,
            "proposed_status": proposed_status,
        });
        self.history.push(receipt.clone());
        receipt
    }

    /// Start at most ONE in-flight read-only background coordinator job against the current
    /// snapshot revision. The coordinator cannot execute tools or grant itself access.
    pub fn start_coordinator_job(&mut self, caller_session_id: &str) -> Value {
        if caller_session_id != self.session_id {
            return json!({
                "accepted": false,
                "status": "dropped_unauthorized",
                "reason": "session_isolation_violation",
            });
        }
        if let Some(existing) = &self.in_flight_coordinator_job {
            return json!({
                "accepted": false,
                "status": "busy_in_flight",
                "reason": "one_in_flight_job_per_session",
                "existing_job_id": existing,
            });
        }
        let jid = format!("{}-coord-{}", self.task_id, self.next_coord_seq);
        self.next_coord_seq += 1;
        let snap_rev = self.revision;
        self.in_flight_coordinator_job = Some(jid.clone());
        self.in_flight_snapshot_revision = Some(snap_rev);
        json!({
            "accepted": true,
            "status": "submitted",
            "job_id": jid,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "snapshot_revision": snap_rev,
            "observation": self.observation_snapshot(),
            "read_only": true,
            "can_execute_tools": false,
        })
    }

    /// Host-owned revalidation at consumption time for a background coordinator packet.
    /// Drops late, stale, cross-session, invalid, or unauthorized packets immediately and signals
    /// `fallback_to_cheap: true` without blocking.
    pub fn consume_coordinator_packet(&mut self, caller_session_id: &str, params: &Value) -> Value {
        if caller_session_id != self.session_id {
            return json!({
                "accepted": false,
                "status": "dropped_unauthorized",
                "reason": "session_isolation_violation",
                "fallback_to_cheap": true,
            });
        }
        let pkt_session = params.get("packet_session_id").or_else(|| params.get("packetSessionId")).and_then(Value::as_str).unwrap_or(caller_session_id);
        let pkt_task = params.get("packet_task_id").or_else(|| params.get("packetTaskId")).and_then(Value::as_str).unwrap_or(&self.task_id);
        let pkt_job = params.get("job_id").or_else(|| params.get("jobId")).and_then(Value::as_str).unwrap_or("");
        let snap_rev = params.get("snapshot_revision").or_else(|| params.get("snapshotRevision")).and_then(Value::as_u64);
        let late = params.get("late").and_then(Value::as_bool).unwrap_or(false);
        let ranked_ids: Vec<String> = params
            .get("ranked_evidence_ids")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect())
            .unwrap_or_default();
        let recommended_module = params
            .get("recommended_module")
            .and_then(Value::as_str)
            .unwrap_or("rules")
            .to_owned();
        let deadline_ms = params
            .get("deadline_ms")
            .or_else(|| params.get("deadlineMs"))
            .and_then(Value::as_u64)
            .unwrap_or(4000);
        let blocking_llm = params
            .get("blocking_llm")
            .or_else(|| params.get("blockingLlm"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let estimated_ms = params
            .get("estimated_ms")
            .or_else(|| params.get("estimatedMs"))
            .and_then(Value::as_u64)
            .unwrap_or(0);

        // Release in-flight slot if this packet belongs to the active job
        if let Some(active) = &self.in_flight_coordinator_job {
            if pkt_job.is_empty() || pkt_job == active {
                self.in_flight_coordinator_job = None;
                self.in_flight_snapshot_revision = None;
            }
        }

        let allowed_modules = [
            "rules",
            "trm_stab_molt_ldt",
            "trm_k1",
            "trm_k2",
            "worker",
            "abstain",
            "none",
        ];
        let (accepted, status, reason): (bool, &str, String) = if pkt_session != self.session_id {
            (false, "dropped_unauthorized", "cross_session_packet".into())
        } else if pkt_task != self.task_id {
            (false, "dropped_invalid", "task_id_mismatch".into())
        } else if late || (estimated_ms > 0 && estimated_ms > deadline_ms) {
            (false, "dropped_late", format!("exceeds_foreground_deadline_ms:{estimated_ms}>{deadline_ms}"))
        } else if blocking_llm && deadline_ms <= 4000 {
            (false, "dropped_late", format!("blocking_llm_disallowed_under_{deadline_ms}ms_budget"))
        } else if snap_rev != Some(self.revision) {
            (
                false,
                "dropped_stale",
                format!("snapshot_revision_mismatch:{snap_rev:?}!={}", self.revision),
            )
        } else if !allowed_modules.contains(&recommended_module.as_str()) {
            (false, "dropped_invalid", format!("unknown_module:{recommended_module}"))
        } else if let Err(errs) = self.check_evidence_ids(&ranked_ids) {
            (false, "dropped_unauthorized", format!("unauthorized_evidence:{}", errs.join(",")))
        } else {
            (true, "accepted", "revalidated_ok".into())
        };

        let receipt = json!({
            "accepted": accepted,
            "status": status,
            "reason": reason,
            "fallback_to_cheap": !accepted,
            "current_revision": self.revision,
            "snapshot_revision": snap_rev,
            "deadline_ms": deadline_ms,
            "ranked_evidence_ids": ranked_ids,
            "recommended_module": recommended_module,
            "read_only": true,
        });
        let mut hist_entry = receipt.clone();
        if let Some(obj) = hist_entry.as_object_mut() {
            obj.insert("op".into(), json!("coordinator_consume"));
        }
        self.history.push(hist_entry);
        receipt
    }

    fn mark_claim_resolved(&mut self, claim_id: Option<&str>, new_status: &str, ev_ids: &[String]) {
        if let Some(cid) = claim_id {
            for c in &mut self.unresolved_claims {
                if c.claim_id == cid {
                    c.status = new_status.into();
                    if !ev_ids.is_empty() {
                        c.supporting_evidence_ids = ev_ids.to_vec();
                    }
                    break;
                }
            }
        } else if let Some(c) = self.unresolved_claims.iter_mut().find(|c| c.status == "open") {
            c.status = new_status.into();
            if !ev_ids.is_empty() {
                c.supporting_evidence_ids = ev_ids.to_vec();
            }
        }
        if !self.unresolved_claims.is_empty() && self.unresolved_claims.iter().all(|c| c.status != "open") {
            if new_status == "resolved" {
                self.status = "resolved".into();
            }
        }
    }
}

/// Sidecar JSON persistence for MCP tool invocations (`<memory_store>.workspace.json`).
pub fn workspace_store_path(memory_store_path: &Path) -> PathBuf {
    let mut name = memory_store_path.as_os_str().to_owned();
    name.push(".workspace.json");
    PathBuf::from(name)
}

fn load_all(path: &Path) -> Result<BTreeMap<String, BTreeMap<String, Value>>> {
    if !path.exists() {
        return Ok(BTreeMap::new());
    }
    let raw = std::fs::read_to_string(path)?;
    if raw.trim().is_empty() {
        return Ok(BTreeMap::new());
    }
    let parsed: BTreeMap<String, BTreeMap<String, Value>> = serde_json::from_str(&raw)?;
    Ok(parsed)
}

fn save_all(path: &Path, data: &BTreeMap<String, BTreeMap<String, Value>>) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp = path.with_extension("json.tmp");
    let bytes = serde_json::to_vec_pretty(data)?;
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn dispatch_workspace_mcp_tool(memory_store_path: &Path, name: &str, args: &Value) -> Result<Value> {
    let path = workspace_store_path(memory_store_path);
    let session_id = args
        .get("session_id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| anyhow!("{name} requires non-empty session_id"))?;
    let task_id = args
        .get("task_id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| anyhow!("{name} requires non-empty task_id"))?;
    let mut db = load_all(&path)?;
    match name {
        "workspace_init" => {
            let ws = TaskWorkspace::init(args, session_id)?;
            let out = ws.to_json();
            db.entry(session_id.to_owned()).or_default().insert(task_id.to_owned(), out.clone());
            save_all(&path, &db)?;
            Ok(out)
        }
        "workspace_state" => {
            let ws = db
                .get(session_id)
                .and_then(|m| m.get(task_id))
                .cloned()
                .ok_or_else(|| anyhow!("workspace_not_found:{session_id}/{task_id}"))?;
            Ok(ws)
        }
        "workspace_step" => {
            let cur = db
                .get(session_id)
                .and_then(|m| m.get(task_id))
                .ok_or_else(|| anyhow!("workspace_not_found:{session_id}/{task_id}"))?;
            let mut ws = TaskWorkspace::from_json(cur)?;
            let receipt = ws.apply_action(session_id, args, None);
            db.entry(session_id.to_owned()).or_default().insert(task_id.to_owned(), ws.to_json());
            save_all(&path, &db)?;
            Ok(receipt)
        }
        "workspace_worker_return" => {
            let cur = db
                .get(session_id)
                .and_then(|m| m.get(task_id))
                .ok_or_else(|| anyhow!("workspace_not_found:{session_id}/{task_id}"))?;
            let mut ws = TaskWorkspace::from_json(cur)?;
            let receipt = ws.submit_worker_result(session_id, args);
            db.entry(session_id.to_owned()).or_default().insert(task_id.to_owned(), ws.to_json());
            save_all(&path, &db)?;
            Ok(receipt)
        }
        other => bail!("unknown workspace tool {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_ws() -> TaskWorkspace {
        TaskWorkspace::init(
            &json!({
                "task_id": "t1",
                "active_goal": "Pick governing retry policy for prod",
                "target_env": "prod",
                "unresolved_claims": [{"claim_id": "c1", "text": "retry cap", "required_scope": "api"}],
                "evidence": [
                    {"evidence_id": "ev_stale", "excerpt": "retry=2", "superseded_by": "ev_api",
                     "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": true, "scope_tag": "api"}},
                    {"evidence_id": "ev_api", "excerpt": "retry=5",
                     "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": true, "scope_tag": "api"}},
                    {"evidence_id": "ev_batch", "excerpt": "retry=9",
                     "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": true, "scope_tag": "batch"}},
                    {"evidence_id": "ev_blocked", "excerpt": "secret",
                     "provenance": {"status": "active", "authority": "prod_policy", "rights": "blocked_missing_rights", "env_scope": "prod", "signed": true, "scope_tag": "api"}},
                ],
                "budget": {"model_calls_left": 4, "worker_calls_left": 1, "turn_reads_left": 1, "context_tokens_left": 512}
            }),
            "sess-A",
        )
        .unwrap()
    }

    #[test]
    fn gate_enforces_session_isolation_superseded_and_rights_checks() {
        let mut ws = sample_ws();
        // Cross-session rejected
        let cross = ws.apply_action("sess-B", &json!({"action": "reuse_evidence", "evidence_ids": ["ev_api"]}), None);
        assert_eq!(cross["accepted"], false);
        assert_eq!(cross["reason"], "session_isolation_violation");

        // Superseded rejected
        let stale = ws.apply_action("sess-A", &json!({"action": "reuse_evidence", "evidence_ids": ["ev_stale"]}), None);
        assert_eq!(stale["accepted"], false);
        assert!(stale["reason"].as_str().unwrap().contains("superseded"));

        // Blocked rights rejected
        let blk = ws.apply_action("sess-A", &json!({"action": "reuse_evidence", "evidence_ids": ["ev_blocked"]}), None);
        assert_eq!(blk["accepted"], false);
        assert!(blk["reason"].as_str().unwrap().contains("rights_blocked"));

        // Valid reuse accepted & resolves claim
        let ok = ws.apply_action("sess-A", &json!({"action": "reuse_evidence", "claim_id": "c1", "evidence_ids": ["ev_api"]}), None);
        assert_eq!(ok["accepted"], true);
        assert_eq!(ws.unresolved_claims[0].status, "resolved");
    }

    #[test]
    fn bounded_worker_sees_only_scope_and_cannot_bypass_gate() {
        let mut ws = sample_ws();
        let spawn = ws.apply_action(
            "sess-A",
            &json!({"action": "query_small_worker", "claim_id": "c1", "evidence_ids": ["ev_api"], "question": "Check cap"}),
            None,
        );
        assert_eq!(spawn["accepted"], true);
        let wid = spawn["detail"]["worker_id"].as_str().unwrap().to_owned();
        assert_eq!(spawn["detail"]["worker_visible_evidence"].as_array().unwrap().len(), 1);
        assert_eq!(ws.remaining_budget.worker_calls_left, 0);

        // Second spawn denied by budget
        let denied = ws.apply_action(
            "sess-A",
            &json!({"action": "query_small_worker", "evidence_ids": ["ev_batch"]}),
            None,
        );
        assert_eq!(denied["accepted"], false);
        assert_eq!(denied["reason"], "worker_budget_exhausted");

        // Worker citing out-of-scope ev_batch is rejected!
        let bad_ret = ws.submit_worker_result(
            "sess-A",
            &json!({"worker_id": wid, "source_ids": ["ev_batch"], "proposed_update": "retry=9"}),
        );
        assert_eq!(bad_ret["accepted"], false);
        assert!(bad_ret["reason"].as_str().unwrap().contains("out_of_scope"));
        assert_eq!(ws.unresolved_claims[0].status, "open");

        // Worker citing scoped valid ev_api is accepted!
        let good_ret = ws.submit_worker_result(
            "sess-A",
            &json!({"worker_id": wid, "source_ids": ["ev_api"], "proposed_update": "retry=5"}),
        );
        assert_eq!(good_ret["accepted"], true);
        assert_eq!(ws.unresolved_claims[0].status, "resolved");
    }

    #[test]
    fn resolve_conflict_rejects_equal_authority_same_scope_rival() {
        let mut ws = TaskWorkspace::init(
            &json!({
                "task_id": "t-conf",
                "target_env": "prod",
                "unresolved_claims": [{"claim_id": "c1", "text": "timeout"}],
                "evidence": [
                    {"evidence_id": "r1", "excerpt": "30s", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": true, "scope_tag": "checkout"}},
                    {"evidence_id": "r2", "excerpt": "90s", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": true, "scope_tag": "checkout"}},
                ]
            }),
            "sess-C",
        )
        .unwrap();
        let bad = ws.apply_action("sess-C", &json!({"action": "resolve_conflict", "evidence_ids": ["r1"]}), None);
        assert_eq!(bad["accepted"], false);
        assert_eq!(bad["reason"], "unresolved_equal_authority_same_scope_conflict");

        let abs = ws.apply_action("sess-C", &json!({"action": "abstain", "claim_id": "c1", "reason": "true conflict"}), None);
        assert_eq!(abs["accepted"], true);
        assert_eq!(ws.status, "abstained");
    }

    #[test]
    fn reopen_exact_turn_decrements_budget_and_stores_page() {
        let mut ws = sample_ws();
        let page = json!({"turnIndex": 1, "field": "answer", "offsetBytes": 0, "text": "EXACT_DIGIT=7349"});
        let r1 = ws.apply_action("sess-A", &json!({"action": "reopen_exact_turn"}), Some(page));
        assert_eq!(r1["accepted"], true);
        assert_eq!(ws.remaining_budget.turn_reads_left, 0);
        assert_eq!(ws.reopened_turns.len(), 1);
        let r2 = ws.apply_action("sess-A", &json!({"action": "reopen_exact_turn"}), None);
        assert_eq!(r2["accepted"], false);
        assert_eq!(r2["reason"], "turn_read_budget_exhausted");
    }

    #[test]
    fn async_coordinator_enforces_one_in_flight_and_host_revalidation() {
        let mut ws = sample_ws();
        // Start job 1 ok, job 2 rejected (one in-flight per session)
        let j1 = ws.start_coordinator_job("sess-A");
        assert_eq!(j1["accepted"], true);
        assert_eq!(j1["can_execute_tools"], false);
        let j2 = ws.start_coordinator_job("sess-A");
        assert_eq!(j2["accepted"], false);
        assert_eq!(j2["status"], "busy_in_flight");

        // Cross-session consume denied
        let cross = ws.consume_coordinator_packet("sess-B", &json!({"snapshot_revision": 1, "ranked_evidence_ids": ["ev_api"]}));
        assert_eq!(cross["accepted"], false);
        assert_eq!(cross["status"], "dropped_unauthorized");
        assert_eq!(cross["fallback_to_cheap"], true);

        // Unauthorized superseded ID dropped
        let sup = ws.consume_coordinator_packet("sess-A", &json!({"job_id": j1["job_id"], "snapshot_revision": 1, "ranked_evidence_ids": ["ev_stale"]}));
        assert_eq!(sup["accepted"], false);
        assert_eq!(sup["status"], "dropped_unauthorized");

        // Late packet dropped without blocking
        let j3 = ws.start_coordinator_job("sess-A");
        let late = ws.consume_coordinator_packet("sess-A", &json!({"job_id": j3["job_id"], "snapshot_revision": 1, "late": true, "ranked_evidence_ids": ["ev_api"]}));
        assert_eq!(late["accepted"], false);
        assert_eq!(late["status"], "dropped_late");

        // Valid on-time packet accepted
        let j4 = ws.start_coordinator_job("sess-A");
        let ok = ws.consume_coordinator_packet("sess-A", &json!({"job_id": j4["job_id"], "snapshot_revision": ws.revision, "ranked_evidence_ids": ["ev_api"], "recommended_module": "rules"}));
        assert_eq!(ok["accepted"], true);
        assert_eq!(ok["status"], "accepted");

        // Stale revision after workspace mutation dropped
        let j5 = ws.start_coordinator_job("sess-A");
        ws.apply_action("sess-A", &json!({"action": "reuse_evidence", "claim_id": "c1", "evidence_ids": ["ev_api"]}), None);
        let stale = ws.consume_coordinator_packet("sess-A", &json!({"job_id": j5["job_id"], "snapshot_revision": j5["snapshot_revision"], "ranked_evidence_ids": ["ev_api"]}));
        assert_eq!(stale["accepted"], false);
        assert_eq!(stale["status"], "dropped_stale");

        // Candidate trm_stab_molt_ldt accepted well within 4000ms deadline (153ms p95);
        // Nanbeige (37.5s) / Voltron (18.4s) blocking calls rejected under 4000ms budget!
        let j6 = ws.start_coordinator_job("sess-A");
        let cand_ok = ws.consume_coordinator_packet("sess-A", &json!({
            "job_id": j6["job_id"],
            "snapshot_revision": ws.revision,
            "ranked_evidence_ids": ["ev_api"],
            "recommended_module": "trm_stab_molt_ldt",
            "estimated_ms": 153,
            "deadline_ms": 4000,
        }));
        assert_eq!(cand_ok["accepted"], true);
        assert_eq!(cand_ok["recommended_module"], "trm_stab_molt_ldt");

        let j7 = ws.start_coordinator_job("sess-A");
        let vol_block = ws.consume_coordinator_packet("sess-A", &json!({
            "job_id": j7["job_id"],
            "snapshot_revision": ws.revision,
            "ranked_evidence_ids": ["ev_api"],
            "recommended_module": "trm_stab_molt_ldt",
            "blocking_llm": true,
            "estimated_ms": 18400,
            "deadline_ms": 4000,
        }));
        assert_eq!(vol_block["accepted"], false);
        assert_eq!(vol_block["status"], "dropped_late");
        assert_eq!(vol_block["fallback_to_cheap"], true);
    }
}
