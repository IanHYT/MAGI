//! Runs one task end to end: claim -> worktree -> agent -> (human decisions) -> review -> human-approved merge.

use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use magi_core::db::{Store, Task};
use magi_core::CoreError;
use magi_git::{strip_win_verbatim, GitError, WorktreeManager};
use magi_runners::{
    hit_limit, load_providers, mcp_servers_json, waits_for_builds, BackupPowerError, BackupPowerRouter, OnEvent,
    RunResult, Runner, RunnerError,
};
use serde_json::Value;
use tokio::process::Command;

mod gate;

/// Chances an agent gets to fix what the merge gate found.
const GATE_FIXES: usize = 3;
pub const MAX_ROUNDS: usize = 5;

pub type SayFn = Arc<dyn Fn(&str, &str) + Send + Sync>;
pub type AskFn = Arc<dyn Fn(String) -> Pin<Box<dyn Future<Output = String> + Send>> + Send + Sync>;

#[derive(Debug, thiserror::Error)]
pub enum OrchestratorError {
    #[error("core error: {0}")]
    Core(#[from] CoreError),
    #[error("git error: {0}")]
    Git(#[from] GitError),
    #[error("runner error: {0}")]
    Runner(#[from] RunnerError),
    #[error("backup power error: {0}")]
    BackupPower(#[from] BackupPowerError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Locked(String),
    #[error("antigravity is out of quota")]
    AntigravityOut,
    #[error("{0}")]
    Message(String),
}

/// A correction for a running task, left in the store for its orchestrator to pick up.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Nudge {
    pub note: String,
}

pub fn nudge_key(task_id: i64) -> String {
    format!("nudge:{task_id}")
}

pub struct Orchestrator {
    repo: PathBuf,
    db_path: PathBuf,
    mcp_exe: PathBuf,
    runners: HashMap<String, Arc<dyn Runner>>,
    say: SayFn,
    ask: AskFn,
    timeout: Duration,
    test_cmd: Option<String>,
    store: Store,
    wt: WorktreeManager,
}

impl Orchestrator {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        repo: PathBuf,
        db_path: PathBuf,
        mcp_exe: PathBuf,
        runners: HashMap<String, Arc<dyn Runner>>,
        say: SayFn,
        ask: AskFn,
        timeout: Duration,
        test_cmd: Option<String>,
    ) -> Result<Self, OrchestratorError> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let store = Store::open(&db_path)?;
        let wt = WorktreeManager::new(&repo, None);
        let resolved_repo = wt.repo.clone();
        let resolved_db = std::fs::canonicalize(&db_path)
            .map(|p| strip_win_verbatim(&p))
            .unwrap_or(db_path);

        Ok(Self {
            repo: resolved_repo,
            db_path: resolved_db,
            mcp_exe,
            runners,
            say,
            ask,
            timeout,
            test_cmd,
            store,
            wt,
        })
    }

    /// Settings are on unless explicitly switched off.
    fn setting_on(&self, key: &str) -> Result<bool, OrchestratorError> {
        Ok(self.store.get_meta(key)?.as_deref() != Some("false"))
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    pub fn worktree_manager(&self) -> &WorktreeManager {
        &self.wt
    }

    pub async fn start(&self) -> Result<(), OrchestratorError> {
        self.store.init()?;
        for p in self.wt.prune_stale().await? {
            (self.say)("warn", &format!("removed stale worktree dir {}", p.display()));
        }
        Ok(())
    }

    /// Runs the agent, and if someone asks for a correction meanwhile, stops it and starts it
    /// again with the note. The files it changed stay in its worktree.
    #[allow(clippy::too_many_arguments)]
    async fn run_agent(
        &self,
        runner: &dyn Runner,
        task_id: i64,
        brief: &str,
        mut prompt: String,
        cwd: &Path,
        cfg: &Path,
        on_event: &OnEvent,
        session: &mut Option<String>,
    ) -> Result<RunResult, OrchestratorError> {
        loop {
            // The id arrives with the first event; a stopped run never returns it.
            let seen = Arc::new(Mutex::new(None::<String>));
            let spy: OnEvent = {
                let (seen, on_event) = (Arc::clone(&seen), Arc::clone(on_event));
                Arc::new(move |ev: &Value| {
                    if let (Some(id), Ok(mut seen)) = (ev["session_id"].as_str(), seen.lock()) {
                        *seen = Some(id.to_string());
                    }
                    on_event(ev);
                })
            };
            let nudge = tokio::select! {
                res = runner.run(&prompt, cwd, cfg, spy, session.as_deref(), self.timeout) => {
                    let res = res?;
                    *session = res.session_id.clone().or(session.take());
                    return Ok(res);
                }
                nudge = self.wait_nudge(task_id) => nudge?,
            };
            let started = seen.lock().ok().and_then(|mut s| s.take());
            *session = if runner.resumes() { started.or(session.take()) } else { None };
            let note = format!(
                "MAGI stopped your run to correct you: {}\nYour earlier file changes are still here. Do not repeat what was failing.",
                nudge.note
            );
            prompt = if session.is_some() { note } else { format!("{brief}\n{note}\n") };
            (self.say)("warn", &format!("task #{task_id} stopped and restarted with a correction: {}", nudge.note));
        }
    }

    async fn wait_nudge(&self, task_id: i64) -> Result<Nudge, OrchestratorError> {
        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let running = self.store.get_task(task_id)?.is_some_and(|t| t.status == "in_progress" && !t.in_review());
            if !running {
                continue;
            }
            if let Some(raw) = self.store.take_meta(&nudge_key(task_id))? {
                return Ok(serde_json::from_str(&raw)?);
            }
        }
    }

    pub async fn run_task(&self, task_id: i64, agent: &str) -> Result<Task, OrchestratorError> {
        if (agent == "claude" || agent == "antigravity")
            && self.store.get_power_mode()? == "low_power"
        {
            return Err(OrchestratorError::Locked(
                "LOW POWER MODE active: paid runners (claude, antigravity) are locked. \
                 Run 'harness power normal' to unlock."
                    .to_string(),
            ));
        }

        let runner = self
            .runners
            .get(agent)
            .ok_or_else(|| OrchestratorError::Message(format!("unknown agent runner: {agent}")))?
            .clone();

        let claimed = self.store.claim_task(task_id, agent)?;
        if claimed.get("ok").and_then(|v| v.as_bool()) != Some(true) {
            let err = claimed
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("failed to claim task");
            return Err(OrchestratorError::Message(err.to_string()));
        }
        let claimed_task: Task = match claimed.get("task") {
            Some(v) if !v.is_null() => serde_json::from_value(v.clone())?,
            _ => self
                .store
                .get_task(task_id)?
                .ok_or_else(|| OrchestratorError::Message(format!("task #{task_id} not found")))?,
        };

        let mut base_ref = "HEAD".to_string();
        if waits_for_builds(&claimed_task.title, &claimed_task.description, agent) {
            if let Some(pid) = claimed_task.parent_id {
                if let Ok(siblings) = self.store.list_tasks(None, Some(pid)) {
                    for sib in siblings.into_iter().rev() {
                        // Work the user gave up on must not come back through a later merge.
                        if sib.status == "cancelled" || sib.decision.as_deref() == Some("skip") {
                            continue;
                        }
                        let Some(owner) = sib.owner_agent.as_deref() else { continue };
                        if !waits_for_builds(&sib.title, &sib.description, owner) {
                            let cand = sib
                                .branch_name
                                .clone()
                                .filter(|b| !b.trim().is_empty())
                                .unwrap_or_else(|| format!("agent/{owner}-{}", sib.id));
                            // A branch with nothing unmerged (a scout's) is older than the main one.
                            if self.wt.branch_exists(&cand).await
                                && !self.wt.diff(&cand, "HEAD").await?.1.trim().is_empty()
                            {
                                (self.say)(
                                    "info",
                                    &format!("{agent} task #{task_id} branching from {cand}"),
                                );
                                base_ref = cand;
                                break;
                            }
                        }
                    }
                }
            }
        }

        let wt = match self.wt.create(agent, task_id, &base_ref).await {
            Ok(wt) => {
                (self.say)(
                    "info",
                    &format!(
                        "task #{task_id} claimed by {agent}; worktree {} on {}",
                        wt.path.display(),
                        wt.branch
                    ),
                );
                wt
            }
            Err(magi_git::GitError::AlreadyExists(path)) => {
                let branch = format!("agent/{agent}-{task_id}");
                (self.say)(
                    "info",
                    &format!(
                        "task #{task_id} reusing existing worktree {} on {branch}",
                        path.display()
                    ),
                );
                magi_git::Worktree { path, branch }
            }
            Err(e) => return Err(e.into()),
        };

        let cfg = self
            .repo
            .join(".harness")
            .join("mcp")
            .join(format!("{agent}-{task_id}.json"));
        if let Some(parent) = cfg.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let mcp_json = serde_json::to_string(&mcp_servers_json(&self.mcp_exe, &self.db_path))?;
        tokio::fs::write(&cfg, mcp_json).await?;

        let max_turns = self.store.limits().max_turns;
        let mut prompt = build_task_prompt(
            agent,
            task_id,
            &claimed_task.title,
            &claimed_task.description,
            &wt.branch,
            max_turns,
        );
        if self.setting_on("auto_codegraph")? {
            match index_worktree(&wt.path).await {
                Ok(()) => prompt.push_str(CODEGRAPH_RULE),
                Err(e) => (self.say)("warn", &format!("codegraph unavailable for this task: {e}")),
            }
        }
        if self.setting_on("token_savers")? {
            prompt.push_str(TOKEN_SAVER_RULES);
        }
        for rule in magi_core::rules::load(&self.repo)?.iter().filter(|r| r.approved) {
            let how = rule.forbid.as_deref().map_or_else(
                || format!("`{}` must pass", rule.run.as_deref().unwrap_or("")),
                |pattern| format!("new code may not contain `{pattern}`"),
            );
            prompt.push_str(&format!("- Project guardrail: {} ({how}).\n", rule.text));
        }
        // What the scouts found, unless the plan was already written from it.
        if !claimed_task.description.contains("Scout report:") {
            if let Some(pid) = claimed_task.parent_id {
                for scout in self.store.list_tasks(None, Some(pid))? {
                    if scout.id != task_id && magi_runners::is_scout(&scout.title) && scout.status == "done" {
                        let report = scout.summary.unwrap_or_default();
                        prompt.push_str(&format!("\nScout report:\n{report}\n"));
                    }
                }
            }
        }
        // Overrides typed at plan approval (or before launch) go straight into the first prompt.
        let notes = self.store.take_user_notes(agent, task_id)?;
        if !notes.is_empty() {
            prompt.push_str("\nInstructions from the human. Follow these over the description:\n");
            prompt.push_str(&notes.join("\n"));
            prompt.push('\n');
        }

        let say_ev = Arc::clone(&self.say);
        let agent_label = agent.to_string();
        let use_claude_describe = agent == "claude";
        let on_event: OnEvent = Arc::new(move |ev: &Value| {
            let line = if use_claude_describe {
                magi_runners::claude::describe(ev)
            } else {
                match ev["type"].as_str() {
                    Some("magi_step") => ev["text"].as_str().map(String::from),
                    Some("magi_plan") => Some(format!("PLAN {}", ev["steps"])),
                    _ => None,
                }
            };
            if let Some(line) = line {
                (say_ev)("agent", &format!("{agent_label}> {line}"));
            }
        });

        let mut session: Option<String> = None;
        let mut finished_loop = false;
        // A correction aimed at an earlier run must not interrupt this one.
        self.store.take_meta(&nudge_key(task_id))?;
        let brief = prompt.clone();

        for _round_no in 0..MAX_ROUNDS {
            self.store.clear_decision(task_id)?;
            let res = self
                .run_agent(runner.as_ref(), task_id, &brief, prompt.clone(), &wt.path, &cfg, &on_event, &mut session)
                .await?;

            let mut task = self
                .store
                .get_task(task_id)?
                .ok_or_else(|| OrchestratorError::Message(format!("task #{task_id} not found")))?;

            // From here only the checks and the merge are left.
            let working = task.status == "in_progress" && !task.in_review();

            // Running out of Gemini says nothing about Claude, so hand the task over instead of locking both.
            if !res.ok && agent == "antigravity" && working && hit_limit(&res) && self.runners.contains_key("claude") {
                self.store.release_task(task_id)?;
                return Err(OrchestratorError::AntigravityOut);
            }

            if !res.ok && hit_limit(&res) {
                self.store.set_power_mode("low_power")?;
                (self.say)(
                    "warn",
                    &format!(
                        "ROUTING TO BACKUP POWER: {agent} hit quota/rate limit — switched to low_power mode"
                    ),
                );
                if working {
                    self.store.block_task(
                        task_id,
                        agent,
                        &format!("{agent} hit limit; routed to backup power"),
                    )?;
                }
                finished_loop = true;
                break;
            }

            // The user can answer while the agent is still running; resume with that answer.
            if working {
                if let Some(decision) = task.decision.clone() {
                    prompt = resume_prompt(&decision, task.decision_note.as_deref());
                    continue;
                }
            }

            if working {
                let why = if res.timed_out {
                    "timed out".to_string()
                } else {
                    let code = res
                        .returncode
                        .map(|c| c.to_string())
                        .unwrap_or_else(|| "None".to_string());
                    let tail = tail_chars(&res.stderr, 300);
                    format!("exited without finishing (code {code}) {tail}")
                };
                self.store.block_task(task_id, agent, &why)?;
                task = self.store.get_task(task_id)?.ok_or_else(|| {
                    OrchestratorError::Message(format!("task #{task_id} not found"))
                })?;
            }

            if task.in_review() || task.status == "done" || task.status == "cancelled" {
                finished_loop = true;
                break;
            }

            let (decision, note) = self.ask_decision(&task).await?;
            let decided = self.store.decide(task_id, &decision, note.as_deref())?;
            if decided.get("ok").and_then(|v| v.as_bool()) != Some(true) {
                let err = decided
                    .get("error")
                    .and_then(|v| v.as_str())
                    .unwrap_or("failed to record decision");
                return Err(OrchestratorError::Message(err.to_string()));
            }
            task = self
                .store
                .get_task(task_id)?
                .ok_or_else(|| OrchestratorError::Message(format!("task #{task_id} not found")))?;
            if task.status == "done" || task.status == "cancelled" {
                finished_loop = true;
                break;
            }

            prompt = resume_prompt(&decision, note.as_deref());
        }

        if !finished_loop {
            (self.say)(
                "err",
                &format!("task #{task_id}: stopped after {MAX_ROUNDS} rounds (circuit breaker)"),
            );
        }

        let task = self
            .store
            .get_task(task_id)?
            .ok_or_else(|| OrchestratorError::Message(format!("task #{task_id} not found")))?;
        let merges = task.stages.iter().any(|s| s == "MERGE");
        if !merges && task.status == "done" {
            // A scout that edited anyway keeps its branch, unmerged, for a person to look at.
            let _ = self.wt.commit_if_dirty(&wt, &format!("chore(magi): auto-commit task #{task_id} ({agent})")).await;
            if let Some(branch) = task.branch_name.as_deref() {
                if !self.wt.diff(branch, "HEAD").await?.1.trim().is_empty() {
                    (self.say)("warn", &format!("scout changed code; not merged. Branch {branch} kept."));
                }
            }
            return Ok(task);
        }
        if !task.in_review() {
            (self.say)(
                "warn",
                &format!(
                    "task #{task_id} ended as {}; worktree kept at {}",
                    task.status,
                    wt.path.display()
                ),
            );
            return Ok(task);
        }
        let settled = self.check_and_merge(&task, agent, runner.as_ref(), &wt, &cfg, &on_event, session).await;
        if let Err(e) = &settled {
            // Nothing else would ever end this review. Does nothing if the merge was already recorded.
            let branch = task.branch_name.as_deref().unwrap_or("");
            self.store.settle_review(task_id, "failed", &format!("The checks stopped with an error: {e}\nBranch {branch} kept, not merged."))?;
        }
        settled
    }

    /// Takes work an agent finished through the checks, the merge question and the merge, and records how it ended.
    #[allow(clippy::too_many_arguments)]
    async fn check_and_merge(
        &self,
        task: &Task,
        agent: &str,
        runner: &dyn Runner,
        wt: &magi_git::Worktree,
        cfg: &Path,
        on_event: &OnEvent,
        mut session: Option<String>,
    ) -> Result<Task, OrchestratorError> {
        let task_id = task.id;
        let branch = task.branch_name.as_deref().unwrap_or("");
        if self.setting_on("strict_gate")? {
            for attempt in 0..=GATE_FIXES {
                let _ = self.wt.commit_if_dirty(wt, &format!("chore(magi): auto-commit task #{task_id} ({agent})")).await;
                let (_, patch) = self.wt.diff(branch, "HEAD").await?;
                (self.say)("info", &format!("review: {}", task.summary.as_deref().unwrap_or("")));
                let ran = |cmd: &str, ok: bool| (self.say)(if ok { "info" } else { "err" }, &format!("tests ({cmd}) exit {}", u8::from(!ok)));
                let problems = gate::check(&wt.path, &self.repo, &patch, self.test_cmd.as_deref(), &ran).await;
                if problems.is_empty() {
                    break;
                }
                let report = problems.join("\n\n");
                (self.say)("err", &format!("task #{task_id} failed the merge checks:\n{report}"));
                if attempt == GATE_FIXES {
                    let reason = format!("The merge checks failed. Branch {branch} kept, not merged.\n{report}");
                    let task = self.store.settle_review(task_id, "failed", &reason)?;
                    (self.say)("err", &format!("not merged. Branch {branch} kept."));
                    return Ok(task);
                }
                (self.say)("warn", &format!("fix attempt {} of {GATE_FIXES}: checks failed, sent back to the agent", attempt + 1));
                let fix = format!("The merge was refused. Fix every problem below without weakening or skipping any test, then commit.\n\n{report}");
                let res = runner.run(&fix, &wt.path, cfg, Arc::clone(on_event), session.as_deref(), self.timeout).await?;
                session = res.session_id.clone().or(session);
            }
        }
        // The fix has to be read before the merge removes its branch.
        let summary = format!("{} {}", task.title, task.summary.as_deref().unwrap_or(""));
        let fixed_a_bug = ["fix", "bug"].iter().any(|w| summary.to_lowercase().contains(w));
        let patch = if fixed_a_bug { self.wt.diff(branch, "HEAD").await?.1 } else { String::new() };
        let settled = self.review_and_merge(task, agent).await?;
        if settled.status == "done" {
            self.propose_rule(&summary, &patch).await?;
        }
        Ok(settled)
    }

    pub async fn plan_goal(
        &self,
        goal: &str,
    ) -> Result<(String, Task, Vec<Task>), OrchestratorError> {
        let router = BackupPowerRouter::new(Some(load_providers(Some(&self.repo))));
        let (provider_name, _, subtasks) = router.decompose(goal, "").await?;

        let parent_res = self.store.create_task(
            goal,
            &format!("Decomposed by backup power ({provider_name})"),
            None,
        )?;
        let parent = extract_created_task(&parent_res)?;
        (self.say)(
            "info",
            &format!(
                "created parent task #{} via {provider_name}: {goal}",
                parent.id
            ),
        );

        let mut children = Vec::with_capacity(subtasks.len());
        for sub in subtasks {
            let child_res =
                self.store
                    .create_task(&sub.title, &sub.description, Some(parent.id))?;
            children.push(extract_created_task(&child_res)?);
        }

        Ok((provider_name, parent, children))
    }

    async fn ask_decision(&self, task: &Task) -> Result<(String, Option<String>), OrchestratorError> {
        let options: Vec<String> = match task.pending_options.as_deref() {
            Some(raw) if !raw.is_empty() => serde_json::from_str(raw)?,
            _ => Vec::new(),
        };
        if options.is_empty() {
            return Err(OrchestratorError::Message(format!(
                "task #{} has no pending options",
                task.id
            )));
        }

        let level = if task.status == "needs_input" {
            "warn"
        } else {
            "err"
        };
        let question = task.pending_question.as_deref().unwrap_or("");
        (self.say)(
            level,
            &format!("task #{} is {}: {question}", task.id, task.status),
        );

        if task.status == "needs_input" && self.setting_on("local_decides")? {
            if let Some((picked, reason)) = self.local_choice(question, &options).await {
                let choice = options[picked].clone();
                let line = format!("local model chose \"{choice}\" for task #{}: {question} ({reason})", task.id);
                (self.say)("warn", &line);
                self.record_decision(&line);
                return Ok((choice, Some(format!("Decided by the local model: {reason}"))));
            }
        }

        let prompt = format!("{question}\ndecision {options:?} [optional note after ':'] > ");
        loop {
            let raw = (self.ask)(prompt.clone()).await;
            if let Some(answer) = parse_answer(raw.trim(), &options) {
                return Ok(answer);
            }
            (self.say)("warn", &format!("choose one of {options:?}"));
        }
    }

    /// Only ever asks the model on this machine, with the one picked in the app.
    async fn local_choice(&self, question: &str, options: &[String]) -> Option<(usize, String)> {
        let mut rules: String = magi_core::rules::load(&self.repo)
            .unwrap_or_default()
            .into_iter()
            .filter(|r| r.approved)
            .map(|r| format!("- {}\n", r.text))
            .collect();
        if !rules.is_empty() {
            rules.insert_str(0, "Project rules the choice must respect:\n");
        }
        self.local_router().choose(question, options, &rules).await
    }

    fn local_router(&self) -> BackupPowerRouter {
        let mut providers = load_providers(Some(&self.repo));
        providers.retain(|p| p.name == "ollama");
        if let Ok(Some(model)) = self.store.get_meta("ollama_model") {
            if !model.trim().is_empty() {
                providers.iter_mut().for_each(|p| p.model = model.trim().to_string());
            }
        }
        BackupPowerRouter::new(Some(providers))
    }

    /// A rule the local model suggests after a fix. It is listed for the human and does nothing until approved.
    async fn propose_rule(&self, report: &str, patch: &str) -> Result<(), OrchestratorError> {
        let removed: Vec<&str> = patch.lines().filter(|l| l.starts_with('-') && !l.starts_with("---")).map(|l| &l[1..]).collect();
        if removed.is_empty() {
            return Ok(());
        }
        let Some((text, forbid)) = self.local_router().propose_rule(report, &removed.join("\n")).await else {
            return Ok(());
        };
        let rule = magi_core::rules::Rule {
            text: text.clone(),
            forbid: Some(forbid),
            run: None,
            added: self.store.today()?,
            by: "MAGI".to_string(),
            approved: false,
        };
        if magi_core::rules::add(&self.repo, rule)? {
            (self.say)("warn", &format!("proposed guardrail, waiting for your approval: {text}"));
        }
        Ok(())
    }

    /// Keeps every choice made without the human where they can read it.
    fn record_decision(&self, line: &str) {
        use std::io::Write;
        let path = self.repo.join(".harness").join("decisions.md");
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(file, "- {line}");
        }
    }

    async fn review_and_merge(&self, task: &Task, agent: &str) -> Result<Task, OrchestratorError> {
        let branch = task.branch_name.as_deref().unwrap_or("");
        let (dirname, _) = WorktreeManager::name(agent, task.id);
        let wt_dir = self.wt.root.join(&dirname);
        if wt_dir.exists() {
            let wt_obj = magi_git::Worktree {
                path: wt_dir.clone(),
                branch: branch.to_string(),
            };
            let _ = self
                .wt
                .commit_if_dirty(&wt_obj, &format!("chore(magi): auto-commit task #{} ({agent})", task.id))
                .await;
        }
        let (stat, patch) = self.wt.diff(branch, "HEAD").await?;
        let summary = task.summary.as_deref().unwrap_or("");
        let stat_display = if stat.is_empty() {
            "(no changes)"
        } else {
            stat.as_str()
        };
        (self.say)("info", &format!("review: {summary}\n{stat_display}"));

        if patch.trim().is_empty() {
            (self.say)("warn", "branch has no changes; nothing to merge");
            return Ok(self.store.settle_review(task.id, "empty", "")?);
        }

        let answer = (self.ask)(format!("merge {branch} into the current branch? [y/N] > ")).await;
        if answer.trim().to_lowercase() != "y" {
            (self.say)("warn", &format!("not merged. Branch {branch} kept."));
            let reason = format!("The merge was declined. Branch {branch} kept, not merged.");
            return Ok(self.store.settle_review(task.id, "declined", &reason)?);
        }

        // Auto mode can finish two tasks at once; git allows one merge in a repo at a time.
        static MERGING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
        let _one_at_a_time = MERGING.lock().await;
        let (ok, out) = self.wt.merge(branch).await?;
        if ok {
            // Recorded before the cleanup: whatever happens to the worktree, the work is in.
            let settled = self.store.settle_review(task.id, "merged", "")?;
            self.wt.remove(agent, task.id, true).await?;
            (self.say)("info", &format!("merged and cleaned up {branch}"));
            return Ok(settled);
        }
        let out = tail_chars(&out, 500);
        (self.say)("err", &format!("merge conflict, aborted cleanly. Branch kept.\n{out}"));
        let reason = format!(
            "Merging {branch} failed and was undone. Branch kept, not merged. For a conflict, merge the branch the main \
             checkout is on (`git worktree list` shows it) into this one and resolve it.\n{out}"
        );
        Ok(self.store.settle_review(task.id, "conflict", &reason)?)
    }
}

/// Match `option` or `option: note`. Agent-written options may contain ':' themselves.
fn parse_answer(raw: &str, options: &[String]) -> Option<(String, Option<String>)> {
    if options.iter().any(|o| o == raw) {
        return Some((raw.to_string(), None));
    }
    options.iter().find_map(|o| {
        let note = raw.strip_prefix(o.as_str())?.trim_start().strip_prefix(':')?.trim();
        Some((o.clone(), (!note.is_empty()).then(|| note.to_string())))
    })
}

fn resume_prompt(decision: &str, note: Option<&str>) -> String {
    let note = note
        .filter(|n| !n.is_empty())
        .map(|n| format!(" Note: {n}"))
        .unwrap_or_default();
    format!("The user decided: {decision}.{note} Call read_messages for details, then continue the task.")
}

fn build_task_prompt(
    agent: &str,
    task_id: i64,
    title: &str,
    description: &str,
    branch: &str,
    max_turns: i64,
) -> String {
    format!(
        "You are agent \"{agent}\" working on task #{task_id}: {title}\n\
         \n\
         {description}\n\
         \n\
         Rules:\n\
         - Work ONLY inside the current directory (your private git worktree on branch {branch}). Never touch other paths.\n\
         - Use the `harness` MCP tools. Always pass task_id={task_id} and agent_id=\"{agent}\".\n\
         - Call post_update(stage=...) when you start each stage (plan, code, test). You have at most {max_turns} updates.\n\
         - The merge is refused if changed code has syntax errors, breaks the tests or lint, or adds debugger, .only or .skip. Run the tests before finishing.\n\
         - If you need approval or a decision from the human, call request_input and STOP.\n\
         - Before a choice that is expensive to undo (storage or file format, database schema, public API, new dependency or framework), call request_input with 2 to 4 options, each a short line with its trade-off, and STOP.\n\
         - If something fails and you cannot fix it, call block_task and STOP.\n\
         - When finished: `git add -A && git commit -m \"<message>\"`, then call mark_done with branch_name=\"{branch}\" and a short summary.\n\
         - If you get an error saying a cap was reached, stop immediately and wait for the user.\n"
    )
}

const CODEGRAPH_RULE: &str = "- This worktree has a CodeGraph index. To find or understand code, run \
`codegraph explore \"<symbol names or question>\"` BEFORE grep or reading files; it returns the source and callers. \
Run `codegraph impact <symbol>` before changing something other code uses.\n";

/// Short forms of the ponytail (less code) and caveman (less prose) ideas.
const TOKEN_SAVER_RULES: &str = "- Write the least code that solves the task: reuse what exists, prefer the standard library \
and installed dependencies, no speculative abstractions, options or extra files. Never cut input validation, \
data-loss protection or security.\n\
- Keep messages, updates and summaries terse: no preamble or recap. Code, commands, paths and errors stay exact. \
Commit messages stay normal.\n";

/// Builds (or refreshes) the CodeGraph index inside a task worktree.
async fn index_worktree(path: &Path) -> Result<(), String> {
    let exe = if cfg!(windows) { "codegraph.cmd" } else { "codegraph" };
    let mut cmd = Command::new(exe);
    if path.join(".codegraph").exists() {
        cmd.arg("sync");
    } else {
        cmd.args(["init", "-y"]);
    }
    cmd.current_dir(path)
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    let out = tokio::time::timeout(Duration::from_secs(120), cmd.output())
        .await
        .map_err(|_| "indexing took over 120s".to_string())?
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    Ok(())
}

fn extract_created_task(val: &Value) -> Result<Task, OrchestratorError> {
    if val.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        let err = val
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("failed to create task");
        return Err(OrchestratorError::Message(err.to_string()));
    }
    let task_val = val
        .get("task")
        .ok_or_else(|| OrchestratorError::Message("missing task in store response".to_string()))?;
    Ok(serde_json::from_value(task_val.clone())?)
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        s.to_string()
    } else {
        chars[chars.len() - max_chars..].iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::process::Command as StdCommand;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use async_trait::async_trait;
    use magi_runners::RunResult;
    use tempfile::TempDir;

    fn git(dir: &Path, args: &[&str]) -> String {
        let out = StdCommand::new("git")
            .args(args)
            .current_dir(dir)
            .output()
            .expect("git invocation failed");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn init_repo(dir: &Path) -> PathBuf {
        let repo = dir.join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        git(&repo, &["init", "-b", "main"]);
        git(&repo, &["config", "user.email", "t@t"]);
        git(&repo, &["config", "user.name", "t"]);
        std::fs::write(repo.join("README.md"), "base\n").unwrap();
        git(&repo, &["add", "-A"]);
        git(&repo, &["commit", "-m", "init"]);
        repo
    }

    fn make_say_capture() -> (SayFn, Arc<Mutex<Vec<(String, String)>>>) {
        let logs = Arc::new(Mutex::new(Vec::new()));
        let logs_cb = Arc::clone(&logs);
        let say: SayFn = Arc::new(move |level: &str, msg: &str| {
            logs_cb
                .lock()
                .unwrap()
                .push((level.to_string(), msg.to_string()));
        });
        (say, logs)
    }

    fn make_ask_answers(answers: Vec<&str>) -> AskFn {
        let queue: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(
            answers.into_iter().map(str::to_string).collect(),
        ));
        Arc::new(move |_prompt: String| {
            let q = Arc::clone(&queue);
            Box::pin(async move { q.lock().unwrap().pop_front().unwrap_or_default() })
        })
    }

    type RunnerHandler =
        dyn Fn(usize, &str, &Path, &Path, Option<&str>) -> Result<RunResult, RunnerError>
            + Send
            + Sync;

    struct FakeRunner {
        name: String,
        calls: AtomicUsize,
        handler: Arc<RunnerHandler>,
    }

    impl FakeRunner {
        fn new<F>(name: &str, handler: F) -> Self
        where
            F: Fn(usize, &str, &Path, &Path, Option<&str>) -> Result<RunResult, RunnerError>
                + Send
                + Sync
                + 'static,
        {
            Self {
                name: name.to_string(),
                calls: AtomicUsize::new(0),
                handler: Arc::new(handler),
            }
        }
    }

    #[async_trait]
    impl Runner for FakeRunner {
        fn name(&self) -> &str {
            &self.name
        }

        async fn run(
            &self,
            prompt: &str,
            cwd: &Path,
            mcp_config: &Path,
            _on_event: OnEvent,
            resume: Option<&str>,
            _timeout: Duration,
        ) -> Result<RunResult, RunnerError> {
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            (self.handler)(idx, prompt, cwd, mcp_config, resume)
        }
    }

    #[tokio::test]
    async fn test_orchestrator_gate_resume_and_merge() {
        let dir = TempDir::new().unwrap();
        let repo = init_repo(dir.path());
        let db_path = repo.join(".harness").join("harness.db");
        std::fs::create_dir_all(db_path.parent().unwrap()).unwrap();

        let store_for_runner = Store::open(&db_path).unwrap();
        let agent = "claude";
        let task_id_holder = Arc::new(Mutex::new(0_i64));
        let task_id_runner = Arc::clone(&task_id_holder);

        let fake = Arc::new(FakeRunner::new(agent, move |round, _prompt, cwd, mcp_cfg, resume| {
            assert!(mcp_cfg.exists(), "mcp config file should exist");
            let tid = *task_id_runner.lock().unwrap();
            if round == 0 {
                assert_eq!(resume, None);
                let up = store_for_runner
                    .post_update(tid, agent, "starting plan", Some("plan"))
                    .unwrap();
                assert_eq!(up["ok"], true);
                let req = store_for_runner
                    .request_input(tid, agent, "approve plan?", None)
                    .unwrap();
                assert_eq!(req["ok"], true);
                Ok(RunResult {
                    ok: true,
                    session_id: Some("sess-1".to_string()),
                    ..Default::default()
                })
            } else {
                assert_eq!(resume, Some("sess-1"));
                let msgs = store_for_runner.read_messages(agent).unwrap();
                assert_eq!(msgs.len(), 1);
                assert!(msgs[0].body.contains("approve"));
                assert!(msgs[0].body.contains("looks good"));

                std::fs::write(cwd.join("feature.py"), "def greet():\n    return 'hi'\n").unwrap();
                git(cwd, &["add", "-A"]);
                git(cwd, &["commit", "-m", "add feature.py"]);

                let (_, branch) = WorktreeManager::name(agent, tid);
                let done = store_for_runner
                    .mark_done(tid, agent, &branch, "added feature.py")
                    .unwrap();
                assert_eq!(done["ok"], true);
                Ok(RunResult {
                    ok: true,
                    session_id: Some("sess-1".to_string()),
                    ..Default::default()
                })
            }
        }));

        let mut runners: HashMap<String, Arc<dyn Runner>> = HashMap::new();
        runners.insert(agent.to_string(), fake);

        let (say, _logs) = make_say_capture();
        let ask = make_ask_answers(vec!["approve: looks good", "y"]);

        let orch = Orchestrator::new(
            repo.clone(),
            db_path,
            PathBuf::from("magi-mcp"),
            runners,
            say,
            ask,
            Duration::from_secs(60),
            None,
        )
        .unwrap();
        orch.start().await.unwrap();

        let created = orch
            .store()
            .create_task("Add feature.py", "Implement greet", None)
            .unwrap();
        let task_id = created["task"]["id"].as_i64().unwrap();
        *task_id_holder.lock().unwrap() = task_id;

        let final_task = orch.run_task(task_id, agent).await.unwrap();
        assert_eq!(final_task.status, "done");
        assert_eq!(final_task.review.as_deref(), Some("merged"));
        assert!(repo.join("feature.py").exists(), "feature.py should be merged into main");
        assert!(
            orch.worktree_manager().list().await.unwrap().is_empty(),
            "worktree should be cleaned up after merge"
        );
    }

    /// A goal with one building step whose agent writes `README.md` and finishes. Each answer is for one merge question.
    /// `first` runs in the first round, before the agent finishes.
    fn goal_with_one_step<F>(answers: Vec<&str>, first: F) -> (TempDir, PathBuf, Orchestrator, i64, i64)
    where
        F: Fn(&Path) + Send + Sync + 'static,
    {
        let dir = TempDir::new().unwrap();
        let repo = init_repo(dir.path());
        let db_path = repo.join(".harness").join("harness.db");
        std::fs::create_dir_all(db_path.parent().unwrap()).unwrap();
        let store = Store::open(&db_path).unwrap();
        store.init().unwrap();
        store.set_meta("auto_codegraph", "false").unwrap();
        let goal = store.create_task("goal", "", None).unwrap()["task"]["id"].as_i64().unwrap();
        let step = store.create_task("Write the readme", "", Some(goal)).unwrap()["task"]["id"].as_i64().unwrap();

        let agent_repo = repo.clone();
        let fake = Arc::new(FakeRunner::new("claude", move |round, prompt, cwd, _, _| {
            if round == 0 {
                std::fs::write(cwd.join("README.md"), "from the agent\n").unwrap();
                git(cwd, &["commit", "-am", "readme"]);
                first(&agent_repo);
            } else {
                // The retry is told why, and finds its earlier work.
                assert!(prompt.contains("not merged"), "reason missing: {prompt}");
                assert_eq!(std::fs::read_to_string(cwd.join("README.md")).unwrap().trim(), "from the agent");
                git(cwd, &["merge", "-X", "ours", "-m", "resolve", "main"]);
            }
            let (_, branch) = WorktreeManager::name("claude", step);
            assert_eq!(store.mark_done(step, "claude", &branch, "wrote it").unwrap()["ok"], true);
            assert_eq!(store.get_task(goal).unwrap().unwrap().status, "open", "goal done before the merge");
            Ok(RunResult { ok: true, ..Default::default() })
        }));
        let mut runners: HashMap<String, Arc<dyn Runner>> = HashMap::new();
        runners.insert("claude".to_string(), fake);
        let (say, _logs) = make_say_capture();
        let orch = Orchestrator::new(
            repo.clone(),
            db_path,
            PathBuf::from("magi-mcp"),
            runners,
            say,
            make_ask_answers(answers),
            Duration::from_secs(60),
            None,
        )
        .unwrap();
        (dir, repo, orch, goal, step)
    }

    /// The refused step is blocked with its goal open, and a retry merges it and finishes both.
    async fn refused_then_retried(orch: &Orchestrator, repo: &Path, goal: i64, step: i64, review: &str) {
        let status = |id| orch.store().get_task(id).unwrap().unwrap().status;
        let refused = orch.run_task(step, "claude").await.unwrap();
        assert_eq!((refused.status.as_str(), refused.review.as_deref()), ("blocked", Some(review)));
        assert!(refused.pending_question.unwrap().contains("agent/claude-"), "branch missing from the reason");
        assert_eq!(status(goal), "open");

        orch.store().decide(step, "retry", None).unwrap();
        let merged = orch.run_task(step, "claude").await.unwrap();
        assert_eq!((merged.status.as_str(), merged.review.as_deref()), ("done", Some("merged")));
        assert_eq!(status(goal), "done");
        assert_eq!(std::fs::read_to_string(repo.join("README.md")).unwrap().trim(), "from the agent");
    }

    #[tokio::test]
    async fn a_merge_conflict_blocks_the_step_until_a_retry_merges() {
        let (_dir, repo, orch, goal, step) = goal_with_one_step(vec!["y", "y"], |repo| {
            std::fs::write(repo.join("README.md"), "from someone else\n").unwrap();
            git(repo, &["commit", "-am", "other"]);
        });
        refused_then_retried(&orch, &repo, goal, step, "conflict").await;
    }

    #[tokio::test]
    async fn a_declined_merge_blocks_the_step_until_a_retry_merges() {
        let (_dir, repo, orch, goal, step) = goal_with_one_step(vec!["n", "y"], |_| {});
        // The merge question follows even with the checks switched off.
        orch.store().set_meta("strict_gate", "false").unwrap();
        refused_then_retried(&orch, &repo, goal, step, "declined").await;
    }

    #[tokio::test]
    async fn answer_given_mid_run_resumes_and_overrides_reach_the_agent() {
        let dir = TempDir::new().unwrap();
        let repo = init_repo(dir.path());
        let db_path = repo.join(".harness").join("harness.db");
        std::fs::create_dir_all(db_path.parent().unwrap()).unwrap();
        let store = Store::open(&db_path).unwrap();
        store.init().unwrap();
        let task_id = store.create_task("goal", "desc", None).unwrap()["task"]["id"]
            .as_i64()
            .unwrap();
        store
            .send_message("user", "claude", "use tabs", Some(task_id))
            .unwrap();

        let agent_store = store.clone();
        let fake = Arc::new(FakeRunner::new("claude", move |round, prompt, _, _, _| {
            if round == 0 {
                assert!(prompt.contains("use tabs"), "override missing: {prompt}");
                agent_store
                    .request_input(task_id, "claude", "ok?", None)
                    .unwrap();
                agent_store.decide(task_id, "approve", None).unwrap();
            } else {
                assert!(prompt.contains("The user decided: approve"));
                agent_store.mark_done(task_id, "claude", "", "done").unwrap();
            }
            Ok(RunResult { ok: true, ..Default::default() })
        }));
        let mut runners: HashMap<String, Arc<dyn Runner>> = HashMap::new();
        runners.insert("claude".to_string(), fake);
        let (say, _logs) = make_say_capture();
        let orch = Orchestrator::new(
            repo,
            db_path,
            PathBuf::from("magi-mcp"),
            runners,
            say,
            make_ask_answers(vec![]),
            Duration::from_secs(60),
            None,
        )
        .unwrap();
        assert_eq!(orch.run_task(task_id, "claude").await.unwrap().status, "done");
    }

    /// Hangs on its first run, like a looping agent, and finishes on the next one.
    struct LoopingRunner {
        store: Store,
        task_id: i64,
        calls: AtomicUsize,
    }

    #[async_trait]
    impl Runner for LoopingRunner {
        fn name(&self) -> &str {
            "claude"
        }

        fn resumes(&self) -> bool {
            true
        }

        async fn run(
            &self,
            prompt: &str,
            _cwd: &Path,
            _mcp_config: &Path,
            on_event: OnEvent,
            resume: Option<&str>,
            _timeout: Duration,
        ) -> Result<RunResult, RunnerError> {
            if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                on_event(&serde_json::json!({ "session_id": "sess-loop" }));
                let note = serde_json::to_string(&Nudge { note: "use npm ci".into() })?;
                self.store.set_meta(&nudge_key(self.task_id), &note).unwrap();
                std::future::pending::<()>().await;
            }
            assert_eq!(resume, Some("sess-loop"));
            assert!(prompt.contains("use npm ci"), "{prompt}");
            self.store.mark_done(self.task_id, "claude", "", "done").unwrap();
            Ok(RunResult { ok: true, ..Default::default() })
        }
    }

    #[tokio::test]
    async fn a_nudge_stops_the_run_and_resumes_it_with_the_note() {
        let dir = TempDir::new().unwrap();
        let repo = init_repo(dir.path());
        let db_path = repo.join(".harness").join("harness.db");
        std::fs::create_dir_all(db_path.parent().unwrap()).unwrap();
        let store = Store::open(&db_path).unwrap();
        store.init().unwrap();
        let task_id = store.create_task("goal", "", None).unwrap()["task"]["id"].as_i64().unwrap();
        // Left over from an earlier run: it must not interrupt this one.
        store.set_meta(&nudge_key(task_id), r#"{"note":"stale"}"#).unwrap();

        let mut runners: HashMap<String, Arc<dyn Runner>> = HashMap::new();
        let looping = LoopingRunner { store, task_id, calls: AtomicUsize::new(0) };
        runners.insert("claude".to_string(), Arc::new(looping));
        let (say, _logs) = make_say_capture();
        let orch = Orchestrator::new(
            repo,
            db_path,
            PathBuf::from("magi-mcp"),
            runners,
            say,
            make_ask_answers(vec![]),
            Duration::from_secs(60),
            None,
        )
        .unwrap();
        let run = tokio::time::timeout(Duration::from_secs(30), orch.run_task(task_id, "claude"));
        assert_eq!(run.await.expect("nudge never arrived").unwrap().status, "done");
    }

    #[test]
    fn answers_may_contain_colons() {
        let opts = vec!["use a: b".to_string(), "no".to_string()];
        assert_eq!(parse_answer("use a: b", &opts), Some((opts[0].clone(), None)));
        assert_eq!(
            parse_answer("no: later", &opts),
            Some(("no".to_string(), Some("later".to_string())))
        );
        assert_eq!(parse_answer("maybe", &opts), None);
    }

    #[tokio::test]
    async fn test_low_power_lockdown() {
        let dir = TempDir::new().unwrap();
        let repo = init_repo(dir.path());
        let db_path = repo.join(".harness").join("harness.db");
        std::fs::create_dir_all(db_path.parent().unwrap()).unwrap();

        let store_for_runner = Store::open(&db_path).unwrap();
        let task_id_holder = Arc::new(Mutex::new(0_i64));
        let task_id_runner = Arc::clone(&task_id_holder);

        let fake = Arc::new(FakeRunner::new(
            "claude",
            move |_round, _prompt, _cwd, _mcp_cfg, _resume| {
                let tid = *task_id_runner.lock().unwrap();
                let done = store_for_runner
                    .mark_done(tid, "claude", "", "completed without branch")
                    .unwrap();
                assert_eq!(done["ok"], true);
                Ok(RunResult {
                    ok: true,
                    ..Default::default()
                })
            },
        ));

        let mut runners: HashMap<String, Arc<dyn Runner>> = HashMap::new();
        runners.insert("claude".to_string(), fake);

        let (say, _logs) = make_say_capture();
        let ask = make_ask_answers(vec![]);

        let orch = Orchestrator::new(
            repo,
            db_path,
            PathBuf::from("magi-mcp"),
            runners,
            say,
            ask,
            Duration::from_secs(60),
            None,
        )
        .unwrap();
        orch.start().await.unwrap();

        let created = orch.store().create_task("Locked task", "desc", None).unwrap();
        let task_id = created["task"]["id"].as_i64().unwrap();
        *task_id_holder.lock().unwrap() = task_id;

        orch.store().set_power_mode("low_power").unwrap();
        let err = orch.run_task(task_id, "claude").await.unwrap_err();
        assert!(matches!(err, OrchestratorError::Locked(_)));
        assert_eq!(
            orch.store().get_task(task_id).unwrap().unwrap().status,
            "open"
        );

        orch.store().set_power_mode("normal").unwrap();
        let res = orch.run_task(task_id, "claude").await.unwrap();
        assert_eq!(res.status, "done");
    }

    #[tokio::test]
    async fn test_auto_failover_on_limit() {
        let dir = TempDir::new().unwrap();
        let repo = init_repo(dir.path());
        let db_path = repo.join(".harness").join("harness.db");
        std::fs::create_dir_all(db_path.parent().unwrap()).unwrap();

        let fake = Arc::new(FakeRunner::new(
            "claude",
            |_round, _prompt, _cwd, _mcp_cfg, _resume| {
                Ok(RunResult {
                    ok: false,
                    stderr: "Error 429: rate limit exceeded".to_string(),
                    returncode: Some(1),
                    ..Default::default()
                })
            },
        ));

        let mut runners: HashMap<String, Arc<dyn Runner>> = HashMap::new();
        runners.insert("claude".to_string(), fake);

        let (say, logs) = make_say_capture();
        let ask = make_ask_answers(vec![]);

        let orch = Orchestrator::new(
            repo,
            db_path,
            PathBuf::from("magi-mcp"),
            runners,
            say,
            ask,
            Duration::from_secs(60),
            None,
        )
        .unwrap();
        orch.start().await.unwrap();

        let created = orch.store().create_task("Rate limited", "desc", None).unwrap();
        let task_id = created["task"]["id"].as_i64().unwrap();

        let final_task = orch.run_task(task_id, "claude").await.unwrap();
        assert_eq!(final_task.status, "blocked");
        assert_eq!(orch.store().get_power_mode().unwrap(), "low_power");

        let logged = logs.lock().unwrap();
        assert!(
            logged
                .iter()
                .any(|(lvl, msg)| lvl == "warn" && msg.contains("ROUTING TO BACKUP POWER")),
            "expected ROUTING TO BACKUP POWER warning in logs: {logged:?}"
        );
    }
}
