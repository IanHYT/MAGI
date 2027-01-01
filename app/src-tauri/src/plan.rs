//! Run mode, and editing a plan before it starts.

use super::*;
use magi_runners::ChatMessage;

/// "ask" (default): approve the plan, then each agent start and each merge.
/// "review": approve the plan and each merge. "auto": neither plan nor start nor clean merge.
pub(crate) fn run_mode(store: &Store) -> String {
    match store.get_meta("run_mode").ok().flatten().as_deref() {
        Some("review") => "review",
        Some("auto") => "auto",
        _ => "ask",
    }
    .to_string()
}

#[tauri::command]
pub(crate) fn set_run_mode(
    app: AppHandle,
    state: State<'_, AppState>,
    mode: String,
) -> Result<Value, String> {
    if !["ask", "review", "auto"].contains(&mode.as_str()) {
        return Err(format!("invalid run mode: {mode}"));
    }
    let (repo, _db, store) = state.ctx_clone()?;
    store.set_meta("run_mode", &mode).map_err(|e| e.to_string())?;
    emit_state(&app, &repo, &store, &state.usage);
    Ok(json!({ "ok": true, "run_mode": mode }))
}

/// The user's choice of agent and model for each kind of work.
pub(crate) fn task_routes(store: &Store) -> magi_runners::routing::Routes {
    magi_runners::load_routes(store.get_meta("task_routes").ok().flatten().as_deref())
}

/// `choice` is "" (planner decides), an agent, or "agent:strength".
#[tauri::command]
pub(crate) fn set_task_route(
    app: AppHandle,
    state: State<'_, AppState>,
    kind: String,
    choice: String,
) -> Result<(), String> {
    let (repo, _db, store) = state.ctx_clone()?;
    let mut routes = task_routes(&store);
    magi_runners::set_route(&mut routes, &kind, &choice)?;
    let saved = serde_json::to_string(&routes).map_err(|e| e.to_string())?;
    store.set_meta("task_routes", &saved).map_err(|e| e.to_string())?;
    emit_state(&app, &repo, &store, &state.usage);
    Ok(())
}

#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct PlanStep {
    title: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    agent: String,
    #[serde(default)]
    strength: String,
    #[serde(default)]
    why: String,
    #[serde(default)]
    kind: String,
}

impl PlanStep {
    /// Anything unknown falls back, because a model may have written it.
    fn assignment(&self) -> Assignment<'_> {
        Assignment {
            agent: magi_runners::agent_named(&self.agent).map_or("claude", |a| a.id),
            strength: if matches!(self.strength.as_str(), "light" | "heavy") { &self.strength } else { "medium" },
            kind: if magi_runners::known_kind(&self.kind) { &self.kind } else { "" },
        }
    }

    fn stored_description(&self) -> String {
        let mut out = self.description.trim().to_string();
        if !self.why.trim().is_empty() {
            out.push_str(&format!("\nWhy: {}", self.why.trim().replace('\n', " ")));
        }
        out
    }
}

/// Subtasks of a goal that nothing has started: the only ones a plan edit may replace.
fn pending_steps(state: &AppState, store: &Store, parent_id: i64) -> Result<Vec<magi_core::db::Task>, String> {
    let running = state
        .running_tasks
        .lock()
        .map_err(|_| "task list unavailable".to_string())?;
    let children = store
        .list_tasks(None, Some(parent_id))
        .map_err(|e| e.to_string())?;
    Ok(children
        .into_iter()
        .filter(|c| c.status == "open" && c.owner_agent.is_none() && !running.contains_key(&c.id))
        .collect())
}

fn replace_pending(
    state: &AppState,
    store: &Store,
    parent_id: i64,
    steps: &[PlanStep],
) -> Result<(), String> {
    let pending = pending_steps(state, store, parent_id)?;
    let total = store
        .list_tasks(None, Some(parent_id))
        .map_err(|e| e.to_string())?
        .len();
    // Check everything before deleting anything.
    if pending.is_empty() {
        return Err("this plan has already started".to_string());
    }
    if steps.is_empty() {
        return Err("a plan needs at least one step".to_string());
    }
    if total - pending.len() + steps.len() > 6 {
        return Err("a goal can hold 6 steps at most".to_string());
    }
    if steps.iter().any(|s| s.title.trim().is_empty()) {
        return Err("every step needs a title".to_string());
    }
    for old in pending {
        store.delete_task_tree(old.id).map_err(|e| e.to_string())?;
    }
    for step in steps {
        let res = store
            .create_step(step.title.trim(), &step.stored_description(), Some(parent_id), step.assignment())
            .map_err(|e| e.to_string())?;
        if res.get("ok").and_then(|v| v.as_bool()) != Some(true) {
            return Err(res["error"].as_str().unwrap_or("could not save a step").to_string());
        }
    }
    Ok(())
}

#[tauri::command]
pub(crate) fn save_plan(
    app: AppHandle,
    state: State<'_, AppState>,
    parent_id: i64,
    steps: Vec<PlanStep>,
) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    replace_pending(&state, &store, parent_id, &steps)?;
    emit_state(&app, &repo, &store, &state.usage);
    Ok(json!({ "ok": true }))
}

#[derive(serde::Deserialize)]
struct Revision {
    #[serde(default)]
    note: String,
    steps: Vec<PlanStep>,
}

/// The first JSON object in a model reply, ignoring fences and chatter around it.
fn parse_revision(raw: &str) -> Option<Revision> {
    let end = raw.rfind('}')?;
    raw.match_indices('{')
        .find_map(|(start, _)| serde_json::from_str(raw.get(start..=end)?).ok())
}

/// Rewrite the not-yet-started steps from the user's plain-language feedback.
#[tauri::command]
pub(crate) async fn revise_plan(
    app: AppHandle,
    state: State<'_, AppState>,
    parent_id: i64,
    feedback: String,
    plan: String,
) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    if pending_steps(&state, &store, parent_id)?.is_empty() {
        return Err("this plan has already started".to_string());
    }
    let goal = store
        .get_task(parent_id)
        .map_err(|e| e.to_string())?
        .ok_or("goal not found")?
        .title;
    let prompt = format!(
        "You revise a delegation plan for a multi-agent coding harness before it starts.\n\
        Goal: {goal}\n\nCurrent steps, as JSON. 'number' is what the user calls each step:\n{plan}\n\n\
        User feedback: {feedback}\n\n\
        Apply exactly what the feedback asks and leave every other step unchanged, word for word. \
        'strength' picks the model: light (fastest), medium, heavy (strongest). \
        'agent' is 'claude' or 'antigravity'. 'kind' is 'build', 'modelling', 'creative', 'test', 'docs' or 'scout'; \
        'test' steps start after all the others finish. If the user says something needs no testing, remove that \
        testing from the steps and do not add it back.\n\
        Reply ONLY with a JSON object: {{\"note\": \"one or two sentences saying what you changed, or why you changed nothing\", \
        \"steps\": [{{\"title\": \"\", \"description\": \"\", \"agent\": \"\", \"strength\": \"\", \"kind\": \"\", \"why\": \"\"}}]}}"
    );
    let mut reply = None;
    if coordinator_mode(&store) == "claude" {
        reply = run_claude_text(&prompt, "sonnet", 120, &state.usage).await;
    }
    let reply = match reply {
        Some(r) => r,
        None => {
            let router = BackupPowerRouter::new(Some(resolve_providers(&repo, &store)));
            let messages = [ChatMessage {
                role: "user".to_string(),
                content: format!("{prompt} /no_think"),
            }];
            router
                .chat(&messages, None, 4096, Duration::from_secs(300))
                .await
                .map_err(|e| e.to_string())?
                .1
        }
    };
    let revision = parse_revision(&reply)
        .ok_or("the planner's reply was not a usable plan; nothing changed")?;
    replace_pending(&state, &store, parent_id, &revision.steps)?;
    emit_state(&app, &repo, &store, &state.usage);
    Ok(json!({ "ok": true, "note": revision.note }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_revision_reads_a_fenced_reply() {
        let r = parse_revision("Sure {not json}\n```json\n{\"note\":\"n\",\"steps\":[{\"title\":\"t\",\"strength\":\"heavy\",\"kind\":\"modelling\",\"why\":\"a\\nb\"}]}\n```").unwrap();
        assert_eq!(r.note, "n");
        assert_eq!(r.steps[0].stored_description(), "\nWhy: a b");
        let plan = r.steps[0].assignment();
        assert_eq!((plan.agent, plan.strength, plan.kind), ("claude", "heavy", "modelling"));
        assert!(parse_revision("no plan here").is_none());
    }
}
