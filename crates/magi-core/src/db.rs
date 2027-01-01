use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use rusqlite::types::Value as SqlValue;
use rusqlite::{params, params_from_iter, Connection, OptionalExtension, Row};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::CoreError;

pub const MAX_TURNS: i64 = 10;
pub const MAX_PING_PONG: i64 = 3;
pub const MAX_DEPTH: i64 = 3;
pub const MAX_CHILDREN: i64 = 6;

pub const USER: &str = "user";
pub const TERMINAL: &[&str] = &["done", "cancelled"];

const NOW_SQL: &str = "strftime('%Y-%m-%dT%H:%M:%fZ','now')";

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS tasks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  parent_id INTEGER REFERENCES tasks(id),
  depth INTEGER NOT NULL DEFAULT 0,
  title TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'open'
    CHECK (status IN ('open','in_progress','needs_input','blocked','done','cancelled')),
  owner_agent TEXT,
  branch_name TEXT,
  summary TEXT,
  pending_question TEXT,
  pending_options TEXT,
  decision TEXT,
  decision_note TEXT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE IF NOT EXISTS task_updates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER NOT NULL REFERENCES tasks(id),
  agent_id TEXT NOT NULL,
  stage TEXT,
  summary TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  from_agent TEXT NOT NULL,
  to_agent TEXT NOT NULL,
  task_id INTEGER,
  body TEXT NOT NULL,
  read_at TEXT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
-- A goal nobody owns finishes when its last subtask does. It stays claimable until then.
-- Scouting alone never finishes it: the planner still has to plan the build.
DROP TRIGGER IF EXISTS roll_up_parent;
CREATE TRIGGER roll_up_parent AFTER UPDATE OF status ON tasks
WHEN NEW.status IN ('done','cancelled') AND NEW.parent_id IS NOT NULL
BEGIN
  UPDATE tasks SET
    status = CASE WHEN EXISTS (SELECT 1 FROM tasks WHERE parent_id = NEW.parent_id AND status = 'done')
             THEN 'done' ELSE 'cancelled' END,
    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')
  WHERE id = NEW.parent_id AND owner_agent IS NULL AND status = 'open'
    AND NOT EXISTS (SELECT 1 FROM tasks WHERE parent_id = NEW.parent_id AND status NOT IN ('done','cancelled'))
    AND (EXISTS (SELECT 1 FROM tasks WHERE parent_id = NEW.parent_id AND title NOT LIKE 'scout%' AND title NOT LIKE 'recon%')
         OR NOT EXISTS (SELECT 1 FROM tasks WHERE parent_id = NEW.parent_id AND status = 'done'));
END;
-- Settle goals saved before the trigger existed.
UPDATE tasks SET status = status WHERE parent_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_messages_inbox ON messages(to_agent, read_at);
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
-- Every line of every run, so the trees and BALTHASAR read the same history after a restart.
CREATE TABLE IF NOT EXISTS run_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER NOT NULL,
  level TEXT NOT NULL,
  msg TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_run_events_task ON run_events(task_id, id);
CREATE TABLE IF NOT EXISTS agent_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER REFERENCES tasks(id),
  agent_id TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'running',
  turns INTEGER NOT NULL DEFAULT 0,
  ping_pongs INTEGER NOT NULL DEFAULT 0,
  started_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  ended_at TEXT
);
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub max_turns: i64,
    pub max_ping_pong: i64,
    pub max_depth: i64,
    pub max_children: i64,
}

impl Limits {
    pub fn from_env() -> Self {
        Self {
            max_turns: env_i64("HARNESS_MAX_TURNS", MAX_TURNS),
            max_ping_pong: env_i64("HARNESS_MAX_PING_PONG", MAX_PING_PONG),
            max_depth: env_i64("HARNESS_MAX_DEPTH", MAX_DEPTH),
            max_children: env_i64("HARNESS_MAX_CHILDREN", MAX_CHILDREN),
        }
    }
}

impl Default for Limits {
    fn default() -> Self {
        Self::from_env()
    }
}

fn env_i64(key: &str, default: i64) -> i64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(default)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Task {
    pub id: i64,
    pub parent_id: Option<i64>,
    pub depth: i64,
    pub title: String,
    pub description: String,
    pub status: String,
    pub owner_agent: Option<String>,
    pub branch_name: Option<String>,
    pub summary: Option<String>,
    pub pending_question: Option<String>,
    pub pending_options: Option<String>,
    pub decision: Option<String>,
    pub decision_note: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    /// 'pending' from the agent finishing until MAGI has checked and merged the work, then how that ended:
    /// 'merged' or 'empty' when the task is done, 'failed', 'conflict' or 'declined' when it was not merged.
    #[serde(default)]
    pub review: Option<String>,
    /// Who the plan gave this to, how strong a model, and what kind of work it is. Unset on goals and on
    /// tasks nobody planned. `owner_agent` is who really ran it.
    #[serde(default)]
    pub agent: Option<String>,
    #[serde(default)]
    pub strength: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    /// The steps this task goes through, in order. The tree draws these and nothing else.
    pub stages: Vec<String>,
}

impl Task {
    /// The agent has finished, but the work is not checked and merged yet.
    pub fn in_review(&self) -> bool {
        self.status == "in_progress" && self.review.as_deref() == Some("pending")
    }

    pub fn planned_agent(&self) -> &str {
        self.agent.as_deref().unwrap_or("claude")
    }

    pub fn planned_strength(&self) -> &str {
        self.strength.as_deref().unwrap_or("medium")
    }

    /// Whether this starts only after the building is finished, and works on top of it. A step with no
    /// kind goes by agent: before kinds existed Antigravity only tested.
    pub fn waits_for_builds(&self) -> bool {
        if is_scout(&self.title) {
            return false;
        }
        match self.kind.as_deref() {
            Some("test") => true,
            Some("build" | "modelling" | "creative" | "scout") => false,
            _ => [&self.agent, &self.owner_agent].iter().any(|a| a.as_deref() == Some("antigravity")),
        }
    }
}

/// What a plan decides about a step, besides its text.
#[derive(Debug, Clone, Copy, Default)]
pub struct Assignment<'a> {
    pub agent: &'a str,
    pub strength: &'a str,
    /// Empty when the planner gave none.
    pub kind: &'a str,
}

/// Reads the `[agent: X | strength: Y | kind: Z]` line that held the assignment before it had columns.
/// Returns agent, strength, kind, and the description without that line.
fn parse_old_tag(description: &str) -> Option<(String, String, Option<String>, String)> {
    let (tag, rest) = description.strip_prefix("[agent:")?.split_once(']')?;
    let mut parts = tag.split('|');
    let agent = parts.next()?.trim().to_lowercase();
    let (mut strength, mut kind) = ("medium".to_string(), None);
    for part in parts {
        match part.split_once(':') {
            Some((key, value)) if key.trim() == "strength" => strength = value.trim().to_lowercase(),
            Some((key, value)) if key.trim() == "kind" => kind = Some(value.trim().to_lowercase()),
            _ => {}
        }
    }
    // Nothing runs agents on the local model; those steps always went to Claude's lightest.
    let (agent, strength) = if agent == "local" { ("claude".to_string(), "light".to_string()) } else { (agent, strength) };
    Some((agent, strength, kind, rest.strip_prefix('\n').unwrap_or(rest).to_string()))
}

/// Read-only look-around tasks, by the title the planner is told to use.
fn is_scout(title: &str) -> bool {
    let title = title.trim_start().to_lowercase();
    title.starts_with("scout") || title.starts_with("recon")
}

/// Scouts only look, so there is nothing of theirs to review, test or merge.
fn stages_for(title: &str) -> Vec<String> {
    let looks_only = is_scout(title);
    let all = ["GATE", "WORKTREE", "AGENT RUN", "REVIEW", "TESTS", "MERGE"];
    all[..if looks_only { 3 } else { all.len() }].iter().map(|s| s.to_string()).collect()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Message {
    pub id: i64,
    pub from_agent: String,
    pub to_agent: String,
    pub task_id: Option<i64>,
    pub body: String,
    pub read_at: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskUpdate {
    pub id: i64,
    pub task_id: i64,
    pub agent_id: String,
    pub stage: Option<String>,
    pub summary: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RunEvent {
    pub task_id: i64,
    pub level: String,
    pub msg: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentRun {
    pub id: i64,
    pub task_id: Option<i64>,
    pub agent_id: String,
    pub status: String,
    pub turns: i64,
    pub ping_pongs: i64,
    pub started_at: String,
    pub ended_at: Option<String>,
}

#[derive(Clone)]
pub struct Store {
    path: PathBuf,
    conn: Arc<Mutex<Connection>>,
    limits: Arc<Limits>,
}

impl std::fmt::Debug for Store {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Store")
            .field("path", &self.path)
            .field("limits", &self.limits)
            .finish()
    }
}

impl Store {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        Self::open_with_limits(path, Limits::from_env())
    }

    pub fn open_with_limits(path: impl AsRef<Path>, limits: Limits) -> Result<Self, CoreError> {
        let path_buf = path.as_ref().to_path_buf();
        let conn = Connection::open(&path_buf)?;
        conn.execute_batch("PRAGMA busy_timeout=30000;")?;
        Ok(Self {
            path: path_buf,
            conn: Arc::new(Mutex::new(conn)),
            limits: Arc::new(limits),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn limits(&self) -> Limits {
        *self.limits
    }

    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = Arc::new(limits);
        self
    }

    pub fn init(&self) -> Result<(), CoreError> {
        let conn = self.conn.lock().map_err(|_| CoreError::LockPoisoned)?;
        conn.execute_batch("PRAGMA busy_timeout=30000; PRAGMA journal_mode=WAL;")?;
        conn.execute_batch(SCHEMA)?;
        drop(conn);
        // Older databases lack these columns. The app and its agents' servers can open one at the
        // same moment, so the checks and the changes share a transaction.
        self.tx(|conn| {
            let known = |column: &str| {
                conn.query_row("SELECT COUNT(*) FROM pragma_table_info('tasks') WHERE name=?1", [column], |r| r.get::<_, i64>(0))
            };
            if known("review")? == 0 {
                conn.execute_batch("ALTER TABLE tasks ADD COLUMN review TEXT;")?;
            }
            if known("agent")? == 0 {
                conn.execute_batch(
                    "ALTER TABLE tasks ADD COLUMN agent TEXT; ALTER TABLE tasks ADD COLUMN strength TEXT; ALTER TABLE tasks ADD COLUMN kind TEXT;",
                )?;
                let tagged: Vec<(i64, String)> = conn
                    .prepare("SELECT id, description FROM tasks WHERE description LIKE '[agent:%'")?
                    .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
                    .collect::<Result<_, _>>()?;
                for (id, description) in tagged {
                    if let Some((agent, strength, kind, text)) = parse_old_tag(&description) {
                        conn.execute(
                            "UPDATE tasks SET agent=?1, strength=?2, kind=?3, description=?4 WHERE id=?5",
                            params![agent, strength, kind, text, id],
                        )?;
                    }
                }
            }
            Ok(())
        })
    }

    fn tx<F, T>(&self, f: F) -> Result<T, CoreError>
    where
        F: FnOnce(&Connection) -> Result<T, CoreError>,
    {
        let conn = self.conn.lock().map_err(|_| CoreError::LockPoisoned)?;
        conn.execute_batch("PRAGMA busy_timeout=30000; BEGIN IMMEDIATE;")?;
        match f(&conn) {
            Ok(val) => {
                conn.execute_batch("COMMIT;")?;
                Ok(val)
            }
            Err(err) => {
                let _ = conn.execute_batch("ROLLBACK;");
                Err(err)
            }
        }
    }

    pub fn create_task(
        &self,
        title: &str,
        description: &str,
        parent_id: Option<i64>,
    ) -> Result<Value, CoreError> {
        self.create_step(title, description, parent_id, Assignment::default())
    }

    /// `create_task` for a step of a plan, which already says who does it.
    pub fn create_step(
        &self,
        title: &str,
        description: &str,
        parent_id: Option<i64>,
        plan: Assignment<'_>,
    ) -> Result<Value, CoreError> {
        let limits = *self.limits;
        let set = |value: &str| (!value.is_empty()).then(|| value.to_string());
        self.tx(|conn| {
            let mut depth = 0_i64;
            if let Some(pid) = parent_id {
                let Some(parent) = fetch_task(conn, pid)? else {
                    return Ok(json!({"ok": false, "error": "parent task not found"}));
                };
                depth = parent.depth + 1;
                if depth > limits.max_depth {
                    return Ok(json!({
                        "ok": false,
                        "error": format!("depth cap {} reached; do this subtask yourself", limits.max_depth)
                    }));
                }
                let count: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM tasks WHERE parent_id=?1",
                    params![pid],
                    |row| row.get(0),
                )?;
                if count >= limits.max_children {
                    return Ok(json!({
                        "ok": false,
                        "error": format!("child cap {} reached for task {}", limits.max_children, pid)
                    }));
                }
            }
            conn.execute(
                "INSERT INTO tasks(title, description, parent_id, depth, agent, strength, kind) VALUES (?1,?2,?3,?4,?5,?6,?7)",
                params![title, description, parent_id, depth, set(plan.agent), set(plan.strength), set(plan.kind)],
            )?;
            let id = conn.last_insert_rowid();
            let task = fetch_task(conn, id)?;
            Ok(json!({"ok": true, "task": task}))
        })
    }

    pub fn list_tasks(
        &self,
        status: Option<&str>,
        parent_id: Option<i64>,
    ) -> Result<Vec<Task>, CoreError> {
        self.tx(|conn| {
            let mut clauses: Vec<&str> = Vec::new();
            let mut args: Vec<SqlValue> = Vec::new();
            if let Some(st) = status {
                if !st.is_empty() {
                    clauses.push("status=?");
                    args.push(SqlValue::Text(st.to_string()));
                }
            }
            if let Some(pid) = parent_id {
                clauses.push("parent_id=?");
                args.push(SqlValue::Integer(pid));
            }
            let sql = if clauses.is_empty() {
                "SELECT * FROM tasks ORDER BY id".to_string()
            } else {
                format!("SELECT * FROM tasks WHERE {} ORDER BY id", clauses.join(" AND "))
            };
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(params_from_iter(args), row_to_task)?;
            rows.collect::<Result<Vec<_>, _>>().map_err(CoreError::from)
        })
    }

    pub fn get_task(&self, task_id: i64) -> Result<Option<Task>, CoreError> {
        self.tx(|conn| fetch_task(conn, task_id))
    }

    pub fn get_meta(&self, key: &str) -> Result<Option<String>, CoreError> {
        self.tx(|conn| {
            let val: Option<String> = conn
                .query_row("SELECT value FROM meta WHERE key=?1", params![key], |row| {
                    row.get(0)
                })
                .optional()?;
            Ok(val)
        })
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<(), CoreError> {
        self.tx(|conn| {
            conn.execute(
                "INSERT INTO meta(key, value) VALUES (?1, ?2) \
                 ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                params![key, value],
            )?;
            Ok(())
        })
    }

    pub fn log_event(&self, task_id: i64, level: &str, msg: &str) -> Result<(), CoreError> {
        self.tx(|conn| {
            conn.execute(
                "INSERT INTO run_events(task_id, level, msg) VALUES (?1,?2,?3)",
                params![task_id, level, msg],
            )?;
            Ok(())
        })
    }

    /// The newest `limit` lines of one task, oldest first.
    pub fn run_events(&self, task_id: i64, limit: i64) -> Result<Vec<RunEvent>, CoreError> {
        self.tx(|conn| {
            let mut stmt = conn.prepare(
                "SELECT task_id, level, msg, created_at FROM
                   (SELECT * FROM run_events WHERE task_id=?1 ORDER BY id DESC LIMIT ?2)
                 ORDER BY id",
            )?;
            let events = stmt
                .query_map(params![task_id, limit], |row| {
                    Ok(RunEvent { task_id: row.get(0)?, level: row.get(1)?, msg: row.get(2)?, created_at: row.get(3)? })
                })?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(events)
        })
    }

    /// What one task's agents reported and said to each other, newest last. Reads nothing away from them.
    pub fn task_notes(&self, task_id: i64) -> Result<Vec<String>, CoreError> {
        self.tx(|conn| {
            let mut stmt = conn.prepare(
                "SELECT line FROM (
                   SELECT created_at, agent_id || ' reported ' || COALESCE(stage,'') || ': ' || summary AS line
                     FROM task_updates WHERE task_id=?1
                   UNION ALL
                   SELECT created_at, from_agent || ' to ' || to_agent || ': ' || body FROM messages WHERE task_id=?1
                 ) ORDER BY created_at",
            )?;
            let lines = stmt
                .query_map(params![task_id], |row| row.get(0))?
                .collect::<Result<Vec<String>, _>>()?;
            Ok(lines)
        })
    }

    /// Reads and removes a value in one step, so only one caller acts on it.
    pub fn take_meta(&self, key: &str) -> Result<Option<String>, CoreError> {
        self.tx(|conn| {
            let value = conn
                .query_row("SELECT value FROM meta WHERE key=?1", params![key], |r| r.get(0))
                .optional()?;
            conn.execute("DELETE FROM meta WHERE key=?1", params![key])?;
            Ok(value)
        })
    }

    pub fn meta_with_prefix(&self, prefix: &str) -> Result<Vec<(String, String)>, CoreError> {
        self.tx(|conn| {
            let mut stmt = conn.prepare("SELECT key, value FROM meta WHERE substr(key,1,length(?1))=?1")?;
            let rows = stmt
                .query_map(params![prefix], |row| Ok((row.get(0)?, row.get(1)?)))?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Puts an interrupted task back on the board so an agent can claim it again.
    pub fn reopen(&self, task_id: i64) -> Result<(), CoreError> {
        self.tx(|conn| {
            conn.execute(
                &format!(
                    "UPDATE tasks SET status='open', owner_agent=NULL, pending_question=NULL, pending_options=NULL,
                     decision=NULL, decision_note=NULL, review=NULL, updated_at={NOW_SQL}
                     WHERE id=?1 AND status NOT IN ('done','cancelled')"
                ),
                params![task_id],
            )?;
            conn.execute(
                &format!("UPDATE agent_runs SET status='stopped', ended_at={NOW_SQL} WHERE task_id=?1 AND status='running'"),
                params![task_id],
            )?;
            Ok(())
        })
    }

    pub fn get_power_mode(&self) -> Result<String, CoreError> {
        self.tx(|conn| {
            let val: Option<String> = conn
                .query_row(
                    "SELECT value FROM meta WHERE key='power_mode'",
                    [],
                    |row| row.get(0),
                )
                .optional()?;
            Ok(val.unwrap_or_else(|| "normal".to_string()))
        })
    }

    pub fn set_power_mode(&self, mode: &str) -> Result<String, CoreError> {
        if mode != "normal" && mode != "low_power" {
            return Err(CoreError::InvalidArgument(
                "power mode must be 'normal' or 'low_power'".to_string(),
            ));
        }
        self.tx(|conn| {
            conn.execute(
                "INSERT INTO meta(key, value) VALUES ('power_mode', ?1) \
                 ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                params![mode],
            )?;
            Ok(mode.to_string())
        })
    }

    pub fn delete_task_tree(&self, task_id: i64) -> Result<Vec<Task>, CoreError> {
        self.tx(|conn| {
            let mut stmt = conn.prepare(
                "WITH RECURSIVE sub(id) AS (
                    SELECT id FROM tasks WHERE id = ?1
                    UNION ALL
                    SELECT t.id FROM tasks t JOIN sub s ON t.parent_id = s.id
                 )
                 SELECT id FROM sub ORDER BY id DESC",
            )?;
            let ids: Vec<i64> = stmt
                .query_map(params![task_id], |row| row.get(0))?
                .collect::<Result<Vec<_>, _>>()?;
            drop(stmt);

            let mut removed = Vec::with_capacity(ids.len());
            for id in &ids {
                if let Some(t) = fetch_task(conn, *id)? {
                    removed.push(t);
                }
            }

            if !ids.is_empty() {
                for id in &ids {
                    conn.execute("DELETE FROM task_updates WHERE task_id = ?1", params![id])?;
                    conn.execute("DELETE FROM agent_runs WHERE task_id = ?1", params![id])?;
                    conn.execute("DELETE FROM messages WHERE task_id = ?1", params![id])?;
                    conn.execute("DELETE FROM run_events WHERE task_id = ?1", params![id])?;
                    conn.execute(
                        "DELETE FROM meta WHERE key IN ('nudge:' || ?1, 'proposal:' || ?1, 'prodded:' || ?1)",
                        params![id],
                    )?;
                }
                // Delete deepest first to satisfy parent_id foreign keys.
                removed.sort_by(|a, b| b.depth.cmp(&a.depth).then_with(|| b.id.cmp(&a.id)));
                for t in &removed {
                    conn.execute("DELETE FROM tasks WHERE id = ?1", params![t.id])?;
                }
            }

            Ok(removed)
        })
    }

    pub fn claim_task(&self, task_id: i64, agent_id: &str) -> Result<Value, CoreError> {
        self.tx(|conn| {
            let sql = format!(
                "UPDATE tasks SET status='in_progress', owner_agent=?1, updated_at={NOW_SQL} \
                 WHERE id=?2 AND (status='open' OR (status='in_progress' AND owner_agent=?1 AND review IS NOT 'pending'))"
            );
            let changed = conn.execute(&sql, params![agent_id, task_id])?;
            let Some(task) = fetch_task(conn, task_id)? else {
                return Ok(json!({"ok": false, "error": "task not found"}));
            };
            if changed == 0 {
                let owner = task.owner_agent.as_deref().unwrap_or("None");
                return Ok(json!({
                    "ok": false,
                    "error": format!("task is {}, owned by {}", task.status, owner),
                    "task": task
                }));
            }
            conn.execute(
                "INSERT INTO agent_runs(task_id, agent_id) VALUES (?1,?2)",
                params![task_id, agent_id],
            )?;
            Ok(json!({"ok": true, "task": task}))
        })
    }

    pub fn post_update(
        &self,
        task_id: i64,
        agent_id: &str,
        summary: &str,
        stage: Option<&str>,
    ) -> Result<Value, CoreError> {
        let limits = *self.limits;
        self.tx(|conn| {
            let Some(task) = fetch_task(conn, task_id)? else {
                return Ok(json!({"ok": false, "error": "task not found"}));
            };
            if task.status != "in_progress" || task.owner_agent.as_deref() != Some(agent_id) {
                return Ok(json!({
                    "ok": false,
                    "error": format!("task is {}; only the owner can post while in_progress", task.status)
                }));
            }
            if task.in_review() {
                return Ok(json!({"ok": false, "error": "you already finished this task; stop working"}));
            }
            let run = fetch_running_run(conn, task_id, agent_id)?;
            if let Some(ref r) = run {
                if r.turns >= limits.max_turns {
                    set_blocked_tx(
                        conn,
                        task_id,
                        &format!("turn cap {} reached", limits.max_turns),
                        "system",
                    )?;
                    return Ok(json!({
                        "ok": false,
                        "error": format!("turn cap {} reached; task blocked, wait for the user", limits.max_turns)
                    }));
                }
            }
            conn.execute(
                "INSERT INTO task_updates(task_id, agent_id, stage, summary) VALUES (?1,?2,?3,?4)",
                params![task_id, agent_id, stage, summary],
            )?;
            let upd_sql = format!("UPDATE tasks SET updated_at={NOW_SQL} WHERE id=?1");
            conn.execute(&upd_sql, params![task_id])?;
            let turns = if let Some(ref r) = run {
                conn.execute("UPDATE agent_runs SET turns=turns+1 WHERE id=?1", params![r.id])?;
                Some(r.turns + 1)
            } else {
                None
            };
            Ok(json!({
                "ok": true,
                "turns": turns,
                "max_turns": limits.max_turns
            }))
        })
    }

    /// Agent asks the user something and pauses (task -> needs_input) until `Store::decide` is called.
    pub fn request_input(
        &self,
        task_id: i64,
        agent_id: &str,
        question: &str,
        options: Option<Vec<String>>,
    ) -> Result<Value, CoreError> {
        let opts = match options {
            Some(v) if !v.is_empty() => v,
            _ => vec![
                "approve".to_string(),
                "changes".to_string(),
                "reject".to_string(),
            ],
        };
        let opts_json = serde_json::to_string(&opts)?;
        self.tx(|conn| {
            let sql = format!(
                "UPDATE tasks SET status='needs_input', pending_question=?1, pending_options=?2, \
                 decision=NULL, decision_note=NULL, updated_at={NOW_SQL} \
                 WHERE id=?3 AND owner_agent=?4 AND status='in_progress' AND review IS NOT 'pending'"
            );
            let changed = conn.execute(&sql, params![question, opts_json, task_id, agent_id])?;
            if changed == 0 {
                return Ok(json!({
                    "ok": false,
                    "error": "task not found, not in_progress, or not yours"
                }));
            }
            conn.execute(
                "INSERT INTO task_updates(task_id, agent_id, stage, summary) VALUES (?1,?2,'needs_input',?3)",
                params![task_id, agent_id, question],
            )?;
            Ok(json!({
                "ok": true,
                "status": "needs_input",
                "next": "stop working; the user's decision will arrive via read_messages"
            }))
        })
    }

    /// Hands a task back unowned, so a different agent can claim it.
    pub fn release_task(&self, task_id: i64) -> Result<(), CoreError> {
        self.tx(|conn| {
            conn.execute("UPDATE tasks SET status='open', owner_agent=NULL, review=NULL WHERE id=?1 AND status='in_progress'", [task_id])?;
            Ok(())
        })
    }

    pub fn block_task(
        &self,
        task_id: i64,
        agent_id: &str,
        reason: &str,
    ) -> Result<Value, CoreError> {
        self.tx(|conn| {
            let task = fetch_task(conn, task_id)?;
            match task {
                Some(t)
                    if t.owner_agent.as_deref() == Some(agent_id)
                        && t.status == "in_progress"
                        && !t.in_review() => {}
                _ => {
                    return Ok(json!({
                        "ok": false,
                        "error": "task not found, not in_progress, or not yours"
                    }));
                }
            }
            set_blocked_tx(conn, task_id, reason, agent_id)?;
            Ok(json!({"ok": true, "status": "blocked"}))
        })
    }

    /// Today's date where the user is, for stamping rules.
    pub fn today(&self) -> Result<String, CoreError> {
        self.tx(|conn| Ok(conn.query_row("SELECT date('now','localtime')", [], |row| row.get(0))?))
    }

    /// Ends the review that `mark_done` started. 'merged' and 'empty' finish the task, and with it maybe its goal.
    /// Any other outcome shows it as stuck with the reason. Does nothing once the review is settled.
    pub fn settle_review(&self, task_id: i64, outcome: &str, reason: &str) -> Result<Task, CoreError> {
        self.tx(|conn| {
            if fetch_task(conn, task_id)?.is_some_and(|t| t.in_review()) {
                conn.execute("UPDATE tasks SET review=?1 WHERE id=?2", params![outcome, task_id])?;
                if matches!(outcome, "merged" | "empty") {
                    conn.execute(
                        &format!("UPDATE tasks SET status='done', updated_at={NOW_SQL} WHERE id=?1"),
                        params![task_id],
                    )?;
                } else {
                    set_blocked_tx(conn, task_id, reason, "system")?;
                }
            }
            fetch_task(conn, task_id)?.ok_or(CoreError::Sqlite(rusqlite::Error::QueryReturnedNoRows))
        })
    }

    /// User-only. Resolves a needs_input/blocked task and notifies the owner. Not exposed over MCP.
    pub fn decide(
        &self,
        task_id: i64,
        decision: &str,
        note: Option<&str>,
    ) -> Result<Value, CoreError> {
        self.tx(|conn| {
            let Some(task) = fetch_task(conn, task_id)? else {
                return Ok(json!({"ok": false, "error": "task not found"}));
            };
            // Agents may offer their own answers to request_input; any of those resumes the task.
            let offered = task
                .pending_options
                .as_deref()
                .and_then(|raw| serde_json::from_str::<Vec<String>>(raw).ok())
                .is_some_and(|opts| opts.iter().any(|o| o == decision));
            let lower = decision.to_lowercase();
            let new_status = match (task.status.as_str(), lower.as_str()) {
                ("needs_input", "approve") => Some("in_progress"),
                ("needs_input", "changes") => Some("in_progress"),
                ("needs_input", "reject") => Some("cancelled"),
                ("blocked", "retry") => Some("in_progress"),
                ("blocked", "skip") => Some("done"),
                ("blocked", "abort") => Some("cancelled"),
                ("needs_input", _) if offered => Some("in_progress"),
                _ => None,
            };
            let Some(new_status) = new_status else {
                let valid: Vec<&str> = match task.status.as_str() {
                    "needs_input" => vec!["approve", "changes", "reject"],
                    "blocked" => vec!["abort", "retry", "skip"],
                    _ => vec![],
                };
                return Ok(json!({
                    "ok": false,
                    "error": format!("task is {}; valid decisions: {:?}", task.status, valid)
                }));
            };
            let summary = match (decision, &task.review, &task.branch_name) {
                ("skip", Some(_), Some(branch)) => Some(format!("skipped by user; {branch} is not merged")),
                ("skip", ..) => Some("skipped by user".to_string()),
                _ => task.summary.clone(),
            };
            // A retry starts over; a skipped or aborted task keeps how its review ended.
            let review = task.review.clone().filter(|_| new_status != "in_progress");
            let upd_sql = format!(
                "UPDATE tasks SET status=?1, decision=?2, decision_note=?3, summary=?4, review=?5, \
                 pending_question=NULL, pending_options=NULL, updated_at={NOW_SQL} WHERE id=?6"
            );
            conn.execute(
                &upd_sql,
                params![new_status, decision, note, summary, review, task_id],
            )?;
            if decision == "retry" {
                conn.execute(
                    "UPDATE agent_runs SET turns=0, ping_pongs=0 WHERE task_id=?1 AND status='running'",
                    params![task_id],
                )?;
            }
            if TERMINAL.contains(&new_status) {
                let end_sql = format!(
                    "UPDATE agent_runs SET status=?1, ended_at={NOW_SQL} WHERE task_id=?2 AND status='running'"
                );
                conn.execute(&end_sql, params![new_status, task_id])?;
            }
            if let Some(ref owner) = task.owner_agent {
                let mut body = match note {
                    Some(n) if !n.is_empty() => {
                        format!("DECISION on task {task_id}: {decision}. Note: {n}")
                    }
                    _ => format!("DECISION on task {task_id}: {decision}"),
                };
                // The retry runs in the same worktree, so it has to know why the work was refused.
                if let (Some(_), Some(why), "in_progress") = (&task.review, &task.pending_question, new_status) {
                    body.push_str(&format!("\nYour earlier work is still here but was not merged: {why}"));
                }
                conn.execute(
                    "INSERT INTO messages(from_agent, to_agent, task_id, body) VALUES (?1,?2,?3,?4)",
                    params![USER, owner, task_id, body],
                )?;
            }
            let updated = fetch_task(conn, task_id)?;
            Ok(json!({"ok": true, "task": updated}))
        })
    }

    pub fn send_message(
        &self,
        from_agent: &str,
        to_agent: &str,
        message: &str,
        task_id: Option<i64>,
    ) -> Result<Value, CoreError> {
        let limits = *self.limits;
        self.tx(|conn| {
            let human = from_agent == USER || to_agent == USER;
            if let Some(tid) = task_id {
                if !human {
                    let max_pp: i64 = conn.query_row(
                        "SELECT COALESCE(MAX(ping_pongs),0) FROM agent_runs WHERE task_id=?1 AND status='running'",
                        params![tid],
                        |row| row.get(0),
                    )?;
                    if max_pp >= limits.max_ping_pong {
                        return Ok(json!({
                            "ok": false,
                            "error": format!("ping-pong cap {} reached; call request_input to ask the user", limits.max_ping_pong)
                        }));
                    }
                }
            }
            conn.execute(
                "INSERT INTO messages(from_agent, to_agent, task_id, body) VALUES (?1,?2,?3,?4)",
                params![from_agent, to_agent, task_id, message],
            )?;
            let msg_id = conn.last_insert_rowid();
            if let Some(tid) = task_id {
                if !human {
                    let reply_exists: Option<i64> = conn
                        .query_row(
                            "SELECT 1 FROM messages WHERE task_id=?1 AND from_agent=?2 AND to_agent=?3 AND id<?4 LIMIT 1",
                            params![tid, to_agent, from_agent, msg_id],
                            |row| row.get(0),
                        )
                        .optional()?;
                    if reply_exists.is_some() {
                        conn.execute(
                            "UPDATE agent_runs SET ping_pongs=ping_pongs+1 WHERE task_id=?1 AND status='running'",
                            params![tid],
                        )?;
                    }
                }
            }
            Ok(json!({"ok": true, "message_id": msg_id}))
        })
    }

    /// Unread messages the user sent `agent_id` about one task; marks only those read.
    pub fn take_user_notes(&self, agent_id: &str, task_id: i64) -> Result<Vec<String>, CoreError> {
        self.tx(|conn| {
            let filter = "from_agent=?1 AND to_agent=?2 AND task_id=?3 AND read_at IS NULL";
            let mut stmt =
                conn.prepare(&format!("SELECT body FROM messages WHERE {filter} ORDER BY id"))?;
            let notes = stmt
                .query_map(params![USER, agent_id, task_id], |row| row.get(0))?
                .collect::<Result<Vec<String>, _>>()?;
            conn.execute(
                &format!("UPDATE messages SET read_at={NOW_SQL} WHERE {filter}"),
                params![USER, agent_id, task_id],
            )?;
            Ok(notes)
        })
    }

    /// Forget the last decision, so a new one made during the next agent run can be detected.
    pub fn clear_decision(&self, task_id: i64) -> Result<(), CoreError> {
        self.tx(|conn| {
            conn.execute(
                "UPDATE tasks SET decision=NULL, decision_note=NULL WHERE id=?1",
                params![task_id],
            )?;
            Ok(())
        })
    }

    /// Close a goal nobody owns, for when scouting showed there is nothing to build.
    pub fn close_goal(&self, task_id: i64) -> Result<(), CoreError> {
        self.tx(|conn| {
            conn.execute(
                &format!("UPDATE tasks SET status='done', updated_at={NOW_SQL} WHERE id=?1 AND owner_agent IS NULL"),
                params![task_id],
            )?;
            Ok(())
        })
    }

    /// Returns unread messages and marks them read, atomically.
    pub fn read_messages(&self, agent_id: &str) -> Result<Vec<Message>, CoreError> {
        self.tx(|conn| {
            let mut stmt = conn.prepare(
                "SELECT * FROM messages WHERE to_agent=?1 AND read_at IS NULL ORDER BY id",
            )?;
            let rows = stmt
                .query_map(params![agent_id], row_to_message)?
                .collect::<Result<Vec<_>, _>>()?;
            if let Some(last) = rows.last() {
                let sql = format!(
                    "UPDATE messages SET read_at={NOW_SQL} WHERE to_agent=?1 AND read_at IS NULL AND id<=?2"
                );
                conn.execute(&sql, params![agent_id, last.id])?;
            }
            Ok(rows)
        })
    }

    /// The agent says it is finished. Work on a branch is not done until MAGI has checked and merged it
    /// (see `settle_review`), so its goal stays open and the steps after it wait.
    pub fn mark_done(
        &self,
        task_id: i64,
        agent_id: &str,
        branch_name: &str,
        summary: &str,
    ) -> Result<Value, CoreError> {
        self.tx(|conn| {
            let task = fetch_task(conn, task_id)?;
            // Agents sent back to fix a failed check finish again; the review is already running.
            if let Some(t) = task.as_ref().filter(|t| t.in_review() && t.owner_agent.as_deref() == Some(agent_id)) {
                return Ok(finished_reply(t));
            }
            let unfinished: i64 = conn.query_row(
                "SELECT COUNT(*) FROM tasks WHERE parent_id=?1 AND status NOT IN ('done','cancelled')",
                params![task_id],
                |row| row.get(0),
            )?;
            if unfinished > 0 {
                return Ok(json!({"ok": false, "error": "subtasks are still unfinished"}));
            }
            let merges = task.is_some_and(|t| t.stages.iter().any(|s| s == "MERGE")) && !branch_name.trim().is_empty();
            let (status, review) = if merges { ("in_progress", Some("pending")) } else { ("done", None) };
            let upd_sql = format!(
                "UPDATE tasks SET status=?1, review=?2, branch_name=?3, summary=?4, updated_at={NOW_SQL} \
                 WHERE id=?5 AND owner_agent=?6 AND status='in_progress'"
            );
            let changed = conn.execute(&upd_sql, params![status, review, branch_name, summary, task_id, agent_id])?;
            if changed == 0 {
                return Ok(json!({
                    "ok": false,
                    "error": "task not found, not in_progress, or not owned by this agent"
                }));
            }
            let end_sql = format!(
                "UPDATE agent_runs SET status='done', ended_at={NOW_SQL} \
                 WHERE task_id=?1 AND agent_id=?2 AND status='running'"
            );
            conn.execute(&end_sql, params![task_id, agent_id])?;
            let task = fetch_task(conn, task_id)?.ok_or(CoreError::Sqlite(rusqlite::Error::QueryReturnedNoRows))?;
            Ok(finished_reply(&task))
        })
    }
}

/// Says plainly that the agent is finished: a task in review still reads 'in_progress'.
fn finished_reply(task: &Task) -> Value {
    json!({"ok": true, "task": task, "needs_review": true, "next": "you are finished; stop working"})
}

fn fetch_task(conn: &Connection, task_id: i64) -> Result<Option<Task>, CoreError> {
    conn.query_row(
        "SELECT * FROM tasks WHERE id=?1",
        params![task_id],
        row_to_task,
    )
    .optional()
    .map_err(CoreError::from)
}

fn fetch_running_run(
    conn: &Connection,
    task_id: i64,
    agent_id: &str,
) -> Result<Option<AgentRun>, CoreError> {
    conn.query_row(
        "SELECT * FROM agent_runs WHERE task_id=?1 AND agent_id=?2 AND status='running'",
        params![task_id, agent_id],
        row_to_agent_run,
    )
    .optional()
    .map_err(CoreError::from)
}

fn set_blocked_tx(
    conn: &Connection,
    task_id: i64,
    reason: &str,
    agent_id: &str,
) -> Result<(), CoreError> {
    let options_json = serde_json::to_string(&["retry", "skip", "abort"])?;
    let sql = format!(
        "UPDATE tasks SET status='blocked', pending_question=?1, pending_options=?2, updated_at={NOW_SQL} WHERE id=?3"
    );
    conn.execute(&sql, params![reason, options_json, task_id])?;
    conn.execute(
        "INSERT INTO task_updates(task_id, agent_id, stage, summary) VALUES (?1,?2,'blocked',?3)",
        params![task_id, agent_id, reason],
    )?;
    Ok(())
}

fn row_to_task(row: &Row<'_>) -> rusqlite::Result<Task> {
    Ok(Task {
        id: row.get("id")?,
        parent_id: row.get("parent_id")?,
        depth: row.get("depth")?,
        title: row.get("title")?,
        description: row.get("description")?,
        status: row.get("status")?,
        owner_agent: row.get("owner_agent")?,
        branch_name: row.get("branch_name")?,
        summary: row.get("summary")?,
        pending_question: row.get("pending_question")?,
        pending_options: row.get("pending_options")?,
        decision: row.get("decision")?,
        decision_note: row.get("decision_note")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
        review: row.get("review")?,
        agent: row.get("agent")?,
        strength: row.get("strength")?,
        kind: row.get("kind")?,
        stages: stages_for(&row.get::<_, String>("title")?),
    })
}

fn row_to_message(row: &Row<'_>) -> rusqlite::Result<Message> {
    Ok(Message {
        id: row.get("id")?,
        from_agent: row.get("from_agent")?,
        to_agent: row.get("to_agent")?,
        task_id: row.get("task_id")?,
        body: row.get("body")?,
        read_at: row.get("read_at")?,
        created_at: row.get("created_at")?,
    })
}

fn row_to_agent_run(row: &Row<'_>) -> rusqlite::Result<AgentRun> {
    Ok(AgentRun {
        id: row.get("id")?,
        task_id: row.get("task_id")?,
        agent_id: row.get("agent_id")?,
        status: row.get("status")?,
        turns: row.get("turns")?,
        ping_pongs: row.get("ping_pongs")?,
        started_at: row.get("started_at")?,
        ended_at: row.get("ended_at")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::Barrier;
    use std::thread;
    use tempfile::TempDir;

    fn test_store(limits: Limits) -> (TempDir, Store) {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("test.db");
        let store = Store::open_with_limits(&db_path, limits).expect("open store");
        store.init().expect("init store");
        (dir, store)
    }

    #[test]
    fn concurrent_atomic_claims() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("race.db");
        let admin = Store::open(&db_path).expect("open admin");
        admin.init().expect("init admin");
        for title in ["refactor parser", "write docs", "fix bug"] {
            let res = admin.create_task(title, "", None).expect("create_task");
            assert_eq!(res["ok"], true);
        }

        // Two separate connections racing via SQLite BEGIN IMMEDIATE + busy_timeout.
        let s1 = Store::open(&db_path).expect("open s1");
        let s2 = Store::open(&db_path).expect("open s2");
        let barrier = Arc::new(Barrier::new(2));

        let b1 = Arc::clone(&barrier);
        let h1 = thread::spawn(move || {
            b1.wait();
            let mut won = Vec::new();
            for task in s1.list_tasks(Some("open"), None).expect("list") {
                let r = s1.claim_task(task.id, "claude").expect("claim");
                if r["ok"] == true {
                    won.push(task.id);
                    let up = s1
                        .post_update(task.id, "claude", "claude started", None)
                        .expect("post_update");
                    assert_eq!(up["ok"], true);
                }
            }
            won
        });

        let b2 = Arc::clone(&barrier);
        let h2 = thread::spawn(move || {
            b2.wait();
            let mut won = Vec::new();
            for task in s2.list_tasks(Some("open"), None).expect("list") {
                let r = s2.claim_task(task.id, "antigravity").expect("claim");
                if r["ok"] == true {
                    won.push(task.id);
                    let up = s2
                        .post_update(task.id, "antigravity", "antigravity started", None)
                        .expect("post_update");
                    assert_eq!(up["ok"], true);
                }
            }
            won
        });

        let a: HashSet<i64> = h1.join().expect("join 1").into_iter().collect();
        let b: HashSet<i64> = h2.join().expect("join 2").into_iter().collect();
        assert!(a.is_disjoint(&b), "DOUBLE CLAIM: {:?} & {:?}", a, b);
        let union: HashSet<i64> = a.union(&b).copied().collect();
        let expected: HashSet<i64> = [1, 2, 3].into_iter().collect();
        assert_eq!(union, expected, "unclaimed tasks: {:?}", union);
    }

    #[test]
    fn only_tasks_that_change_code_get_a_merge_stage() {
        assert_eq!(stages_for("Scout: read db.js"), ["GATE", "WORKTREE", "AGENT RUN"]);
        assert_eq!(stages_for("Add history panel").last().unwrap(), "MERGE");
    }

    #[test]
    fn messaging_and_atomic_mark_read() {
        let (_dir, store) = test_store(Limits::default());
        let r1 = store
            .send_message("claude", "antigravity", "hi from claude", None)
            .expect("send 1");
        let r2 = store
            .send_message("antigravity", "claude", "hi from antigravity", None)
            .expect("send 2");
        assert_eq!(r1["ok"], true);
        assert_eq!(r2["ok"], true);

        let msgs_c = store.read_messages("claude").expect("read claude");
        assert_eq!(msgs_c.len(), 1);
        assert_eq!(msgs_c[0].from_agent, "antigravity");
        assert!(msgs_c[0].read_at.is_none());
        assert!(store
            .read_messages("claude")
            .expect("read claude again")
            .is_empty());

        let msgs_a = store.read_messages("antigravity").expect("read agy");
        assert_eq!(msgs_a.len(), 1);
        assert_eq!(msgs_a[0].from_agent, "claude");
        assert!(store
            .read_messages("antigravity")
            .expect("read agy again")
            .is_empty());
    }

    #[test]
    fn mark_done_ownership_and_no_reclaim() {
        let (_dir, store) = test_store(Limits::default());
        let tid = store
            .create_task("refactor parser", "", None)
            .expect("create")["task"]["id"]
            .as_i64()
            .unwrap();
        assert_eq!(store.claim_task(tid, "claude").unwrap()["ok"], true);

        let bad = store
            .mark_done(tid, "antigravity", "x", "x")
            .expect("bad mark_done");
        assert_eq!(bad["ok"], false);

        let good = store
            .mark_done(tid, "claude", "agent/claude-1", "done")
            .expect("good mark_done");
        assert_eq!(good["ok"], true);
        assert_eq!(good["needs_review"], true);
        assert_eq!(good["task"]["status"], "in_progress", "not done before it is merged");
        assert_eq!(good["task"]["review"], "pending");

        // A finished agent cannot start the task again, and finishing twice is harmless.
        assert_eq!(store.claim_task(tid, "claude").unwrap()["ok"], false);
        assert_eq!(store.post_update(tid, "claude", "more", None).unwrap()["ok"], false);
        assert_eq!(store.request_input(tid, "claude", "sure?", None).unwrap()["ok"], false);
        assert_eq!(store.block_task(tid, "claude", "oops").unwrap()["ok"], false);
        assert_eq!(store.mark_done(tid, "claude", "", "again").unwrap()["ok"], true);
        let task = store.get_task(tid).unwrap().unwrap();
        assert!(task.in_review());
        assert_eq!(task.branch_name.as_deref(), Some("agent/claude-1"));

        let dup = store
            .claim_task(tid, "antigravity")
            .expect("reclaim done task");
        assert_eq!(dup["ok"], false);
    }

    #[test]
    fn delegation_tree_caps_and_parent_completion() {
        let limits = Limits {
            max_turns: 2,
            max_ping_pong: 2,
            max_depth: 2,
            max_children: 2,
        };
        let (_dir, store) = test_store(limits);

        let root_id = store.create_task("big goal", "", None).unwrap()["task"]["id"]
            .as_i64()
            .unwrap();
        let k0 = store
            .create_task("sub0", "", Some(root_id))
            .unwrap()["task"]["id"]
            .as_i64()
            .unwrap();
        let k1 = store
            .create_task("sub1", "", Some(root_id))
            .unwrap()["task"]["id"]
            .as_i64()
            .unwrap();

        let over_child = store.create_task("sub3", "", Some(root_id)).unwrap();
        assert_eq!(over_child["ok"], false, "child cap not enforced");

        let g1_res = store.create_task("grandchild", "", Some(k0)).unwrap();
        assert_eq!(g1_res["ok"], true);
        assert_eq!(g1_res["task"]["depth"], 2);
        let g1_id = g1_res["task"]["id"].as_i64().unwrap();

        let over_depth = store.create_task("too deep", "", Some(g1_id)).unwrap();
        assert_eq!(over_depth["ok"], false, "depth cap not enforced");

        // Abort k1 so only k0/g1 remain live
        store.claim_task(k1, "antigravity").unwrap();
        store.block_task(k1, "antigravity", "tests failed").unwrap();
        store.decide(k1, "abort", None).unwrap();

        store.claim_task(root_id, "claude").unwrap();
        assert_eq!(
            store
                .mark_done(root_id, "claude", "agent/claude-1", "x")
                .unwrap()["ok"],
            false,
            "parent finished with live children"
        );

        store.claim_task(k0, "claude").unwrap();
        store.claim_task(g1_id, "local").unwrap();
        assert_eq!(
            store.mark_done(g1_id, "local", "b", "x").unwrap()["ok"],
            true
        );
        assert_eq!(
            store.mark_done(k0, "claude", "b", "x").unwrap()["ok"],
            false,
            "finished before its child was merged"
        );
        store.settle_review(g1_id, "merged", "").unwrap();
        assert_eq!(store.mark_done(k0, "claude", "b", "x").unwrap()["ok"], true);
        store.settle_review(k0, "merged", "").unwrap();
        assert_eq!(
            store
                .mark_done(root_id, "claude", "agent/claude-1", "x")
                .unwrap()["ok"],
            true
        );
    }

    #[test]
    fn needs_input_gate_decide_and_user_message() {
        let (_dir, store) = test_store(Limits::default());
        let tid = store.create_task("goal", "", None).unwrap()["task"]["id"]
            .as_i64()
            .unwrap();
        store.claim_task(tid, "claude").unwrap();

        let req = store
            .request_input(tid, "claude", "approve plan?", None)
            .unwrap();
        assert_eq!(req["ok"], true);
        assert_eq!(req["status"], "needs_input");

        let sneaky = store.post_update(tid, "claude", "sneaky", None).unwrap();
        assert_eq!(sneaky["ok"], false, "agent kept working while gated");

        let wrong_dec = store.decide(tid, "retry", None).unwrap();
        assert_eq!(wrong_dec["ok"], false, "wrong decision accepted");

        let approved = store.decide(tid, "approve", Some("go ahead")).unwrap();
        assert_eq!(approved["ok"], true);
        assert_eq!(approved["task"]["status"], "in_progress");

        let msgs = store.read_messages("claude").unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].from_agent, "user");
        assert!(msgs[0].body.contains("approve"));
        assert!(msgs[0].body.contains("go ahead"));

        // Also verify changes and reject
        store
            .request_input(tid, "claude", "second check?", Some(vec!["approve".into(), "changes".into(), "reject".into()]))
            .unwrap();
        let changes = store.decide(tid, "changes", Some("tweak it")).unwrap();
        assert_eq!(changes["task"]["status"], "in_progress");

        store
            .request_input(tid, "claude", "final?", None)
            .unwrap();
        let rejected = store.decide(tid, "reject", None).unwrap();
        assert_eq!(rejected["task"]["status"], "cancelled");
    }

    #[test]
    fn agent_supplied_options_resume_the_task() {
        let (_dir, store) = test_store(Limits::default());
        let tid = store.create_task("goal", "", None).unwrap()["task"]["id"]
            .as_i64()
            .unwrap();
        store.claim_task(tid, "claude").unwrap();
        store
            .request_input(tid, "claude", "which db?", Some(vec!["sqlite".into(), "postgres".into()]))
            .unwrap();
        assert_eq!(store.decide(tid, "mysql", None).unwrap()["ok"], false);
        let picked = store.decide(tid, "sqlite", None).unwrap();
        assert_eq!(picked["task"]["status"], "in_progress");
    }

    #[test]
    fn turn_cap_blocked_and_retry_resets_budget() {
        let limits = Limits {
            max_turns: 2,
            max_ping_pong: 2,
            max_depth: 2,
            max_children: 2,
        };
        let (_dir, store) = test_store(limits);
        let tid = store.create_task("goal", "", None).unwrap()["task"]["id"]
            .as_i64()
            .unwrap();
        store.claim_task(tid, "claude").unwrap();

        assert_eq!(
            store.post_update(tid, "claude", "a", Some("plan")).unwrap()["ok"],
            true
        );
        assert_eq!(
            store.post_update(tid, "claude", "b", Some("code")).unwrap()["ok"],
            true
        );

        let capped = store.post_update(tid, "claude", "c", None).unwrap();
        assert_eq!(capped["ok"], false);

        let blocked = store.list_tasks(Some("blocked"), None).unwrap();
        assert_eq!(blocked.len(), 1);
        assert_eq!(blocked[0].id, tid);

        let retried = store.decide(tid, "retry", None).unwrap();
        assert_eq!(retried["ok"], true);
        assert_eq!(retried["task"]["status"], "in_progress");

        let again = store.post_update(tid, "claude", "again", None).unwrap();
        assert_eq!(again["ok"], true, "retry did not reset turns");
        assert_eq!(again["turns"], 1);
    }

    #[test]
    fn block_task_and_abort_or_skip() {
        let (_dir, store) = test_store(Limits::default());
        let t1 = store.create_task("t1", "", None).unwrap()["task"]["id"]
            .as_i64()
            .unwrap();
        let t2 = store.create_task("t2", "", None).unwrap()["task"]["id"]
            .as_i64()
            .unwrap();

        store.claim_task(t1, "antigravity").unwrap();
        let b1 = store
            .block_task(t1, "antigravity", "tests failed")
            .unwrap();
        assert_eq!(b1["ok"], true);
        assert_eq!(b1["status"], "blocked");
        let a1 = store.decide(t1, "abort", None).unwrap();
        assert_eq!(a1["task"]["status"], "cancelled");

        store.claim_task(t2, "claude").unwrap();
        store.block_task(t2, "claude", "flaky").unwrap();
        let s2 = store.decide(t2, "skip", None).unwrap();
        assert_eq!(s2["task"]["status"], "done");
        assert_eq!(s2["task"]["summary"], "skipped by user");
    }

    #[test]
    fn ping_pong_cap_blocks_agents_not_user() {
        let limits = Limits {
            max_turns: 10,
            max_ping_pong: 2,
            max_depth: 3,
            max_children: 6,
        };
        let (_dir, store) = test_store(limits);
        let tid = store.create_task("pp", "", None).unwrap()["task"]["id"]
            .as_i64()
            .unwrap();
        store.claim_task(tid, "a").unwrap();

        let mut results = Vec::new();
        for i in 0..6 {
            results.push(
                store
                    .send_message("a", "b", &format!("q{i}"), Some(tid))
                    .unwrap()["ok"]
                    .as_bool()
                    .unwrap(),
            );
            results.push(
                store
                    .send_message("b", "a", &format!("r{i}"), Some(tid))
                    .unwrap()["ok"]
                    .as_bool()
                    .unwrap(),
            );
        }
        assert!(results.contains(&false), "ping-pong cap never triggered");

        let user_msg = store
            .send_message("user", "a", "still allowed", Some(tid))
            .unwrap();
        assert_eq!(
            user_msg["ok"], true,
            "user should not be blocked by ping-pong cap"
        );
    }

    #[test]
    fn power_mode_get_set_and_validation() {
        let (_dir, store) = test_store(Limits::default());
        assert_eq!(store.get_power_mode().unwrap(), "normal");
        assert_eq!(store.set_power_mode("low_power").unwrap(), "low_power");
        assert_eq!(store.get_power_mode().unwrap(), "low_power");
        assert_eq!(store.set_power_mode("normal").unwrap(), "normal");
        assert_eq!(store.get_power_mode().unwrap(), "normal");

        let err = store.set_power_mode("turbo").unwrap_err();
        assert!(matches!(err, CoreError::InvalidArgument(_)));
    }

    #[test]
    fn unowned_goal_follows_its_subtasks() {
        let (_dir, store) = test_store(Limits::default());
        let new = |title: &str, parent| store.create_task(title, "", parent).unwrap()["task"]["id"].as_i64().unwrap();
        let goal = new("goal", None);
        let (a, b) = (new("a", Some(goal)), new("b", Some(goal)));
        let status = || store.list_tasks(None, None).unwrap().into_iter().find(|t| t.id == goal).unwrap().status;

        store.claim_task(a, "claude").unwrap();
        assert_eq!(status(), "open");
        store.mark_done(a, "claude", "b", "x").unwrap();
        store.settle_review(a, "merged", "").unwrap();
        assert_eq!(status(), "open", "one subtask still unfinished");
        store.claim_task(b, "antigravity").unwrap();
        store.mark_done(b, "antigravity", "b", "x").unwrap();
        assert_eq!(status(), "open", "the last subtask is not merged yet");
        store.settle_review(b, "merged", "").unwrap();
        assert_eq!(status(), "done");
    }

    #[test]
    fn refused_work_blocks_the_task_until_a_retry_is_merged() {
        let (_dir, store) = test_store(Limits::default());
        let new = |title: &str, parent| store.create_task(title, "", parent).unwrap()["task"]["id"].as_i64().unwrap();
        let goal = new("goal", None);
        let task = new("a", Some(goal));
        let status = |id| store.get_task(id).unwrap().unwrap().status;
        store.claim_task(task, "claude").unwrap();
        store.mark_done(task, "claude", "agent/claude-2", "x").unwrap();

        let refused = store.settle_review(task, "conflict", "conflict in app.js").unwrap();
        assert_eq!((refused.status.as_str(), refused.review.as_deref()), ("blocked", Some("conflict")));
        assert_eq!(refused.pending_question.as_deref(), Some("conflict in app.js"));
        assert_eq!(refused.branch_name.as_deref(), Some("agent/claude-2"));
        assert_eq!(status(goal), "open");
        // Settled once: a late second answer changes nothing.
        assert_eq!(store.settle_review(task, "merged", "").unwrap().status, "blocked");

        let retried = store.decide(task, "retry", None).unwrap();
        assert!(retried["task"]["review"].is_null());
        let notes = store.take_user_notes("claude", task).unwrap();
        assert!(notes[0].contains("conflict in app.js"), "{notes:?}");
        store.claim_task(task, "claude").unwrap();
        store.mark_done(task, "claude", "agent/claude-2", "x").unwrap();
        store.settle_review(task, "merged", "").unwrap();
        assert_eq!((status(task), status(goal)), ("done".into(), "done".into()));
    }

    #[test]
    fn skipping_refused_work_says_it_is_not_merged() {
        let (_dir, store) = test_store(Limits::default());
        let id = store.create_task("a", "", None).unwrap()["task"]["id"].as_i64().unwrap();
        store.claim_task(id, "claude").unwrap();
        store.mark_done(id, "claude", "agent/claude-1", "x").unwrap();
        store.settle_review(id, "declined", "no").unwrap();
        let skipped = store.decide(id, "skip", None).unwrap();
        assert_eq!(skipped["task"]["status"], "done");
        assert_eq!(skipped["task"]["review"], "declined");
        assert_eq!(skipped["task"]["summary"], "skipped by user; agent/claude-1 is not merged");
    }

    #[test]
    fn reopening_forgets_the_review() {
        let (_dir, store) = test_store(Limits::default());
        let id = store.create_task("a", "", None).unwrap()["task"]["id"].as_i64().unwrap();
        store.claim_task(id, "claude").unwrap();
        store.mark_done(id, "claude", "agent/claude-1", "x").unwrap();
        store.reopen(id).unwrap();
        assert_eq!(store.get_task(id).unwrap().unwrap().review, None);
        assert_eq!(store.claim_task(id, "antigravity").unwrap()["ok"], true);
    }

    #[test]
    fn a_database_from_before_reviews_opens_with_its_tasks() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("old.db");
        let old = Connection::open(&path).unwrap();
        old.execute_batch(SCHEMA).unwrap();
        old.execute("INSERT INTO tasks(title, status) VALUES ('old work', 'done')", []).unwrap();
        old.execute("INSERT INTO tasks(title, description) VALUES ('t', '[agent: antigravity | strength: heavy]\nTest it')", []).unwrap();
        old.execute("INSERT INTO tasks(title, description) VALUES ('m', '[agent: claude | strength: light | kind: creative]\nDraw')", []).unwrap();
        drop(old);

        let store = Store::open(&path).unwrap();
        store.init().unwrap();
        store.init().unwrap();
        let task = store.get_task(1).unwrap().unwrap();
        assert_eq!((task.status.as_str(), task.review, task.agent), ("done", None, None));
        let test = store.get_task(2).unwrap().unwrap();
        assert_eq!((test.planned_agent(), test.planned_strength(), test.description.as_str()), ("antigravity", "heavy", "Test it"));
        assert!(test.waits_for_builds(), "saved before kinds existed");
        let art = store.get_task(3).unwrap().unwrap();
        assert_eq!((art.kind.as_deref(), art.description.as_str()), (Some("creative"), "Draw"));
    }

    #[test]
    fn only_checking_steps_wait_for_the_build() {
        let (_dir, store) = test_store(Limits::default());
        let waits = |title: &str, agent, kind| {
            let made = store.create_step(title, "", None, Assignment { agent, strength: "light", kind }).unwrap();
            store.get_task(made["task"]["id"].as_i64().unwrap()).unwrap().unwrap().waits_for_builds()
        };
        assert!(!waits("Draw the logo", "antigravity", "creative"));
        assert!(waits("Test it", "claude", "test"));
        assert!(!waits("Scout: look", "antigravity", ""));
        assert!(!waits("Build it", "claude", ""));
    }

    #[test]
    fn scouting_alone_leaves_the_goal_open() {
        let (_dir, store) = test_store(Limits::default());
        let goal = store.create_task("goal", "", None).unwrap()["task"]["id"].as_i64().unwrap();
        let scout = store.create_task("Scout: look", "", Some(goal)).unwrap()["task"]["id"].as_i64().unwrap();
        let status = || store.list_tasks(None, None).unwrap().into_iter().find(|t| t.id == goal).unwrap().status;
        store.claim_task(scout, "claude").unwrap();
        let done = store.mark_done(scout, "claude", "b", "found it").unwrap();
        assert_eq!(done["task"]["status"], "done", "a scout has nothing to merge");
        assert_eq!(status(), "open");
        store.close_goal(goal).unwrap();
        assert_eq!(status(), "done");
    }

    #[test]
    fn delete_task_tree_removes_descendants() {
        let (_dir, store) = test_store(Limits::default());
        let root_id = store.create_task("root", "", None).unwrap()["task"]["id"]
            .as_i64()
            .unwrap();
        let child_id = store
            .create_task("child", "", Some(root_id))
            .unwrap()["task"]["id"]
            .as_i64()
            .unwrap();
        let grand_id = store
            .create_task("grandchild", "", Some(child_id))
            .unwrap()["task"]["id"]
            .as_i64()
            .unwrap();
        store.claim_task(child_id, "claude").unwrap();
        store
            .post_update(child_id, "claude", "working", Some("code"))
            .unwrap();

        let removed = store.delete_task_tree(root_id).unwrap();
        let removed_ids: Vec<i64> = removed.iter().map(|t| t.id).collect();
        assert_eq!(removed.len(), 3);
        assert!(removed_ids.contains(&root_id));
        assert!(removed_ids.contains(&child_id));
        assert!(removed_ids.contains(&grand_id));
        assert!(store.list_tasks(None, None).unwrap().is_empty());
    }
}
