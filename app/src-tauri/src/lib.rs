use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use magi_core::skills::{self, Turn};
use magi_core::db::{Store, Task, USER};
use magi_git::WorktreeManager;
use magi_orchestrator::{AskFn, Orchestrator, SayFn};
use magi_runners::{
    claude_model_for_strength, gemini_model_for_strength, load_providers, AntigravityRunner,
    BackupPowerRouter, ClaudeRunner, Provider, Runner,
};
use serde::Serialize;
use serde_json::{json, Value};
use sysinfo::{ProcessesToUpdate, System};
use tauri::{AppHandle, Emitter, Manager, State};
use tokio::sync::{oneshot, Mutex};

const DEFAULT_TIMEOUT_SECS: u64 = 600;

#[derive(Debug, Clone, Serialize, Default)]
pub struct ClaudeLimitSnapshot {
    pub session_pct: Option<u32>,
    pub session_window: Option<String>,
    pub session_reset: Option<String>,
    pub week_pct: Option<u32>,
    pub week_reset: Option<String>,
    pub updated_at: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct AgyLimitSnapshot {
    pub session_pct: Option<u32>,
    pub session_reset_iso: Option<String>,
    pub week_pct: Option<u32>,
    pub week_reset_iso: Option<String>,
    pub updated_at: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct UsageStats {
    pub claude_runs: u32,
    pub claude_turns: u64,
    pub claude_cost_usd: f64,
    pub claude_limits: Option<ClaudeLimitSnapshot>,
    pub agy_runs: u32,
    pub agy_turns: u64,
    pub agy_available: bool,
    pub agy_limits: Option<AgyLimitSnapshot>,
}

impl Default for UsageStats {
    fn default() -> Self {
        Self {
            claude_runs: 0,
            claude_turns: 0,
            claude_cost_usd: 0.0,
            claude_limits: None,
            agy_runs: 0,
            agy_turns: 0,
            agy_available: AntigravityRunner::new().available(),
            agy_limits: None,
        }
    }
}

fn parse_agy_usage(raw: &str) -> AgyLimitSnapshot {
    let mut snap = AgyLimitSnapshot::default();
    for line in raw.lines() {
        let cols: Vec<&str> = line.split('\t').map(str::trim).collect();
        if cols.len() < 3 || cols[0] != "Gemini Models" {
            continue;
        }
        let used_pct = cols[2]
            .strip_suffix('%')
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|rem| 100u32.saturating_sub(rem.min(100)));
        let reset_iso = cols
            .get(3)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        if cols[1].contains("Five Hour") {
            snap.session_pct = used_pct;
            snap.session_reset_iso = reset_iso;
        } else if cols[1].contains("Weekly") {
            snap.week_pct = used_pct;
            snap.week_reset_iso = reset_iso;
        }
    }
    snap.updated_at = Some(now_epoch_s());
    if snap.session_pct.is_none() && snap.week_pct.is_none() {
        let first = raw
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("no agy usage output");
        snap.error = Some(first.chars().take(120).collect());
    }
    snap
}

async fn fetch_agy_limits() -> AgyLimitSnapshot {
    let mut cmd = tokio::process::Command::new("agy");
    cmd.arg("usage")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);

    let out = match tokio::time::timeout(Duration::from_secs(20), cmd.output()).await {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => {
            return AgyLimitSnapshot {
                updated_at: Some(now_epoch_s()),
                error: Some(format!("agy usage spawn failed: {e}")),
                ..Default::default()
            };
        }
        Err(_) => {
            return AgyLimitSnapshot {
                updated_at: Some(now_epoch_s()),
                error: Some("agy usage timed out".to_string()),
                ..Default::default()
            };
        }
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let snap = parse_agy_usage(&stdout);
    if snap.session_pct.is_some() || snap.week_pct.is_some() {
        snap
    } else if !stderr.trim().is_empty() {
        parse_agy_usage(&stderr)
    } else {
        snap
    }
}

fn spawn_agy_usage_refresh(usage: Arc<std::sync::Mutex<UsageStats>>) {
    tauri::async_runtime::spawn(async move {
        let snap = fetch_agy_limits().await;
        if let Ok(mut g) = usage.lock() {
            g.agy_limits = Some(snap);
        }
    });
}

fn parse_pct_and_reset(line: &str) -> (Option<u32>, Option<String>) {
    let pct = line.find("% used").and_then(|idx| {
        let prefix = line[..idx].trim_end();
        let digits: String = prefix
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        digits.parse::<u32>().ok()
    });
    let reset = line.find("resets ").map(|idx| {
        let mut s = line[idx + "resets ".len()..].trim().to_string();
        if let Some(paren) = s.rfind(" (") {
            if s.ends_with(')') {
                s.truncate(paren);
            }
        }
        s.trim().to_string()
    });
    (pct, reset.filter(|s| !s.is_empty()))
}

fn now_epoch_s() -> String {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs().to_string())
        .unwrap_or_else(|_| "0".to_string())
}

fn parse_session_window(line: &str) -> Option<String> {
    let after_used = line.split_once("% used")?.1;
    let before_resets = after_used.split_once("resets ").map(|(a, _)| a).unwrap_or(after_used);
    let cleaned = before_resets
        .trim()
        .trim_matches(|c: char| c == '·' || c == '|' || c == '-' || c.is_whitespace());
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.to_string())
    }
}

fn parse_claude_usage(raw: &str) -> ClaudeLimitSnapshot {
    let mut snap = ClaudeLimitSnapshot::default();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("Current session:") {
            let (pct, reset) = parse_pct_and_reset(trimmed);
            snap.session_pct = pct;
            snap.session_window = parse_session_window(trimmed);
            snap.session_reset = reset;
        } else if trimmed.starts_with("Current week") {
            let (pct, reset) = parse_pct_and_reset(trimmed);
            snap.week_pct = pct;
            snap.week_reset = reset;
        }
    }
    snap.updated_at = Some(now_epoch_s());
    if snap.session_pct.is_none() && snap.week_pct.is_none() {
        let first = raw
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("no usage output");
        snap.error = Some(first.chars().take(120).collect());
    }
    snap
}

async fn fetch_claude_limits() -> ClaudeLimitSnapshot {
    let mut cmd = tokio::process::Command::new("claude");
    cmd.args(["-p", "/usage", "--output-format", "text"])
        .env_remove("CLAUDE_CODE_OAUTH_TOKEN")
        .env_remove("ANTHROPIC_API_KEY")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);

    let out = match tokio::time::timeout(Duration::from_secs(25), cmd.output()).await {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => {
            return ClaudeLimitSnapshot {
                updated_at: Some(now_epoch_s()),
                error: Some(format!("claude /usage spawn failed: {e}")),
                ..Default::default()
            };
        }
        Err(_) => {
            return ClaudeLimitSnapshot {
                updated_at: Some(now_epoch_s()),
                error: Some("claude /usage timed out".to_string()),
                ..Default::default()
            };
        }
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let snap = parse_claude_usage(&stdout);
    if snap.session_pct.is_some() || snap.week_pct.is_some() {
        snap
    } else if !stderr.trim().is_empty() {
        parse_claude_usage(&stderr)
    } else {
        snap
    }
}

fn spawn_claude_usage_refresh(usage: Arc<std::sync::Mutex<UsageStats>>) {
    tauri::async_runtime::spawn(async move {
        let snap = fetch_claude_limits().await;
        if let Ok(mut g) = usage.lock() {
            g.claude_limits = Some(snap);
        }
    });
}

#[derive(Clone)]
pub struct RepoCtx {
    pub repo: PathBuf,
    pub db_path: PathBuf,
    pub store: Store,
}

pub struct AppState {
    pub ctx: Arc<std::sync::Mutex<RepoCtx>>,
    pub pending_ask: Arc<Mutex<HashMap<i64, oneshot::Sender<String>>>>,
    pub running_tasks: Arc<std::sync::Mutex<HashMap<i64, tauri::async_runtime::JoinHandle<()>>>>,
    pub graph_busy: Arc<std::sync::Mutex<HashSet<PathBuf>>>,
    pub sys: Arc<std::sync::Mutex<System>>,
    pub http: reqwest::Client,
    pub usage: Arc<std::sync::Mutex<UsageStats>>,
}

impl AppState {
    fn from_env() -> Result<Self, String> {
        let (repo, db_path) = resolve_paths()?;
        let store = Store::open(&db_path).map_err(|e| format!("failed to open db: {e}"))?;
        store
            .init()
            .map_err(|e| format!("failed to init db schema: {e}"))?;

        let mut sys = System::new();
        sys.refresh_cpu_usage();
        sys.refresh_memory();
        sys.refresh_processes(ProcessesToUpdate::All, true);
        let http = reqwest::Client::builder()
            .timeout(Duration::from_millis(1500))
            .build()
            .map_err(|e| format!("failed to init http client: {e}"))?;

        Ok(Self {
            ctx: Arc::new(std::sync::Mutex::new(RepoCtx {
                repo,
                db_path,
                store,
            })),
            pending_ask: Arc::new(Mutex::new(HashMap::new())),
            running_tasks: Arc::new(std::sync::Mutex::new(HashMap::new())),
            graph_busy: Arc::new(std::sync::Mutex::new(HashSet::new())),
            sys: Arc::new(std::sync::Mutex::new(sys)),
            http,
            usage: Arc::new(std::sync::Mutex::new(UsageStats::default())),
        })
    }

    fn ctx_clone(&self) -> Result<(PathBuf, PathBuf, Store), String> {
        let g = self
            .ctx
            .lock()
            .map_err(|_| "repo context lock poisoned".to_string())?;
        Ok((g.repo.clone(), g.db_path.clone(), g.store.clone()))
    }
}

fn git_cmd(repo: &Path, args: &[&str]) -> Result<(), String> {
    let mut cmd = std::process::Command::new("git");
    cmd.args(args).current_dir(repo);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to run git {}: {e}", args.join(" ")))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("git {} failed: {}", args.join(" "), err.trim()));
    }
    Ok(())
}

fn resolve_paths() -> Result<(PathBuf, PathBuf), String> {
    let repo = match std::env::var("HARNESS_REPO") {
        Ok(val) if !val.trim().is_empty() => PathBuf::from(val),
        _ => std::env::current_dir().map_err(|e| format!("failed to get cwd: {e}"))?,
    };
    let db_path = match std::env::var("HARNESS_DB") {
        Ok(val) if !val.trim().is_empty() => PathBuf::from(val),
        _ => repo.join(".harness").join("harness.db"),
    };
    if let Some(parent) = db_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create db directory {}: {e}", parent.display()))?;
        }
    }
    Ok((repo, db_path))
}

fn resolve_mcp_exe() -> PathBuf {
    let bin_name = if cfg!(windows) {
        "magi-mcp.exe"
    } else {
        "magi-mcp"
    };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join(bin_name);
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    PathBuf::from("magi-mcp")
}

fn resolve_providers(repo: &Path, store: &Store) -> Vec<Provider> {
    let mut providers = load_providers(Some(repo));
    if let Ok(Some(model)) = store.get_meta("ollama_model") {
        let model = model.trim();
        if !model.is_empty() {
            for p in &mut providers {
                if p.name == "ollama" {
                    p.model = model.to_string();
                }
            }
        }
    }
    providers
}

fn usage_snapshot(usage: &Arc<std::sync::Mutex<UsageStats>>) -> UsageStats {
    let mut snap = usage.lock().map(|g| g.clone()).unwrap_or_default();
    snap.agy_available = AntigravityRunner::new().available();
    snap
}

fn list_git_branches(repo: &Path) -> Vec<Value> {
    let mut cmd = std::process::Command::new("git");
    cmd.args([
        "branch",
        "--format=%(refname:short)|%(HEAD)|%(objectname:short)",
    ])
    .current_dir(repo);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let Ok(out) = cmd.output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                return None;
            }
            let mut parts = trimmed.split('|');
            let name = parts.next()?.trim().to_string();
            let head = parts.next().unwrap_or("").trim() == "*";
            let hash = parts.next().unwrap_or("").trim().to_string();
            Some(json!({
                "name": name,
                "current": head,
                "commit": hash,
            }))
        })
        .collect()
}

mod debug;
mod launch;
mod plan;

fn coordinator_mode(store: &Store) -> String {
    match store.get_meta("coordinator_mode").ok().flatten().as_deref() {
        Some("claude") => "claude".to_string(),
        _ => "local".to_string(),
    }
}

fn auto_codegraph_enabled(store: &Store) -> bool {
    store
        .get_meta("auto_codegraph")
        .ok()
        .flatten()
        .map(|v| v != "false")
        .unwrap_or(true)
}

async fn run_codegraph_cmd(repo: PathBuf, action: &'static str) -> Result<String, String> {
    tokio::task::spawn_blocking(move || -> Result<String, String> {
        let exe = if cfg!(windows) {
            "codegraph.cmd"
        } else {
            "codegraph"
        };
        let mut cmd = std::process::Command::new(exe);
        if action == "init" {
            cmd.args(["init", "-y"]);
        } else {
            cmd.arg(action);
        }
        cmd.current_dir(&repo).stdin(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }
        let out = cmd
            .output()
            .map_err(|e| format!("failed to run {exe} {action}: {e}"))?;
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        if !out.status.success() {
            return Err(format!("{exe} {action} failed: {}", combined.trim()));
        }
        Ok(combined.trim().to_string())
    })
    .await
    .map_err(|e| format!("codegraph task failed: {e}"))?
}

fn spawn_codegraph_if_enabled(
    app: AppHandle,
    repo: PathBuf,
    store: Store,
    usage: Arc<std::sync::Mutex<UsageStats>>,
    graph_busy: Arc<std::sync::Mutex<HashSet<PathBuf>>>,
) {
    if !auto_codegraph_enabled(&store) {
        return;
    }
    if let Ok(mut busy) = graph_busy.lock() {
        if !busy.insert(repo.clone()) {
            return;
        }
    }
    let action: &'static str = if repo.join(".codegraph").exists() {
        "sync"
    } else {
        "init"
    };
    tauri::async_runtime::spawn(async move {
        match run_codegraph_cmd(repo.clone(), action).await {
            Ok(output) => {
                let summary = if output.is_empty() {
                    format!("auto codegraph {action} complete")
                } else {
                    output.lines().take(2).collect::<Vec<_>>().join(" | ")
                };
                let _ = app.emit(
                    "magi://log",
                    json!({
                        "level": "info",
                        "lvl": "ok",
                        "agent": "GRAPH",
                        "title": action.to_uppercase(),
                        "msg": summary,
                    }),
                );
                emit_state(&app, &repo, &store, &usage);
            }
            Err(err) => {
                let _ = app.emit(
                    "magi://log",
                    json!({
                        "level": "warn",
                        "lvl": "warn",
                        "agent": "GRAPH",
                        "title": action.to_uppercase(),
                        "msg": format!("auto codegraph {action} skipped: {err}"),
                    }),
                );
            }
        }
        if let Ok(mut busy) = graph_busy.lock() {
            busy.remove(&repo);
        }
    });
}

fn state_snapshot(
    repo: &Path,
    store: &Store,
    usage: &Arc<std::sync::Mutex<UsageStats>>,
) -> Result<Value, String> {
    let power_mode = store.get_power_mode().map_err(|e| e.to_string())?;
    let tasks = store.list_tasks(None, None).map_err(|e| e.to_string())?;
    let branches = list_git_branches(repo);
    let providers = resolve_providers(repo, store);
    let ollama_model = providers
        .iter()
        .find(|p| p.name == "ollama")
        .map(|p| p.model.clone())
        .unwrap_or_default();
    let router = BackupPowerRouter::new(Some(providers));
    let backup_providers: Vec<Value> = router
        .available()
        .into_iter()
        .map(|(provider, configured, cooldown_secs)| {
            json!({
                "name": provider.name,
                "base_url": provider.base_url,
                "api_key_env": provider.api_key_env,
                "model": provider.model,
                "configured": configured,
                "cooldown_secs": cooldown_secs,
            })
        })
        .collect();

    Ok(json!({
        "repo": repo.to_string_lossy(),
        "power_mode": power_mode,
        "coordinator_mode": coordinator_mode(store),
        "run_mode": plan::run_mode(store),
        "ollama_model": ollama_model,
        "codegraph_indexed": repo.join(".codegraph").exists(),
        "auto_codegraph": auto_codegraph_enabled(store),
        "token_savers": store.get_meta("token_savers").ok().flatten().as_deref() != Some("false"),
        "proposals": debug::proposals(store),
        "auto_prod": debug::auto_prod(store),
        "task_routes": magi_runners::routes_view(&plan::task_routes(store)),
        "tasks": tasks,
        "branches": branches,
        "backup_providers": backup_providers,
        "usage": usage_snapshot(usage),
    }))
}

fn emit_state(
    app: &AppHandle,
    repo: &Path,
    store: &Store,
    usage: &Arc<std::sync::Mutex<UsageStats>>,
) {
    let snapshot = state_snapshot(repo, store, usage).unwrap_or_else(|_| json!({}));
    let _ = app.emit("magi://state", snapshot);
}

fn record_claude_result_line(usage: &Arc<std::sync::Mutex<UsageStats>>, msg: &str) {
    if let Some(rest) = msg.split("finished: turns=").nth(1) {
        let mut turns = 0u64;
        let mut cost = 0.0f64;
        if let Some(t_str) = rest.split_whitespace().next() {
            turns = t_str.parse::<u64>().unwrap_or(0);
        }
        if let Some(c_part) = rest.split("cost=$").nth(1) {
            if let Some(c_str) = c_part.split_whitespace().next() {
                cost = c_str.parse::<f64>().unwrap_or(0.0);
            }
        }
        if let Ok(mut g) = usage.lock() {
            g.claude_turns += turns;
            g.claude_cost_usd += cost;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_orchestrator_with(
    app: &AppHandle,
    repo: &Path,
    db_path: &Path,
    pending_ask: Arc<Mutex<HashMap<i64, oneshot::Sender<String>>>>,
    usage: Arc<std::sync::Mutex<UsageStats>>,
    task_id: i64,
    claude_model: Option<String>,
    agy_model: Option<String>,
) -> Result<Orchestrator, String> {
    let mut runners: HashMap<String, Arc<dyn Runner>> = HashMap::new();
    runners.insert(
        "claude".to_string(),
        Arc::new(ClaudeRunner::new(claude_model, None, None)),
    );
    let agy_runner = match agy_model {
        Some(m) => AntigravityRunner::new().with_model(m),
        None => AntigravityRunner::new(),
    };
    runners.insert("antigravity".to_string(), Arc::new(agy_runner));

    let tests_failed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let tests_failed_say = Arc::clone(&tests_failed);
    let mode_store = Store::open(db_path).map_err(|e| e.to_string())?;
    let app_say = app.clone();
    let history = mode_store.clone();
    let usage_say = Arc::clone(&usage);
    let say: SayFn = Arc::new(move |level: &str, msg: &str| {
        if level == "err" && msg.starts_with("tests (") {
            tests_failed_say.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if msg.contains("finished: turns=") {
            record_claude_result_line(&usage_say, msg);
        }
        let lvl = match level {
            "error" => "err",
            other => other,
        };
        let _ = history.log_event(task_id, lvl, msg);
        let _ = app_say.emit(
            "magi://log",
            json!({
                "level": level,
                "lvl": lvl,
                "task_id": task_id,
                "title": format!("#{task_id}"),
                "msg": msg,
            }),
        );
    });

    let app_ask = app.clone();
    let ask: AskFn = Arc::new(move |prompt: String| -> Pin<Box<dyn Future<Output = String> + Send>> {
        let app_ask = app_ask.clone();
        let pending_ask = Arc::clone(&pending_ask);
        let auto_merge = prompt.starts_with("merge ")
            && !tests_failed.load(std::sync::atomic::Ordering::Relaxed)
            && plan::run_mode(&mode_store) == "auto";
        Box::pin(async move {
            if auto_merge {
                return "y".to_string();
            }
            let (tx, rx) = oneshot::channel::<String>();
            {
                let mut guard = pending_ask.lock().await;
                guard.insert(task_id, tx);
            }
            let _ = app_ask.emit(
                "magi://prompt",
                json!({
                    "task_id": task_id,
                    "prompt": prompt,
                    "options": ["y", "n"],
                }),
            );
            let _ = app_ask.emit(
                "magi://log",
                json!({
                    "level": "warn",
                    "lvl": "warn",
                    "task_id": task_id,
                    "title": format!("#{task_id}"),
                    "msg": format!("PERMISSION REQUIRED: {prompt}"),
                }),
            );
            rx.await.unwrap_or_else(|_| "abort".to_string())
        })
    });

    let timeout_secs = std::env::var("HARNESS_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_TIMEOUT_SECS);
    let test_cmd = std::env::var("HARNESS_TEST_CMD")
        .ok()
        .filter(|v| !v.trim().is_empty());

    Orchestrator::new(
        repo.to_path_buf(),
        db_path.to_path_buf(),
        resolve_mcp_exe(),
        runners,
        say,
        ask,
        Duration::from_secs(timeout_secs),
        test_cmd,
    )
    .map_err(|e| e.to_string())
}

struct AbortOnDrop(tauri::async_runtime::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[allow(clippy::too_many_arguments)]
/// Says on the task, and in the terminal, that Claude took over Antigravity's work.
fn note_reroute(app: &AppHandle, store: &Store, task_id: i64, strength: &str) {
    let msg = format!("Antigravity is out of quota, running on Claude {} instead", claude_model_for_strength(strength));
    let _ = store.log_event(task_id, "warn", &msg);
    let _ = app.emit(
        "magi://log",
        json!({ "level": "warn", "lvl": "warn", "agent": "CASPER • 3", "task_id": task_id, "title": format!("#{task_id}"), "msg": msg }),
    );
}

fn spawn_agent_task(
    app: AppHandle,
    repo: PathBuf,
    db_path: PathBuf,
    store: Store,
    pending_ask: Arc<Mutex<HashMap<i64, oneshot::Sender<String>>>>,
    running_tasks: Arc<std::sync::Mutex<HashMap<i64, tauri::async_runtime::JoinHandle<()>>>>,
    graph_busy: Arc<std::sync::Mutex<HashSet<PathBuf>>>,
    usage: Arc<std::sync::Mutex<UsageStats>>,
    task_id: i64,
    requested_agent: &str,
    strength: &str,
) -> Result<String, String> {
    let mut agent = requested_agent.to_lowercase();
    if agent == "antigravity" && !AntigravityRunner::new().available() {
        let _ = app.emit(
            "magi://log",
            json!({
                "level": "warn",
                "lvl": "warn",
                "agent": "CASPER • 3",
                "task_id": task_id,
                "title": format!("#{task_id}"),
                "msg": "agy CLI not installed — falling back to Claude Code",
            }),
        );
        agent = "claude".to_string();
    }

    let spent = usage
        .lock()
        .ok()
        .and_then(|g| g.agy_limits.clone())
        .is_some_and(|l| l.session_pct == Some(100) || l.week_pct == Some(100));
    if agent == "antigravity" && spent {
        agent = "claude".to_string();
        note_reroute(&app, &store, task_id, strength);
    }

    let claude_model = Some(claude_model_for_strength(strength).to_string());
    let agy_model = Some(gemini_model_for_strength(strength).to_string());
    let chosen_model = if agent == "antigravity" {
        agy_model.clone().unwrap_or_default()
    } else {
        claude_model.clone().unwrap_or_default()
    };

    let orch = build_orchestrator_with(
        &app,
        &repo,
        &db_path,
        Arc::clone(&pending_ask),
        Arc::clone(&usage),
        task_id,
        claude_model,
        agy_model,
    )?;

    let app_bg = app.clone();
    let agent_bg = agent.clone();
    let strength_bg = strength.to_string();
    let repo_label = repo.to_string_lossy().to_string();
    let db_path_bg = db_path.clone();
    let pending_ask_bg = Arc::clone(&pending_ask);
    let running_cleanup = Arc::clone(&running_tasks);
    let handle = tauri::async_runtime::spawn(async move {
        let ans = if plan::run_mode(&store) != "ask" {
            "y".to_string()
        } else {
            // Pre-edit repository permission gate
            let (tx, rx) = oneshot::channel::<String>();
            {
                let mut guard = pending_ask.lock().await;
                guard.insert(task_id, tx);
            }
            let perm_msg = format!(
                "Permission: allow {agent_bg} ({chosen_model}) to create worktree & edit files in {repo_label}?"
            );
            let _ = app_bg.emit(
                "magi://prompt",
                json!({
                    "task_id": task_id,
                    "prompt": perm_msg,
                    "options": ["y", "n"],
                }),
            );
            let _ = app_bg.emit(
                "magi://log",
                json!({
                    "level": "warn",
                    "lvl": "warn",
                    "agent": "GATE",
                    "task_id": task_id,
                    "title": format!("#{task_id}"),
                    "msg": perm_msg,
                }),
            );
    rx.await.unwrap_or_else(|_| "n".to_string())
        };
        if !matches!(ans.trim().to_lowercase().as_str(), "y" | "yes" | "approve") {
            let _ = app_bg.emit(
                "magi://log",
                json!({
                    "level": "warn",
                    "lvl": "warn",
                    "agent": "GATE",
                    "task_id": task_id,
                    "title": format!("#{task_id}"),
                    "msg": "Denied by user — task left open",
                }),
            );
            let _ = store.log_event(task_id, "warn", "Denied by user — task left open");
            emit_state(&app_bg, &repo, &store, &usage);
            if let Ok(mut g) = running_cleanup.lock() {
                g.remove(&task_id);
            }
            return;
        }

        if let Ok(mut g) = usage.lock() {
            if agent_bg == "antigravity" {
                g.agy_runs += 1;
            } else {
                g.claude_runs += 1;
            }
        }
        let _ = app_bg.emit(
            "magi://log",
            json!({
                "level": "info",
                "lvl": "ok",
                "agent": agent_bg.to_uppercase(),
                "task_id": task_id,
                "title": format!("#{task_id}"),
                "msg": format!("auto-dispatched ({strength_bg} -> {chosen_model})"),
            }),
        );
        let _ = store.log_event(task_id, "ok", &format!("auto-dispatched ({strength_bg} -> {chosen_model})"));
        emit_state(&app_bg, &repo, &store, &usage);

        // Emit state every 2s while running so in_progress/needs_input/blocked/done appear live.
        let poll_app = app_bg.clone();
        let poll_repo = repo.clone();
        let poll_store = store.clone();
        let poll_usage = Arc::clone(&usage);
        // Stops on drop, so killing this task also stops its poller.
        let poll_task = AbortOnDrop(tauri::async_runtime::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(2));
            loop {
                ticker.tick().await;
                emit_state(&poll_app, &poll_repo, &poll_store, &poll_usage);
            }
        }));

        let mut reroute = false;
        let result = orch.run_task(task_id, &agent_bg).await;
        drop(poll_task);

        match result {
            Ok(task) => {
                let status = task.status.clone();
                let _ = store.log_event(task_id, "ok", &format!("task finished ({status})"));
                let _ = app_bg.emit(
                    "magi://log",
                    json!({
                        "level": "info",
                        "lvl": "ok",
                        "agent": agent_bg.to_uppercase(),
                        "task_id": task_id,
                        "title": format!("#{task_id}"),
                        "msg": format!("task finished ({status})"),
                    }),
                );
                if status == "done" {
                    spawn_codegraph_if_enabled(
                        app_bg.clone(),
                        repo.clone(),
                        store.clone(),
                        Arc::clone(&usage),
                        Arc::clone(&graph_busy),
                    );
                    if let Some(goal_id) = task.parent_id {
                        tauri::async_runtime::spawn(plan_after_scouts(
                            app_bg.clone(),
                            repo.clone(),
                            db_path_bg.clone(),
                            store.clone(),
                            goal_id,
                        ));
                    }
                    // The last scout is back: start the builders that were waiting on it.
                    if let Some(pid) = task.parent_id.filter(|_| magi_runners::is_scout(&task.title)) {
                        let waiting = store.list_tasks(None, Some(pid)).unwrap_or_default();
                        let scouting = waiting.iter().any(|t| magi_runners::is_scout(&t.title) && !matches!(t.status.as_str(), "done" | "cancelled"));
                        if !scouting && waiting.iter().any(|t| t.status == "open" && !magi_runners::waits_for_builds(&t.title, &t.description, "")) {
                            if let Err(e) = launch_children(&app_bg, &repo, &db_path_bg, &store, pid, None) {
                                let _ = app_bg.emit("magi://log", json!({ "level": "error", "lvl": "err", "agent": "MAGI", "task_id": pid, "title": "PLAN", "msg": e }));
                            }
                        }
                    }
                }
            }
            Err(magi_orchestrator::OrchestratorError::AntigravityOut) => reroute = true,
            Err(err) => {
                let reason = format!("Task failed: {err} — choose Retry to re-run, Skip, or Abort.");
                let _ = store.block_task(task_id, &agent_bg, &reason);
                let _ = store.log_event(task_id, "err", &reason);
                let _ = app_bg.emit(
                    "magi://log",
                    json!({
                        "level": "error",
                        "lvl": "err",
                        "agent": agent_bg.to_uppercase(),
                        "task_id": task_id,
                        "title": format!("#{task_id}"),
                        "msg": reason,
                    }),
                );
            }
        }
        if agent_bg == "antigravity" {
            spawn_agy_usage_refresh(Arc::clone(&usage));
        } else {
            spawn_claude_usage_refresh(Arc::clone(&usage));
        }
        if let Ok(mut g) = running_cleanup.lock() {
            g.remove(&task_id);
        }
        emit_state(&app_bg, &repo, &store, &usage);
        if let Some(task) = store.get_task(task_id).ok().flatten() {
            step_ended(&app_bg, &repo, &db_path_bg, &store, &task);
        }
        // After the cleanup above, or it would forget the new run's handle.
        if reroute {
            note_reroute(&app_bg, &store, task_id, &strength_bg);
            if let Err(e) = spawn_agent_task(app_bg.clone(), repo.clone(), db_path_bg.clone(), store.clone(), pending_ask_bg, running_cleanup, graph_busy, usage, task_id, "claude", &strength_bg) {
                let _ = store.log_event(task_id, "err", &e);
            }
        }
    });
    if let Ok(mut g) = running_tasks.lock() {
        g.insert(task_id, handle);
    }

    Ok(agent)
}

#[tauri::command]
async fn pick_folder() -> Result<Value, String> {
    let picked = tokio::task::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("Select target repository folder")
            .pick_folder()
    })
    .await
    .map_err(|e| format!("folder dialog failed: {e}"))?;
    Ok(json!({
        "ok": true,
        "path": picked.map(|p| p.to_string_lossy().to_string()),
    }))
}

#[tauri::command]
async fn answer_prompt(
    app: AppHandle,
    state: State<'_, AppState>,
    answer: String,
    task_id: Option<i64>,
) -> Result<Value, String> {
    let pending = Arc::clone(&state.pending_ask);
    let tx_opt = {
        let mut guard = pending.lock().await;
        if let Some(id) = task_id {
            guard.remove(&id)
        } else {
            let first_key = guard.keys().next().copied();
            first_key.and_then(|k| guard.remove(&k))
        }
    };
    if let Some(tx) = tx_opt {
        let _ = tx.send(answer.clone());
        let _ = app.emit(
            "magi://log",
            json!({
                "level": "info",
                "lvl": "you",
                "agent": "USER",
                "task_id": task_id,
                "title": task_id.map(|id| format!("#{id}")).unwrap_or_else(|| "GATE".to_string()),
                "msg": format!("prompt answered: {answer}"),
            }),
        );
        return Ok(json!({ "ok": true, "delivered": true }));
    }
    Ok(json!({ "ok": false, "delivered": false }))
}

#[tauri::command]
fn save_tree_snapshot(app: AppHandle, state: State<'_, AppState>) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    let tasks = store.list_tasks(None, None).map_err(|e| e.to_string())?;
    let branches = list_git_branches(&repo);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let dir = repo.join(".harness").join("snapshots");
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
    let out_path = dir.join(format!("trees-{ts}.json"));
    let payload = json!({
        "saved_at_unix": ts,
        "repo": repo.to_string_lossy(),
        "branches": branches,
        "tasks": tasks,
    });
    std::fs::write(
        &out_path,
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("failed to write snapshot: {e}"))?;
    let path_str = out_path.to_string_lossy().to_string();
    let _ = app.emit(
        "magi://log",
        json!({
            "level": "info",
            "lvl": "ok",
            "agent": "MAGI",
            "title": "SNAPSHOT",
            "msg": format!("Saved tree snapshot ({} tasks, {} branches) -> {path_str}", tasks.len(), branches.len()),
        }),
    );
    Ok(json!({
        "ok": true,
        "path": path_str,
        "task_count": tasks.len(),
        "branch_count": branches.len(),
    }))
}

/// Set Repo may only `git init` an existing, empty folder. Anything else would either
/// create a project out of a typo or commit every file already in the folder.
fn check_repo_target(repo: &Path) -> Result<(), String> {
    if !repo.is_dir() {
        return Err(format!(
            "{} does not exist. Create the folder first (Browse can do this).",
            repo.display()
        ));
    }
    if repo.join(".git").exists() {
        return Ok(());
    }
    let empty = std::fs::read_dir(repo)
        .map_err(|e| format!("cannot read {}: {e}", repo.display()))?
        .next()
        .is_none();
    if !empty {
        return Err(format!(
            "{} is not a git repository and is not empty. Run `git init` there yourself if you want MAGI to use it.",
            repo.display()
        ));
    }
    Ok(())
}

#[tauri::command]
fn set_repo(app: AppHandle, state: State<'_, AppState>, path: String) -> Result<Value, String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err("repo path cannot be empty".to_string());
    }
    let repo = PathBuf::from(trimmed);
    check_repo_target(&repo)?;
    if !repo.join(".git").exists() {
        git_cmd(&repo, &["init", "-b", "main"])?;
        let readme = repo.join("README.md");
        if !readme.exists() {
            let name = repo
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("project");
            std::fs::write(&readme, format!("# {name}\n"))
                .map_err(|e| format!("failed to write README.md: {e}"))?;
        }
        git_cmd(&repo, &["add", "-A"])?;
        git_cmd(&repo, &["commit", "-m", "Initial commit"])?;
    }

    let db_dir = repo.join(".harness");
    std::fs::create_dir_all(&db_dir)
        .map_err(|e| format!("failed to create {}: {e}", db_dir.display()))?;
    let db_path = db_dir.join("harness.db");
    let store = Store::open(&db_path).map_err(|e| format!("failed to open db: {e}"))?;
    store
        .init()
        .map_err(|e| format!("failed to init db schema: {e}"))?;

    {
        let mut g = state
            .ctx
            .lock()
            .map_err(|_| "repo context lock poisoned".to_string())?;
        g.repo = repo.clone();
        g.db_path = db_path;
        g.store = store.clone();
    }

    let repo_str = repo.to_string_lossy().to_string();
    let _ = app.emit(
        "magi://log",
        json!({
            "level": "info",
            "lvl": "ok",
            "agent": "MAGI",
            "title": "REPO",
            "msg": format!("Switched active repo to {repo_str}"),
        }),
    );
    emit_state(&app, &repo, &store, &state.usage);
    spawn_codegraph_if_enabled(
        app.clone(),
        repo.clone(),
        store,
        Arc::clone(&state.usage),
        Arc::clone(&state.graph_busy),
    );
    Ok(json!({
        "ok": true,
        "repo": repo_str,
    }))
}

#[tauri::command]
fn get_state(state: State<'_, AppState>) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    state_snapshot(&repo, &store, &state.usage)
}

#[tauri::command]
fn create_task(
    app: AppHandle,
    state: State<'_, AppState>,
    title: String,
    description: Option<String>,
    parent_id: Option<i64>,
) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    let desc = description.as_deref().unwrap_or("");
    let res = store
        .create_task(&title, desc, parent_id)
        .map_err(|e| e.to_string())?;
    emit_state(&app, &repo, &store, &state.usage);
    Ok(res)
}

#[tauri::command]
async fn decide_task(
    app: AppHandle,
    state: State<'_, AppState>,
    task_id: i64,
    decision: String,
    note: Option<String>,
) -> Result<Value, String> {
    let (repo, db_path, store) = state.ctx_clone()?;

    // If the orchestrator is already waiting on this decision, only hand it the answer:
    // it records the decision itself, and recording it twice fails the task.
    let before = store.get_task(task_id).map_err(|e| e.to_string())?;
    let awaiting = before
        .as_ref()
        .is_some_and(|t| t.status == "needs_input" || t.status == "blocked");
    if awaiting {
        if let Some(tx) = state.pending_ask.lock().await.remove(&task_id) {
            let reply = match note.as_deref() {
                Some(n) if !n.trim().is_empty() => format!("{decision}: {n}"),
                _ => decision,
            };
            let _ = tx.send(reply);
            return Ok(json!({ "ok": true }));
        }
    }

    let res = store
        .decide(task_id, &decision, note.as_deref())
        .map_err(|e| e.to_string())?;

    // Skipping refused work finishes the step, but the work itself never went in.
    if decision == "skip" && res["ok"] == true {
        if let Some(branch) = before.as_ref().filter(|t| t.review.is_some()).and_then(|t| t.branch_name.as_deref()) {
            let msg = format!("not merged. Branch {branch} kept. Skipped by you, so its work is not in the project.");
            let _ = store.log_event(task_id, "warn", &msg);
            let _ = app.emit(
                "magi://log",
                json!({ "level": "warn", "lvl": "warn", "agent": "MAGI", "task_id": task_id, "title": format!("#{task_id}"), "msg": msg }),
            );
        }
    }

    if res.get("ok").and_then(|v| v.as_bool()) == Some(true)
        && res.pointer("/task/status").and_then(|v| v.as_str()) == Some("in_progress")
    {
        let already_running = state
            .running_tasks
            .lock()
            .map(|g| g.contains_key(&task_id))
            .unwrap_or(false);
        if !already_running {
            let owner = res
                .pointer("/task/owner_agent")
                .and_then(|v| v.as_str())
                .unwrap_or("claude")
                .to_string();
            let desc = res.pointer("/task/description").and_then(|v| v.as_str()).unwrap_or("");
            let strength = parse_strength_from_desc(desc);
            let _ = spawn_agent_task(
                app.clone(),
                repo.clone(),
                db_path.clone(),
                store.clone(),
                Arc::clone(&state.pending_ask),
                Arc::clone(&state.running_tasks),
                Arc::clone(&state.graph_busy),
                Arc::clone(&state.usage),
                task_id,
                &owner,
                &strength,
            );
        }
    }
    // Skipped or aborted with no agent running, so nothing else would start the steps after it.
    if let Some(task) = store.get_task(task_id).ok().flatten().filter(|_| res["ok"] == true) {
        step_ended(&app, &repo, &db_path, &store, &task);
    }

    emit_state(&app, &repo, &store, &state.usage);
    Ok(res)
}

#[tauri::command]
fn send_user_message(
    app: AppHandle,
    state: State<'_, AppState>,
    to_agent: String,
    message: String,
    task_id: Option<i64>,
) -> Result<Value, String> {
    let (_repo, _db, store) = state.ctx_clone()?;
    let res = store
        .send_message(USER, &to_agent, &message, task_id)
        .map_err(|e| e.to_string())?;
    let _ = app.emit(
        "magi://log",
        json!({
            "level": "info",
            "lvl": "you",
            "agent": "USER",
            "task_id": task_id,
            "title": format!("-> {to_agent}"),
            "msg": message,
        }),
    );
    Ok(res)
}

#[tauri::command]
fn set_power_mode(
    app: AppHandle,
    state: State<'_, AppState>,
    mode: String,
) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    let actual = store.set_power_mode(&mode).map_err(|e| e.to_string())?;
    emit_state(&app, &repo, &store, &state.usage);
    let lvl = if actual == "low_power" { "warn" } else { "ok" };
    let _ = app.emit(
        "magi://log",
        json!({
            "level": lvl,
            "lvl": lvl,
            "agent": "MAGI",
            "title": "POWER",
            "msg": format!("power_mode set to {actual}"),
        }),
    );
    Ok(json!({
        "ok": true,
        "power_mode": actual,
    }))
}

fn query_nvidia_gpu() -> Option<Value> {
    let mut cmd = std::process::Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .to_string();
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 5 {
        return None;
    }
    Some(json!({
        "name": parts[0],
        "util_pct": parts[1].parse::<u32>().unwrap_or(0),
        "vram_used_mb": parts[2].parse::<u64>().unwrap_or(0),
        "vram_total_mb": parts[3].parse::<u64>().unwrap_or(0),
        "temp_c": parts[4].parse::<u32>().unwrap_or(0),
    }))
}

#[tauri::command]
async fn get_diagnostics(state: State<'_, AppState>) -> Result<Value, String> {
    let (cpu_pct, ram_used_mb, ram_total_mb, processes) = {
        let mut sys = state.sys.lock().map_err(|_| "sysinfo lock poisoned".to_string())?;
        sys.refresh_cpu_usage();
        sys.refresh_memory();
        sys.refresh_processes(ProcessesToUpdate::All, true);
        let used = sys.used_memory() / (1024 * 1024);
        let total = sys.total_memory() / (1024 * 1024);
        let cpus = sys.cpus().len().max(1) as f32;
        let mut procs: Vec<(f32, u64, u32, String, bool)> = sys
            .processes()
            .iter()
            .map(|(pid, p)| {
                let name = p.name().to_string_lossy().to_string();
                let lower = name.to_lowercase();
                let is_magi = lower.contains("ollama")
                    || lower.contains("claude")
                    || lower.contains("magi")
                    || lower.contains("codegraph")
                    || lower.contains("llama");
                let cpu = ((p.cpu_usage() / cpus) * 10.0).round() / 10.0;
                let mem_mb = p.memory() / (1024 * 1024);
                (cpu, mem_mb, pid.as_u32(), name, is_magi)
            })
            .collect();
        procs.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.cmp(&a.1))
        });
        let top: Vec<Value> = procs
            .into_iter()
            .take(12)
            .map(|(cpu, ram_mb, pid, name, is_magi)| {
                json!({
                    "pid": pid,
                    "name": name,
                    "cpu_pct": cpu,
                    "ram_mb": ram_mb,
                    "is_magi": is_magi,
                })
            })
            .collect();
        (sys.global_cpu_usage(), used, total, top)
    };

    let gpu = tokio::task::spawn_blocking(query_nvidia_gpu)
        .await
        .ok()
        .flatten();

    let ollama = match state
        .http
        .get("http://localhost:11434/api/ps")
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
            Ok(body) => body.get("models").and_then(|v| v.as_array()).map(|arr| {
                arr.iter()
                    .map(|m| {
                        let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("unknown");
                        let size_mb = m.get("size").and_then(|v| v.as_u64()).unwrap_or(0) / (1024 * 1024);
                        let vram_mb = m.get("size_vram").and_then(|v| v.as_u64()).unwrap_or(0) / (1024 * 1024);
                        let ram_mb = size_mb.saturating_sub(vram_mb);
                        json!({
                            "name": name,
                            "size_mb": size_mb,
                            "vram_mb": vram_mb,
                            "ram_mb": ram_mb,
                        })
                    })
                    .collect::<Vec<Value>>()
            }),
            Err(_) => None,
        },
        _ => None,
    };

    Ok(json!({
        "cpu_pct": cpu_pct,
        "ram_used_mb": ram_used_mb,
        "ram_total_mb": ram_total_mb,
        "gpu": gpu,
        "ollama": ollama,
        "processes": processes,
        "usage": usage_snapshot(&state.usage),
    }))
}

#[tauri::command]
async fn list_ollama_models(state: State<'_, AppState>) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    let selected = resolve_providers(&repo, &store)
        .into_iter()
        .find(|p| p.name == "ollama")
        .map(|p| p.model)
        .unwrap_or_default();

    let mut models: Vec<String> = Vec::new();
    if let Ok(resp) = state
        .http
        .get("http://localhost:11434/api/tags")
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(body) = resp.json::<Value>().await {
                if let Some(arr) = body.get("models").and_then(|v| v.as_array()) {
                    for m in arr {
                        if let Some(name) = m.get("name").and_then(|v| v.as_str()) {
                            models.push(name.to_string());
                        }
                    }
                }
            }
        }
    }
    if !selected.is_empty() && !models.iter().any(|m| m == &selected) {
        models.insert(0, selected.clone());
    }

    Ok(json!({
        "models": models,
        "selected": selected,
    }))
}

#[tauri::command]
fn set_ollama_model(
    app: AppHandle,
    state: State<'_, AppState>,
    model: String,
) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return Err("model name cannot be empty".to_string());
    }
    store
        .set_meta("ollama_model", trimmed)
        .map_err(|e| e.to_string())?;
    emit_state(&app, &repo, &store, &state.usage);
    let _ = app.emit(
        "magi://log",
        json!({
            "level": "info",
            "lvl": "ok",
            "agent": "BALTHASAR • 1",
            "title": "MODEL",
            "msg": format!("switched local Ollama model to {trimmed}"),
        }),
    );
    Ok(json!({
        "ok": true,
        "model": trimmed,
    }))
}

fn ensure_magi_md(repo: &Path) -> Result<String, String> {
    let path = repo.join("MAGI.md");
    if path.exists() {
        return std::fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()));
    }
    let name = repo
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("project");
    let template = format!(
        "# {name} — MAGI Context\n\n\
        ## Goal\n\
        Describe what this repository does and what you are building.\n\n\
        ## Architecture & Key Files\n\
        - List the main entry points and directories here.\n\n\
        ## Rules & Notes\n\
        - Use `codegraph explore \"<query>\"` when `.codegraph/` is present to save context/search time.\n"
    );
    std::fs::write(&path, &template)
        .map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    Ok(template)
}

#[tauri::command]
fn read_magi_md(state: State<'_, AppState>) -> Result<Value, String> {
    let (repo, _db, _store) = state.ctx_clone()?;
    let content = ensure_magi_md(&repo)?;
    Ok(json!({
        "ok": true,
        "path": repo.join("MAGI.md").to_string_lossy(),
        "content": content,
    }))
}

#[tauri::command]
fn save_magi_md(app: AppHandle, state: State<'_, AppState>, content: String) -> Result<Value, String> {
    let (repo, _db, _store) = state.ctx_clone()?;
    let path = repo.join("MAGI.md");
    std::fs::write(&path, &content)
        .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    let _ = app.emit(
        "magi://log",
        json!({
            "level": "info",
            "lvl": "ok",
            "agent": "MAGI",
            "title": "MAGI.md",
            "msg": format!("Saved {}", path.display()),
        }),
    );
    Ok(json!({ "ok": true }))
}

#[tauri::command]
fn set_token_savers(app: AppHandle, state: State<'_, AppState>, enabled: bool) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    store
        .set_meta("token_savers", if enabled { "true" } else { "false" })
        .map_err(|e| e.to_string())?;
    emit_state(&app, &repo, &store, &state.usage);
    Ok(json!({ "ok": true, "token_savers": enabled }))
}

#[tauri::command]
fn graph_map(state: State<'_, AppState>) -> Result<Value, String> {
    let (repo, _db, _store) = state.ctx_clone()?;
    if !repo.join(".codegraph").exists() {
        return Err("This repo has no CodeGraph index yet. Press Index Graph on the Harness tab.".into());
    }
    magi_core::graph::map(&repo).map_err(|e| e.to_string())
}

/// Read-only CodeGraph lookups for the Graph tab: `search`, `callers` or `callees` of a symbol.
#[tauri::command]
async fn graph_lookup(
    state: State<'_, AppState>,
    mode: String,
    symbol: String,
    file: Option<String>,
) -> Result<Value, String> {
    let (repo, _db, _store) = state.ctx_clone()?;
    if !repo.join(".codegraph").exists() {
        return Err("This repo has no CodeGraph index yet. Press Index Graph on the Harness tab.".into());
    }
    let sub = match mode.as_str() {
        "search" | "all" => "query",
        "callers" => "callers",
        "callees" => "callees",
        other => return Err(format!("unknown graph lookup: {other}")),
    };
    let mut cmd = tokio::process::Command::new(if cfg!(windows) { "codegraph.cmd" } else { "codegraph" });
    cmd.args([sub, "--json", "-l", if mode == "all" { "500" } else { "14" }]);
    if let Some(file) = file.filter(|f| !f.is_empty() && sub != "query") {
        cmd.arg("-f").arg(file);
    }
    cmd.arg("--")
        .arg(&symbol)
        .current_dir(&repo)
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    let out = tokio::time::timeout(Duration::from_secs(20), cmd.output())
        .await
        .map_err(|_| "CodeGraph took too long".to_string())?
        .map_err(|e| format!("failed to run codegraph: {e}"))?;
    let text = String::from_utf8_lossy(&out.stdout);
    serde_json::from_str(text.trim()).map_err(|_| {
        let msg = format!("{}{}", text, String::from_utf8_lossy(&out.stderr));
        msg.trim().chars().take(300).collect()
    })
}

#[tauri::command]
fn set_auto_codegraph(
    app: AppHandle,
    state: State<'_, AppState>,
    enabled: bool,
) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    store
        .set_meta("auto_codegraph", if enabled { "true" } else { "false" })
        .map_err(|e| e.to_string())?;
    let _ = app.emit(
        "magi://log",
        json!({
            "level": "info",
            "lvl": "ok",
            "agent": "GRAPH",
            "title": "CONFIG",
            "msg": format!("auto codegraph set to {}", if enabled { "ON" } else { "OFF" }),
        }),
    );
    emit_state(&app, &repo, &store, &state.usage);
    if enabled {
        spawn_codegraph_if_enabled(
            app,
            repo,
            store,
            Arc::clone(&state.usage),
            Arc::clone(&state.graph_busy),
        );
    }
    Ok(json!({
        "ok": true,
        "auto_codegraph": enabled,
    }))
}

fn launch_target(repo: &Path) -> Option<launch::Launch> {
    let mut git = std::process::Command::new("git");
    git.args(["log", "-n", "15", "--name-only", "--diff-filter=AM", "--pretty=format:"]).current_dir(repo);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        git.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let listing = git.output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    let recent: Vec<String> = listing.lines().filter(|l| !l.is_empty()).map(String::from).collect();
    launch::find(repo, &recent)
}

/// Whether every one of these steps has ended and something was built. A cancelled step holds up nothing.
/// Scouting only counts when the goal has no building steps.
fn all_built(steps: &[&Task]) -> bool {
    let building = steps.iter().any(|t| !magi_runners::is_scout(&t.title));
    steps.iter().all(|t| matches!(t.status.as_str(), "done" | "cancelled"))
        && steps.iter().any(|t| t.status == "done" && !(building && magi_runners::is_scout(&t.title)))
}

/// The steps that check the work and can start now, because every step that builds it has ended.
fn ready_checks(steps: &[Task]) -> Vec<&Task> {
    let (checks, builds): (Vec<&Task>, Vec<&Task>) =
        steps.iter().partition(|t| magi_runners::waits_for_builds(&t.title, &t.description, ""));
    if !all_built(&builds) {
        return Vec::new();
    }
    checks.into_iter().filter(|t| t.status == "open").collect()
}

/// Moves a goal on after one of its steps ended, however that happened: an agent finished it, or the user
/// skipped, aborted or killed it.
fn step_ended(app: &AppHandle, repo: &Path, db_path: &Path, store: &Store, step: &Task) {
    // Two steps can end at once, and each would start the same checks.
    static STARTING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let Some(goal_id) = step.parent_id else { return };
    let owner = step.owner_agent.as_deref().unwrap_or("");
    if !magi_runners::waits_for_builds(&step.title, &step.description, owner) {
        let _one_at_a_time = STARTING.lock();
        let state = app.state::<AppState>();
        let steps = store.list_tasks(None, Some(goal_id)).unwrap_or_default();
        for check in ready_checks(&steps) {
            // A step waiting for permission to start is still 'open'.
            if state.running_tasks.lock().is_ok_and(|g| g.contains_key(&check.id)) {
                continue;
            }
            let (agent, strength) = planned_runner(&check.description);
            let _ = spawn_agent_task(
                app.clone(),
                repo.to_path_buf(),
                db_path.to_path_buf(),
                store.clone(),
                Arc::clone(&state.pending_ask),
                Arc::clone(&state.running_tasks),
                Arc::clone(&state.graph_busy),
                Arc::clone(&state.usage),
                check.id,
                &agent,
                &strength,
            );
        }
    }
    offer_launch(app, repo, store, goal_id);
}

/// Asks whether to launch, once every part of a goal has finished and merged.
fn offer_launch(app: &AppHandle, repo: &Path, store: &Store, goal_id: i64) {
    let parts = store.list_tasks(None, Some(goal_id)).unwrap_or_default();
    // Scouting alone builds nothing: the real plan is still to come.
    if !all_built(&parts.iter().collect::<Vec<_>>()) || parts.iter().all(|t| magi_runners::is_scout(&t.title)) {
        return;
    }
    if let Some(target) = launch_target(repo) {
        let title = store.get_task(goal_id).ok().flatten().map(|t| t.title).unwrap_or_default();
        let _ = app.emit("magi://launch_offer", json!({ "goal_id": goal_id, "title": title, "what": target.describe(repo) }));
    }
}

#[tauri::command]
fn run_repo_preview(app: AppHandle, state: State<'_, AppState>) -> Result<Value, String> {
    let (repo, _db, _store) = state.ctx_clone()?;
    let target = launch_target(&repo).ok_or("nothing here I know how to launch")?;
    target.start(&repo).map_err(|e| format!("failed to launch: {e}"))?;
    let what = target.describe(&repo);
    let _ = app.emit(
        "magi://log",
        json!({ "level": "info", "lvl": "ok", "agent": "PREVIEW", "title": "LAUNCH", "msg": what }),
    );
    Ok(json!({ "ok": true, "mode": "launch", "target": what }))
}

#[tauri::command]
async fn index_codegraph(app: AppHandle, state: State<'_, AppState>) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    let action: &'static str = if repo.join(".codegraph").exists() {
        "sync"
    } else {
        "init"
    };
    let output = run_codegraph_cmd(repo.clone(), action).await?;

    let _ = app.emit(
        "magi://log",
        json!({
            "level": "info",
            "lvl": "ok",
            "agent": "GRAPH",
            "title": action.to_uppercase(),
            "msg": if output.is_empty() { format!("codegraph {action} complete") } else { output.lines().take(3).collect::<Vec<_>>().join(" | ") },
        }),
    );
    emit_state(&app, &repo, &store, &state.usage);
    Ok(json!({
        "ok": true,
        "action": action,
        "output": output,
    }))
}

const SKIP_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    ".venv",
    "venv",
    "dist",
    "build",
    "__pycache__",
    ".next",
    ".codegraph",
];

fn collect_repo_files(repo: &Path, max_files: usize) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut stack: Vec<(PathBuf, usize)> = vec![(repo.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        if files.len() >= max_files || depth > 4 {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut subdirs = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                if !SKIP_DIRS.iter().any(|skip| *skip == name_str) {
                    subdirs.push(path);
                }
            } else if ft.is_file() {
                if let Ok(rel) = path.strip_prefix(repo) {
                    files.push(rel.to_path_buf());
                    if files.len() >= max_files {
                        break;
                    }
                }
            }
        }
        subdirs.sort();
        for sub in subdirs.into_iter().rev() {
            stack.push((sub, depth + 1));
        }
    }
    files.sort();
    files
}

fn read_text_file_safe(repo: &Path, rel: &Path, max_chars: usize) -> Option<String> {
    let canon_repo = std::fs::canonicalize(repo).ok()?;
    let canon_file = std::fs::canonicalize(repo.join(rel)).ok()?;
    if !canon_file.starts_with(&canon_repo) {
        return None;
    }
    let meta = std::fs::metadata(&canon_file).ok()?;
    if !meta.is_file() || meta.len() > 64 * 1024 {
        return None;
    }
    let bytes = std::fs::read(&canon_file).ok()?;
    if bytes.iter().take(4096).any(|b| *b == 0) {
        return None;
    }
    let text = String::from_utf8_lossy(&bytes);
    let mut out: String = text.chars().take(max_chars).collect();
    if text.chars().count() > max_chars {
        out.push_str("\n... [truncated]");
    }
    Some(out)
}

fn build_repo_context_for_chat(repo: &Path, messages: &[magi_runners::ChatMessage]) -> String {
    let rel_files = collect_repo_files(repo, 150);
    let has_codegraph = repo.join(".codegraph").exists();

    let mut out = format!(
        "\n\nRepo snapshot ({} files shown, .codegraph: {}):",
        rel_files.len().min(120),
        if has_codegraph { "present" } else { "missing" }
    );
    if rel_files.is_empty() {
        out.push_str("\n(no files found in active repo)");
        return out;
    }
    for rel in rel_files.iter().take(120) {
        out.push_str("\n- ");
        out.push_str(&rel.to_string_lossy().replace('\\', "/"));
    }

    let query = messages
        .iter()
        .rev()
        .filter(|m| m.role == "user")
        .take(2)
        .map(|m| m.content.to_lowercase())
        .collect::<Vec<_>>()
        .join("\n");

    let wants_overview = [
        "file", "folder", "repo", "project", "content", "what's in", "whats in",
        "what is in", "list", "structure", "overview", "show me", "read", "check",
    ]
    .iter()
    .any(|kw| query.contains(kw));

    let mut selected: Vec<PathBuf> = Vec::new();
    for rel in &rel_files {
        let rel_norm = rel.to_string_lossy().replace('\\', "/").to_lowercase();
        let base = rel
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let exact_match = query.contains(&rel_norm);
        let base_match = base.len() >= 3 && query.contains(&base);
        let readme_match = wants_overview && base.starts_with("readme");
        if exact_match || base_match || readme_match {
            selected.push(rel.clone());
        }
    }

    if selected.is_empty() && wants_overview && rel_files.len() <= 6 {
        selected = rel_files.clone();
    }

    let mut total_chars = 0usize;
    let max_total = 12_000usize;
    let per_file = 4_000usize;
    let mut attached = Vec::new();
    for rel in selected {
        if total_chars >= max_total {
            break;
        }
        let budget = per_file.min(max_total - total_chars);
        if let Some(content) = read_text_file_safe(repo, &rel, budget) {
            total_chars += content.chars().count();
            let label = rel.to_string_lossy().replace('\\', "/");
            attached.push(format!("--- {} ---\n{}", label, content.trim_end()));
        }
    }
    if !attached.is_empty() {
        out.push_str("\n\nFile contents:\n");
        out.push_str(&attached.join("\n\n"));
    }
    out
}

async fn run_codegraph_explore(repo: &Path, query: &str) -> Option<String> {
    if !repo.join(".codegraph").exists() {
        return None;
    }
    let short_q: String = query.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(180).collect();
    if short_q.is_empty() {
        return None;
    }
    let exe = if cfg!(windows) { "codegraph.cmd" } else { "codegraph" };
    let mut cmd = tokio::process::Command::new(exe);
    cmd.args(["explore", &short_q])
        .current_dir(repo)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);

    let Ok(Ok(out)) = tokio::time::timeout(Duration::from_secs(10), cmd.output()).await else {
        return None;
    };
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        return None;
    }
    let mut clipped: String = text.chars().take(4000).collect();
    if text.chars().count() > 4000 {
        clipped.push_str("\n... [truncated]");
    }
    Some(clipped)
}

/// What the local model is told MAGI can do. Add a line there when you add a feature.
const FEATURES: &str = include_str!("../magi-features.md");

async fn build_balthasar_system_prompt(
    repo: &Path,
    store: &Store,
    messages: &[magi_runners::ChatMessage],
) -> String {
    let power_mode = store.get_power_mode().unwrap_or_else(|_| "normal".to_string());
    let tasks = store.list_tasks(None, None).unwrap_or_default();
    let numbers = debug::numbers(&tasks);
    let task_lines = if tasks.is_empty() {
        "none".to_string()
    } else {
        tasks
            .iter()
            .skip(tasks.len().saturating_sub(15)) // the newest, which are the ones asked about
            .map(|t| {
                let owner = t.owner_agent.as_deref().unwrap_or("unassigned");
                let summary: String = t.summary.as_deref().unwrap_or("").chars().take(160).collect();
                if summary.is_empty() {
                    format!("#{} [{}] ({}) {}", numbers[&t.id], t.status, owner, t.title)
                } else {
                    format!("#{} [{}] ({}) {} — {}", numbers[&t.id], t.status, owner, t.title, summary)
                }
            })
            .collect::<Vec<_>>()
            .join("; ")
    };
    let magi_ctx: String = std::fs::read_to_string(repo.join("MAGI.md"))
        .unwrap_or_default()
        .chars()
        .take(2000)
        .collect();
    let magi_block = if magi_ctx.trim().is_empty() {
        String::new()
    } else {
        format!("\n\nRepo context (MAGI.md):\n{}", magi_ctx.trim())
    };
    let repo_block = build_repo_context_for_chat(repo, messages);
    let latest_user = messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.as_str())
        .unwrap_or("");
    let cg_block = match run_codegraph_explore(repo, latest_user).await {
        Some(cg) => format!("\n\nCodeGraph explore:\n{cg}"),
        None => String::new(),
    };
    format!(
        "You are BALTHASAR-1, the coordinator and repo-inspection chat for the MAGI multi-agent harness. \
        You CAN view the active repo's file list, file contents, and CodeGraph explore output provided below — never claim you cannot view or read files. \
        Report exact file names, contents, symbols, and task statuses concisely from the provided data. \
        If a codebase or question is too large or complex for you to analyze alone, honestly say so and suggest clicking 'Plan & Delegate' so you can dispatch Claude/Antigravity to scout & summarize the relevant modules first. \
        If the user asks about a file whose contents are not attached below, tell them the exact path from the file list to ask for. \
        You cannot edit files or start subagents directly from plain chat; tell the user to click a task tree to approve/run it or use 'Plan & Delegate' for changes.\n\
        {FEATURES}\n\
        Live state — Active repo: {} | Power mode: {} | Current tasks: {}{}{}{}",
        repo.to_string_lossy(),
        power_mode,
        task_lines,
        magi_block,
        repo_block,
        cg_block
    )
}

#[tauri::command]
fn set_coordinator_mode(
    app: AppHandle,
    state: State<'_, AppState>,
    mode: String,
) -> Result<Value, String> {
    let normalized = match mode.trim().to_lowercase().as_str() {
        "claude" => "claude",
        "local" => "local",
        other => return Err(format!("invalid coordinator_mode: {other} (expected 'local' or 'claude')")),
    };
    let (repo, _db, store) = state.ctx_clone()?;
    store
        .set_meta("coordinator_mode", normalized)
        .map_err(|e| e.to_string())?;
    let _ = app.emit(
        "magi://log",
        json!({
            "level": "info",
            "lvl": "ok",
            "agent": "BALTHASAR • 1",
            "title": "MODE",
            "msg": format!("coordinator switched to {}", if normalized == "claude" { "CLAUDE CODE" } else { "LOCAL (OLLAMA)" }),
        }),
    );
    emit_state(&app, &repo, &store, &state.usage);
    Ok(json!({ "ok": true, "coordinator_mode": normalized }))
}

/// True when Claude's whole output is a limit/API notice rather than an answer.
/// Answers that merely talk about rate limits or quotas must get through.
fn is_limit_notice(stdout: &str) -> bool {
    let low = stdout.trim().to_lowercase().replace('’', "'");
    low.len() < 200
        && (low.starts_with("you've hit your")
            || low.starts_with("api error:")
            || low.contains("usage limit reached"))
}

async fn run_claude_text(
    prompt: &str,
    model: &str,
    timeout_secs: u64,
    usage: &Arc<std::sync::Mutex<UsageStats>>,
) -> Option<String> {
    run_claude_text_in(prompt, model, timeout_secs, usage, None).await
}

async fn run_claude_text_in(
    prompt: &str,
    model: &str,
    timeout_secs: u64,
    usage: &Arc<std::sync::Mutex<UsageStats>>,
    cwd: Option<&Path>,
) -> Option<String> {
    let out_of_quota = usage
        .lock()
        .ok()
        .and_then(|g| g.claude_limits.clone())
        .map(|l| l.session_pct == Some(100) || l.week_pct == Some(100))
        .unwrap_or(false);
    if out_of_quota {
        return None;
    }

    let mut cmd = tokio::process::Command::new("claude");
    cmd.args(["-p", prompt, "--model", model, "--output-format", "text"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);

    let Ok(Ok(out)) = tokio::time::timeout(Duration::from_secs(timeout_secs), cmd.output()).await
    else {
        return None;
    };
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if out.status.success() && !stdout.is_empty() && !is_limit_notice(&stdout) {
        spawn_claude_usage_refresh(Arc::clone(usage));
        Some(stdout)
    } else {
        None
    }
}

/// Expand a slash command in the newest user message before any model sees it.
/// `Ok(Err(reply))` means code already answered; `Ok(Ok(Some(name)))` means the
/// model's answer is a draft of the skill `name`.
fn apply_skill(
    messages: &mut [magi_runners::ChatMessage],
) -> Result<Result<Option<String>, Value>, String> {
    let Some(at) = messages.iter().rposition(|m| m.role == "user") else {
        return Ok(Ok(None));
    };
    let replies: Vec<&str> = messages[..at]
        .iter()
        .filter(|m| m.role == "assistant")
        .map(|m| m.content.as_str())
        .collect();
    let turn = skills::chat_turn(&skills::user_dir(), &messages[at].content, &replies)
        .map_err(|e| e.to_string())?;
    Ok(match turn {
        Turn::Pass => Ok(None),
        Turn::Expanded(text) => {
            messages[at].content = text;
            Ok(None)
        }
        Turn::Draft { name, prompt } => {
            messages[at].content = prompt;
            Ok(Some(name))
        }
        Turn::Reply(reply) => Err(json!({ "ok": true, "provider": "MAGI", "reply": reply })),
    })
}

fn as_draft(mut res: Value, draft: Option<String>) -> Value {
    if let Some(name) = draft {
        let text = res["reply"].as_str().unwrap_or_default();
        res["reply"] = json!(skills::draft_reply(&name, text));
    }
    res
}

#[tauri::command]
async fn quick_chat(
    state: State<'_, AppState>,
    model_id: String,
    mut messages: Vec<magi_runners::ChatMessage>,
) -> Result<Value, String> {
    match apply_skill(&mut messages)? {
        Ok(draft) => Ok(as_draft(quick_chat_model(state, model_id, messages).await?, draft)),
        Err(reply) => Ok(reply),
    }
}

async fn quick_chat_model(
    state: State<'_, AppState>,
    model_id: String,
    messages: Vec<magi_runners::ChatMessage>,
) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    let chat_dir = std::env::temp_dir().join("magi_quick_chat");
    let _ = std::fs::create_dir_all(&chat_dir);
    let mut prompt = String::new();
    for m in &messages {
        prompt.push_str(&format!("{}: {}\n", m.role.to_uppercase(), m.content));
    }
    prompt.push_str("\nRespond concisely and helpfully.");

    if let Some(claude_model) = model_id.strip_prefix("claude:") {
        let model = match claude_model.trim().to_lowercase().as_str() {
            "opus" => "opus",
            "sonnet" => "sonnet",
            _ => "haiku",
        };
        if let Some(reply) =
            run_claude_text_in(&prompt, model, 120, &state.usage, Some(&chat_dir)).await
        {
            return Ok(json!({
                "ok": true,
                "provider": format!("CLAUDE ({})", model.to_uppercase()),
                "reply": reply,
            }));
        }
        let router = BackupPowerRouter::new(Some(resolve_providers(&repo, &store)));
        let (_p, reply, _t) = router
            .chat_with_options(&messages, Some(FEATURES), 4096, Duration::from_secs(300), Some(false))
            .await
            .map_err(|e| e.to_string())?;
        return Ok(json!({
            "ok": true,
            "provider": "OMEGA FAILSAFE (LOCAL NO-THINK)",
            "reply": reply,
            "failsafe": true,
        }));
    }

    if let Some(agy_tier) = model_id.strip_prefix("agy:") {
        let strength = match agy_tier.trim().to_lowercase().as_str() {
            "neon" | "heavy" => "heavy",
            "carbon" | "medium" => "medium",
            _ => "light",
        };
        let model = gemini_model_for_strength(strength);
        let mut cmd = tokio::process::Command::new("agy");
        cmd.args([
            "-p",
            &prompt,
            "--model",
            model,
            "--output-format",
            "text",
            "--print-timeout",
            "90s",
        ])
        .current_dir(&chat_dir)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000);

        let out = tokio::time::timeout(Duration::from_secs(100), cmd.output())
            .await
            .map_err(|_| "agy quick_chat timed out".to_string())?
            .map_err(|e| format!("failed to spawn agy: {e}"))?;
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !out.status.success() || stdout.is_empty() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(if stderr.is_empty() {
                "agy returned no output".to_string()
            } else {
                stderr
            });
        }
        spawn_agy_usage_refresh(Arc::clone(&state.usage));
        return Ok(json!({
            "ok": true,
            "provider": format!("GEMINI ({})", agy_tier.trim().to_uppercase()),
            "reply": stdout,
        }));
    }

    let ollama_model = model_id
        .strip_prefix("ollama:")
        .unwrap_or(&model_id)
        .trim()
        .to_string();
    let mut providers = resolve_providers(&repo, &store);
    if !ollama_model.is_empty() {
        for p in &mut providers {
            if p.name == "ollama" {
                p.model = ollama_model.clone();
            }
        }
    }
    let router = BackupPowerRouter::new(Some(providers));
    let (provider, reply, _t) = router
        .chat_with_options(&messages, Some(FEATURES), 4096, Duration::from_secs(300), None)
        .await
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "ok": true,
        "provider": if ollama_model.is_empty() {
            provider.to_uppercase()
        } else {
            format!("OLLAMA ({ollama_model})")
        },
        "reply": reply,
    }))
}

#[tauri::command]
async fn pick_chat_file() -> Result<Value, String> {
    let picked = tokio::task::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("Attach text/code file to chat")
            .pick_file()
    })
    .await
    .map_err(|e| format!("file dialog failed: {e}"))?;
    let Some(path) = picked else {
        return Ok(json!({ "ok": true, "name": Value::Null }));
    };
    let meta = std::fs::metadata(&path).map_err(|e| format!("cannot read file: {e}"))?;
    if meta.len() > 64 * 1024 {
        return Err("File is larger than 64 KB — please attach a smaller text/code file.".to_string());
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("cannot read file: {e}"))?;
    if bytes.iter().take(4096).any(|b| *b == 0) {
        return Err("Binary files are not supported in Quick Chat yet.".to_string());
    }
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "file.txt".to_string());
    let content = String::from_utf8_lossy(&bytes).to_string();
    Ok(json!({ "ok": true, "name": name, "content": content }))
}

#[tauri::command]
async fn open_popout_window(app: AppHandle, view: String) -> Result<Value, String> {
    let target_view = match view.trim().to_ascii_lowercase().as_str() {
        "chat" => "chat",
        "graph" => "graph",
        _ => "harness",
    };
    let label = format!("magi-popout-{target_view}-{}", now_epoch_s());
    let title = match target_view {
        "chat" => "MAGI // Quick Chat",
        "graph" => "MAGI // Code Graph",
        _ => "MAGI // Harness",
    };
    let url = tauri::WebviewUrl::App(format!("index.html?view={target_view}").into());
    tauri::WebviewWindowBuilder::new(&app, &label, url)
        .title(title)
        .inner_size(1100.0, 780.0)
        .build()
        .map_err(|e| format!("failed to open popout window: {e}"))?;
    Ok(json!({ "ok": true, "label": label, "view": target_view }))
}

#[tauri::command]
async fn local_chat(
    state: State<'_, AppState>,
    mut messages: Vec<magi_runners::ChatMessage>,
) -> Result<Value, String> {
    match apply_skill(&mut messages)? {
        Ok(draft) => {
            let store = state.ctx_clone()?.2;
            let reply = local_chat_model(state, messages).await?;
            // A skill draft is text to save, so nothing in it is a request to act.
            Ok(match draft {
                Some(_) => as_draft(reply, draft),
                None => debug::take_actions(reply, &store),
            })
        }
        Err(reply) => Ok(reply),
    }
}

async fn local_chat_model(
    state: State<'_, AppState>,
    messages: Vec<magi_runners::ChatMessage>,
) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    let mut system = build_balthasar_system_prompt(&repo, &store, &messages).await;
    let latest = messages.iter().rev().find(|m| m.role == "user").map_or("", |m| m.content.as_str());
    system.push_str(&debug::context(&repo, &store, &state, latest));
    if coordinator_mode(&store) == "claude" {
        let mut prompt = system.clone();
        prompt.push_str("\n\nConversation:\n");
        for m in &messages {
            prompt.push_str(&format!("{}: {}\n", m.role.to_uppercase(), m.content));
        }
        prompt.push_str("\nAnswer the user concisely and directly.");
        if let Some(reply) = run_claude_text(&prompt, "sonnet", 120, &state.usage).await {
            return Ok(json!({
                "ok": true,
                "provider": "CLAUDE (SONNET)",
                "reply": reply,
                "truncated": false,
            }));
        }
        let router = BackupPowerRouter::new(Some(resolve_providers(&repo, &store)));
        let (_provider, reply, truncated) = router
            .chat_with_options(&messages, Some(&system), 4096, Duration::from_secs(300), Some(false))
            .await
            .map_err(|e| e.to_string())?;
        return Ok(json!({
            "ok": true,
            "provider": "OMEGA FAILSAFE (LOCAL NO-THINK)",
            "reply": reply,
            "failsafe": true,
            "truncated": truncated,
        }));
    }
    let router = BackupPowerRouter::new(Some(resolve_providers(&repo, &store)));
    let (provider, reply, truncated) = router
        .chat_with_options(&messages, Some(&system), 4096, Duration::from_secs(300), None)
        .await
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "ok": true,
        "provider": provider,
        "reply": reply,
        "truncated": truncated,
    }))
}

#[tauri::command]
async fn escalate_haiku(
    state: State<'_, AppState>,
    mut messages: Vec<magi_runners::ChatMessage>,
) -> Result<Value, String> {
    match apply_skill(&mut messages)? {
        Ok(draft) => {
            let store = state.ctx_clone()?.2;
            let reply = escalate_haiku_model(state, messages).await?;
            Ok(match draft {
                Some(_) => as_draft(reply, draft),
                None => debug::take_actions(reply, &store),
            })
        }
        Err(reply) => Ok(reply),
    }
}

async fn escalate_haiku_model(
    state: State<'_, AppState>,
    messages: Vec<magi_runners::ChatMessage>,
) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    let mut system = build_balthasar_system_prompt(&repo, &store, &messages).await;
    let latest = messages.iter().rev().find(|m| m.role == "user").map_or("", |m| m.content.as_str());
    system.push_str(&debug::context(&repo, &store, &state, latest));

    let mut prompt = system.clone();
    prompt.push_str("\n\nConversation:\n");
    for m in &messages {
        prompt.push_str(&format!("{}: {}\n", m.role.to_uppercase(), m.content));
    }
    prompt.push_str("\nAnswer the user concisely and directly.");

    if let Some(reply) = run_claude_text(&prompt, "haiku", 90, &state.usage).await {
        return Ok(json!({
            "ok": true,
            "provider": "HAIKU",
            "reply": reply,
            "failsafe": false,
            "truncated": false,
        }));
    }

    // Omega Failsafe: Claude out of quota or unavailable -> local Ollama with thinking OFF
    let router = BackupPowerRouter::new(Some(resolve_providers(&repo, &store)));
    let (_provider, reply, truncated) = router
        .chat_with_options(&messages, Some(&system), 4096, Duration::from_secs(300), Some(false))
        .await
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "ok": true,
        "provider": "OMEGA FAILSAFE (LOCAL NO-THINK)",
        "reply": reply,
        "failsafe": true,
        "truncated": truncated,
    }))
}

fn parse_agent_from_desc(desc: &str) -> String {
    let low = desc.to_lowercase();
    if low.contains("[agent: antigravity") {
        "antigravity".to_string()
    } else if low.contains("[agent: local") {
        "local".to_string()
    } else {
        "claude".to_string()
    }
}

fn parse_strength_from_desc(desc: &str) -> String {
    let low = desc.to_lowercase();
    if low.contains("strength: heavy") {
        "heavy".to_string()
    } else if low.contains("strength: light") {
        "light".to_string()
    } else {
        "medium".to_string()
    }
}

/// Who runs a planned task, and how strong a model.
fn planned_runner(desc: &str) -> (String, String) {
    match parse_agent_from_desc(desc).as_str() {
        // No agent runner drives the local model, so these would never start.
        "local" => ("claude".to_string(), "light".to_string()),
        agent => (agent.to_string(), parse_strength_from_desc(desc)),
    }
}

#[tauri::command]
fn list_rules(state: State<'_, AppState>) -> Result<Value, String> {
    let (repo, _db, store) = state.ctx_clone()?;
    let rules = magi_core::rules::load(&repo).map_err(|e| e.to_string())?;
    Ok(json!({ "rules": rules, "today": store.today().map_err(|e| e.to_string())? }))
}

#[tauri::command]
fn add_rule(state: State<'_, AppState>, text: String, kind: String, value: String) -> Result<(), String> {
    let (repo, _db, store) = state.ctx_clone()?;
    let value = value.trim().to_string();
    let rule = magi_core::rules::Rule {
        text: if text.trim().is_empty() { value.clone() } else { text.trim().to_string() },
        forbid: (kind == "forbid").then(|| value.clone()),
        run: (kind == "run").then_some(value),
        added: store.today().map_err(|e| e.to_string())?,
        by: "you".to_string(),
        approved: true,
    };
    magi_core::rules::add(&repo, rule).map(|_| ()).map_err(|e| e.to_string())
}

/// Approve a proposal, or remove a rule. `text` guards against the list having changed since it was drawn.
#[tauri::command]
fn settle_rule(state: State<'_, AppState>, index: usize, text: String, keep: bool) -> Result<(), String> {
    let (repo, _db, _store) = state.ctx_clone()?;
    let mut rules = magi_core::rules::load(&repo).map_err(|e| e.to_string())?;
    if rules.get(index).map(|r| r.text.as_str()) != Some(text.as_str()) {
        return Err("the rules changed; try again".to_string());
    }
    if keep {
        rules[index].approved = true;
    } else {
        rules.remove(index);
    }
    magi_core::rules::save(&repo, &rules).map_err(|e| e.to_string())
}

/// The planner's reason for a subtask lives on the task, so a plan reviewed later still has it.
fn with_why(desc: String, spec: &magi_runners::Subtask) -> String {
    if spec.why.is_empty() {
        desc
    } else {
        format!("{desc}\nWhy: {}", spec.why.replace('\n', " "))
    }
}

/// What the planner gets to see besides the request: file names and earlier requests.
fn planner_context(repo: &Path, store: &Store) -> String {
    let mut cmd = std::process::Command::new("git");
    cmd.args(["ls-files"]).current_dir(repo);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let listing = cmd.output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    let mut files: Vec<&str> = listing.lines().take(150).collect();
    if listing.lines().count() > files.len() {
        files.push("(more files not listed)");
    }
    let goals: Vec<String> = store
        .list_tasks(None, None)
        .unwrap_or_default()
        .into_iter()
        .filter(|t| t.parent_id.is_none())
        .map(|t| format!("- {}", t.title.chars().take(200).collect::<String>()))
        .collect();
    let recent = &goals[goals.len().saturating_sub(5)..];
    let rules: String = magi_core::rules::load(repo)
        .unwrap_or_default()
        .into_iter()
        .filter(|r| r.approved)
        .map(|r| format!("\n- {}", r.text))
        .collect();
    let rules = if rules.is_empty() { rules } else { format!("\n\nProject rules every change must follow:{rules}") };
    format!(
        "Project files:\n{}\n\nEarlier requests in this project, oldest first:\n{}{rules}",
        files.join("\n"),
        if recent.is_empty() { "(none)".to_string() } else { recent.join("\n") }
    )
}

/// Splits `goal` into subtasks and gives each kind of work to the agent the user chose for it.
async fn route(
    repo: &Path,
    store: &Store,
    usage: &Arc<std::sync::Mutex<UsageStats>>,
    goal: &str,
    context: &str,
) -> Result<(String, String, Vec<magi_runners::Subtask>), String> {
    let (provider, reasoning, mut specs) = split_goal(repo, store, usage, goal, context).await?;
    magi_runners::apply_routes(&plan::task_routes(store), &mut specs);
    Ok((provider, reasoning, specs))
}

/// Asks the coordinator (Claude or the local model) to split `goal` into subtasks.
async fn split_goal(
    repo: &Path,
    store: &Store,
    usage: &Arc<std::sync::Mutex<UsageStats>>,
    goal: &str,
    context: &str,
) -> Result<(String, String, Vec<magi_runners::Subtask>), String> {
    let mut claude_plan: Option<(String, String, Vec<magi_runners::Subtask>)> = None;
    if coordinator_mode(store) == "claude" {
        let decomp_prompt = format!(
            "You are BALTHASAR-1, the router for a multi-agent coding harness. \
            If the user message is casual conversation, a greeting, or a simple question needing NO code changes or subagents, reply ONLY with []. \
            Use the MINIMUM number of subtasks needed: prefer 1 'claude' subtask for small or single-file builds; \
            only split into 2-4 'claude' subtasks when changes genuinely span separate modules/files. \
            If the goal is too complex or targets a large unfamiliar codebase (like a massive Roblox game) to plan safely without reading it first, \
            return 1-2 read-only scout/recon subtasks (title starting with 'Scout:' or 'Recon:', assigned to 'claude' and/or 'antigravity', strength 'light' or 'medium') \
            instructing them to inspect the relevant files/CodeGraph and post a concise architectural summary via post_update. \
            Otherwise, end with 1 concise test-suite & verification subtask assigned to 'antigravity' (strength 'light' or 'medium' for simple tests). \
            Reply ONLY with a JSON array of objects having keys: 'title' (string), 'description' (string), \
            'agent' ('claude', 'antigravity', or 'local'), and 'strength' ('light', 'medium', or 'heavy').{rule}\n\n{context}\n\nGoal: {goal}",
            rule = magi_runners::PLANNER_CONTEXT_RULE
        );
        if let Some(raw) = run_claude_text(&decomp_prompt, "sonnet", 120, usage).await {
            let (reasoning, reply) = magi_runners::split_reasoning(&raw);
            if let Ok(mut parsed) = magi_runners::extract_json_array(&reply) {
                magi_runners::ensure_test_suite_subtask(goal, &mut parsed);
                claude_plan = Some(("claude-sonnet".to_string(), reasoning, parsed));
            }
        }
    }
    let planned = match claude_plan {
        Some(p) => Ok(p),
        None => {
            let router = BackupPowerRouter::new(Some(resolve_providers(repo, store)));
            router.decompose(goal, context).await.map_err(|e| e.to_string())
        }
    };
    // A request to build something must never end as small talk.
    let why_not = match &planned {
        Ok((_, _, specs)) if specs.is_empty() => "returned an empty plan".to_string(),
        Err(e) => format!("failed ({e})"),
        Ok(_) => return planned,
    };
    if !magi_runners::asks_for_work(goal) {
        return planned;
    }
    let reasoning = format!("The planner {why_not}, so the whole request goes to Claude as one build.");
    Ok(("MAGI fallback".to_string(), reasoning, magi_runners::whole_goal_plan(goal)))
}

#[tauri::command]
async fn plan_goal(
    app: AppHandle,
    state: State<'_, AppState>,
    goal: String,
) -> Result<Value, String> {
    let (repo, _db_path, store) = state.ctx_clone()?;
    let skill = skills::expand_goal(&skills::user_dir(), &goal).map_err(|e| e.to_string())?;
    let scout = skill.as_ref().is_some_and(|(name, _)| name == "scout");
    // The task keeps what was typed; the planner reads the expanded wording.
    let asked = skill.map_or_else(|| goal.clone(), |(_, text)| text);
    let (provider, reasoning, specs) = if scout {
        // One read-only agent. Nothing to split, so no planner model is asked.
        let spec = magi_runners::Subtask {
            title: format!("Scout: {}", goal.trim()["/scout".len()..].trim()),
            description: asked,
            agent: "claude".to_string(),
            strength: "light".to_string(),
            why: String::new(),
            kind: "scout".to_string(),
        };
        let mut specs = vec![spec];
        magi_runners::apply_routes(&plan::task_routes(&store), &mut specs);
        ("MAGI".to_string(), String::new(), specs)
    } else {
        let context = planner_context(&repo, &store);
        route(&repo, &store, &state.usage, &asked, &context).await?
    };

    if specs.is_empty() {
        let _ = app.emit(
            "magi://log",
            json!({
                "level": "info",
                "lvl": "ok",
                "agent": "BALTHASAR • 1",
                "title": "ROUTE",
                "msg": "No subagents needed for casual message",
            }),
        );
        return Ok(json!({
            "ok": true,
            "provider": provider,
            "chat_only": true,
            "subtasks": [],
        }));
    }

    let mut desc = format!("Decomposed by {provider} (awaiting plan approval)");
    if !reasoning.is_empty() {
        desc.push_str(&format!("\nReasoning: {reasoning}"));
    }
    let parent_res = store
        .create_task(&goal, &desc, None)
        .map_err(|e| e.to_string())?;
    if parent_res.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        let msg = parent_res
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("failed to create parent task");
        return Err(msg.to_string());
    }
    let parent = parent_res.get("task").cloned().ok_or("missing parent task")?;
    let parent_id = parent
        .get("id")
        .and_then(|v| v.as_i64())
        .ok_or("missing parent task id")?;
    let mut subtasks = Vec::new();
    let mut md_rows = Vec::new();
    for spec in specs {
        let child_desc = format!(
            "{}\n{}",
            magi_runners::task_tag(&spec.agent, &spec.strength, &spec.kind),
            spec.description
        );
        let child_desc = with_why(child_desc, &spec);
        let child_res = store
            .create_task(&spec.title, &child_desc, Some(parent_id))
            .map_err(|e| e.to_string())?;
        if child_res.get("ok").and_then(|v| v.as_bool()) == Some(true) {
            if let Some(child) = child_res.get("task").cloned() {
                let cid = child.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
                md_rows.push(format!(
                    "| #{cid} | {} | `{}` | `{}` | {} |",
                    spec.title.replace('|', "/"),
                    spec.agent,
                    spec.strength,
                    spec.description.replace('\n', " ").replace('|', "/")
                ));
                subtasks.push(child);
            }
        }
    }

    let plan_md = format!(
        "# Delegation Plan #{parent_id}\n\n\
        **Goal:** {goal}\n\
        **Coordinator:** `{provider}`\n\
        **Subtasks:** {}\n\n\
        | Task | Title | Agent | Strength | Description |\n\
        |---|---|---|---|---|\n{}\n\n\
        > Review before launching. Type any overrides below and click **Approve & Run Plan**.\n",
        subtasks.len(),
        md_rows.join("\n")
    );
    let harness_dir = repo.join(".harness");
    let _ = std::fs::create_dir_all(&harness_dir);
    let plan_path = harness_dir.join(format!("plan-{parent_id}.md"));
    let _ = std::fs::write(&plan_path, &plan_md);

    let _ = app.emit(
        "magi://log",
        json!({
            "level": "info",
            "lvl": "ok",
            "agent": "MAGI",
            "title": "PLAN",
            "msg": format!("wrote {} ({} subtasks awaiting approval)", plan_path.display(), subtasks.len()),
        }),
    );
    emit_state(&app, &repo, &store, &state.usage);
    let auto = plan::run_mode(&store) == "auto";
    if auto {
        approve_plan(app.clone(), state.clone(), parent_id, None).await?;
    }
    Ok(json!({
        "ok": true,
        "auto": auto,
        "provider": provider,
        "chat_only": false,
        "task": parent,
        "subtasks": subtasks,
        "plan_md": plan_md,
        "plan_path": plan_path.to_string_lossy(),
    }))
}

/// Starts a goal's open subtasks: the ones that build first, the ones that check only when no others are left.
fn launch_children(
    app: &AppHandle,
    repo: &Path,
    db_path: &Path,
    store: &Store,
    parent_id: i64,
    overrides: Option<&str>,
) -> Result<Vec<i64>, String> {
    let state = app.state::<AppState>();
    let children = store.list_tasks(None, Some(parent_id)).map_err(|e| e.to_string())?;
    let override_txt = overrides.map(str::trim).filter(|s| !s.is_empty());

    let mut builders = Vec::new();
    let mut checkers = Vec::new();
    for ch in children {
        if ch.status != "open" {
            continue;
        }
        let (agent, strength) = planned_runner(&ch.description);
        if let Some(ov) = override_txt {
            let _ = store.send_message(
                USER,
                &agent,
                &format!("[OPERATOR OVERRIDE] {ov}"),
                Some(ch.id),
            );
        }
        if magi_runners::waits_for_builds(&ch.title, &ch.description, "") {
            checkers.push((ch.id, agent, strength));
        } else {
            builders.push((ch.id, agent, strength));
        }
    }

    // Builders wait for the scouts, or they decide before anyone has looked.
    let scouts: Vec<i64> = store
        .list_tasks(None, Some(parent_id))
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|t| magi_runners::is_scout(&t.title) && !matches!(t.status.as_str(), "done" | "cancelled"))
        .map(|t| t.id)
        .collect();
    if builders.iter().any(|(id, ..)| scouts.contains(id)) {
        builders.retain(|(id, ..)| scouts.contains(id));
    }

    let to_spawn = if builders.is_empty() { checkers } else { builders };
    let mut spawned = Vec::new();
    for (cid, agent, strength) in to_spawn {
        if spawn_agent_task(
            app.clone(),
            repo.to_path_buf(),
            db_path.to_path_buf(),
            store.clone(),
            Arc::clone(&state.pending_ask),
            Arc::clone(&state.running_tasks),
            Arc::clone(&state.graph_busy),
            Arc::clone(&state.usage),
            cid,
            &agent,
            &strength,
        )
        .is_ok()
        {
            spawned.push(cid);
        }
    }
    emit_state(app, repo, store, &state.usage);
    Ok(spawned)
}

/// Once a goal's scouts have all reported, plan the build from what they found and ask to start it.
async fn plan_after_scouts(app: AppHandle, repo: PathBuf, db_path: PathBuf, store: Store, goal_id: i64) {
    static BUSY: std::sync::Mutex<Vec<(PathBuf, i64)>> = std::sync::Mutex::new(Vec::new());
    let Ok(tasks) = store.list_tasks(None, None) else { return };
    let Some(goal) = tasks.iter().find(|t| t.id == goal_id && t.owner_agent.is_none() && t.status == "open") else { return };
    let children: Vec<_> = tasks.iter().filter(|t| t.parent_id == Some(goal_id)).collect();
    let scouted = children.iter().all(|t| magi_runners::is_scout(&t.title) && matches!(t.status.as_str(), "done" | "cancelled"))
        && children.iter().any(|t| t.status == "done");
    let key = (repo.clone(), goal_id);
    {
        let Ok(mut busy) = BUSY.lock() else { return };
        if !scouted || busy.contains(&key) {
            return;
        }
        busy.push(key.clone());
    }
    let log = |level: &str, msg: String| {
        let _ = app.emit("magi://log", json!({ "level": level, "lvl": level, "agent": "MAGI", "task_id": goal_id, "title": "PLAN", "msg": msg }));
    };
    let reports: String = children
        .iter()
        .filter_map(|t| t.summary.as_deref())
        .map(|r| r.chars().take(4000).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n\n");
    let context = format!(
        "{}\n\nThe scouting for the current request is done. Return the subtasks that carry it out now, and no scouts.\nScout report:\n{reports}",
        planner_context(&repo, &store)
    );
    log("info", "scouting done, planning the build".to_string());
    let state = app.state::<AppState>();
    match route(&repo, &store, &state.usage, &goal.title, &context).await {
        Ok((_, _, specs)) => {
            let mut added = Vec::new();
            for spec in specs.iter().filter(|s| !magi_runners::is_scout(&s.title)) {
                let desc = format!(
                    "{}\n{}\n\nScout report:\n{reports}",
                    magi_runners::task_tag(&spec.agent, &spec.strength, &spec.kind),
                    spec.description
                );
                let made = store.create_task(&spec.title, &with_why(desc, spec), Some(goal_id));
                if made.is_ok_and(|v| v["ok"] == true) {
                    added.push(format!("{} ({})", spec.title, spec.agent));
                }
            }
            if added.is_empty() {
                log("warn", "the planner found nothing to build, closing the goal".to_string());
                let _ = store.close_goal(goal_id);
                emit_state(&app, &repo, &store, &state.usage);
            } else {
                emit_state(&app, &repo, &store, &state.usage);
                // Auto mode starts the build without asking.
                let go = plan::run_mode(&store) == "auto" || {
                    let question = format!("Scouting done. Start the build? {}", added.join("; "));
                    let (tx, rx) = oneshot::channel::<String>();
                    state.pending_ask.lock().await.insert(goal_id, tx);
                    let _ = app.emit("magi://prompt", json!({ "task_id": goal_id, "prompt": question, "options": ["y", "n"] }));
                    log("warn", question);
                    let ans = rx.await.unwrap_or_else(|_| "n".to_string());
                    matches!(ans.trim().to_lowercase().as_str(), "y" | "yes" | "approve")
                };
                if go {
                    if let Err(e) = launch_children(&app, &repo, &db_path, &store, goal_id, None) {
                        log("err", e);
                    }
                }
            }
        }
        Err(e) => log("err", format!("could not plan the build: {e}")),
    }
    if let Ok(mut busy) = BUSY.lock() {
        busy.retain(|k| k != &key);
    }
}

#[tauri::command]
async fn approve_plan(
    app: AppHandle,
    state: State<'_, AppState>,
    parent_id: i64,
    overrides: Option<String>,
) -> Result<Value, String> {
    let (repo, db_path, store) = state.ctx_clone()?;
    let spawned = launch_children(&app, &repo, &db_path, &store, parent_id, overrides.as_deref())?;
    Ok(json!({ "ok": true, "spawned": spawned }))
}

#[tauri::command]
async fn kill_task_tree(
    app: AppHandle,
    state: State<'_, AppState>,
    task_id: i64,
) -> Result<Value, String> {
    let (repo, db_path, store) = state.ctx_clone()?;
    let removed = store
        .delete_task_tree(task_id)
        .map_err(|e| e.to_string())?;
    let count = removed.len();

    let mut kill_ids: Vec<i64> = removed.iter().map(|t| t.id).collect();
    if !kill_ids.contains(&task_id) {
        kill_ids.push(task_id);
    }
    let handles: Vec<_> = state
        .running_tasks
        .lock()
        .map(|mut g| kill_ids.iter().filter_map(|id| g.remove(id)).collect())
        .unwrap_or_default();
    for handle in handles {
        handle.abort();
        // Wait until the task is really gone (agent processes killed) before removing worktrees.
        let _ = handle.await;
    }
    {
        let mut guard = state.pending_ask.lock().await;
        for id in &kill_ids {
            guard.remove(id);
        }
    }

    let wm = WorktreeManager::new(&repo, None);
    for t in &removed {
        if let Some(owner) = t.owner_agent.as_deref() {
            let _ = wm.remove(owner, t.id, false).await;
        }
    }

    let _ = app.emit(
        "magi://log",
        json!({
            "level": "error",
            "lvl": "err",
            "agent": "MAGI",
            "title": "KILL",
            "msg": format!("KILLED task tree #{task_id} ({count} tasks removed)"),
        }),
    );
    // The steps after it may have been waiting for this one only.
    if let Some(step) = removed.iter().find(|t| t.id == task_id && !matches!(t.status.as_str(), "done" | "cancelled")) {
        step_ended(&app, &repo, &db_path, &store, step);
    }
    emit_state(&app, &repo, &store, &state.usage);
    Ok(json!({
        "ok": true,
        "removed": count,
    }))
}

#[tauri::command]
async fn run_task(
    app: AppHandle,
    state: State<'_, AppState>,
    task_id: i64,
    agent: String,
    strength: Option<String>,
) -> Result<Value, String> {
    let (repo, db_path, store) = state.ctx_clone()?;
    let strength = match strength {
        Some(s) => s,
        None => {
            let task = store.get_task(task_id).map_err(|e| e.to_string())?;
            parse_strength_from_desc(task.as_ref().map_or("", |t| t.description.as_str()))
        }
    };
    let actual_agent = spawn_agent_task(
        app.clone(),
        repo.clone(),
        db_path,
        store.clone(),
        Arc::clone(&state.pending_ask),
        Arc::clone(&state.running_tasks),
        Arc::clone(&state.graph_busy),
        Arc::clone(&state.usage),
        task_id,
        &agent,
        &strength,
    )?;
    emit_state(&app, &repo, &store, &state.usage);
    Ok(json!({
        "ok": true,
        "started": true,
        "task_id": task_id,
        "agent": actual_agent,
    }))
}

#[tauri::command]
async fn refresh_claude_usage(state: State<'_, AppState>) -> Result<Value, String> {
    let snap = fetch_claude_limits().await;
    if let Ok(mut g) = state.usage.lock() {
        g.claude_limits = Some(snap.clone());
    }
    Ok(json!({
        "ok": snap.error.is_none(),
        "claude_limits": snap,
    }))
}

#[tauri::command]
async fn refresh_agy_usage(state: State<'_, AppState>) -> Result<Value, String> {
    let snap = fetch_agy_limits().await;
    if let Ok(mut g) = state.usage.lock() {
        g.agy_limits = Some(snap.clone());
    }
    Ok(json!({
        "ok": snap.error.is_none(),
        "agy_limits": snap,
    }))
}

pub fn run() {
    let state = AppState::from_env().expect("failed to initialize MAGI app state");
    tauri::Builder::default()
        .manage(state)
        .setup(|app| {
            let st = app.state::<AppState>();
            if let Ok((repo, _db, store)) = st.ctx_clone() {
                spawn_codegraph_if_enabled(
                    app.handle().clone(),
                    repo,
                    store,
                    Arc::clone(&st.usage),
                    Arc::clone(&st.graph_busy),
                );
            }
            let usage_bg = Arc::clone(&st.usage);
            tauri::async_runtime::spawn(async move {
                loop {
                    let (c_snap, a_snap) = tokio::join!(fetch_claude_limits(), fetch_agy_limits());
                    if let Ok(mut g) = usage_bg.lock() {
                        g.claude_limits = Some(c_snap);
                        g.agy_limits = Some(a_snap);
                    }
                    tokio::time::sleep(Duration::from_secs(180)).await;
                }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            pick_folder,
            list_rules,
            add_rule,
            settle_rule,
            answer_prompt,
            save_tree_snapshot,
            set_repo,
            get_state,
            create_task,
            decide_task,
            send_user_message,
            set_power_mode,
            get_diagnostics,
            refresh_claude_usage,
            refresh_agy_usage,
            list_ollama_models,
            set_ollama_model,
            read_magi_md,
            save_magi_md,
            set_auto_codegraph,
            set_token_savers,
            debug::task_history,
            debug::prod_task,
            debug::settle_proposal,
            debug::set_auto_prod,
            graph_lookup,
            graph_map,
            set_coordinator_mode,
            plan::set_run_mode,
            plan::set_task_route,
            plan::save_plan,
            plan::revise_plan,
            index_codegraph,
            run_repo_preview,
            quick_chat,
            pick_chat_file,
            open_popout_window,
            local_chat,
            escalate_haiku,
            plan_goal,
            approve_plan,
            kill_task_tree,
            run_task,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> magi_runners::ChatMessage {
        magi_runners::ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
        }
    }

    #[test]
    fn repo_context_lists_and_reads_small_repo_and_skips_git_and_binary() {
        let dir = std::env::temp_dir().join(format!("magi_ctx_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".git")).unwrap();
        std::fs::write(dir.join(".git/HEAD"), "ref: refs/heads/main").unwrap();
        std::fs::write(dir.join("snake.py"), "print('hi')").unwrap();
        std::fs::write(dir.join("img.bin"), [0u8, 1, 2, 3]).unwrap();

        let ctx = build_repo_context_for_chat(&dir, &[msg("user", "what files are in this repo?")]);
        assert!(ctx.contains("snake.py"), "expected snake.py in: {ctx}");
        assert!(ctx.contains("print('hi')"), "expected snake.py contents in: {ctx}");
        assert!(!ctx.contains(".git/HEAD"), "should skip .git: {ctx}");
        assert!(!ctx.contains("--- img.bin ---"), "should skip binary: {ctx}");

        let traversed = read_text_file_safe(&dir, Path::new("../outside.txt"), 100);
        assert!(traversed.is_none(), "path traversal must be blocked");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn checks_start_once_every_building_step_has_ended() {
        let dir = std::env::temp_dir().join(format!("magi-checks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let store = Store::open(dir.join("t.db")).unwrap();
        store.init().unwrap();
        let goal = store.create_task("goal", "", None).unwrap()["task"]["id"].as_i64().unwrap();
        for (title, desc) in [
            ("Scout: look", ""),
            ("a", "[agent: claude | strength: light | kind: build]"),
            ("b", "[agent: claude | strength: light | kind: build]"),
            ("check", "[agent: claude | strength: light | kind: test]"),
        ] {
            store.create_task(title, desc, Some(goal)).unwrap();
        }
        let ready = |statuses: [&str; 4]| {
            let mut steps = store.list_tasks(None, Some(goal)).unwrap();
            steps.iter_mut().zip(statuses).for_each(|(t, s)| t.status = s.to_string());
            ready_checks(&steps).len()
        };
        assert_eq!(ready(["done", "done", "in_progress", "open"]), 0, "one is still being built or merged");
        assert_eq!(ready(["done", "done", "blocked", "open"]), 0);
        assert_eq!(ready(["done", "done", "done", "open"]), 1);
        assert_eq!(ready(["done", "done", "cancelled", "open"]), 1, "a cancelled step stalled the check");
        assert_eq!(ready(["done", "cancelled", "cancelled", "open"]), 0, "nothing was built");
        assert_eq!(ready(["done", "done", "done", "in_progress"]), 0, "already started");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn set_repo_only_initialises_empty_folders() {
        let dir = std::env::temp_dir().join(format!("magi_target_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(check_repo_target(&dir).is_err(), "missing folder");
        std::fs::create_dir_all(&dir).unwrap();
        assert!(check_repo_target(&dir).is_ok(), "empty folder");
        std::fs::write(dir.join("notes.txt"), "x").unwrap();
        assert!(check_repo_target(&dir).is_err(), "non-empty, no git");
        std::fs::create_dir_all(dir.join(".git")).unwrap();
        assert!(check_repo_target(&dir).is_ok(), "existing repo");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn limit_notice_is_not_triggered_by_answers_about_limits() {
        assert!(is_limit_notice("You've hit your limit · resets 9pm"));
        assert!(is_limit_notice("Claude AI usage limit reached|1700000000"));
        assert!(!is_limit_notice("A rate limit caps requests; a quota caps total usage."));
    }

    #[test]
    fn parse_agy_usage_extracts_gemini_limits() {
        let sample = "\
Gemini Models\tWeekly Limit Remaining\t65%\t2027-01-03T17:44:59Z
Gemini Models\tFive Hour Limit Remaining\t95%\t2026-12-29T19:03:45Z
Claude and GPT models\tWeekly Limit Remaining\t0%\t2027-01-03T17:40:15Z
";
        let snap = parse_agy_usage(sample);
        assert_eq!(snap.session_pct, Some(5));
        assert_eq!(snap.session_reset_iso.as_deref(), Some("2026-12-29T19:03:45Z"));
        assert_eq!(snap.week_pct, Some(35));
        assert_eq!(snap.week_reset_iso.as_deref(), Some("2027-01-03T17:44:59Z"));
        assert!(snap.error.is_none());
    }

    #[test]
    fn parse_claude_usage_extracts_session_and_week() {
        let sample = "\
You are currently using your subscription to power your Claude Code usage

Current session: 45% used · 2h 22m of 5h · resets Dec 29, 9:50pm (Asia/Singapore)
Current week (all models): 7% used · day 1 of 7 · resets Jan 5, 2027, 7am (Asia/Singapore)
";
        let snap = parse_claude_usage(sample);
        assert_eq!(snap.session_pct, Some(45));
        assert_eq!(snap.session_window.as_deref(), Some("2h 22m of 5h"));
        assert_eq!(snap.session_reset.as_deref(), Some("Dec 29, 9:50pm"));
        assert_eq!(snap.week_pct, Some(7));
        assert_eq!(snap.week_reset.as_deref(), Some("Jan 5, 2027, 7am"));
        assert!(snap.error.is_none());
    }

    #[test]
    fn repo_context_attaches_explicitly_named_file_in_larger_repo() {
        let dir = std::env::temp_dir().join(format!("magi_ctx_big_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        for i in 0..8 {
            std::fs::write(dir.join(format!("file_{i}.txt")), format!("content {i}")).unwrap();
        }
        std::fs::write(dir.join("src/app.js"), "console.log('ok')").unwrap();

        let ctx = build_repo_context_for_chat(&dir, &[msg("user", "check src/app.js")]);
        assert!(ctx.contains("src/app.js"), "expected path in listing: {ctx}");
        assert!(ctx.contains("console.log('ok')"), "expected named file content: {ctx}");
        assert!(!ctx.contains("content 3"), "should not attach unmentioned file: {ctx}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
