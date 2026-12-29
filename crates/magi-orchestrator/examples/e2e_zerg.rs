use std::collections::HashMap;
use std::fmt::Write as _;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use magi_core::db::Store;
use magi_orchestrator::{AskFn, Orchestrator, SayFn};
use magi_runners::{
    claude_model_for_strength, ensure_test_suite_subtask, extract_json_array,
    gemini_model_for_strength, AntigravityRunner, ClaudeRunner, Runner, Subtask,
};
use serde_json::{json, Value};

const OLLAMA_URL: &str = "http://localhost:11434/v1/chat/completions";
const OLLAMA_MODEL: &str = "qwen3:4b";
const REPORT_PATH: &str =
    r"C:\Users\Ian\.gemini\antigravity\brain\ae7edcd3-ecf4-472d-a1e4-f3c31908621b\magi_e2e_report.md";
const BASE_DIR: &str = r"C:\Users\Ian\Downloads\test project";

const DECOMPOSE_SYSTEM: &str = "You are BALTHASAR-1, the router for a multi-agent coding harness. \
    If the user message is casual conversation, a greeting (e.g. 'what's up', 'hi', 'thanks'), \
    or a simple question that needs NO code changes or subagents, reply ONLY with []. \
    Otherwise, break the coding/build goal into at most 4 implementation subtasks (assigned to 'claude') \
    plus 1 final test-suite & verification subtask (assigned to 'antigravity'), replying ONLY with a JSON array \
    of objects having keys: 'title' (string), 'description' (string), \
    'agent' ('claude', 'antigravity', or 'local'), and 'strength' ('light', 'medium', or 'heavy').";

struct GameGoal {
    slug: &'static str,
    goal: &'static str,
}

fn init_fresh_repo(path: &Path) -> Result<(), String> {
    if path.exists() {
        let _ = std::fs::remove_dir_all(path);
    }
    std::fs::create_dir_all(path).map_err(|e| format!("mkdir {}: {e}", path.display()))?;
    std::fs::write(path.join(".gitignore"), ".harness/\n")
        .map_err(|e| format!("write .gitignore: {e}"))?;

    for args in [
        vec!["init"],
        vec!["add", ".gitignore"],
        vec!["commit", "-m", "chore: initial empty repo"],
    ] {
        let out = Command::new("git")
            .args(&args)
            .current_dir(path)
            .output()
            .map_err(|e| format!("git {:?}: {e}", args))?;
        if !out.status.success() {
            return Err(format!(
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
    }
    Ok(())
}

fn auto_answer_prompt(prompt: &str) -> String {
    let low = prompt.to_lowercase();
    if low.contains("decision") && low.contains("retry") {
        "skip: auto-skip in e2e harness".to_string()
    } else if low.contains("decision") && low.contains("approve") {
        "approve: auto-approved in e2e harness".to_string()
    } else if low.contains("merge") {
        "n".to_string()
    } else {
        "y".to_string()
    }
}

fn git_status_short(dir: &Path) -> String {
    match Command::new("git")
        .args(["status", "--short"])
        .current_dir(dir)
        .output()
    {
        Ok(o) => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        Err(e) => format!("(git status failed: {e})"),
    }
}

fn index_html_info(dir: &Path) -> String {
    let p = dir.join("index.html");
    match std::fs::metadata(&p) {
        Ok(m) => format!("exists ({} bytes)", m.len()),
        Err(_) => "missing".to_string(),
    }
}

async fn call_ollama_decompose(
    client: &reqwest::Client,
    goal: &str,
) -> (u128, String, String, String, String, Option<Value>) {
    let started = Instant::now();
    let body = json!({
        "model": OLLAMA_MODEL,
        "messages": [
            { "role": "system", "content": DECOMPOSE_SYSTEM },
            { "role": "user", "content": goal }
        ],
        "max_tokens": 4096,
    });
    let resp = match client
        .post(OLLAMA_URL)
        .bearer_auth("ollama")
        .timeout(Duration::from_secs(180))
        .json(&body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            return (
                started.elapsed().as_millis(),
                "error".to_string(),
                String::new(),
                String::new(),
                format!("request error: {e}"),
                None,
            );
        }
    };
    let elapsed_ms = started.elapsed().as_millis();
    let payload: Value = match resp.json().await {
        Ok(v) => v,
        Err(e) => {
            return (
                elapsed_ms,
                "json_error".to_string(),
                String::new(),
                String::new(),
                format!("json decode error: {e}"),
                None,
            );
        }
    };
    let finish = payload
        .pointer("/choices/0/finish_reason")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let msg = payload.pointer("/choices/0/message");
    let reasoning = msg
        .and_then(|m| m.get("reasoning").or_else(|| m.get("reasoning_content")))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let content = msg
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let usage = payload.get("usage").cloned();
    (elapsed_ms, finish, reasoning, content, String::new(), usage)
}

async fn run_one_subtask(
    repo: &Path,
    db_path: &Path,
    mcp_exe: &Path,
    task_id: i64,
    agent: &str,
    strength: &str,
    report: &mut String,
) -> (String, u128, String, String) {
    let logs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let logs_say = Arc::clone(&logs);
    let started = Instant::now();
    let say: SayFn = Arc::new(move |level: &str, msg: &str| {
        let elapsed_s = started.elapsed().as_secs_f32();
        if let Ok(mut g) = logs_say.lock() {
            g.push(format!("[+{elapsed_s:.1}s] [{level}] {msg}"));
        }
    });

    let logs_ask = Arc::clone(&logs);
    let ask: AskFn = Arc::new(move |prompt: String| -> Pin<Box<dyn Future<Output = String> + Send>> {
        let ans = auto_answer_prompt(&prompt);
        let logs_ask = Arc::clone(&logs_ask);
        Box::pin(async move {
            if let Ok(mut g) = logs_ask.lock() {
                g.push(format!("[ASK] {prompt} => AUTO: {ans}"));
            }
            ans
        })
    });

    let mut runners: HashMap<String, Arc<dyn Runner>> = HashMap::new();
    runners.insert(
        "claude".to_string(),
        Arc::new(ClaudeRunner::new(
            Some(claude_model_for_strength(strength).to_string()),
            None,
            None,
        )),
    );
    runners.insert(
        "antigravity".to_string(),
        Arc::new(AntigravityRunner::new().with_model(gemini_model_for_strength(strength).to_string())),
    );

    let orch = match Orchestrator::new(
        repo.to_path_buf(),
        db_path.to_path_buf(),
        mcp_exe.to_path_buf(),
        runners,
        say,
        ask,
        Duration::from_secs(180),
        None,
    ) {
        Ok(o) => o,
        Err(e) => return ("init_error".to_string(), 0, e.to_string(), "missing".to_string()),
    };

    let wt_path = orch
        .worktree_manager()
        .root
        .join(format!("{agent}-{task_id}"));

    let run_started = Instant::now();
    let result = tokio::time::timeout(
        Duration::from_secs(180),
        orch.run_task(task_id, agent),
    )
    .await;
    let elapsed_ms = run_started.elapsed().as_millis();

    let status = match result {
        Ok(Ok(task)) => task.status,
        Ok(Err(e)) => format!("error: {e}"),
        Err(_) => "timeout (180s)".to_string(),
    };

    let wt_status = if wt_path.exists() {
        git_status_short(&wt_path)
    } else {
        "(no worktree)".to_string()
    };
    let html_info = if wt_path.exists() {
        index_html_info(&wt_path)
    } else {
        "missing".to_string()
    };

    let _ = writeln!(
        report,
        "#### Task #{task_id} — `{agent}` (`{strength}`)\n\
        - **Result:** `{status}`\n\
        - **Elapsed:** `{elapsed_ms} ms`\n\
        - **Worktree:** `{}`\n\
        - **`index.html`:** `{html_info}`\n\
        - **`git status --short`:** `{}`\n\n\
        <details><summary>Execution log</summary>\n\n```text",
        wt_path.display(),
        if wt_status.is_empty() { "(clean)" } else { &wt_status }
    );
    if let Ok(g) = logs.lock() {
        for line in g.iter().take(120) {
            let _ = writeln!(report, "{line}");
        }
        if g.len() > 120 {
            let _ = writeln!(report, "... ({} more lines truncated)", g.len() - 120);
        }
    }
    let _ = writeln!(report, "```\n</details>\n");

    (status, elapsed_ms, wt_status, html_info)
}

#[tokio::main]
async fn main() {
    let goals = [
        GameGoal {
            slug: "magi-tetris",
            goal: "Build a playable self-contained HTML5 Tetris game in index.html",
        },
        GameGoal {
            slug: "magi-snake",
            goal: "Build a playable self-contained HTML5 Snake game in index.html",
        },
        GameGoal {
            slug: "magi-sudoku",
            goal: "Build a playable self-contained HTML5 Sudoku game in index.html",
        },
    ];

    let mcp_exe = std::env::current_dir()
        .unwrap()
        .join("target")
        .join("debug")
        .join(if cfg!(windows) { "magi-mcp.exe" } else { "magi-mcp" });
    let client = reqwest::Client::new();

    let mut report = String::new();
    let _ = writeln!(
        report,
        "# MAGI End-to-End Test Run Report\n\n\
        - **Coordinator model:** `{OLLAMA_MODEL}` (thinking ON, `max_tokens: 4096`)\n\
        - **Claude runner:** `claude` CLI (strength -> `claude_model_for_strength`)\n\
        - **Antigravity runner:** `agy` CLI (Gemini-only, `agy` available = `{}`)\n\
        - **MCP server binary:** `{}` (exists = `{}`)\n\
        - **Per-subtask timeout:** `180s`\n\n---\n",
        AntigravityRunner::new().available(),
        mcp_exe.display(),
        mcp_exe.exists()
    );

    let mut summary_rows = Vec::new();

    for g in &goals {
        println!("=== Starting {} ===", g.slug);
        let repo = PathBuf::from(BASE_DIR).join(g.slug);
        if let Err(e) = init_fresh_repo(&repo) {
            eprintln!("init_fresh_repo {} failed: {e}", g.slug);
            let _ = writeln!(report, "## `{}`\n\nERROR: `{e}`\n", g.slug);
            continue;
        }
        let db_path = repo.join(".harness").join("harness.db");
        let _ = std::fs::create_dir_all(repo.join(".harness"));
        let store = Store::open(&db_path).expect("open store");
        store.init().expect("init store");

        let (ms, finish, reasoning, content, req_err, usage) =
            call_ollama_decompose(&client, g.goal).await;
        println!(
            "  [BALTHASAR] {}ms finish={} reasoning_chars={} content_chars={} err={}",
            ms,
            finish,
            reasoning.len(),
            content.len(),
            req_err
        );

        let parsed_res = extract_json_array(&content);
        let (raw_count, final_specs, guardrail_added) = match &parsed_res {
            Ok(list) => {
                let mut after = list.clone();
                ensure_test_suite_subtask(g.goal, &mut after);
                let added = after.len() > list.len()
                    || (list.len() >= 5
                        && after.last().map(|s| s.title.as_str())
                            == Some("Build test suite & verify changes"));
                (list.len(), after, added)
            }
            Err(_) => (0, Vec::<Subtask>::new(), false),
        };

        let _ = writeln!(
            report,
            "## `{}`\n\n**Goal:** {}\n\n### 1. Balthasar (`{OLLAMA_MODEL}`) Decomposition\n\
            - **Elapsed:** `{ms} ms`\n\
            - **Finish reason:** `{finish}`\n\
            - **Usage:** `{}`\n\
            - **Raw parsed subtasks:** `{raw_count}` (parse error: `{}`)\n\
            - **Guardrail appended Antigravity test suite:** `{guardrail_added}`\n\
            - **Final subtask count:** `{}`\n",
            g.slug,
            g.goal,
            usage.map(|u| u.to_string()).unwrap_or_else(|| "none".into()),
            parsed_res.as_ref().err().map(|e| e.to_string()).unwrap_or_else(|| "none".into()),
            final_specs.len()
        );
        if !req_err.is_empty() {
            let _ = writeln!(report, "- **Request error:** `{req_err}`\n");
        }

        let _ = writeln!(
            report,
            "\n#### Full Thought Process (`reasoning`)\n\n```text\n{}\n```\n",
            if reasoning.trim().is_empty() { "(empty)" } else { reasoning.trim() }
        );
        let _ = writeln!(
            report,
            "#### Raw Output (`content`)\n\n```text\n{}\n```\n",
            if content.trim().is_empty() { "(empty)" } else { content.trim() }
        );

        let _ = writeln!(report, "#### Final Subtasks (post-guardrail)\n");
        for (i, s) in final_specs.iter().enumerate() {
            let _ = writeln!(
                report,
                "{}. **`{}`** (`{}` / `{}`) — {}",
                i + 1,
                s.title,
                s.agent,
                s.strength,
                s.description
            );
        }
        let _ = writeln!(report, "\n### 2. Orchestrator Execution\n");

        if final_specs.is_empty() {
            summary_rows.push(format!(
                "| `{}` | `{ms} ms` | `{finish}` | `{raw_count}` | `{guardrail_added}` | parse_failed | skipped |",
                g.slug
            ));
            continue;
        }

        let parent = store
            .create_task(g.goal, "E2E zerg test run", None)
            .expect("create parent");
        let parent_id = parent["task"]["id"].as_i64().unwrap();

        let mut claude_task: Option<(i64, String)> = None;
        let mut agy_task: Option<(i64, String)> = None;
        for spec in &final_specs {
            let desc = format!(
                "[agent: {} | strength: {}]\n{}",
                spec.agent, spec.strength, spec.description
            );
            let child = store
                .create_task(&spec.title, &desc, Some(parent_id))
                .expect("create child");
            let cid = child["task"]["id"].as_i64().unwrap();
            if spec.agent == "claude" && claude_task.is_none() {
                claude_task = Some((cid, spec.strength.clone()));
            } else if spec.agent == "antigravity" && agy_task.is_none() {
                agy_task = Some((cid, spec.strength.clone()));
            }
        }

        let claude_status = if let Some((cid, strength)) = claude_task {
            println!("  [CLAUDE] running task #{cid} ({strength})...");
            let (st, cms, _wt, html) =
                run_one_subtask(&repo, &db_path, &mcp_exe, cid, "claude", &strength, &mut report)
                    .await;
            println!("  [CLAUDE] task #{cid} => {st} ({cms}ms, index.html={html})");
            format!("{st} ({cms}ms, {html})")
        } else {
            "none".to_string()
        };

        let agy_status = if let Some((aid, strength)) = agy_task {
            println!("  [AGY] running task #{aid} ({strength})...");
            let (st, ams, _wt, html) =
                run_one_subtask(&repo, &db_path, &mcp_exe, aid, "antigravity", &strength, &mut report)
                    .await;
            println!("  [AGY] task #{aid} => {st} ({ams}ms, index.html={html})");
            format!("{st} ({ams}ms, {html})")
        } else {
            "none".to_string()
        };

        summary_rows.push(format!(
            "| `{}` | `{ms} ms` | `{finish}` | `{raw_count}` | `{guardrail_added}` | {claude_status} | {agy_status} |",
            g.slug
        ));
        let report_path = PathBuf::from(REPORT_PATH);
        if let Some(parent) = report_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(&report_path, &report);
    }

    let summary_table = format!(
        "\n---\n\n## Summary Table\n\n\
        | Repo | Balthasar Time | Finish | Raw Subtasks | Guardrail Added AGY? | Claude Task #1 | Antigravity Test Task |\n\
        |---|---:|---|---:|---|---|---|\n{}\n",
        summary_rows.join("\n")
    );
    report.push_str(&summary_table);

    let report_path = PathBuf::from(REPORT_PATH);
    if let Some(parent) = report_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(&report_path, &report).expect("write report");
    println!("\nREPORT_WRITTEN: {}", report_path.display());
    println!("{summary_table}");
}
