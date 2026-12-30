//! Antigravity prints nothing while it works, but writes each step to a journal. Follow it, so the
//! tree can show what the agent is doing.

use crate::base::OnEvent;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

fn brain() -> Option<PathBuf> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    Some(Path::new(&home).join(".gemini").join("antigravity-cli").join("brain"))
}

/// Runs until dropped. `marker` is the first line of the prompt, which picks out this run's journal.
pub(crate) async fn follow(marker: String, cwd: PathBuf, since: SystemTime, on_event: OnEvent) {
    let Some(brain) = brain() else { return };
    let (mut journal, mut seen) = (None::<PathBuf>, 0_usize);
    loop {
        tokio::time::sleep(Duration::from_secs(2)).await;
        if journal.is_none() {
            journal = find(&brain, &marker, since);
        }
        let Some(text) = journal.as_ref().and_then(|p| std::fs::read_to_string(p).ok()) else { continue };
        // Only whole lines: the last one may still be being written.
        let whole = &text[..text.rfind('\n').map_or(0, |i| i + 1)];
        for line in whole.lines().skip(seen) {
            seen += 1;
            if let Ok(step) = serde_json::from_str::<Value>(line) {
                for event in events(&step, &cwd) {
                    on_event(&event);
                }
            }
        }
    }
}

fn find(brain: &Path, marker: &str, since: SystemTime) -> Option<PathBuf> {
    std::fs::read_dir(brain).ok()?.flatten().find_map(|dir| {
        let path = dir.path().join(".system_generated").join("logs").join("transcript_full.jsonl");
        if path.metadata().ok()?.modified().ok()? < since {
            return None;
        }
        let text = std::fs::read_to_string(&path).ok()?;
        let first: Value = serde_json::from_str(text.lines().next()?).ok()?;
        first["content"].as_str()?.contains(marker).then_some(path)
    })
}

fn short(text: &str) -> String {
    text.trim().trim_matches('"').lines().next().unwrap_or("").chars().take(140).collect()
}

/// Turns one journal entry into `magi_step` lines and `magi_plan` checklists.
fn events(step: &Value, cwd: &Path) -> Vec<Value> {
    let mut out = Vec::new();
    if step["type"] != "PLANNER_RESPONSE" {
        return out;
    }
    let line = |text: String| json!({ "type": "magi_step", "text": text });
    if let Some(said) = step["content"].as_str().filter(|s| !s.trim().is_empty()) {
        out.push(line(short(said)));
    }
    for call in step["tool_calls"].as_array().into_iter().flatten() {
        let name = call["name"].as_str().unwrap_or("tool");
        let args = &call["args"];
        let arg = |key: &str| args[key].as_str().unwrap_or("").trim_matches('"').to_string();
        let file = || {
            let path = arg("Path").replace('\\', "/");
            let root = format!("{}/", cwd.to_string_lossy().replace('\\', "/"));
            path.strip_prefix(&root).map_or_else(|| path.rsplit('/').next().unwrap_or("").to_string(), String::from)
        };
        let text = match name {
            "edit_file" => format!("editing {}", file()),
            "write_file" => format!("writing {}", file()),
            "read_file" => format!("reading {}", file()),
            "run_command" => {
                let what = if arg("toolSummary").is_empty() { arg("CommandLine") } else { arg("toolSummary") };
                format!("running: {}", short(&what))
            }
            "call_mcp_tool" if arg("ToolName") == "post_update" => {
                let inner: Value = serde_json::from_str(args["Arguments"].as_str().unwrap_or("{}")).unwrap_or_default();
                format!("note: {}", short(inner["summary"].as_str().unwrap_or("")))
            }
            "call_mcp_tool" => format!("using {} {}", arg("ServerName"), arg("ToolName")),
            "update_steps" => {
                let steps = match &args["steps"] {
                    Value::String(s) => serde_json::from_str(s).unwrap_or_default(),
                    other => other.clone(),
                };
                if steps.is_array() {
                    out.push(json!({ "type": "magi_plan", "steps": steps }));
                }
                continue;
            }
            other => other.replace('_', " "),
        };
        out.push(line(text));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn journal_entries_become_readable_steps() {
        let step = json!({ "type": "PLANNER_RESPONSE", "tool_calls": [
            { "name": "edit_file", "args": { "Path": "C:\\w\\test\\api.test.js" } },
            { "name": "update_steps", "args": { "steps": "[{\"title\":\"Write tests\",\"status\":\"running\"}]" } },
        ]});
        let out = events(&step, Path::new("C:\\w"));
        assert_eq!(out[0]["text"], "editing test/api.test.js");
        assert_eq!(out[1]["steps"][0]["title"], "Write tests");
    }
}
