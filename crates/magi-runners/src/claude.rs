//! Claude Code in headless mode: `claude -p --output-format stream-json`, prompt on stdin.

use std::path::Path;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;

use crate::base::{find_in_path, parse_json_line, stream_process, OnEvent, RunResult, Runner, RunnerError};

/// Claude model selection by task strength.
pub fn claude_model_for_strength(strength: &str) -> &'static str {
    match strength.to_lowercase().as_str() {
        "light" => "haiku",
        "heavy" => "opus",
        _ => "sonnet",
    }
}

/// Whitelist instead of bypassing permissions: edits + git/test shells + our harness MCP tools only.
pub const DEFAULT_ALLOWED: &[&str] = &[
    "Read",
    "Edit",
    "Write",
    "Glob",
    "Grep",
    "Bash(git:*)",
    "Bash(python:*)",
    "Bash(py:*)",
    "Bash(pytest:*)",
    "Bash(node:*)",
    "mcp__harness",
    "Bash(codegraph explore:*)",
    "Bash(codegraph node:*)",
    "Bash(codegraph query:*)",
    "Bash(codegraph callers:*)",
    "Bash(codegraph callees:*)",
    "Bash(codegraph impact:*)",
];

#[derive(Debug, Clone)]
pub struct ClaudeRunner {
    pub exe: String,
    pub model: Option<String>,
    pub max_turns: u32,
    pub allowed: Vec<String>,
}

impl Default for ClaudeRunner {
    fn default() -> Self {
        Self::new(None, None, None)
    }
}

impl ClaudeRunner {
    pub fn new(
        model: Option<String>,
        max_turns: Option<u32>,
        allowed_tools: Option<Vec<String>>,
    ) -> Self {
        let exe = find_in_path("claude")
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "claude".to_string());
        Self {
            exe,
            model,
            max_turns: max_turns.unwrap_or(30),
            allowed: allowed_tools
                .unwrap_or_else(|| DEFAULT_ALLOWED.iter().map(|s| (*s).to_string()).collect()),
        }
    }

    pub fn build_cmd(&self, mcp_config: &Path, resume: Option<&str>) -> Vec<String> {
        let mut cmd = vec![
            self.exe.clone(),
            "-p".into(),
            "--output-format".into(),
            "stream-json".into(),
            "--verbose".into(),
            "--mcp-config".into(),
            mcp_config.to_string_lossy().into_owned(),
            "--strict-mcp-config".into(),
            "--permission-mode".into(),
            "acceptEdits".into(),
            "--allowedTools".into(),
            self.allowed.join(","),
            "--max-turns".into(),
            self.max_turns.to_string(),
        ];
        if let Some(ref model) = self.model {
            cmd.push("--model".into());
            cmd.push(model.clone());
        }
        if let Some(sid) = resume {
            cmd.push("--resume".into());
            cmd.push(sid.to_string());
        }
        // Thinking comes back empty by default; a traced run asks for the summaries.
        if crate::trace::enabled() {
            cmd.push("--thinking-display".into());
            cmd.push("summarized".into());
        }
        cmd
    }
}

#[async_trait]
impl Runner for ClaudeRunner {
    fn name(&self) -> &str {
        "claude"
    }

    fn resumes(&self) -> bool {
        true
    }

    async fn run(
        &self,
        prompt: &str,
        cwd: &Path,
        mcp_config: &Path,
        on_event: OnEvent,
        resume: Option<&str>,
        timeout: Duration,
    ) -> Result<RunResult, RunnerError> {
        let mut res = RunResult::default();
        let cmd = self.build_cmd(mcp_config, resume);

        let (returncode, timed_out, stderr) =
            stream_process(&cmd, cwd, Some(prompt), timeout, |line| {
                let Some(ev) = parse_json_line(line) else {
                    return;
                };
                if let Some(sid) = ev.get("session_id").and_then(|v| v.as_str()) {
                    if !sid.is_empty() {
                        res.session_id = Some(sid.to_string());
                    }
                }
                if ev.get("type").and_then(|v| v.as_str()) == Some("result") {
                    let is_error = ev
                        .get("is_error")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    res.ok = !is_error;
                    res.num_turns = ev.get("num_turns").and_then(|v| v.as_u64());
                    res.cost_usd = ev.get("total_cost_usd").and_then(|v| v.as_f64());
                    res.text = ev
                        .get("result")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                }
                on_event(&ev);
                res.events.push(ev);
            })
            .await?;

        res.returncode = returncode;
        res.timed_out = timed_out;
        res.stderr = stderr;
        if res.timed_out {
            res.ok = false;
        }
        Ok(res)
    }
}

/// One human-readable line for an event, or `None` to skip it.
pub fn describe(ev: &Value) -> Option<String> {
    let t = ev.get("type").and_then(|v| v.as_str())?;
    if t == "assistant" {
        let mut parts = Vec::new();
        if let Some(content) = ev
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_array())
        {
            for b in content {
                match b.get("type").and_then(|v| v.as_str()) {
                    Some("text") => {
                        if let Some(text) = b.get("text").and_then(|v| v.as_str()) {
                            let trimmed = text.trim();
                            if !trimmed.is_empty() {
                                let single_line: String =
                                    trimmed.replace('\n', " ").chars().take(200).collect();
                                parts.push(single_line);
                            }
                        }
                    }
                    Some("tool_use") => {
                        let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let arg_str = b
                            .get("input")
                            .and_then(|v| v.as_object())
                            .and_then(|obj| obj.values().next())
                            .map(|v| match v.as_str() {
                                Some(s) => s.to_string(),
                                None => v.to_string(),
                            })
                            .unwrap_or_default();
                        let truncated: String = arg_str.chars().take(100).collect();
                        parts.push(format!("[{name}] {truncated}"));
                    }
                    _ => {}
                }
            }
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" | "))
        }
    } else if t == "user" {
        // Only failures: successful tool output is long and says little about what went wrong.
        let failed = ev["message"]["content"].as_array()?.iter().find(|b| b["is_error"] == true)?;
        let text = failed["content"]
            .as_str()
            .map(String::from)
            .unwrap_or_else(|| failed["content"][0]["text"].as_str().unwrap_or("").to_string());
        let line: String = text.replace('\n', " ").chars().take(200).collect();
        Some(format!("tool error: {line}"))
    } else if t == "result" {
        let turns = ev
            .get("num_turns")
            .map(|v| v.to_string())
            .unwrap_or_else(|| "None".into());
        let cost = ev
            .get("total_cost_usd")
            .map(|v| v.to_string())
            .unwrap_or_else(|| "None".into());
        let error = ev
            .get("is_error")
            .map(|v| v.to_string())
            .unwrap_or_else(|| "None".into());
        Some(format!("finished: turns={turns} cost=${cost} error={error}"))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_describe_assistant_and_result() {
        let text_ev = json!({
            "type": "assistant",
            "message": {
                "content": [
                    { "type": "text", "text": "  hello\nworld  " }
                ]
            }
        });
        assert_eq!(describe(&text_ev).as_deref(), Some("hello world"));

        let tool_ev = json!({
            "type": "assistant",
            "message": {
                "content": [
                    { "type": "tool_use", "name": "Read", "input": { "file_path": "src/main.rs" } }
                ]
            }
        });
        assert_eq!(describe(&tool_ev).as_deref(), Some("[Read] src/main.rs"));

        let result_ev = json!({
            "type": "result",
            "num_turns": 3,
            "total_cost_usd": 0.042,
            "is_error": false
        });
        assert_eq!(
            describe(&result_ev).as_deref(),
            Some("finished: turns=3 cost=$0.042 error=false")
        );

        let system_ev = json!({ "type": "system", "subtype": "init" });
        assert_eq!(describe(&system_ev), None);
    }
}
