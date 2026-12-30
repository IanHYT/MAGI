//! Antigravity CLI runner (`agy -p`, `--output-format stream-json`, `--print-timeout`).

use std::path::Path;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;

use crate::base::{find_in_path, parse_json_line, stream_process, OnEvent, RunResult, Runner, RunnerError};

/// Headless `agy -p` cannot prompt, so it auto-denies every MCP call. Allow only our own server.
/// The CodeGraph entries are its read-only queries.
const AGY_SESSION_SETTINGS: &str = r#"{"permissions":{"allow":["mcp(harness/*)","command(codegraph explore)","command(codegraph node)","command(codegraph query)","command(codegraph callers)","command(codegraph callees)","command(codegraph impact)","command(node)"]}}"#;

/// Gemini-only model selection for Antigravity by task strength.
pub fn gemini_model_for_strength(strength: &str) -> &'static str {
    match strength.to_lowercase().as_str() {
        "light" => "gemini-4-hydrogen",
        "heavy" => "gemini-4-neon",
        _ => "gemini-4-carbon",
    }
}

#[derive(Debug, Clone)]
pub struct AntigravityRunner {
    pub exe: String,
    pub model: Option<String>,
}

impl Default for AntigravityRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl AntigravityRunner {
    pub fn new() -> Self {
        let exe = find_in_path("agy")
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "agy".to_string());
        Self { exe, model: None }
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        let m = model.into();
        self.model = if m.trim().is_empty() { None } else { Some(m) };
        self
    }

    pub fn available(&self) -> bool {
        find_in_path("agy").is_some()
    }
}

#[async_trait]
impl Runner for AntigravityRunner {
    fn name(&self) -> &str {
        "antigravity"
    }

    async fn run(
        &self,
        prompt: &str,
        cwd: &Path,
        mcp_config: &Path,
        on_event: OnEvent,
        _resume: Option<&str>,
        timeout: Duration,
    ) -> Result<RunResult, RunnerError> {
        let raw_cfg = tokio::fs::read_to_string(mcp_config).await?;
        let parsed_cfg: Value = serde_json::from_str(&raw_cfg)?;

        let target = cwd.join(".agents").join("mcp_config.json");
        if let Some(parent) = target.parent() {
            tokio::fs::create_dir_all(parent).await?;
            // Keep our generated config out of the agent's `git add -A`.
            let ignore = parent.join(".gitignore");
            if !ignore.exists() {
                tokio::fs::write(&ignore, "*\n").await?;
            }
        }
        tokio::fs::write(&target, serde_json::to_string(&parsed_cfg)?).await?;

        let mut cmd = vec![
            self.exe.clone(),
            "-p".into(),
            prompt.to_string(),
            "--output-format".into(),
            "stream-json".into(),
            "--print-timeout".into(),
            format!("{}s", timeout.as_secs()),
            "--settings".into(),
            AGY_SESSION_SETTINGS.into(),
        ];
        if let Some(ref model) = self.model {
            cmd.push("--model".into());
            cmd.push(model.clone());
        }

        let mut res = RunResult::default();
        let mut lines: Vec<String> = Vec::new();

        let marker = prompt.lines().next().unwrap_or(prompt).to_string();
        let journal = tokio::spawn(crate::journal::follow(marker, cwd.to_path_buf(), std::time::SystemTime::now(), on_event.clone()));
        // Stops the follower however this run ends, including being killed.
        struct Stop(tokio::task::AbortHandle);
        impl Drop for Stop {
            fn drop(&mut self) {
                self.0.abort();
            }
        }
        let _journal = Stop(journal.abort_handle());

        let (returncode, timed_out, stderr) =
            stream_process(&cmd, cwd, None, timeout, |line| {
                lines.push(line.to_string());
                let ev = parse_json_line(line)
                    .unwrap_or_else(|| serde_json::json!({ "type": "text", "text": line }));
                on_event(&ev);
                res.events.push(ev);
            })
            .await?;

        res.returncode = returncode;
        res.timed_out = timed_out;
        res.stderr = stderr;
        res.ok = res.returncode == Some(0) && !res.timed_out;
        let start = lines.len().saturating_sub(20);
        res.text = lines[start..].join("\n");
        Ok(res)
    }
}
