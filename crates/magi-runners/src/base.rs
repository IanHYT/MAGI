//! Runner interface plus the subprocess plumbing shared by CLI-based runners.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};

pub type OnEvent = Arc<dyn Fn(&Value) + Send + Sync>;

#[derive(Debug, thiserror::Error)]
pub enum RunnerError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Other(String),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RunResult {
    pub ok: bool,
    pub timed_out: bool,
    pub session_id: Option<String>,
    pub num_turns: Option<u64>,
    pub cost_usd: Option<f64>,
    pub text: String,
    pub returncode: Option<i32>,
    pub stderr: String,
    pub events: Vec<Value>,
}

#[async_trait]
pub trait Runner: Send + Sync {
    fn name(&self) -> &str;

    /// Whether `resume` picks the earlier conversation back up.
    fn resumes(&self) -> bool {
        false
    }

    /// One human-readable line for an event, or `None` to skip it.
    fn describe(&self, ev: &Value) -> Option<String> {
        match ev["type"].as_str() {
            Some("magi_step") => ev["text"].as_str().map(String::from),
            Some("magi_plan") => Some(format!("PLAN {}", ev["steps"])),
            _ => None,
        }
    }

    async fn run(
        &self,
        prompt: &str,
        cwd: &Path,
        mcp_config: &Path,
        on_event: OnEvent,
        resume: Option<&str>,
        timeout: Duration,
    ) -> Result<RunResult, RunnerError>;
}

pub const LIMIT_MARKERS: &[&str] = &[
    "rate limit",
    "rate_limit",
    "429",
    "quota",
    "usage limit",
    "limit reached",
    "overloaded",
];

pub fn hit_limit(res: &RunResult) -> bool {
    let haystack = format!("{}\n{}", res.stderr, res.text).to_lowercase();
    LIMIT_MARKERS.iter().any(|marker| haystack.contains(marker))
}

/// MCP config that makes an agent spawn our server (stdio) against the shared SQLite file.
pub fn mcp_servers_json(mcp_exe: &Path, db_path: &Path) -> Value {
    serde_json::json!({
        "mcpServers": {
            "harness": {
                "command": mcp_exe.to_string_lossy(),
                "args": [],
                "env": {
                    "HARNESS_DB": db_path.to_string_lossy(),
                }
            }
        }
    })
}

pub fn parse_json_line(line: &str) -> Option<Value> {
    let val: Value = serde_json::from_str(line).ok()?;
    if val.is_object() {
        Some(val)
    } else {
        None
    }
}

/// Locate an executable on `PATH` (respecting `PATHEXT` on Windows).
pub(crate) fn find_in_path(exe: &str) -> Option<PathBuf> {
    let exe_path = Path::new(exe);
    if exe_path.components().count() > 1 {
        return exe_path.is_file().then(|| exe_path.to_path_buf());
    }

    let path_var = std::env::var_os("PATH")?;
    #[cfg(windows)]
    let exts: Vec<String> = {
        let raw = std::env::var("PATHEXT").unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".into());
        raw.split(';')
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect()
    };

    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(exe);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        if exe_path.extension().is_none() {
            for ext in &exts {
                let with_ext = dir.join(format!("{exe}{ext}"));
                if with_ext.is_file() {
                    return Some(with_ext);
                }
            }
        }
    }
    None
}

/// Run `cmd`, feed optional `stdin_text`, and invoke `on_line` per stdout line.
/// Kills the whole process tree on timeout.
pub async fn stream_process<F>(
    cmd: &[String],
    cwd: &Path,
    stdin_text: Option<&str>,
    timeout: Duration,
    mut on_line: F,
) -> Result<(Option<i32>, bool, String), RunnerError>
where
    F: FnMut(&str) + Send,
{
    let (program, args) = cmd
        .split_first()
        .ok_or_else(|| RunnerError::Other("empty command".into()))?;

    let mut child = Command::new(program)
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    let label = Path::new(program).file_stem().and_then(|s| s.to_str()).unwrap_or("process");
    let mut trace = crate::trace::Trace::open(label);
    trace.write("command", serde_json::json!({ "argv": cmd, "cwd": cwd, "stdin": stdin_text }));

    // Declared after `child` so it drops first, while the tree is still intact.
    let mut tree = TreeGuard(child.id());

    if let Some(mut stdin) = child.stdin.take() {
        if let Some(text) = stdin_text {
            let _ = stdin.write_all(text.as_bytes()).await;
        }
        let _ = stdin.shutdown().await;
    }

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| RunnerError::Other("missing stdout pipe".into()))?;
    let mut stderr = child
        .stderr
        .take()
        .ok_or_else(|| RunnerError::Other("missing stderr pipe".into()))?;

    let err_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        let _ = stderr.read_to_end(&mut buf).await;
        buf
    });

    let mut reader = BufReader::new(stdout);
    let mut line_buf = Vec::new();

    let pump_res = tokio::time::timeout(timeout, async {
        loop {
            line_buf.clear();
            let n = reader.read_until(b'\n', &mut line_buf).await?;
            if n == 0 {
                break;
            }
            while matches!(line_buf.last(), Some(b'\n' | b'\r')) {
                line_buf.pop();
            }
            let line = String::from_utf8_lossy(&line_buf);
            trace.write("stdout", Value::String(line.to_string()));
            on_line(&line);
        }
        Ok::<(), std::io::Error>(())
    })
    .await;

    let mut timed_out = false;
    let mut status = None;

    match pump_res {
        Ok(Ok(())) => match tokio::time::timeout(Duration::from_secs(30), child.wait()).await {
            Ok(Ok(st)) => status = Some(st),
            Ok(Err(e)) => return Err(e.into()),
            Err(_) => {
                timed_out = true;
                kill_tree(&mut child).await;
            }
        },
        Ok(Err(e)) => {
            kill_tree(&mut child).await;
            return Err(e.into());
        }
        Err(_) => {
            timed_out = true;
            kill_tree(&mut child).await;
        }
    }

    tree.0 = None; // exited or already killed

    let err_bytes = match tokio::time::timeout(Duration::from_secs(5), err_task).await {
        Ok(Ok(bytes)) => bytes,
        _ => Vec::new(),
    };
    let stderr_str = String::from_utf8_lossy(&err_bytes).into_owned();
    trace.write(
        "exit",
        serde_json::json!({ "code": status.and_then(|s| s.code()), "timed_out": timed_out, "stderr": stderr_str }),
    );
    Ok((status.and_then(|s| s.code()), timed_out, stderr_str))
}

/// Kills the process tree if the future running it is dropped (the task was killed).
struct TreeGuard(Option<u32>);

impl Drop for TreeGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        if let Some(pid) = self.0 {
            use std::os::windows::process::CommandExt;
            let _ = std::process::Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(0x0800_0000)
                .status();
        }
    }
}

async fn kill_tree(child: &mut Child) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }

    #[cfg(windows)]
    if let Some(pid) = child.id() {
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    }

    let _ = child.kill().await;
    let _ = child.wait().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dropping the future (what Kill does) must stop grandchildren too, not just the CLI.
    #[cfg(windows)]
    #[tokio::test]
    async fn dropping_a_run_kills_the_process_tree() {
        let dir = std::env::temp_dir().join(format!("magi_kill_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let marker = dir.join("survived.txt");
        let _ = std::fs::remove_file(&marker);
        std::fs::write(
            dir.join("child.cmd"),
            "@ping -n 5 127.0.0.1 >nul\r\n@echo x> survived.txt\r\n",
        )
        .unwrap();
        let cmd: Vec<String> = ["cmd", "/C", "cmd /C .\\child.cmd"].map(String::from).to_vec();
        let run = stream_process(&cmd, &dir, None, Duration::from_secs(60), |_| {});
        assert!(tokio::time::timeout(Duration::from_secs(1), run).await.is_err());
        tokio::time::sleep(Duration::from_secs(6)).await;
        assert!(!marker.exists(), "grandchild kept running after drop");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_hit_limit_cases() {
        let mut r = RunResult {
            stderr: "Error 429: Rate Limit exceeded".into(),
            ..Default::default()
        };
        assert!(hit_limit(&r));

        r.stderr.clear();
        r.text = "You have hit your usage limit for today.".into();
        assert!(hit_limit(&r));

        r.text = "API is currently overloaded".into();
        assert!(hit_limit(&r));

        r.stderr = "syntax error on line 4".into();
        r.text = "all tests passed".into();
        assert!(!hit_limit(&r));
    }
}
