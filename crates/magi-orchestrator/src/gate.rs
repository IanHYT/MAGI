//! The merge gate: rules enforced by code, so they hold no matter what a model remembers.

use magi_core::rules::Rule;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

// ponytail: a hung command loses only the shell on Windows, not its children.
const LIMIT: Duration = Duration::from_secs(600);

/// Every reason `dir` (an agent's worktree) may not be merged. Empty means it may.
/// `ran` hears about each command, so the tree can show the tests stage.
pub(crate) async fn check(dir: &Path, repo: &Path, patch: &str, test_cmd: Option<&str>, ran: &(dyn Fn(&str, bool) + Sync)) -> Vec<String> {
    // Read from the main repo, so an agent cannot loosen the rules from its own branch.
    let (rules, broken) = match magi_core::rules::load(repo) {
        Ok(rules) => (rules.into_iter().filter(|r| r.approved).collect(), None),
        Err(e) => (Vec::new(), Some(format!("{} cannot be read: {e}", magi_core::rules::FILE))),
    };
    let (mut problems, files) = added_line_rules(patch, &rules);
    problems.extend(broken);
    if files.iter().any(|f| f == magi_core::rules::FILE) {
        problems.push(format!("{}: only the human may change the guardrails; undo your edit", magi_core::rules::FILE));
    }
    for file in &files {
        problems.extend(syntax(dir, file).await);
    }
    // The project's own commands. One already failing on the main branch is not this agent's fault.
    let mut commands = project_commands(dir, &files, test_cmd);
    commands.extend(rules.iter().filter_map(|r| r.run.clone()));
    for cmd in commands {
        let failed = failure(&cmd, dir).await;
        ran(&cmd, failed.is_none());
        if let Some(output) = failed {
            if failure(&cmd, repo).await.is_none() {
                problems.push(format!("`{cmd}` fails:\n{output}"));
            }
        }
    }
    problems
}

/// Looks only at added lines, so old code never blocks new work. Also returns the changed files.
fn added_line_rules(patch: &str, rules: &[Rule]) -> (Vec<String>, Vec<String>) {
    let (mut problems, mut files) = (Vec::new(), Vec::new());
    let mut file = String::new();
    for line in patch.lines() {
        if let Some(path) = line.strip_prefix("+++ b/") {
            file = path.to_string();
            files.push(file.clone());
        } else if let Some(added) = line.strip_prefix('+').filter(|_| !line.starts_with("+++")) {
            let code = added.trim();
            let script = [".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".html"].iter().any(|e| file.ends_with(e));
            let rule = if code.starts_with("<<<<<<< ") || code.starts_with(">>>>>>> ") {
                Some("merge conflict marker")
            } else if script && (code == "debugger" || code.starts_with("debugger;")) {
                Some("debugger statement")
            } else if script && ["test.only(", "it.only(", "describe.only(", "test.skip(", "it.skip(", "describe.skip("].iter().any(|p| code.starts_with(p)) {
                Some("skipped or focused test")
            } else {
                None
            };
            if let Some(rule) = rule {
                problems.push(format!("{file}: {rule}: {code}"));
            }
            for custom in rules.iter().filter(|r| file != magi_core::rules::FILE && r.forbid.as_deref().is_some_and(|p| added.contains(p))) {
                problems.push(format!("{file}: guardrail \"{}\": {code}", custom.text));
            }
        }
    }
    (problems, files)
}

async fn syntax(dir: &Path, file: &str) -> Vec<String> {
    let path = dir.join(file);
    if [".js", ".mjs", ".cjs"].iter().any(|e| file.ends_with(e)) {
        return node_check(&path, file).await.into_iter().collect();
    }
    let mut problems = Vec::new();
    if file.ends_with(".html") {
        let Ok(html) = std::fs::read_to_string(&path) else { return problems };
        for (index, (source, module)) in inline_scripts(&html).into_iter().enumerate() {
            let ext = if module { "mjs" } else { "cjs" };
            let temp = std::env::temp_dir().join(format!("magi-gate-{}-{index}.{ext}", std::process::id()));
            if std::fs::write(&temp, source).is_ok() {
                problems.extend(node_check(&temp, file).await);
                let _ = std::fs::remove_file(&temp);
            }
        }
    }
    problems
}

async fn node_check(path: &Path, shown_as: &str) -> Option<String> {
    if !path.exists() {
        return None;
    }
    let mut cmd = Command::new("node");
    cmd.arg("--check").arg(path);
    run(cmd).await.map(|out| format!("{shown_as}: syntax error\n{out}"))
}

/// Inline script bodies, padded with blank lines so node reports the page's own line numbers.
fn inline_scripts(html: &str) -> Vec<(String, bool)> {
    let lower = html.to_ascii_lowercase();
    let (mut found, mut at) = (Vec::new(), 0);
    while let Some(open) = lower[at..].find("<script").map(|i| at + i) {
        let Some(body) = lower[open..].find('>').map(|i| open + i + 1) else { break };
        let Some(end) = lower[body..].find("</script").map(|i| body + i) else { break };
        let tag = &lower[open..body];
        let data = tag.contains("type=") && !tag.contains("javascript") && !tag.contains("module");
        if !tag.contains("src=") && !data {
            let pad = "\n".repeat(html[..body].matches('\n').count());
            found.push((format!("{pad}{}", &html[body..end]), tag.contains("module")));
        }
        at = end;
    }
    found
}

fn project_commands(dir: &Path, files: &[String], test_cmd: Option<&str>) -> Vec<String> {
    let mut cmds: Vec<String> = test_cmd.into_iter().map(String::from).collect();
    let package = std::fs::read_to_string(dir.join("package.json")).unwrap_or_default();
    let scripts = serde_json::from_str::<serde_json::Value>(&package).unwrap_or_default();
    let has = |name: &str| scripts["scripts"][name].is_string();
    if has("lint") {
        cmds.push("npm run lint".into());
    }
    if test_cmd.is_none() {
        if has("test") {
            cmds.push("npm test".into());
        } else if dir.join("test.js").exists() {
            cmds.push("node test.js".into());
        }
    }
    if dir.join("Cargo.toml").exists() && files.iter().any(|f| f.ends_with(".rs") || f.ends_with("Cargo.toml")) {
        cmds.push("cargo clippy --all-targets -- -D warnings".into());
        if test_cmd.is_none() {
            cmds.push("cargo test".into());
        }
    }
    cmds
}

async fn failure(line: &str, cwd: &Path) -> Option<String> {
    let mut cmd = Command::new(if cfg!(windows) { "cmd" } else { "sh" });
    cmd.args([if cfg!(windows) { "/C" } else { "-c" }, line]).current_dir(cwd);
    run(cmd).await
}

/// `None` on success, else the tail of what the command printed.
async fn run(mut cmd: Command) -> Option<String> {
    cmd.stdin(Stdio::null()).kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    match tokio::time::timeout(LIMIT, cmd.output()).await {
        Ok(Ok(out)) if out.status.success() => None,
        Ok(Ok(out)) => {
            let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            Some(crate::tail_chars(&text, 1500).to_string())
        }
        Ok(Err(e)) => Some(format!("could not run: {e}")),
        Err(_) => Some("timed out".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn blocks_broken_scripts_and_added_debugger() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.html"), "<p>\n<script>\nfunction (\n</script>").unwrap();
        std::fs::write(dir.path().join("ok.js"), "const a = 1;\n").unwrap();
        let patch = "+++ b/a.html\n+function (\n+++ b/ok.js\n+  debugger;\n";
        let problems = check(dir.path(), dir.path(), patch, None, &|_, _| {}).await;
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(problems[0].contains("debugger"));
        assert!(problems[1].starts_with("a.html: syntax error"));
    }

    #[tokio::test]
    async fn only_approved_project_rules_block() {
        let dir = tempfile::tempdir().unwrap();
        let rule = |forbid: &str, approved| Rule { text: forbid.into(), forbid: Some(forbid.into()), run: None, added: "2026-12-30".into(), by: "you".into(), approved };
        magi_core::rules::save(dir.path(), &[rule("innerHTML", true), rule("eval(", false)]).unwrap();
        let patch = "+++ b/a.ts\n+x.innerHTML = eval(y)\n+++ b/magi-rules.json\n+[]\n";
        let problems = check(dir.path(), dir.path(), patch, None, &|_, _| {}).await;
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(problems[0].contains("guardrail \"innerHTML\""));
        assert!(problems[1].contains("only the human"));
    }
}
