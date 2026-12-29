//! Thin async wrapper around `git worktree` so each agent edits in its own directory and branch.

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use tokio::process::Command;

#[derive(Debug, thiserror::Error)]
pub enum GitError {
    #[error("git {cmd}: {message}")]
    Command { cmd: String, message: String },
    #[error("worktree already exists: {0}")]
    AlreadyExists(PathBuf),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Worktree {
    pub path: PathBuf,
    pub branch: String,
}

#[derive(Debug, Clone)]
pub struct WorktreeManager {
    pub repo: PathBuf,
    pub root: PathBuf,
}

/// Strip Windows verbatim path prefixes (`\\?\` and `\\?\UNC\`) so paths compare cleanly
/// against `git worktree list --porcelain` output.
pub fn strip_win_verbatim(p: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        let s = p.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{}", rest));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    p.to_path_buf()
}

/// Canonicalize existing ancestors of `p` while preserving non-existent trailing segments
/// and stripping Windows `\\?\` prefixes.
fn canonicalize_clean(p: &Path) -> PathBuf {
    let abs = if p.is_relative() {
        std::env::current_dir()
            .map(|cwd| cwd.join(p))
            .unwrap_or_else(|_| p.to_path_buf())
    } else {
        p.to_path_buf()
    };

    if let Ok(canon) = std::fs::canonicalize(&abs) {
        return strip_win_verbatim(&canon);
    }

    let mut existing = abs.as_path();
    let mut suffix: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        match (existing.file_name(), existing.parent()) {
            (Some(name), Some(parent)) => {
                suffix.push(name.to_os_string());
                existing = parent;
            }
            _ => break,
        }
    }

    let mut base = std::fs::canonicalize(existing)
        .map(|c| strip_win_verbatim(&c))
        .unwrap_or_else(|_| strip_win_verbatim(existing));

    for seg in suffix.into_iter().rev() {
        match seg.to_str() {
            Some(".") => {}
            Some("..") => {
                base.pop();
            }
            _ => base.push(seg),
        }
    }
    normalize_components(&base)
}

fn normalize_components(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

impl WorktreeManager {
    pub fn new(repo: impl AsRef<Path>, root: Option<PathBuf>) -> Self {
        let repo = canonicalize_clean(repo.as_ref());
        // One folder per repo: task ids restart at 1 in every repo, so a shared folder
        // would hand one project's `claude-2` to another.
        let repo_name = repo.file_name().map(|n| n.to_os_string()).unwrap_or_else(|| "repo".into());
        let default_root = repo.parent().unwrap_or(&repo).join("worktrees").join(repo_name);
        let root = match root {
            Some(r) => canonicalize_clean(&r),
            None => canonicalize_clean(&default_root),
        };
        Self { repo, root }
    }

    async fn git(&self, args: &[&str], cwd: Option<&Path>, check: bool) -> Result<String, GitError> {
        let output = Command::new("git")
            .args(args)
            .current_dir(cwd.unwrap_or(&self.repo))
            .output()
            .await?;
        if check && !output.status.success() {
            return Err(GitError::Command {
                cmd: args.join(" "),
                message: String::from_utf8_lossy(&output.stderr).trim().to_string(),
            });
        }
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    }

    /// Tool state (CodeGraph index, MCP configs) must never reach an agent's commit.
    /// `info/exclude` is local to this clone and shared by all its worktrees.
    async fn exclude_tool_dirs(&self) -> Result<(), GitError> {
        let common = self.git(&["rev-parse", "--git-common-dir"], None, true).await?;
        let file = self.repo.join(common.trim()).join("info").join("exclude");
        let mut text = tokio::fs::read_to_string(&file).await.unwrap_or_default();
        let mut changed = false;
        for dir in [".codegraph/", ".harness/", ".agents/"] {
            if !text.lines().any(|l| l.trim() == dir) {
                if !text.is_empty() && !text.ends_with('\n') {
                    text.push('\n');
                }
                text.push_str(dir);
                text.push('\n');
                changed = true;
            }
        }
        if changed {
            if let Some(parent) = file.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            tokio::fs::write(&file, text).await?;
        }
        Ok(())
    }

    pub fn name(agent: &str, task_id: i64) -> (String, String) {
        (
            format!("{agent}-{task_id}"),
            format!("agent/{agent}-{task_id}"),
        )
    }

    pub async fn create(
        &self,
        agent: &str,
        task_id: i64,
        base: &str,
    ) -> Result<Worktree, GitError> {
        let (dirname, branch) = Self::name(agent, task_id);
        let path = self.root.join(&dirname);
        if path.exists() {
            return Err(GitError::AlreadyExists(path));
        }
        tokio::fs::create_dir_all(&self.root).await?;
        self.exclude_tool_dirs().await?;
        let path_str = path.to_string_lossy().into_owned();
        self.git(&["worktree", "add", &path_str, "-b", &branch, base], None, true)
            .await?;
        Ok(Worktree {
            path: canonicalize_clean(&path),
            branch,
        })
    }

    pub async fn list(&self) -> Result<Vec<Worktree>, GitError> {
        let out = self.git(&["worktree", "list", "--porcelain"], None, true).await?;
        let mut found = Vec::new();
        let mut current_path: Option<PathBuf> = None;

        for line in out.lines() {
            if line.is_empty() {
                current_path = None;
            } else if let Some(raw) = line.strip_prefix("worktree ") {
                current_path = Some(canonicalize_clean(Path::new(raw.trim())));
            } else if let Some(raw_branch) = line.strip_prefix("branch ") {
                if let Some(ref p) = current_path {
                    if p != &self.root && p.starts_with(&self.root) {
                        let branch = raw_branch
                            .trim()
                            .strip_prefix("refs/heads/")
                            .unwrap_or(raw_branch.trim())
                            .to_string();
                        found.push(Worktree {
                            path: p.clone(),
                            branch,
                        });
                    }
                }
            }
        }
        Ok(found)
    }

    pub async fn branch_exists(&self, branch: &str) -> bool {
        let rev = format!("refs/heads/{branch}");
        self.git(&["rev-parse", "--verify", &rev], None, false)
            .await
            .map(|out| !out.trim().is_empty())
            .unwrap_or(false)
    }

    pub async fn commit_if_dirty(&self, wt: &Worktree, msg: &str) -> Result<bool, GitError> {
        let status = self
            .git(&["status", "--porcelain"], Some(&wt.path), false)
            .await?;
        if status.trim().is_empty() {
            return Ok(false);
        }
        self.git(&["add", "-A"], Some(&wt.path), true).await?;
        let committed = self
            .git(&["commit", "-m", msg], Some(&wt.path), false)
            .await?;
        Ok(!committed.trim().is_empty())
    }

    pub async fn diff(&self, branch: &str, base: &str) -> Result<(String, String), GitError> {
        let range = format!("{base}...{branch}");
        let Ok(stat) = self.git(&["diff", "--stat", &range], None, true).await else {
            return Ok((String::new(), String::new()));
        };
        let patch = self
            .git(&["diff", &range], None, true)
            .await
            .unwrap_or_default();
        Ok((stat, patch))
    }

    pub async fn merge(&self, branch: &str) -> Result<(bool, String), GitError> {
        let msg = format!("Merge {branch}");
        let output = Command::new("git")
            .args(["merge", "--no-ff", "-m", &msg, branch])
            .current_dir(&self.repo)
            .output()
            .await?;

        let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
        let err = String::from_utf8_lossy(&output.stderr);
        if !err.is_empty() {
            if !combined.is_empty() && !combined.ends_with('\n') {
                combined.push('\n');
            }
            combined.push_str(&err);
        }

        if !output.status.success() {
            let _ = self.git(&["merge", "--abort"], None, false).await;
            return Ok((false, combined));
        }
        Ok((true, combined))
    }

    pub async fn remove(
        &self,
        agent: &str,
        task_id: i64,
        delete_branch: bool,
    ) -> Result<(), GitError> {
        let (dirname, branch) = Self::name(agent, task_id);
        let path = self.root.join(dirname);
        let path_str = path.to_string_lossy().into_owned();
        let _ = self
            .git(&["worktree", "remove", "--force", &path_str], None, false)
            .await;
        if path.exists() {
            let _ = tokio::fs::remove_dir_all(&path).await;
        }
        self.git(&["worktree", "prune"], None, true).await?;
        if delete_branch {
            let _ = self.git(&["branch", "-D", &branch], None, false).await;
        }
        Ok(())
    }

    pub async fn prune_stale(&self) -> Result<Vec<PathBuf>, GitError> {
        self.git(&["worktree", "prune"], None, true).await?;
        let registered: HashSet<PathBuf> = self
            .list()
            .await?
            .into_iter()
            .map(|w| canonicalize_clean(&w.path))
            .collect();

        let mut stale = Vec::new();
        if self.root.exists() {
            let mut entries = tokio::fs::read_dir(&self.root).await?;
            while let Some(entry) = entries.next_entry().await? {
                let p = entry.path();
                if entry.file_type().await?.is_dir() {
                    let resolved = canonicalize_clean(&p);
                    if !registered.contains(&resolved) {
                        let _ = tokio::fs::remove_dir_all(&resolved).await;
                        stale.push(resolved);
                    }
                }
            }
        }
        Ok(stale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command as StdCommand;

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

    #[tokio::test]
    async fn test_worktrees() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(&repo).unwrap();

        git(&repo, &["init", "-b", "main"]);
        git(&repo, &["config", "user.email", "t@t"]);
        git(&repo, &["config", "user.name", "t"]);
        std::fs::write(repo.join("README.md"), "base").unwrap();
        git(&repo, &["add", "-A"]);
        git(&repo, &["commit", "-m", "init"]);

        let wm = WorktreeManager::new(&repo, None);
        let a = wm.create("claude", 1, "HEAD").await.unwrap();
        let b = wm.create("antigravity", 2, "HEAD").await.unwrap();

        std::fs::write(a.path.join("a.txt"), "from claude").unwrap();
        git(&a.path, &["add", "-A"]);
        git(&a.path, &["commit", "-m", "a"]);

        std::fs::write(b.path.join("b.txt"), "from agy").unwrap();
        git(&b.path, &["add", "-A"]);
        git(&b.path, &["commit", "-m", "b"]);

        assert!(
            !repo.join("a.txt").exists(),
            "worktree leaked into main checkout"
        );

        let branches: HashSet<String> = wm
            .list()
            .await
            .unwrap()
            .into_iter()
            .map(|w| w.branch)
            .collect();
        assert_eq!(
            branches,
            HashSet::from([
                "agent/claude-1".to_string(),
                "agent/antigravity-2".to_string(),
            ])
        );

        let (stat, _) = wm.diff("agent/claude-1", "HEAD").await.unwrap();
        assert!(stat.contains("a.txt") && !stat.contains("b.txt"));

        assert!(wm.merge("agent/claude-1").await.unwrap().0);
        assert!(repo.join("a.txt").exists());

        // Conflict: both branches change README.md differently.
        std::fs::write(a.path.join("README.md"), "claude").unwrap();
        git(&a.path, &["commit", "-am", "x"]);
        std::fs::write(b.path.join("README.md"), "agy").unwrap();
        git(&b.path, &["commit", "-am", "y"]);

        assert!(wm.merge("agent/claude-1").await.unwrap().0);
        let (ok, _) = wm.merge("agent/antigravity-2").await.unwrap();
        assert!(!ok);
        assert!(
            git(&repo, &["status", "--porcelain"]).trim().is_empty(),
            "failed merge left repo dirty"
        );

        // A sibling repo with the same task ids must get its own worktree folder.
        let other = dir.path().join("other");
        std::fs::create_dir_all(&other).unwrap();
        assert_ne!(WorktreeManager::new(&other, None).root, wm.root);

        wm.remove("claude", 1, true).await.unwrap();
        wm.remove("antigravity", 2, true).await.unwrap();
        assert!(wm.list().await.unwrap().is_empty());

        std::fs::create_dir_all(wm.root.join("orphan")).unwrap();
        assert_eq!(wm.prune_stale().await.unwrap().len(), 1);
    }
}
