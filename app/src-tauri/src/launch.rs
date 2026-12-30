//! Works out how to start what was built, and starts it. Only ever on the user's say-so.

use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, PartialEq)]
pub enum Launch {
    /// Open a page in the default browser.
    Page(PathBuf),
    /// Run a program in its own window, so its output stays visible and closing it stops it.
    Program { exe: String, args: Vec<String> },
}

impl Launch {
    /// What will happen, in words shown before the user agrees to it.
    pub fn describe(&self, repo: &Path) -> String {
        let short = |p: &str| p.replace(&format!("{}{}", repo.display(), std::path::MAIN_SEPARATOR), "");
        match self {
            Launch::Page(page) => format!("open {} in your browser", short(&page.display().to_string())),
            Launch::Program { exe, args } => {
                let words: Vec<String> = std::iter::once(exe).chain(args).filter(|a| *a != "/K").map(|a| short(a)).collect();
                format!("run `{}` in a new window", words.join(" ").trim_start_matches("cmd "))
            }
        }
    }

    pub fn start(&self, repo: &Path) -> std::io::Result<()> {
        let mut cmd = match self {
            // No shell: a file name an agent chose must not be read as a command.
            Launch::Page(page) => {
                let opener = if cfg!(windows) { "explorer" } else if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
                let mut cmd = Command::new(opener);
                cmd.arg(page);
                cmd
            }
            Launch::Program { exe, args } => {
                let mut cmd = Command::new(exe);
                cmd.args(args);
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    cmd.creation_flags(0x0000_0010); // CREATE_NEW_CONSOLE
                }
                cmd
            }
        };
        cmd.current_dir(repo).spawn().map(drop)
    }
}

/// `recent` lists tracked files changed lately, newest first, so a new page wins over an old one.
pub fn find(repo: &Path, recent: &[String]) -> Option<Launch> {
    let node = |args: &[&str]| {
        // npm is a batch file on Windows, so it needs cmd; the words here are all fixed.
        let exe = if cfg!(windows) { "cmd" } else { "env" };
        let lead: &[&str] = if cfg!(windows) { &["/K"] } else { &[] };
        Launch::Program { exe: exe.to_string(), args: lead.iter().chain(args).map(|s| s.to_string()).collect() }
    };
    let package = std::fs::read_to_string(repo.join("package.json")).unwrap_or_default();
    let scripts: serde_json::Value = serde_json::from_str(&package).unwrap_or_default();
    if scripts["scripts"]["start"].is_string() {
        return Some(node(&["npm", "start"]));
    }
    if scripts["scripts"]["dev"].is_string() {
        return Some(node(&["npm", "run", "dev"]));
    }
    if let Some(server) = ["server.js", "app.js"].iter().find(|f| !package.is_empty() && repo.join(f).is_file()) {
        return Some(node(&["node", server]));
    }
    let page = recent
        .iter()
        .filter(|f| f.ends_with(".html") && !f.contains("test"))
        .map(String::as_str)
        .chain(["index.html", "public/index.html", "dist/index.html"])
        .map(|f| repo.join(f))
        .find(|p| p.is_file());
    if let Some(page) = page {
        return Some(Launch::Page(page));
    }
    let mut scripts: Vec<PathBuf> = std::fs::read_dir(repo)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "py"))
        .collect();
    scripts.sort();
    let script = ["main.py", "snake.py", "app.py"]
        .iter()
        .map(|f| repo.join(f))
        .find(|p| p.is_file())
        .or_else(|| scripts.into_iter().next())?;
    let venv = repo.join(if cfg!(windows) { ".venv/Scripts/python.exe" } else { ".venv/bin/python" });
    let exe = if venv.is_file() {
        venv.display().to_string()
    } else if cfg!(windows) {
        "py".to_string()
    } else {
        "python3".to_string()
    };
    Some(Launch::Program { exe, args: vec![script.display().to_string()] })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_a_start_script_then_a_new_page() {
        let dir = std::env::temp_dir().join(format!("magi-launch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("snake.html"), "").unwrap();
        std::fs::write(dir.join("index.html"), "").unwrap();
        assert_eq!(find(&dir, &["snake.html".into()]), Some(Launch::Page(dir.join("snake.html"))));
        std::fs::write(dir.join("package.json"), r#"{"scripts":{"start":"node x.js"}}"#).unwrap();
        assert!(find(&dir, &[]).unwrap().describe(&dir).contains("npm start"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
