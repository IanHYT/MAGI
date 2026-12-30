//! Slash commands ("skills"), expanded in code so no model has to guess what they mean.
//! Built-ins live here; user skills are `<name>.md` files that are only written by `/save`.

use std::fs;
use std::path::{Path, PathBuf};

use crate::CoreError;

const BUILTIN: &[(&str, &str)] = &[
    ("eli5", "Explain this like I'm five: plain words, short sentences, one everyday analogy, no jargon. Keep it under 150 words. {text}"),
    ("tldr", "Answer in at most three sentences, conclusion first. {text}"),
    ("scout", "Investigate only and do not change any files. Report what you found, with file paths, and what you recommend. {text}"),
    ("zerg", "Swarm this. Split it into 3 or 4 independent subtasks that can run in parallel, each owning different files, then 1 verification subtask. Do not reply with [] and do not collapse it into one task. {text}"),
];
/// Commands that act on a goal, so they need text and go to the planner.
const PLAN_ONLY: &[&str] = &["scout", "zerg"];
const RESERVED: &[&str] = &["skill", "skills", "save"];
const PREVIOUS: &str = "(Apply this to your previous answer.)";
const DRAFT_OPEN: &str = "~~~skill ";
const DRAFT_CLOSE: &str = "\n~~~";

/// One folder per user, not per repo, so a skill made anywhere works everywhere.
/// `MAGI_SKILLS_DIR` overrides it.
pub fn user_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("MAGI_SKILLS_DIR") {
        return dir.into();
    }
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
    home.map(PathBuf::from).unwrap_or_default().join(".magi").join("skills")
}

/// What to do with the newest user message.
#[derive(Debug, PartialEq, Eq)]
pub enum Turn {
    /// Not a command: send it as is.
    Pass,
    /// Send this text to the model instead.
    Expanded(String),
    /// Send `prompt` to the model, then wrap its answer with [`draft_reply`].
    Draft { name: String, prompt: String },
    /// Answered by code; no model call.
    Reply(String),
}

fn split(message: &str) -> Option<(String, &str)> {
    let rest = message.trim().strip_prefix('/')?;
    let (name, text) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
    Some((name.to_ascii_lowercase(), text.trim()))
}

/// Also keeps names safe to use as file names.
fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 32 && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
}

fn template(dir: &Path, name: &str) -> Option<String> {
    if let Some((_, t)) = BUILTIN.iter().find(|(n, _)| *n == name) {
        return Some(t.to_string());
    }
    if !valid_name(name) {
        return None;
    }
    fs::read_to_string(dir.join(format!("{name}.md"))).ok()
}

fn fill(template: &str, text: &str) -> String {
    if template.contains("{text}") {
        template.replace("{text}", text).trim().to_string()
    } else {
        format!("{}\n\n{text}", template.trim()).trim().to_string()
    }
}

/// The command name and expanded wording of a goal headed for the planner.
pub fn expand_goal(dir: &Path, goal: &str) -> Result<Option<(String, String)>, CoreError> {
    let Some((name, text)) = split(goal) else { return Ok(None) };
    let Some(found) = template(dir, &name) else { return Ok(None) };
    if text.is_empty() {
        return Err(CoreError::InvalidArgument(format!("say what to /{name}, e.g. /{name} the login page")));
    }
    Ok(Some((name, fill(&found, text))))
}

/// Interpret the newest chat message. `replies` are the earlier assistant answers, oldest first.
pub fn chat_turn(dir: &Path, message: &str, replies: &[&str]) -> Result<Turn, CoreError> {
    let Some((name, text)) = split(message) else { return Ok(Turn::Pass) };
    Ok(match name.as_str() {
        "skills" => Turn::Reply(list(dir)),
        "save" => Turn::Reply(save(dir, replies)?),
        "skill" => {
            let (new, want) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
            let new = new.trim_start_matches('/').to_ascii_lowercase();
            if !valid_name(&new) || want.trim().is_empty() {
                Turn::Reply("Use: /skill <name> <what it should do>. Names are letters, digits and dashes.".into())
            } else if RESERVED.contains(&new.as_str()) || BUILTIN.iter().any(|(n, _)| *n == new) {
                Turn::Reply(format!("/{new} is built in. Pick another name."))
            } else {
                let prompt = format!(
                    "Write a reusable instruction for a slash command named /{new} that does this: {}\n\
                     Reply with only the instruction text, under 80 words. Write {{text}} where the user's input goes.",
                    want.trim()
                );
                Turn::Draft { name: new, prompt }
            }
        }
        _ => match template(dir, &name) {
            None => Turn::Pass,
            Some(_) if PLAN_ONLY.contains(&name.as_str()) => {
                Turn::Reply(format!("/{name} runs from the BALTHASAR box, where it makes a plan for you to approve."))
            }
            Some(_) if text.is_empty() && replies.is_empty() => {
                Turn::Reply(format!("Add something after /{name}."))
            }
            Some(found) => Turn::Expanded(fill(&found, if text.is_empty() { PREVIOUS } else { text })),
        },
    })
}

/// Show a drafted skill. Nothing is written until the user types `/save`.
pub fn draft_reply(name: &str, model_text: &str) -> String {
    let body = model_text.replace("~~~", "");
    let body = body.trim();
    // Some models label the instruction with the command name.
    let body = body.strip_prefix(&format!("/{name}:")).unwrap_or(body).trim();
    format!("Draft of /{name}:\n\n{DRAFT_OPEN}{name}\n{body}{DRAFT_CLOSE}\n\nType /save to keep it, or /skill {name} ... to redraft.")
}

fn save(dir: &Path, replies: &[&str]) -> Result<String, CoreError> {
    let draft = replies.iter().rev().find_map(|r| {
        let (_, rest) = r.split_once(DRAFT_OPEN)?;
        let (name, rest) = rest.split_once('\n')?;
        let (body, _) = rest.split_once(DRAFT_CLOSE)?;
        Some((name.trim(), body.trim()))
    });
    let Some((name, body)) = draft else { return Ok("No draft to save. Start with /skill <name> <what it should do>.".into()) };
    if !valid_name(name) || body.is_empty() || RESERVED.contains(&name) || BUILTIN.iter().any(|(n, _)| *n == name) {
        return Ok("That draft can't be saved. Draft it again with /skill.".into());
    }
    fs::create_dir_all(dir)?;
    fs::write(dir.join(format!("{name}.md")), body)?;
    Ok(format!("Saved /{name}."))
}

fn list(dir: &Path) -> String {
    let mut names: Vec<String> = BUILTIN.iter().map(|(n, _)| format!("/{n}")).collect();
    let mut own: Vec<String> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.strip_suffix(".md").filter(|n| valid_name(n)).map(|n| format!("/{n}")))
        .collect();
    own.sort();
    names.append(&mut own);
    format!("Skills: {}\n/skill <name> <what it should do> drafts a new one.", names.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_expand_and_other_text_passes() {
        let dir = tempfile::TempDir::new().unwrap();
        let d = dir.path();
        assert!(matches!(chat_turn(d, "/ELI5 mutexes", &[]).unwrap(), Turn::Expanded(s) if s.ends_with("150 words. mutexes")));
        assert!(matches!(chat_turn(d, "/tldr", &["long"]).unwrap(), Turn::Expanded(s) if s.ends_with(PREVIOUS)));
        assert!(matches!(chat_turn(d, "/tldr", &[]).unwrap(), Turn::Reply(_)));
        assert!(matches!(chat_turn(d, "/zerg x", &[]).unwrap(), Turn::Reply(_)));
        assert_eq!(chat_turn(d, "/usr/bin is full", &[]).unwrap(), Turn::Pass);
        assert_eq!(chat_turn(d, "hello", &[]).unwrap(), Turn::Pass);
        assert_eq!(expand_goal(d, "/zerg fix it").unwrap().unwrap().0, "zerg");
        assert!(expand_goal(d, "/scout").is_err());
    }

    #[test]
    fn a_skill_is_only_written_by_save() {
        let dir = tempfile::TempDir::new().unwrap();
        let d = dir.path().join("skills");
        let Turn::Draft { name, .. } = chat_turn(&d, "/skill haiku answer as a haiku", &[]).unwrap() else { panic!() };
        let shown = draft_reply(&name, "Answer as a haiku: {text}");
        assert!(!d.exists());
        assert_eq!(chat_turn(&d, "/save", &[&shown]).unwrap(), Turn::Reply("Saved /haiku.".into()));
        assert_eq!(chat_turn(&d, "/haiku rain", &[]).unwrap(), Turn::Expanded("Answer as a haiku: rain".into()));
        assert!(matches!(chat_turn(&d, "/skills", &[]).unwrap(), Turn::Reply(s) if s.contains("/haiku")));
    }

    #[test]
    fn names_cannot_escape_or_replace_builtins() {
        let dir = tempfile::TempDir::new().unwrap();
        for bad in ["/skill ../x y", "/skill zerg y", "/skill save y"] {
            assert!(matches!(chat_turn(dir.path(), bad, &[]).unwrap(), Turn::Reply(_)));
        }
        let forged = format!("{DRAFT_OPEN}../x\nbody{DRAFT_CLOSE}");
        chat_turn(dir.path(), "/save", &[&forged]).unwrap();
        assert!(!dir.path().parent().unwrap().join("x.md").exists());
    }
}
