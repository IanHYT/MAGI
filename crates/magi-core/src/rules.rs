//! A project's own guardrails, kept in `magi-rules.json` at its root and enforced by the merge gate.

use crate::CoreError;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const FILE: &str = "magi-rules.json";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Rule {
    pub text: String,
    /// Text that new code may not contain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forbid: Option<String>,
    /// A command that must pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<String>,
    pub added: String,
    pub by: String,
    /// Proposals stay unapproved, and unenforced, until the human says yes.
    pub approved: bool,
}

pub fn load(repo: &Path) -> Result<Vec<Rule>, CoreError> {
    match std::fs::read_to_string(repo.join(FILE)) {
        Ok(text) => Ok(serde_json::from_str(&text)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e.into()),
    }
}

pub fn save(repo: &Path, rules: &[Rule]) -> Result<(), CoreError> {
    Ok(std::fs::write(repo.join(FILE), serde_json::to_string_pretty(rules)? + "\n")?)
}

/// Adds `rule` unless one already forbids or runs the same thing. A blank pattern would match everything.
pub fn add(repo: &Path, rule: Rule) -> Result<bool, CoreError> {
    let value = |r: &Rule| r.forbid.clone().or_else(|| r.run.clone()).unwrap_or_default();
    if value(&rule).trim().is_empty() {
        return Err(CoreError::InvalidArgument("a rule needs a pattern or a command".into()));
    }
    let mut rules = load(repo)?;
    if rules.iter().any(|r| value(r) == value(&rule)) {
        return Ok(false);
    }
    rules.push(rule);
    save(repo, &rules)?;
    Ok(true)
}
