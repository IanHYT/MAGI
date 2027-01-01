//! Which agent and model does which kind of work: the user's table, and the tag that stores the
//! result on a task.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::backup_power::{is_scout, Subtask};

/// An agent the user can pick, with the model it runs at each strength.
/// A new provider needs one entry here and a runner.
pub struct Agent {
    pub id: &'static str,
    pub label: &'static str,
    /// Light, medium, heavy.
    pub models: [&'static str; 3],
}

pub const AGENTS: &[Agent] = &[
    Agent { id: "claude", label: "Claude", models: ["Haiku", "Sonnet", "Opus"] },
    Agent { id: "antigravity", label: "Antigravity", models: ["Gemini Hydrogen", "Gemini Carbon", "Gemini Neon"] },
];

const STRENGTHS: [&str; 3] = ["light", "medium", "heavy"];

/// Kind, label, and who does it until the user says otherwise. An empty choice leaves it to the planner.
pub const KINDS: &[(&str, &str, &str)] = &[
    ("build", "Code", "claude"),
    ("modelling", "3D modelling", "claude"),
    ("creative", "Creative (art, story, visual style)", "antigravity"),
    ("test", "Testing", "antigravity"),
    ("docs", "Docs", ""),
    ("scout", "Scouting", ""),
];

pub type Routes = BTreeMap<String, String>;

/// Splits `agent` or `agent:strength`. `None` when it names nothing we can run.
fn parse_choice(choice: &str) -> Option<(&str, Option<&str>)> {
    let (agent, strength) = match choice.split_once(':') {
        Some((agent, strength)) => (agent, Some(strength)),
        None => (choice, None),
    };
    let known = AGENTS.iter().any(|a| a.id == agent) && strength.is_none_or(|s| STRENGTHS.contains(&s));
    known.then_some((agent, strength))
}

/// The saved table over the defaults. Anything unreadable falls back to the default.
pub fn load_routes(saved: Option<&str>) -> Routes {
    let saved: Routes = saved.and_then(|raw| serde_json::from_str(raw).ok()).unwrap_or_default();
    KINDS
        .iter()
        .map(|(kind, _, default)| {
            let choice = saved.get(*kind).filter(|c| c.is_empty() || parse_choice(c).is_some());
            (kind.to_string(), choice.cloned().unwrap_or_else(|| default.to_string()))
        })
        .collect()
}

pub fn set_route(routes: &mut Routes, kind: &str, choice: &str) -> Result<(), String> {
    if !choice.is_empty() && parse_choice(choice).is_none() {
        return Err(format!("unknown model choice: {choice}"));
    }
    match routes.get_mut(kind) {
        Some(slot) => *slot = choice.to_string(),
        None => return Err(format!("unknown kind of task: {kind}")),
    }
    Ok(())
}

/// Puts the user's table over whatever the planner picked. A step with no kind is left alone.
pub fn apply_routes(routes: &Routes, subtasks: &mut [Subtask]) {
    for step in subtasks {
        // Small planners file 3D work under art, which would send it to the wrong model.
        if step.kind == "creative" && makes_3d(&format!("{} {}", step.title, step.description)) {
            step.kind = "modelling".to_string();
        }
        let Some((agent, strength)) = routes.get(&step.kind).and_then(|c| parse_choice(c)) else { continue };
        step.agent = agent.to_string();
        if let Some(strength) = strength {
            step.strength = strength.to_string();
        }
    }
}

/// Whether the text is about making a 3D object, not just about a 3D game.
fn makes_3d(text: &str) -> bool {
    const SIGNS: &[&str] = &["3d model", "3d mesh", "3d asset", "3d object", "3d sculpt", "blender", "glb", "gltf", "low poly", "low-poly"];
    let text = text.to_lowercase();
    SIGNS.iter().any(|sign| text.contains(sign))
}

/// What the settings screen draws.
pub fn routes_view(routes: &Routes) -> Value {
    let kinds: Vec<Value> = KINDS
        .iter()
        .map(|(id, label, _)| json!({ "id": id, "label": label, "choice": routes.get(*id) }))
        .collect();
    let agents: Vec<Value> = AGENTS
        .iter()
        .map(|a| json!({ "id": a.id, "label": a.label, "models": a.models }))
        .collect();
    json!({ "kinds": kinds, "agents": agents })
}

pub fn known_kind(kind: &str) -> bool {
    KINDS.iter().any(|(id, ..)| *id == kind)
}

/// The first line of a planned task's description.
pub fn task_tag(agent: &str, strength: &str, kind: &str) -> String {
    if known_kind(kind) {
        format!("[agent: {agent} | strength: {strength} | kind: {kind}]")
    } else {
        format!("[agent: {agent} | strength: {strength}]")
    }
}

fn tag_field(description: &str, field: &str) -> Option<String> {
    let tag = description.strip_prefix('[')?.split(']').next()?;
    tag.split('|').find_map(|part| {
        let (key, value) = part.split_once(':')?;
        key.trim().eq_ignore_ascii_case(field).then(|| value.trim().to_lowercase())
    })
}

/// Whether a task starts only after the building is finished, and works on top of it.
/// `owner` is who runs it, or empty when nobody does yet. Tasks saved before kinds existed go by
/// agent: back then Antigravity only tested.
pub fn waits_for_builds(title: &str, description: &str, owner: &str) -> bool {
    if is_scout(title) {
        return false;
    }
    match tag_field(description, "kind").as_deref() {
        Some("test") => true,
        Some("build" | "modelling" | "creative" | "scout") => false,
        _ => owner == "antigravity" || tag_field(description, "agent").as_deref() == Some("antigravity"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(kind: &str, agent: &str) -> Subtask {
        Subtask {
            title: "x".into(),
            description: String::new(),
            agent: agent.into(),
            strength: "medium".into(),
            why: String::new(),
            kind: kind.into(),
        }
    }

    #[test]
    fn the_users_table_beats_the_planner() {
        let mut routes = load_routes(None);
        set_route(&mut routes, "modelling", "claude:heavy").unwrap();
        let mut plan = vec![step("creative", "claude"), step("modelling", "antigravity"), step("docs", "antigravity"), step("", "antigravity")];
        apply_routes(&routes, &mut plan);
        let got: Vec<_> = plan.iter().map(|s| (s.agent.as_str(), s.strength.as_str())).collect();
        assert_eq!(got, [("antigravity", "medium"), ("claude", "heavy"), ("antigravity", "medium"), ("antigravity", "medium")]);
    }

    #[test]
    fn three_d_work_filed_as_art_still_goes_to_the_modeller() {
        let mut sword = step("creative", "claude");
        sword.description = "Make a 3D model of a sword in Blender and export it as GLB".into();
        let mut story = step("creative", "claude");
        story.description = "Write the backstory for the 3D space game".into();
        let mut plan = vec![sword, story];
        apply_routes(&load_routes(None), &mut plan);
        assert_eq!((plan[0].kind.as_str(), plan[0].agent.as_str()), ("modelling", "claude"));
        assert_eq!((plan[1].kind.as_str(), plan[1].agent.as_str()), ("creative", "antigravity"));
    }

    #[test]
    fn bad_choices_are_refused_or_ignored() {
        let mut routes = load_routes(Some(r#"{"build":"nobody","test":"","creative":"claude:light"}"#));
        assert_eq!((routes["build"].as_str(), routes["test"].as_str(), routes["creative"].as_str()), ("claude", "", "claude:light"));
        assert!(set_route(&mut routes, "build", "claude:huge").is_err());
        assert!(set_route(&mut routes, "cooking", "claude").is_err());
        assert_eq!(load_routes(Some("not json")), load_routes(None));
    }

    #[test]
    fn only_checking_steps_wait_for_the_build() {
        let tagged = |agent: &str, kind: &str| format!("{}\nDo it", task_tag(agent, "light", kind));
        assert!(!waits_for_builds("Draw the logo", &tagged("antigravity", "creative"), ""));
        assert!(waits_for_builds("Test it", &tagged("claude", "test"), "claude"));
        assert!(!waits_for_builds("Scout: look", &tagged("antigravity", ""), ""));
        // Saved before kinds existed.
        assert!(waits_for_builds("Test it", "[agent: antigravity | strength: light]\nx", "claude"));
        assert!(!waits_for_builds("Build it", "[agent: claude | strength: light]\nx", ""));
    }
}
