//! The one list of agents MAGI can run, and the user's table of which one does which kind of work.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::backup_power::Subtask;
use crate::base::{find_in_path, Runner};
use crate::{AntigravityRunner, ClaudeRunner};

/// An agent the user can pick, with the model it runs at each strength.
/// A new provider needs one entry here and a `Runner`.
pub struct Agent {
    pub id: &'static str,
    pub label: &'static str,
    /// The command it runs.
    cli: &'static str,
    /// Other names a planner may use for it.
    aliases: &'static [&'static str],
    /// The model id and its name on screen, for light, medium and heavy work.
    models: [(&'static str, &'static str); 3],
    runner: fn(&'static str) -> Arc<dyn Runner>,
}

impl Agent {
    pub fn installed(&self) -> bool {
        find_in_path(self.cli).is_some()
    }

    /// Anything but light or heavy counts as medium.
    pub fn model(&self, strength: &str) -> &'static str {
        let size = STRENGTHS.iter().position(|s| strength.eq_ignore_ascii_case(s)).unwrap_or(1);
        self.models[size].0
    }

    pub fn runner(&self, strength: &str) -> Arc<dyn Runner> {
        (self.runner)(self.model(strength))
    }
}

pub const AGENTS: &[Agent] = &[
    Agent {
        id: "claude",
        label: "Claude",
        cli: "claude",
        aliases: &[],
        models: [("haiku", "Haiku"), ("sonnet", "Sonnet"), ("opus", "Opus")],
        runner: |model| Arc::new(ClaudeRunner::new(Some(model.to_string()), None, None)),
    },
    Agent {
        id: "antigravity",
        label: "Antigravity",
        cli: "agy",
        aliases: &["agy", "gemini"],
        models: [
            ("gemini-4-hydrogen", "Gemini Hydrogen"),
            ("gemini-4-carbon", "Gemini Carbon"),
            ("gemini-4-neon", "Gemini Neon"),
        ],
        runner: |model| Arc::new(AntigravityRunner::new().with_model(model)),
    },
];

pub fn agent_named(name: &str) -> Option<&'static Agent> {
    AGENTS.iter().find(|a| a.id == name || a.aliases.contains(&name))
}

/// Empty for an agent that is not in the list.
pub fn model_for(agent: &str, strength: &str) -> &'static str {
    agent_named(agent).map_or("", |a| a.model(strength))
}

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
        .map(|a| json!({ "id": a.id, "label": a.label, "models": a.models.map(|(_, name)| name) }))
        .collect();
    json!({ "kinds": kinds, "agents": agents })
}

pub fn known_kind(kind: &str) -> bool {
    KINDS.iter().any(|(id, ..)| *id == kind)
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
    fn agents_are_found_by_any_name_and_strength_picks_the_model() {
        assert_eq!(agent_named("gemini").unwrap().id, "antigravity");
        assert!(agent_named("local").is_none());
        assert_eq!((model_for("claude", "HEAVY"), model_for("claude", "?"), model_for("antigravity", "light")), ("opus", "sonnet", "gemini-4-hydrogen"));
        for agent in AGENTS {
            assert_eq!(agent.runner("light").name(), agent.id);
        }
    }

    #[test]
    fn bad_choices_are_refused_or_ignored() {
        let mut routes = load_routes(Some(r#"{"build":"nobody","test":"","creative":"claude:light"}"#));
        assert_eq!((routes["build"].as_str(), routes["test"].as_str(), routes["creative"].as_str()), ("claude", "", "claude:light"));
        assert!(set_route(&mut routes, "build", "claude:huge").is_err());
        assert!(set_route(&mut routes, "cooking", "claude").is_err());
        assert_eq!(load_routes(Some("not json")), load_routes(None));
    }
}
