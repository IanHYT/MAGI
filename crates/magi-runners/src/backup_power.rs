//! Backup Power failover router over free-tier OpenAI-compatible APIs (plus local Ollama).

use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use regex::RegexBuilder;
use reqwest::header::HeaderMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, thiserror::Error)]
pub enum BackupPowerError {
    #[error("all backup power providers failed: {0}")]
    AllFailed(String),
    #[error("HTTP {status}: {body}")]
    HttpStatus { status: u16, body: String },
    #[error("{0}")]
    ParseError(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("http client error: {0}")]
    Reqwest(#[from] reqwest::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Provider {
    pub name: String,
    pub base_url: String,
    #[serde(default)]
    pub api_key_env: String,
    pub model: String,
    #[serde(skip)]
    pub cooldown_until: Option<Instant>,
}

impl Provider {
    pub fn new(
        name: impl Into<String>,
        base_url: impl Into<String>,
        api_key_env: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            base_url: base_url.into(),
            api_key_env: api_key_env.into(),
            model: model.into(),
            cooldown_until: None,
        }
    }

    pub fn api_key(&self) -> Option<String> {
        if self.api_key_env.is_empty() {
            return Some("ollama".to_string());
        }
        std::env::var(&self.api_key_env)
            .ok()
            .filter(|v| !v.is_empty())
    }

    pub fn configured(&self) -> bool {
        self.api_key().is_some()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

fn default_agent() -> String {
    "claude".to_string()
}

fn default_strength() -> String {
    "medium".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Subtask {
    pub title: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_agent")]
    pub agent: String,
    #[serde(default = "default_strength")]
    pub strength: String,
    /// One line on why this subtask and this agent.
    #[serde(default)]
    pub why: String,
    /// One of `routing::KINDS`, or empty when the planner gave none.
    #[serde(default)]
    pub kind: String,
}

/// Context window requested from Ollama (its default on an 8 GB GPU is 4096).
const OLLAMA_NUM_CTX: u32 = 16384;

pub fn default_providers() -> Vec<Provider> {
    let ollama_model = std::env::var("OLLAMA_MODEL")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "qwen3.6:35b-a3b-coding".to_string());

    vec![
        Provider::new("ollama", "http://localhost:11434/v1", "", ollama_model),
        Provider::new(
            "groq",
            "https://api.groq.com/openai/v1",
            "GROQ_API_KEY",
            "llama-3.3-70b-versatile",
        ),
        Provider::new(
            "cerebras",
            "https://api.cerebras.ai/v1",
            "CEREBRAS_API_KEY",
            "llama-3.3-70b",
        ),
        Provider::new(
            "openrouter",
            "https://openrouter.ai/api/v1",
            "OPENROUTER_API_KEY",
            "qwen/qwen3-coder:free",
        ),
        Provider::new(
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            "GEMINI_API_KEY",
            "gemini-2.5-flash",
        ),
    ]
}

/// Load `<repo>/.harness/backup_power.json` if present, else return `default_providers()`.
pub fn load_providers(repo: Option<&Path>) -> Vec<Provider> {
    if let Some(r) = repo {
        let cfg = r.join(".harness").join("backup_power.json");
        if cfg.exists() {
            if let Ok(raw) = std::fs::read_to_string(&cfg) {
                if let Ok(parsed) = serde_json::from_str::<Vec<Provider>>(&raw) {
                    return parsed;
                }
            }
        }
    }
    default_providers()
}

fn retry_after(headers: &HeaderMap, default_secs: f64) -> Duration {
    if let Some(val) = headers.get("retry-after") {
        if let Ok(s) = val.to_str() {
            if let Ok(secs) = s.trim().parse::<f64>() {
                return Duration::from_secs_f64(secs.max(1.0));
            }
        }
    }
    Duration::from_secs_f64(default_secs)
}

fn strip_think_tags(text: &str) -> String {
    let think_re = RegexBuilder::new(r"<think>.*?</think>")
        .dot_matches_new_line(true)
        .case_insensitive(true)
        .build()
        .expect("valid think regex");
    let without_closed = think_re.replace_all(text, "");
    // Also strip an unclosed trailing <think> block if a reasoning model hit max_tokens mid-thought.
    let open_re = RegexBuilder::new(r"<think>.*$")
        .dot_matches_new_line(true)
        .case_insensitive(true)
        .build()
        .expect("valid unclosed think regex");
    let text = open_re.replace_all(&without_closed, "");
    // Ollama's native API can return the reasoning with only the closing tag.
    let text = text.rsplit("</think>").next().unwrap_or(&text);
    text.trim().to_string()
}

/// Read-only look-around subtasks, by the title the planner is told to use.
pub fn is_scout(title: &str) -> bool {
    let title = title.trim_start().to_lowercase();
    title.starts_with("scout") || title.starts_with("recon")
}

/// Appended to every planner prompt, local or Claude.
/// Splits a leading `REASONING:` line off a planner reply, so brackets in it cannot break the JSON.
const LOOP_REPEATS: usize = 4;

/// Small models can get stuck saying the same lines until the reply budget is gone. A block of up to
/// eight lines said four times in a row is kept once.
pub fn cut_loop(text: &str) -> Option<String> {
    let lines: Vec<(usize, &str)> = text
        .split_inclusive('\n')
        .scan(0, |at, raw| {
            let start = *at;
            *at += raw.len();
            Some((start, raw.trim()))
        })
        .filter(|(_, line)| !line.is_empty())
        .collect();
    for first in 0..lines.len() {
        for size in 1..=8 {
            let Some(run) = lines.get(first..first + size * LOOP_REPEATS) else { break };
            // Short runs such as closing brackets repeat in ordinary code.
            let weight: usize = run[..size].iter().map(|l| l.1.len()).sum();
            if weight < 20 || !(size..run.len()).all(|i| run[i].1 == run[i - size].1) {
                continue;
            }
            let end = run[size].0;
            return Some(format!("{}\n\n[cut off: the model started repeating itself]", text[..end].trim_end()));
        }
    }
    None
}

pub fn split_reasoning(text: &str) -> (String, String) {
    let text = strip_think_tags(text);
    let mut reasoning = String::new();
    let rest: Vec<&str> = text
        .lines()
        .filter(|line| match line.trim().strip_prefix("REASONING:") {
            Some(r) if reasoning.is_empty() => {
                reasoning = r.trim().to_string();
                false
            }
            _ => true,
        })
        .collect();
    (reasoning, rest.join("\n"))
}

/// Words that keep a question with the human however the model feels about it.
fn needs_human(question: &str, options: &[String]) -> bool {
    const RISKY: &[&str] = &[
        "delet", "remov", "drop", "overwrit", "wipe", "reset", "migrat", "data", "password", "secret", "token",
        "key", "auth", "approv", "allow", "permi", "storage", "format", "schema", "database", "architect", "framework", "librar", "depend", "api", "secur", "pay", "money", "cost", "purchas", "deploy", "publish", "push", "production", "install",
    ];
    let text = format!("{question} {}", options.join(" ")).to_lowercase();
    let risky = text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| RISKY.iter().any(|stem| word.starts_with(stem)));
    // The plain approve/changes/reject gate is a permission request, not a design choice.
    risky || options.iter().any(|o| matches!(o.to_lowercase().as_str(), "approve" | "reject"))
}

fn parse_rule(text: &str, removed: &str) -> Option<(String, String)> {
    let text = strip_think_tags(text);
    let value: Value = serde_json::from_str(&text[text.find('{')?..=text.rfind('}')?]).ok()?;
    let forbid = value.get("forbid")?.as_str()?.trim();
    let rule = value.get("text")?.as_str()?.trim();
    (forbid.len() >= 4 && !rule.is_empty() && removed.contains(forbid)).then(|| (rule.to_string(), forbid.to_string()))
}

fn parse_choice(text: &str, count: usize) -> Option<(usize, String)> {
    let text = strip_think_tags(text);
    let json = &text[text.find('{')?..=text.rfind('}')?];
    let value: Value = serde_json::from_str(json).ok()?;
    if value.get("ask_user")?.as_bool()? {
        return None;
    }
    let choice = value.get("choice")?.as_u64()? as usize;
    let reason = value.get("reason").and_then(|r| r.as_str()).unwrap_or("").replace('\n', " ");
    (1..=count).contains(&choice).then(|| (choice - 1, reason))
}

pub const PLANNER_CONTEXT_RULE: &str = "You are given the project's file names and earlier requests. \
The coding agents can read every file themselves, so for a change or bug fix in an existing project return \
a 'claude' subtask that makes the change. Use a scout only when you cannot tell what to ask for. \
Unless you reply [], first write one line starting 'REASONING:' saying how you split the work, then the JSON array. \
Give every object two more keys: 'why' (one short line on why it exists and why that agent) and 'kind': \
'build' (code), 'modelling' (3D models, meshes, scenes, CAD), 'creative' (art, story, writing, visual style, names), \
'test', 'docs' or 'scout'. The user has chosen an agent for each kind, so label the kind by the work itself. \
When a request has a substantial creative or 3D modelling part besides the code, give that part its own subtask.";

const PLAN_ATTEMPTS: usize = 3;

/// Whether the request plainly asks for work, so that an empty plan means the planner failed.
pub fn asks_for_work(goal: &str) -> bool {
    const VERBS: &[&str] = &["make", "build", "create", "add", "fix", "write", "implement", "refactor", "update", "change", "remove", "boot"];
    let goal = goal.trim().to_lowercase();
    !goal.ends_with('?') && goal.split(|c: char| !c.is_alphanumeric()).any(|word| VERBS.contains(&word))
}

/// The whole request as one Claude build, for when the planner produced nothing usable.
pub fn whole_goal_plan(goal: &str) -> Vec<Subtask> {
    let mut plan = vec![Subtask {
        title: goal.trim().chars().take(60).collect(),
        description: goal.trim().to_string(),
        agent: "claude".to_string(),
        strength: "medium".to_string(),
        why: "The planner gave no usable plan, so the whole request goes to one agent.".to_string(),
        kind: "build".to_string(),
    }];
    ensure_test_suite_subtask(goal, &mut plan);
    plan
}

pub fn ensure_test_suite_subtask(goal: &str, subtasks: &mut Vec<Subtask>) {
    if subtasks.is_empty() {
        return;
    }
    let all_recon = subtasks.iter().all(|s| {
        let title = s.title.to_lowercase();
        title.contains("scout")
            || title.contains("recon")
            || title.contains("summarize")
            || title.contains("research")
    });
    if all_recon {
        return;
    }
    let has_test = subtasks.iter().any(|s| {
        let title = s.title.to_lowercase();
        s.kind == "test"
            || s.kind.is_empty()
                && s.agent == "antigravity"
                && (title.contains("test")
                || title.contains("verify")
                || title.contains("check")
                || title.contains("review"))
    });
    if !has_test {
        if subtasks.len() >= 5 {
            subtasks.truncate(4);
        }
        subtasks.push(Subtask {
            title: "Build test suite & verify changes".to_string(),
            description: format!(
                "Create and run a test suite verifying all changes for: {goal}. Check syntax, core behavior, and edge cases; report pass/fail with evidence."
            ),
            agent: "antigravity".to_string(),
            strength: "medium".to_string(),
            why: String::new(),
            kind: "test".to_string(),
        });
    }
    add_hard_testing(goal, subtasks);
}

/// A big build also gets agents whose only job is to break it. Small ones keep the single test step.
fn add_hard_testing(goal: &str, subtasks: &mut Vec<Subtask>) {
    let builds: Vec<&Subtask> = subtasks.iter().filter(|s| !is_scout(&s.title) && (s.kind == "build" || s.kind.is_empty() && s.agent == "claude")).collect();
    if builds.len() < 2 && !builds.iter().any(|s| s.strength == "heavy") {
        return;
    }
    let jobs = [
        ("Stress test the build", "load and concurrency: large inputs, thousands of records, rapid repeated and simultaneous actions, restarts in the middle of work"),
        ("Hunt edge cases", "edge cases: empty, huge, unicode and malformed input, out-of-order and duplicate actions, missing or corrupted data, every error path"),
    ];
    for (title, focus) in jobs {
        // Six is the store's cap on subtasks per goal.
        if subtasks.len() >= 6 {
            break;
        }
        subtasks.push(Subtask {
            title: title.to_string(),
            description: format!(
                "Try to break what was built for: {goal}\nFocus on {focus}. Write your tests in a new file of your own, fix the bugs they expose, and report each one with how to reproduce it."
            ),
            agent: "antigravity".to_string(),
            strength: "medium".to_string(),
            why: "big build, so it is attacked as well as tested".to_string(),
            kind: "test".to_string(),
        });
    }
}

/// The task list wherever it sits in a reply: bare, wrapped in an object, or between other text.
fn find_plan(text: &str) -> Option<Vec<Value>> {
    let mut empty = None;
    for (at, _) in text.match_indices('[') {
        let mut values = serde_json::Deserializer::from_str(&text[at..]).into_iter::<Value>();
        match values.next() {
            Some(Ok(Value::Array(list))) if list.iter().any(Value::is_object) => return Some(list),
            Some(Ok(Value::Array(list))) if list.is_empty() => empty = Some(list),
            _ => {}
        }
    }
    empty
}

pub fn extract_json_array(text: &str) -> Result<Vec<Subtask>, BackupPowerError> {
    let mut cleaned = strip_think_tags(text);
    let fence_re = RegexBuilder::new(r"```(?:json)?\s*(.*?)```")
        .dot_matches_new_line(true)
        .case_insensitive(true)
        .build()
        .expect("valid fence regex");
    if let Some(caps) = fence_re.captures(&cleaned) {
        if let Some(inner) = caps.get(1) {
            cleaned = inner.as_str().trim().to_string();
        }
    }

    let parsed = find_plan(&cleaned).ok_or_else(|| {
        let preview: String = text.chars().take(200).collect();
        BackupPowerError::ParseError(format!("model did not return a JSON array: {preview}"))
    })?;
    let arr = &parsed;

    if arr.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    for item in arr.iter().take(5) {
        if let Some(obj) = item.as_object() {
            let title = obj
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if !title.is_empty() {
                let description = obj
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let raw_agent = obj
                    .get("agent")
                    .and_then(|v| v.as_str())
                    .unwrap_or("claude")
                    .trim()
                    .to_lowercase();
                let agent = match raw_agent.as_str() {
                    "claude" | "antigravity" | "local" => raw_agent,
                    "agy" | "gemini" => "antigravity".to_string(),
                    "ollama" => "local".to_string(),
                    _ => "claude".to_string(),
                };
                let raw_strength = obj
                    .get("strength")
                    .and_then(|v| v.as_str())
                    .unwrap_or("medium")
                    .trim()
                    .to_lowercase();
                let strength = match raw_strength.as_str() {
                    "light" | "medium" | "heavy" => raw_strength,
                    _ => "medium".to_string(),
                };
                let text = |key: &str| obj.get(key).and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
                let kind = match text("kind").to_lowercase() {
                    _ if is_scout(&title) => "scout".to_string(),
                    k if crate::routing::known_kind(&k) => k,
                    _ => String::new(),
                };
                out.push(Subtask {
                    title,
                    description,
                    agent,
                    strength,
                    why: text("why"),
                    kind,
                });
            }
        }
    }

    if out.is_empty() {
        let preview: String = text.chars().take(200).collect();
        return Err(BackupPowerError::ParseError(format!(
            "JSON array contained no valid subtasks: {preview}"
        )));
    }
    Ok(out)
}

pub struct BackupPowerRouter {
    providers: Mutex<Vec<Provider>>,
    client: reqwest::Client,
}

impl BackupPowerRouter {
    pub fn new(providers: Option<Vec<Provider>>) -> Self {
        let list = providers.unwrap_or_else(|| load_providers(None));
        let client = reqwest::Client::builder()
            .build()
            .expect("reqwest rustls client");
        Self {
            providers: Mutex::new(list),
            client,
        }
    }

    pub fn available(&self) -> Vec<(Provider, bool, f64)> {
        let now = Instant::now();
        let guard = self.providers.lock().expect("providers mutex poisoned");
        guard
            .iter()
            .map(|p| {
                let cd = p
                    .cooldown_until
                    .and_then(|until| until.checked_duration_since(now))
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(0.0);
                (p.clone(), p.configured(), cd)
            })
            .collect()
    }

    pub async fn chat(
        &self,
        messages: &[ChatMessage],
        system: Option<&str>,
        max_tokens: u32,
        timeout: Duration,
    ) -> Result<(String, String), BackupPowerError> {
        let (provider, text, _truncated) = self
            .chat_with_options(messages, system, max_tokens, timeout, None)
            .await?;
        Ok((provider, text))
    }

    pub async fn chat_with_options(
        &self,
        messages: &[ChatMessage],
        system: Option<&str>,
        max_tokens: u32,
        timeout: Duration,
        think: Option<bool>,
    ) -> Result<(String, String, bool), BackupPowerError> {
        let (mut provider, mut text, mut truncated) =
            self.chat_shaped(messages, system, max_tokens, timeout, think, None).await?;
        // Nothing but thinking, or a loop: ask once more with thinking off.
        if think.is_none() && (text.is_empty() || cut_loop(&text).is_some()) {
            (provider, text, truncated) =
                self.chat_shaped(messages, system, max_tokens, timeout, Some(false), None).await?;
        }
        if let Some(cut) = cut_loop(&text) {
            text = cut;
        } else if think.is_none() && text.is_empty() {
            text = "The model ran out of room before it answered. Try a shorter question or a bigger model.".to_string();
        }
        Ok((provider, text, truncated))
    }

    /// `shape` is a JSON schema Ollama holds the reply to. Other providers ignore it.
    async fn chat_shaped(
        &self,
        messages: &[ChatMessage],
        system: Option<&str>,
        max_tokens: u32,
        timeout: Duration,
        think: Option<bool>,
        shape: Option<&Value>,
    ) -> Result<(String, String, bool), BackupPowerError> {
        let mut full_messages = Vec::with_capacity(messages.len() + 1);
        if let Some(sys) = system {
            full_messages.push(ChatMessage {
                role: "system".to_string(),
                content: sys.to_string(),
            });
        }
        full_messages.extend_from_slice(messages);

        let len = {
            let guard = self.providers.lock().expect("providers mutex poisoned");
            guard.len()
        };

        let mut errors = Vec::new();

        for idx in 0..len {
            let provider = {
                let guard = self.providers.lock().expect("providers mutex poisoned");
                guard[idx].clone()
            };

            let Some(api_key) = provider.api_key() else {
                errors.push(format!("{}: missing {}", provider.name, provider.api_key_env));
                continue;
            };

            let now = Instant::now();
            if let Some(until) = provider.cooldown_until {
                if until > now {
                    let left = (until - now).as_secs_f64();
                    errors.push(format!("{}: cooldown ({left:.0}s left)", provider.name));
                    continue;
                }
            }

            // Ollama's OpenAI endpoint cannot set the context size and silently cuts long prompts
            // to its small default, so local requests use the native API instead.
            let base = provider.base_url.trim_end_matches('/');
            let native = base
                .strip_suffix("/v1")
                .filter(|_| provider.name == "ollama");
            let url = match native {
                Some(root) => format!("{root}/api/chat"),
                None => format!("{base}/chat/completions"),
            };
            let mut req_messages = full_messages.clone();
            if think == Some(false) && provider.name == "ollama" {
                if let Some(last) = req_messages.iter_mut().rev().find(|m| m.role == "user") {
                    if !last.content.starts_with("/no_think") {
                        last.content = format!("/no_think\n{}", last.content);
                    }
                }
            }
            let mut body = serde_json::json!({
                "model": provider.model,
                "messages": req_messages,
                "max_tokens": max_tokens,
            });
            if let Some(t) = think {
                if provider.name == "ollama" {
                    body["think"] = serde_json::json!(t);
                }
            }

            if native.is_some() {
                body["stream"] = serde_json::json!(false);
                body["options"] =
                    serde_json::json!({ "num_ctx": OLLAMA_NUM_CTX, "num_predict": max_tokens, "repeat_penalty": 1.15 });
                if let Some(shape) = shape {
                    body["format"] = shape.clone();
                }
            }

            // A traced run also records the local model's reasoning, so ask for it unless a caller said no.
            if crate::trace::enabled() && think.is_none() && native.is_some() {
                body["think"] = serde_json::json!(true);
                body["options"]["num_predict"] = serde_json::json!(max_tokens.max(8192));
                if let Some(sys) = body["messages"][0]["content"].as_str() {
                    body["messages"][0]["content"] = serde_json::json!(sys.replace("/no_think", ""));
                }
            }
            let mut trace = crate::trace::Trace::open(&format!("llm-{}", provider.name));
            trace.write(
                "request",
                serde_json::json!({ "provider": provider.name, "url": url, "body": body, "skipped_before": errors }),
            );

            let resp_res = self
                .client
                .post(&url)
                .bearer_auth(api_key)
                // Thinking makes a large local model much slower; don't fail over because of the logging.
                .timeout(if crate::trace::enabled() { timeout.max(Duration::from_secs(1200)) } else { timeout })
                .json(&body)
                .send()
                .await;

            match resp_res {
                Err(e) => {
                    let mut guard = self.providers.lock().expect("providers mutex poisoned");
                    guard[idx].cooldown_until = Some(Instant::now() + Duration::from_secs(60));
                    let kind = if e.is_timeout() {
                        "Timeout"
                    } else if e.is_connect() {
                        "ConnectionError"
                    } else {
                        "RequestError"
                    };
                    errors.push(format!("{}: {kind} (cooldown 60s)", provider.name));
                    trace.write("error", serde_json::json!(e.to_string()));
                }
                Ok(resp) => {
                    let status = resp.status();
                    if !status.is_success() {
                        trace.write("error", serde_json::json!({ "status": status.as_u16() }));
                    }
                    if status.as_u16() == 429 {
                        let wait = retry_after(resp.headers(), 60.0);
                        let mut guard = self.providers.lock().expect("providers mutex poisoned");
                        guard[idx].cooldown_until = Some(Instant::now() + wait);
                        errors.push(format!(
                            "{}: 429 rate limited (cooldown {:.0}s)",
                            provider.name,
                            wait.as_secs_f64()
                        ));
                    } else if status.is_server_error() {
                        let wait = retry_after(resp.headers(), 60.0);
                        let mut guard = self.providers.lock().expect("providers mutex poisoned");
                        guard[idx].cooldown_until = Some(Instant::now() + wait);
                        errors.push(format!(
                            "{}: HTTP {} (cooldown {:.0}s)",
                            provider.name,
                            status.as_u16(),
                            wait.as_secs_f64()
                        ));
                    } else if !status.is_success() {
                        let body = resp.text().await.unwrap_or_default();
                        return Err(BackupPowerError::HttpStatus {
                            status: status.as_u16(),
                            body,
                        });
                    } else {
                        let payload: Value = resp.json().await?;
                        trace.write("response", payload.clone());
                        let msg_obj = payload
                            .get("message")
                            .or_else(|| payload.pointer("/choices/0/message"));
                        let raw = msg_obj
                            .and_then(|m| m.get("content"))
                            .and_then(|c| c.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        let stripped = strip_think_tags(&raw);
                        let text = if stripped.is_empty() { raw } else { stripped };
                        let truncated = payload
                            .get("done_reason")
                            .or_else(|| payload.pointer("/choices/0/finish_reason"))
                            .and_then(|v| v.as_str())
                            == Some("length");
                        return Ok((provider.name, text, truncated));
                    }
                }
            }
        }

        Err(BackupPowerError::AllFailed(errors.join("; ")))
    }

    /// `context` is what the planner may read before the request: file names, earlier requests, scout reports.
    pub async fn decompose(&self, goal: &str, context: &str) -> Result<(String, String, Vec<Subtask>), BackupPowerError> {
        let system = "You are BALTHASAR-1, the router for a multi-agent coding harness. \
            If the user message is casual conversation, a greeting (e.g. 'what's up', 'hi', 'thanks'), \
            or a simple question that needs NO code changes or subagents, reply ONLY with []. \
            Use the MINIMUM number of subtasks needed: prefer 1 'claude' subtask for small or single-file builds; \
            only split into 2-4 'claude' subtasks when changes genuinely span separate modules/files. \
            If the goal is too complex or targets a large unfamiliar codebase (like a massive Roblox game) to plan safely without reading it first, \
            honestly acknowledge that by returning 1-2 read-only scout/recon subtasks (title starting with 'Scout:' or 'Recon:', assigned to 'claude' and/or 'antigravity', strength 'light' or 'medium') \
            instructing them to inspect the relevant files/CodeGraph and post a concise architectural summary via post_update so you can plan implementation with real facts. \
            Otherwise, end with 1 concise test-suite & verification subtask assigned to 'antigravity' (strength 'light' or 'medium' for simple tests). \
            Reply ONLY with a JSON array of objects having keys: 'title' (string), 'description' (string), \
            'agent' ('claude', 'antigravity', or 'local'), and 'strength' ('light', 'medium', or 'heavy'). /no_think";
        let system = format!("{PLANNER_CONTEXT_RULE} {system}");
        let mut messages = vec![ChatMessage {
            role: "user".to_string(),
            content: if context.is_empty() {
                goal.to_string()
            } else {
                format!("{context}\n\nCurrent request: {goal}")
            },
        }];
        let text_field = serde_json::json!({ "type": "string" });
        let shape = serde_json::json!({
            "type": "object",
            "properties": {
                "reasoning": text_field,
                "subtasks": { "type": "array", "items": {
                    "type": "object",
                    "properties": { "title": text_field, "description": text_field, "agent": text_field, "strength": text_field, "why": text_field, "kind": text_field },
                    "required": ["title", "description", "agent", "strength", "kind"]
                } }
            },
            "required": ["reasoning", "subtasks"]
        });
        let mut failure = String::new();
        let mut planned = None;
        for attempt in 1..=PLAN_ATTEMPTS {
            if attempt > 1 {
                // Tell it what was wrong, so the next try is not a blind repeat.
                messages.push(ChatMessage {
                    role: "user".to_string(),
                    content: format!("Your last reply was unusable: {failure}. Reply again with a short, complete plan."),
                });
            }
            // Thinking can use up the whole reply budget and leave no plan at all, so switch it off.
            let (provider_name, text, truncated) = self
                .chat_shaped(&messages, Some(&system), 2048, Duration::from_secs(300), Some(false), Some(&shape))
                .await?;
            // A cut-off reply may be the model's thoughts, which quote "[]" from the instructions.
            if truncated {
                failure = "the planner ran out of room before finishing its plan".to_string();
                continue;
            }
            let (mut reasoning, reply) = split_reasoning(&text);
            if let Some(said) = serde_json::from_str::<Value>(&reply).ok().and_then(|v| v["reasoning"].as_str().map(String::from)) {
                reasoning = said;
            }
            match extract_json_array(&reply) {
                Ok(subtasks) if subtasks.is_empty() && asks_for_work(goal) => {
                    failure = "it had no subtasks, but the request asks for work".to_string();
                }
                Ok(subtasks) => {
                    if attempt > 1 {
                        reasoning = format!("Plan attempt {attempt} of {PLAN_ATTEMPTS} (earlier: {failure}). {reasoning}");
                    }
                    planned = Some((provider_name, reasoning, subtasks));
                    break;
                }
                Err(e) => failure = e.to_string(),
            }
        }
        let Some((provider_name, reasoning, mut subtasks)) = planned else {
            return Err(BackupPowerError::ParseError(format!("no usable plan after {PLAN_ATTEMPTS} attempts: {failure}")));
        };
        ensure_test_suite_subtask(goal, &mut subtasks);
        Ok((provider_name, reasoning, subtasks))
    }

    /// Lets the local model settle an agent's taste question. `None` means the human should answer.
    /// Returns the chosen option's index and a one-line reason.
    pub async fn choose(&self, question: &str, options: &[String], rules: &str) -> Option<(usize, String)> {
        if needs_human(question, options) {
            return None;
        }
        let system = "An AI coding agent is waiting for an answer. Decide it yourself ONLY if it is a matter of taste or \
            routine design, such as layout, colours, wording or naming, that is easy to change later. \
            Leave it to the human if it could lose or change data, costs money, touches security or accounts, \
            changes what is being built, or needs facts only the human has. \
            Reply ONLY with JSON: {\"ask_user\": true or false, \"choice\": option number, \"reason\": \"one short line\"}. /no_think";
        let list: Vec<String> = options.iter().enumerate().map(|(i, o)| format!("{}. {o}", i + 1)).collect();
        let messages = [ChatMessage {
            role: "user".to_string(),
            // Kept apart from the question, so a rule's wording cannot make it look risky.
            content: format!("{rules}Question: {question}\nOptions:\n{}", list.join("\n")),
        }];
        let (_, text, _) = self
            .chat_with_options(&messages, Some(system), 300, Duration::from_secs(600), Some(false))
            .await
            .ok()?;
        parse_choice(&text, options.len())
    }

    /// After a bug fix, asks for a pattern that would have caught it. `removed` is the code the fix took out,
    /// and the pattern must appear in it, which keeps the model from inventing rules.
    pub async fn propose_rule(&self, report: &str, removed: &str) -> Option<(String, String)> {
        let system = "A bug was just fixed. If the bug came from a specific call or construct that new code should never \
            use again, name it. Reply ONLY with JSON: {\"forbid\": \"exact short code text from the removed lines\", \
            \"text\": \"the rule in under ten plain words\"}, or {} if there is no such general rule. Most fixes have none. /no_think";
        let messages = [ChatMessage {
            role: "user".to_string(),
            content: format!(
                "Report:\n{}\n\nRemoved lines:\n{}",
                report.chars().take(2000).collect::<String>(),
                removed.chars().take(4000).collect::<String>()
            ),
        }];
        let (_, text, _) = self
            .chat_with_options(&messages, Some(system), 200, Duration::from_secs(600), Some(false))
            .await
            .ok()?;
        parse_rule(&text, removed)
    }

    pub async fn summarize_diff(
        &self,
        stat: &str,
        patch: &str,
    ) -> Result<(String, String), BackupPowerError> {
        let system = "Summarize this git diff concisely in plain text: key changes, risks, and anything needing review.";
        let truncated_patch: String = patch.chars().take(6000).collect();
        let body = format!("STAT:\n{stat}\n\nDIFF:\n{truncated_patch}");
        let messages = [ChatMessage {
            role: "user".to_string(),
            content: body,
        }];
        self.chat(&messages, Some(system), 512, Duration::from_secs(60))
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposed_rules_must_come_from_removed_code() {
        let reply = r#"{"forbid": "innerHTML =", "text": "Never assign innerHTML"}"#;
        assert!(parse_rule(reply, "el.innerHTML = note").is_some());
        assert!(parse_rule(reply, "el.textContent = note").is_none());
        assert!(parse_rule("{}", "anything").is_none());
    }

    #[test]
    fn only_harmless_choices_skip_the_human() {
        let opts = |a: &str, b: &str| vec![a.to_string(), b.to_string()];
        assert!(!needs_human("How should the buttons look?", &opts("Rounded", "Square")));
        assert!(needs_human("Old notes are in the way", &opts("Delete them", "Keep them")));
        assert!(needs_human("Plan ready", &opts("approve", "reject")));
        assert_eq!(parse_choice(r#"ok {"ask_user": false, "choice": 2, "reason": "cleaner"}"#, 2), Some((1, "cleaner".into())));
        assert_eq!(parse_choice(r#"{"ask_user": true, "choice": 1}"#, 2), None);
        assert_eq!(parse_choice(r#"{"ask_user": false, "choice": 3}"#, 2), None);
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_mock_server<F>(handler: F) -> String
    where
        F: Fn(usize, String) -> (u16, Vec<(&'static str, String)>, String) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let count = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(handler);

        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let idx = count.fetch_add(1, Ordering::SeqCst);
                let handler = Arc::clone(&handler);
                tokio::spawn(async move {
                    let mut buf = Vec::with_capacity(4096);
                    let mut tmp = [0u8; 2048];
                    let mut header_end = None;
                    let mut content_len = 0usize;

                    loop {
                        let n = socket.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if header_end.is_none() {
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                let end = pos + 4;
                                header_end = Some(end);
                                let hdrs = String::from_utf8_lossy(&buf[..end]);
                                for line in hdrs.lines() {
                                    if let Some((k, v)) = line.split_once(':') {
                                        if k.trim().eq_ignore_ascii_case("content-length") {
                                            content_len = v.trim().parse().unwrap_or(0);
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(end) = header_end {
                            if buf.len() >= end + content_len {
                                break;
                            }
                        }
                    }

                    let req = String::from_utf8_lossy(&buf).into_owned();
                    let (status, headers, body) = handler(idx, req);
                    let reason = match status {
                        200 => "OK",
                        429 => "Too Many Requests",
                        500 => "Internal Server Error",
                        _ => "Status",
                    };
                    let mut resp = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
                        body.len()
                    );
                    for (k, v) in headers {
                        resp.push_str(&format!("{k}: {v}\r\n"));
                    }
                    resp.push_str("\r\n");
                    resp.push_str(&body);
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        format!("http://{addr}/v1")
    }

    #[tokio::test]
    async fn test_failover_and_cooldown() {
        let p1_calls = Arc::new(AtomicUsize::new(0));
        let p1_calls_srv = Arc::clone(&p1_calls);
        let url1 = spawn_mock_server(move |_, _| {
            p1_calls_srv.fetch_add(1, Ordering::SeqCst);
            (
                429,
                vec![("Retry-After", "45".to_string())],
                r#"{"error":"rate limited"}"#.to_string(),
            )
        })
        .await;

        let p2_calls = Arc::new(AtomicUsize::new(0));
        let p2_calls_srv = Arc::clone(&p2_calls);
        let url2 = spawn_mock_server(move |_, _| {
            p2_calls_srv.fetch_add(1, Ordering::SeqCst);
            (
                200,
                vec![],
                r#"{"choices":[{"message":{"content":"from p2"}}]}"#.to_string(),
            )
        })
        .await;

        let p1 = Provider::new("p1", url1, "", "m1");
        let p2 = Provider::new("p2", url2, "", "m2");
        let router = BackupPowerRouter::new(Some(vec![p1, p2]));

        let msg = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
        }];
        let (who, text) = router
            .chat(&msg, None, 128, Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(who, "p2");
        assert_eq!(text, "from p2");
        assert_eq!(p1_calls.load(Ordering::SeqCst), 1);
        assert_eq!(p2_calls.load(Ordering::SeqCst), 1);

        let avail = router.available();
        assert!(avail[0].2 > 0.0, "p1 should be in cooldown");
        assert_eq!(avail[1].2, 0.0, "p2 should have no cooldown");

        // Second call must skip p1 while in cooldown.
        let (who2, _) = router
            .chat(&msg, None, 128, Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(who2, "p2");
        assert_eq!(p1_calls.load(Ordering::SeqCst), 1);
        assert_eq!(p2_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn test_decompose_fence_stripping_and_cap() {
        let payload = serde_json::json!({
            "choices": [{
                "message": {
                    "content": "```json\n[\
                        {\"title\":\"t1\",\"description\":\"d1\"},\
                        {\"title\":\"t2\",\"description\":\"d2\"},\
                        {\"title\":\"t3\",\"description\":\"d3\"},\
                        {\"title\":\"t4\",\"description\":\"d4\"},\
                        {\"title\":\"t5\",\"description\":\"d5\"},\
                        {\"title\":\"t6\",\"description\":\"d6\"}\
                    ]\n```"
                }
            }]
        })
        .to_string();

        let url = spawn_mock_server(move |_, _| (200, vec![], payload.clone())).await;
        let p = Provider::new("p", url, "", "m");
        let router = BackupPowerRouter::new(Some(vec![p]));

        let (who, _, tasks) = router.decompose("build feature", "").await.unwrap();
        assert_eq!(who, "p");
        // Four builds and a test step, plus one attacker: six is the store's cap.
        assert_eq!(tasks.len(), 6);
        assert_eq!(
            tasks[0],
            Subtask {
                title: "t1".into(),
                description: "d1".into(),
                agent: "claude".into(),
                strength: "medium".into(),
                why: String::new(),
                kind: String::new(),
            }
        );
    }

    #[test]
    fn cuts_a_repeating_reply_but_not_ordinary_code() {
        let stuck = format!("Sure.\n{}", "I will not mention it.\nI will not mention it.\n\nI will just answer.\n".repeat(20));
        let cut = cut_loop(&stuck).expect("loop");
        assert!(cut.len() < 200 && cut.starts_with("Sure.") && cut.contains("repeating itself"), "{cut}");
        assert_eq!(cut_loop("fn a() {\n    }\n}\n}\n}\n}\n"), None);
        assert_eq!(cut_loop("- add the first item to the list\n- add the second item to the list\n"), None);
    }

    #[test]
    fn strips_reasoning_that_only_has_a_closing_tag() {
        assert_eq!(strip_think_tags("hmm, the word is x\n</think>\n\nx"), "x");
    }

    #[test]
    fn test_extract_json_array_strips_think_tags() {
        let raw = "<think>let me consider [option A] and [option B]</think>\n[{\"title\":\"a\",\"description\":\"b\",\"agent\":\"gemini\",\"strength\":\"heavy\"}]";
        let tasks = extract_json_array(raw).unwrap();
        assert_eq!(tasks.len(), 1);
        assert_eq!(
            tasks[0],
            Subtask {
                title: "a".into(),
                description: "b".into(),
                agent: "antigravity".into(),
                strength: "heavy".into(),
                why: String::new(),
                kind: String::new(),
            }
        );
    }

    #[tokio::test]
    async fn test_decompose_always_appends_antigravity_test_suite() {
        let payload = serde_json::json!({
            "choices": [{
                "message": {
                    "content": "[{\"title\":\"implement game\",\"description\":\"code it\",\"agent\":\"claude\",\"strength\":\"medium\"}]"
                }
            }]
        })
        .to_string();

        let url = spawn_mock_server(move |_, _| (200, vec![], payload.clone())).await;
        let router = BackupPowerRouter::new(Some(vec![Provider::new("p", url, "", "m")]));
        let (_who, _, tasks) = router.decompose("build snake", "").await.unwrap();
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[1].agent, "antigravity");
        assert!(tasks[1].title.to_lowercase().contains("test suite"));
    }

    #[test]
    fn only_big_builds_get_extra_attackers() {
        let build = |strength: &str| Subtask {
            title: "Build it".into(),
            description: String::new(),
            agent: "claude".into(),
            strength: strength.into(),
            why: String::new(),
            kind: String::new(),
        };
        let mut small = vec![build("medium")];
        ensure_test_suite_subtask("calculator", &mut small);
        assert_eq!(small.len(), 2);
        let mut big = vec![build("heavy"), build("heavy")];
        ensure_test_suite_subtask("notes app", &mut big);
        assert_eq!(big.len(), 5);
    }

    #[test]
    fn test_ensure_test_suite_skips_pure_recon_plan() {
        let mut tasks = vec![
            Subtask {
                title: "Scout: map Roblox inventory modules".into(),
                description: "Read relevant files and summarize via post_update".into(),
                agent: "claude".into(),
                strength: "light".into(),
                why: String::new(),
                kind: String::new(),
            },
            Subtask {
                title: "Recon: check egg hatch flow".into(),
                description: "Inspect codegraph and report dependencies".into(),
                agent: "antigravity".into(),
                strength: "medium".into(),
                why: String::new(),
                kind: String::new(),
            },
        ];
        ensure_test_suite_subtask("refactor huge roblox repo", &mut tasks);
        assert_eq!(tasks.len(), 2);
    }

    #[test]
    fn test_extract_json_array_allows_empty_for_casual_chat() {
        assert!(extract_json_array("[]").unwrap().is_empty());
        assert!(extract_json_array("<think>just saying hi</think>\n[]").unwrap().is_empty());
    }
}

#[cfg(test)]
#[test]
fn build_requests_are_never_small_talk() {
    assert!(asks_for_work("make a snake game and boot it up"));
    assert!(!asks_for_work("hey what's up"));
    assert!(!asks_for_work("how do I make a release?"));
    assert_eq!(whole_goal_plan("make a snake game")[0].agent, "claude");
}

#[cfg(test)]
#[test]
fn plans_are_found_among_other_text() {
    let wrapped = r#"{"reasoning":"small","subtasks":[{"title":"Build"}]}"#;
    assert_eq!(extract_json_array(wrapped).unwrap().len(), 1);
    let chatty = r#"Reply [] for chat. Here: [{"title":"Build"}] (see [1])"#;
    assert_eq!(extract_json_array(chatty).unwrap()[0].title, "Build");
    assert!(extract_json_array("[]").unwrap().is_empty());
    assert!(extract_json_array("no plan").is_err());
}
