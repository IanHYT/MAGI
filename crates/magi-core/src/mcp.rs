use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use crate::db::Store;
use crate::CoreError;

const PROTOCOL_VERSION: &str = "2024-11-05";

pub fn tools_schema() -> Vec<Value> {
    vec![
        json!({
            "name": "create_task",
            "description": "Add a new open task. Pass parent_id to make it a subtask (depth and fan-out are capped).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string", "default": ""},
                    "parent_id": {"type": ["integer", "null"]}
                },
                "required": ["title"]
            }
        }),
        json!({
            "name": "list_tasks",
            "description": "List tasks; filter by status (open, in_progress, needs_input, blocked, done, cancelled) or parent_id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "status": {"type": ["string", "null"]},
                    "parent_id": {"type": ["integer", "null"]}
                }
            }
        }),
        json!({
            "name": "claim_task",
            "description": "Atomically claim an open task. Returns ok=false if someone else already has it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer"},
                    "agent_id": {"type": "string"}
                },
                "required": ["task_id", "agent_id"]
            }
        }),
        json!({
            "name": "post_update",
            "description": "Log progress on a task you own. stage is e.g. plan, code, test, review. Each call uses one turn.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer"},
                    "agent_id": {"type": "string"},
                    "summary": {"type": "string"},
                    "stage": {"type": ["string", "null"]}
                },
                "required": ["task_id", "agent_id", "summary"]
            }
        }),
        json!({
            "name": "request_input",
            "description": "Pause and ask the human a question or for approval. Stop working after calling this.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer"},
                    "agent_id": {"type": "string"},
                    "question": {"type": "string"},
                    "options": {
                        "type": ["array", "null"],
                        "items": {"type": "string"}
                    }
                },
                "required": ["task_id", "agent_id", "question"]
            }
        }),
        json!({
            "name": "block_task",
            "description": "Mark your task blocked (failure you cannot fix). The human decides retry, skip or abort.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer"},
                    "agent_id": {"type": "string"},
                    "reason": {"type": "string"}
                },
                "required": ["task_id", "agent_id", "reason"]
            }
        }),
        json!({
            "name": "send_message",
            "description": "Send a handoff or review request to another agent.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "from_agent": {"type": "string"},
                    "to_agent": {"type": "string"},
                    "message": {"type": "string"},
                    "task_id": {"type": ["integer", "null"]}
                },
                "required": ["from_agent", "to_agent", "message"]
            }
        }),
        json!({
            "name": "read_messages",
            "description": "Fetch (and mark read) all unread messages addressed to agent_id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent_id": {"type": "string"}
                },
                "required": ["agent_id"]
            }
        }),
        json!({
            "name": "mark_done",
            "description": "Mark your claimed task complete and flag its branch for review/merge.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer"},
                    "agent_id": {"type": "string"},
                    "branch_name": {"type": "string"},
                    "summary": {"type": "string"}
                },
                "required": ["task_id", "agent_id", "branch_name", "summary"]
            }
        }),
    ]
}

pub fn handle_request(store: &Store, req: &Value) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = match req.get("method").and_then(|v| v.as_str()) {
        Some(m) => m,
        None => {
            return id.map(|req_id| rpc_error(req_id, -32600, "Invalid Request: missing method"));
        }
    };

    if method == "notifications/initialized" || (method.starts_with("notifications/") && id.is_none()) {
        return None;
    }

    let req_id = id?;

    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "harness",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        })),
        "ping" => Some(json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {}
        })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": tools_schema()
            }
        })),
        "tools/call" => {
            let params = req.get("params").and_then(|v| v.as_object());
            let Some(params) = params else {
                return Some(rpc_error(req_id, -32602, "Invalid params: expected object"));
            };
            let Some(tool_name) = params.get("name").and_then(|v| v.as_str()) else {
                return Some(rpc_error(req_id, -32602, "Invalid params: missing tool name"));
            };
            let empty = serde_json::Map::new();
            let args = match params.get("arguments") {
                None | Some(Value::Null) => &empty,
                Some(Value::Object(map)) => map,
                Some(_) => {
                    return Some(rpc_error(
                        req_id,
                        -32602,
                        "Invalid params: arguments must be an object",
                    ));
                }
            };
            match dispatch_tool(store, tool_name, args) {
                Ok(Ok(payload)) => {
                    let text = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": text}],
                            "isError": false
                        }
                    }))
                }
                Ok(Err(err)) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": err.to_string()}],
                        "isError": true
                    }
                })),
                Err((code, msg)) => Some(rpc_error(req_id, code, &msg)),
            }
        }
        other => Some(rpc_error(
            req_id,
            -32601,
            &format!("Method not found: {other}"),
        )),
    }
}

fn dispatch_tool(
    store: &Store,
    name: &str,
    args: &serde_json::Map<String, Value>,
) -> Result<Result<Value, CoreError>, (i64, String)> {
    match name {
        "create_task" => {
            let title = req_str(args, "title")?;
            let description = opt_str(args, "description")?.unwrap_or("");
            let parent_id = opt_i64(args, "parent_id")?;
            Ok(store.create_task(title, description, parent_id))
        }
        "list_tasks" => {
            let status = opt_str(args, "status")?;
            let parent_id = opt_i64(args, "parent_id")?;
            Ok(store
                .list_tasks(status, parent_id)
                .and_then(|tasks| serde_json::to_value(tasks).map_err(CoreError::from)))
        }
        "claim_task" => {
            let task_id = req_i64(args, "task_id")?;
            let agent_id = req_str(args, "agent_id")?;
            Ok(store.claim_task(task_id, agent_id))
        }
        "post_update" => {
            let task_id = req_i64(args, "task_id")?;
            let agent_id = req_str(args, "agent_id")?;
            let summary = req_str(args, "summary")?;
            let stage = opt_str(args, "stage")?;
            Ok(store.post_update(task_id, agent_id, summary, stage))
        }
        "request_input" => {
            let task_id = req_i64(args, "task_id")?;
            let agent_id = req_str(args, "agent_id")?;
            let question = req_str(args, "question")?;
            let options = opt_str_vec(args, "options")?;
            Ok(store.request_input(task_id, agent_id, question, options))
        }
        "block_task" => {
            let task_id = req_i64(args, "task_id")?;
            let agent_id = req_str(args, "agent_id")?;
            let reason = req_str(args, "reason")?;
            Ok(store.block_task(task_id, agent_id, reason))
        }
        "send_message" => {
            let from_agent = req_str(args, "from_agent")?;
            let to_agent = req_str(args, "to_agent")?;
            let message = req_str(args, "message")?;
            let task_id = opt_i64(args, "task_id")?;
            Ok(store.send_message(from_agent, to_agent, message, task_id))
        }
        "read_messages" => {
            let agent_id = req_str(args, "agent_id")?;
            Ok(store
                .read_messages(agent_id)
                .and_then(|msgs| serde_json::to_value(msgs).map_err(CoreError::from)))
        }
        "mark_done" => {
            let task_id = req_i64(args, "task_id")?;
            let agent_id = req_str(args, "agent_id")?;
            let branch_name = req_str(args, "branch_name")?;
            let summary = req_str(args, "summary")?;
            Ok(store.mark_done(task_id, agent_id, branch_name, summary))
        }
        unknown => Err((-32602, format!("Unknown tool: {unknown}"))),
    }
}

fn req_str<'a>(
    args: &'a serde_json::Map<String, Value>,
    key: &str,
) -> Result<&'a str, (i64, String)> {
    args.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| (-32602, format!("Invalid params: '{key}' must be a string")))
}

fn opt_str<'a>(
    args: &'a serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<&'a str>, (i64, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err((-32602, format!("Invalid params: '{key}' must be a string"))),
    }
}

fn req_i64(args: &serde_json::Map<String, Value>, key: &str) -> Result<i64, (i64, String)> {
    args.get(key)
        .and_then(|v| v.as_i64())
        .ok_or_else(|| (-32602, format!("Invalid params: '{key}' must be an integer")))
}

fn opt_i64(
    args: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<i64>, (i64, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .map(Some)
            .ok_or_else(|| (-32602, format!("Invalid params: '{key}' must be an integer"))),
    }
}

fn opt_str_vec(
    args: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<Vec<String>>, (i64, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let s = item.as_str().ok_or_else(|| {
                    (-32602, format!("Invalid params: '{key}' items must be strings"))
                })?;
                out.push(s.to_string());
            }
            Ok(Some(out))
        }
        Some(_) => Err((-32602, format!("Invalid params: '{key}' must be an array"))),
    }
}

fn rpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

pub async fn serve_stdio(store: Store) -> Result<(), CoreError> {
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut reader = BufReader::new(stdin).lines();

    while let Some(line) = reader.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                let resp = rpc_error(Value::Null, -32700, &format!("Parse error: {err}"));
                let out = serde_json::to_string(&resp)? + "\n";
                stdout.write_all(out.as_bytes()).await?;
                stdout.flush().await?;
                continue;
            }
        };

        let store_cloned = store.clone();
        let resp_opt =
            tokio::task::spawn_blocking(move || handle_request(&store_cloned, &req))
                .await
                .map_err(|err| CoreError::Io(std::io::Error::new(std::io::ErrorKind::Other, err)))?;

        if let Some(resp) = resp_opt {
            let out = serde_json::to_string(&resp)? + "\n";
            stdout.write_all(out.as_bytes()).await?;
            stdout.flush().await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Limits;
    use std::collections::BTreeSet;
    use tempfile::TempDir;

    fn make_store() -> (TempDir, Store) {
        let dir = TempDir::new().expect("tempdir");
        let store = Store::open_with_limits(dir.path().join("mcp.db"), Limits::default())
            .expect("open store");
        store.init().expect("init store");
        (dir, store)
    }

    #[test]
    fn mcp_initialize_ping_and_notifications() {
        let (_dir, store) = make_store();
        let init_resp = handle_request(
            &store,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"}
            }),
        )
        .expect("initialize response");
        assert_eq!(init_resp["result"]["protocolVersion"], "2024-11-05");
        assert!(init_resp["result"]["capabilities"]["tools"].is_object());

        let notif_resp = handle_request(
            &store,
            &json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }),
        );
        assert!(notif_resp.is_none());

        let ping_resp = handle_request(
            &store,
            &json!({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        )
        .expect("ping response");
        assert_eq!(ping_resp["result"], json!({}));

        let unknown_method = handle_request(
            &store,
            &json!({"jsonrpc": "2.0", "id": 3, "method": "nope/method"}),
        )
        .expect("error response");
        assert_eq!(unknown_method["error"]["code"], -32601);
    }

    #[test]
    fn mcp_tools_list_has_exact_nine_tools_without_user_only_methods() {
        let (_dir, store) = make_store();
        let resp = handle_request(
            &store,
            &json!({"jsonrpc": "2.0", "id": 10, "method": "tools/list"}),
        )
        .expect("tools/list response");

        let tools = resp["result"]["tools"].as_array().expect("tools array");
        let names: BTreeSet<&str> = tools
            .iter()
            .map(|t| t["name"].as_str().expect("tool name"))
            .collect();
        let expected: BTreeSet<&str> = [
            "create_task",
            "list_tasks",
            "claim_task",
            "post_update",
            "request_input",
            "block_task",
            "send_message",
            "read_messages",
            "mark_done",
        ]
        .into_iter()
        .collect();
        assert_eq!(names, expected);
        assert!(!names.contains("decide"));
        assert!(!names.contains("get_power_mode"));
        assert!(!names.contains("set_power_mode"));
    }

    #[test]
    fn mcp_tools_call_end_to_end_and_rejects_decide() {
        let (_dir, store) = make_store();

        let call = |id: i64, name: &str, arguments: Value| -> Value {
            let resp = handle_request(
                &store,
                &json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": "tools/call",
                    "params": {
                        "name": name,
                        "arguments": arguments
                    }
                }),
            )
            .expect("tool response");
            assert_eq!(resp["result"]["isError"], false);
            let text = resp["result"]["content"][0]["text"]
                .as_str()
                .expect("text content");
            serde_json::from_str(text).expect("valid json payload")
        };

        let created = call(1, "create_task", json!({"title": "mcp task", "description": "desc"}));
        assert_eq!(created["ok"], true);
        let tid = created["task"]["id"].as_i64().unwrap();

        let listed = call(2, "list_tasks", json!({"status": "open"}));
        assert_eq!(listed.as_array().unwrap().len(), 1);

        let claimed = call(3, "claim_task", json!({"task_id": tid, "agent_id": "claude"}));
        assert_eq!(claimed["ok"], true);

        let updated = call(
            4,
            "post_update",
            json!({"task_id": tid, "agent_id": "claude", "summary": "coding", "stage": "code"}),
        );
        assert_eq!(updated["ok"], true);
        assert_eq!(updated["turns"], 1);

        let sent = call(
            5,
            "send_message",
            json!({"from_agent": "claude", "to_agent": "antigravity", "message": "review", "task_id": tid}),
        );
        assert_eq!(sent["ok"], true);

        let inbox = call(6, "read_messages", json!({"agent_id": "antigravity"}));
        assert_eq!(inbox.as_array().unwrap().len(), 1);

        let done = call(
            7,
            "mark_done",
            json!({"task_id": tid, "agent_id": "claude", "branch_name": "agent/claude-1", "summary": "all good"}),
        );
        assert_eq!(done["ok"], true);
        assert_eq!(done["task"]["review"], "pending");
        assert_eq!(done["next"], "you are finished; stop working");

        // decide must not be callable over MCP
        let decide_resp = handle_request(
            &store,
            &json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "decide", "arguments": {"task_id": tid, "decision": "approve"}}
            }),
        )
        .expect("decide error response");
        assert_eq!(decide_resp["error"]["code"], -32602);
    }
}
