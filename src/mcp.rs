//! MCP server over stdio.
//!
//! Messages are JSON-RPC 2.0, one per line. The server supports both
//! protocol eras of MCP:
//!
//! - Modern (2026-07-28 and later). Stateless. Every request carries
//!   the protocol version in `params._meta`. No handshake.
//! - Legacy (2025-11-25 and earlier). The client sends `initialize`
//!   first. Later requests carry no version.
//!
//! The server picks the era per request, as the specification says for
//! a dual-era server. Only tools are offered. All tools are read-only.

use crate::render;
use crate::search::{Engine, Filters, Mode};
use crate::text;
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Map, Value};
use std::io::{BufRead, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};

const MODERN_VERSIONS: &[&str] = &["2026-07-28"];
/// Newest first. The first entry is offered to unknown legacy clients.
const LEGACY_VERSIONS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
const META_CLIENT_CAPS: &str = "io.modelcontextprotocol/clientCapabilities";
const META_SERVER_INFO: &str = "io.modelcontextprotocol/serverInfo";

// JSON-RPC and MCP error codes.
const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const INTERNAL_ERROR: i64 = -32603;
const UNSUPPORTED_PROTOCOL_VERSION: i64 = -32022;

const INSTRUCTIONS: &str = "Search the user's exported ChatGPT and Claude conversations. \
The data is a local copy on this computer, made from data exports. \
Chats newer than the last import are missing. \
Start with search_chats. Then call read_chat to read the messages around a hit.";

fn server_info() -> Value {
    json!({ "name": "chatrag", "version": env!("CARGO_PKG_VERSION") })
}

fn tools() -> Value {
    let provider = json!({
        "type": "string",
        "enum": ["chatgpt", "claude"],
        "description": "Only search one provider."
    });
    let role = json!({
        "type": "string",
        "enum": ["user", "assistant"],
        "description": "Only messages written by the user, or only replies."
    });
    let after = json!({
        "type": "string",
        "description": "Only content on or after this date. Format: YYYY-MM-DD."
    });
    let before = json!({
        "type": "string",
        "description": "Only content before this date. Format: YYYY-MM-DD."
    });
    json!([
        {
            "name": "search_chats",
            "title": "Search past chats",
            "description": "Search the user's exported ChatGPT and Claude conversations. \
    Combines keyword match and semantic match. \
    For keyword match, pass a few distinctive words separated by spaces. \
    Japanese works: any exact substring matches. \
    A full question also works when semantic search is available. \
    Semantic hits are the nearest texts. They can be unrelated when nothing relevant exists, so judge by the snippet. \
    Returns ranked snippets with a conversation_id and a message number.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Words or a question to search for." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 30, "description": "Number of results. Default 8." },
                    "mode": {
                        "type": "string",
                        "enum": ["hybrid", "keyword", "semantic"],
                        "description": "Default hybrid. Use keyword for exact words such as names or error codes."
                    },
                    "provider": provider,
                    "role": role,
                    "after": after,
                    "before": before
                },
                "required": ["query"]
            },
            "annotations": { "readOnlyHint": true, "openWorldHint": false }
        },
        {
            "name": "read_chat",
            "title": "Read a past chat",
            "description": "Read messages of one conversation. \
    Use the conversation_id and message number from search_chats. \
    To see the context of a hit, start one or two messages before it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "conversation_id": {
                        "type": "integer",
                        "description": "The conversation_id from search_chats or list_chats."
                    },
                    "from_message": { "type": "integer", "minimum": 0, "description": "First message number to read. Default 0." },
                    "max_messages": { "type": "integer", "minimum": 1, "maximum": 100, "description": "Default 12." },
                    "max_chars": { "type": "integer", "minimum": 500, "maximum": 60000, "description": "Rough size limit of the reply. Default 12000." }
                },
                "required": ["conversation_id"]
            },
            "annotations": { "readOnlyHint": true, "openWorldHint": false }
        },
        {
            "name": "list_chats",
            "title": "List past chats",
            "description": "List conversations, newest first. \
    Use it for questions about a time range, or to find a chat by its title.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "description": "Default 20." },
                    "title_contains": { "type": "string", "description": "Words that the title must contain." },
                    "provider": provider,
                    "after": after,
                    "before": before
                }
            },
            "annotations": { "readOnlyHint": true, "openWorldHint": false }
        }
    ])
}

// ---- argument helpers ----------------------------------------------------

fn arg_str<'a>(args: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// Read an integer. Accept a JSON number or a numeric string.
fn arg_int(args: &Map<String, Value>, key: &str) -> Result<Option<i64>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_f64().map(|f| f as i64))
            .map(Some)
            .ok_or_else(|| anyhow!("{key} must be an integer")),
        Some(Value::String(s)) => s
            .trim()
            .parse::<i64>()
            .map(Some)
            .map_err(|_| anyhow!("{key} must be an integer")),
        Some(_) => bail!("{key} must be an integer"),
    }
}

fn arg_date(args: &Map<String, Value>, key: &str) -> Result<Option<i64>> {
    match arg_str(args, key) {
        None => Ok(None),
        Some(s) => text::parse_time(s)
            .map(Some)
            .ok_or_else(|| anyhow!("{key} must be a date like 2026-01-31")),
    }
}

fn arg_filters(args: &Map<String, Value>) -> Result<Filters> {
    let provider = match arg_str(args, "provider") {
        None => None,
        Some(p @ ("chatgpt" | "claude")) => Some(p.to_string()),
        Some(other) => bail!("provider must be chatgpt or claude, not {other}"),
    };
    let role = match arg_str(args, "role") {
        None => None,
        Some(r @ ("user" | "assistant")) => Some(r.to_string()),
        Some(other) => bail!("role must be user or assistant, not {other}"),
    };
    Ok(Filters {
        provider,
        role,
        after: arg_date(args, "after")?,
        before: arg_date(args, "before")?,
    })
}

// ---- server --------------------------------------------------------------

struct Server {
    engine: Engine,
    /// True after a legacy `initialize` request.
    legacy_session: bool,
}

fn error_reply(id: Value, code: i64, message: &str, data: Option<Value>) -> Value {
    let mut error = json!({ "code": code, "message": message });
    if let Some(d) = data {
        error["data"] = d;
    }
    json!({ "jsonrpc": "2.0", "id": id, "error": error })
}

fn result_reply(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

/// Add the fields that every modern result must carry.
fn modern(mut result: Value) -> Value {
    result["resultType"] = json!("complete");
    result["_meta"] = json!({ META_SERVER_INFO: server_info() });
    result
}

/// Add the cache hints that modern list results must carry.
fn cacheable(mut result: Value) -> Value {
    result["ttlMs"] = json!(300_000);
    // The archive is per-user data, even when the server is local.
    result["cacheScope"] = json!("private");
    result
}

impl Server {
    /// Handle one message. Returns the reply, or None for notifications.
    fn handle(&mut self, msg: &Value) -> Option<Value> {
        let Some(obj) = msg.as_object() else {
            return Some(error_reply(
                Value::Null,
                INVALID_REQUEST,
                "Invalid Request",
                None,
            ));
        };
        let id = obj.get("id").filter(|v| !v.is_null()).cloned();
        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            // A response from the client, or garbage. This server never
            // sends requests, so there is nothing to match.
            return match id {
                Some(_) if obj.contains_key("result") || obj.contains_key("error") => None,
                other => Some(error_reply(
                    other.unwrap_or(Value::Null),
                    INVALID_REQUEST,
                    "Invalid Request",
                    None,
                )),
            };
        };
        // Notifications have no id and get no reply.
        let id = id?;
        let empty = Map::new();
        let params = obj
            .get("params")
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        let meta = params.get("_meta").and_then(Value::as_object);

        if let Some(requested) = meta.and_then(|m| m.get(META_VERSION)) {
            // Modern era: the request names its protocol version.
            let requested = requested.as_str().unwrap_or("");
            if !MODERN_VERSIONS.contains(&requested) {
                let supported: Vec<&str> = MODERN_VERSIONS
                    .iter()
                    .chain(LEGACY_VERSIONS)
                    .copied()
                    .collect();
                return Some(error_reply(
                    id,
                    UNSUPPORTED_PROTOCOL_VERSION,
                    "Unsupported protocol version",
                    Some(json!({ "supported": supported, "requested": requested })),
                ));
            }
            if !meta
                .map(|m| m.contains_key(META_CLIENT_CAPS))
                .unwrap_or(false)
            {
                return Some(error_reply(
                    id,
                    INVALID_PARAMS,
                    &format!("Invalid params: _meta is missing {META_CLIENT_CAPS}"),
                    None,
                ));
            }
            return Some(match method {
                "server/discover" => result_reply(
                    id,
                    cacheable(modern(json!({
                        "supportedVersions": MODERN_VERSIONS,
                        "capabilities": { "tools": {} },
                        "instructions": INSTRUCTIONS,
                    }))),
                ),
                "tools/list" => result_reply(id, cacheable(modern(json!({ "tools": tools() })))),
                "tools/call" => match self.call_tool(params) {
                    Ok(result) => result_reply(id, modern(result)),
                    Err(message) => error_reply(id, INVALID_PARAMS, &message, None),
                },
                other => error_reply(
                    id,
                    METHOD_NOT_FOUND,
                    &format!("Method not found: {other}"),
                    None,
                ),
            });
        }

        // Legacy era: handshake first, then plain requests.
        Some(match method {
            "initialize" => {
                let requested = params.get("protocolVersion").and_then(Value::as_str).unwrap_or("");
                let version = if LEGACY_VERSIONS.contains(&requested) { requested } else { LEGACY_VERSIONS[0] };
                self.legacy_session = true;
                result_reply(
                    id,
                    json!({
                        "protocolVersion": version,
                        "capabilities": { "tools": {} },
                        "serverInfo": server_info(),
                        "instructions": INSTRUCTIONS,
                    }),
                )
            }
            "ping" => result_reply(id, json!({})),
            "tools/list" if self.legacy_session => result_reply(id, json!({ "tools": tools() })),
            "tools/call" if self.legacy_session => match self.call_tool(params) {
                Ok(result) => result_reply(id, result),
                Err(message) => error_reply(id, INVALID_PARAMS, &message, None),
            },
            "tools/list" | "tools/call" | "server/discover" => error_reply(
                id,
                INVALID_PARAMS,
                &format!("Invalid params: _meta is missing {META_VERSION}. Legacy clients must send initialize first."),
                None,
            ),
            other => error_reply(id, METHOD_NOT_FOUND, &format!("Method not found: {other}"), None),
        })
    }

    /// Run a tool. A protocol problem (unknown tool) is an Err. A tool
    /// failure is an Ok result with `isError`, so the model can react.
    fn call_tool(&mut self, params: &Map<String, Value>) -> std::result::Result<Value, String> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| "Invalid params: missing tool name".to_string())?;
        let empty = Map::new();
        let args = match params.get("arguments") {
            None | Some(Value::Null) => &empty,
            Some(Value::Object(o)) => o,
            Some(_) => return Err("Invalid params: arguments must be an object".to_string()),
        };
        let outcome = match name {
            "search_chats" => self.tool_search(args),
            "read_chat" => self.tool_read(args),
            "list_chats" => self.tool_list(args),
            other => return Err(format!("Unknown tool: {other}")),
        };
        Ok(match outcome {
            Ok(text) => json!({ "content": [{ "type": "text", "text": text }], "isError": false }),
            Err(e) => {
                json!({ "content": [{ "type": "text", "text": format!("Error: {e:#}") }], "isError": true })
            }
        })
    }

    fn tool_search(&mut self, args: &Map<String, Value>) -> Result<String> {
        let query = arg_str(args, "query").ok_or_else(|| anyhow!("query is required"))?;
        let limit = arg_int(args, "limit")?.unwrap_or(8).clamp(1, 30) as usize;
        let mode = match arg_str(args, "mode") {
            None => Mode::Hybrid,
            Some(m) => {
                Mode::parse(m).ok_or_else(|| anyhow!("mode must be hybrid, keyword or semantic"))?
            }
        };
        let filters = arg_filters(args)?;
        let out = self.engine.search(query, limit, mode, &filters, 500)?;
        let mut text = render::hits(query, &out);
        if !out.hits.is_empty() {
            text.push_str("\nCall read_chat with conversation_id and from_message to read the context of a hit.\n");
        }
        Ok(text)
    }

    fn tool_read(&mut self, args: &Map<String, Value>) -> Result<String> {
        let reference = match args.get("conversation_id") {
            Some(Value::String(s)) if !s.trim().is_empty() => s.trim().to_string(),
            Some(Value::Number(n)) => n.to_string(),
            _ => bail!("conversation_id is required"),
        };
        let from = arg_int(args, "from_message")?.unwrap_or(0).max(0);
        let max_messages = arg_int(args, "max_messages")?.unwrap_or(12).clamp(1, 100) as usize;
        let max_chars = arg_int(args, "max_chars")?
            .unwrap_or(12_000)
            .clamp(500, 60_000) as usize;
        match self
            .engine
            .read_chat(&reference, from, max_messages, max_chars)?
        {
            Some(view) => Ok(render::chat(&view)),
            None => bail!(
                "no conversation with id {reference}. Use an id from search_chats or list_chats"
            ),
        }
    }

    fn tool_list(&mut self, args: &Map<String, Value>) -> Result<String> {
        let limit = arg_int(args, "limit")?.unwrap_or(20).clamp(1, 100) as usize;
        let filters = arg_filters(args)?;
        let rows = self
            .engine
            .list_chats(&filters, arg_str(args, "title_contains"), limit)?;
        Ok(render::list(&rows))
    }
}

/// Serve until stdin closes.
pub fn serve(engine: Engine) -> Result<()> {
    let mut server = Server {
        engine,
        legacy_session: false,
    };
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(line) {
            Err(e) => Some(error_reply(
                Value::Null,
                PARSE_ERROR,
                &format!("Parse error: {e}"),
                None,
            )),
            Ok(msg) => {
                // A bug in one request must not take the server down.
                match catch_unwind(AssertUnwindSafe(|| server.handle(&msg))) {
                    Ok(reply) => reply,
                    Err(_) => msg
                        .get("id")
                        .filter(|v| !v.is_null())
                        .cloned()
                        .map(|id| error_reply(id, INTERNAL_ERROR, "Internal error", None)),
                }
            }
        };
        if let Some(reply) = reply {
            // stdout carries protocol messages only. One message per line.
            let mut out = stdout.lock();
            serde_json::to_writer(&mut out, &reply)?;
            out.write_all(b"\n")?;
            out.flush()?;
        }
    }
    Ok(())
}
