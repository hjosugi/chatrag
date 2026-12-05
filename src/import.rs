//! Import ChatGPT and Claude data exports.
//!
//! Input can be an export zip, an unzipped folder, or a JSON file.
//! ChatGPT exports hold `conversations.json` or numbered parts such as
//! `conversations-000.json`. Claude exports hold `conversations.json`.

use crate::text::{self, MAX_CHUNK_CHARS};
use anyhow::{bail, Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::de::{DeserializeSeed, SeqAccess, Visitor};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

/// Longest attachment text kept per attachment, in characters.
const MAX_ATTACHMENT_CHARS: usize = 20_000;

pub struct Msg {
    pub role: &'static str,
    pub created_at: Option<i64>,
    pub text: String,
}

pub struct Conv {
    pub provider: &'static str,
    pub ext_id: String,
    pub title: String,
    pub created_at: Option<i64>,
    pub updated_at: Option<i64>,
    pub messages: Vec<Msg>,
}

#[derive(Default)]
pub struct Stats {
    pub files: usize,
    pub added: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub empty: usize,
    pub unknown: usize,
    pub pruned: usize,
    /// Keys of the first object that had an unknown shape. For debugging.
    pub unknown_sample: Option<String>,
    seen: HashMap<&'static str, HashSet<String>>,
}

// ---- parsing -------------------------------------------------------------

fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn time_field(v: &Value, key: &str) -> Option<i64> {
    match v.get(key)? {
        Value::Number(n) => n.as_f64().map(|f| f as i64),
        Value::String(s) => text::parse_time(s),
        _ => None,
    }
}

fn title_of(raw: Option<&str>) -> String {
    match raw.map(str::trim) {
        Some(t) if !t.is_empty() => t.to_string(),
        _ => "(untitled)".to_string(),
    }
}

/// Parse one conversation object. Detect the provider from its shape.
pub fn parse_conversation(v: &Value) -> Option<Conv> {
    if v.get("mapping").map(Value::is_object).unwrap_or(false) {
        parse_chatgpt(v)
    } else if v.get("chat_messages").map(Value::is_array).unwrap_or(false) {
        parse_claude(v)
    } else {
        None
    }
}

/// ChatGPT stores a conversation as a tree. Edits and regenerated
/// answers make branches. We follow the branch that ends at
/// `current_node`, which is the one the user saw last.
fn parse_chatgpt(v: &Value) -> Option<Conv> {
    let mapping = v.get("mapping")?.as_object()?;
    let ext_id = str_field(v, "conversation_id")
        .or_else(|| str_field(v, "id"))?
        .to_string();

    let mut cur: Option<String> = str_field(v, "current_node")
        .filter(|id| mapping.contains_key(*id))
        .map(str::to_string);
    if cur.is_none() {
        // No usable current_node. Take the newest leaf.
        cur = mapping
            .iter()
            .filter(|(_, node)| {
                node.get("children")
                    .and_then(Value::as_array)
                    .map(|c| c.is_empty())
                    .unwrap_or(true)
            })
            .max_by(|a, b| {
                let t = |n: &Value| {
                    n.pointer("/message/create_time")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0)
                };
                t(a.1).total_cmp(&t(b.1))
            })
            .map(|(id, _)| id.clone());
    }

    let mut chain: Vec<&Value> = Vec::new();
    let mut visited: HashSet<String> = HashSet::new();
    while let Some(id) = cur {
        if !visited.insert(id.clone()) {
            break; // cycle guard
        }
        let Some(node) = mapping.get(&id) else { break };
        chain.push(node);
        cur = str_field(node, "parent").map(str::to_string);
    }
    chain.reverse();

    let messages = chain
        .iter()
        .filter_map(|node| node.get("message").filter(|m| m.is_object()))
        .filter_map(chatgpt_message)
        .collect();

    Some(Conv {
        provider: "chatgpt",
        ext_id,
        title: title_of(str_field(v, "title")),
        created_at: time_field(v, "create_time"),
        updated_at: time_field(v, "update_time"),
        messages,
    })
}

fn chatgpt_message(m: &Value) -> Option<Msg> {
    let role = match m.pointer("/author/role")?.as_str()? {
        "user" => "user",
        "assistant" => "assistant",
        _ => return None, // system and tool messages
    };
    if m.pointer("/metadata/is_visually_hidden_from_conversation") == Some(&Value::Bool(true)) {
        return None;
    }
    // Assistant messages sent to a tool (for example code for the Python
    // tool) are not part of the visible conversation.
    if role == "assistant" {
        if let Some(recipient) = str_field(m, "recipient") {
            if recipient != "all" {
                return None;
            }
        }
    }
    let content = m.get("content")?;
    let ctype = str_field(content, "content_type").unwrap_or("text");
    if ctype != "text" && ctype != "multimodal_text" {
        return None; // thoughts, code, tool output, and so on
    }
    let mut pieces: Vec<&str> = Vec::new();
    if let Some(parts) = content.get("parts").and_then(Value::as_array) {
        for part in parts {
            match part {
                Value::String(s) => pieces.push(s),
                // Voice input is stored as an object with a "text" field.
                Value::Object(_) => {
                    if let Some(s) = str_field(part, "text") {
                        pieces.push(s);
                    }
                }
                _ => {}
            }
        }
    }
    // A few older exports keep the text directly on the content object.
    if pieces.iter().all(|p| p.trim().is_empty()) {
        if let Some(s) = str_field(content, "text") {
            pieces.push(s);
        }
    }
    let text = pieces.join("\n").trim().to_string();
    if text.is_empty() {
        return None;
    }
    Some(Msg {
        role,
        created_at: time_field(m, "create_time"),
        text,
    })
}

/// Claude stores a conversation as a flat list of messages.
fn parse_claude(v: &Value) -> Option<Conv> {
    let raw = v.get("chat_messages")?.as_array()?;
    let ext_id = str_field(v, "uuid")?.to_string();
    let messages = raw.iter().filter_map(claude_message).collect();
    Some(Conv {
        provider: "claude",
        ext_id,
        title: title_of(str_field(v, "name")),
        created_at: time_field(v, "created_at"),
        updated_at: time_field(v, "updated_at"),
        messages,
    })
}

fn claude_message(m: &Value) -> Option<Msg> {
    let role = match str_field(m, "sender")? {
        "human" => "user",
        "assistant" => "assistant",
        _ => return None,
    };
    // Newer exports keep the text in content blocks. We keep "text"
    // blocks and skip thinking and tool blocks.
    let mut text = String::new();
    if let Some(blocks) = m.get("content").and_then(Value::as_array) {
        for block in blocks {
            if str_field(block, "type") == Some("text") {
                if let Some(t) = str_field(block, "text") {
                    if !t.trim().is_empty() {
                        if !text.is_empty() {
                            text.push_str("\n\n");
                        }
                        text.push_str(t);
                    }
                }
            }
        }
    }
    // Older exports only have the top-level "text".
    if text.trim().is_empty() {
        if let Some(t) = str_field(m, "text") {
            text = t.to_string();
        }
    }
    // Long pastes become attachments with extracted text. Keep it, so
    // pasted logs and code can be found.
    if let Some(atts) = m.get("attachments").and_then(Value::as_array) {
        for att in atts {
            let body = str_field(att, "extracted_content").unwrap_or("").trim();
            if body.is_empty() {
                continue;
            }
            let name = str_field(att, "file_name").unwrap_or("attachment");
            text.push_str(&format!(
                "\n\n[attachment: {name}]\n{}",
                text::truncate_chars(body, MAX_ATTACHMENT_CHARS)
            ));
        }
    }
    let text = text.trim().to_string();
    if text.is_empty() {
        return None;
    }
    Some(Msg {
        role,
        created_at: time_field(m, "created_at"),
        text,
    })
}

// ---- streaming reader ----------------------------------------------------

/// Calls a function for each element of a JSON array, without loading
/// the whole array. Export files can be hundreds of megabytes.
struct EachElement<'a, F>(&'a mut F);

impl<'de, F> Visitor<'de> for EachElement<'_, F>
where
    F: FnMut(Value) -> Result<()>,
{
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("an array of conversations")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<(), A::Error> {
        while let Some(v) = seq.next_element::<Value>()? {
            (self.0)(v).map_err(|e| serde::de::Error::custom(format!("{e:#}")))?;
        }
        Ok(())
    }
}

impl<'de, F> DeserializeSeed<'de> for EachElement<'_, F>
where
    F: FnMut(Value) -> Result<()>,
{
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> std::result::Result<(), D::Error> {
        d.deserialize_seq(self)
    }
}

/// Read a JSON file that holds an array of conversations, or one
/// conversation object.
fn for_each_conversation<R: Read>(
    reader: R,
    f: &mut impl FnMut(Value) -> Result<()>,
) -> Result<()> {
    let mut r = BufReader::with_capacity(1 << 16, reader);
    // Skip a UTF-8 byte order mark and leading white space.
    let first = loop {
        let buf = r.fill_buf()?;
        if buf.is_empty() {
            return Ok(());
        }
        if buf.starts_with(&[0xEF, 0xBB, 0xBF]) {
            r.consume(3);
        } else if buf[0].is_ascii_whitespace() {
            r.consume(1);
        } else {
            break buf[0];
        }
    };
    let mut de = serde_json::Deserializer::from_reader(r);
    if first == b'[' {
        EachElement(f).deserialize(&mut de)?;
    } else {
        let v: Value = serde::Deserialize::deserialize(&mut de)?;
        f(v)?;
    }
    Ok(())
}

/// True for `conversations.json`, `conversations-000.json`, and so on.
fn is_conversation_file(path: &str) -> bool {
    let name = path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(path)
        .to_ascii_lowercase();
    name.starts_with("conversations") && name.ends_with(".json")
}

fn collect_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) -> Result<()> {
    if depth > 6 {
        return Ok(());
    }
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("cannot read directory {}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_files(&path, depth + 1, out)?;
        } else if is_conversation_file(&path.to_string_lossy()) {
            out.push(path);
        }
    }
    Ok(())
}

// ---- database writes -----------------------------------------------------

fn fingerprint(conv: &Conv) -> String {
    let mut buf = String::new();
    buf.push_str(&conv.title);
    for m in &conv.messages {
        buf.push('\u{0}');
        buf.push_str(m.role);
        buf.push('\u{0}');
        buf.push_str(&m.text);
    }
    text::hash_hex(&buf)
}

/// Remove the messages, chunks and index entries of one conversation.
fn delete_content(conn: &Connection, conv_id: i64) -> Result<()> {
    conn.execute(
        "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE conv_id = ?1)",
        [conv_id],
    )?;
    conn.execute("DELETE FROM chunks WHERE conv_id = ?1", [conv_id])?;
    conn.execute("DELETE FROM messages WHERE conv_id = ?1", [conv_id])?;
    Ok(())
}

/// Remove a conversation and everything that belongs to it.
pub fn delete_conversation(conn: &Connection, conv_id: i64) -> Result<()> {
    delete_content(conn, conv_id)?;
    conn.execute("DELETE FROM conversations WHERE id = ?1", [conv_id])?;
    Ok(())
}

fn insert_content(conn: &Connection, conv_id: i64, conv: &Conv) -> Result<()> {
    let mut ins_msg = conn.prepare_cached(
        "INSERT INTO messages (conv_id, seq, role, created_at) VALUES (?1, ?2, ?3, ?4)",
    )?;
    let mut ins_chunk = conn.prepare_cached(
        "INSERT INTO chunks (msg_id, conv_id, idx, text, hash) VALUES (?1, ?2, ?3, ?4, ?5)",
    )?;
    let mut ins_fts =
        conn.prepare_cached("INSERT INTO chunks_fts (rowid, text) VALUES (?1, ?2)")?;
    for (seq, m) in conv.messages.iter().enumerate() {
        ins_msg.execute(params![conv_id, seq as i64, m.role, m.created_at])?;
        let msg_id = conn.last_insert_rowid();
        for (idx, chunk) in text::chunk_text(&m.text, MAX_CHUNK_CHARS)
            .into_iter()
            .enumerate()
        {
            ins_chunk.execute(params![
                msg_id,
                conv_id,
                idx as i64,
                chunk,
                text::hash_hex(chunk)
            ])?;
            let chunk_id = conn.last_insert_rowid();
            ins_fts.execute(params![chunk_id, text::normalize(chunk)])?;
        }
    }
    Ok(())
}

fn upsert(conn: &Connection, conv: &Conv, stats: &mut Stats) -> Result<()> {
    stats
        .seen
        .entry(conv.provider)
        .or_default()
        .insert(conv.ext_id.clone());
    let existing: Option<(i64, String)> = conn
        .query_row(
            "SELECT id, fingerprint FROM conversations WHERE provider = ?1 AND ext_id = ?2",
            params![conv.provider, conv.ext_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;

    if conv.messages.is_empty() && existing.is_none() {
        stats.empty += 1;
        return Ok(());
    }
    let fp = fingerprint(conv);
    let title_norm = text::normalize(&conv.title);
    let count = conv.messages.len() as i64;
    match existing {
        Some((id, old)) if old == fp => {
            conn.execute(
                "UPDATE conversations SET updated_at = ?2, created_at = ?3 WHERE id = ?1",
                params![id, conv.updated_at, conv.created_at],
            )?;
            stats.unchanged += 1;
        }
        Some((id, _)) => {
            // Keep the row id, so ids from earlier searches stay valid.
            delete_content(conn, id)?;
            conn.execute(
                "UPDATE conversations SET title = ?2, title_norm = ?3, created_at = ?4,
                 updated_at = ?5, msg_count = ?6, fingerprint = ?7 WHERE id = ?1",
                params![
                    id,
                    conv.title,
                    title_norm,
                    conv.created_at,
                    conv.updated_at,
                    count,
                    fp
                ],
            )?;
            insert_content(conn, id, conv)?;
            stats.updated += 1;
        }
        None => {
            conn.execute(
                "INSERT INTO conversations
                 (provider, ext_id, title, title_norm, created_at, updated_at, msg_count, fingerprint)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    conv.provider,
                    conv.ext_id,
                    conv.title,
                    title_norm,
                    conv.created_at,
                    conv.updated_at,
                    count,
                    fp
                ],
            )?;
            insert_content(conn, conn.last_insert_rowid(), conv)?;
            stats.added += 1;
        }
    }
    Ok(())
}

fn handle_value(conn: &Connection, v: Value, stats: &mut Stats) -> Result<()> {
    match parse_conversation(&v) {
        Some(conv) => upsert(conn, &conv, stats),
        None => {
            stats.unknown += 1;
            if stats.unknown_sample.is_none() {
                let keys = v
                    .as_object()
                    .map(|o| o.keys().cloned().collect::<Vec<_>>().join(", "))
                    .unwrap_or_else(|| "not an object".to_string());
                stats.unknown_sample = Some(keys);
            }
            Ok(())
        }
    }
}

fn import_reader<R: Read>(
    conn: &Connection,
    reader: R,
    label: &str,
    stats: &mut Stats,
) -> Result<()> {
    let before = stats.added + stats.updated + stats.unchanged + stats.empty + stats.unknown;
    conn.execute_batch("BEGIN IMMEDIATE")?;
    let result = for_each_conversation(reader, &mut |v| handle_value(conn, v, stats));
    match result {
        Ok(()) => conn.execute_batch("COMMIT")?,
        Err(e) => {
            let _ = conn.execute_batch("ROLLBACK");
            return Err(e).with_context(|| format!("failed to read {label}"));
        }
    }
    stats.files += 1;
    let after = stats.added + stats.updated + stats.unchanged + stats.empty + stats.unknown;
    eprintln!("  {label}: {} conversation(s)", after - before);
    Ok(())
}

/// Delete conversations that are in the database but not in this
/// import. Only for providers that this import covered.
fn prune(conn: &Connection, stats: &mut Stats) -> Result<()> {
    let seen_by_provider = std::mem::take(&mut stats.seen);
    for (provider, seen) in &seen_by_provider {
        let mut stmt = conn.prepare("SELECT id, ext_id FROM conversations WHERE provider = ?1")?;
        let rows: Vec<(i64, String)> = stmt
            .query_map([provider], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        for (id, ext_id) in rows {
            if !seen.contains(&ext_id) {
                delete_conversation(conn, id)?;
                stats.pruned += 1;
            }
        }
    }
    Ok(())
}

/// Import all given paths. With `prune_missing`, also delete local
/// conversations that the export no longer contains.
pub fn import_paths(conn: &Connection, paths: &[PathBuf], prune_missing: bool) -> Result<Stats> {
    let mut stats = Stats::default();
    for path in paths {
        if !path.exists() {
            bail!("no such file or directory: {}", path.display());
        }
        let is_zip = path
            .extension()
            .map(|e| e.eq_ignore_ascii_case("zip"))
            .unwrap_or(false);
        if prune_missing && !(path.is_dir() || is_zip) {
            // A single JSON file may be one part of a larger export.
            // Pruning against it would delete the other parts.
            bail!(
                "--prune needs a full export (a zip or a folder), not {}",
                path.display()
            );
        }
        if path.is_dir() {
            let mut files = Vec::new();
            collect_files(path, 0, &mut files)?;
            if files.is_empty() {
                bail!("no conversations*.json under {}", path.display());
            }
            for file in files {
                let label = file.display().to_string();
                import_reader(conn, File::open(&file)?, &label, &mut stats)?;
            }
        } else if is_zip {
            let mut archive = zip::ZipArchive::new(BufReader::new(File::open(path)?))
                .with_context(|| format!("cannot read zip {}", path.display()))?;
            let mut found = false;
            for i in 0..archive.len() {
                let entry = archive.by_index(i)?;
                let name = entry.name()?.to_string();
                if entry.is_dir() || !is_conversation_file(&name) {
                    continue;
                }
                found = true;
                let label = format!("{}:{}", path.display(), name);
                import_reader(conn, entry, &label, &mut stats)?;
            }
            if !found {
                bail!("no conversations*.json in {}", path.display());
            }
        } else {
            let label = path.display().to_string();
            import_reader(conn, File::open(path)?, &label, &mut stats)?;
        }
    }

    conn.execute_batch("BEGIN IMMEDIATE")?;
    if prune_missing {
        prune(conn, &mut stats)?;
    }
    // Drop vectors that no chunk uses any more.
    conn.execute(
        "DELETE FROM embeddings WHERE hash NOT IN (SELECT hash FROM chunks)",
        [],
    )?;
    conn.execute_batch("COMMIT")?;
    // Give the query planner fresh statistics after a large import.
    conn.execute_batch("PRAGMA optimize")?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chatgpt_follows_current_branch() {
        // The user edited the first prompt. "old" is the abandoned branch.
        let v = json!({
            "conversation_id": "c1", "title": "t", "create_time": 1700000000.5, "update_time": 1700000100.0,
            "current_node": "a2",
            "mapping": {
                "root": {"id": "root", "message": null, "parent": null, "children": ["old", "u2"]},
                "old": {"id": "old", "parent": "root", "children": [],
                    "message": {"author": {"role": "user"}, "content": {"content_type": "text", "parts": ["old prompt"]}}},
                "u2": {"id": "u2", "parent": "root", "children": ["sys"],
                    "message": {"author": {"role": "user"}, "create_time": 1700000001.0,
                        "content": {"content_type": "text", "parts": ["new prompt"]}}},
                "sys": {"id": "sys", "parent": "u2", "children": ["th"],
                    "message": {"author": {"role": "system"}, "content": {"content_type": "text", "parts": ["hidden"]}}},
                "th": {"id": "th", "parent": "sys", "children": ["code"],
                    "message": {"author": {"role": "assistant"}, "content": {"content_type": "thoughts", "thoughts": []}}},
                "code": {"id": "code", "parent": "th", "children": ["a2"],
                    "message": {"author": {"role": "assistant"}, "recipient": "python",
                        "content": {"content_type": "code", "text": "print(1)"}}},
                "a2": {"id": "a2", "parent": "code", "children": [],
                    "message": {"author": {"role": "assistant"}, "recipient": "all",
                        "content": {"content_type": "multimodal_text",
                            "parts": ["answer", {"content_type": "image_asset_pointer"}, {"content_type": "audio_transcription", "text": "spoken"}]}}}
            }
        });
        let conv = parse_conversation(&v).unwrap();
        assert_eq!(conv.provider, "chatgpt");
        assert_eq!(conv.created_at, Some(1_700_000_000));
        let got: Vec<(&str, &str)> = conv
            .messages
            .iter()
            .map(|m| (m.role, m.text.as_str()))
            .collect();
        assert_eq!(
            got,
            vec![("user", "new prompt"), ("assistant", "answer\nspoken")]
        );
        assert_eq!(conv.messages[0].created_at, Some(1_700_000_001));
    }

    #[test]
    fn claude_reads_blocks_text_and_attachments() {
        let v = json!({
            "uuid": "u-1", "name": "", "created_at": "2024-02-29T03:00:00.000000Z", "updated_at": "2024-02-29T03:00:00Z",
            "chat_messages": [
                {"sender": "human", "text": "fallback only", "content": [],
                 "attachments": [{"file_name": "log.txt", "extracted_content": "stack trace here"}]},
                {"sender": "assistant", "text": "ignored when blocks exist", "created_at": "2024-02-29T03:00:05Z",
                 "content": [
                    {"type": "thinking", "thinking": "secret"},
                    {"type": "text", "text": "part one"},
                    {"type": "tool_use", "name": "search", "input": {}},
                    {"type": "text", "text": "part two"}]},
                {"sender": "assistant", "text": "", "content": [{"type": "tool_use", "name": "x", "input": {}}]}
            ]
        });
        let conv = parse_conversation(&v).unwrap();
        assert_eq!(conv.provider, "claude");
        assert_eq!(conv.title, "(untitled)");
        assert_eq!(conv.created_at, Some(1_709_175_600));
        assert_eq!(conv.messages.len(), 2);
        assert_eq!(
            conv.messages[0].text,
            "fallback only\n\n[attachment: log.txt]\nstack trace here"
        );
        assert_eq!(conv.messages[1].text, "part one\n\npart two");
        assert_eq!(conv.messages[1].created_at, Some(1_709_175_605));
    }

    #[test]
    fn chatgpt_reads_a_legacy_text_field() {
        let m = json!({
            "author": {"role": "user"},
            "content": {"content_type": "text", "text": "legacy text"}
        });
        assert_eq!(chatgpt_message(&m).unwrap().text, "legacy text");
    }

    #[test]
    fn unknown_shape_is_rejected() {
        assert!(parse_conversation(&json!({"foo": 1})).is_none());
    }

    #[test]
    fn file_name_filter() {
        assert!(is_conversation_file("conversations.json"));
        assert!(is_conversation_file(
            "personal/conversations/conversations-007.json"
        ));
        assert!(is_conversation_file("C:\\x\\Conversations-000.JSON"));
        assert!(!is_conversation_file("user.json"));
        assert!(!is_conversation_file("shared_conversations.json"));
    }
}
