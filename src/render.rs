//! Plain-text rendering of results. Used by the CLI and the MCP server.

use crate::search::{conversation_url, ChatView, ConvInfo, SearchOutput};
use crate::text::fmt_date;
use std::fmt::Write;

fn date_or_dash(ts: Option<i64>) -> String {
    ts.map(fmt_date).unwrap_or_else(|| "-".to_string())
}

/// Public date formatting for export summaries.
pub fn date(ts: Option<i64>) -> String {
    date_or_dash(ts)
}

/// Make a title safe to use as a file name. Keeps letters, digits,
/// kana and kanji; folds everything else into single dashes.
pub fn slug(title: &str) -> String {
    let mut out = String::new();
    let mut pending_dash = false;
    let mut chars = 0usize;
    for c in title.chars() {
        if chars >= 60 {
            break;
        }
        if c.is_alphanumeric() || c == '_' {
            if pending_dash && !out.is_empty() {
                out.push('-');
            }
            pending_dash = false;
            out.push(c);
            chars += 1;
        } else {
            pending_dash = true;
        }
    }
    let out = out.trim_matches('-');
    if out.is_empty() {
        "untitled".to_string()
    } else {
        out.to_string()
    }
}

pub fn hits(query: &str, out: &SearchOutput) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "{} result(s) for \"{}\" (mode: {})",
        out.hits.len(),
        query,
        out.mode.name()
    );
    for note in &out.notes {
        let _ = writeln!(s, "note: {note}");
    }
    for (i, h) in out.hits.iter().enumerate() {
        let mut why = Vec::new();
        if let Some(r) = h.keyword_rank {
            why.push(format!("keyword #{r}"));
        }
        if let Some(r) = h.semantic_rank {
            why.push(format!(
                "semantic #{r} (similarity {:.2})",
                h.similarity.unwrap_or(0.0)
            ));
        }
        if h.title_match {
            why.push("title".to_string());
        }
        let _ = writeln!(s);
        let _ = writeln!(
            s,
            "{}. [{}] {} \"{}\"",
            i + 1,
            h.provider,
            date_or_dash(h.time),
            h.title
        );
        let _ = writeln!(
            s,
            "   conversation_id: {} | message: {} ({}) | match: {}",
            h.conv_id,
            h.seq,
            h.role,
            why.join(", ")
        );
        let _ = writeln!(s, "   url: {}", conversation_url(&h.provider, &h.ext_id));
        for line in h.snippet.lines().filter(|l| !l.trim().is_empty()) {
            let _ = writeln!(s, "   > {line}");
        }
    }
    s
}

pub fn chat(view: &ChatView) -> String {
    let info = &view.info;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "\"{}\" [{}] {} | {} messages | conversation_id: {}",
        info.title,
        info.provider,
        date_or_dash(info.updated_at.or(info.created_at)),
        info.msg_count,
        info.id
    );
    let _ = writeln!(s, "url: {}", conversation_url(&info.provider, &info.ext_id));
    for m in &view.messages {
        let when = m
            .time
            .map(|t| format!(" ({})", fmt_date(t)))
            .unwrap_or_default();
        let _ = writeln!(s, "\n[{}] {}{}:", m.seq, m.role, when);
        let _ = writeln!(s, "{}", m.text);
    }
    if view.messages.is_empty() {
        let _ = writeln!(s, "\n(no messages in this range)");
    }
    if let Some(next) = view.next_seq {
        let _ = writeln!(s, "\nMore messages follow. Continue from message {next}.");
    }
    s
}

/// One conversation as a Markdown document with YAML front matter.
pub fn markdown(view: &ChatView) -> String {
    let info = &view.info;
    let mut s = String::new();
    let _ = writeln!(s, "---");
    let _ = writeln!(
        s,
        "title: {}",
        serde_json::to_string(&info.title).unwrap_or_default()
    );
    let _ = writeln!(s, "provider: {}", info.provider);
    let _ = writeln!(s, "conversation_id: {}", info.id);
    let _ = writeln!(
        s,
        "provider_id: {}",
        serde_json::to_string(&info.ext_id).unwrap_or_default()
    );
    let _ = writeln!(s, "created: {}", date_or_dash(info.created_at));
    let _ = writeln!(s, "updated: {}", date_or_dash(info.updated_at));
    let _ = writeln!(s, "url: {}", conversation_url(&info.provider, &info.ext_id));
    let _ = writeln!(s, "messages: {}", info.msg_count);
    let _ = writeln!(s, "---\n");
    for m in &view.messages {
        let _ = writeln!(s, "## {} · {}\n", m.role, date_or_dash(m.time));
        let _ = writeln!(s, "{}\n", m.text);
    }
    s
}

/// One conversation as a JSON object for JSON Lines output.
pub fn conversation_json(view: &ChatView) -> serde_json::Value {
    let info = &view.info;
    let messages: Vec<serde_json::Value> = view
        .messages
        .iter()
        .map(|m| {
            serde_json::json!({
                "seq": m.seq,
                "role": m.role,
                "date": m.time.map(fmt_date),
                "text": m.text,
            })
        })
        .collect();
    serde_json::json!({
        "conversation_id": info.id,
        "provider": info.provider,
        "provider_id": info.ext_id,
        "title": info.title,
        "created": info.created_at.map(fmt_date),
        "updated": info.updated_at.map(fmt_date),
        "url": conversation_url(&info.provider, &info.ext_id),
        "messages": messages,
    })
}

pub fn list(rows: &[ConvInfo]) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "{} conversations (newest first)", rows.len());
    let _ = writeln!(s, "conversation_id | updated | provider | messages | title");
    for c in rows {
        let _ = writeln!(
            s,
            "{} | {} | {} | {} | {}",
            c.id,
            date_or_dash(c.updated_at.or(c.created_at)),
            c.provider,
            c.msg_count,
            c.title
        );
    }
    s
}
