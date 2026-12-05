//! Database location and schema.

use anyhow::{bail, Context, Result};
use rusqlite::Connection;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// File name of the SQLite database inside the home directory.
pub const DB_FILE: &str = "chatrag.db";

/// Bump this when the schema changes in a way that needs a migration.
const SCHEMA_VERSION: i64 = 1;

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS conversations (
    id          INTEGER PRIMARY KEY,
    provider    TEXT NOT NULL,          -- 'chatgpt' or 'claude'
    ext_id      TEXT NOT NULL,          -- id used by the provider
    title       TEXT NOT NULL,
    title_norm  TEXT NOT NULL,          -- normalized title, for matching
    created_at  INTEGER,                -- unix seconds
    updated_at  INTEGER,                -- unix seconds
    msg_count   INTEGER NOT NULL,
    fingerprint TEXT NOT NULL,          -- hash of the content, to skip unchanged chats
    UNIQUE (provider, ext_id)
);

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY,
    conv_id    INTEGER NOT NULL,
    seq        INTEGER NOT NULL,        -- position in the conversation, from 0
    role       TEXT NOT NULL,           -- 'user' or 'assistant'
    created_at INTEGER
);
CREATE INDEX IF NOT EXISTS messages_conv ON messages (conv_id, seq);

-- A message is split into chunks. The chunks of one message, joined in
-- order of idx, give back the exact message text.
CREATE TABLE IF NOT EXISTS chunks (
    id      INTEGER PRIMARY KEY,
    msg_id  INTEGER NOT NULL,
    conv_id INTEGER NOT NULL,
    idx     INTEGER NOT NULL,
    text    TEXT NOT NULL,
    hash    TEXT NOT NULL               -- hash of the text. Key for embeddings.
);
CREATE INDEX IF NOT EXISTS chunks_msg  ON chunks (msg_id, idx);
CREATE INDEX IF NOT EXISTS chunks_conv ON chunks (conv_id);
CREATE INDEX IF NOT EXISTS chunks_hash ON chunks (hash);

-- Full-text index. The trigram tokenizer gives substring match, so it
-- works for Japanese without a word splitter. The table holds only the
-- index. The text itself lives in "chunks".
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5 (
    text,
    content = '',
    contentless_delete = 1,
    tokenize = 'trigram'
);

-- One vector per distinct chunk text and model.
-- This is a plain rowid table on purpose. A WITHOUT ROWID table would
-- push each 1.5 KB vector to overflow pages and triple the file size.
CREATE TABLE IF NOT EXISTS embeddings (
    id    INTEGER PRIMARY KEY,
    hash  TEXT NOT NULL,
    model TEXT NOT NULL,
    dim   INTEGER NOT NULL,
    vec   BLOB NOT NULL,                -- little-endian f32, L2-normalized
    UNIQUE (hash, model)
);
"#;

/// Default home directory. It holds the database and the model cache.
pub fn default_home() -> PathBuf {
    let var = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if cfg!(windows) {
        if let Some(p) = var("LOCALAPPDATA") {
            return p.join("chatrag");
        }
    } else if cfg!(target_os = "macos") {
        if let Some(p) = var("HOME") {
            return p
                .join("Library")
                .join("Application Support")
                .join("chatrag");
        }
    } else {
        if let Some(p) = var("XDG_DATA_HOME") {
            return p.join("chatrag");
        }
        if let Some(p) = var("HOME") {
            return p.join(".local").join("share").join("chatrag");
        }
    }
    PathBuf::from(".chatrag")
}

/// Directory for downloaded embedding models.
pub fn model_dir(home: &Path) -> PathBuf {
    home.join("models")
}

/// Open the database. Create the directory and the schema when missing.
pub fn open(home: &Path) -> Result<Connection> {
    std::fs::create_dir_all(home)
        .with_context(|| format!("cannot create directory {}", home.display()))?;
    let path = home.join(DB_FILE);
    let conn = Connection::open(&path)
        .with_context(|| format!("cannot open database {}", path.display()))?;
    conn.busy_timeout(Duration::from_secs(15))?;
    // WAL lets the MCP server read while an import writes.
    conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;")?;
    let version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if version > SCHEMA_VERSION {
        bail!(
            "{} was created by a newer chatrag (schema {version}, this build supports {SCHEMA_VERSION})",
            path.display()
        );
    }
    conn.execute_batch(SCHEMA).context("cannot create schema")?;
    if version < SCHEMA_VERSION {
        conn.execute_batch(&format!("PRAGMA user_version = {SCHEMA_VERSION}"))?;
    }
    Ok(conn)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_home(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("chatrag-db-test-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn stamps_the_schema_version() {
        let home = temp_home("stamp");
        let conn = open(&home).unwrap();
        let version: i64 = conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        drop(conn);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn refuses_a_database_from_a_newer_build() {
        let home = temp_home("newer");
        let path = home.join(DB_FILE);
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("PRAGMA user_version = 99").unwrap();
        drop(conn);

        let err = open(&home).unwrap_err().to_string();
        assert!(err.contains("newer chatrag"), "{err}");
        let _ = std::fs::remove_dir_all(&home);
    }
}
