//! chatrag: local search over ChatGPT and Claude exports.

mod db;
mod embed;
mod import;
mod mcp;
mod render;
mod search;
mod text;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use rusqlite::params;
use search::{Engine, Filters, Mode};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "chatrag",
    version,
    about = "Local hybrid search over ChatGPT and Claude exports"
)]
struct Cli {
    /// Directory for the database and the model cache.
    #[arg(long, global = true, env = "CHATRAG_HOME")]
    home: Option<PathBuf>,

    /// Embedding model. A model name from the fastembed crate.
    #[arg(long, global = true, env = "CHATRAG_MODEL", default_value = embed::DEFAULT_MODEL)]
    model: String,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Import export zips, unzipped export folders, or conversations JSON files.
    Import {
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        /// Delete local chats that are missing from the export.
        #[arg(long)]
        prune: bool,
    },
    /// Compute embeddings for new text. Safe to stop and run again.
    Embed {
        /// Texts per model call.
        #[arg(long, default_value_t = 16)]
        batch: usize,
        /// Stop after this many chunks.
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Search the chats.
    Search {
        #[arg(required = true)]
        query: Vec<String>,
        #[arg(short = 'n', long, default_value_t = 10)]
        limit: usize,
        /// hybrid, keyword or semantic.
        #[arg(long, default_value = "hybrid")]
        mode: String,
        /// chatgpt or claude.
        #[arg(long)]
        provider: Option<String>,
        /// Only messages with this role: user or assistant.
        #[arg(long)]
        role: Option<String>,
        /// Only content on or after this date (YYYY-MM-DD).
        #[arg(long)]
        after: Option<String>,
        /// Only content before this date (YYYY-MM-DD).
        #[arg(long)]
        before: Option<String>,
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Write a readable archive of the chats (Markdown or JSON Lines).
    Export {
        /// markdown or jsonl.
        #[arg(long, default_value = "markdown")]
        format: String,
        /// Output directory. Default: ./chatrag-export
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// chatgpt or claude.
        #[arg(long)]
        provider: Option<String>,
        /// Only conversations updated on or after this date (YYYY-MM-DD).
        #[arg(long)]
        after: Option<String>,
        /// Only conversations updated before this date (YYYY-MM-DD).
        #[arg(long)]
        before: Option<String>,
        /// Words that the title must contain.
        #[arg(long)]
        title: Option<String>,
        /// Maximum number of conversations.
        #[arg(short = 'n', long)]
        limit: Option<usize>,
    },
    /// Delete local copies of chats. The provider still has its own copy.
    Forget {
        /// chatgpt or claude.
        #[arg(long)]
        provider: Option<String>,
        /// Only conversations updated on or after this date (YYYY-MM-DD).
        #[arg(long)]
        after: Option<String>,
        /// Only conversations updated before this date (YYYY-MM-DD).
        #[arg(long)]
        before: Option<String>,
        /// Words that the title must contain.
        #[arg(long)]
        title: Option<String>,
        /// Delete every conversation.
        #[arg(long)]
        all: bool,
        /// Do it. Without this flag, only print what would be deleted.
        #[arg(short = 'y', long)]
        yes: bool,
    },
    /// Print one conversation.
    Show {
        /// Local conversation id, or the provider's id.
        conversation: String,
        /// First message number.
        #[arg(long, default_value_t = 0)]
        from: i64,
        /// Number of messages.
        #[arg(long, default_value_t = 50)]
        max: usize,
    },
    /// List conversations, newest first.
    List {
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: usize,
        /// chatgpt or claude.
        #[arg(long)]
        provider: Option<String>,
        /// Only conversations updated on or after this date (YYYY-MM-DD).
        #[arg(long)]
        after: Option<String>,
        /// Only conversations updated before this date (YYYY-MM-DD).
        #[arg(long)]
        before: Option<String>,
        /// Words that the title must contain.
        #[arg(long)]
        title: Option<String>,
    },
    /// Show what is in the database.
    Stats,
    /// Check the database and the model cache.
    Doctor,
    /// Run the MCP server on stdin and stdout.
    Mcp,
}

fn parse_date(label: &str, value: &Option<String>) -> Result<Option<i64>> {
    match value {
        None => Ok(None),
        Some(s) => text::parse_time(s)
            .map(Some)
            .with_context(|| format!("--{label} must be a date like 2026-01-31")),
    }
}

fn filters(
    provider: &Option<String>,
    role: &Option<String>,
    after: &Option<String>,
    before: &Option<String>,
) -> Result<Filters> {
    if let Some(p) = provider {
        if p != "chatgpt" && p != "claude" {
            bail!("--provider must be chatgpt or claude");
        }
    }
    if let Some(r) = role {
        if r != "user" && r != "assistant" {
            bail!("--role must be user or assistant");
        }
    }
    Ok(Filters {
        provider: provider.clone(),
        role: role.clone(),
        after: parse_date("after", after)?,
        before: parse_date("before", before)?,
    })
}

fn cmd_import(home: &Path, paths: &[PathBuf], prune: bool) -> Result<()> {
    let conn = db::open(home)?;
    let started = Instant::now();
    let stats = import::import_paths(&conn, paths, prune)?;
    println!(
        "imported {} files in {:.1}s: {} new, {} updated, {} unchanged, {} empty, {} pruned",
        stats.files,
        started.elapsed().as_secs_f64(),
        stats.added,
        stats.updated,
        stats.unchanged,
        stats.empty,
        stats.pruned
    );
    if stats.unknown > 0 {
        println!(
            "skipped {} objects with an unknown shape. Keys of the first one: {}",
            stats.unknown,
            stats.unknown_sample.as_deref().unwrap_or("?")
        );
    }
    if stats.added + stats.updated > 0 {
        println!("run `chatrag embed` to update semantic search");
    }
    Ok(())
}

fn cmd_embed(home: &Path, model: &str, batch: usize, limit: Option<usize>) -> Result<()> {
    const PENDING: &str = "length(c.text) >= ?1 AND NOT EXISTS
        (SELECT 1 FROM embeddings e WHERE e.hash = c.hash AND e.model = ?2)";
    let conn = db::open(home)?;
    let min_chars = embed::MIN_EMBED_CHARS as i64;
    let pending: i64 = conn.query_row(
        &format!("SELECT COUNT(DISTINCT c.hash) FROM chunks c WHERE {PENDING}"),
        params![min_chars, model],
        |r| r.get(0),
    )?;
    if pending == 0 {
        println!("nothing to embed");
        return Ok(());
    }
    let goal = limit
        .map(|l| l.min(pending as usize))
        .unwrap_or(pending as usize);
    if goal == 0 {
        println!("nothing to embed");
        return Ok(());
    }
    eprintln!("{pending} chunks to embed. Loading model {model} (the first run downloads it)...");
    let mut embedder = embed::Embedder::new(model, &db::model_dir(home), true)?;

    let started = Instant::now();
    let mut done = 0usize;
    let mut last_id = 0i64;
    let select = format!(
        "SELECT c.id, c.hash, c.text FROM chunks c WHERE c.id > ?3 AND {PENDING} ORDER BY c.id LIMIT 256"
    );
    while done < goal {
        let rows: Vec<(i64, String, String)> = conn
            .prepare_cached(&select)?
            .query_map(params![min_chars, model, last_id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })?
            .collect::<rusqlite::Result<_>>()?;
        let Some(last) = rows.last() else { break };
        last_id = last.0;

        // The same text can occur in many chunks. Embed it once.
        let mut seen = HashSet::new();
        let mut work: Vec<(String, String)> = rows
            .into_iter()
            .filter(|(_, hash, _)| seen.insert(hash.clone()))
            .map(|(_, hash, text)| (hash, text))
            .collect();
        work.truncate(goal - done);
        // Texts of similar length in one model call waste less padding.
        work.sort_by_key(|(_, text)| text.len());
        let texts: Vec<String> = work.iter().map(|(_, t)| t.clone()).collect();
        let vectors = embedder.embed_passages(&texts, batch.max(1))?;

        conn.execute_batch("BEGIN IMMEDIATE")?;
        {
            let mut insert = conn.prepare_cached(
                "INSERT OR IGNORE INTO embeddings (hash, model, dim, vec) VALUES (?1, ?2, ?3, ?4)",
            )?;
            for ((hash, _), v) in work.iter().zip(&vectors) {
                insert.execute(params![hash, model, v.len() as i64, embed::vec_to_blob(v)])?;
            }
        }
        conn.execute_batch("COMMIT")?;

        done += work.len();
        let rate = done as f64 / started.elapsed().as_secs_f64().max(0.001);
        let eta = (goal - done.min(goal)) as f64 / rate.max(0.001);
        eprint!(
            "\r  {done}/{goal} chunks, {rate:.1}/s, about {:.0} min left   ",
            eta / 60.0
        );
        let _ = std::io::stderr().flush();
    }
    eprintln!();
    println!(
        "embedded {done} chunks in {:.0}s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn cmd_search(
    engine: &mut Engine,
    query: &str,
    limit: usize,
    mode: &str,
    f: &Filters,
    json: bool,
) -> Result<()> {
    let mode = Mode::parse(mode).context("--mode must be hybrid, keyword or semantic")?;
    let out = engine.search(query, limit.max(1), mode, f, 240)?;
    if json {
        let hits: Vec<serde_json::Value> = out
            .hits
            .iter()
            .map(|h| {
                serde_json::json!({
                    "conversation_id": h.conv_id,
                    "provider": h.provider,
                    "provider_id": h.ext_id,
                    "url": search::conversation_url(&h.provider, &h.ext_id),
                    "title": h.title,
                    "message": h.seq,
                    "role": h.role,
                    "date": h.time.map(text::fmt_date),
                    "score": h.score,
                    "keyword_rank": h.keyword_rank,
                    "semantic_rank": h.semantic_rank,
                    "similarity": h.similarity,
                    "title_match": h.title_match,
                    "snippet": h.snippet,
                })
            })
            .collect();
        let doc = serde_json::json!({ "mode": out.mode.name(), "notes": out.notes, "hits": hits });
        println!("{}", serde_json::to_string_pretty(&doc)?);
    } else {
        print!("{}", render::hits(query, &out));
    }
    Ok(())
}

struct ExportOptions<'a> {
    format: &'a str,
    out: &'a Option<PathBuf>,
    provider: &'a Option<String>,
    after: &'a Option<String>,
    before: &'a Option<String>,
    title: &'a Option<String>,
    limit: Option<usize>,
}

fn cmd_export(engine: &Engine, o: &ExportOptions) -> Result<()> {
    let format = o.format.to_ascii_lowercase();
    if format != "markdown" && format != "md" && format != "jsonl" {
        bail!("--format must be markdown or jsonl");
    }
    let f = filters(o.provider, &None, o.after, o.before)?;
    let rows = engine.list_chats(&f, o.title.as_deref(), o.limit.unwrap_or(usize::MAX))?;
    if rows.is_empty() {
        println!("nothing to export");
        return Ok(());
    }
    let out_dir = o
        .out
        .clone()
        .unwrap_or_else(|| PathBuf::from("chatrag-export"));
    std::fs::create_dir_all(&out_dir)
        .with_context(|| format!("cannot create directory {}", out_dir.display()))?;

    if format == "jsonl" {
        let path = out_dir.join("conversations.jsonl");
        let file =
            File::create(&path).with_context(|| format!("cannot write {}", path.display()))?;
        let mut writer = BufWriter::new(file);
        let mut written = 0usize;
        for c in &rows {
            let Some(view) = engine.read_chat(&c.id.to_string(), 0, usize::MAX, usize::MAX)? else {
                continue;
            };
            serde_json::to_writer(&mut writer, &render::conversation_json(&view))?;
            writer.write_all(b"\n")?;
            written += 1;
        }
        writer.flush()?;
        println!("wrote {written} conversation(s) to {}", path.display());
        return Ok(());
    }

    let mut index = String::from("# chatrag export\n\n");
    let mut written = 0usize;
    for c in &rows {
        let Some(view) = engine.read_chat(&c.id.to_string(), 0, usize::MAX, usize::MAX)? else {
            continue;
        };
        let name = format!("{:05}-{}.md", c.id, render::slug(&c.title));
        let path = out_dir.join(&name);
        std::fs::write(&path, render::markdown(&view))
            .with_context(|| format!("cannot write {}", path.display()))?;
        let _ = writeln!(
            index,
            "- [{}]({name}) — {} · {}",
            c.title,
            c.provider,
            render::date(c.updated_at.or(c.created_at))
        );
        written += 1;
    }
    let path = out_dir.join("index.md");
    std::fs::write(&path, index).with_context(|| format!("cannot write {}", path.display()))?;
    println!("wrote {written} conversation(s) to {}", out_dir.display());
    Ok(())
}

struct ForgetOptions<'a> {
    provider: &'a Option<String>,
    after: &'a Option<String>,
    before: &'a Option<String>,
    title: &'a Option<String>,
    all: bool,
    yes: bool,
}

fn cmd_forget(engine: &Engine, o: &ForgetOptions) -> Result<()> {
    if !o.all
        && o.provider.is_none()
        && o.after.is_none()
        && o.before.is_none()
        && o.title.is_none()
    {
        bail!("refusing to delete everything without --all. Combine --provider, --after, --before or --title, or pass --all");
    }
    let f = filters(o.provider, &None, o.after, o.before)?;
    let rows = engine.list_chats(&f, o.title.as_deref(), usize::MAX)?;
    if rows.is_empty() {
        println!("no conversations matched");
        return Ok(());
    }
    if !o.yes {
        println!(
            "would delete {} conversation(s) from the local database:",
            rows.len()
        );
        for c in rows.iter().take(20) {
            println!("  {} | {} | {}", c.id, c.provider, c.title);
        }
        if rows.len() > 20 {
            println!("  ... and {} more", rows.len() - 20);
        }
        println!("nothing deleted. Pass --yes to confirm.");
        return Ok(());
    }
    let tx = engine.conn.unchecked_transaction()?;
    for c in &rows {
        import::delete_conversation(&tx, c.id)?;
    }
    tx.execute(
        "DELETE FROM embeddings WHERE hash NOT IN (SELECT hash FROM chunks)",
        [],
    )?;
    tx.commit()?;
    engine.conn.execute_batch("PRAGMA optimize")?;
    println!(
        "deleted {} conversation(s) from the local database",
        rows.len()
    );
    Ok(())
}

fn cmd_doctor(engine: &Engine, home: &Path) -> Result<()> {
    let conn = &engine.conn;
    let quick: String = conn.query_row("PRAGMA quick_check", [], |r| r.get(0))?;
    let schema: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    println!("database:  {}", home.join(db::DB_FILE).display());
    println!("sqlite:    {quick}");
    println!("schema:    v{schema}");

    let count = |sql: &str| -> Result<i64> { Ok(conn.query_row(sql, [], |r| r.get(0))?) };
    println!(
        "conversations: {}",
        count("SELECT COUNT(*) FROM conversations")?
    );
    println!("messages:      {}", count("SELECT COUNT(*) FROM messages")?);
    println!("chunks:        {}", count("SELECT COUNT(*) FROM chunks")?);
    println!(
        "embeddings:    {}",
        count("SELECT COUNT(*) FROM embeddings")?
    );

    let orphan_chunks = count("SELECT COUNT(*) FROM chunks c WHERE NOT EXISTS (SELECT 1 FROM messages m WHERE m.id = c.msg_id)")?;
    let orphan_messages = count("SELECT COUNT(*) FROM messages m WHERE NOT EXISTS (SELECT 1 FROM conversations cv WHERE cv.id = m.conv_id)")?;
    let orphan_vectors = count("SELECT COUNT(*) FROM embeddings e WHERE NOT EXISTS (SELECT 1 FROM chunks c WHERE c.hash = e.hash)")?;
    if orphan_chunks + orphan_messages + orphan_vectors > 0 {
        println!(
            "orphans:   {orphan_chunks} chunks, {orphan_messages} messages, {orphan_vectors} vectors (run an import to clean up)"
        );
    } else {
        println!("orphans:   none");
    }

    let model_dir = db::model_dir(home);
    if model_dir.is_dir() {
        println!(
            "model dir: {} ({} entries)",
            model_dir.display(),
            std::fs::read_dir(&model_dir)?.count()
        );
    } else {
        println!(
            "model dir: {} (missing; semantic search needs `chatrag embed`)",
            model_dir.display()
        );
    }
    Ok(())
}

fn cmd_stats(engine: &Engine, home: &Path) -> Result<()> {
    let conn = &engine.conn;
    let db_path = home.join(db::DB_FILE);
    let size = std::fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0);
    println!("home:     {}", home.display());
    println!(
        "database: {} ({:.1} MB)",
        db_path.display(),
        size as f64 / 1e6
    );

    let mut stmt = conn.prepare(
        "SELECT provider, COUNT(*), COALESCE(SUM(msg_count), 0),
                MIN(COALESCE(created_at, updated_at)), MAX(COALESCE(updated_at, created_at))
         FROM conversations GROUP BY provider ORDER BY provider",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, i64>(1)?,
            r.get::<_, i64>(2)?,
            r.get::<_, Option<i64>>(3)?,
            r.get::<_, Option<i64>>(4)?,
        ))
    })?;
    let mut any = false;
    for row in rows {
        let (provider, convs, msgs, first, last) = row?;
        any = true;
        println!(
            "{provider}: {convs} conversations, {msgs} messages ({} to {})",
            first.map(text::fmt_date).unwrap_or_else(|| "?".into()),
            last.map(text::fmt_date).unwrap_or_else(|| "?".into())
        );
    }
    if !any {
        println!("no conversations yet. Run `chatrag import <export.zip>`");
    }

    let model = engine.model_name();
    let chunks: i64 = conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))?;
    let (embeddable, embedded): (i64, i64) = conn.query_row(
        "SELECT COUNT(*), COALESCE(SUM(EXISTS
            (SELECT 1 FROM embeddings e WHERE e.hash = c.hash AND e.model = ?2)), 0)
         FROM chunks c WHERE length(c.text) >= ?1",
        params![embed::MIN_EMBED_CHARS as i64, model],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;
    println!("chunks:   {chunks}");
    println!("embedded: {embedded} of {embeddable} (model {model})");
    if cfg!(not(feature = "embed")) {
        println!("this binary was built without the \"embed\" feature. Semantic search is off");
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let home = cli.home.clone().unwrap_or_else(db::default_home);
    match &cli.command {
        Command::Import { paths, prune } => cmd_import(&home, paths, *prune),
        Command::Embed { batch, limit } => cmd_embed(&home, &cli.model, *batch, *limit),
        Command::Search {
            query,
            limit,
            mode,
            provider,
            role,
            after,
            before,
            json,
        } => {
            let f = filters(provider, role, after, before)?;
            let mut engine = Engine::open(&home, &cli.model)?;
            cmd_search(&mut engine, &query.join(" "), *limit, mode, &f, *json)
        }
        Command::Export {
            format,
            out,
            provider,
            after,
            before,
            title,
            limit,
        } => {
            let engine = Engine::open(&home, &cli.model)?;
            cmd_export(
                &engine,
                &ExportOptions {
                    format,
                    out,
                    provider,
                    after,
                    before,
                    title,
                    limit: *limit,
                },
            )
        }
        Command::Forget {
            provider,
            after,
            before,
            title,
            all,
            yes,
        } => {
            let engine = Engine::open(&home, &cli.model)?;
            cmd_forget(
                &engine,
                &ForgetOptions {
                    provider,
                    after,
                    before,
                    title,
                    all: *all,
                    yes: *yes,
                },
            )
        }
        Command::Show {
            conversation,
            from,
            max,
        } => {
            let engine = Engine::open(&home, &cli.model)?;
            match engine.read_chat(conversation, *from, *max, usize::MAX)? {
                Some(view) => {
                    print!("{}", render::chat(&view));
                    Ok(())
                }
                None => bail!("no conversation with id {conversation}"),
            }
        }
        Command::List {
            limit,
            provider,
            after,
            before,
            title,
        } => {
            let f = filters(provider, &None, after, before)?;
            let engine = Engine::open(&home, &cli.model)?;
            print!(
                "{}",
                render::list(&engine.list_chats(&f, title.as_deref(), *limit)?)
            );
            Ok(())
        }
        Command::Stats => cmd_stats(&Engine::open(&home, &cli.model)?, &home),
        Command::Doctor => cmd_doctor(&Engine::open(&home, &cli.model)?, &home),
        Command::Mcp => mcp::serve(Engine::open(&home, &cli.model)?),
    }
}
