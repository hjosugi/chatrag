//! Search: keyword (FTS5), semantic (embeddings), and hybrid.

use crate::embed::{self, Embedder};
use crate::{db, text};
use anyhow::{anyhow, Result};
use rusqlite::types::Value as Sql;
use rusqlite::{params_from_iter, Connection, OptionalExtension};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Constant of Reciprocal Rank Fusion. 60 is the usual value.
const RRF_K: f64 = 60.0;
/// How many candidates each ranker contributes before fusion.
const CANDIDATES: usize = 60;
/// At most this many hits from one conversation, to keep results varied.
const MAX_PER_CONVERSATION: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Hybrid,
    Keyword,
    Semantic,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Mode> {
        match s.to_ascii_lowercase().as_str() {
            "hybrid" => Some(Mode::Hybrid),
            "keyword" | "fts" => Some(Mode::Keyword),
            "semantic" | "vec" | "vector" => Some(Mode::Semantic),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Hybrid => "hybrid",
            Mode::Keyword => "keyword",
            Mode::Semantic => "semantic",
        }
    }
}

#[derive(Default, Clone)]
pub struct Filters {
    pub provider: Option<String>,
    /// Keep only messages with this role: "user" or "assistant".
    pub role: Option<String>,
    /// Keep messages at or after this time (unix seconds).
    pub after: Option<i64>,
    /// Keep messages before this time (unix seconds).
    pub before: Option<i64>,
}

impl Filters {
    fn is_active(&self) -> bool {
        self.provider.is_some()
            || self.role.is_some()
            || self.after.is_some()
            || self.before.is_some()
    }
}

pub struct Hit {
    pub conv_id: i64,
    pub provider: String,
    pub ext_id: String,
    pub title: String,
    pub seq: i64,
    pub role: String,
    pub time: Option<i64>,
    pub snippet: String,
    pub score: f64,
    pub keyword_rank: Option<usize>,
    pub semantic_rank: Option<usize>,
    /// Cosine similarity to the query, for semantic hits. From -1 to 1.
    pub similarity: Option<f32>,
    pub title_match: bool,
}

pub struct SearchOutput {
    pub hits: Vec<Hit>,
    /// Mode that actually ran. It differs from the request when
    /// embeddings are missing.
    pub mode: Mode,
    pub notes: Vec<String>,
}

pub struct ConvInfo {
    pub id: i64,
    pub provider: String,
    pub ext_id: String,
    pub title: String,
    pub created_at: Option<i64>,
    pub updated_at: Option<i64>,
    pub msg_count: i64,
}

pub struct MessageView {
    pub seq: i64,
    pub role: String,
    pub time: Option<i64>,
    pub text: String,
}

pub struct ChatView {
    pub info: ConvInfo,
    pub messages: Vec<MessageView>,
    /// Sequence number to continue from, when more messages exist.
    pub next_seq: Option<i64>,
}

/// Link to the conversation on the provider's site.
pub fn conversation_url(provider: &str, ext_id: &str) -> String {
    match provider {
        "chatgpt" => format!("https://chatgpt.com/c/{ext_id}"),
        "claude" => format!("https://claude.ai/chat/{ext_id}"),
        _ => String::new(),
    }
}

/// All vectors of one model, kept in memory for fast scans.
struct VecIndex {
    data_version: i64,
    dim: usize,
    chunk_ids: Vec<i64>,
    data: Vec<f32>,
}

struct Terms {
    /// Terms of 3 or more characters. The trigram index can match these.
    long: Vec<String>,
    /// Terms of 1 or 2 characters. These need a LIKE scan.
    short: Vec<String>,
    /// Likely content words, for the looser second search step.
    keywords: Vec<String>,
}

impl Terms {
    fn parse(query: &str) -> Terms {
        let mut seen = HashSet::new();
        let norm = text::normalize(query);
        let mut keywords = text::keywords(&norm);
        keywords.truncate(12);
        let mut terms = Terms {
            long: Vec::new(),
            short: Vec::new(),
            keywords,
        };
        for t in norm.split_whitespace() {
            if !seen.insert(t.to_string()) {
                continue;
            }
            if t.chars().count() >= 3 {
                terms.long.push(t.to_string());
            } else {
                terms.short.push(t.to_string());
            }
        }
        terms
    }

    fn all(&self) -> Vec<String> {
        self.long.iter().chain(self.short.iter()).cloned().collect()
    }
}

/// Quote a term as an FTS5 string.
fn fts_quote(term: &str) -> String {
    format!("\"{}\"", term.replace('"', "\"\""))
}

/// Build a LIKE pattern that matches `term` anywhere.
fn like_pattern(term: &str) -> String {
    let mut p = String::from("%");
    for c in term.chars() {
        if matches!(c, '%' | '_' | '\\') {
            p.push('\\');
        }
        p.push(c);
    }
    p.push('%');
    p
}

fn push_filters(sql: &mut String, params: &mut Vec<Sql>, f: &Filters) {
    const MSG_TIME: &str = "COALESCE(m.created_at, cv.updated_at, cv.created_at, 0)";
    if let Some(p) = &f.provider {
        sql.push_str(" AND cv.provider = ?");
        params.push(Sql::Text(p.clone()));
    }
    if let Some(r) = &f.role {
        sql.push_str(" AND m.role = ?");
        params.push(Sql::Text(r.clone()));
    }
    if let Some(a) = f.after {
        sql.push_str(&format!(" AND {MSG_TIME} >= ?"));
        params.push(Sql::Integer(a));
    }
    if let Some(b) = f.before {
        sql.push_str(&format!(" AND {MSG_TIME} < ?"));
        params.push(Sql::Integer(b));
    }
}

fn query_ids(conn: &Connection, sql: &str, params: Vec<Sql>) -> Result<Vec<i64>> {
    let mut stmt = conn.prepare(sql)?;
    let ids = stmt
        .query_map(params_from_iter(params), |r| r.get::<_, i64>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(ids)
}

/// Run one FTS query. Results are ordered by BM25.
fn fts_ids(
    conn: &Connection,
    expr: &str,
    likes: &[String],
    f: &Filters,
    limit: usize,
) -> Result<Vec<i64>> {
    let mut sql = String::from(
        "SELECT c.id FROM chunks_fts
         JOIN chunks c ON c.id = chunks_fts.rowid
         JOIN messages m ON m.id = c.msg_id
         JOIN conversations cv ON cv.id = c.conv_id
         WHERE chunks_fts MATCH ?",
    );
    let mut params = vec![Sql::Text(expr.to_string())];
    for term in likes {
        sql.push_str(" AND c.text LIKE ? ESCAPE '\\'");
        params.push(Sql::Text(like_pattern(term)));
    }
    push_filters(&mut sql, &mut params, f);
    sql.push_str(" ORDER BY chunks_fts.rank LIMIT ?");
    params.push(Sql::Integer(limit as i64));
    query_ids(conn, &sql, params)
}

/// Find chunks that contain at least `required` of the keywords.
/// More keywords first, then newest first. This scans all chunks.
fn coverage_ids(
    conn: &Connection,
    keywords: &[String],
    required: usize,
    f: &Filters,
    limit: usize,
) -> Result<Vec<i64>> {
    let mut params: Vec<Sql> = Vec::new();
    let mut coverage = Vec::new();
    for k in keywords {
        coverage.push("(c.text LIKE ? ESCAPE '\\')");
        params.push(Sql::Text(like_pattern(k)));
    }
    let mut sql = format!(
        "SELECT id FROM (
            SELECT c.id AS id, {} AS cov,
                   COALESCE(m.created_at, cv.updated_at, cv.created_at, 0) AS t
            FROM chunks c
            JOIN messages m ON m.id = c.msg_id
            JOIN conversations cv ON cv.id = c.conv_id
            WHERE 1 = 1",
        coverage.join(" + ")
    );
    push_filters(&mut sql, &mut params, f);
    sql.push_str(") WHERE cov >= ? ORDER BY cov DESC, t DESC, id LIMIT ?");
    params.push(Sql::Integer(required as i64));
    params.push(Sql::Integer(limit as i64));
    query_ids(conn, &sql, params)
}

/// Keyword search. Returns chunk ids, best first.
///
/// Step 1: every term of the query must appear, as an exact substring.
/// Step 2: when step 1 finds too little, look for the content words of
///         the query, and accept chunks that hold at least half of
///         them. This helps Japanese questions written without spaces.
/// Step 2 only adds results that step 1 did not find.
fn keyword_ids(conn: &Connection, terms: &Terms, f: &Filters, limit: usize) -> Result<Vec<i64>> {
    let mut out: Vec<i64> = Vec::new();

    // Step 1.
    if !terms.long.is_empty() {
        let quoted: Vec<String> = terms.long.iter().map(|t| fts_quote(t)).collect();
        out = fts_ids(conn, &quoted.join(" AND "), &terms.short, f, limit)?;
    } else if !terms.short.is_empty() {
        // Only very short terms. All must appear. Newest first.
        out = coverage_ids(conn, &terms.short, terms.short.len(), f, limit)?;
    }

    // Step 2.
    let keywords = &terms.keywords;
    let same_as_terms = keywords.len() == terms.long.len() + terms.short.len()
        && keywords
            .iter()
            .all(|k| terms.long.contains(k) || terms.short.contains(k));
    let worth_trying = keywords.len() >= 2 || (keywords.len() == 1 && !same_as_terms);
    if out.len() < limit && worth_trying {
        let required = if keywords.len() <= 2 {
            1
        } else {
            keywords.len().div_ceil(2)
        };
        let mut seen: HashSet<i64> = out.iter().copied().collect();
        for id in coverage_ids(conn, keywords, required, f, limit)? {
            if out.len() < limit && seen.insert(id) {
                out.push(id);
            }
        }
    }
    Ok(out)
}

/// Conversations whose title contains at least `required` of `terms`.
/// Returns (conversation id, id of its first chunk), best match first.
fn title_matches(
    conn: &Connection,
    terms: &[String],
    required: usize,
    f: &Filters,
) -> Result<Vec<(i64, i64)>> {
    if terms.is_empty() || required == 0 {
        return Ok(Vec::new());
    }
    let mut params: Vec<Sql> = Vec::new();
    let first_chunk = if let Some(r) = &f.role {
        params.push(Sql::Text(r.clone()));
        "(SELECT MIN(c.id) FROM chunks c JOIN messages m ON m.id = c.msg_id
          WHERE c.conv_id = cv.id AND m.role = ?)"
    } else {
        "(SELECT MIN(c.id) FROM chunks c WHERE c.conv_id = cv.id)"
    };
    let mut cov = String::new();
    for (i, term) in terms.iter().enumerate() {
        if i > 0 {
            cov.push_str(" + ");
        }
        cov.push_str("(CASE WHEN cv.title_norm LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END)");
        params.push(Sql::Text(like_pattern(term)));
    }
    let mut sql = format!(
        "SELECT id, first_chunk FROM (
            SELECT cv.id AS id,
                   {first_chunk} AS first_chunk,
                   {cov} AS cov,
                   COALESCE(cv.updated_at, cv.created_at, 0) AS t
            FROM conversations cv WHERE 1 = 1"
    );
    if let Some(p) = &f.provider {
        sql.push_str(" AND cv.provider = ?");
        params.push(Sql::Text(p.clone()));
    }
    if let Some(a) = f.after {
        sql.push_str(" AND COALESCE(cv.updated_at, cv.created_at, 0) >= ?");
        params.push(Sql::Integer(a));
    }
    if let Some(b) = f.before {
        sql.push_str(" AND COALESCE(cv.updated_at, cv.created_at, 0) < ?");
        params.push(Sql::Integer(b));
    }
    sql.push_str(") WHERE cov >= ? AND first_chunk IS NOT NULL ORDER BY cov DESC, t DESC LIMIT 20");
    params.push(Sql::Integer(required as i64));
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt
        .query_map(params_from_iter(params), |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

struct ChunkMeta {
    conv_id: i64,
    text: String,
    seq: i64,
    role: String,
    time: Option<i64>,
    provider: String,
    ext_id: String,
    title: String,
}

fn chunk_meta(conn: &Connection, ids: &[i64]) -> Result<HashMap<i64, ChunkMeta>> {
    let mut out = HashMap::new();
    for part in ids.chunks(500) {
        let marks = vec!["?"; part.len()].join(",");
        let sql = format!(
            "SELECT c.id, c.conv_id, c.text, m.seq, m.role,
                    COALESCE(m.created_at, cv.updated_at, cv.created_at),
                    cv.provider, cv.ext_id, cv.title
             FROM chunks c
             JOIN messages m ON m.id = c.msg_id
             JOIN conversations cv ON cv.id = c.conv_id
             WHERE c.id IN ({marks})"
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(part.iter()), |r| {
            Ok((
                r.get::<_, i64>(0)?,
                ChunkMeta {
                    conv_id: r.get(1)?,
                    text: r.get(2)?,
                    seq: r.get(3)?,
                    role: r.get(4)?,
                    time: r.get(5)?,
                    provider: r.get(6)?,
                    ext_id: r.get(7)?,
                    title: r.get(8)?,
                },
            ))
        })?;
        for row in rows {
            let (id, meta) = row?;
            out.insert(id, meta);
        }
    }
    Ok(out)
}

fn passes(meta: &ChunkMeta, f: &Filters) -> bool {
    if let Some(p) = &f.provider {
        if &meta.provider != p {
            return false;
        }
    }
    if let Some(r) = &f.role {
        if &meta.role != r {
            return false;
        }
    }
    let t = meta.time.unwrap_or(0);
    f.after.map(|a| t >= a).unwrap_or(true) && f.before.map(|b| t < b).unwrap_or(true)
}

pub struct Engine {
    pub conn: Connection,
    home: PathBuf,
    model_name: String,
    embedder: Option<Embedder>,
    /// Set when loading the model failed. We do not retry on every query.
    embedder_error: Option<String>,
    vectors: Option<VecIndex>,
}

impl Engine {
    pub fn open(home: &Path, model_name: &str) -> Result<Engine> {
        Ok(Engine {
            conn: db::open(home)?,
            home: home.to_path_buf(),
            model_name: model_name.to_string(),
            embedder: None,
            embedder_error: None,
            vectors: None,
        })
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    fn data_version(&self) -> Result<i64> {
        Ok(self
            .conn
            .query_row("PRAGMA data_version", [], |r| r.get(0))?)
    }

    /// Load all vectors into memory. Reload when another process has
    /// changed the database.
    fn ensure_vectors(&mut self) -> Result<()> {
        let version = self.data_version()?;
        if self
            .vectors
            .as_ref()
            .map(|v| v.data_version == version)
            .unwrap_or(false)
        {
            return Ok(());
        }
        let mut index = VecIndex {
            data_version: version,
            dim: 0,
            chunk_ids: Vec::new(),
            data: Vec::new(),
        };
        {
            let mut stmt = self.conn.prepare(
                // Read the vectors in storage order. Find the chunks of
                // each vector through the index on chunks.hash.
                "SELECT c.id, e.dim, e.vec FROM embeddings e
                 CROSS JOIN chunks c ON c.hash = e.hash
                 WHERE e.model = ?1",
            )?;
            let mut rows = stmt.query([&self.model_name])?;
            while let Some(row) = rows.next()? {
                let dim: i64 = row.get(1)?;
                let blob = row.get_ref(2)?.as_blob()?;
                if index.dim == 0 {
                    index.dim = dim as usize;
                }
                if dim as usize != index.dim || blob.len() != index.dim * 4 {
                    continue; // damaged row
                }
                index.chunk_ids.push(row.get(0)?);
                embed::blob_to_vec(blob, &mut index.data);
            }
        }
        self.vectors = Some(index);
        Ok(())
    }

    /// Prepare semantic search. Returns a reason when it is not available.
    fn ensure_semantic(&mut self) -> Result<Option<String>> {
        let has_vectors: bool = self.conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM embeddings WHERE model = ?1)",
            [&self.model_name],
            |r| r.get(0),
        )?;
        if !has_vectors {
            return Ok(Some(
                "no embeddings yet. Run `chatrag embed` to enable semantic search".into(),
            ));
        }
        if let Some(err) = &self.embedder_error {
            return Ok(Some(format!("embedding model is not available: {err}")));
        }
        if self.embedder.is_none() {
            match Embedder::new(&self.model_name, &db::model_dir(&self.home), false) {
                Ok(e) => self.embedder = Some(e),
                Err(e) => {
                    let msg = format!("{e:#}");
                    self.embedder_error = Some(msg.clone());
                    return Ok(Some(format!("embedding model is not available: {msg}")));
                }
            }
        }
        self.ensure_vectors()?;
        if self.vectors.as_ref().map(|v| v.dim == 0).unwrap_or(true) {
            return Ok(Some(
                "no usable embeddings for this model. Run `chatrag embed` again".into(),
            ));
        }
        Ok(None)
    }

    /// Number of distinct texts that can be embedded, and how many of
    /// them already have a vector for the current model.
    fn semantic_coverage(&self) -> Result<(i64, i64)> {
        let (total, done) = self.conn.query_row(
            "SELECT COUNT(DISTINCT c.hash),
                    COUNT(DISTINCT CASE WHEN e.hash IS NOT NULL THEN c.hash END)
             FROM chunks c
             LEFT JOIN embeddings e ON e.hash = c.hash AND e.model = ?2
             WHERE length(c.text) >= ?1",
            rusqlite::params![embed::MIN_EMBED_CHARS as i64, self.model_name],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        Ok((total, done))
    }

    /// Semantic search. Returns chunk ids with their cosine similarity,
    /// best first.
    fn semantic_ids(&mut self, query: &str, limit: usize) -> Result<Vec<(i64, f32)>> {
        let embedder = self
            .embedder
            .as_mut()
            .ok_or_else(|| anyhow!("embedder not loaded"))?;
        let q = embedder.embed_query(query)?;
        let index = self
            .vectors
            .as_ref()
            .ok_or_else(|| anyhow!("vectors not loaded"))?;
        if index.dim == 0 || q.len() != index.dim {
            return Err(anyhow!(
                "query vector has {} dimensions but stored vectors have {}",
                q.len(),
                index.dim
            ));
        }
        // Vectors are unit length, so the dot product is the cosine.
        let mut scored: Vec<(f32, usize)> = index
            .data
            .chunks_exact(index.dim)
            .map(|v| v.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>())
            .enumerate()
            .map(|(i, s)| (s, i))
            .collect();
        let k = limit.min(scored.len());
        if k == 0 {
            return Ok(Vec::new());
        }
        if k < scored.len() {
            scored.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
            scored.truncate(k);
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        Ok(scored
            .into_iter()
            .map(|(s, i)| (index.chunk_ids[i], s))
            .collect())
    }

    pub fn search(
        &mut self,
        query: &str,
        limit: usize,
        mode: Mode,
        filters: &Filters,
        snippet_chars: usize,
    ) -> Result<SearchOutput> {
        let query = query.trim();
        let mut notes = Vec::new();
        if query.is_empty() {
            return Ok(SearchOutput {
                hits: Vec::new(),
                mode,
                notes: vec!["empty query".into()],
            });
        }
        let terms = Terms::parse(query);
        let mut mode = mode;

        if mode != Mode::Keyword {
            if let Some(reason) = self.ensure_semantic()? {
                notes.push(format!("{reason}. Used keyword search."));
                mode = Mode::Keyword;
            } else {
                let (total, done) = self.semantic_coverage()?;
                if done < total {
                    notes.push(format!(
                        "semantic index covers {done} of {total} texts. Run `chatrag embed` to finish"
                    ));
                }
            }
        }

        let keyword = if mode != Mode::Semantic {
            keyword_ids(&self.conn, &terms, filters, CANDIDATES)?
        } else {
            Vec::new()
        };
        let semantic = if mode != Mode::Keyword {
            // Filters are applied after the scan, so fetch more candidates.
            let n = if filters.is_active() {
                CANDIDATES * 10
            } else {
                CANDIDATES
            };
            self.semantic_ids(query, n)?
        } else {
            Vec::new()
        };
        let titles = if mode != Mode::Semantic {
            // A Japanese question written without spaces is one long token.
            // For titles, its content words are more useful than the whole
            // sentence. With two or fewer words, require all of them.
            let title_terms = if query.split_whitespace().count() <= 1 && !terms.keywords.is_empty()
            {
                terms.keywords.clone()
            } else {
                terms.all()
            };
            let required = if title_terms.len() <= 2 {
                title_terms.len()
            } else {
                title_terms.len().div_ceil(2)
            };
            title_matches(&self.conn, &title_terms, required, filters)?
        } else {
            Vec::new()
        };

        let mut ids: Vec<i64> = keyword
            .iter()
            .copied()
            .chain(semantic.iter().map(|(id, _)| *id))
            .collect();
        ids.extend(titles.iter().map(|(_, chunk)| *chunk));
        ids.sort_unstable();
        ids.dedup();
        let meta = chunk_meta(&self.conn, &ids)?;

        // Reciprocal Rank Fusion over the two rankings.
        let mut score: HashMap<i64, f64> = HashMap::new();
        let mut kw_rank: HashMap<i64, usize> = HashMap::new();
        let mut sem_rank: HashMap<i64, (usize, f32)> = HashMap::new();
        for (i, id) in keyword.iter().enumerate() {
            *score.entry(*id).or_default() += 1.0 / (RRF_K + i as f64 + 1.0);
            kw_rank.insert(*id, i + 1);
        }
        let mut rank = 0;
        for (id, similarity) in &semantic {
            let Some(m) = meta.get(id) else { continue };
            if !passes(m, filters) {
                continue;
            }
            rank += 1;
            if rank > CANDIDATES {
                break;
            }
            *score.entry(*id).or_default() += 1.0 / (RRF_K + rank as f64);
            sem_rank.insert(*id, (rank, *similarity));
        }

        // A title match lifts the hits of that conversation. When the
        // conversation has no hit yet, its first chunk becomes one.
        let title_rank: HashMap<i64, usize> = titles
            .iter()
            .enumerate()
            .map(|(i, (conv, _))| (*conv, i + 1))
            .collect();
        let mut convs_with_hits: HashSet<i64> = HashSet::new();
        for (id, s) in score.iter_mut() {
            if let Some(m) = meta.get(id) {
                convs_with_hits.insert(m.conv_id);
                if let Some(r) = title_rank.get(&m.conv_id) {
                    *s += 1.0 / (RRF_K + *r as f64);
                }
            }
        }
        for (i, (conv, chunk)) in titles.iter().enumerate() {
            if !convs_with_hits.contains(conv) {
                score.insert(*chunk, 1.0 / (RRF_K + i as f64 + 1.0));
            }
        }

        let mut ranked: Vec<(i64, f64)> = score.into_iter().collect();
        // Same score: newer messages first, then by chunk id.
        ranked.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| {
                    let time = |id: &i64| meta.get(id).and_then(|m| m.time);
                    time(&b.0).cmp(&time(&a.0))
                })
                .then_with(|| a.0.cmp(&b.0))
        });

        let snippet_terms = terms.all();
        let mut per_conv: HashMap<i64, usize> = HashMap::new();
        let mut hits = Vec::new();
        for (id, s) in ranked {
            let Some(m) = meta.get(&id) else { continue };
            let n = per_conv.entry(m.conv_id).or_default();
            if *n >= MAX_PER_CONVERSATION {
                continue;
            }
            *n += 1;
            hits.push(Hit {
                conv_id: m.conv_id,
                provider: m.provider.clone(),
                ext_id: m.ext_id.clone(),
                title: m.title.clone(),
                seq: m.seq,
                role: m.role.clone(),
                time: m.time,
                snippet: text::snippet(&m.text, &snippet_terms, snippet_chars),
                score: s,
                keyword_rank: kw_rank.get(&id).copied(),
                semantic_rank: sem_rank.get(&id).map(|(r, _)| *r),
                similarity: sem_rank.get(&id).map(|(_, s)| *s),
                title_match: title_rank.contains_key(&m.conv_id),
            });
            if hits.len() >= limit {
                break;
            }
        }
        Ok(SearchOutput { hits, mode, notes })
    }

    /// Find a conversation by local id or by the provider's id.
    pub fn find_conversation(&self, reference: &str) -> Result<Option<ConvInfo>> {
        const COLS: &str = "id, provider, ext_id, title, created_at, updated_at, msg_count";
        let map = |r: &rusqlite::Row| -> rusqlite::Result<ConvInfo> {
            Ok(ConvInfo {
                id: r.get(0)?,
                provider: r.get(1)?,
                ext_id: r.get(2)?,
                title: r.get(3)?,
                created_at: r.get(4)?,
                updated_at: r.get(5)?,
                msg_count: r.get(6)?,
            })
        };
        let reference = reference.trim();
        if let Ok(id) = reference.parse::<i64>() {
            let found = self
                .conn
                .query_row(
                    &format!("SELECT {COLS} FROM conversations WHERE id = ?1"),
                    [id],
                    map,
                )
                .optional()?;
            if found.is_some() {
                return Ok(found);
            }
        }
        Ok(self
            .conn
            .query_row(
                &format!("SELECT {COLS} FROM conversations WHERE ext_id = ?1"),
                [reference],
                map,
            )
            .optional()?)
    }

    /// Read messages of a conversation, starting at `from_seq`.
    /// Stops after `max_messages` messages or about `max_chars` characters.
    pub fn read_chat(
        &self,
        reference: &str,
        from_seq: i64,
        max_messages: usize,
        max_chars: usize,
    ) -> Result<Option<ChatView>> {
        let Some(info) = self.find_conversation(reference)? else {
            return Ok(None);
        };
        let from_seq = from_seq.max(0);
        let mut stmt = self.conn.prepare(
            "SELECT m.seq, m.role, m.created_at, c.text
             FROM messages m JOIN chunks c ON c.msg_id = m.id
             WHERE m.conv_id = ?1 AND m.seq >= ?2
             ORDER BY m.seq, c.idx",
        )?;
        let mut rows = stmt.query(rusqlite::params![info.id, from_seq])?;
        let mut messages: Vec<MessageView> = Vec::new();
        let mut used = 0usize;
        let mut next_seq = None;
        while let Some(row) = rows.next()? {
            let seq: i64 = row.get(0)?;
            let piece: String = row.get(3)?;
            let starts_message = messages.last().map(|m| m.seq != seq).unwrap_or(true);
            if starts_message {
                // Check the limits before a new message starts.
                let full = messages.len() >= max_messages.max(1) || used >= max_chars;
                if !messages.is_empty() && full {
                    next_seq = Some(seq);
                    break;
                }
                messages.push(MessageView {
                    seq,
                    role: row.get(1)?,
                    time: row.get(2)?,
                    text: String::new(),
                });
            }
            used += piece.chars().count();
            if let Some(last) = messages.last_mut() {
                last.text.push_str(&piece);
            }
        }
        // Cut a single very long message, so one reply stays bounded.
        for m in &mut messages {
            let len = m.text.chars().count();
            if len > max_chars {
                let cut = text::truncate_chars(&m.text, max_chars).to_string();
                m.text = format!("{cut}\n…[message cut: {} more characters]", len - max_chars);
            }
        }
        Ok(Some(ChatView {
            info,
            messages,
            next_seq,
        }))
    }

    /// List conversations, newest first.
    pub fn list_chats(
        &self,
        filters: &Filters,
        title_contains: Option<&str>,
        limit: usize,
    ) -> Result<Vec<ConvInfo>> {
        let mut sql = String::from(
            "SELECT id, provider, ext_id, title, created_at, updated_at, msg_count
             FROM conversations cv WHERE 1 = 1",
        );
        let mut params: Vec<Sql> = Vec::new();
        if let Some(p) = &filters.provider {
            sql.push_str(" AND provider = ?");
            params.push(Sql::Text(p.clone()));
        }
        if let Some(a) = filters.after {
            sql.push_str(" AND COALESCE(updated_at, created_at, 0) >= ?");
            params.push(Sql::Integer(a));
        }
        if let Some(b) = filters.before {
            sql.push_str(" AND COALESCE(updated_at, created_at, 0) < ?");
            params.push(Sql::Integer(b));
        }
        if let Some(t) = title_contains {
            for term in text::normalize(t).split_whitespace() {
                sql.push_str(" AND title_norm LIKE ? ESCAPE '\\'");
                params.push(Sql::Text(like_pattern(term)));
            }
        }
        sql.push_str(" ORDER BY COALESCE(updated_at, created_at, 0) DESC, id DESC LIMIT ?");
        params.push(Sql::Integer(limit.min(i64::MAX as usize) as i64));
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt
            .query_map(params_from_iter(params), |r| {
                Ok(ConvInfo {
                    id: r.get(0)?,
                    provider: r.get(1)?,
                    ext_id: r.get(2)?,
                    title: r.get(3)?,
                    created_at: r.get(4)?,
                    updated_at: r.get(5)?,
                    msg_count: r.get(6)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terms_split_by_length() {
        let t = Terms::parse("認証 Snowflake ＤＢ 認証 a");
        assert_eq!(t.long, vec!["snowflake"]);
        assert_eq!(t.short, vec!["認証", "db", "a"]);
        assert_eq!(t.keywords, vec!["認証", "snowflake", "db"]);
    }

    #[test]
    fn like_escapes_wildcards() {
        assert_eq!(like_pattern("50%_a\\"), "%50\\%\\_a\\\\%");
    }

    #[test]
    fn fts_quote_doubles_quotes() {
        assert_eq!(fts_quote("say \"hi\""), "\"say \"\"hi\"\"\"");
    }
}
