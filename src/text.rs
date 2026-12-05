//! Text helpers: normalization, chunking, snippets, dates, hashing.

use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

/// Maximum chunk size in characters.
/// The embedding model reads at most 512 tokens. Japanese text needs
/// about one token per 1.5 characters, so 800 characters fit.
pub const MAX_CHUNK_CHARS: usize = 800;

/// Normalize text for matching: NFKC, then lowercase.
/// NFKC maps full-width letters and half-width kana to one form.
pub fn normalize(s: &str) -> String {
    s.nfkc().flat_map(char::to_lowercase).collect()
}

/// Short stable hash of a string (first 128 bits of SHA-256, as hex).
pub fn hash_hex(s: &str) -> String {
    let digest = Sha256::digest(s.as_bytes());
    digest.iter().take(16).map(|b| format!("{b:02x}")).collect()
}

/// Split text into chunks of at most `max_chars` characters.
///
/// The chunks are a partition: joined in order they give back `text`.
/// Cuts prefer a blank line, then a line end, then a sentence end.
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<&str> {
    let max_chars = max_chars.max(2);
    let mut cuts: Vec<usize> = vec![0];
    let mut start = 0;
    loop {
        let rest = &text[start..];
        // Byte offset of the first character that does not fit.
        let Some((limit, _)) = rest.char_indices().nth(max_chars) else {
            break;
        };
        // Do not cut in the first half, so chunks stay reasonably big.
        let min = rest
            .char_indices()
            .nth(max_chars / 2)
            .map(|(i, _)| i)
            .unwrap_or(limit);
        let cut = find_break(&rest[min..limit])
            .map(|off| min + off)
            .unwrap_or(limit);
        start += cut;
        cuts.push(start);
    }
    cuts.push(text.len());

    // Merge a very small last chunk into the one before it.
    let n = cuts.len();
    if n >= 3 {
        let last_len = text[cuts[n - 2]..cuts[n - 1]].chars().count();
        if last_len < max_chars / 10 {
            cuts.remove(n - 2);
        }
    }

    cuts.windows(2)
        .map(|w| &text[w[0]..w[1]])
        .filter(|s| !s.is_empty())
        .collect()
}

/// Find the best place to cut inside `window`.
/// Returns the byte offset just after the break.
fn find_break(window: &str) -> Option<usize> {
    if let Some(i) = window.rfind("\n\n") {
        return Some(i + 2);
    }
    if let Some(i) = window.rfind('\n') {
        return Some(i + 1);
    }
    let mut best = None;
    let mut iter = window.char_indices().peekable();
    while let Some((i, c)) = iter.next() {
        let end = i + c.len_utf8();
        let is_break = match c {
            '。' | '．' | '！' | '？' | '!' | '?' => true,
            '.' => iter.peek().map(|(_, n)| n.is_whitespace()).unwrap_or(false),
            _ => false,
        };
        if is_break {
            best = Some(end);
        }
    }
    best.or_else(|| window.rfind(' ').map(|i| i + 1))
}

#[derive(PartialEq, Clone, Copy)]
enum Script {
    Kanji,
    Katakana,
    Hiragana,
    Word,
    Other,
}

fn script_of(c: char) -> Script {
    match c {
        '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々' => Script::Kanji,
        '・' => Script::Other,
        '\u{30A0}'..='\u{30FF}' => Script::Katakana,
        '\u{3040}'..='\u{309F}' => Script::Hiragana,
        c if c.is_alphanumeric() || c == '_' => Script::Word,
        _ => Script::Other,
    }
}

/// Pull likely content words out of a normalized query.
///
/// Japanese is written without spaces, so a question is one long token.
/// Content words are mostly kanji runs, katakana runs, or Latin words.
/// Hiragana runs are mostly particles and endings. So we split a
/// Japanese token where the script changes, and keep kanji, katakana
/// and Latin runs of two or more characters. A token without Japanese
/// characters is kept whole.
pub fn keywords(query_norm: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let push = |w: &str, out: &mut Vec<String>| {
        if w.chars().count() >= 2 && !out.iter().any(|o| o == w) {
            out.push(w.to_string());
        }
    };
    for token in query_norm.split_whitespace() {
        let japanese = token.chars().any(|c| {
            matches!(
                script_of(c),
                Script::Kanji | Script::Katakana | Script::Hiragana
            )
        });
        if !japanese {
            push(token, &mut out);
            continue;
        }
        let mut run = String::new();
        let mut run_script = Script::Other;
        for c in token.chars().chain(std::iter::once(' ')) {
            let s = script_of(c);
            if s != run_script {
                if matches!(run_script, Script::Kanji | Script::Katakana | Script::Word) {
                    push(&run, &mut out);
                }
                run.clear();
                run_script = s;
            }
            run.push(c);
        }
    }
    out
}

/// Case-insensitive search. Returns the byte range of the first match.
fn find_ci(text: &str, needle: &str) -> Option<(usize, usize)> {
    let needle: Vec<char> = needle.chars().flat_map(char::to_lowercase).collect();
    if needle.is_empty() {
        return None;
    }
    for (start, _) in text.char_indices() {
        let mut matched = 0;
        let mut end = start;
        let mut ok = true;
        for c in text[start..].chars() {
            for lc in c.to_lowercase() {
                if matched < needle.len() && needle[matched] == lc {
                    matched += 1;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            end += c.len_utf8();
            if matched == needle.len() {
                return Some((start, end));
            }
        }
    }
    None
}

/// Cut a short passage around the first query term found in `text`.
/// When no term is found, return the start of the text.
pub fn snippet(text: &str, terms: &[String], width: usize) -> String {
    let hit = terms
        .iter()
        .filter_map(|t| find_ci(text, t))
        .min_by_key(|r| r.0);
    let center = hit.map(|(s, _)| s).unwrap_or(0);

    // Start about a quarter of the width before the match.
    let before = width / 4;
    let start = text[..center]
        .char_indices()
        .rev()
        .nth(before.saturating_sub(1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let end = text[start..]
        .char_indices()
        .nth(width)
        .map(|(i, _)| start + i)
        .unwrap_or(text.len());

    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    out.push_str(text[start..end].trim());
    if end < text.len() {
        out.push('…');
    }
    out
}

/// Cut a string to at most `max` characters.
pub fn truncate_chars(s: &str, max: usize) -> &str {
    match s.char_indices().nth(max) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

// ---- dates ---------------------------------------------------------------

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Parse "YYYY-MM-DD" or an RFC 3339 timestamp into unix seconds (UTC).
pub fn parse_time(s: &str) -> Option<i64> {
    let s = s.trim();
    let b = s.as_bytes();
    let num = |from: usize, to: usize| -> Option<i64> { s.get(from..to)?.parse::<i64>().ok() };
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let (y, m, d) = (num(0, 4)?, num(5, 7)?, num(8, 10)?);
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let days = days_from_civil(y, m, d);
    if b.len() == 10 {
        return Some(days * 86_400);
    }
    if b.len() < 19 {
        return None;
    }
    let (hh, mm, ss) = (num(11, 13)?, num(14, 16)?, num(17, 19)?);
    let mut i = 19;
    if b.get(i) == Some(&b'.') {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
    }
    let offset = match b.get(i) {
        None | Some(b'Z') | Some(b'z') => 0,
        Some(&sign) if sign == b'+' || sign == b'-' => {
            let oh = num(i + 1, i + 3)?;
            let om = num(i + 4, i + 6).unwrap_or(0);
            let o = oh * 3600 + om * 60;
            if sign == b'+' {
                o
            } else {
                -o
            }
        }
        _ => return None,
    };
    Some(days * 86_400 + hh * 3600 + mm * 60 + ss - offset)
}

/// Format unix seconds as "YYYY-MM-DD" (UTC).
pub fn fmt_date(ts: i64) -> String {
    let (y, m, d) = civil_from_days(ts.div_euclid(86_400));
    format!("{y:04}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_are_a_partition() {
        let samples = [
            "".to_string(),
            "short".to_string(),
            "あ".repeat(2000),
            "これは文です。".repeat(300),
            "line one\nline two\n\n".repeat(200),
            "word ".repeat(1000),
            format!("{}\n\n{}", "a".repeat(790), "tail"),
        ];
        for s in &samples {
            for max in [2, 10, 50, 800] {
                let chunks = chunk_text(s, max);
                assert_eq!(chunks.concat(), *s);
                for c in &chunks {
                    assert!(!c.is_empty());
                    // A merged small tail may exceed max by up to 10%.
                    assert!(c.chars().count() <= max + max / 10 + 1, "chunk too long");
                }
            }
        }
    }

    #[test]
    fn chunk_prefers_paragraph_breaks() {
        let text = format!("{}\n\n{}", "a".repeat(500), "b".repeat(500));
        let chunks = chunk_text(&text, 800);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].ends_with("\n\n"));
        assert!(chunks[1].starts_with('b'));
    }

    #[test]
    fn normalize_folds_width_and_case() {
        assert_eq!(normalize("ＡＷＳ Ｌａｍｂｄａ"), "aws lambda");
        assert_eq!(normalize("ｶﾗｵｹ"), "カラオケ");
    }

    #[test]
    fn times() {
        assert_eq!(parse_time("1970-01-01"), Some(0));
        assert_eq!(parse_time("2000-01-01T00:00:00Z"), Some(946_684_800));
        assert_eq!(parse_time("2024-02-29T12:00:00+09:00"), Some(1_709_175_600));
        assert_eq!(
            parse_time("2024-02-29T03:00:00.123456Z"),
            Some(1_709_175_600)
        );
        assert_eq!(parse_time("nonsense"), None);
        assert_eq!(fmt_date(1_709_175_600), "2024-02-29");
        assert_eq!(fmt_date(0), "1970-01-01");
        assert_eq!(fmt_date(-1), "1969-12-31");
    }

    #[test]
    fn snippet_centers_on_match() {
        let text = format!("{}認証トークンの話{}", "前".repeat(300), "後".repeat(300));
        let s = snippet(&text, &["認証".to_string()], 100);
        assert!(s.contains("認証トークン"));
        assert!(s.starts_with('…') && s.ends_with('…'));
        assert!(s.chars().count() <= 102);

        // Case-insensitive match on Latin text.
        let s = snippet("Use Snowflake here", &["snowflake".to_string()], 50);
        assert!(s.contains("Snowflake"));
    }

    #[test]
    fn keywords_split_japanese_by_script() {
        let q = normalize("ゲートウェイでJWTの有効期限を検証する方法");
        assert_eq!(
            keywords(&q),
            vec!["ゲートウェイ", "jwt", "有効期限", "検証", "方法"]
        );
        // Tokens without Japanese stay whole. One-character runs are dropped.
        assert_eq!(
            keywords("spring-cloud 鍵 a 認証の設計"),
            vec!["spring-cloud", "認証", "設計"]
        );
        assert!(keywords("これはどうやるの").is_empty());
    }

    #[test]
    fn hash_is_stable() {
        assert_eq!(hash_hex("abc"), "ba7816bf8f01cfea414140de5dae2223");
    }
}
