//! End-to-end tests. They run the real binary on small fake exports.
//!
//! The tests use keyword search only, so they need no model download.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_chatrag");
const CHATGPT: &str = "tests/fixtures/chatgpt-export";
const CLAUDE: &str = "tests/fixtures/claude-export";

static COUNTER: AtomicU32 = AtomicU32::new(0);

/// A fresh empty directory, removed when dropped.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir =
            std::env::temp_dir().join(format!("chatrag-test-{}-{tag}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(home: &Path, args: &[&str]) -> Output {
    Command::new(BIN)
        .arg("--home")
        .arg(home)
        .args(args)
        .env_remove("CHATRAG_HOME")
        .env_remove("CHATRAG_MODEL")
        .output()
        .expect("failed to start chatrag")
}

/// Run and return stdout. Panic when the command fails.
fn ok(home: &Path, args: &[&str]) -> String {
    let out = run(home, args);
    assert!(
        out.status.success(),
        "chatrag {args:?} failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn search_json(home: &Path, extra: &[&str]) -> Value {
    let mut args = vec!["search", "--mode", "keyword", "--json"];
    args.extend_from_slice(extra);
    serde_json::from_str(&ok(home, &args)).unwrap()
}

fn titles(doc: &Value) -> Vec<String> {
    doc["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["title"].as_str().unwrap().to_string())
        .collect()
}

fn import_fixtures(home: &Path) -> String {
    ok(home, &["import", CHATGPT, CLAUDE])
}

#[test]
fn import_counts_and_reimport() {
    let home = TempDir::new("import");
    let first = import_fixtures(home.path());
    assert!(
        first.contains("6 new, 0 updated, 0 unchanged, 1 empty, 0 pruned"),
        "{first}"
    );

    // The same export again changes nothing.
    let second = import_fixtures(home.path());
    assert!(second.contains("0 new, 0 updated, 6 unchanged"), "{second}");

    let stats = ok(home.path(), &["stats"]);
    assert!(
        stats.contains("chatgpt: 3 conversations, 6 messages"),
        "{stats}"
    );
    assert!(
        stats.contains("claude: 3 conversations, 7 messages"),
        "{stats}"
    );
}

#[test]
fn japanese_keyword_search() {
    let home = TempDir::new("search");
    import_fixtures(home.path());
    let h = home.path();

    // A two-character word. The trigram index cannot match it. LIKE does.
    let doc = search_json(h, &["突合"]);
    assert_eq!(titles(&doc), vec!["Snowflake 移行の検証方法"; 2]);

    // Katakana, and a mixed query that also matches the title.
    assert_eq!(titles(&search_json(h, &["チェックサム"])).len(), 1);
    let doc = search_json(h, &["snowflake", "移行"]);
    assert_eq!(doc["hits"][0]["title_match"], json!(true));

    // Full-width letters match half-width text.
    assert_eq!(
        titles(&search_json(h, &["ＪＷＴ"])),
        vec!["API ゲートウェイの認証設計"; 2]
    );

    // A question without spaces. Found through its content words.
    let doc = search_json(h, &["ゲートウェイでJWTの有効期限を検証する方法"]);
    assert_eq!(titles(&doc), vec!["API ゲートウェイの認証設計"]);
    assert_eq!(doc["hits"][0]["role"], json!("assistant"));
    assert_eq!(
        doc["hits"][0]["url"],
        json!("https://claude.ai/chat/aaaaaaaa-0001-4000-8000-000000000001")
    );
}

#[test]
fn hidden_content_is_not_indexed() {
    let home = TempDir::new("hidden");
    import_fixtures(home.path());
    let h = home.path();
    // The abandoned branch of an edited prompt.
    assert!(titles(&search_json(h, &["BigQuery"])).is_empty());
    // Tool code, model reasoning, and artifact bodies.
    assert!(titles(&search_json(h, &["secret tool code"])).is_empty());
    assert!(titles(&search_json(h, &["hidden reasoning"])).is_empty());
    assert!(titles(&search_json(h, &["private chain of thought"])).is_empty());
    assert!(titles(&search_json(h, &["artifact body"])).is_empty());
    // Text of a pasted attachment is indexed.
    assert_eq!(
        titles(&search_json(h, &["NullPointerException"])),
        vec!["(untitled)"]
    );
    // Voice input and text next to an image are indexed.
    assert_eq!(titles(&search_json(h, &["音声での補足"])).len(), 1);
    assert_eq!(titles(&search_json(h, &["週間ランキング"])).len(), 1);
}

#[test]
fn filters_by_provider_and_date() {
    let home = TempDir::new("filters");
    import_fixtures(home.path());
    let h = home.path();
    assert!(titles(&search_json(h, &["認証", "--provider", "chatgpt"])).is_empty());
    assert_eq!(
        titles(&search_json(h, &["認証", "--provider", "claude"])).len(),
        2
    );
    assert_eq!(
        titles(&search_json(
            h,
            &["認証", "--after", "2026-09-10", "--before", "2026-09-11"]
        ))
        .len(),
        2
    );
    assert!(titles(&search_json(h, &["認証", "--before", "2026-09-10"])).is_empty());
    assert!(titles(&search_json(h, &["認証", "--after", "2026-09-11"])).is_empty());

    let list = ok(h, &["list", "--provider", "claude", "--title", "認証"]);
    assert!(list.contains("1 conversations"), "{list}");
    assert!(list.contains("API ゲートウェイの認証設計"), "{list}");
}

#[test]
fn show_rebuilds_long_messages_exactly() {
    let home = TempDir::new("show");
    import_fixtures(home.path());
    let h = home.path();
    // The long answer is stored as several chunks.
    let expected = std::fs::read_to_string("tests/fixtures/long_answer.txt")
        .unwrap()
        .replace("\r\n", "\n");
    assert!(expected.chars().count() > 800);
    // Look the chat up by the provider's id.
    let shown = ok(h, &["show", "68b0a1c2-1111-4000-8000-000000000001"]);
    assert!(
        shown.contains(&expected),
        "long message was not rebuilt:\n{shown}"
    );
    assert!(shown.contains("[0] user"));
    assert!(shown.contains("[1] assistant"));
    assert!(!shown.contains("BigQuery"));

    let part = ok(h, &["show", "4", "--from", "1", "--max", "1"]);
    assert!(
        part.contains("[1] assistant") && !part.contains("[0] user"),
        "{part}"
    );
    assert!(part.contains("Continue from message 2"), "{part}");
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn update_and_prune() {
    let home = TempDir::new("prune");
    let work = TempDir::new("prune-export");
    import_fixtures(home.path());
    let h = home.path();

    // Make a newer Claude export: one chat got a new message, one chat
    // was deleted on the service.
    let export = work.path().join("claude-export");
    copy_dir(Path::new(CLAUDE), &export);
    let file = export.join("conversations.json");
    let mut convs: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    convs.retain(|c| c["name"] != json!("夕飯の献立"));
    for c in &mut convs {
        if c["name"] == json!("API ゲートウェイの認証設計") {
            c["chat_messages"].as_array_mut().unwrap().push(json!({
                "uuid": "new", "sender": "human", "text": "リフレッシュトークンの寿命は？",
                "content": [{"type": "text", "text": "リフレッシュトークンの寿命は？"}],
                "created_at": "2026-12-01T00:00:00Z"
            }));
        }
    }
    std::fs::write(&file, serde_json::to_string(&convs).unwrap()).unwrap();

    // Pruning against a single file is refused. It may be a partial export.
    let refused = run(h, &["import", "--prune", file.to_str().unwrap()]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("--prune needs a full export"));

    // Without --prune the deleted chat stays.
    let out = ok(h, &["import", export.to_str().unwrap()]);
    assert!(
        out.contains("0 new, 1 updated, 1 unchanged, 1 empty, 0 pruned"),
        "{out}"
    );
    assert_eq!(titles(&search_json(h, &["鶏むね肉"])).len(), 2);
    assert_eq!(titles(&search_json(h, &["リフレッシュトークン"])).len(), 1);
    // The updated chat keeps its local id.
    assert!(ok(h, &["show", "4"]).contains("リフレッシュトークンの寿命は？"));

    // With --prune it goes away. ChatGPT chats are not touched.
    let out = ok(h, &["import", "--prune", export.to_str().unwrap()]);
    assert!(out.contains("1 pruned"), "{out}");
    assert!(titles(&search_json(h, &["鶏むね肉"])).is_empty());
    assert_eq!(titles(&search_json(h, &["突合"])).len(), 2);
}

#[test]
fn import_from_zip() {
    let home = TempDir::new("zip");
    let work = TempDir::new("zip-export");
    let zip_path = work.path().join("export.zip");
    {
        use zip::write::SimpleFileOptions;
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&zip_path).unwrap());
        let options =
            SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        let base = Path::new(CHATGPT);
        for rel in [
            "personal/conversations/conversations-000.json",
            "personal/conversations/conversations-001.json",
            "shared_conversations.json",
            "user.json",
        ] {
            zip.start_file(rel, options).unwrap();
            zip.write_all(&std::fs::read(base.join(rel)).unwrap())
                .unwrap();
        }
        zip.finish().unwrap();
    }
    let out = ok(home.path(), &["import", zip_path.to_str().unwrap()]);
    assert!(out.contains("imported 2 files"), "{out}");
    assert!(out.contains("3 new"), "{out}");
    assert_eq!(titles(&search_json(home.path(), &["突合"])).len(), 2);
}

#[test]
fn import_a_single_conversation_file() {
    let home = TempDir::new("single");
    let work = TempDir::new("single-json");
    let file = work.path().join("one.json");
    std::fs::write(
        &file,
        serde_json::to_string(&json!({
            "uuid": "single-1",
            "name": "単体テスト",
            "created_at": "2026-01-01T00:00:00Z",
            "chat_messages": [
                {"sender": "human", "text": "単体の会話を検索する", "content": []}
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    let out = ok(home.path(), &["import", file.to_str().unwrap()]);
    assert!(out.contains("1 new"), "{out}");
    let stats = ok(home.path(), &["stats"]);
    assert!(
        stats.contains("claude: 1 conversations, 1 messages"),
        "{stats}"
    );
    assert_eq!(
        titles(&search_json(home.path(), &["単体の会話"])),
        vec!["単体テスト"]
    );
}

#[test]
fn filters_by_role() {
    let home = TempDir::new("role");
    import_fixtures(home.path());
    let h = home.path();

    let users = search_json(h, &["認証", "--role", "user"]);
    assert!(!users["hits"].as_array().unwrap().is_empty());
    assert!(users["hits"]
        .as_array()
        .unwrap()
        .iter()
        .all(|h| h["role"] == json!("user")));

    let assistants = search_json(h, &["認証", "--role", "assistant"]);
    assert!(!assistants["hits"].as_array().unwrap().is_empty());
    assert!(assistants["hits"]
        .as_array()
        .unwrap()
        .iter()
        .all(|h| h["role"] == json!("assistant")));

    // A bad role is rejected with a clear message.
    let bad = run(
        h,
        &["search", "--mode", "keyword", "認証", "--role", "system"],
    );
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("--role must be user or assistant"));
}

#[test]
fn export_writes_markdown_and_jsonl() {
    let home = TempDir::new("export");
    let work = TempDir::new("export-out");
    import_fixtures(home.path());
    let h = home.path();

    let md = work.path().join("md");
    let out = ok(h, &["export", "--out", md.to_str().unwrap()]);
    assert!(out.contains("wrote 6 conversation(s)"), "{out}");
    let index = std::fs::read_to_string(md.join("index.md")).unwrap();
    assert!(index.contains("Snowflake 移行の検証方法"), "{index}");
    let docs: Vec<_> = std::fs::read_dir(&md)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().map(|x| x == "md").unwrap_or(false))
        .collect();
    assert_eq!(docs.len(), 7, "6 conversations + index.md");
    let first = std::fs::read_to_string(md.join("00001-Snowflake-移行の検証方法.md"));
    assert!(
        first.is_ok(),
        "{:?}",
        std::fs::read_dir(&md)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect::<Vec<_>>()
    );
    let doc = first.unwrap();
    assert!(
        doc.starts_with("---\ntitle: \"Snowflake 移行の検証方法\""),
        "{doc}"
    );
    assert!(doc.contains("## user ·"), "{doc}");
    assert!(doc.contains("## assistant ·"), "{doc}");

    let jsonl = work.path().join("jsonl");
    ok(
        h,
        &[
            "export",
            "--format",
            "jsonl",
            "--out",
            jsonl.to_str().unwrap(),
        ],
    );
    let body = std::fs::read_to_string(jsonl.join("conversations.jsonl")).unwrap();
    let rows: Vec<Value> = body
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows.len(), 6);
    assert!(rows
        .iter()
        .any(|r| r["title"] == json!("Snowflake 移行の検証方法")));
    assert!(rows.iter().all(|r| r["messages"]
        .as_array()
        .map(|m| !m.is_empty())
        .unwrap_or(false)));

    // Filters apply to exports too.
    let claude = work.path().join("claude");
    ok(
        h,
        &[
            "export",
            "--format",
            "jsonl",
            "--provider",
            "claude",
            "--out",
            claude.to_str().unwrap(),
        ],
    );
    let body = std::fs::read_to_string(claude.join("conversations.jsonl")).unwrap();
    assert_eq!(body.lines().count(), 3);
    assert!(body
        .lines()
        .all(|l| serde_json::from_str::<Value>(l).unwrap()["provider"] == json!("claude")));
}

#[test]
fn forget_needs_confirmation_and_deletes_locally() {
    let home = TempDir::new("forget");
    import_fixtures(home.path());
    let h = home.path();

    // No filter and no --all is refused.
    let bare = run(h, &["forget", "--yes"]);
    assert!(!bare.status.success());
    assert!(String::from_utf8_lossy(&bare.stderr).contains("refusing to delete everything"));

    // Without --yes it only lists what would go, and exits successfully.
    let dry = run(h, &["forget", "--provider", "claude"]);
    assert!(dry.status.success());
    let shown = String::from_utf8_lossy(&dry.stdout);
    assert!(shown.contains("would delete 3 conversation(s)"), "{shown}");
    assert!(shown.contains("nothing deleted"), "{shown}");
    assert_eq!(titles(&search_json(h, &["認証"])).len(), 2);

    let out = ok(h, &["forget", "--provider", "claude", "--yes"]);
    assert!(out.contains("deleted 3 conversation(s)"), "{out}");
    assert!(titles(&search_json(h, &["認証"])).is_empty());
    let stats = ok(h, &["stats"]);
    assert!(stats.contains("chatgpt: 3 conversations"), "{stats}");
    assert!(!stats.contains("claude:"), "{stats}");

    // The next import mirrors the export again.
    let again = ok(h, &["import", CLAUDE]);
    assert!(again.contains("3 new"), "{again}");
    assert_eq!(titles(&search_json(h, &["認証"])).len(), 2);
}

#[test]
fn doctor_reports_a_healthy_database() {
    let home = TempDir::new("doctor");
    import_fixtures(home.path());
    let out = ok(home.path(), &["doctor"]);
    assert!(out.contains("sqlite:    ok"), "{out}");
    assert!(out.contains("schema:    v1"), "{out}");
    assert!(out.contains("orphans:   none"), "{out}");
    assert!(out.contains("model dir:"), "{out}");
}

// ---- MCP -----------------------------------------------------------------

struct Mcp {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
}

impl Mcp {
    fn start(home: &Path) -> Mcp {
        let mut child = Command::new(BIN)
            .arg("--home")
            .arg(home)
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Mcp {
            child,
            stdin,
            stdout,
        }
    }

    fn send(&mut self, msg: Value) {
        writeln!(self.stdin, "{msg}").unwrap();
        self.stdin.flush().unwrap();
    }

    fn recv(&mut self) -> Value {
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("bad reply {line:?}: {e}"))
    }

    fn call(&mut self, msg: Value) -> Value {
        self.send(msg);
        self.recv()
    }

    /// Close stdin. The server must exit by itself.
    fn finish(mut self) {
        drop(self.stdin);
        let status = self.child.wait().unwrap();
        assert!(status.success());
    }
}

fn modern_meta() -> Value {
    json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientInfo": { "name": "test", "version": "0" },
        "io.modelcontextprotocol/clientCapabilities": {}
    })
}

#[test]
fn mcp_legacy_handshake() {
    let home = TempDir::new("mcp-legacy");
    import_fixtures(home.path());
    let mut mcp = Mcp::start(home.path());

    // Before initialize, a plain request is refused.
    let early = mcp.call(json!({"jsonrpc": "2.0", "id": 0, "method": "tools/list"}));
    assert_eq!(early["error"]["code"], json!(-32602));

    let init = mcp.call(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}}));
    assert_eq!(init["result"]["protocolVersion"], json!("2025-06-18"));
    assert_eq!(init["result"]["serverInfo"]["name"], json!("chatrag"));
    assert!(init["result"]["capabilities"]["tools"].is_object());

    // A notification gets no reply. The next reply belongs to the ping.
    mcp.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    let pong = mcp.call(json!({"jsonrpc": "2.0", "id": "p", "method": "ping"}));
    assert_eq!(pong, json!({"jsonrpc": "2.0", "id": "p", "result": {}}));

    let list = mcp.call(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}));
    let names: Vec<&str> = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["search_chats", "read_chat", "list_chats"]);
    // Legacy results carry no modern fields.
    assert!(list["result"].get("resultType").is_none());

    let found = mcp.call(
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
        "name": "search_chats", "arguments": {"query": "突合", "mode": "keyword", "limit": 1}}}),
    );
    assert_eq!(found["result"]["isError"], json!(false));
    let text = found["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        text.contains("Snowflake 移行の検証方法") && text.contains("conversation_id: 1"),
        "{text}"
    );

    let read = mcp.call(json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
        "name": "read_chat", "arguments": {"conversation_id": 1, "from_message": 0, "max_messages": 1}}}));
    let text = read["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        text.contains("[0] user") && text.contains("Continue from message 1"),
        "{text}"
    );

    // An unknown client version gets the newest legacy version.
    let again = mcp.call(json!({"jsonrpc": "2.0", "id": 5, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}}));
    assert_eq!(again["result"]["protocolVersion"], json!("2025-11-25"));
    mcp.finish();
}

#[test]
fn mcp_modern_stateless() {
    let home = TempDir::new("mcp-modern");
    import_fixtures(home.path());
    let mut mcp = Mcp::start(home.path());

    // No handshake. The first request is the discovery probe.
    let found = mcp.call(json!({"jsonrpc": "2.0", "id": "d", "method": "server/discover", "params": {"_meta": modern_meta()}}));
    let r = &found["result"];
    assert_eq!(r["resultType"], json!("complete"));
    assert_eq!(r["supportedVersions"], json!(["2026-07-28"]));
    assert!(r["capabilities"]["tools"].is_object());
    assert_eq!(
        r["_meta"]["io.modelcontextprotocol/serverInfo"]["name"],
        json!("chatrag")
    );
    assert!(r["ttlMs"].as_i64().unwrap() >= 0);
    assert_eq!(r["cacheScope"], json!("private"));

    let list = mcp.call(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": modern_meta()}}));
    assert_eq!(list["result"]["resultType"], json!("complete"));
    assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 3);
    assert!(list["result"]["ttlMs"].is_i64() && list["result"]["cacheScope"].is_string());
    for tool in list["result"]["tools"].as_array().unwrap() {
        assert_eq!(tool["inputSchema"]["type"], json!("object"));
    }

    let call = mcp.call(
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
        "name": "list_chats", "arguments": {"title_contains": "rust"}, "_meta": modern_meta()}}),
    );
    assert_eq!(call["result"]["resultType"], json!("complete"));
    assert_eq!(call["result"]["isError"], json!(false));
    assert!(call["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("Rust lifetime error"));

    // Role filter reaches the MCP tool.
    let by_role = mcp.call(json!({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {
        "name": "search_chats", "arguments": {"query": "認証", "mode": "keyword", "role": "user", "limit": 5},
        "_meta": modern_meta()}}));
    let text = by_role["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("(user)"), "{text}");
    assert!(!text.contains("(assistant)"), "{text}");

    // Bad arguments are a tool error, so the model can fix them.
    let bad_args = mcp.call(json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
        "name": "search_chats", "arguments": {"query": "x", "after": "yesterday"}, "_meta": modern_meta()}}));
    assert_eq!(bad_args["result"]["isError"], json!(true));

    // An unknown tool is a protocol error.
    let unknown = mcp.call(
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
        "name": "nope", "arguments": {}, "_meta": modern_meta()}}),
    );
    assert_eq!(unknown["error"]["code"], json!(-32602));

    // An unsupported version names the supported ones.
    let mut meta = modern_meta();
    meta["io.modelcontextprotocol/protocolVersion"] = json!("2099-01-01");
    let version = mcp.call(
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": {"_meta": meta}}),
    );
    assert_eq!(version["error"]["code"], json!(-32022));
    assert_eq!(version["error"]["data"]["requested"], json!("2099-01-01"));
    assert_eq!(
        version["error"]["data"]["supported"][0],
        json!("2026-07-28")
    );

    // Required metadata is missing.
    let missing = mcp.call(
        json!({"jsonrpc": "2.0", "id": 6, "method": "tools/list", "params": {
        "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}}}),
    );
    assert_eq!(missing["error"]["code"], json!(-32602));

    // ping was removed from the modern protocol.
    let ping = mcp.call(
        json!({"jsonrpc": "2.0", "id": 7, "method": "ping", "params": {"_meta": modern_meta()}}),
    );
    assert_eq!(ping["error"]["code"], json!(-32601));

    // Broken JSON gets a parse error and the server keeps running.
    writeln!(mcp.stdin, "{{not json").unwrap();
    assert_eq!(mcp.recv()["error"]["code"], json!(-32700));
    let alive = mcp.call(json!({"jsonrpc": "2.0", "id": 8, "method": "tools/list", "params": {"_meta": modern_meta()}}));
    assert!(alive["result"]["tools"].is_array());
    mcp.finish();
}
