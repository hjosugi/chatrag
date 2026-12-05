# chatrag

[![ci](https://github.com/hjosugi/chatrag/actions/workflows/ci.yml/badge.svg)](https://github.com/hjosugi/chatrag/actions/workflows/ci.yml)

Local search for your ChatGPT and Claude history. One Rust binary, no account,
no cloud.

ChatGPT and Claude are good at writing and bad at letting you find what you
wrote last year. Their export files are also the only practical way to keep a
copy before you delete old chats. `chatrag` turns those exports into a local
SQLite archive with keyword and semantic search, then exposes it to your editor
or agent through MCP.

- **Keyword search that works in Japanese.** SQLite FTS5 trigram index, plus a
  scan for one- and two-character terms.
- **Semantic search on your CPU.** `intfloat/multilingual-e5-small` runs locally
  through ONNX Runtime. No API key.
- **Hybrid ranking.** BM25 and cosine similarity are merged with Reciprocal
  Rank Fusion.
- **MCP server.** Claude Code, Claude Desktop, Codex, Gemini CLI, or any other
  stdio MCP client can search the archive.
- **Export and forget.** Write a clean Markdown or JSONL archive, then remove
  local copies with filters. Provider-side deletion stays manual and explicit.

All data stays on your machine. The only network access is the one-time
download of the embedding model.

## Why

Two problems, one archive:

1. Provider search is weak. It matches titles and exact strings, not the way
   you remember the conversation.
2. Deleting hundreds of old chats is tedious. There is no bulk API for
   consumer accounts.

The workflow that works today is: export, index locally, keep what matters,
then delete on the provider when you are ready.

```text
export zip ──import──> SQLite ──embed──> vectors
                         │
       search / export / MCP <──┘  keyword rank + semantic rank -> one list
```

## Install

Prebuilt binaries for Linux x86_64, macOS arm64 (13.4 or newer), and Windows
x86_64 are on the [Releases](https://github.com/hjosugi/chatrag/releases) page.
The Linux build targets glibc 2.39 (Ubuntu 24.04); on older distributions,
build from source.

To build from source, you need a Rust toolchain (<https://rustup.rs>) and a C
compiler:

- Debian / Ubuntu: `sudo apt install build-essential`
- Fedora: `sudo dnf install gcc make`
- Arch: `sudo pacman -S --needed base-devel`
- macOS: `xcode-select --install`
- Windows: Visual Studio Build Tools with "Desktop development with C++"

```sh
cargo install --git https://github.com/hjosugi/chatrag
```

Or build from a checkout:

```sh
git clone https://github.com/hjosugi/chatrag
cd chatrag
cargo build --release
# binary: target/release/chatrag
```

The default build downloads a prebuilt ONNX Runtime library once. To skip
semantic search and its dependencies:

```sh
cargo build --release --no-default-features
```

Keyword search, export, and MCP still work in that build.

### macOS arm64 link error

An upstream `ort-sys` issue can fail the semantic build with
`Undefined symbols: ___isPlatformVersionAtLeast`. Point the linker at
compiler-rt:

```sh
RUSTFLAGS="-C link-arg=$(clang --print-resource-dir)/lib/darwin/libclang_rt.osx.a" \
  cargo build --release
```

The keyword-only build (`--no-default-features`) is not affected.

## Quick start

### 1. Get the exports

- **ChatGPT:** Settings → Data controls → Export data. OpenAI mails you a link.
- **Claude:** Settings → Privacy → Export data (web or desktop).

Both give you a zip. Do not unzip it; `chatrag` reads the zip directly.

### 2. Import

```sh
chatrag import ~/Downloads/chatgpt-export.zip ~/Downloads/claude-export.zip
```

Run the same command after each new export. Unchanged chats are skipped.
`--prune` also deletes local chats that are missing from a full export:

```sh
chatrag import --prune ~/Downloads/claude-export.zip
```

### 3. Embed (optional, for semantic search)

```sh
chatrag embed
```

The first run downloads about 470 MB of model files. You can stop it with
Ctrl-C and run it again; it continues where it stopped. Keyword search works
without this step.

### 4. Search

```sh
chatrag search 認証 トークン
chatrag search "キャッシュが遅い原因は何だったか"
chatrag search NullPointerException --mode keyword --role user
chatrag search 移行 --provider claude --after 2026-01-01
```

`hybrid` is the default. `keyword` is exact and instant. `semantic` ignores
word choice and is slower because the CLI loads the model per call.

### 5. Read

```sh
chatrag show 42
chatrag show 42 --from 10 --max 5
chatrag list -n 30 --title snowflake
chatrag stats
```

## Commands

| Command | What it does |
|---|---|
| `import <zip\|dir\|json>...` | Import ChatGPT / Claude exports. `--prune` removes chats deleted upstream. |
| `embed` | Compute vectors for new text. Safe to interrupt. `--limit N` for a short run. |
| `search <words>` | Hybrid search. `--mode`, `--provider`, `--role`, `--after`, `--before`, `--json`. |
| `show <id>` | Print a conversation by local id or provider id. |
| `list` | List conversations, newest first. `--title`, `--provider`, dates. |
| `export` | Write a Markdown archive or JSONL. `--out`, `--format`, filters. |
| `forget` | Delete local copies. Dry run by default; add `--yes`. |
| `stats` | Database size and counts. |
| `doctor` | SQLite check, orphan rows, model cache. |
| `mcp` | Run the MCP server over stdio. |

`--home DIR` (or `CHATRAG_HOME`) changes where the database and model live.
`--model NAME` (or `CHATRAG_MODEL`) selects another fastembed model.

## Delete old chats without losing the useful parts

`chatrag` cannot delete chats on ChatGPT or Claude. The data export is
read-only, and consumer accounts have no bulk-delete API. What it can do is
make deletion safe:

```sh
# 1. Keep a readable copy of everything you want to keep.
chatrag export --out ~/chat-archive

# 2. Check the archive.
ls ~/chat-archive
open ~/chat-archive/index.md

# 3. Delete on the provider.
#    Claude: claude.ai/recents -> ⋮ -> Select -> choose -> Delete
#    ChatGPT: delete one chat at a time, or Settings -> Data controls -> Delete all

# 4. Remove the local copies too, with a filter or everything.
chatrag forget --provider claude --before 2025-01-01        # dry run
chatrag forget --provider claude --before 2025-01-01 --yes
chatrag forget --all --yes
```

The JSONL export is one conversation per line, for ingestion into another tool.
It is not an import format for `chatrag`.

If a forgotten chat still exists upstream, the next `import` brings it back.
That is intentional: the database mirrors the exports you give it.

## Connect an agent (MCP)

The server speaks MCP over stdio. It supports the stateless `2026-07-28`
protocol (`server/discover`, per-request `_meta`) and the older `initialize`
handshake, so current and older clients both work. All tools are read-only.

| Tool | Use |
|---|---|
| `search_chats` | Ranked snippets with `conversation_id` and message number. |
| `read_chat` | Read the messages around a hit. |
| `list_chats` | List chats by date or title. |

Claude Code:

```sh
claude mcp add --scope user chatrag -- /full/path/to/chatrag mcp
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "chatrag": {
      "command": "/full/path/to/chatrag",
      "args": ["mcp"]
    }
  }
}
```

Codex (`~/.codex/config.toml`):

```toml
[mcp_servers.chatrag]
command = "/full/path/to/chatrag"
args = ["mcp"]
```

Gemini CLI (`~/.gemini/settings.json`):

```json
{
  "mcpServers": {
    "chatrag": {
      "command": "/full/path/to/chatrag",
      "args": ["mcp"]
    }
  }
}
```

The MCP server keeps the embedding model in memory after the first query, so
hybrid search stays fast while the client is running.

## Where files live

| OS | Home directory |
|---|---|
| Linux | `$XDG_DATA_HOME/chatrag` or `~/.local/share/chatrag` |
| macOS | `~/Library/Application Support/chatrag` |
| Windows | `%LOCALAPPDATA%\chatrag` |

It holds `chatrag.db` and `models/`. Delete the directory to remove everything.
`CHATRAG_HOME` or `--home` moves it.

## How the search works

Text is normalized with NFKC and lowercased, so `ＡＷＳ` finds `aws` and
half-width kana matches full-width kana.

**Keyword search**

- Terms of three or more characters use the FTS5 trigram index. Any exact
  substring matches, including unspaced Japanese.
- Terms of one or two characters use an indexed scan with `LIKE`. This covers
  common two-character Japanese words such as `認証`.
- Step 1 requires every term. If that finds too little, step 2 splits a
  Japanese question where the script changes and accepts chunks that contain
  at least half of the content words. Hiragana runs, mostly particles and
  endings, are dropped.
  `ゲートウェイでJWTの有効期限を検証する方法` becomes `ゲートウェイ`, `jwt`,
  `有効期限`, `検証`, `方法`.

**Semantic search**

- Model: `intfloat/multilingual-e5-small`, 384 dimensions, CPU only.
- One vector per distinct chunk and model. A query scans the vectors in
  memory. This is fast enough for personal archives (tens of thousands of
  chunks).
- E5 scores sit in a narrow band, so a high similarity is not proof of
  relevance. Judge by the snippet.

**Fusion**

Keyword and semantic rankings are merged with Reciprocal Rank Fusion. Title
matches add a small boost. At most two hits come from one conversation, so the
result list stays varied.

## What is indexed

- User and assistant messages.
- ChatGPT: only the branch that ends at `current_node` (the one you saw last).
  Tool calls, tool output, and model reasoning are skipped.
- Claude: `text` blocks and the extracted text of pasted attachments. Thinking,
  tool use, and artifact bodies are skipped.

Not indexed: images, audio, PDFs that were not extracted by the provider, and
any chat newer than your last export.

## Scale

Measured on an 8-core Linux desktop with a synthetic ChatGPT export:

| Step | Result |
|---|---|
| Import 1,000 conversations / 10,000 messages | 0.4 s |
| Database after import (text + FTS index) | 7.4 MB |
| Keyword search over 10,000 messages | about 20 ms |

Embedding is the slow part. Expect roughly 7 chunks per second for full-size
chunks on a desktop CPU, and much faster for short ones. The CLI loads the
model on each semantic search (about 2 s); the MCP server keeps it in memory.

## Limits

- Export formats are not documented by OpenAI or Anthropic. The parsers are
  written from public descriptions and tested with fake exports. If `import`
  reports objects with an unknown shape, the format changed.
- The archive is a snapshot. Re-export and re-import to update it.
- There is no incremental sync, watcher, or background job.
- Semantic search needs about 1.2 GB of RAM after the model loads.
- A large history can take an hour or more to embed the first time. Keyword
  search works immediately after import.
- The database is a plain SQLite file. It is not encrypted. Use full-disk
  encryption if the archive matters.
- `forget` removes rows but does not shrink the file immediately. SQLite reuses
  the free pages, and `VACUUM` reclaims them explicitly.
- `chatrag` never deletes anything on the provider. That stays a manual step.

## Development

```sh
cargo fmt --check
cargo clippy --no-default-features -- -D warnings
cargo test --no-default-features   # no model download
cargo test                         # also builds the ONNX backend
```

The end-to-end tests run the real binary against small fake exports in
`tests/fixtures`.

## License

MIT. See [LICENSE](LICENSE).
