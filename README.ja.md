# chatrag

ChatGPT と Claude の過去チャットを、手元で検索するためのツールです。Rust 製の
単一バイナリで、アカウント連携もクラウドも使いません。

公式のエクスポートは「残すものを確認する」には使えますが、検索には向いていません。
`chatrag` はエクスポートを取り込んで SQLite のアーカイブを作り、日本語の全文検索と
意味検索を提供します。MCP サーバーとして Claude Code や Codex からも引けます。

- **日本語で使えるキーワード検索**。FTS5 の trigram 索引と、1〜2 文字語のスキャン。
- **CPU だけで動く意味検索**。`intfloat/multilingual-e5-small` を ONNX Runtime で実行。
- **ハイブリッド順位付け**。BM25 とコサイン類似度を RRF で統合。
- **MCP サーバー**。Claude Code / Claude Desktop / Codex / Gemini CLI など。
- **Markdown / JSONL への書き出し**と、条件付きのローカル削除。

データはすべてこのマシンに残ります。ネットワークを使うのは、埋め込みモデルの
初回ダウンロードだけです。

## なぜ作ったか

困りごとは 2 つでした。

1. 公式検索が弱い。タイトルと完全一致は拾えても、「あの話」を思い出しにくい。
2. 要らないチャットを消すのが面倒。個人アカウントには一括削除 API がない。

現実的な手順は、エクスポート → ローカルに索引化 → 残すものを書き出す → サービス側で
消す、です。`chatrag` はこのうちローカル側を担当します。

```text
export zip ──import──> SQLite ──embed──> vectors
                         │
       search / export / MCP <──┘  keyword rank + semantic rank -> one list
```

## インストール

Linux x86_64、macOS arm64（13.4 以降）、Windows x86_64 のビルド済みバイナリを
[Releases](https://github.com/hjosugi/chatrag/releases) に置いています。Linux 版は
glibc 2.39（Ubuntu 24.04）向けです。より古いディストリビューションではソースから
ビルドしてください。

ソースからビルドする場合は、Rust ツールチェーン（<https://rustup.rs>）と C
コンパイラが必要です。

- Debian / Ubuntu: `sudo apt install build-essential`
- Fedora: `sudo dnf install gcc make`
- Arch: `sudo pacman -S --needed base-devel`
- macOS: `xcode-select --install`
- Windows: Visual Studio Build Tools の「C++ によるデスクトップ開発」

```sh
cargo install --git https://github.com/hjosugi/chatrag
```

チェックアウトからビルドする場合:

```sh
git clone https://github.com/hjosugi/chatrag
cd chatrag
cargo build --release
# バイナリ: target/release/chatrag
```

デフォルトのビルドは、初回に ONNX Runtime のバイナリをダウンロードします。
意味検索を外して軽くする場合:

```sh
cargo build --release --no-default-features
```

この場合もキーワード検索・エクスポート・MCP は使えます。

## 使い方

### 1. エクスポートを取得

- **ChatGPT:** Settings → Data controls → Export data。メールでリンクが届きます。
- **Claude:** Settings → Privacy → Export data（Web またはデスクトップ）。

どちらも zip で届きます。解凍せず、そのまま渡してください。

### 2. 取り込む

```sh
chatrag import ~/Downloads/chatgpt-export.zip ~/Downloads/claude-export.zip
```

新しいエクスポートが出るたびに同じコマンドを実行します。変わっていないチャットは
スキップされます。完全なエクスポートを渡したときだけ、`--prune` でサービス側から
消えたチャットをローカルからも削除できます。

```sh
chatrag import --prune ~/Downloads/claude-export.zip
```

### 3. 埋め込む（意味検索を使う場合）

```sh
chatrag embed
```

初回は約 470 MB のモデルをダウンロードします。Ctrl-C で止めても、次回は続きから
再開します。この手順を飛ばしてもキーワード検索は使えます。

### 4. 検索する

```sh
chatrag search 認証 トークン
chatrag search "キャッシュが遅い原因は何だったか"
chatrag search NullPointerException --mode keyword --role user
chatrag search 移行 --provider claude --after 2026-01-01
```

既定は `hybrid` です。`keyword` は完全一致寄りで即座に返ります。`semantic` は
言い回しに強い代わりに、CLI では呼び出しごとにモデルを読み込みます。

### 5. 読む

```sh
chatrag show 42
chatrag show 42 --from 10 --max 5
chatrag list -n 30 --title snowflake
chatrag stats
```

## コマンド

| コマンド | 内容 |
|---|---|
| `import <zip\|dir\|json>...` | ChatGPT / Claude のエクスポートを取り込む。`--prune` で欠けたチャットを削除。 |
| `embed` | 新しいテキストのベクトルを計算。中断しても再開できる。`--limit N` で小分け。 |
| `search <words>` | ハイブリッド検索。`--mode`、`--provider`、`--role`、`--after`、`--before`、`--json`。 |
| `show <id>` | ローカル ID またはサービス側 ID で会話を表示。 |
| `list` | 新しい順に一覧。`--title`、`--provider`、日付。 |
| `export` | Markdown アーカイブまたは JSONL を書き出す。`--out`、`--format`、絞り込み。 |
| `forget` | ローカルのコピーを削除。既定は dry run。`--yes` で実行。 |
| `stats` | DB サイズと件数。 |
| `doctor` | SQLite チェック、孤立行、モデルキャッシュ。 |
| `mcp` | stdio で MCP サーバーを起動。 |

`--home DIR`（または `CHATRAG_HOME`）で DB とモデルの場所を変えられます。
`--model NAME`（または `CHATRAG_MODEL`）で別の fastembed モデルを選べます。

## 古いチャットを消すとき

`chatrag` は ChatGPT / Claude 側のチャットを削除しません。エクスポートは読み取り
専用で、個人アカウントには一括削除 API がないためです。代わりに、消しても困らない
状態を作ります。

```sh
# 1. 残したいものを読める形で書き出す
chatrag export --out ~/chat-archive

# 2. 中身を確認する
ls ~/chat-archive
open ~/chat-archive/index.md

# 3. サービス側で削除する
#    Claude: claude.ai/recents → ⋮ → Select → 選択 → Delete
#    ChatGPT: 1 件ずつ削除、または Settings → Data controls → Delete all

# 4. ローカルのコピーも消す（まず dry run）
chatrag forget --provider claude --before 2025-01-01
chatrag forget --provider claude --before 2025-01-01 --yes
chatrag forget --all --yes
```

JSONL は 1 行 1 会話の取り出し形式で、別ツールに食わせるためのものです。
`chatrag` に再取り込みする形式ではありません。

サービス側に残っているチャットを `forget` しても、次の `import` で戻ります。
DB は渡されたエクスポートを素直に反映する、という設計です。

## エージェントから使う（MCP）

stdio の MCP サーバーです。`2026-07-28` のステートレス仕様（`server/discover`、
リクエストごとの `_meta`）と、従来の `initialize` ハンドシェイクの両方に対応します。
ツールはすべて読み取り専用です。

| ツール | 用途 |
|---|---|
| `search_chats` | `conversation_id` とメッセージ番号付きのスニペットを返す。 |
| `read_chat` | ヒットした前後のメッセージを読む。 |
| `list_chats` | 日付やタイトルで一覧する。 |

Claude Code:

```sh
claude mcp add --scope user chatrag -- /full/path/to/chatrag mcp
```

Claude Desktop（`claude_desktop_config.json`）:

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

Codex（`~/.codex/config.toml`）:

```toml
[mcp_servers.chatrag]
command = "/full/path/to/chatrag"
args = ["mcp"]
```

Gemini CLI（`~/.gemini/settings.json`）:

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

MCP サーバーは最初の検索後にモデルをメモリに保持するので、起動中は
ハイブリッド検索が速いままです。

## ファイルの場所

| OS | ホームディレクトリ |
|---|---|
| Linux | `$XDG_DATA_HOME/chatrag` または `~/.local/share/chatrag` |
| macOS | `~/Library/Application Support/chatrag` |
| Windows | `%LOCALAPPDATA%\chatrag` |

`chatrag.db` と `models/` が入ります。ディレクトリごと消せば元に戻せます。
`CHATRAG_HOME` または `--home` で移動できます。

## 検索の仕組み

テキストは NFKC で正規化して小文字にします。`ＡＷＳ` は `aws` に、半角カナは
全角カナに寄ります。

**キーワード検索**

- 3 文字以上の語は FTS5 の trigram 索引。空白のない日本語でも、任意の部分文字列が
  一致します。
- 1〜2 文字の語は `LIKE` のスキャン。`認証` のような 2 文字語を拾うためです。
- まず全語の AND。足りなければ、日本語の質問を文字種の変わり目で分割し、内容語の
  半分以上を含むチャンクを拾います。ひらがなの連続（助詞・語尾）は落とします。
  `ゲートウェイでJWTの有効期限を検証する方法` は `ゲートウェイ`、`jwt`、
  `有効期限`、`検証`、`方法` になります。

**意味検索**

- モデルは `intfloat/multilingual-e5-small`、384 次元、CPU のみ。
- チャンクとモデルごとに 1 ベクトル。クエリ時に全ベクトルをメモリ上で走査します。
  個人用途（数万チャンク）なら十分速い範囲です。
- E5 のスコアは狭い範囲に集まるので、類似度が高い＝関連する、とは限りません。
  スニペットで判断してください。

**統合**

キーワードと意味検索の順位を Reciprocal Rank Fusion で統合します。タイトル一致は
少しだけ加点します。1 会話から最大 2 件に抑えるので、結果が同じ会話で埋まりません。

## 索引されるもの

- ユーザーとアシスタントのメッセージ。
- ChatGPT: `current_node` に至る枝（最後に見た会話）だけ。ツール呼び出し、ツール
  出力、モデルの推論は除外。
- Claude: `text` ブロックと、貼り付けた添付ファイルの抽出テキスト。Thinking、
  ツール使用、Artifact の中身は除外。

画像、音声、プロバイダーが抽出しなかった PDF、最後のエクスポートより新しい
チャットは索引されません。

## 規模の目安

8 コアの Linux デスクトップで、合成した ChatGPT エクスポートを使って測定:

| 手順 | 結果 |
|---|---|
| 1,000 会話 / 10,000 メッセージの取り込み | 0.4 秒 |
| 取り込み後の DB（本文 + FTS 索引） | 7.4 MB |
| 10,000 メッセージに対するキーワード検索 | 約 20 ms |

時間がかかるのは埋め込みです。デスクトップ CPU で、満杯のチャンクなら毎秒 7 件
程度、短いチャンクならもっと速い見込みです。CLI の意味検索は呼び出しごとにモデルを
読み込みます（約 2 秒）。MCP サーバーはメモリに保持します。

## 制限

- エクスポート形式は OpenAI / Anthropic が文書化していません。パーサーは公開情報と
  偽のエクスポートで書いています。`import` が unknown shape を報告したら、形式が
  変わっています。
- アーカイブはスナップショットです。更新には再エクスポートと再インポートが必要です。
- 差分同期、ファイル監視、バックグラウンド処理はありません。
- 意味検索はモデル読み込み後に約 1.2 GB のメモリを使います。
- 履歴が大きいと、初回の埋め込みに 1 時間以上かかることがあります。キーワード検索は
  取り込み直後から使えます。
- DB は暗号化されていない素の SQLite ファイルです。アーカイブを守りたい場合は
  ディスク全体の暗号化を使ってください。
- `forget` は行を消しますが、ファイルサイズはすぐには減りません。SQLite は空き
  ページを再利用します。明示的に回収するには `VACUUM` を実行します。
- `chatrag` はサービス側の削除を一切行いません。そこは手動のままです。

## 開発

```sh
cargo fmt --check
cargo clippy --no-default-features -- -D warnings
cargo test --no-default-features   # モデル DL なし
cargo test                         # ONNX バックエンドもビルド
```

E2E テストは `tests/fixtures` の小さな偽エクスポートに対して、実バイナリを実行します。

### macOS arm64 のリンクエラー

上流の `ort-sys` の都合で、意味検索付きビルドが
`Undefined symbols: ___isPlatformVersionAtLeast` で失敗することがあります。
compiler-rt を明示してください。

```sh
RUSTFLAGS="-C link-arg=$(clang --print-resource-dir)/lib/darwin/libclang_rt.osx.a" \
  cargo build --release
```

キーワード専用ビルド（`--no-default-features`）は影響を受けません。

## ライセンス

MIT。[LICENSE](LICENSE) を参照してください。
