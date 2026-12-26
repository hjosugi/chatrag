# Changelog

## 0.1.1-alpha.1 — 2026-12-26

- Note the glibc baseline of the Linux release binary.

## 0.1.0 — 2026-12-05

First public release.

- Import ChatGPT and Claude data exports (zip, folder, or JSON).
- SQLite FTS5 keyword search with trigram matching and a short-term fallback
  for Japanese.
- Local semantic search with `intfloat/multilingual-e5-small` through ONNX
  Runtime, fused with BM25 using Reciprocal Rank Fusion.
- MCP stdio server supporting the stateless 2026-07-28 protocol and the legacy
  `initialize` handshake.
- Markdown and JSONL export, plus filtered local deletion.
- `doctor`, `stats`, incremental imports, and `--prune`.
- Keyword-only build with `--no-default-features`.
