#!/usr/bin/env python3
"""Check the chatrag MCP server with the official MCP Python SDK.

It talks to the server in both protocol eras:
  1. legacy: the `initialize` handshake (protocol 2025-11-25 and earlier)
  2. modern: stateless requests after `server/discover` (2026-07-28)

Setup:  pip install "mcp>=2"
Usage:  python scripts/mcp_check.py path/to/chatrag [--home DIR]

Import some chats first, so the search has data.
"""

import argparse
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def run(era: str, command: str, args: list[str]) -> None:
    params = StdioServerParameters(command=command, args=args)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            if era == "legacy":
                result = await session.initialize()
                print(f"[{era}] negotiated protocol: {result.protocol_version}")
            else:
                result = await session.discover()
                print(f"[{era}] supported versions: {result.supported_versions}")
            print(f"[{era}] session protocol: {session.protocol_version}")

            tools = await session.list_tools()
            names = [t.name for t in tools.tools]
            print(f"[{era}] tools: {names}")
            assert names == ["search_chats", "read_chat", "list_chats"], names

            listed = await session.call_tool("list_chats", {"limit": 3})
            assert not listed.is_error, listed
            print(f"[{era}] list_chats:\n{listed.content[0].text}")

            found = await session.call_tool("search_chats", {"query": "認証", "mode": "keyword", "limit": 2})
            assert not found.is_error, found
            print(f"[{era}] search_chats:\n{found.content[0].text}")

            bad = await session.call_tool("read_chat", {"conversation_id": 999999})
            assert bad.is_error, bad
            print(f"[{era}] read_chat with a bad id -> tool error, as expected")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    parser.add_argument("--home")
    opts = parser.parse_args()
    args = (["--home", opts.home] if opts.home else []) + ["mcp"]
    for era in ("legacy", "modern"):
        asyncio.run(run(era, opts.binary, args))
    print("OK")


if __name__ == "__main__":
    sys.exit(main())
