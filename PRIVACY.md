# Privacy Policy (`llm-vram-calc`)

`llm-vram-calc` is a 100% local, offline computation package, CLI, and `stdio` MCP server.

## Data Collection & Network Access

- **Zero network requests**: The library, CLI, and local MCP server make no HTTP, DNS, telemetry, or analytics calls.
- **Zero disk writes**: Neither `estimate`, `fit`, `validate-report`, nor the `mcp` server writes files, caches, or logs to disk.
- **Read-only CLI exception**: `llm-vram-calc validate-report <path>` reads only the single JSON file explicitly passed on the command line (capped at 2 MiB) to validate it locally in memory.
- **Zero runtime dependencies**: `"dependencies": {}` eliminates third-party runtime telemetry or supply-chain network hooks.

## MCP Boundary

When running `llm-vram-calc mcp` under an MCP host (such as Claude Desktop, Cursor, or another IDE), all memory sizing calculations execute locally inside your machine over `stdin`/`stdout`. Any prompts or tool outputs you share with a cloud LLM provider remain governed by your MCP host and LLM provider's privacy terms.
