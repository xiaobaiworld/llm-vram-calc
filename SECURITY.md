# Security Policy (`llm-vram-calc`)

## Security Design

- **Zero runtime dependencies**: `"dependencies": {}` ensures no transitive runtime packages execute in your environment.
- **Strict pre-default input validation**: Public JS APIs, CLI subcommands, and MCP tools reject `NaN`, `Infinity`, `-Infinity`, `vramGiB < 0.25`, non-boolean flags, non-string identifiers, unknown object keys, duplicate or cross-command CLI flags, invalid `ModelSpec` overrides, and malformed JSON before defaults or arithmetic execute.
- **Hardened JSON-RPC 2.0 / MCP envelope handling**: The local `stdio` MCP server enforces `additionalProperties: false` on tool inputs, rejects invalid request `id` values (`null`, booleans, objects, arrays, or `> 1,024` UTF-8 bytes) without reflecting them (`-32600`), validates required `initialize` fields (`protocolVersion`, `capabilities`, `clientInfo`), returns `-32602` on invalid params, `-32601` on unknown methods or tools, `-32700` on JSON parse errors, and enforces a 4 MiB UTF-8 wire byte ceiling across ALL outgoing frames at the final serialization boundary.
- **No dynamic code execution or network access**: No `eval`, `Function`, shell command spawning, disk writes, or network sockets.
- **Bounded file read in CLI**: `validate-report <path>` verifies the target is a regular file and enforces a 2 MiB size ceiling before parsing JSON.

## Supported Versions

Security fixes apply to the latest `0.x` release on the `main` branch.

## Reporting a Vulnerability

If you discover a security issue in `llm-vram-calc`, please open a private security advisory on GitHub at:

`https://github.com/xiaobaiworld/llm-vram-calc/security/advisories/new`

Please include reproduction steps, Node.js version, and minimal input payload. Avoid posting unpatched exploit details in public issues.
