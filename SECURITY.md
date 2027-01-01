# Security Policy (`llm-vram-calc`)

## Security Design

- **Zero runtime dependencies**: `"dependencies": {}` ensures no transitive runtime packages execute in your environment.
- **Strict input validation**: All public APIs, CLI flags, and MCP tool arguments reject `NaN`, `Infinity`, `-Infinity`, non-positive VRAM/parameter counts, out-of-range dimensions, unexpected object keys, and malformed JSON.
- **Strict JSON-RPC 2.0 error handling**: The local `stdio` MCP server enforces `additionalProperties: false` on tool inputs, returns `-32602` on invalid parameters, `-32601` on unknown methods or tools, `-32700` on JSON parse errors, and enforces a 4 MiB maximum wire response budget.
- **No dynamic code execution**: No `eval`, `Function`, shell command spawning, or network sockets.
- **Bounded file read in CLI**: `validate-report <path>` verifies the target is a regular file and enforces a 2 MiB size ceiling before parsing JSON.

## Supported Versions

Security fixes apply to the latest `0.x` release on the `main` branch.

## Reporting a Vulnerability

If you discover a security issue in `llm-vram-calc`, please open a private security advisory on GitHub at:

`https://github.com/xiaobaiworld/llm-vram-calc/security/advisories/new`

Please include reproduction steps, Node.js version, and minimal input payload. Avoid posting unpatched exploit details in public issues.
