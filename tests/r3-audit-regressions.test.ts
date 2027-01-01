import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { resolve } from "node:path";
import { describe, it } from "node:test";
import {
  evaluateRuntimeCompatibility,
  STARTER_MODELS,
  ValidationError,
} from "../src/index.js";

const BIN_CLI = resolve(process.cwd(), "bin/llm-vram-calc.js");
const BIN_MCP = resolve(process.cwd(), "bin/llm-vram-calc-mcp.js");

function runStdio(
  bin: string,
  args: string[],
  lines: string[],
): Promise<{ stdout: string; stderr: string; exitCode: number | null }> {
  return new Promise((res, rej) => {
    const child = spawn(process.execPath, [bin, ...args], {
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (d: string) => {
      stdout += d;
    });
    child.stderr.on("data", (d: string) => {
      stderr += d;
    });
    child.on("error", rej);
    child.on("close", (exitCode) => res({ stdout, stderr, exitCode }));
    for (const line of lines) {
      child.stdin.write(`${line}\n`);
    }
    child.stdin.end();
  });
}

describe("Codex R3 Audit Regressions — Items H & B", () => {
  it("Item H (P1): MCP accepts plain-object _meta on request params across all 3 protocol versions and both bins while keeping cursor & tool-arg checks strict", async () => {
    const versions = ["2025-06-18", "2025-03-26", "2024-11-05"] as const;

    for (const [bin, args] of [
      [BIN_CLI, ["mcp"]],
      [BIN_MCP, []],
    ] as const) {
      for (const version of versions) {
        const lines = [
          JSON.stringify({
            jsonrpc: "2.0",
            id: 1,
            method: "initialize",
            params: {
              protocolVersion: version,
              capabilities: {},
              clientInfo: { name: "audit", version: "1" },
              _meta: { progressToken: "init-p" },
            },
          }),
          JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }),
          JSON.stringify({
            jsonrpc: "2.0",
            id: 2,
            method: "tools/list",
            params: { _meta: { progressToken: "p" } },
          }),
          JSON.stringify({
            jsonrpc: "2.0",
            id: 3,
            method: "tools/list",
            params: { cursor: "next", _meta: {} },
          }),
          JSON.stringify({
            jsonrpc: "2.0",
            id: 4,
            method: "tools/list",
            params: { cursor: 123 },
          }),
          JSON.stringify({
            jsonrpc: "2.0",
            id: 5,
            method: "tools/list",
            params: { _meta: "invalid" },
          }),
          JSON.stringify({
            jsonrpc: "2.0",
            id: 6,
            method: "tools/call",
            params: {
              name: "estimate_vram",
              arguments: { model: "qwen-3-32b" },
              _meta: { progressToken: 42 },
            },
          }),
          JSON.stringify({
            jsonrpc: "2.0",
            id: 7,
            method: "tools/call",
            params: {
              name: "estimate_vram",
              arguments: { model: "qwen-3-32b", _meta: {} },
            },
          }),
          JSON.stringify({
            jsonrpc: "2.0",
            id: 8,
            method: "ping",
            params: { _meta: { progressToken: "ping-1" } },
          }),
          JSON.stringify({
            jsonrpc: "2.0",
            id: 9,
            method: "ping",
            params: { _meta: [] },
          }),
        ];

        const { stdout, stderr, exitCode } = await runStdio(bin, [...args], lines);
        assert.equal(exitCode, 0, `${bin} ${version} failed: ${stderr}`);
        assert.equal(stderr, "");

        const frames = stdout
          .trim()
          .split("\n")
          .map((l) => JSON.parse(l) as { id: number; result?: { tools?: unknown[]; structuredContent?: unknown }; error?: { code: number } });
        assert.equal(frames.length, 9);

        // id 1: initialize with _meta succeeds
        assert.equal(frames[0]!.id, 1);
        assert.ok(frames[0]!.result);
        // id 2: tools/list with _meta returns all 3 tools
        assert.equal(frames[1]!.id, 2);
        assert.equal(frames[1]!.result?.tools?.length, 3);
        // id 3: tools/list with string cursor + _meta returns all 3 tools
        assert.equal(frames[2]!.id, 3);
        assert.equal(frames[2]!.result?.tools?.length, 3);
        // id 4: numeric cursor rejected (-32602)
        assert.equal(frames[3]!.id, 4);
        assert.equal(frames[3]!.error?.code, -32602);
        // id 5: non-object _meta rejected (-32602)
        assert.equal(frames[4]!.id, 5);
        assert.equal(frames[4]!.error?.code, -32602);
        // id 6: tools/call with request-level _meta succeeds
        assert.equal(frames[5]!.id, 6);
        assert.ok(frames[5]!.result?.structuredContent);
        // id 7: tool arguments still reject unknown _meta key (-32602)
        assert.equal(frames[6]!.id, 7);
        assert.equal(frames[6]!.error?.code, -32602);
        // id 8: ping with object _meta succeeds
        assert.equal(frames[7]!.id, 8);
        assert.ok(frames[7]!.result);
        // id 9: ping with array _meta rejected (-32602)
        assert.equal(frames[8]!.id, 9);
        assert.equal(frames[8]!.error?.code, -32602);
      }
    }
  });

  it("Item B (P1): evaluateRuntimeCompatibility rejects unknown keys such as typos and nested hardware objects", () => {
    const base = {
      model: STARTER_MODELS[0]!,
      runtime: "trt" as const,
      quant: "fp8" as const,
      kvQuant: "fp16" as const,
    };

    // Valid unified: true returns supported: false
    const validAppleTrt = evaluateRuntimeCompatibility({ ...base, unified: true });
    assert.equal(validAppleTrt.supported, false);
    assert.equal(validAppleTrt.platformCompatible, false);

    // Unknown keys MUST throw ValidationError
    for (const extra of [{ unifed: true }, { hardware: { unified: true } }, { unknown: true }]) {
      assert.throws(
        () =>
          evaluateRuntimeCompatibility({
            ...base,
            ...extra,
          } as unknown as Parameters<typeof evaluateRuntimeCompatibility>[0]),
        ValidationError,
        `expected ValidationError for ${JSON.stringify(extra)}`,
      );
    }
  });
});
