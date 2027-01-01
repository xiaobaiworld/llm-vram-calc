import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { describe, it } from "node:test";
import { runCli } from "../src/cli.js";
import { validateSizingReport } from "../src/index.js";
import { createMcpServer, MCP_TOOLS } from "../src/mcp.js";

const BIN_PATH = resolve(process.cwd(), "bin/llm-vram-calc.js");
const SAMPLE_REPORT_PATH = resolve(process.cwd(), "examples/sample.vram-report.json");

function sendStdioLines(
  command: string,
  args: string[],
  lines: string[],
): Promise<{ stdout: string; stderr: string; exitCode: number | null }> {
  return new Promise((resolvePromise, reject) => {
    const child = spawn(command, args, {
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk: string) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk: string) => {
      stderr += chunk;
    });
    child.on("error", reject);
    child.on("close", (exitCode) => {
      resolvePromise({ stdout, stderr, exitCode });
    });
    for (const line of lines) {
      child.stdin.write(`${line}\n`);
    }
    child.stdin.end();
  });
}

describe("CLI (bin/llm-vram-calc.js)", () => {
  it("runs estimate, fit, models, and validate-report cleanly via CLI binary", () => {
    const estRaw = execFileSync(
      process.execPath,
      [
        BIN_PATH,
        "estimate",
        "--model",
        "qwen-3-32b",
        "--quant",
        "q4_k_m",
        "--context",
        "8192",
        "--vram",
        "24",
        "--json",
      ],
      { encoding: "utf8" },
    );
    const est = JSON.parse(estRaw) as {
      model: { id: string };
      breakdown: { totalVramGiB: number };
      hardwareFit: { verdict: string };
    };
    assert.equal(est.model.id, "qwen-3-32b");
    assert.equal(est.hardwareFit.verdict, "tight");
    assert.ok(est.breakdown.totalVramGiB > 21.5 && est.breakdown.totalVramGiB < 22.5);

    // Custom model via CLI flags
    const customRaw = execFileSync(
      process.execPath,
      [
        BIN_PATH,
        "estimate",
        "--params-b",
        "14.8",
        "--layers",
        "40",
        "--heads",
        "40",
        "--kv-heads",
        "8",
        "--head-dim",
        "128",
        "--vision-mmproj-gib",
        "0.8",
        "--vision",
        "--vram",
        "16",
        "--report",
      ],
      { encoding: "utf8" },
    );
    const customReport = JSON.parse(customRaw);
    assert.deepEqual(validateSizingReport(customReport), { valid: true, errors: [] });

    // Hardware-first reverse finder via CLI
    const fitRaw = execFileSync(
      process.execPath,
      [
        BIN_PATH,
        "fit",
        "--vram",
        "64",
        "--unified",
        "--context",
        "16384",
        "--kv-quant",
        "fp8",
        "--json",
      ],
      { encoding: "utf8" },
    );
    const fit = JSON.parse(fitRaw) as {
      hardware: { capacity: { effectiveUsableGiB: number } };
      config: { effectiveKvQuant: string; kvNormalizedFromFp8: boolean };
    };
    assert.equal(fit.hardware.capacity.effectiveUsableGiB, 48);
    assert.equal(fit.config.effectiveKvQuant, "q8_0");
    assert.equal(fit.config.kvNormalizedFromFp8, true);

    // Validate bundled sample report
    const valOut = execFileSync(
      process.execPath,
      [BIN_PATH, "validate-report", SAMPLE_REPORT_PATH, "--json"],
      { encoding: "utf8" },
    );
    assert.deepEqual(JSON.parse(valOut), { valid: true, errors: [] });
  });

  it("rejects invalid CLI flags, non-finite VRAM, and invalid report files with exit code 1", () => {
    const capture = (argv: string[]) => {
      let stdout = "";
      let stderr = "";
      const code = runCli(argv, {
        stdout: (s) => {
          stdout += s;
        },
        stderr: (s) => {
          stderr += s;
        },
      });
      return { code, stdout, stderr };
    };

    assert.equal(capture(["estimate", "--model", "qwen-3-32b", "--vram", "NaN"]).code, 1);
    assert.equal(capture(["estimate", "--model", "qwen-3-32b", "--vram", "-24"]).code, 1);
    assert.equal(capture(["estimate", "--model", "qwen-3-32b", "--vram", "Infinity"]).code, 1);
    assert.equal(capture(["fit", "--vram", "64", "--unified", "--gpus", "2"]).code, 1);
    assert.equal(capture(["estimate", "--unknown-flag"]).code, 1);
    assert.equal(capture(["unknown-subcommand"]).code, 1);

    const tmpDir = mkdtempSync(join(tmpdir(), "llm-vram-calc-test-"));
    try {
      const badJsonPath = join(tmpDir, "bad.vram-report.json");
      writeFileSync(badJsonPath, '{"schemaVersion":"9.9.9","tool":"wrong"}', "utf8");
      const badRes = capture(["validate-report", badJsonPath]);
      assert.equal(badRes.code, 1);
      assert.ok(badRes.stderr.includes("INVALID"));

      const syntaxErrPath = join(tmpDir, "broken.json");
      writeFileSync(syntaxErrPath, "{not valid json", "utf8");
      const synRes = capture(["validate-report", syntaxErrPath]);
      assert.equal(synRes.code, 1);
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe("Local Stdio MCP Server (src/mcp.ts)", () => {
  it("handles initialize, tools/list, all 3 tools, and strict JSON-RPC error codes (-32602 / -32601 / -32600)", () => {
    const server = createMcpServer();

    // Initialize
    const init = server.handlePayload({
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
      params: {
        protocolVersion: "2025-03-26",
        capabilities: {},
        clientInfo: { name: "test-client", version: "1.0.0" },
      },
    }) as { result: { protocolVersion: string; serverInfo: { name: string } } };
    assert.equal(init.result.protocolVersion, "2025-03-26");
    assert.equal(init.result.serverInfo.name, "llm-vram-calc");

    // Notification returns null
    const notif = server.handlePayload({
      jsonrpc: "2.0",
      method: "notifications/initialized",
    });
    assert.equal(notif, null);

    // tools/list exposes exact 3 tools
    const list = server.handlePayload({
      jsonrpc: "2.0",
      id: 2,
      method: "tools/list",
    }) as { result: { tools: typeof MCP_TOOLS } };
    assert.deepEqual(
      list.result.tools.map((t) => t.name),
      ["estimate_vram", "find_fitting_models", "build_sizing_report"],
    );

    // estimate_vram
    const est = server.handlePayload({
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: {
        name: "estimate_vram",
        arguments: {
          model: "gemma-3-27b",
          quant: "q4_k_m",
          contextLength: 16384,
          includeVision: true,
          hardware: { vramGiB: 24 },
        },
      },
    }) as { result: { isError: boolean; structuredContent: { breakdown: { visionEnabled: boolean } } } };
    assert.equal(est.result.isError, false);
    assert.equal(est.result.structuredContent.breakdown.visionEnabled, true);

    // find_fitting_models
    const find = server.handlePayload({
      jsonrpc: "2.0",
      id: 4,
      method: "tools/call",
      params: {
        name: "find_fitting_models",
        arguments: {
          hardware: { vramGiB: 24, gpus: 2, interconnect: "pcie" },
          contextLength: 8192,
        },
      },
    }) as { result: { structuredContent: { hardware: { capacity: { effectiveUsableGiB: number } } } } };
    assert.equal(find.result.structuredContent.hardware.capacity.effectiveUsableGiB, 46.49);

    // build_sizing_report validates strictly against Draft-07 schema
    const rep = server.handlePayload({
      jsonrpc: "2.0",
      id: 5,
      method: "tools/call",
      params: {
        name: "build_sizing_report",
        arguments: {
          model: "llama-3.3-70b",
          quant: "q4_k_m",
          contextLength: 8192,
          hardware: { vramGiB: 24, gpus: 2, interconnect: "pcie" },
        },
      },
    }) as { result: { structuredContent: unknown } };
    assert.deepEqual(validateSizingReport(rep.result.structuredContent), {
      valid: true,
      errors: [],
    });

    // Strict JSON-RPC error codes:
    // -32601 on unknown method
    const badMethod = server.handlePayload({
      jsonrpc: "2.0",
      id: 10,
      method: "nonexistent/method",
    }) as { error: { code: number } };
    assert.equal(badMethod.error.code, -32601);

    // -32601 on unknown tool
    const badTool = server.handlePayload({
      jsonrpc: "2.0",
      id: 11,
      method: "tools/call",
      params: { name: "delete_everything", arguments: {} },
    }) as { error: { code: number } };
    assert.equal(badTool.error.code, -32601);

    // -32602 on invalid params (unexpected key, negative VRAM, missing hardware, unified + gpus=2)
    const invalidCases = [
      {
        name: "estimate_vram",
        arguments: { model: "qwen-3-32b", extraKey: true },
      },
      {
        name: "estimate_vram",
        arguments: { model: "qwen-3-32b", hardware: { vramGiB: -8 } },
      },
      {
        name: "find_fitting_models",
        arguments: {},
      },
      {
        name: "find_fitting_models",
        arguments: { hardware: { vramGiB: 64, unified: true, gpus: 2 } },
      },
      {
        name: "build_sizing_report",
        arguments: { model: "unknown-model", hardware: { vramGiB: 24 } },
      },
    ];
    for (const tc of invalidCases) {
      const errResp = server.handlePayload({
        jsonrpc: "2.0",
        id: 12,
        method: "tools/call",
        params: tc,
      }) as { error: { code: number } };
      assert.equal(errResp.error.code, -32602, `expected -32602 for ${JSON.stringify(tc)}`);
    }

    // Batching rejected under 2025-06-18
    const server202506 = createMcpServer();
    server202506.handlePayload({
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
      params: {
        protocolVersion: "2025-06-18",
        capabilities: {},
        clientInfo: { name: "test-client", version: "1.0.0" },
      },
    });
    const batchErr = server202506.handlePayload([
      { jsonrpc: "2.0", id: 2, method: "ping" },
    ]) as { error: { code: number } };
    assert.equal(batchErr.error.code, -32600);
  });

  it("runs clean zero-stdout-pollution stdio JSON-RPC session via 'bin/llm-vram-calc.js mcp'", async () => {
    const { stdout, stderr, exitCode } = await sendStdioLines(
      process.execPath,
      [BIN_PATH, "mcp"],
      [
        JSON.stringify({
          jsonrpc: "2.0",
          id: 1,
          method: "initialize",
          params: {
            protocolVersion: "2025-03-26",
            capabilities: {},
            clientInfo: { name: "test-client", version: "1.0.0" },
          },
        }),
        JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }),
        JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list" }),
        JSON.stringify({
          jsonrpc: "2.0",
          id: 3,
          method: "tools/call",
          params: {
            name: "estimate_vram",
            arguments: { model: "llama-3.1-8b", hardware: { vramGiB: 12 } },
          },
        }),
        "not-valid-json",
        JSON.stringify({
          jsonrpc: "2.0",
          id: 4,
          method: "tools/call",
          params: { name: "unknown_tool", arguments: {} },
        }),
      ],
    );

    assert.equal(exitCode, 0);
    assert.equal(stderr, "");

    const lines = stdout.trim().split("\n");
    // 5 responses expected (notifications/initialized emits nothing)
    assert.equal(lines.length, 5);
    const parsed = lines.map((line) => JSON.parse(line) as Record<string, unknown>);
    assert.equal(parsed[0]!.id, 1);
    assert.equal(parsed[1]!.id, 2);
    assert.equal(parsed[2]!.id, 3);
    assert.equal((parsed[3]!.error as { code: number }).code, -32700);
    assert.equal((parsed[4]!.error as { code: number }).code, -32601);
  });
});
