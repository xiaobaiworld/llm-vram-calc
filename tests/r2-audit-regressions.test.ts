import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "node:test";
import { runCli } from "../src/cli.js";
import {
  buildSizingReport,
  estimateVram,
  evaluateRuntimeCompatibility,
  findFittingModels,
  findRequiredGpus,
  isValidRfc3339DateTime,
  STARTER_MODELS,
  validateSizingReport,
  ValidationError,
} from "../src/index.js";
import { createMcpServer } from "../src/mcp.js";

const BIN_CLI = resolve(process.cwd(), "bin/llm-vram-calc.js");
const BIN_MCP = resolve(process.cwd(), "bin/llm-vram-calc-mcp.js");
const SAMPLE_PATH = resolve(process.cwd(), "examples/sample.vram-report.json");
const sample = JSON.parse(readFileSync(SAMPLE_PATH, "utf8")) as Record<string, unknown>;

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

describe("Codex R2 Audit Regressions — Items A through G", () => {
  it("Item A (P0): rejects Apple Silicon + Blackwell NVFP4 and blocks TRT on Apple Silicon across API, CLI, and MCP", () => {
    // Contradictory unified + supportsNvfp4 rejected everywhere
    assert.throws(
      () =>
        estimateVram({
          model: "qwen-3-32b",
          hardware: { vramGiB: 32, unified: true, supportsNvfp4: true },
        }),
      ValidationError,
    );
    assert.throws(
      () =>
        findFittingModels({
          hardware: { vramGiB: 32, unified: true, supportsNvfp4: true },
          runtime: "trt",
        }),
      ValidationError,
    );
    assert.equal(
      runCli(["fit", "--runtime", "trt", "--vram", "32", "--unified", "--nvfp4"], {
        stdout: () => {},
        stderr: () => {},
      }),
      1,
    );

    // Apple Silicon + TRT in estimateVram & buildSizingReport: capacity-only, runtimeCompatible=false, warning emitted
    const est = estimateVram({
      model: "qwen-3-32b",
      quant: "fp8",
      runtime: "trt",
      hardware: { vramGiB: 64, unified: true },
    });
    assert.equal(est.runtimeCompatibility.platformCompatible, false);
    assert.equal(est.runtimeCompatibility.supported, false);
    assert.ok(est.warnings.some((w) => w.startsWith("INCOMPATIBLE_PLATFORM_RUNTIME:")));
    assert.ok(est.hardwareFit?.verdictLabel.includes("Capacity Only"));

    const report = buildSizingReport({
      model: "qwen-3-32b",
      quant: "fp8",
      runtime: "trt",
      hardware: { vramGiB: 64, unified: true },
    });
    assert.equal(report.evaluation.runtimeCompatible, false);
    assert.ok(report.warnings.some((w) => w.startsWith("INCOMPATIBLE_PLATFORM_RUNTIME:")));
    assert.deepEqual(validateSizingReport(report), { valid: true, errors: [] });

    // Apple Silicon + TRT in findFittingModels: ZERO runnable candidates
    const finder = findFittingModels({
      hardware: { vramGiB: 64, unified: true },
      runtime: "trt",
    });
    assert.equal(finder.counts.comfortable, 0);
    assert.equal(finder.counts.tight, 0);
    assert.equal(finder.counts.unsupported, STARTER_MODELS.length);
    assert.ok(finder.warnings.some((w) => w.startsWith("INCOMPATIBLE_PLATFORM_RUNTIME:")));
    assert.ok(finder.matches.every((m) => m.tier === "unsupported" && m.recommendedQuant === null));
    assert.ok(finder.matches.every((m) => !m.fitNote.includes("Runs full-GPU")));

    // MCP tools also agree
    const server = createMcpServer();
    const mcpUnifiedNvfp4 = server.handlePayload({
      jsonrpc: "2.0",
      id: 1,
      method: "tools/call",
      params: {
        name: "find_fitting_models",
        arguments: {
          hardware: { vramGiB: 32, unified: true, supportsNvfp4: true },
          runtime: "trt",
        },
      },
    }) as { error: { code: number } };
    assert.equal(mcpUnifiedNvfp4.error.code, -32602);

    const mcpAppleTrt = server.handlePayload({
      jsonrpc: "2.0",
      id: 2,
      method: "tools/call",
      params: {
        name: "find_fitting_models",
        arguments: {
          hardware: { vramGiB: 64, unified: true },
          runtime: "trt",
        },
      },
    }) as { result: { structuredContent: { counts: { comfortable: number; tight: number; unsupported: number } } } };
    assert.equal(mcpAppleTrt.result.structuredContent.counts.comfortable, 0);
    assert.equal(mcpAppleTrt.result.structuredContent.counts.tight, 0);
    assert.equal(mcpAppleTrt.result.structuredContent.counts.unsupported, 12);
  });

  it("Item B (P1): validates exported helpers, full ModelSpec metadata, and raw untrimmed MCP strings", () => {
    const baseModel = STARTER_MODELS[0]!;
    // evaluateRuntimeCompatibility validates enum arguments
    assert.throws(
      () =>
        evaluateRuntimeCompatibility({
          model: baseModel,
          runtime: "bad" as "ollama",
          quant: "bad" as "fp16",
          kvQuant: "bad" as "fp16",
        }),
      ValidationError,
    );

    // findRequiredGpus validates maxCards as safe integer in 1..64
    assert.throws(() => findRequiredGpus({ vramGiB: 24 }, 25, Number.NaN), ValidationError);
    assert.throws(() => findRequiredGpus({ vramGiB: 24 }, 25, 1.9), ValidationError);
    assert.throws(() => findRequiredGpus({ vramGiB: 24 }, 25, 0), ValidationError);
    assert.throws(() => findRequiredGpus({ vramGiB: 24 }, 25, 65), ValidationError);

    // findFittingModels({ models }) rejects unknown keys and bad metadata fields
    const badSpecs = [
      { ...baseModel, foo: true },
      { ...baseModel, shortName: 0 },
      { ...baseModel, family: 42 },
      { ...baseModel, hfRepo: 12 },
      { ...baseModel, notes: 123 },
      {
        ...baseModel,
        vision: {
          mmprojFileGib: 1,
          visionActivationGib: 0,
          tokensPerImage: 0,
          encoderName: "ViT",
          extra: 1,
        },
      },
      { ...baseModel, useCases: [1] },
    ];
    for (const spec of badSpecs) {
      assert.throws(
        () =>
          findFittingModels({
            hardware: { vramGiB: 24 },
            models: [spec as unknown as typeof baseModel],
          }),
        ValidationError,
        `should reject bad ModelSpec: ${JSON.stringify(spec)}`,
      );
    }

    // Raw untrimmed wire values rejected BEFORE trimming in both JS API and MCP
    const server = createMcpServer();
    const paddedModel = server.handlePayload({
      jsonrpc: "2.0",
      id: 10,
      method: "tools/call",
      params: {
        name: "estimate_vram",
        arguments: { model: " qwen-3-32b" },
      },
    }) as { error: { code: number } };
    assert.equal(paddedModel.error.code, -32602);

    const paddedName = server.handlePayload({
      jsonrpc: "2.0",
      id: 11,
      method: "tools/call",
      params: {
        name: "estimate_vram",
        arguments: {
          model: "qwen-3-32b",
          hardware: { vramGiB: 24, name: ` ${"a".repeat(120)}` },
        },
      },
    }) as { error: { code: number } };
    assert.equal(paddedName.error.code, -32602);

    // tools/list rejects non-string cursor
    const badCursor = server.handlePayload({
      jsonrpc: "2.0",
      id: 12,
      method: "tools/list",
      params: { cursor: 31 },
    }) as { error: { code: number } };
    assert.equal(badCursor.error.code, -32602);
  });

  it("Item C (P1): rejects fractional (1.5) and unsafe integer (9007199254740993) MCP request IDs over real stdio", async () => {
    const lines = [
      JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "initialize",
        params: {
          protocolVersion: "2025-06-18",
          capabilities: {},
          clientInfo: { name: "audit", version: "1" },
        },
      }),
      '{"jsonrpc":"2.0","id":1.5,"method":"ping"}',
      '{"jsonrpc":"2.0","id":9007199254740993,"method":"ping"}',
      '{"jsonrpc":"2.0","id":-9007199254740993,"method":"ping"}',
      '{"jsonrpc":"2.0","id":9007199254740991,"method":"ping"}',
    ];

    for (const [bin, args] of [
      [BIN_CLI, ["mcp"]],
      [BIN_MCP, []],
    ] as const) {
      const { stdout, stderr, exitCode } = await runStdio(bin, [...args], lines);
      assert.equal(exitCode, 0);
      assert.equal(stderr, "");
      const parsed = stdout
        .trim()
        .split("\n")
        .map((l) => JSON.parse(l) as { id: unknown; error?: { code: number }; result?: unknown });
      assert.equal(parsed.length, 5);
      // 1 -> init ok
      assert.equal(parsed[0]!.id, 1);
      assert.ok(parsed[0]!.result);
      // 1.5 -> -32600, id: null
      assert.equal(parsed[1]!.id, null);
      assert.equal(parsed[1]!.error?.code, -32600);
      // 9007199254740993 -> -32600, id: null (NEVER 9007199254740992!)
      assert.equal(parsed[2]!.id, null);
      assert.equal(parsed[2]!.error?.code, -32600);
      // -9007199254740993 -> -32600, id: null
      assert.equal(parsed[3]!.id, null);
      assert.equal(parsed[3]!.error?.code, -32600);
      // MAX_SAFE_INTEGER (9007199254740991) -> valid!
      assert.equal(parsed[4]!.id, 9007199254740991);
      assert.ok(parsed[4]!.result);
    }
  });

  it("Item D (P1): CLI rejects missing flag value consuming next flag (--name --unified) while allowing --name=--unified", () => {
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

    const missingEstimate = capture([
      "estimate",
      "--model",
      "llama-3.3-70b",
      "--vram",
      "48",
      "--name",
      "--unified",
    ]);
    assert.equal(missingEstimate.code, 1);
    assert.ok(missingEstimate.stderr.includes("requires a value"));

    const missingFit = capture(["fit", "--vram", "48", "--name", "--unified"]);
    assert.equal(missingFit.code, 1);

    // Explicit --name=... syntax succeeds for literal flag-like label
    const explicit = capture([
      "estimate",
      "--model",
      "llama-3.3-70b",
      "--vram",
      "48",
      "--unified",
      "--name=--unified",
      "--json",
    ]);
    assert.equal(explicit.code, 0);
    const parsed = JSON.parse(explicit.stdout) as { hardwareFit: { hardwareName: string; verdict: string } };
    assert.equal(parsed.hardwareFit.hardwareName, "--unified");
    assert.equal(parsed.hardwareFit.verdict, "wont_fit");
  });

  it("Item E (P2): RFC 3339 leap seconds require UTC 23:59:60 on the last day of a UTC month", () => {
    assert.equal(isValidRfc3339DateTime("2026-01-15T23:59:60Z"), false);
    assert.equal(isValidRfc3339DateTime("2026-02-27T23:59:60Z"), false);
    assert.equal(isValidRfc3339DateTime("2016-12-31T23:59:60Z"), true);
    assert.equal(isValidRfc3339DateTime("2017-01-01T05:29:60+05:30"), true);
    assert.equal(isValidRfc3339DateTime("2017-01-01T00:59:60+01:00"), true);

    assert.throws(
      () =>
        buildSizingReport({
          model: "qwen-3-32b",
          hardware: { vramGiB: 24 },
          generatedAt: "2026-01-15T23:59:60Z",
        }),
      ValidationError,
    );
    assert.equal(
      validateSizingReport({ ...sample, generatedAt: "2026-01-15T23:59:60Z" }).valid,
      false,
    );
    assert.equal(
      validateSizingReport({ ...sample, generatedAt: "2016-12-31T23:59:60Z" }).valid,
      true,
    );
  });

  it("Item G (P2): fitNote renders actual effective usableRatio percentage instead of hardcoded 75%", () => {
    const res = findFittingModels({
      hardware: { vramGiB: 64, unified: true, usableRatio: 0.5 },
      contextLength: 8192,
    });
    assert.equal(res.hardware.capacity.effectiveUsableGiB, 32);
    const wontFit = res.matches.find((m) => m.tier === "wont_fit")!;
    assert.ok(wontFit.fitNote.includes("50%"), `expected 50% in fitNote, got: ${wontFit.fitNote}`);
    assert.equal(wontFit.fitNote.includes("75%"), false);
  });
});
