import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "node:test";
import { Ajv } from "ajv";
import addFormats from "ajv-formats";
import { runCli } from "../src/cli.js";
import {
  buildSizingReport,
  estimateVram,
  findFittingModels,
  findRequiredGpus,
  getEffectiveHardwareMemoryGiB,
  getModelById,
  normalizeZero,
  STARTER_MODELS,
  VALID_QUANT_IDS,
  validateSizingReport,
  ValidationError,
  type KvQuantId,
  type QuantId,
  type RuntimeId,
} from "../src/index.js";
import { createMcpServer, enforceWireBudget, MAX_MCP_RESPONSE_BYTES } from "../src/mcp.js";

const SCHEMA_PATH = resolve(process.cwd(), "schemas/vram-sizing-report.schema.json");
const SAMPLE_PATH = resolve(process.cwd(), "examples/sample.vram-report.json");
const BIN_CLI = resolve(process.cwd(), "bin/llm-vram-calc.js");
const BIN_MCP = resolve(process.cwd(), "bin/llm-vram-calc-mcp.js");

const schema = JSON.parse(readFileSync(SCHEMA_PATH, "utf8")) as Record<string, unknown>;
const sample = JSON.parse(readFileSync(SAMPLE_PATH, "utf8")) as Record<string, unknown>;
const ajv = new Ajv({ allErrors: true, strict: true });
(addFormats as unknown as (instance: Ajv) => void)(ajv);
const ajvValidate = ajv.compile(schema);

function cloneSample(): Record<string, unknown> {
  return JSON.parse(JSON.stringify(sample)) as Record<string, unknown>;
}

describe("Codex R1 Audit Regressions — P0 Blockers", () => {
  it("P0-01: findFittingModels strictly enforces runtime + hardware compatibility and KV normalization across all runtimes", () => {
    const combos: Array<[RuntimeId, KvQuantId, number, boolean]> = [
      ["vllm", "fp16", 24, false],
      ["vllm", "q4_0", 24, false],
      ["vllm", "q4_0", 24, true],
      ["trt", "q8_0", 24, false],
      ["ollama", "fp8", 24, false],
      ["ollama", "fp16", 24, true],
      ["vllm", "fp8", 80, true],
    ];

    for (const [runtime, kvQuant, vramGiB, supportsNvfp4] of combos) {
      for (const contextLength of [8192, 32768, 131072]) {
        const hardware = { vramGiB, supportsNvfp4 };
        const finder = findFittingModels({ hardware, runtime, kvQuant, contextLength });

        // Check KV normalization expectations
        if (runtime === "ollama" && kvQuant === "fp8") {
          assert.equal(finder.config.effectiveKvQuant, "q8_0");
          assert.equal(finder.config.kvNormalized, true);
          assert.ok(finder.warnings.some((w) => w.startsWith("KV_NORMALIZED_FP8_TO_Q8_0:")));
        }
        if ((runtime === "vllm" || runtime === "trt") && (kvQuant === "q4_0" || kvQuant === "q8_0")) {
          assert.equal(finder.config.effectiveKvQuant, "fp8");
          assert.equal(finder.config.kvNormalized, true);
          assert.ok(finder.warnings.some((w) => w.startsWith("KV_NORMALIZED_GGML_TO_FP8:")));
        }

        // EVERY recommendation (even non-fitting fallbacks) MUST be runtime+hardware compatible
        for (const match of finder.matches) {
          if (match.recommendedQuant === null) {
            assert.equal(match.tier, "unsupported");
            continue;
          }
          const verify = estimateVram({
            model: match.modelId,
            quant: match.recommendedQuant,
            contextLength,
            kvQuant: finder.config.effectiveKvQuant,
            runtime,
            hardware,
          });
          assert.equal(
            verify.runtimeCompatibility.supported,
            true,
            `Incompatible recommendation: ${runtime}/${kvQuant}/${vramGiB}GiB/nvfp4=${supportsNvfp4} recommended ${match.modelId}@${match.recommendedQuant} (${match.tier})`,
          );
          if (match.tier === "comfortable" || match.tier === "tight") {
            assert.ok(
              verify.hardwareFit!.headroomGiB >= 0,
              `Negative headroom on positive recommendation ${match.modelId}@${match.recommendedQuant}`,
            );
          }
          if (runtime === "ollama") {
            assert.notEqual(match.recommendedQuant, "nvfp4", "Ollama must never recommend nvfp4");
          }
          if (runtime === "vllm" || runtime === "trt") {
            assert.ok(
              !["q8_0", "q6_k", "q5_k_m", "q4_k_m", "q4_0", "fp4", "q3_k_m", "q2_k"].includes(
                match.recommendedQuant,
              ),
              `${runtime} must never recommend GGUF quant ${match.recommendedQuant}`,
            );
          }
        }
      }
    }
  });

  it("P0-02: requiredGpus recomputes exact multi-GPU reserves at every n=1..64 and uses null for UMA/infeasible", () => {
    // Exact Codex R1 repro: llama-3.3-70b Q5_K_M @ 65536 ctx needs 69.4718 GiB.
    // On 24 GiB PCIe: 2 cards = 46.49, 3 cards = 68.02 (< 69.47!), 4 cards = 88.59 (>= 69.47!).
    for (const startGpus of [1, 2, 3, 4]) {
      const est = estimateVram({
        model: "llama-3.3-70b",
        quant: "q5_k_m",
        contextLength: 65536,
        hardware: { vramGiB: 24, gpus: startGpus, interconnect: "pcie" },
      });
      assert.equal(est.hardwareFit?.requiredGpus, 4, `expected 4 GPUs when starting from ${startGpus}`);
      assert.ok(getEffectiveHardwareMemoryGiB({ vramGiB: 24, gpus: 4, interconnect: "pcie" }) >= est.breakdown.totalVramGiB);
      assert.ok(getEffectiveHardwareMemoryGiB({ vramGiB: 24, gpus: 3, interconnect: "pcie" }) < est.breakdown.totalVramGiB);
    }

    // Invariant sweep across starter models and quants on 2x 24 GiB PCIe
    for (const model of STARTER_MODELS) {
      for (const quant of Array.from(VALID_QUANT_IDS) as QuantId[]) {
        const est = estimateVram({
          model: model.id,
          quant,
          contextLength: 32768,
          hardware: { vramGiB: 24, gpus: 2, interconnect: "pcie" },
        });
        const req = est.hardwareFit!.requiredGpus;
        if (req !== null) {
          assert.ok(req >= 1 && req <= 64);
          assert.ok(
            getEffectiveHardwareMemoryGiB({ vramGiB: 24, gpus: req, interconnect: "pcie" }) >=
              est.breakdown.totalVramGiB,
          );
          if (req > 1) {
            assert.ok(
              getEffectiveHardwareMemoryGiB({ vramGiB: 24, gpus: req - 1, interconnect: "pcie" }) <
                est.breakdown.totalVramGiB,
            );
          }
        }
      }
    }

    // UMA infeasible returns null (never pretends multi-GPU stacking)
    assert.equal(findRequiredGpus({ vramGiB: 16, unified: true }, 20), null);
    assert.equal(findRequiredGpus({ vramGiB: 16, unified: true }, 12), 1);
  });
});

describe("Codex R1 Audit Regressions — P1 High Priority", () => {
  it("P1-01: qwen-3-32b enforces official 32768 native context boundary (32768 ok, 32769 & 65536 flagged)", () => {
    const qwen32 = getModelById("qwen-3-32b")!;
    assert.equal(qwen32.nativeContext, 32768);

    const at32k = estimateVram({ model: "qwen-3-32b", contextLength: 32768, hardware: { vramGiB: 64 } });
    assert.equal(at32k.breakdown.exceedsNativeContext, false);
    assert.ok(!at32k.warnings.some((w) => w.startsWith("NATIVE_CONTEXT_EXCEEDED:")));

    for (const ctx of [32769, 65536]) {
      const over = estimateVram({ model: "qwen-3-32b", contextLength: ctx, hardware: { vramGiB: 64 } });
      assert.equal(over.breakdown.exceedsNativeContext, true);
      assert.ok(over.warnings.some((w) => w.startsWith("NATIVE_CONTEXT_EXCEEDED:")));
    }

    const fit64k = findFittingModels({ hardware: { vramGiB: 64 }, contextLength: 65536 });
    const match = fit64k.matches.find((m) => m.modelId === "qwen-3-32b")!;
    assert.equal(match.tier, "exceeds_native_context");
    assert.equal(match.exceedsNativeContext, true);
  });

  it("P1-02: rejects non-finite ModelSpec overrides in findFittingModels and non-finite normalizeZero", () => {
    assert.throws(
      () =>
        findFittingModels({
          hardware: { vramGiB: 24 },
          models: [{ ...STARTER_MODELS[0]!, layers: Number.NaN }],
        }),
      ValidationError,
    );
    assert.throws(
      () =>
        findFittingModels({
          hardware: { vramGiB: 24 },
          models: [{ ...STARTER_MODELS[0]!, totalParamsB: Number.POSITIVE_INFINITY }],
        }),
      ValidationError,
    );
    assert.throws(() => normalizeZero(Number.NaN), ValidationError);
    assert.throws(() => normalizeZero(Number.POSITIVE_INFINITY), ValidationError);
    assert.equal(Object.is(normalizeZero(-0), 0), true);
  });

  it("P1-03: all successful buildSizingReport outputs round-trip cleanly through BOTH Ajv and validateSizingReport", () => {
    const boundaryInputs = [
      { hardware: { vramGiB: 4, unified: true }, contextLength: 131072, batchSize: 8 },
      { hardware: { vramGiB: 8, gpus: 2 }, contextLength: 131072, batchSize: 32 },
      { hardware: { vramGiB: 22.0101 } },
      { hardware: { vramGiB: 0.25 } },
      { hardware: { vramGiB: 0.25, usableRatio: 0.1 } },
    ];

    for (const opts of boundaryInputs) {
      const report = buildSizingReport({ model: "qwen-3-32b", ...opts });
      assert.equal(ajvValidate(report), true, `Ajv failed for ${JSON.stringify(opts)}: ${JSON.stringify(ajvValidate.errors)}`);
      assert.deepEqual(
        validateSizingReport(report),
        { valid: true, errors: [] },
        `validateSizingReport failed for ${JSON.stringify(opts)}`,
      );
    }

    // Specifically verify tiny deficit (22.0101 vs 22.010123372) never rounds up to 0
    const tinyDeficit = buildSizingReport({
      model: "qwen-3-32b",
      hardware: { vramGiB: 22.0101 },
    });
    assert.equal(tinyDeficit.evaluation.fitsInMemory, false);
    assert.ok(tinyDeficit.evaluation.headroomGiB < 0);

    // Sub-representable VRAM inputs fail closed before generating a report
    for (const tiny of [0.001, 1e-310, Number.MIN_VALUE]) {
      assert.throws(
        () => buildSizingReport({ model: "qwen-3-32b", hardware: { vramGiB: tiny } }),
        ValidationError,
      );
    }
  });

  it("P1-04: calendar-aware RFC 3339 date-time and Unicode code-point lengths match Ajv Draft-07", () => {
    const cases: Array<{ label: string; mutate: (r: Record<string, unknown>) => void; expected: boolean }> = [
      {
        label: "invalid calendar date 2026-02-30",
        mutate: (r) => {
          r.generatedAt = "2026-02-30T00:00:00Z";
        },
        expected: false,
      },
      {
        label: "non-leap year 2026-02-29",
        mutate: (r) => {
          r.generatedAt = "2026-02-29T00:00:00Z";
        },
        expected: false,
      },
      {
        label: "leap year 2024-02-29",
        mutate: (r) => {
          r.generatedAt = "2024-02-29T00:00:00Z";
        },
        expected: true,
      },
      {
        label: "lowercase t and z",
        mutate: (r) => {
          r.generatedAt = "2026-12-31t00:00:00z";
        },
        expected: true,
      },
      {
        label: "10-digit fractional seconds",
        mutate: (r) => {
          r.generatedAt = "2026-12-31T00:00:00.1234567891Z";
        },
        expected: true,
      },
      {
        label: "bare date without time",
        mutate: (r) => {
          r.generatedAt = "2026-12-31";
        },
        expected: false,
      },
      {
        label: "100 emoji Unicode code points (200 UTF-16 units) <= 160 maxLength",
        mutate: (r) => {
          (r.model as Record<string, unknown>).name = "😀".repeat(100);
        },
        expected: true,
      },
      {
        label: "161 emoji Unicode code points > 160 maxLength",
        mutate: (r) => {
          (r.model as Record<string, unknown>).name = "😀".repeat(161);
        },
        expected: false,
      },
    ];

    for (const tc of cases) {
      const doc = cloneSample();
      tc.mutate(doc);
      assert.equal(ajvValidate(doc), tc.expected, `Ajv mismatch on ${tc.label}`);
      assert.equal(validateSizingReport(doc).valid, tc.expected, `validator mismatch on ${tc.label}`);
    }

    // buildSizingReport also rejects bare date and impossible calendar dates
    assert.throws(
      () =>
        buildSizingReport({
          model: "qwen-3-32b",
          hardware: { vramGiB: 24 },
          generatedAt: "2026-12-31",
        }),
      ValidationError,
    );
    assert.throws(
      () =>
        buildSizingReport({
          model: "qwen-3-32b",
          hardware: { vramGiB: 24 },
          generatedAt: "2026-02-30T00:00:00Z",
        }),
      ValidationError,
    );
  });

  it("P1-05, P1-06, P1-07: strict pre-default validation, MCP envelope/initialize hardening, and 4 MiB wire ceiling", () => {
    const server = createMcpServer();

    // P1-06: empty initialize rejected (-32602)
    const emptyInit = server.handlePayload({ jsonrpc: "2.0", id: 1, method: "initialize" }) as {
      error: { code: number };
    };
    assert.equal(emptyInit.error.code, -32602);

    // P1-06: object id & null id rejected with -32600 and id: null (NEVER echoed)
    const objId = server.handlePayload({ jsonrpc: "2.0", id: { bad: 1 }, method: "ping" }) as {
      id: unknown;
      error: { code: number };
    };
    assert.equal(objId.id, null);
    assert.equal(objId.error.code, -32600);

    const nullId = server.handlePayload({ jsonrpc: "2.0", id: null, method: "ping" }) as {
      id: unknown;
      error: { code: number };
    };
    assert.equal(nullId.id, null);
    assert.equal(nullId.error.code, -32600);

    // P1-06: non-object params on tools/list rejected
    const boolParams = server.handlePayload({
      jsonrpc: "2.0",
      id: 2,
      method: "tools/list",
      params: false,
    }) as { error: { code: number } };
    assert.equal(boolParams.error.code, -32600);

    const arrParams = server.handlePayload({
      jsonrpc: "2.0",
      id: 3,
      method: "tools/list",
      params: [],
    }) as { error: { code: number } };
    assert.equal(arrParams.error.code, -32602);

    // P1-05: Appendix D #18-22 bypassed inputs all map cleanly to -32602 (never -32603)
    const badCalls = [
      { name: "estimate_vram", arguments: { model: "qwen-3-32b", contextLength: null } },
      { name: "estimate_vram", arguments: { model: "qwen-3-32b", hardware: { vramGiB: 24, supportsNvfp4: "false" } } },
      {
        name: "estimate_vram",
        arguments: {
          customModel: { paramsB: 7, nLayers: 32, nKvHeads: 8, headDim: 128, tokensPerImage: -1 },
        },
      },
      { name: "estimate_vram", arguments: { model: "qwen-3-32b", hardware: { vramGiB: 24, name: 33 } } },
      { name: "estimate_vram", arguments: { model: "qwen-3-32b", quant: { toString: 42 } } },
      { name: "build_sizing_report", arguments: { model: "qwen-3-32b", hardware: { vramGiB: 24 }, generatedAt: "2026-12-31" } },
    ];
    for (const params of badCalls) {
      const res = server.handlePayload({ jsonrpc: "2.0", id: 20, method: "tools/call", params }) as {
        error: { code: number };
      };
      assert.equal(res.error.code, -32602, `expected -32602 for ${JSON.stringify(params)}`);
    }

    // P1-05: JS API also rejects unknown top-level & nested keys
    assert.throws(
      () => estimateVram({ model: "qwen-3-32b", unknown: true } as unknown as Parameters<typeof estimateVram>[0]),
      ValidationError,
    );
    assert.throws(
      () =>
        estimateVram({
          model: "qwen-3-32b",
          hardware: { vramGiB: 24, unknown: true } as unknown as { vramGiB: number },
        }),
      ValidationError,
    );

    // P1-07: 4 MiB string ID rejected early with tiny frame (never reflected)
    const hugeId = "x".repeat(MAX_MCP_RESPONSE_BYTES);
    for (const method of ["ping", "tools/call"]) {
      const res = server.handlePayload({
        jsonrpc: "2.0",
        id: hugeId,
        method,
        params: { name: "estimate_vram", arguments: { model: "qwen-3-32b" } },
      }) as { id: unknown; error: { code: number } };
      assert.equal(res.id, null);
      assert.equal(res.error.code, -32600);
      assert.ok(Buffer.byteLength(JSON.stringify(res), "utf8") < 512);
    }

    // P1-07: final encoder bounds ANY oversized payload to < 512 bytes
    const oversized = enforceWireBudget({
      jsonrpc: "2.0",
      id: 1,
      result: { blob: "a".repeat(MAX_MCP_RESPONSE_BYTES + 100) },
    });
    assert.ok(Buffer.byteLength(oversized.wireLine, "utf8") < 512);
    assert.equal((oversized.payload as { error: { code: number } }).error.code, -32000);
  });
});

describe("Codex R1 Audit Regressions — P2 CLI & Direct Bin Hygiene", () => {
  it("P2-01: direct llm-vram-calc-mcp and cli mcp handle closed stdout pipe without EPIPE crash", async () => {
    for (const [bin, args] of [
      [BIN_CLI, ["mcp"]],
      [BIN_MCP, []],
    ] as const) {
      const result = await new Promise<{ code: number | null; stderr: string }>((res, rej) => {
        const child = spawn(process.execPath, [bin, ...args], {
          stdio: ["pipe", "pipe", "pipe"],
        });
        let stderr = "";
        child.stderr.setEncoding("utf8");
        child.stderr.on("data", (d: string) => {
          stderr += d;
        });
        child.on("error", rej);
        child.on("close", (code) => res({ code, stderr }));
        // Destroy read side of stdout before writing a request to trigger EPIPE on server write
        child.stdout.destroy();
        child.stdin.write('{"jsonrpc":"2.0","id":1,"method":"ping"}\n');
        child.stdin.end();
      });
      assert.equal(result.code, 0, `${bin} exited with ${result.code}, stderr=${result.stderr}`);
      assert.equal(result.stderr.includes("EPIPE"), false, `${bin} leaked EPIPE: ${result.stderr}`);
    }
  });

  it("P2-02: CLI rejects irrelevant cross-command flags and duplicate value flags", () => {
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

    assert.equal(capture(["fit", "--vram", "24", "--quant", "typo", "--batch", "NaN"]).code, 1);
    assert.equal(capture(["estimate", "--model", "qwen-3-32b", "--mla-dim", "NaN"]).code, 1);
    assert.equal(capture(["fit", "--vram", "24", "--vram", "48"]).code, 1);
    assert.equal(
      capture(["estimate", "--params-b", "8", "--layers", "32", "--kv-heads", "8", "--head-dim", "128", "--mla-dim", "576"]).code,
      1,
    );
    assert.equal(capture(["estimate", "--model", "qwen-3-32b", "--generated-at", "2026-12-31T00:00:00Z"]).code, 1);
  });
});
