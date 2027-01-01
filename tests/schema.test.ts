import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "node:test";
import { Ajv } from "ajv";
import addFormats from "ajv-formats";
import { buildSizingReport, validateSizingReport } from "../src/index.js";

const SCHEMA_PATH = resolve(process.cwd(), "schemas/vram-sizing-report.schema.json");
const SAMPLE_PATH = resolve(process.cwd(), "examples/sample.vram-report.json");

const schema = JSON.parse(readFileSync(SCHEMA_PATH, "utf8")) as Record<string, unknown>;
const sampleReport = JSON.parse(readFileSync(SAMPLE_PATH, "utf8")) as Record<string, unknown>;

const ajv = new Ajv({ allErrors: true, strict: true });
(addFormats as unknown as (instance: Ajv) => void)(ajv);
const ajvValidate = ajv.compile(schema);

function cloneSample(): Record<string, unknown> {
  return JSON.parse(JSON.stringify(sampleReport)) as Record<string, unknown>;
}

describe("Draft-07 JSON Schema & Zero-Dependency Structural Validator", () => {
  it("compiles Draft-07 schema cleanly with Ajv and validates embedded examples and sample.vram-report.json", () => {
    assert.equal(schema.$schema, "http://json-schema.org/draft-07/schema#");
    assert.equal(
      schema.$id,
      "https://raw.githubusercontent.com/xiaobaiworld/llm-vram-calc/main/schemas/vram-sizing-report.schema.json",
    );

    assert.equal(ajvValidate(sampleReport), true, JSON.stringify(ajvValidate.errors));
    assert.deepEqual(validateSizingReport(sampleReport), { valid: true, errors: [] });

    const examples = schema.examples as unknown[];
    assert.ok(Array.isArray(examples) && examples.length >= 1);
    for (const ex of examples) {
      assert.equal(ajvValidate(ex), true, JSON.stringify(ajvValidate.errors));
      assert.equal(validateSizingReport(ex).valid, true);
    }
  });

  it("validates freshly generated reports across starter, custom, MoE, Vision, Apple Silicon, and Multi-GPU configs", () => {
    const reports = [
      buildSizingReport({
        model: "qwen-3-32b",
        quant: "q4_k_m",
        contextLength: 8192,
        hardware: { vramGiB: 24 },
        generatedAt: "2026-12-31T12:00:00.000Z",
      }),
      buildSizingReport({
        model: "gemma-3-27b",
        quant: "q4_k_m",
        contextLength: 32768,
        includeVision: true,
        hardware: { vramGiB: 64, unified: true },
      }),
      buildSizingReport({
        model: "llama-3.3-70b",
        quant: "q4_k_m",
        contextLength: 16384,
        kvQuant: "q8_0",
        hardware: { vramGiB: 24, gpus: 2, interconnect: "pcie" },
      }),
      buildSizingReport({
        model: "gpt-oss-120b",
        contextLength: 32768,
        hardware: { vramGiB: 80, gpus: 1 },
      }),
      buildSizingReport({
        model: "phi-4-14b",
        contextLength: 32768,
        hardware: { vramGiB: 16 },
      }),
      buildSizingReport({
        customModel: {
          name: "Custom MLA 200B",
          paramsB: 200,
          activeParamsB: 24,
          nLayers: 60,
          nHeads: 64,
          nKvHeads: 8,
          headDim: 128,
          kvCacheType: "mla",
          mlaCompressedDim: 576,
        },
        quant: "fp8",
        kvQuant: "fp8",
        runtime: "vllm",
        contextLength: 65536,
        hardware: { vramGiB: 80, gpus: 4, interconnect: "nvlink" },
      }),
    ];

    for (const report of reports) {
      assert.equal(ajvValidate(report), true, JSON.stringify(ajvValidate.errors));
      assert.deepEqual(validateSizingReport(report), { valid: true, errors: [] });
    }

    // Verify sample.vram-report.json stays bit-for-bit identical to generated output
    assert.deepEqual(reports[0], sampleReport);
  });

  it("rejects malformed and adversarial report fixtures consistently in both Ajv and zero-dep validator", () => {
    const schemaInvalidCases: Array<{ name: string; mutate: (r: Record<string, unknown>) => void }> = [
      {
        name: "missing required top-level field (warnings)",
        mutate: (r) => {
          delete r.warnings;
        },
      },
      {
        name: "unexpected additional property at root",
        mutate: (r) => {
          r.injectedField = "bad";
        },
      },
      {
        name: "unexpected additional property in hardware",
        mutate: (r) => {
          (r.hardware as Record<string, unknown>).extraGpuFlag = true;
        },
      },
      {
        name: "invalid schemaVersion",
        mutate: (r) => {
          r.schemaVersion = "2.0.0";
        },
      },
      {
        name: "invalid tool name",
        mutate: (r) => {
          r.tool = "other-tool";
        },
      },
      {
        name: "malformed generatedAt timestamp",
        mutate: (r) => {
          r.generatedAt = "not-a-timestamp";
        },
      },
      {
        name: "unknown quant enum value",
        mutate: (r) => {
          (r.configuration as Record<string, unknown>).quant = "q99_ultra";
        },
      },
      {
        name: "unknown verdict enum value",
        mutate: (r) => {
          (r.evaluation as Record<string, unknown>).verdict = "maybe_fits";
        },
      },
      {
        name: "negative totalVramGiB",
        mutate: (r) => {
          (r.breakdown as Record<string, unknown>).totalVramGiB = -1.5;
        },
      },
      {
        name: "zero vramPerCardGiB",
        mutate: (r) => {
          (r.hardware as Record<string, unknown>).vramPerCardGiB = 0;
        },
      },
      {
        name: "non-integer batchSize",
        mutate: (r) => {
          (r.configuration as Record<string, unknown>).batchSize = 1.5;
        },
      },
      {
        name: "empty warning string",
        mutate: (r) => {
          r.warnings = [""];
        },
      },
    ];

    for (const tc of schemaInvalidCases) {
      const bad = cloneSample();
      tc.mutate(bad);
      assert.equal(ajvValidate(bad), false, `Ajv should reject: ${tc.name}`);
      assert.equal(
        validateSizingReport(bad).valid,
        false,
        `zero-dep validator should reject: ${tc.name}`,
      );
    }

    // Extra semantic invariants enforced by zero-dep validator
    const badSemantic1 = cloneSample();
    (badSemantic1.model as Record<string, unknown>).activeParamsB = 999;
    assert.equal(validateSizingReport(badSemantic1).valid, false);

    const badSemantic2 = cloneSample();
    (badSemantic2.hardware as Record<string, unknown>).unified = true;
    (badSemantic2.hardware as Record<string, unknown>).gpuCount = 2;
    assert.equal(validateSizingReport(badSemantic2).valid, false);

    const badSemantic3 = cloneSample();
    (badSemantic3.evaluation as Record<string, unknown>).fitsInMemory = false;
    (badSemantic3.evaluation as Record<string, unknown>).headroomGiB = 5.0;
    assert.equal(validateSizingReport(badSemantic3).valid, false);
  });
});
