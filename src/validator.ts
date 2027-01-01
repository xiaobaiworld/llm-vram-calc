import {
  VALID_KV_QUANT_IDS,
  VALID_QUANT_IDS,
  VALID_RUNTIME_IDS,
} from "./catalog.js";
import { MIN_USABLE_RATIO, MIN_VRAM_PER_CARD_GIB } from "./hardware.js";
import { isValidRfc3339DateTime, unicodeCodePointLength } from "./rfc3339.js";
import type { VramSizingReport } from "./types.js";

export interface ReportValidationResult {
  valid: boolean;
  errors: string[];
}

const VALID_KV_ARCH = new Set(["gqa", "mla", "swa", "hybrid"]);
const VALID_INTERCONNECT = new Set(["pcie", "nvlink", "rdma"]);
const VALID_VERDICT = new Set(["comfortable", "tight", "offload", "wont_fit"]);

const ROOT_KEYS = new Set([
  "schemaVersion",
  "tool",
  "generatedAt",
  "model",
  "configuration",
  "hardware",
  "breakdown",
  "evaluation",
  "warnings",
]);

const MODEL_KEYS = new Set([
  "id",
  "name",
  "totalParamsB",
  "activeParamsB",
  "isMoE",
  "layers",
  "nHeads",
  "kvHeads",
  "headDim",
  "nativeContext",
  "kvCacheType",
  "hasVision",
  "hfRepo",
]);

const CONFIG_KEYS = new Set([
  "quant",
  "bitsPerWeight",
  "contextLength",
  "kvQuant",
  "kvBytesPerElement",
  "batchSize",
  "runtime",
  "includeVision",
]);

const HARDWARE_KEYS = new Set([
  "name",
  "vramPerCardGiB",
  "gpuCount",
  "unified",
  "usableRatio",
  "interconnect",
  "rawTotalGiB",
  "multiGpuOverheadGiB",
  "effectiveUsableGiB",
]);

const BREAKDOWN_KEYS = new Set([
  "modelWeightsGiB",
  "activeWeightsGiB",
  "kvCacheGiB",
  "kvCachePerTokenKiB",
  "overheadGiB",
  "visionMmprojGiB",
  "visionImageTokens",
  "visionEnabled",
  "effectiveContext",
  "totalVramGiB",
  "weightsSharePct",
  "kvSharePct",
  "overheadSharePct",
  "visionSharePct",
  "kvFormula",
  "usedMeasuredWeights",
  "exceedsNativeContext",
]);

const EVAL_KEYS = new Set([
  "verdict",
  "verdictLabel",
  "fitsInMemory",
  "headroomGiB",
  "headroomPct",
  "requiredGpus",
  "estimatedTokPerSec",
  "aggregateTokPerSec",
  "runtimeCompatible",
  "quantCompatible",
  "kvCacheCompatible",
]);

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function checkExtraKeys(
  obj: Record<string, unknown>,
  allowed: ReadonlySet<string>,
  prefix: string,
  errors: string[],
): void {
  for (const key of Object.keys(obj)) {
    if (!allowed.has(key)) {
      errors.push(`${prefix}.${key}: unexpected additional property`);
    }
  }
}

function checkString(
  val: unknown,
  path: string,
  minLen: number,
  maxLen: number,
  errors: string[],
): boolean {
  if (typeof val !== "string") {
    errors.push(`${path}: must be a string with length in [${minLen}, ${maxLen}]`);
    return false;
  }
  const len = unicodeCodePointLength(val);
  if (len < minLen || len > maxLen) {
    errors.push(`${path}: must have Unicode code point length in [${minLen}, ${maxLen}]`);
    return false;
  }
  return true;
}

function checkNumber(
  val: unknown,
  path: string,
  opts: { min?: number; exclusiveMin?: number; max?: number; integer?: boolean },
  errors: string[],
): boolean {
  if (typeof val !== "number" || !Number.isFinite(val)) {
    errors.push(`${path}: must be a finite number`);
    return false;
  }
  if (opts.integer && !Number.isInteger(val)) {
    errors.push(`${path}: must be an integer`);
    return false;
  }
  if (opts.min !== undefined && val < opts.min) {
    errors.push(`${path}: must be >= ${opts.min}`);
    return false;
  }
  if (opts.exclusiveMin !== undefined && val <= opts.exclusiveMin) {
    errors.push(`${path}: must be > ${opts.exclusiveMin}`);
    return false;
  }
  if (opts.max !== undefined && val > opts.max) {
    errors.push(`${path}: must be <= ${opts.max}`);
    return false;
  }
  return true;
}

function checkBoolean(val: unknown, path: string, errors: string[]): boolean {
  if (typeof val !== "boolean") {
    errors.push(`${path}: must be a boolean`);
    return false;
  }
  return true;
}

function checkEnum(
  val: unknown,
  allowed: ReadonlySet<string>,
  path: string,
  errors: string[],
): boolean {
  if (typeof val !== "string" || !allowed.has(val)) {
    errors.push(`${path}: must be one of [${Array.from(allowed).join(", ")}]`);
    return false;
  }
  return true;
}

/**
 * Zero-dependency strict structural validator matching schemas/vram-sizing-report.schema.json
 * (JSON Schema Draft-07, RFC 3339 date-time, Unicode code point lengths), plus extra
 * semantic invariants (activeParamsB <= totalParamsB, unified => gpuCount === 1,
 * fitsInMemory === (headroomGiB >= 0)).
 */
export function validateSizingReport(data: unknown): ReportValidationResult {
  const errors: string[] = [];

  if (!isPlainObject(data)) {
    return { valid: false, errors: ["$: report must be a JSON object"] };
  }

  checkExtraKeys(data, ROOT_KEYS, "$", errors);

  if (data.schemaVersion !== "1.0.0") {
    errors.push('$.schemaVersion: must equal "1.0.0"');
  }
  if (data.tool !== "llm-vram-calc") {
    errors.push('$.tool: must equal "llm-vram-calc"');
  }
  if (!isValidRfc3339DateTime(data.generatedAt)) {
    errors.push("$.generatedAt: must be a valid RFC 3339 date-time string");
  }

  // model
  if (!isPlainObject(data.model)) {
    errors.push("$.model: must be an object");
  } else {
    const m = data.model;
    checkExtraKeys(m, MODEL_KEYS, "$.model", errors);
    checkString(m.id, "$.model.id", 1, 120, errors);
    checkString(m.name, "$.model.name", 1, 160, errors);
    const totalOk = checkNumber(m.totalParamsB, "$.model.totalParamsB", { exclusiveMin: 0, max: 5000 }, errors);
    const activeOk = checkNumber(m.activeParamsB, "$.model.activeParamsB", { exclusiveMin: 0, max: 5000 }, errors);
    if (totalOk && activeOk && (m.activeParamsB as number) > (m.totalParamsB as number)) {
      errors.push("$.model.activeParamsB: cannot exceed $.model.totalParamsB");
    }
    checkBoolean(m.isMoE, "$.model.isMoE", errors);
    checkNumber(m.layers, "$.model.layers", { min: 1, max: 512, integer: true }, errors);
    checkNumber(m.nHeads, "$.model.nHeads", { min: 1, max: 512, integer: true }, errors);
    checkNumber(m.kvHeads, "$.model.kvHeads", { min: 1, max: 512, integer: true }, errors);
    checkNumber(m.headDim, "$.model.headDim", { min: 16, max: 1024, integer: true }, errors);
    checkNumber(m.nativeContext, "$.model.nativeContext", { min: 256, max: 10_000_000, integer: true }, errors);
    checkEnum(m.kvCacheType, VALID_KV_ARCH, "$.model.kvCacheType", errors);
    checkBoolean(m.hasVision, "$.model.hasVision", errors);
    if (m.hfRepo !== undefined) {
      checkString(m.hfRepo, "$.model.hfRepo", 1, 200, errors);
    }
  }

  // configuration
  if (!isPlainObject(data.configuration)) {
    errors.push("$.configuration: must be an object");
  } else {
    const c = data.configuration;
    checkExtraKeys(c, CONFIG_KEYS, "$.configuration", errors);
    checkEnum(c.quant, VALID_QUANT_IDS, "$.configuration.quant", errors);
    checkNumber(c.bitsPerWeight, "$.configuration.bitsPerWeight", { exclusiveMin: 0, max: 32 }, errors);
    checkNumber(c.contextLength, "$.configuration.contextLength", { min: 256, max: 10_000_000, integer: true }, errors);
    checkEnum(c.kvQuant, VALID_KV_QUANT_IDS, "$.configuration.kvQuant", errors);
    checkNumber(c.kvBytesPerElement, "$.configuration.kvBytesPerElement", { exclusiveMin: 0, max: 4 }, errors);
    checkNumber(c.batchSize, "$.configuration.batchSize", { min: 1, max: 64, integer: true }, errors);
    checkEnum(c.runtime, VALID_RUNTIME_IDS, "$.configuration.runtime", errors);
    checkBoolean(c.includeVision, "$.configuration.includeVision", errors);
  }

  // hardware
  if (!isPlainObject(data.hardware)) {
    errors.push("$.hardware: must be an object");
  } else {
    const h = data.hardware;
    checkExtraKeys(h, HARDWARE_KEYS, "$.hardware", errors);
    checkString(h.name, "$.hardware.name", 1, 160, errors);
    checkNumber(
      h.vramPerCardGiB,
      "$.hardware.vramPerCardGiB",
      { min: MIN_VRAM_PER_CARD_GIB, max: 16384 },
      errors,
    );
    checkNumber(h.gpuCount, "$.hardware.gpuCount", { min: 1, max: 64, integer: true }, errors);
    checkBoolean(h.unified, "$.hardware.unified", errors);
    checkNumber(h.usableRatio, "$.hardware.usableRatio", { min: MIN_USABLE_RATIO, max: 1 }, errors);
    checkEnum(h.interconnect, VALID_INTERCONNECT, "$.hardware.interconnect", errors);
    checkNumber(h.rawTotalGiB, "$.hardware.rawTotalGiB", { exclusiveMin: 0 }, errors);
    checkNumber(h.multiGpuOverheadGiB, "$.hardware.multiGpuOverheadGiB", { min: 0 }, errors);
    checkNumber(h.effectiveUsableGiB, "$.hardware.effectiveUsableGiB", { exclusiveMin: 0 }, errors);
    if (h.unified === true && typeof h.gpuCount === "number" && h.gpuCount > 1) {
      errors.push("$.hardware.gpuCount: unified memory cannot have gpuCount > 1");
    }
  }

  // breakdown
  if (!isPlainObject(data.breakdown)) {
    errors.push("$.breakdown: must be an object");
  } else {
    const b = data.breakdown;
    checkExtraKeys(b, BREAKDOWN_KEYS, "$.breakdown", errors);
    checkNumber(b.modelWeightsGiB, "$.breakdown.modelWeightsGiB", { min: 0 }, errors);
    checkNumber(b.activeWeightsGiB, "$.breakdown.activeWeightsGiB", { min: 0 }, errors);
    checkNumber(b.kvCacheGiB, "$.breakdown.kvCacheGiB", { min: 0 }, errors);
    checkNumber(b.kvCachePerTokenKiB, "$.breakdown.kvCachePerTokenKiB", { min: 0 }, errors);
    checkNumber(b.overheadGiB, "$.breakdown.overheadGiB", { min: 0 }, errors);
    checkNumber(b.visionMmprojGiB, "$.breakdown.visionMmprojGiB", { min: 0 }, errors);
    checkNumber(b.visionImageTokens, "$.breakdown.visionImageTokens", { min: 0, integer: true }, errors);
    checkBoolean(b.visionEnabled, "$.breakdown.visionEnabled", errors);
    checkNumber(b.effectiveContext, "$.breakdown.effectiveContext", { min: 256, integer: true }, errors);
    checkNumber(b.totalVramGiB, "$.breakdown.totalVramGiB", { exclusiveMin: 0 }, errors);
    checkNumber(b.weightsSharePct, "$.breakdown.weightsSharePct", { min: 0, max: 100 }, errors);
    checkNumber(b.kvSharePct, "$.breakdown.kvSharePct", { min: 0, max: 100 }, errors);
    checkNumber(b.overheadSharePct, "$.breakdown.overheadSharePct", { min: 0, max: 100 }, errors);
    checkNumber(b.visionSharePct, "$.breakdown.visionSharePct", { min: 0, max: 100 }, errors);
    checkEnum(b.kvFormula, VALID_KV_ARCH, "$.breakdown.kvFormula", errors);
    checkBoolean(b.usedMeasuredWeights, "$.breakdown.usedMeasuredWeights", errors);
    checkBoolean(b.exceedsNativeContext, "$.breakdown.exceedsNativeContext", errors);
  }

  // evaluation
  if (!isPlainObject(data.evaluation)) {
    errors.push("$.evaluation: must be an object");
  } else {
    const e = data.evaluation;
    checkExtraKeys(e, EVAL_KEYS, "$.evaluation", errors);
    checkEnum(e.verdict, VALID_VERDICT, "$.evaluation.verdict", errors);
    checkString(e.verdictLabel, "$.evaluation.verdictLabel", 1, 64, errors);
    checkBoolean(e.fitsInMemory, "$.evaluation.fitsInMemory", errors);
    checkNumber(e.headroomGiB, "$.evaluation.headroomGiB", {}, errors);
    checkNumber(e.headroomPct, "$.evaluation.headroomPct", {}, errors);
    if (e.requiredGpus !== null) {
      checkNumber(
        e.requiredGpus,
        "$.evaluation.requiredGpus",
        { min: 1, max: 64, integer: true },
        errors,
      );
    }
    checkNumber(e.estimatedTokPerSec, "$.evaluation.estimatedTokPerSec", { min: 0 }, errors);
    checkNumber(e.aggregateTokPerSec, "$.evaluation.aggregateTokPerSec", { min: 0 }, errors);
    checkBoolean(e.runtimeCompatible, "$.evaluation.runtimeCompatible", errors);
    checkBoolean(e.quantCompatible, "$.evaluation.quantCompatible", errors);
    checkBoolean(e.kvCacheCompatible, "$.evaluation.kvCacheCompatible", errors);

    if (
      typeof e.fitsInMemory === "boolean" &&
      typeof e.headroomGiB === "number" &&
      Number.isFinite(e.headroomGiB)
    ) {
      if (e.fitsInMemory !== (e.headroomGiB >= 0)) {
        errors.push("$.evaluation.fitsInMemory: inconsistent with headroomGiB sign");
      }
    }
  }

  // warnings
  if (!Array.isArray(data.warnings)) {
    errors.push("$.warnings: must be an array of strings");
  } else {
    for (let i = 0; i < data.warnings.length; i += 1) {
      const w = data.warnings[i];
      if (typeof w !== "string" || unicodeCodePointLength(w) === 0) {
        errors.push(`$.warnings[${i}]: must be a non-empty string`);
      }
    }
  }

  return {
    valid: errors.length === 0,
    errors,
  };
}

export function assertValidSizingReport(data: unknown): asserts data is VramSizingReport {
  const result = validateSizingReport(data);
  if (!result.valid) {
    throw new Error(`Invalid VRAM sizing report:\n- ${result.errors.join("\n- ")}`);
  }
}
