import {
  buildCustomModelSpec,
  getKvQuantById,
  getModelById,
  getQuantById,
  getRuntimeById,
  STARTER_MODELS,
  validateModelSpec,
} from "./catalog.js";
import {
  calculateMultiGpuCapacity,
  MAX_GPU_COUNT,
  normalizeZero,
  validateHardwareInput,
} from "./hardware.js";
import { isValidRfc3339DateTime } from "./rfc3339.js";
import {
  ValidationError,
  type EstimateVramInput,
  type EstimateVramResult,
  type FitVerdict,
  type HardwareEvaluation,
  type HardwareInput,
  type KvCacheArchitecture,
  type KvQuantId,
  type ModelSpec,
  type QuantId,
  type RuntimeCompatibility,
  type RuntimeId,
  type VramBreakdown,
  type VramSizingReport,
} from "./types.js";

const GIB = 1024 ** 3;
const KIB = 1024;
const BILLION = 1e9;
const GIB_TO_DECIMAL_GB = GIB / 1e9;

export const MIN_CONTEXT_LENGTH = 256;
export const MAX_CONTEXT_LENGTH = 10_000_000;
export const MIN_BATCH_SIZE = 1;
export const MAX_BATCH_SIZE = 64;

const RUNTIME_COMPAT_ALLOWED_KEYS = new Set([
  "model",
  "runtime",
  "quant",
  "kvQuant",
  "unified",
  "supportsNvfp4",
]);

const ESTIMATE_ALLOWED_KEYS = new Set([
  "model",
  "customModel",
  "quant",
  "contextLength",
  "kvQuant",
  "batchSize",
  "runtime",
  "includeVision",
  "hardware",
]);

const REPORT_ALLOWED_KEYS = new Set([
  ...ESTIMATE_ALLOWED_KEYS,
  "generatedAt",
]);

const GGUF_ONLY_QUANTS: ReadonlySet<QuantId> = new Set([
  "q8_0",
  "q6_k",
  "q5_k_m",
  "q4_k_m",
  "q4_0",
  "fp4",
  "q3_k_m",
  "q2_k",
]);

function validateContextLength(value: unknown): number {
  const ctx = value === undefined ? 8192 : value;
  if (
    typeof ctx !== "number" ||
    !Number.isFinite(ctx) ||
    !Number.isInteger(ctx) ||
    ctx < MIN_CONTEXT_LENGTH ||
    ctx > MAX_CONTEXT_LENGTH
  ) {
    throw new ValidationError(
      "INVALID_CONTEXT_LENGTH",
      `contextLength must be an integer between ${MIN_CONTEXT_LENGTH} and ${MAX_CONTEXT_LENGTH}`,
    );
  }
  return ctx;
}

function validateBatchSize(value: unknown): number {
  const batch = value === undefined ? 1 : value;
  if (
    typeof batch !== "number" ||
    !Number.isFinite(batch) ||
    !Number.isInteger(batch) ||
    batch < MIN_BATCH_SIZE ||
    batch > MAX_BATCH_SIZE
  ) {
    throw new ValidationError(
      "INVALID_BATCH_SIZE",
      `batchSize must be an integer between ${MIN_BATCH_SIZE} and ${MAX_BATCH_SIZE}`,
    );
  }
  return batch;
}

export function resolveModel(
  input: Pick<EstimateVramInput, "model" | "customModel">,
): ModelSpec {
  const hasModel = input.model !== undefined;
  const hasCustom = input.customModel !== undefined;

  if (hasModel && hasCustom) {
    throw new ValidationError(
      "AMBIGUOUS_MODEL",
      "Provide either 'model' (starter catalog ID) or 'customModel', not both.",
    );
  }
  if (!hasModel && !hasCustom) {
    throw new ValidationError(
      "MISSING_MODEL",
      `Provide either 'model' (one of: ${STARTER_MODELS.map((m) => m.id).join(", ")}) or 'customModel'.`,
    );
  }
  if (hasCustom) {
    return buildCustomModelSpec(input.customModel!);
  }
  if (typeof input.model !== "string" || input.model.length === 0) {
    throw new ValidationError("INVALID_MODEL", "model must be a non-empty string");
  }
  const found = getModelById(input.model);
  if (!found) {
    throw new ValidationError(
      "UNKNOWN_MODEL",
      `Unknown starter model '${input.model}'. Available models: ${STARTER_MODELS.map((m) => m.id).join(", ")}.`,
    );
  }
  return found;
}

/**
 * Core VRAM breakdown calculation (shared formula parity with vram-calculator).
 */
export function calculateVramBreakdown(
  model: ModelSpec,
  options: {
    quant: QuantId;
    contextLength: number;
    kvQuant: KvQuantId;
    batchSize: number;
    runtime: RuntimeId;
    includeVision?: boolean;
  },
): VramBreakdown {
  validateModelSpec(model);
  const quant = getQuantById(options.quant);
  const kvQuant = getKvQuantById(options.kvQuant);
  const runtime = getRuntimeById(options.runtime);
  const contextLength = validateContextLength(options.contextLength);
  const batchSize = validateBatchSize(options.batchSize);

  if (options.includeVision !== undefined && typeof options.includeVision !== "boolean") {
    throw new ValidationError("INVALID_INPUT", "includeVision must be a boolean");
  }

  const bytesPerWeight = quant.bitsPerWeight / 8;

  // Multimodal vision (mmproj) overhead applies ONLY when explicitly enabled on a vision-capable model.
  const visionEnabled = Boolean(options.includeVision && model.vision);
  const visionImageTokens =
    visionEnabled && model.vision ? model.vision.tokensPerImage : 0;
  const effectiveContext = contextLength + visionImageTokens;
  const visionMmprojGiB =
    visionEnabled && model.vision
      ? model.vision.mmprojFileGib + model.vision.visionActivationGib
      : 0;

  // Verified native MXFP4 Ollama artifact sizes take precedence on native MXFP4 models (gpt-oss-20b / 120b).
  const measuredArtifactGiB =
    options.quant === "mxfp4" &&
    model.ollamaDefaultQuant === "mxfp4" &&
    typeof model.ollamaArtifactGib === "number" &&
    model.ollamaArtifactGib > 0
      ? model.ollamaArtifactGib
      : undefined;
  const usedMeasuredWeights = measuredArtifactGiB !== undefined;

  // Use pure text backbone parameter count when available so vision tower weights are never double-counted.
  const weightParamsB = model.textParamsB ?? model.totalParamsB;
  const activeParamRatio =
    model.totalParamsB > 0
      ? Math.min(model.activeParamsB, model.totalParamsB) / model.totalParamsB
      : 1;

  const modelWeightsGiB = usedMeasuredWeights
    ? measuredArtifactGiB
    : (weightParamsB * BILLION * bytesPerWeight) / GIB;
  const activeWeightsGiB = usedMeasuredWeights
    ? modelWeightsGiB * activeParamRatio
    : (Math.min(model.activeParamsB, weightParamsB) * BILLION * bytesPerWeight) /
      GIB;

  // KV Cache calculation supporting MLA, hybrid SWA, hybrid Mamba/Linear, and standard GQA.
  const usedMla =
    model.kvCacheType === "mla" &&
    typeof model.mlaCompressedDim === "number" &&
    model.mlaCompressedDim > 0;

  const usedSwa =
    !usedMla &&
    model.kvCacheType === "swa" &&
    typeof model.globalAttentionLayers === "number" &&
    typeof model.slidingWindowTokens === "number" &&
    model.globalAttentionLayers >= 0 &&
    model.slidingWindowTokens > 0;

  const usedHybrid =
    !usedMla &&
    !usedSwa &&
    model.kvCacheType === "hybrid" &&
    typeof model.attentionLayers === "number" &&
    model.attentionLayers > 0;

  let kvCacheBytes: number;
  let kvBytesPerToken: number;
  let kvFormula: KvCacheArchitecture;

  if (usedMla) {
    kvFormula = "mla";
    kvBytesPerToken =
      model.layers * (model.mlaCompressedDim ?? 576) * kvQuant.bytesPerElement;
    kvCacheBytes = kvBytesPerToken * effectiveContext * batchSize;
  } else if (usedSwa) {
    kvFormula = "swa";
    const globalLayers = Math.min(model.layers, model.globalAttentionLayers ?? 0);
    const localLayers = Math.max(0, model.layers - globalLayers);
    const localSpan = Math.min(effectiveContext, model.slidingWindowTokens ?? 1024);
    const bytesPerLayerToken =
      2 * model.kvHeads * model.headDim * kvQuant.bytesPerElement;
    kvCacheBytes =
      bytesPerLayerToken *
      (globalLayers * effectiveContext + localLayers * localSpan) *
      batchSize;
    kvBytesPerToken = kvCacheBytes / (effectiveContext * batchSize);
  } else if (usedHybrid) {
    kvFormula = "hybrid";
    const attnLayers = Math.min(model.layers, model.attentionLayers ?? model.layers);
    kvBytesPerToken =
      2 * attnLayers * model.kvHeads * model.headDim * kvQuant.bytesPerElement;
    kvCacheBytes = kvBytesPerToken * effectiveContext * batchSize;
  } else {
    kvFormula = "gqa";
    kvBytesPerToken =
      2 * model.layers * model.kvHeads * model.headDim * kvQuant.bytesPerElement;
    kvCacheBytes = kvBytesPerToken * effectiveContext * batchSize;
  }

  const kvCacheGiB = kvCacheBytes / GIB;
  const kvCachePerTokenKiB = kvBytesPerToken / KIB;

  const overheadGiB =
    runtime.baseOverheadGB +
    modelWeightsGiB * runtime.weightOverheadRatio +
    runtime.perBatchActivationGB * batchSize;

  const totalVramGiB = modelWeightsGiB + kvCacheGiB + overheadGiB + visionMmprojGiB;
  const safeTotal = Math.max(totalVramGiB, 0.001);
  const exceedsNativeContext = effectiveContext > model.nativeContext;

  return {
    modelWeightsGiB: normalizeZero(modelWeightsGiB),
    activeWeightsGiB: normalizeZero(activeWeightsGiB),
    kvCacheGiB: normalizeZero(kvCacheGiB),
    kvCachePerTokenKiB: normalizeZero(kvCachePerTokenKiB),
    overheadGiB: normalizeZero(overheadGiB),
    visionMmprojGiB: normalizeZero(visionMmprojGiB),
    visionImageTokens,
    visionEnabled,
    effectiveContext,
    totalVramGiB: normalizeZero(totalVramGiB),
    weightsSharePct: normalizeZero((modelWeightsGiB / safeTotal) * 100),
    kvSharePct: normalizeZero((kvCacheGiB / safeTotal) * 100),
    overheadSharePct: normalizeZero((overheadGiB / safeTotal) * 100),
    visionSharePct: normalizeZero((visionMmprojGiB / safeTotal) * 100),
    kvFormula,
    usedMeasuredWeights,
    exceedsNativeContext,
  };
}

/**
 * Single shared source of truth for platform + runtime + hardware + quantization + KV precision
 * eligibility (shared by estimateVram, buildSizingReport, and findFittingModels).
 */
export function evaluateRuntimeCompatibility(params: {
  model: ModelSpec;
  quant: QuantId;
  kvQuant: KvQuantId;
  runtime: RuntimeId;
  supportsNvfp4?: boolean;
  unified?: boolean;
}): RuntimeCompatibility {
  if (typeof params !== "object" || params === null || Array.isArray(params)) {
    throw new ValidationError("INVALID_INPUT", "params must be an object");
  }
  assertAllowedTopLevelKeys(
    params as unknown as Record<string, unknown>,
    RUNTIME_COMPAT_ALLOWED_KEYS,
    "evaluateRuntimeCompatibility",
  );
  validateModelSpec(params.model);
  const quant = getQuantById(params.quant).id;
  const kvQuant = getKvQuantById(params.kvQuant).id;
  const runtime = getRuntimeById(params.runtime).id;
  const { model, supportsNvfp4, unified } = params;

  if (supportsNvfp4 !== undefined && typeof supportsNvfp4 !== "boolean") {
    throw new ValidationError("INVALID_INPUT", "supportsNvfp4 must be a boolean");
  }
  if (unified !== undefined && typeof unified !== "boolean") {
    throw new ValidationError("INVALID_INPUT", "unified must be a boolean");
  }
  if (unified === true && supportsNvfp4 === true) {
    throw new ValidationError(
      "INVALID_HARDWARE",
      "Apple Silicon unified memory (unified: true) cannot be combined with NVIDIA Blackwell NVFP4 (supportsNvfp4: true)",
    );
  }

  const issues: string[] = [];
  let platformCompatible = true;
  let kvCacheCompatible = true;
  let quantCompatible = true;
  let suggestedKvQuant: KvQuantId | undefined;

  if (unified === true && runtime === "trt") {
    platformCompatible = false;
    issues.push(
      "INCOMPATIBLE_PLATFORM_RUNTIME: TensorRT-LLM / ExLlamaV2 requires NVIDIA CUDA GPUs and is not supported on Apple Silicon unified memory. Use runtime='ollama' on Apple Silicon or evaluate on discrete NVIDIA hardware.",
    );
  }

  if (runtime === "ollama") {
    if (kvQuant === "fp8") {
      kvCacheCompatible = false;
      suggestedKvQuant = "q8_0";
      issues.push(
        "INCOMPATIBLE_RUNTIME_KV_QUANT: Ollama / llama.cpp do not natively support 1.0 B/elem FP8 KV cache (their 8-bit KV is GGML Q8_0 at 34/32 = 1.0625 B/elem). Use kvQuant='q8_0' for Ollama/llama.cpp or switch runtime to 'vllm'.",
      );
    }
    if (quant === "fp8") {
      quantCompatible = false;
      issues.push(
        "INCOMPATIBLE_RUNTIME_WEIGHT_QUANT: FP8 (8.0 bpw) is a vLLM / TensorRT-LLM format; for Ollama / llama.cpp 8-bit GGUF weights (8.5 bpw incl. FP16 scales), use quant='q8_0'.",
      );
    } else if (quant === "nvfp4") {
      quantCompatible = false;
      issues.push(
        "INCOMPATIBLE_RUNTIME_WEIGHT_QUANT: Ollama / llama.cpp do not execute Blackwell native NVFP4 checkpoints; use vLLM / TensorRT-LLM or switch to Q4_K_M / MXFP4.",
      );
    } else if (quant === "mxfp4" && model.ollamaDefaultQuant !== "mxfp4" && model.id !== "custom") {
      quantCompatible = false;
      issues.push(
        `INCOMPATIBLE_RUNTIME_WEIGHT_QUANT: '${model.id}' does not ship an official native MXFP4 Ollama artifact; use a standard GGUF quant such as q4_k_m.`,
      );
    }
  } else {
    // vLLM / TRT-LLM
    if (kvQuant === "q8_0" || kvQuant === "q4_0") {
      kvCacheCompatible = false;
      suggestedKvQuant = "fp8";
      issues.push(
        `INCOMPATIBLE_RUNTIME_KV_QUANT: ${runtime} does not natively support GGML ${kvQuant.toUpperCase()} KV cache. Use kvQuant='fp8' or 'fp16' for ${runtime}, or switch runtime to 'ollama'.`,
      );
    }
    if (GGUF_ONLY_QUANTS.has(quant)) {
      quantCompatible = false;
      issues.push(
        `INCOMPATIBLE_RUNTIME_WEIGHT_QUANT: ${runtime} cannot auto-quantize BF16 Hugging Face checkpoints to GGUF ${quant.toUpperCase()}; use fp16, bf16, fp8, or nvfp4 for ${runtime}, or switch runtime to 'ollama'.`,
      );
    } else if (quant === "mxfp4" && model.ollamaDefaultQuant !== "mxfp4" && model.id !== "custom") {
      quantCompatible = false;
      issues.push(
        `INCOMPATIBLE_RUNTIME_WEIGHT_QUANT: '${model.id}' does not ship a native MXFP4 checkpoint for ${runtime}; use fp16, bf16, fp8, or nvfp4.`,
      );
    } else if (quant === "nvfp4" && supportsNvfp4 === false) {
      quantCompatible = false;
      issues.push(
        `INCOMPATIBLE_HARDWARE_WEIGHT_QUANT: NVFP4 requires NVIDIA Blackwell hardware (supportsNvfp4: true).`,
      );
    }
  }

  return {
    runtime,
    supported: platformCompatible && quantCompatible && kvCacheCompatible,
    platformCompatible,
    quantCompatible,
    kvCacheCompatible,
    ...(suggestedKvQuant ? { suggestedKvQuant } : {}),
    issues,
  };
}

/**
 * Computes the exact minimum number of identical GPUs (1..64) required to fit totalVramGiB
 * by recomputing effectiveUsableGiB(n) for every candidate count n = 1..maxCards with the
 * exact same per-GPU VRAM, interconnect, and usableRatio (never linear extrapolation).
 *
 * Returns:
 * - For unified memory (Apple Silicon UMA): 1 if it fits on the single UMA host, else null.
 * - For discrete GPUs: minimum n in [1, maxCards] such that effectiveUsableGiB(n) >= totalVramGiB
 *   (and effectiveUsableGiB(n-1) < totalVramGiB for n > 1), or null if >maxCards GPUs are needed.
 */
export function findRequiredGpus(
  hardware: HardwareInput,
  totalVramGiB: number,
  maxCards = MAX_GPU_COUNT,
): number | null {
  const validated = validateHardwareInput(hardware);
  if (typeof totalVramGiB !== "number" || !Number.isFinite(totalVramGiB) || totalVramGiB <= 0) {
    throw new ValidationError("INVALID_INPUT", "totalVramGiB must be a positive finite number");
  }
  if (
    typeof maxCards !== "number" ||
    !Number.isSafeInteger(maxCards) ||
    maxCards < 1 ||
    maxCards > MAX_GPU_COUNT
  ) {
    throw new ValidationError(
      "INVALID_INPUT",
      `maxCards must be a safe integer between 1 and ${MAX_GPU_COUNT}`,
    );
  }
  const capLimit = maxCards;

  if (validated.unified) {
    const cap = calculateMultiGpuCapacity(hardware).effectiveUsableGiB;
    return totalVramGiB <= cap ? 1 : null;
  }

  for (let n = 1; n <= capLimit; n += 1) {
    const cap = calculateMultiGpuCapacity({
      vramGiB: validated.vramPerCardGiB,
      gpus: n,
      unified: false,
      usableRatio: validated.usableRatio,
      interconnect: validated.interconnect,
    }).effectiveUsableGiB;
    if (cap >= totalVramGiB) {
      return n;
    }
  }
  return null;
}

export function evaluateHardwareFit(
  hardware: HardwareInput,
  breakdown: VramBreakdown,
  options: { batchSize: number; runtime: RuntimeId },
): HardwareEvaluation {
  const validated = validateHardwareInput(hardware);
  const capacity = calculateMultiGpuCapacity(hardware);
  const runtimePreset = getRuntimeById(options.runtime);
  const batchSize = validateBatchSize(options.batchSize);

  const usableGiB = capacity.effectiveUsableGiB;
  const headroomGiB = normalizeZero(usableGiB - breakdown.totalVramGiB);
  const headroomPct = normalizeZero((headroomGiB / usableGiB) * 100);
  const requiredGpus = findRequiredGpus(hardware, breakdown.totalVramGiB, MAX_GPU_COUNT);

  let verdict: FitVerdict;
  let verdictLabel: string;

  if (headroomGiB >= 0 && headroomPct >= 15) {
    verdict = "comfortable";
    verdictLabel = "Comfortable";
  } else if (headroomGiB >= 0) {
    verdict = "tight";
    verdictLabel = "Tight";
  } else if (validated.unified) {
    // Apple Silicon UMA: CPU offload cannot bypass the shared 75% wired GPU pool.
    verdict = "wont_fit";
    verdictLabel = "Won't Fit";
  } else if (
    validated.gpuCount === 1 &&
    requiredGpus !== null &&
    requiredGpus >= 2 &&
    requiredGpus <= 8
  ) {
    verdict = "offload";
    verdictLabel = `Offload / ${requiredGpus}x GPU`;
  } else if (validated.gpuCount > 1 && breakdown.totalVramGiB <= usableGiB * 2) {
    verdict = "offload";
    verdictLabel =
      requiredGpus !== null
        ? `Offload / ${requiredGpus}x GPU`
        : "Offload Required";
  } else {
    verdict = "wont_fit";
    verdictLabel = "Won't Fit";
  }

  const platformFactor = validated.unified ? 0.88 : 1.0;
  const multiGpuFactor =
    validated.gpuCount > 1 ? capacity.bandwidthEfficiency : 1.0;
  const effectiveBandwidthGBs = normalizeZero(
    validated.bandwidthGBs *
      runtimePreset.bandwidthEfficiency *
      platformFactor *
      multiGpuFactor,
  );

  // Convert GiB traffic to decimal GB so GB/s / GB = tok/s is dimensionally exact.
  const stepMemoryTrafficGB = Math.max(
    0.25,
    (breakdown.activeWeightsGiB + breakdown.kvCacheGiB) * GIB_TO_DECIMAL_GB,
  );
  const batchContentionFactor = 1 / (1 + 0.06 * (batchSize - 1));
  const estimatedTokPerSec = normalizeZero(
    (effectiveBandwidthGBs / stepMemoryTrafficGB) * batchContentionFactor,
  );
  const aggregateTokPerSec = normalizeZero(estimatedTokPerSec * batchSize);

  return {
    hardwareName: validated.name,
    capacity,
    verdict,
    verdictLabel,
    headroomGiB,
    headroomPct,
    requiredGpus,
    estimatedTokPerSec,
    aggregateTokPerSec,
    effectiveBandwidthGBs,
  };
}

function assertAllowedTopLevelKeys(
  raw: Record<string, unknown>,
  allowed: ReadonlySet<string>,
  fnName: string,
): void {
  const unknown = Object.keys(raw).filter((k) => !allowed.has(k));
  if (unknown.length > 0) {
    throw new ValidationError(
      "INVALID_INPUT",
      `${fnName}: unexpected property(ies): ${unknown.join(", ")}`,
    );
  }
}

/**
 * High-level VRAM estimator for starter or custom models with optional hardware fit evaluation.
 */
export function estimateVram(input: EstimateVramInput): EstimateVramResult {
  if (typeof input !== "object" || input === null || Array.isArray(input)) {
    throw new ValidationError("INVALID_INPUT", "Input must be an object");
  }
  const rawObj = input as unknown as Record<string, unknown>;
  assertAllowedTopLevelKeys(rawObj, ESTIMATE_ALLOWED_KEYS, "estimateVram");

  const model = resolveModel(input);
  const quantIdRaw = rawObj.quant === undefined ? model.defaultQuant : rawObj.quant;
  const quant = getQuantById(quantIdRaw as QuantId);
  const kvQuantIdRaw = rawObj.kvQuant === undefined ? "fp16" : rawObj.kvQuant;
  const kvQuant = getKvQuantById(kvQuantIdRaw as KvQuantId);
  const runtimeIdRaw = rawObj.runtime === undefined ? "ollama" : rawObj.runtime;
  const runtime = getRuntimeById(runtimeIdRaw as RuntimeId);
  const contextLength = validateContextLength(rawObj.contextLength);
  const batchSize = validateBatchSize(rawObj.batchSize);

  if (rawObj.includeVision !== undefined && typeof rawObj.includeVision !== "boolean") {
    throw new ValidationError("INVALID_INPUT", "includeVision must be a boolean");
  }
  const includeVision = rawObj.includeVision === true;

  const validatedHardware =
    rawObj.hardware !== undefined
      ? validateHardwareInput(rawObj.hardware as HardwareInput)
      : undefined;

  const breakdown = calculateVramBreakdown(model, {
    quant: quant.id,
    contextLength,
    kvQuant: kvQuant.id,
    batchSize,
    runtime: runtime.id,
    includeVision,
  });

  const runtimeCompatibility = evaluateRuntimeCompatibility({
    model,
    quant: quant.id,
    kvQuant: kvQuant.id,
    runtime: runtime.id,
    ...(validatedHardware !== undefined
      ? {
          supportsNvfp4: validatedHardware.supportsNvfp4,
          unified: validatedHardware.unified,
        }
      : {}),
  });

  const warnings: string[] = [];
  if (breakdown.exceedsNativeContext) {
    warnings.push(
      `NATIVE_CONTEXT_EXCEEDED: Effective context (${breakdown.effectiveContext} tokens) exceeds ${model.shortName}'s verified native context (${model.nativeContext} tokens).`,
    );
  }
  if (includeVision && !model.vision) {
    warnings.push(
      `VISION_IGNORED_TEXT_ONLY_MODEL: '${model.id}' is text-only (no vision mmproj spec); vision overhead remains 0 GiB.`,
    );
  }
  for (const issue of runtimeCompatibility.issues) {
    warnings.push(issue);
  }

  const hardwareFitRaw =
    rawObj.hardware !== undefined
      ? evaluateHardwareFit(rawObj.hardware as HardwareInput, breakdown, {
          batchSize,
          runtime: runtime.id,
        })
      : undefined;

  const hardwareFit =
    hardwareFitRaw && !runtimeCompatibility.platformCompatible
      ? {
          ...hardwareFitRaw,
          verdictLabel: `${hardwareFitRaw.verdictLabel} (Capacity Only)`,
        }
      : hardwareFitRaw;

  if (hardwareFit && hardwareFit.requiredGpus === null) {
    if (hardwareFit.capacity.unified) {
      warnings.push(
        `UMA_CAPACITY_EXCEEDED: Required memory (${breakdown.totalVramGiB.toFixed(2)} GiB) exceeds single-host unified memory cap (${hardwareFit.capacity.effectiveUsableGiB.toFixed(2)} GiB); multi-GPU scaling is unavailable for unified memory.`,
      );
    } else {
      warnings.push(
        `REQUIRED_GPUS_EXCEEDS_LIMIT: Required memory (${breakdown.totalVramGiB.toFixed(2)} GiB) exceeds maximum ${MAX_GPU_COUNT}-GPU effective capacity for ${hardwareFit.capacity.vramPerCardGiB} GiB cards.`,
      );
    }
  }

  return {
    model: {
      id: model.id,
      name: model.name,
      totalParamsB: model.totalParamsB,
      activeParamsB: model.activeParamsB,
      isMoE: model.isMoE,
      layers: model.layers,
      nHeads: model.nHeads,
      kvHeads: model.kvHeads,
      headDim: model.headDim,
      nativeContext: model.nativeContext,
      kvCacheType: model.kvCacheType,
      hasVision: Boolean(model.vision),
      ...(model.hfRepo ? { hfRepo: model.hfRepo } : {}),
    },
    config: {
      quant: quant.id,
      bitsPerWeight: quant.bitsPerWeight,
      contextLength,
      kvQuant: kvQuant.id,
      kvBytesPerElement: kvQuant.bytesPerElement,
      batchSize,
      runtime: runtime.id,
      includeVision: breakdown.visionEnabled,
    },
    breakdown,
    runtimeCompatibility,
    ...(hardwareFit ? { hardwareFit } : {}),
    warnings,
  };
}

/**
 * Rounds headroomGiB to 4 decimals without ever rounding a negative deficit up to 0
 * (guarantees fitsInMemory === (headroomGiB >= 0) across producer, Draft-07 schema, and validator).
 */
function roundReportHeadroomGiB(rawHeadroom: number): number {
  const rounded = normalizeZero(rawHeadroom, 4);
  if (rawHeadroom < 0 && rounded >= 0) {
    return -0.0001;
  }
  return rounded;
}

/**
 * Generates a SchemaStore-conformant VRAM sizing report (*.vram-report.json).
 */
export function buildSizingReport(
  input: EstimateVramInput & { hardware: HardwareInput; generatedAt?: string },
): VramSizingReport {
  if (typeof input !== "object" || input === null || Array.isArray(input)) {
    throw new ValidationError("INVALID_INPUT", "Input must be an object");
  }
  const rawObj = input as unknown as Record<string, unknown>;
  assertAllowedTopLevelKeys(rawObj, REPORT_ALLOWED_KEYS, "buildSizingReport");

  if (rawObj.hardware === undefined) {
    throw new ValidationError(
      "MISSING_HARDWARE",
      "buildSizingReport requires a 'hardware' specification.",
    );
  }

  let generatedAt: string;
  if (rawObj.generatedAt !== undefined) {
    if (!isValidRfc3339DateTime(rawObj.generatedAt)) {
      throw new ValidationError(
        "INVALID_TIMESTAMP",
        "generatedAt must be a valid RFC 3339 date-time string (e.g. 2026-12-31T12:00:00.000Z)",
      );
    }
    generatedAt = rawObj.generatedAt;
  } else {
    generatedAt = new Date().toISOString();
  }

  const estimateInput: EstimateVramInput = {
    ...(rawObj.model !== undefined ? { model: rawObj.model as string } : {}),
    ...(rawObj.customModel !== undefined
      ? { customModel: rawObj.customModel as EstimateVramInput["customModel"] }
      : {}),
    ...(rawObj.quant !== undefined ? { quant: rawObj.quant as QuantId } : {}),
    ...(rawObj.contextLength !== undefined
      ? { contextLength: rawObj.contextLength as number }
      : {}),
    ...(rawObj.kvQuant !== undefined ? { kvQuant: rawObj.kvQuant as KvQuantId } : {}),
    ...(rawObj.batchSize !== undefined ? { batchSize: rawObj.batchSize as number } : {}),
    ...(rawObj.runtime !== undefined ? { runtime: rawObj.runtime as RuntimeId } : {}),
    ...(rawObj.includeVision !== undefined
      ? { includeVision: rawObj.includeVision as boolean }
      : {}),
    hardware: rawObj.hardware as HardwareInput,
  };

  const result = estimateVram(estimateInput);
  const hw = result.hardwareFit!;
  const b = result.breakdown;
  const r2 = (v: number) => normalizeZero(v, 2);
  const r4 = (v: number) => normalizeZero(v, 4);

  const headroomGiB = roundReportHeadroomGiB(hw.headroomGiB);
  const fitsInMemory = hw.headroomGiB >= 0;

  return {
    schemaVersion: "1.0.0",
    tool: "llm-vram-calc",
    generatedAt,
    model: result.model,
    configuration: result.config,
    hardware: {
      name: hw.hardwareName,
      vramPerCardGiB: hw.capacity.vramPerCardGiB,
      gpuCount: hw.capacity.gpuCount,
      unified: hw.capacity.unified,
      usableRatio: hw.capacity.usableRatio,
      interconnect: hw.capacity.interconnect,
      rawTotalGiB: r4(hw.capacity.rawTotalGiB),
      multiGpuOverheadGiB: r2(hw.capacity.multiGpuOverheadGiB),
      effectiveUsableGiB: r4(hw.capacity.effectiveUsableGiB),
    },
    breakdown: {
      modelWeightsGiB: r4(b.modelWeightsGiB),
      activeWeightsGiB: r4(b.activeWeightsGiB),
      kvCacheGiB: r4(b.kvCacheGiB),
      kvCachePerTokenKiB: r2(b.kvCachePerTokenKiB),
      overheadGiB: r4(b.overheadGiB),
      visionMmprojGiB: r4(b.visionMmprojGiB),
      visionImageTokens: b.visionImageTokens,
      visionEnabled: b.visionEnabled,
      effectiveContext: b.effectiveContext,
      totalVramGiB: r4(b.totalVramGiB),
      weightsSharePct: r2(b.weightsSharePct),
      kvSharePct: r2(b.kvSharePct),
      overheadSharePct: r2(b.overheadSharePct),
      visionSharePct: r2(b.visionSharePct),
      kvFormula: b.kvFormula,
      usedMeasuredWeights: b.usedMeasuredWeights,
      exceedsNativeContext: b.exceedsNativeContext,
    },
    evaluation: {
      verdict: hw.verdict,
      verdictLabel: hw.verdictLabel,
      fitsInMemory,
      headroomGiB,
      headroomPct: r2(hw.headroomPct),
      requiredGpus: hw.requiredGpus,
      estimatedTokPerSec: r2(hw.estimatedTokPerSec),
      aggregateTokPerSec: r2(hw.aggregateTokPerSec),
      runtimeCompatible: result.runtimeCompatibility.supported,
      quantCompatible: result.runtimeCompatibility.quantCompatible,
      kvCacheCompatible: result.runtimeCompatibility.kvCacheCompatible,
    },
    warnings: result.warnings,
  };
}
