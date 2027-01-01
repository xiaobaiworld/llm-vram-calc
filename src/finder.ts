import {
  calculateVramBreakdown,
  evaluateHardwareFit,
  evaluateRuntimeCompatibility,
  MAX_CONTEXT_LENGTH,
  MIN_CONTEXT_LENGTH,
} from "./calculator.js";
import {
  getKvQuantById,
  getRuntimeById,
  STARTER_MODELS,
  validateModelSpec,
} from "./catalog.js";
import {
  calculateMultiGpuCapacity,
  normalizeZero,
  validateHardwareInput,
} from "./hardware.js";
import {
  ValidationError,
  type FindFittingModelsInput,
  type FindFittingModelsResult,
  type FitModelResult,
  type KvQuantId,
  type ModelSpec,
  type ModelUseCase,
  type QuantId,
  type ReverseFitTier,
  type RuntimeId,
  type VramBreakdown,
} from "./types.js";

/** Quality-descending quantization ladder for Ollama / llama.cpp GGUF runtimes. */
const OLLAMA_QUANT_LADDER: readonly QuantId[] = [
  "q8_0",
  "q6_k",
  "q5_k_m",
  "q4_k_m",
  "q4_0",
  "fp4",
  "q3_k_m",
];

/** Quality-descending quantization ladder for vLLM / TensorRT-LLM runtimes (no GGUF K-quants). */
const VLLM_QUANT_LADDER: readonly QuantId[] = [
  "fp16",
  "fp8",
  "nvfp4",
];

const QUANT_RANK_ORDER: readonly QuantId[] = [
  "fp16",
  "bf16",
  "q8_0",
  "fp8",
  "q6_k",
  "q5_k_m",
  "q4_k_m",
  "q4_0",
  "mxfp4",
  "nvfp4",
  "fp4",
  "q3_k_m",
  "q2_k",
];

const QUANT_DISPLAY_LABEL: Record<QuantId, string> = {
  fp16: "FP16",
  bf16: "BF16",
  q8_0: "Q8_0 (8.5b)",
  fp8: "FP8 (8.0b)",
  q6_k: "Q6_K",
  q5_k_m: "Q5_K_M",
  q4_k_m: "Q4_K_M",
  q4_0: "Q4_0",
  mxfp4: "MXFP4 (Native)",
  nvfp4: "NVFP4",
  fp4: "IQ4_XS",
  q3_k_m: "Q3_K_M",
  q2_k: "Q2_K",
};

const VALID_USE_CASES = new Set(["all", "coding", "reasoning", "vision", "edge"]);

const FINDER_ALLOWED_KEYS = new Set([
  "hardware",
  "contextLength",
  "kvQuant",
  "runtime",
  "useCase",
  "includeVision",
  "models",
]);

function modelMatchesUseCase(
  model: ModelSpec,
  useCase: "all" | ModelUseCase,
): boolean {
  if (useCase === "all") return true;
  if (useCase === "vision") {
    return Boolean(model.vision || model.useCases.includes("vision"));
  }
  if (useCase === "edge") {
    return model.totalParamsB <= 9 || model.useCases.includes("edge");
  }
  return model.useCases.includes(useCase);
}

/**
 * Hardware-First Reverse Finder:
 * - Normalizes unsupported runtime/KV combinations explicitly with warnings BEFORE ranking
 *   (Ollama FP8 -> Q8_0; vLLM/TRT GGML Q8_0/Q4_0 -> FP8).
 * - Filters EVERY ladder candidate and fallback using the exact same evaluateRuntimeCompatibility
 *   function as estimateVram so incompatible weight/KV/hardware combinations are NEVER recommended.
 * - Re-verifies every positive recommendation for runtime compatibility and nonnegative headroom.
 * - Validates every supplied ModelSpec (including custom models[] overrides) before arithmetic.
 * - Sorts deterministically: tier -> totalParamsB desc -> quant rank -> modelId.
 */
export function findFittingModels(
  input: FindFittingModelsInput,
): FindFittingModelsResult {
  if (typeof input !== "object" || input === null || Array.isArray(input)) {
    throw new ValidationError("INVALID_INPUT", "Input must be an object");
  }
  const rawObj = input as unknown as Record<string, unknown>;
  const unknownKeys = Object.keys(rawObj).filter((k) => !FINDER_ALLOWED_KEYS.has(k));
  if (unknownKeys.length > 0) {
    throw new ValidationError(
      "INVALID_INPUT",
      `findFittingModels: unexpected property(ies): ${unknownKeys.join(", ")}`,
    );
  }
  if (rawObj.hardware === undefined) {
    throw new ValidationError("MISSING_HARDWARE", "hardware specification is required");
  }

  const hw = validateHardwareInput(rawObj.hardware as FindFittingModelsInput["hardware"]);
  const capacity = calculateMultiGpuCapacity(
    rawObj.hardware as FindFittingModelsInput["hardware"],
  );

  const contextLength = rawObj.contextLength === undefined ? 8192 : rawObj.contextLength;
  if (
    typeof contextLength !== "number" ||
    !Number.isFinite(contextLength) ||
    !Number.isInteger(contextLength) ||
    contextLength < MIN_CONTEXT_LENGTH ||
    contextLength > MAX_CONTEXT_LENGTH
  ) {
    throw new ValidationError(
      "INVALID_CONTEXT_LENGTH",
      `contextLength must be an integer between ${MIN_CONTEXT_LENGTH} and ${MAX_CONTEXT_LENGTH}`,
    );
  }

  const runtimeRaw = rawObj.runtime === undefined ? "ollama" : rawObj.runtime;
  const runtimeId = getRuntimeById(runtimeRaw as RuntimeId).id;

  const requestedKvRaw = rawObj.kvQuant === undefined ? "fp16" : rawObj.kvQuant;
  const requestedKvQuant = getKvQuantById(requestedKvRaw as KvQuantId).id;

  const useCaseRaw = rawObj.useCase === undefined ? "all" : rawObj.useCase;
  if (typeof useCaseRaw !== "string" || !VALID_USE_CASES.has(useCaseRaw)) {
    throw new ValidationError(
      "INVALID_USE_CASE",
      'useCase must be one of "all", "coding", "reasoning", "vision", "edge"',
    );
  }
  const useCase = useCaseRaw as "all" | ModelUseCase;

  if (rawObj.includeVision !== undefined && typeof rawObj.includeVision !== "boolean") {
    throw new ValidationError("INVALID_INPUT", "includeVision must be a boolean");
  }

  let catalog: readonly ModelSpec[];
  if (rawObj.models !== undefined) {
    if (!Array.isArray(rawObj.models)) {
      throw new ValidationError("INVALID_INPUT", "models must be an array of ModelSpec objects");
    }
    for (const m of rawObj.models) {
      validateModelSpec(m as ModelSpec);
    }
    catalog = rawObj.models as readonly ModelSpec[];
  } else {
    catalog = STARTER_MODELS;
  }

  const warnings: string[] = [];

  // Normalize unsupported runtime + KV cache combinations explicitly BEFORE ranking so
  // VRAM sizing, fit tiers, and runtime compatibility agree 100%.
  let effectiveKvQuant: KvQuantId = requestedKvQuant;
  let kvNormalized = false;
  let kvNormalizedFromFp8 = false;

  if (runtimeId === "ollama" && requestedKvQuant === "fp8") {
    effectiveKvQuant = "q8_0";
    kvNormalized = true;
    kvNormalizedFromFp8 = true;
    warnings.push(
      "KV_NORMALIZED_FP8_TO_Q8_0: Ollama / llama.cpp do not natively support 1.0 B/elem FP8 KV cache; normalized to GGML Q8_0 (34/32 B/elem) for sizing accuracy.",
    );
  } else if (
    (runtimeId === "vllm" || runtimeId === "trt") &&
    (requestedKvQuant === "q8_0" || requestedKvQuant === "q4_0")
  ) {
    effectiveKvQuant = "fp8";
    kvNormalized = true;
    warnings.push(
      `KV_NORMALIZED_GGML_TO_FP8: ${runtimeId} does not natively support GGML ${requestedKvQuant.toUpperCase()} KV cache; normalized to FP8 (1.0 B/elem) for sizing accuracy.`,
    );
  }

  const includeVision = rawObj.includeVision === true || useCase === "vision";
  const baseLadder =
    runtimeId === "vllm" || runtimeId === "trt"
      ? VLLM_QUANT_LADDER
      : OLLAMA_QUANT_LADDER;

  const platformUnsupported = hw.unified && runtimeId === "trt";
  if (platformUnsupported) {
    warnings.push(
      "INCOMPATIBLE_PLATFORM_RUNTIME: TensorRT-LLM / ExLlamaV2 requires NVIDIA CUDA GPUs and is not supported on Apple Silicon unified memory; returning 0 runnable candidates.",
    );
  }

  const filteredModels = catalog.filter((m) => modelMatchesUseCase(m, useCase));

  const matches: FitModelResult[] = filteredModels.map((model) => {
    const modelVisionOn = Boolean(includeVision && model.vision);

    // Build candidate quantization ladder and filter EVERY candidate through the shared
    // platform + runtime + hardware compatibility gate.
    const rawLadder: readonly QuantId[] =
      model.ollamaDefaultQuant === "mxfp4" ? ["mxfp4"] : baseLadder;
    const eligibleLadder = rawLadder.filter(
      (q) =>
        evaluateRuntimeCompatibility({
          model,
          quant: q,
          kvQuant: effectiveKvQuant,
          runtime: runtimeId,
          supportsNvfp4: hw.supportsNvfp4,
          unified: hw.unified,
        }).supported,
    );

    if (eligibleLadder.length === 0) {
      const refQuant = model.defaultQuant;
      const br = calculateVramBreakdown(model, {
        quant: refQuant,
        contextLength,
        kvQuant: effectiveKvQuant,
        batchSize: 1,
        runtime: runtimeId,
        includeVision: modelVisionOn,
      });
      const headroomGiB = normalizeZero(capacity.effectiveUsableGiB - br.totalVramGiB);
      const headroomPct = normalizeZero((headroomGiB / capacity.effectiveUsableGiB) * 100);
      return {
        modelId: model.id,
        modelName: model.name,
        totalParamsB: model.totalParamsB,
        activeParamsB: model.activeParamsB,
        isMoE: model.isMoE,
        nativeContext: model.nativeContext,
        recommendedQuant: null,
        recommendedQuantLabel: "Unsupported",
        totalVramGiB: br.totalVramGiB,
        headroomGiB,
        headroomPct,
        tier: "unsupported",
        tierLabel: platformUnsupported ? "Unsupported Platform" : "No Supported Candidate",
        exceedsNativeContext: br.exceedsNativeContext,
        estimatedTokPerSec: 0,
        breakdown: br,
        fitNote: platformUnsupported
          ? `Unsupported platform/runtime: TensorRT-LLM / ExLlamaV2 requires NVIDIA CUDA GPUs and cannot run on Apple Silicon unified memory.`
          : `No runtime-compatible quantization candidate available for ${model.name} on ${runtimeId}.`,
      };
    }

    let chosenQuant: QuantId | null = null;
    let chosenBreakdown: VramBreakdown | null = null;
    let chosenTier: ReverseFitTier = hw.unified ? "wont_fit" : "offload";

    let bestTightQuant: QuantId | null = null;
    let bestTightBreakdown: VramBreakdown | null = null;

    for (const qId of eligibleLadder) {
      const br = calculateVramBreakdown(model, {
        quant: qId,
        contextLength,
        kvQuant: effectiveKvQuant,
        batchSize: 1,
        runtime: runtimeId,
        includeVision: modelVisionOn,
      });
      const headroomGiB = capacity.effectiveUsableGiB - br.totalVramGiB;
      const headroomPct = (headroomGiB / capacity.effectiveUsableGiB) * 100;

      if (headroomGiB >= 0.8 && headroomPct >= 12) {
        chosenQuant = qId;
        chosenBreakdown = br;
        chosenTier = "comfortable";
        break;
      }
      if (headroomGiB >= 0 && !bestTightQuant) {
        bestTightQuant = qId;
        bestTightBreakdown = br;
      }
    }

    if (!chosenQuant && bestTightQuant && bestTightBreakdown) {
      chosenQuant = bestTightQuant;
      chosenBreakdown = bestTightBreakdown;
      chosenTier = "tight";
    }

    if (!chosenQuant || !chosenBreakdown) {
      // Fallback MUST also be an eligible quant for the active runtime & hardware
      // (prefer q4_k_m on Ollama if eligible, otherwise the most compact eligible quant).
      const fallbackQuant: QuantId =
        runtimeId === "ollama" && eligibleLadder.includes("q4_k_m")
          ? "q4_k_m"
          : eligibleLadder[eligibleLadder.length - 1]!;
      chosenQuant = fallbackQuant;
      chosenBreakdown = calculateVramBreakdown(model, {
        quant: fallbackQuant,
        contextLength,
        kvQuant: effectiveKvQuant,
        batchSize: 1,
        runtime: runtimeId,
        includeVision: modelVisionOn,
      });
      chosenTier = hw.unified ? "wont_fit" : "offload";
    }

    // Memory fit never overrides exceeding a model's verified native context window.
    if (
      (chosenTier === "comfortable" || chosenTier === "tight") &&
      chosenBreakdown.exceedsNativeContext
    ) {
      chosenTier = "exceeds_native_context";
    }

    // Final invariant verification for every positive recommendation
    if (chosenTier === "comfortable" || chosenTier === "tight") {
      const compat = evaluateRuntimeCompatibility({
        model,
        quant: chosenQuant,
        kvQuant: effectiveKvQuant,
        runtime: runtimeId,
        supportsNvfp4: hw.supportsNvfp4,
        unified: hw.unified,
      });
      if (!compat.supported || capacity.effectiveUsableGiB - chosenBreakdown.totalVramGiB < 0) {
        chosenTier = !compat.platformCompatible
          ? "unsupported"
          : hw.unified
            ? "wont_fit"
            : "offload";
      }
    }

    const headroomGiB = normalizeZero(
      capacity.effectiveUsableGiB - chosenBreakdown.totalVramGiB,
    );
    const headroomPct = normalizeZero(
      (headroomGiB / capacity.effectiveUsableGiB) * 100,
    );
    const fitEval = evaluateHardwareFit(input.hardware, chosenBreakdown, {
      batchSize: 1,
      runtime: runtimeId,
    });

    const nativeCtxK = `${Math.round(model.nativeContext / 1024)}K`;
    const tierLabel =
      chosenTier === "comfortable"
        ? "Comfortable"
        : chosenTier === "tight"
          ? "Tight Fit"
          : chosenTier === "exceeds_native_context"
            ? `Exceeds Native Ctx (${nativeCtxK})`
            : chosenTier === "wont_fit"
              ? "Won't Fit"
              : "Offload Required";

    const qDisplay = QUANT_DISPLAY_LABEL[chosenQuant];
    const absGap = normalizeZero(Math.abs(headroomGiB), 1).toFixed(1);
    const effectiveRatioPct = Math.round(capacity.usableRatio * 100);
    const fitNote =
      chosenTier === "exceeds_native_context"
        ? `Exceeds native context (${nativeCtxK}) — fits memory at ${qDisplay} (+${normalizeZero(headroomGiB, 1).toFixed(1)} GiB), but requires RoPE/YaRN scaling.`
        : chosenTier === "comfortable"
          ? `Runs full-GPU at ${qDisplay} on ${runtimeId} with +${normalizeZero(headroomGiB, 1).toFixed(1)} GiB safety headroom.`
          : chosenTier === "tight"
            ? `Fits at ${qDisplay} on ${runtimeId} with slim +${normalizeZero(headroomGiB, 2).toFixed(2)} GiB headroom.`
            : hw.unified
              ? `Exceeds Apple Silicon ${effectiveRatioPct}% wired GPU cap (${capacity.effectiveUsableGiB.toFixed(1)} GiB) by ${absGap} GiB at ${qDisplay}; CPU offload cannot bypass shared UMA.`
              : `Exceeds usable GPU VRAM by ${absGap} GiB at ${qDisplay} on ${runtimeId} — requires partial CPU offload or additional GPUs.`;

    return {
      modelId: model.id,
      modelName: model.name,
      totalParamsB: model.totalParamsB,
      activeParamsB: model.activeParamsB,
      isMoE: model.isMoE,
      nativeContext: model.nativeContext,
      recommendedQuant: chosenQuant,
      recommendedQuantLabel: qDisplay,
      totalVramGiB: chosenBreakdown.totalVramGiB,
      headroomGiB,
      headroomPct,
      tier: chosenTier,
      tierLabel,
      exceedsNativeContext: chosenBreakdown.exceedsNativeContext,
      estimatedTokPerSec: fitEval.estimatedTokPerSec,
      breakdown: chosenBreakdown,
      fitNote,
    };
  });

  const tierRank: Record<ReverseFitTier, number> = {
    comfortable: 0,
    tight: 1,
    exceeds_native_context: 2,
    offload: 3,
    wont_fit: 4,
    unsupported: 5,
  };
  const quantRank = (q: QuantId | null) =>
    q === null ? QUANT_RANK_ORDER.length : QUANT_RANK_ORDER.indexOf(q);

  matches.sort((a, b) => {
    const tDiff = tierRank[a.tier] - tierRank[b.tier];
    if (tDiff !== 0) return tDiff;
    if (a.tier !== "offload" && a.tier !== "wont_fit" && a.tier !== "unsupported") {
      if (b.totalParamsB !== a.totalParamsB) {
        return b.totalParamsB - a.totalParamsB;
      }
      const qDiff = quantRank(a.recommendedQuant) - quantRank(b.recommendedQuant);
      if (qDiff !== 0) return qDiff;
      return a.modelId.localeCompare(b.modelId);
    }
    const gapDiff = Math.abs(a.headroomGiB) - Math.abs(b.headroomGiB);
    if (gapDiff !== 0) return gapDiff;
    return a.modelId.localeCompare(b.modelId);
  });

  return {
    hardware: {
      name: hw.name,
      capacity,
    },
    config: {
      contextLength,
      requestedKvQuant,
      effectiveKvQuant,
      kvNormalized,
      kvNormalizedFromFp8,
      runtime: runtimeId,
      useCase,
      includeVision,
    },
    counts: {
      total: matches.length,
      comfortable: matches.filter((m) => m.tier === "comfortable").length,
      tight: matches.filter((m) => m.tier === "tight").length,
      exceedsNativeContext: matches.filter(
        (m) => m.tier === "exceeds_native_context",
      ).length,
      offload: matches.filter((m) => m.tier === "offload").length,
      wontFit: matches.filter((m) => m.tier === "wont_fit").length,
      unsupported: matches.filter((m) => m.tier === "unsupported").length,
    },
    matches,
    warnings,
  };
}
