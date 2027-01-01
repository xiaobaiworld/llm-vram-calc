import {
  calculateVramBreakdown,
  evaluateHardwareFit,
  MAX_CONTEXT_LENGTH,
  MIN_CONTEXT_LENGTH,
} from "./calculator.js";
import { getKvQuantById, getRuntimeById, STARTER_MODELS } from "./catalog.js";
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

/** Quality-descending quantization ladder for GGUF/local runtimes (8.5-bit GGML Q8_0). */
const GGUF_QUANT_LADDER: readonly QuantId[] = [
  "q8_0",
  "q6_k",
  "q5_k_m",
  "q4_k_m",
  "nvfp4",
  "fp4",
  "q3_k_m",
];

/** Quality-descending quantization ladder for vLLM / TRT-LLM runtimes (8.0-bit native FP8). */
const VLLM_QUANT_LADDER: readonly QuantId[] = [
  "fp8",
  "q6_k",
  "q5_k_m",
  "q4_k_m",
  "nvfp4",
  "fp4",
  "q3_k_m",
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
 * Hardware-First Reverse Finder (exact parity with vram-calculator):
 * Evaluates every model in the catalog against effective hardware memory capacity,
 * selects the highest-quality quantization that fits (comfortable -> tight -> fallback),
 * downgrades native context overflows, normalizes Ollama FP8 KV -> Q8_0, and sorts
 * deterministically by tier -> totalParamsB desc -> quant rank -> modelId.
 */
export function findFittingModels(
  input: FindFittingModelsInput,
): FindFittingModelsResult {
  if (typeof input !== "object" || input === null || Array.isArray(input)) {
    throw new ValidationError("INVALID_INPUT", "Input must be an object");
  }
  if (!input.hardware) {
    throw new ValidationError("MISSING_HARDWARE", "hardware specification is required");
  }

  const hw = validateHardwareInput(input.hardware);
  const capacity = calculateMultiGpuCapacity(input.hardware);

  const contextLength = input.contextLength ?? 8192;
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

  const runtimeId: RuntimeId = input.runtime ?? "ollama";
  getRuntimeById(runtimeId);

  const requestedKvQuant: KvQuantId = input.kvQuant ?? "fp16";
  getKvQuantById(requestedKvQuant);

  const useCase = input.useCase ?? "all";
  if (typeof useCase !== "string" || !VALID_USE_CASES.has(useCase)) {
    throw new ValidationError(
      "INVALID_USE_CASE",
      'useCase must be one of "all", "coding", "reasoning", "vision", "edge"',
    );
  }

  if (input.includeVision !== undefined && typeof input.includeVision !== "boolean") {
    throw new ValidationError("INVALID_INPUT", "includeVision must be a boolean");
  }

  const warnings: string[] = [];

  // Codex R2 P0-B parity: normalize FP8 KV -> GGML Q8_0 on Ollama/llama.cpp so
  // VRAM budget and fit tiers never rely on unsupported 1.0 B/elem FP8 KV.
  const kvNormalizedFromFp8 = requestedKvQuant === "fp8" && runtimeId === "ollama";
  const effectiveKvQuant: KvQuantId = kvNormalizedFromFp8 ? "q8_0" : requestedKvQuant;
  if (kvNormalizedFromFp8) {
    warnings.push(
      "KV_NORMALIZED_FP8_TO_Q8_0: Ollama / llama.cpp do not natively support 1.0 B/elem FP8 KV cache; normalized to GGML Q8_0 (34/32 B/elem) for sizing accuracy.",
    );
  }

  const includeVision = Boolean(input.includeVision) || useCase === "vision";
  const baseLadder =
    runtimeId === "vllm" || runtimeId === "trt"
      ? VLLM_QUANT_LADDER
      : GGUF_QUANT_LADDER;

  const catalog = input.models ?? STARTER_MODELS;
  const filteredModels = catalog.filter((m) =>
    modelMatchesUseCase(m, useCase as "all" | ModelUseCase),
  );

  const matches: FitModelResult[] = filteredModels.map((model) => {
    const modelVisionOn = Boolean(includeVision && model.vision);
    const modelLadder: readonly QuantId[] =
      model.ollamaDefaultQuant === "mxfp4"
        ? ["mxfp4"]
        : baseLadder.filter((q) => q !== "nvfp4" || hw.supportsNvfp4);

    let chosenQuant: QuantId | null = null;
    let chosenBreakdown: VramBreakdown | null = null;
    let chosenTier: ReverseFitTier = hw.unified ? "wont_fit" : "offload";

    let bestTightQuant: QuantId | null = null;
    let bestTightBreakdown: VramBreakdown | null = null;

    for (const qId of modelLadder) {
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
      const fallbackQuant: QuantId =
        model.ollamaDefaultQuant === "mxfp4" ? "mxfp4" : "q4_k_m";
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
      chosenTier !== "offload" &&
      chosenTier !== "wont_fit" &&
      chosenBreakdown.exceedsNativeContext
    ) {
      chosenTier = "exceeds_native_context";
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
    const fitNote =
      chosenTier === "exceeds_native_context"
        ? `Exceeds native context (${nativeCtxK}) — fits memory at ${qDisplay} (+${normalizeZero(headroomGiB, 1).toFixed(1)} GiB), but requires RoPE/YaRN scaling.`
        : chosenTier === "comfortable"
          ? `Runs full-GPU at ${qDisplay} with +${normalizeZero(headroomGiB, 1).toFixed(1)} GiB safety headroom.`
          : chosenTier === "tight"
            ? `Fits at ${qDisplay} with slim +${normalizeZero(headroomGiB, 2).toFixed(2)} GiB headroom — enable Q8_0 KV cache for longer prompts.`
            : hw.unified
              ? `Exceeds Apple Silicon 75% wired GPU cap (${capacity.effectiveUsableGiB.toFixed(1)} GiB) by ${absGap} GiB; CPU offload cannot bypass shared UMA.`
              : `Exceeds usable GPU VRAM by ${absGap} GiB at ${qDisplay} — requires partial CPU offload (-ngl) or additional GPUs.`;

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
  };
  const quantRank = (q: QuantId) => QUANT_RANK_ORDER.indexOf(q);

  // Strict deterministic sort matching vram-calculator P2-03:
  // Fitting tiers: tier asc -> exact totalParamsB desc -> quant rank asc -> modelId asc
  // Non-fitting tiers: tier asc -> abs(headroomGiB) asc -> modelId asc
  matches.sort((a, b) => {
    const tDiff = tierRank[a.tier] - tierRank[b.tier];
    if (tDiff !== 0) return tDiff;
    if (a.tier !== "offload" && a.tier !== "wont_fit") {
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
      kvNormalizedFromFp8,
      runtime: runtimeId,
      useCase: useCase as "all" | ModelUseCase,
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
    },
    matches,
    warnings,
  };
}
