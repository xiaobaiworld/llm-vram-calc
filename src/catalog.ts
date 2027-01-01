import { unicodeCodePointLength } from "./rfc3339.js";
import {
  ValidationError,
  type CustomModelConfig,
  type KvQuantId,
  type KvQuantOption,
  type ModelSpec,
  type QuantId,
  type QuantOption,
  type RuntimeId,
  type RuntimePreset,
} from "./types.js";

/**
 * Lean starter catalog of 12 flagship Hugging Face verified open-weight models.
 * Covers dense, MoE, hybrid Sliding Window Attention (SWA), multimodal vision (mmproj),
 * and native MXFP4 architectures.
 */
export const STARTER_MODELS: readonly ModelSpec[] = [
  {
    id: "llama-3.3-70b",
    name: "Llama 3.3 70B",
    shortName: "Llama 3.3 70B",
    family: "llama",
    totalParamsB: 70.6,
    activeParamsB: 70.6,
    isMoE: false,
    layers: 80,
    nHeads: 64,
    kvHeads: 8,
    headDim: 128,
    nativeContext: 131072,
    kvCacheType: "gqa",
    useCases: ["reasoning", "coding"],
    hfRepo: "meta-llama/Llama-3.3-70B-Instruct",
    license: "Llama-3.3",
    ollamaTag: "llama3.3:70b",
    defaultQuant: "q4_k_m",
    notes:
      "Meta flagship dense 70B model (80L, 8 KV heads = 320 KiB/tok FP16 KV). Needs 48 GiB+ VRAM for Q4_K_M or 80 GiB for FP8.",
  },
  {
    id: "llama-3.1-8b",
    name: "Llama 3.1 8B",
    shortName: "Llama 3.1 8B",
    family: "llama",
    totalParamsB: 8.03,
    activeParamsB: 8.03,
    isMoE: false,
    layers: 32,
    nHeads: 32,
    kvHeads: 8,
    headDim: 128,
    nativeContext: 131072,
    kvCacheType: "gqa",
    useCases: ["edge"],
    hfRepo: "meta-llama/Llama-3.1-8B-Instruct",
    license: "Llama-3.1",
    ollamaTag: "llama3.1:8b",
    defaultQuant: "q4_k_m",
    notes:
      "Classic 8B baseline (32L, 8 KV heads = 128 KiB/tok FP16 KV). Fits 8–12 GiB consumer GPUs at Q4_K_M.",
  },
  {
    id: "qwen-3-32b",
    name: "Qwen3-32B",
    shortName: "Qwen3 32B",
    family: "qwen",
    totalParamsB: 32.8,
    activeParamsB: 32.8,
    isMoE: false,
    layers: 64,
    nHeads: 64,
    kvHeads: 8,
    headDim: 128,
    nativeContext: 32768,
    kvCacheType: "gqa",
    useCases: ["reasoning", "coding"],
    hfRepo: "Qwen/Qwen3-32B",
    license: "Apache-2.0",
    ollamaTag: "qwen3:32b",
    defaultQuant: "q4_k_m",
    notes:
      "32.8B dense model (64L, 8 KV heads, 32K native context; 131K requires YaRN scaling). Fits a 24 GiB GPU tightly at Q4_K_M with 8K FP16 KV (22.01 GiB; 16K FP16 KV is 24.01 GiB and needs Q8_0 KV or >24 GiB) and 32 GiB GPUs up to 32K context.",
  },
  {
    id: "qwen-3-30b-a3b",
    name: "Qwen3-30B-A3B (MoE)",
    shortName: "Qwen3 30B-A3B",
    family: "qwen",
    totalParamsB: 30.5,
    activeParamsB: 3.3,
    isMoE: true,
    layers: 48,
    nHeads: 32,
    kvHeads: 4,
    headDim: 128,
    nativeContext: 32768,
    kvCacheType: "gqa",
    useCases: ["reasoning", "coding"],
    hfRepo: "Qwen/Qwen3-30B-A3B",
    license: "Apache-2.0",
    ollamaTag: "qwen3:30b-a3b",
    defaultQuant: "q4_k_m",
    notes:
      "30.5B total MoE with 3.3B active parameters per token (48L, 4 KV heads, 32K native context). Needs ~20 GiB VRAM at Q4_K_M while decoding at 3B-class bandwidth speed.",
  },
  {
    id: "qwen2.5-vl-7b",
    name: "Qwen2.5-VL-7B (Vision)",
    shortName: "Qwen2.5-VL 7B",
    family: "qwen",
    totalParamsB: 7.62,
    activeParamsB: 7.62,
    isMoE: false,
    layers: 28,
    nHeads: 28,
    kvHeads: 4,
    headDim: 128,
    nativeContext: 128000,
    kvCacheType: "gqa",
    vision: {
      mmprojFileGib: 1.26,
      visionActivationGib: 0.35,
      tokensPerImage: 1024,
      encoderName: "Qwen2.5-ViT (32L, d=1280)",
    },
    useCases: ["vision", "edge"],
    hfRepo: "Qwen/Qwen2.5-VL-7B-Instruct",
    license: "Apache-2.0",
    ollamaTag: "qwen2.5vl:7b",
    defaultQuant: "q4_k_m",
    notes:
      "Local OCR & document vision 7.62B text backbone + optional 1.26 GiB F16 ViT mmproj (+0.35 GiB buffer, 1,024 image KV tokens).",
  },
  {
    id: "deepseek-r1-distill-qwen-32b",
    name: "DeepSeek-R1-Distill-Qwen-32B",
    shortName: "R1-Distill-32B",
    family: "deepseek",
    totalParamsB: 32.8,
    activeParamsB: 32.8,
    isMoE: false,
    layers: 64,
    nHeads: 40,
    kvHeads: 8,
    headDim: 128,
    nativeContext: 131072,
    kvCacheType: "gqa",
    useCases: ["reasoning", "coding"],
    hfRepo: "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    license: "MIT",
    ollamaTag: "deepseek-r1:32b",
    defaultQuant: "q4_k_m",
    notes:
      "Popular local reasoning distill (32.8B dense, 64L, 8 KV heads). Fits a 24 GiB GPU tightly at Q4_K_M with 8K context (22.01 GiB).",
  },
  {
    id: "gemma-3-27b",
    name: "Gemma 3 27B (Vision + SWA)",
    shortName: "Gemma 3 27B",
    family: "gemma",
    totalParamsB: 27.4,
    textParamsB: 27.01,
    activeParamsB: 27.4,
    isMoE: false,
    layers: 62,
    nHeads: 32,
    kvHeads: 16,
    headDim: 128,
    nativeContext: 131072,
    kvCacheType: "swa",
    globalAttentionLayers: 10,
    slidingWindowTokens: 1024,
    vision: {
      mmprojFileGib: 0.8,
      visionActivationGib: 0.25,
      tokensPerImage: 256,
      encoderName: "SigLIP-400M ViT",
    },
    useCases: ["vision", "reasoning"],
    hfRepo: "google/gemma-3-27b-it",
    license: "Gemma",
    ollamaTag: "gemma3:27b",
    defaultQuant: "q4_k_m",
    notes:
      "Google 27B multimodal model (27.01B text backbone + 0.42B SigLIP) using 5:1 hybrid SWA (10 global + 52 local 1,024-tok layers) + optional 0.80 GiB mmproj.",
  },
  {
    id: "mistral-small-3.1-24b",
    name: "Mistral Small 3.1 24B (Vision)",
    shortName: "Mistral Small 3.1 24B",
    family: "mistral",
    totalParamsB: 23.57,
    activeParamsB: 23.57,
    isMoE: false,
    layers: 40,
    nHeads: 32,
    kvHeads: 8,
    headDim: 128,
    nativeContext: 131072,
    kvCacheType: "gqa",
    vision: {
      mmprojFileGib: 0.82,
      visionActivationGib: 0.3,
      tokensPerImage: 1024,
      encoderName: "Pixtral-400M ViT (24L, d=1024)",
    },
    useCases: ["vision"],
    hfRepo: "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    license: "Apache-2.0",
    ollamaTag: "mistral-small3.1:24b",
    defaultQuant: "q4_k_m",
    notes:
      "Multimodal 23.57B dense model (40L, 8 KV heads) built for single 24 GiB GPUs with optional 0.82 GiB Pixtral vision mmproj.",
  },
  {
    id: "phi-4-14b",
    name: "Microsoft Phi-4 14B",
    shortName: "Phi-4 14B",
    family: "other",
    totalParamsB: 14.66,
    activeParamsB: 14.66,
    isMoE: false,
    layers: 40,
    nHeads: 40,
    kvHeads: 10,
    headDim: 128,
    nativeContext: 16384,
    kvCacheType: "gqa",
    useCases: ["reasoning", "coding"],
    hfRepo: "microsoft/phi-4",
    license: "MIT",
    ollamaTag: "phi4:14b",
    defaultQuant: "q4_k_m",
    notes:
      "Microsoft 14.66B MIT-licensed dense model (40L, 10 KV heads, 16K native context). Fits 12 GiB tightly and 16 GiB comfortably at Q4_K_M.",
  },
  {
    id: "qwq-32b",
    name: "QwQ-32B (Reasoning)",
    shortName: "QwQ 32B",
    family: "qwen",
    totalParamsB: 32.76,
    activeParamsB: 32.76,
    isMoE: false,
    layers: 64,
    nHeads: 40,
    kvHeads: 8,
    headDim: 128,
    nativeContext: 40960,
    kvCacheType: "gqa",
    useCases: ["reasoning", "coding"],
    hfRepo: "Qwen/QwQ-32B",
    license: "Apache-2.0",
    ollamaTag: "qwq:32b",
    defaultQuant: "q4_k_m",
    notes:
      "Qwen RL reasoning 32.76B dense model (64L, 8 KV heads, 40K native context).",
  },
  {
    id: "gpt-oss-20b",
    name: "OpenAI gpt-oss-20b (MoE)",
    shortName: "gpt-oss-20b",
    family: "other",
    totalParamsB: 20.91,
    activeParamsB: 3.6,
    isMoE: true,
    layers: 24,
    nHeads: 64,
    kvHeads: 8,
    headDim: 64,
    nativeContext: 131072,
    kvCacheType: "swa",
    globalAttentionLayers: 12,
    slidingWindowTokens: 128,
    useCases: ["reasoning", "coding"],
    hfRepo: "openai/gpt-oss-20b",
    license: "Apache-2.0",
    ollamaTag: "gpt-oss:20b",
    ollamaDefaultQuant: "mxfp4",
    ollamaArtifactGib: 12.85,
    defaultQuant: "mxfp4",
    notes:
      "OpenAI Apache-2.0 20.91B MoE (3.6B active) with alternating 1:1 SWA-128 attention and verified 12.85 GiB native MXFP4 Ollama artifact.",
  },
  {
    id: "gpt-oss-120b",
    name: "OpenAI gpt-oss-120b (MoE)",
    shortName: "gpt-oss-120b",
    family: "other",
    totalParamsB: 116.83,
    activeParamsB: 5.1,
    isMoE: true,
    layers: 36,
    nHeads: 64,
    kvHeads: 8,
    headDim: 64,
    nativeContext: 131072,
    kvCacheType: "swa",
    globalAttentionLayers: 18,
    slidingWindowTokens: 128,
    useCases: ["reasoning", "coding"],
    hfRepo: "openai/gpt-oss-120b",
    license: "Apache-2.0",
    ollamaTag: "gpt-oss:120b",
    ollamaDefaultQuant: "mxfp4",
    ollamaArtifactGib: 60.88,
    defaultQuant: "mxfp4",
    notes:
      "OpenAI Apache-2.0 116.83B MoE (5.1B active) with alternating 1:1 SWA-128 attention and verified 60.88 GiB native MXFP4 Ollama artifact.",
  },
];

export const QUANT_OPTIONS: readonly QuantOption[] = [
  {
    id: "fp16",
    label: "FP16 (16-bit)",
    shortLabel: "FP16",
    bitsPerWeight: 16.0,
    ggufTag: "f16",
    qualityNote: "Lossless 16-bit floating-point reference precision.",
  },
  {
    id: "bf16",
    label: "BF16 (16-bit)",
    shortLabel: "BF16",
    bitsPerWeight: 16.0,
    ggufTag: "bf16",
    qualityNote: "Lossless 16-bit brain floating-point training precision.",
  },
  {
    id: "q8_0",
    label: "Q8_0 (8.5-bit GGUF)",
    shortLabel: "Q8_0",
    bitsPerWeight: 8.5,
    ggufTag: "q8_0",
    qualityNote:
      "GGML Q8_0 GGUF block (34 B / 32 weights = 8.5 bpw incl. FP16 block scales) for llama.cpp & Ollama.",
  },
  {
    id: "fp8",
    label: "FP8 (8.0-bit vLLM)",
    shortLabel: "FP8",
    bitsPerWeight: 8.0,
    ggufTag: "fp8",
    qualityNote:
      "Native 8-bit floating point (1.0 B/param) for vLLM / TensorRT-LLM on Ada, Hopper & Blackwell.",
  },
  {
    id: "q6_k",
    label: "Q6_K (6.56-bit)",
    shortLabel: "Q6_K",
    bitsPerWeight: 6.56,
    ggufTag: "q6_K",
    qualityNote: "GGML 6-bit super-block quantization (~6.56 bpw incl. scales).",
  },
  {
    id: "q5_k_m",
    label: "Q5_K_M (5.7-bit)",
    shortLabel: "Q5_K_M",
    bitsPerWeight: 5.7,
    ggufTag: "q5_K_M",
    qualityNote: "High-fidelity GGUF (~5.7 bpw incl. scales & higher-precision output tensors).",
  },
  {
    id: "q4_k_m",
    label: "Q4_K_M (4.85-bit)",
    shortLabel: "Q4_K_M",
    bitsPerWeight: 4.85,
    ggufTag: "q4_K_M",
    qualityNote:
      "GGUF Q4_K_M calibrated to real file sizes (~4.85 bpw incl. block scales & Q6_K/F16 tensors).",
  },
  {
    id: "q4_0",
    label: "Q4_0 (4.5-bit GGUF)",
    shortLabel: "Q4_0",
    bitsPerWeight: 4.5,
    ggufTag: "q4_0",
    qualityNote: "GGML Q4_0 legacy 4-bit block (18 B / 32 weights = 4.5 bpw incl. FP16 scale).",
  },
  {
    id: "mxfp4",
    label: "MXFP4 (Native 4-bit)",
    shortLabel: "MXFP4",
    bitsPerWeight: 4.5,
    ggufTag: "mxfp4",
    qualityNote:
      "Native MXFP4 checkpoint (uses verified Ollama registry GiB for gpt-oss-20b/120b, else 4.5 bpw fallback incl. unquantized norms/embeddings).",
  },
  {
    id: "nvfp4",
    label: "NVFP4 (4.5-bit Blackwell)",
    shortLabel: "NVFP4",
    bitsPerWeight: 4.5,
    ggufTag: "nvfp4",
    qualityNote: "NVIDIA Blackwell native FP4 (~4.5 bpw incl. FP8 micro-block scales).",
  },
  {
    id: "fp4",
    label: "IQ4_XS (4.25-bit)",
    shortLabel: "IQ4_XS",
    bitsPerWeight: 4.25,
    ggufTag: "iq4_xs",
    qualityNote: "Compact 4-bit GGUF quantization (4.25 bpw) for tight VRAM budgets.",
  },
  {
    id: "q3_k_m",
    label: "Q3_K_M (3.9-bit)",
    shortLabel: "Q3_K_M",
    bitsPerWeight: 3.9,
    ggufTag: "q3_K_M",
    qualityNote: "Aggressive 3-bit GGUF compression (~3.9 bpw incl. scales).",
  },
  {
    id: "q2_k",
    label: "Q2_K (3.35-bit)",
    shortLabel: "Q2_K",
    bitsPerWeight: 3.35,
    ggufTag: "q2_K",
    qualityNote: "Extreme 2-bit GGUF compression (~3.35 bpw incl. super-block scales & output head).",
  },
];

export const KV_QUANT_OPTIONS: readonly KvQuantOption[] = [
  {
    id: "fp16",
    label: "FP16 (16-bit)",
    shortLabel: "FP16",
    bytesPerElement: 2.0,
    note: "Default 2.0 B/elem precision, zero attention degradation.",
  },
  {
    id: "fp8",
    label: "FP8 (8-bit)",
    shortLabel: "FP8",
    bytesPerElement: 1.0,
    note: "Pure 1.0 B/elem FP8 KV cache (vLLM / TRT-LLM only; -50% KV vs FP16).",
  },
  {
    id: "q8_0",
    label: "Q8_0 (8.5-bit GGML)",
    shortLabel: "Q8_0",
    bytesPerElement: 34 / 32,
    note: "GGML Q8_0 block (34 B / 32 elems = 1.0625 B/elem incl. FP16 scale; Ollama / llama.cpp).",
  },
  {
    id: "q4_0",
    label: "Q4_0 (4.5-bit GGML)",
    shortLabel: "Q4_0",
    bytesPerElement: 18 / 32,
    note: "GGML Q4_0 block (18 B / 32 elems = 0.5625 B/elem incl. FP16 scale; Ollama / llama.cpp).",
  },
];

export const RUNTIME_PRESETS: readonly RuntimePreset[] = [
  {
    id: "ollama",
    label: "Ollama / llama.cpp",
    shortLabel: "Ollama / llama.cpp",
    baseOverheadGB: 0.6,
    weightOverheadRatio: 0.04,
    perBatchActivationGB: 0.15,
    bandwidthEfficiency: 0.78,
    description:
      "Lightweight C++/GGUF runtime with minimal CUDA/Metal buffer overhead.",
  },
  {
    id: "vllm",
    label: "vLLM",
    shortLabel: "vLLM",
    baseOverheadGB: 1.5,
    weightOverheadRatio: 0.1,
    perBatchActivationGB: 0.25,
    bandwidthEfficiency: 0.85,
    description:
      "Production serving engine with PagedAttention, CUDA graphs, and higher workspace reserve.",
  },
  {
    id: "trt",
    label: "TensorRT-LLM / ExLlamaV2",
    shortLabel: "TRT-LLM / ExL2",
    baseOverheadGB: 1.0,
    weightOverheadRatio: 0.07,
    perBatchActivationGB: 0.18,
    bandwidthEfficiency: 0.9,
    description:
      "Compiled/fused kernel runtime maximizing HBM & GDDR memory bandwidth efficiency.",
  },
];

const MODEL_MAP = new Map<string, ModelSpec>(STARTER_MODELS.map((m) => [m.id, m]));
const QUANT_MAP = new Map<QuantId, QuantOption>(QUANT_OPTIONS.map((q) => [q.id, q]));
const KV_QUANT_MAP = new Map<KvQuantId, KvQuantOption>(KV_QUANT_OPTIONS.map((k) => [k.id, k]));
const RUNTIME_MAP = new Map<RuntimeId, RuntimePreset>(RUNTIME_PRESETS.map((r) => [r.id, r]));

export const VALID_QUANT_IDS: ReadonlySet<string> = new Set(QUANT_OPTIONS.map((q) => q.id));
export const VALID_KV_QUANT_IDS: ReadonlySet<string> = new Set(KV_QUANT_OPTIONS.map((k) => k.id));
export const VALID_RUNTIME_IDS: ReadonlySet<string> = new Set(RUNTIME_PRESETS.map((r) => r.id));

const CUSTOM_MODEL_ALLOWED_KEYS = new Set([
  "name",
  "paramsB",
  "textParamsB",
  "activeParamsB",
  "nLayers",
  "nHeads",
  "nKvHeads",
  "headDim",
  "nativeContext",
  "visionMmprojGiB",
  "visionActivationGiB",
  "tokensPerImage",
  "defaultQuant",
  "kvCacheType",
  "mlaCompressedDim",
  "globalAttentionLayers",
  "slidingWindowTokens",
  "attentionLayers",
]);

const VALID_USE_CASE_TAGS = new Set(["coding", "reasoning", "vision", "edge"]);
const VALID_MODEL_FAMILIES = new Set(["deepseek", "qwen", "llama", "gemma", "mistral", "other"]);

const MODEL_SPEC_ALLOWED_KEYS = new Set([
  "id",
  "name",
  "shortName",
  "family",
  "totalParamsB",
  "textParamsB",
  "activeParamsB",
  "isMoE",
  "layers",
  "nHeads",
  "kvHeads",
  "headDim",
  "nativeContext",
  "kvCacheType",
  "mlaCompressedDim",
  "globalAttentionLayers",
  "slidingWindowTokens",
  "attentionLayers",
  "vision",
  "useCases",
  "hfRepo",
  "license",
  "ollamaTag",
  "ollamaDefaultQuant",
  "ollamaArtifactGib",
  "defaultQuant",
  "notes",
]);

const VISION_SPEC_ALLOWED_KEYS = new Set([
  "mmprojFileGib",
  "visionActivationGib",
  "tokensPerImage",
  "encoderName",
]);

export function getModelById(id: string): ModelSpec | undefined {
  if (typeof id !== "string") return undefined;
  return MODEL_MAP.get(id);
}

export function getQuantById(id: QuantId): QuantOption {
  if (typeof id !== "string") {
    throw new ValidationError(
      "INVALID_QUANT",
      `quant must be a string. Supported values: ${QUANT_OPTIONS.map((q) => q.id).join(", ")}.`,
    );
  }
  const found = QUANT_MAP.get(id);
  if (!found) {
    throw new ValidationError(
      "INVALID_QUANT",
      `Unsupported quantization '${id}'. Supported values: ${QUANT_OPTIONS.map((q) => q.id).join(", ")}.`,
    );
  }
  return found;
}

export function getKvQuantById(id: KvQuantId): KvQuantOption {
  if (typeof id !== "string") {
    throw new ValidationError(
      "INVALID_KV_QUANT",
      `kvQuant must be a string. Supported values: ${KV_QUANT_OPTIONS.map((k) => k.id).join(", ")}.`,
    );
  }
  const found = KV_QUANT_MAP.get(id);
  if (!found) {
    throw new ValidationError(
      "INVALID_KV_QUANT",
      `Unsupported KV cache quantization '${id}'. Supported values: ${KV_QUANT_OPTIONS.map((k) => k.id).join(", ")}.`,
    );
  }
  return found;
}

export function getRuntimeById(id: RuntimeId): RuntimePreset {
  if (typeof id !== "string") {
    throw new ValidationError(
      "INVALID_RUNTIME",
      `runtime must be a string. Supported values: ${RUNTIME_PRESETS.map((r) => r.id).join(", ")}.`,
    );
  }
  const found = RUNTIME_MAP.get(id);
  if (!found) {
    throw new ValidationError(
      "INVALID_RUNTIME",
      `Unsupported runtime '${id}'. Supported values: ${RUNTIME_PRESETS.map((r) => r.id).join(", ")}.`,
    );
  }
  return found;
}

function assertFinitePositive(value: unknown, field: string, max: number): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0 || value > max) {
    throw new ValidationError(
      "INVALID_MODEL_CONFIG",
      `${field} must be a finite number in (0, ${max}]`,
    );
  }
  return value;
}

function assertFiniteNonNegative(value: unknown, field: string, max: number): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > max) {
    throw new ValidationError(
      "INVALID_MODEL_CONFIG",
      `${field} must be a finite number in [0, ${max}]`,
    );
  }
  return value;
}

function assertIntInRange(value: unknown, field: string, min: number, max: number): number {
  if (
    typeof value !== "number" ||
    !Number.isFinite(value) ||
    !Number.isInteger(value) ||
    value < min ||
    value > max
  ) {
    throw new ValidationError(
      "INVALID_MODEL_CONFIG",
      `${field} must be an integer between ${min} and ${max}`,
    );
  }
  return value;
}

/**
 * Strictly validates any ModelSpec (including caller-supplied overrides in findFittingModels
 * or direct calls to calculateVramBreakdown) before any arithmetic executes.
 */
export function validateModelSpec(model: ModelSpec): void {
  if (typeof model !== "object" || model === null || Array.isArray(model)) {
    throw new ValidationError("INVALID_MODEL_SPEC", "model spec must be an object");
  }
  const rawObj = model as unknown as Record<string, unknown>;
  const unknownModelKeys = Object.keys(rawObj).filter((k) => !MODEL_SPEC_ALLOWED_KEYS.has(k));
  if (unknownModelKeys.length > 0) {
    throw new ValidationError(
      "INVALID_MODEL_SPEC",
      `model spec contains unexpected property(ies): ${unknownModelKeys.join(", ")}`,
    );
  }
  if (typeof model.id !== "string" || model.id.trim().length === 0 || unicodeCodePointLength(model.id) > 120) {
    throw new ValidationError("INVALID_MODEL_SPEC", "model.id must be a non-empty string (<= 120 chars)");
  }
  if (typeof model.name !== "string" || model.name.trim().length === 0 || unicodeCodePointLength(model.name) > 160) {
    throw new ValidationError("INVALID_MODEL_SPEC", "model.name must be a non-empty string (<= 160 chars)");
  }
  if (
    typeof model.shortName !== "string" ||
    model.shortName.trim().length === 0 ||
    unicodeCodePointLength(model.shortName) > 120
  ) {
    throw new ValidationError("INVALID_MODEL_SPEC", "model.shortName must be a non-empty string (<= 120 chars)");
  }
  if (typeof model.family !== "string" || !VALID_MODEL_FAMILIES.has(model.family)) {
    throw new ValidationError(
      "INVALID_MODEL_SPEC",
      'model.family must be one of "deepseek", "qwen", "llama", "gemma", "mistral", "other"',
    );
  }
  if (typeof model.notes !== "string" || unicodeCodePointLength(model.notes) > 2000) {
    throw new ValidationError("INVALID_MODEL_SPEC", "model.notes must be a string (<= 2000 chars)");
  }
  if (
    model.hfRepo !== undefined &&
    (typeof model.hfRepo !== "string" ||
      model.hfRepo.trim().length === 0 ||
      unicodeCodePointLength(model.hfRepo) > 200)
  ) {
    throw new ValidationError("INVALID_MODEL_SPEC", "model.hfRepo must be a non-empty string (<= 200 chars)");
  }
  if (
    model.license !== undefined &&
    (typeof model.license !== "string" ||
      model.license.trim().length === 0 ||
      unicodeCodePointLength(model.license) > 120)
  ) {
    throw new ValidationError("INVALID_MODEL_SPEC", "model.license must be a non-empty string (<= 120 chars)");
  }
  if (
    model.ollamaTag !== undefined &&
    (typeof model.ollamaTag !== "string" ||
      model.ollamaTag.trim().length === 0 ||
      unicodeCodePointLength(model.ollamaTag) > 120)
  ) {
    throw new ValidationError("INVALID_MODEL_SPEC", "model.ollamaTag must be a non-empty string (<= 120 chars)");
  }

  const totalParamsB = assertFinitePositive(model.totalParamsB, "model.totalParamsB", 5000);
  if (model.textParamsB !== undefined) {
    assertFinitePositive(model.textParamsB, "model.textParamsB", totalParamsB);
  }
  assertFinitePositive(model.activeParamsB, "model.activeParamsB", totalParamsB);
  if (typeof model.isMoE !== "boolean") {
    throw new ValidationError("INVALID_MODEL_SPEC", "model.isMoE must be a boolean");
  }

  const layers = assertIntInRange(model.layers, "model.layers", 1, 512);
  const kvHeads = assertIntInRange(model.kvHeads, "model.kvHeads", 1, 512);
  assertIntInRange(model.nHeads, "model.nHeads", kvHeads, 512);
  assertIntInRange(model.headDim, "model.headDim", 16, 1024);
  assertIntInRange(model.nativeContext, "model.nativeContext", 256, 10_000_000);

  if (
    model.kvCacheType !== "gqa" &&
    model.kvCacheType !== "mla" &&
    model.kvCacheType !== "swa" &&
    model.kvCacheType !== "hybrid"
  ) {
    throw new ValidationError(
      "INVALID_MODEL_SPEC",
      'model.kvCacheType must be one of "gqa", "mla", "swa", "hybrid"',
    );
  }

  if (model.kvCacheType === "mla") {
    assertIntInRange(model.mlaCompressedDim, "model.mlaCompressedDim", 16, 16384);
  } else if (model.mlaCompressedDim !== undefined) {
    assertIntInRange(model.mlaCompressedDim, "model.mlaCompressedDim", 16, 16384);
  }

  if (model.kvCacheType === "swa") {
    assertIntInRange(model.globalAttentionLayers, "model.globalAttentionLayers", 0, layers);
    assertIntInRange(model.slidingWindowTokens, "model.slidingWindowTokens", 64, 10_000_000);
  } else {
    if (model.globalAttentionLayers !== undefined) {
      assertIntInRange(model.globalAttentionLayers, "model.globalAttentionLayers", 0, layers);
    }
    if (model.slidingWindowTokens !== undefined) {
      assertIntInRange(model.slidingWindowTokens, "model.slidingWindowTokens", 64, 10_000_000);
    }
  }

  if (model.kvCacheType === "hybrid") {
    assertIntInRange(model.attentionLayers, "model.attentionLayers", 1, layers);
  } else if (model.attentionLayers !== undefined) {
    assertIntInRange(model.attentionLayers, "model.attentionLayers", 1, layers);
  }

  if (model.vision !== undefined) {
    if (typeof model.vision !== "object" || model.vision === null || Array.isArray(model.vision)) {
      throw new ValidationError("INVALID_MODEL_SPEC", "model.vision must be an object");
    }
    const rawVision = model.vision as unknown as Record<string, unknown>;
    const unknownVisionKeys = Object.keys(rawVision).filter((k) => !VISION_SPEC_ALLOWED_KEYS.has(k));
    if (unknownVisionKeys.length > 0) {
      throw new ValidationError(
        "INVALID_MODEL_SPEC",
        `model.vision contains unexpected property(ies): ${unknownVisionKeys.join(", ")}`,
      );
    }
    assertFiniteNonNegative(model.vision.mmprojFileGib, "model.vision.mmprojFileGib", 64);
    assertFiniteNonNegative(model.vision.visionActivationGib, "model.vision.visionActivationGib", 32);
    assertIntInRange(model.vision.tokensPerImage, "model.vision.tokensPerImage", 0, 65536);
    if (
      typeof model.vision.encoderName !== "string" ||
      model.vision.encoderName.trim().length === 0 ||
      unicodeCodePointLength(model.vision.encoderName) > 120
    ) {
      throw new ValidationError("INVALID_MODEL_SPEC", "model.vision.encoderName must be a non-empty string (<= 120 chars)");
    }
  }

  if (model.ollamaArtifactGib !== undefined) {
    assertFinitePositive(model.ollamaArtifactGib, "model.ollamaArtifactGib", 5000);
  }
  if (model.ollamaDefaultQuant !== undefined) {
    getQuantById(model.ollamaDefaultQuant);
  }
  getQuantById(model.defaultQuant);

  if (
    !Array.isArray(model.useCases) ||
    !model.useCases.every((u) => typeof u === "string" && VALID_USE_CASE_TAGS.has(u))
  ) {
    throw new ValidationError("INVALID_MODEL_SPEC", "model.useCases must be an array of valid use-case tags");
  }
}

/**
 * Strictly validates and constructs a ModelSpec from an arbitrary custom model config.
 * Validates EVERY supplied field (including inactive architecture/vision fields) before defaults.
 */
export function buildCustomModelSpec(config: CustomModelConfig): ModelSpec {
  if (typeof config !== "object" || config === null || Array.isArray(config)) {
    throw new ValidationError("INVALID_MODEL_CONFIG", "customModel must be an object");
  }

  const rawObj = config as unknown as Record<string, unknown>;
  const unknownKeys = Object.keys(rawObj).filter((k) => !CUSTOM_MODEL_ALLOWED_KEYS.has(k));
  if (unknownKeys.length > 0) {
    throw new ValidationError(
      "INVALID_MODEL_CONFIG",
      `customModel contains unexpected property(ies): ${unknownKeys.join(", ")}`,
    );
  }

  const totalParamsB = assertFinitePositive(rawObj.paramsB, "paramsB", 5000);
  const textParamsB =
    rawObj.textParamsB !== undefined
      ? assertFinitePositive(rawObj.textParamsB, "textParamsB", totalParamsB)
      : undefined;
  const activeParamsB =
    rawObj.activeParamsB !== undefined
      ? assertFinitePositive(rawObj.activeParamsB, "activeParamsB", totalParamsB)
      : totalParamsB;

  const layers = assertIntInRange(rawObj.nLayers, "nLayers", 1, 512);
  const kvHeads = assertIntInRange(rawObj.nKvHeads, "nKvHeads", 1, 512);
  const nHeads =
    rawObj.nHeads !== undefined
      ? assertIntInRange(rawObj.nHeads, "nHeads", kvHeads, 512)
      : kvHeads;
  const headDim = assertIntInRange(rawObj.headDim, "headDim", 16, 1024);
  const nativeContext =
    rawObj.nativeContext !== undefined
      ? assertIntInRange(rawObj.nativeContext, "nativeContext", 256, 10_000_000)
      : 131072;

  const defaultQuantRaw =
    rawObj.defaultQuant === undefined ? "q4_k_m" : rawObj.defaultQuant;
  const defaultQuant = getQuantById(defaultQuantRaw as QuantId).id;

  const kvCacheTypeRaw =
    rawObj.kvCacheType === undefined ? "gqa" : rawObj.kvCacheType;
  if (
    kvCacheTypeRaw !== "gqa" &&
    kvCacheTypeRaw !== "mla" &&
    kvCacheTypeRaw !== "swa" &&
    kvCacheTypeRaw !== "hybrid"
  ) {
    throw new ValidationError(
      "INVALID_MODEL_CONFIG",
      'kvCacheType must be one of "gqa", "mla", "swa", "hybrid"',
    );
  }
  const kvCacheType = kvCacheTypeRaw;

  // Validate all optional architecture fields whenever supplied (even on inactive branches).
  let mlaCompressedDim: number | undefined;
  if (rawObj.mlaCompressedDim !== undefined || kvCacheType === "mla") {
    mlaCompressedDim = assertIntInRange(
      rawObj.mlaCompressedDim,
      "mlaCompressedDim",
      16,
      16384,
    );
  }

  let globalAttentionLayers: number | undefined;
  if (rawObj.globalAttentionLayers !== undefined || kvCacheType === "swa") {
    globalAttentionLayers = assertIntInRange(
      rawObj.globalAttentionLayers,
      "globalAttentionLayers",
      0,
      layers,
    );
  }

  let slidingWindowTokens: number | undefined;
  if (rawObj.slidingWindowTokens !== undefined || kvCacheType === "swa") {
    slidingWindowTokens = assertIntInRange(
      rawObj.slidingWindowTokens,
      "slidingWindowTokens",
      64,
      10_000_000,
    );
  }

  let attentionLayers: number | undefined;
  if (rawObj.attentionLayers !== undefined || kvCacheType === "hybrid") {
    attentionLayers = assertIntInRange(
      rawObj.attentionLayers,
      "attentionLayers",
      1,
      layers,
    );
  }

  // Validate ALL supplied vision fields even if visionMmprojGiB is omitted or 0.
  const visionMmprojGiB =
    rawObj.visionMmprojGiB !== undefined
      ? assertFiniteNonNegative(rawObj.visionMmprojGiB, "visionMmprojGiB", 64)
      : undefined;
  const visionActivationGiB =
    rawObj.visionActivationGiB !== undefined
      ? assertFiniteNonNegative(rawObj.visionActivationGiB, "visionActivationGiB", 32)
      : undefined;
  const tokensPerImage =
    rawObj.tokensPerImage !== undefined
      ? assertIntInRange(rawObj.tokensPerImage, "tokensPerImage", 0, 65536)
      : undefined;

  let vision: ModelSpec["vision"];
  if (visionMmprojGiB !== undefined && visionMmprojGiB > 0) {
    vision = {
      mmprojFileGib: visionMmprojGiB,
      visionActivationGib: visionActivationGiB ?? 0.25,
      tokensPerImage: tokensPerImage ?? 256,
      encoderName: "Custom Vision Encoder (mmproj)",
    };
  }

  const isMoE = activeParamsB < totalParamsB - 0.05;
  let customName: string;
  if (rawObj.name !== undefined) {
    if (typeof rawObj.name !== "string") {
      throw new ValidationError("INVALID_MODEL_CONFIG", "customModel.name must be a string");
    }
    const rawLen = unicodeCodePointLength(rawObj.name);
    if (rawLen < 1 || rawLen > 120 || rawObj.name.trim().length === 0) {
      throw new ValidationError(
        "INVALID_MODEL_CONFIG",
        "customModel.name must be a non-empty string of at most 120 Unicode characters",
      );
    }
    customName = rawObj.name.trim();
  } else {
    customName = isMoE
      ? `Custom ${totalParamsB}B MoE (${activeParamsB}B active)`
      : `Custom ${totalParamsB}B Dense Model`;
  }

  return {
    id: "custom",
    name: customName,
    shortName: `Custom ${totalParamsB}B`,
    family: "other",
    totalParamsB,
    ...(textParamsB !== undefined ? { textParamsB } : {}),
    activeParamsB,
    isMoE,
    layers,
    nHeads,
    kvHeads,
    headDim,
    nativeContext,
    kvCacheType,
    ...(mlaCompressedDim !== undefined ? { mlaCompressedDim } : {}),
    ...(globalAttentionLayers !== undefined ? { globalAttentionLayers } : {}),
    ...(slidingWindowTokens !== undefined ? { slidingWindowTokens } : {}),
    ...(attentionLayers !== undefined ? { attentionLayers } : {}),
    ...(vision ? { vision } : {}),
    useCases: vision ? ["vision"] : [],
    defaultQuant,
    notes: isMoE
      ? "Custom MoE model configuration: VRAM scales with Total Params while decode tok/s scales with Active Params."
      : "Custom dense transformer configuration.",
  };
}
