export type ModelFamily =
  | "deepseek"
  | "qwen"
  | "llama"
  | "gemma"
  | "mistral"
  | "other";

export type ModelUseCase = "coding" | "reasoning" | "vision" | "edge";

export type QuantId =
  | "fp16"
  | "bf16"
  | "q8_0"
  | "fp8"
  | "q6_k"
  | "q5_k_m"
  | "q4_k_m"
  | "q4_0"
  | "mxfp4"
  | "nvfp4"
  | "fp4"
  | "q3_k_m"
  | "q2_k";

export type KvQuantId = "fp16" | "fp8" | "q8_0" | "q4_0";

export type RuntimeId = "ollama" | "vllm" | "trt";

export type MultiGpuInterconnect = "pcie" | "nvlink" | "rdma";

export type FitVerdict = "comfortable" | "tight" | "offload" | "wont_fit";

export type ReverseFitTier =
  | "comfortable"
  | "tight"
  | "exceeds_native_context"
  | "offload"
  | "wont_fit"
  | "unsupported";

export type KvCacheArchitecture = "gqa" | "mla" | "swa" | "hybrid";

export interface VisionMmprojSpec {
  /** Verified official F16 mmproj GGUF file size in binary GiB. */
  mmprojFileGib: number;
  /** Vision encoder activation / image patch buffer reserve in binary GiB. */
  visionActivationGib: number;
  /** Default visual tokens added to the KV cache per high-res image input. */
  tokensPerImage: number;
  /** Vision encoder architecture label (e.g. SigLIP-400M, Pixtral-400M, Qwen2.5-ViT). */
  encoderName: string;
}

export interface ModelSpec {
  id: string;
  name: string;
  shortName: string;
  family: ModelFamily;
  totalParamsB: number;
  /** Pure text-backbone parameter count (B) when totalParamsB includes a separate vision tower. */
  textParamsB?: number;
  activeParamsB: number;
  isMoE: boolean;
  layers: number;
  nHeads: number;
  kvHeads: number;
  headDim: number;
  nativeContext: number;
  kvCacheType: KvCacheArchitecture;
  /** DeepSeek MLA compressed latent dim per token per layer (e.g. 576). */
  mlaCompressedDim?: number;
  /** Number of global full-attention layers for hybrid SWA models. */
  globalAttentionLayers?: number;
  /** Sliding-window span (tokens) for local attention layers in hybrid SWA models. */
  slidingWindowTokens?: number;
  /** Number of full-attention KV-allocating layers in hybrid Mamba/Linear-Attention models. */
  attentionLayers?: number;
  /** Optional multimodal vision encoder (mmproj) memory overhead specification. */
  vision?: VisionMmprojSpec;
  useCases: ModelUseCase[];
  hfRepo?: string;
  license?: string;
  ollamaTag?: string;
  ollamaDefaultQuant?: QuantId;
  /** Verified official Ollama registry model-layer artifact size in binary GiB. */
  ollamaArtifactGib?: number;
  defaultQuant: QuantId;
  notes: string;
}

export interface CustomModelConfig {
  /** Optional display name for the custom model. */
  name?: string;
  /** Total model parameters in billions (required, finite > 0). */
  paramsB: number;
  /** Pure text-backbone parameters in billions (optional; avoids vision double-counting). */
  textParamsB?: number;
  /** Active parameters per token in billions (defaults to paramsB for dense models). */
  activeParamsB?: number;
  /** Total transformer layers (required, positive integer). */
  nLayers: number;
  /** Total query attention heads (optional metadata; validated >= nKvHeads when provided). */
  nHeads?: number;
  /** Number of Key/Value attention heads for GQA/MQA/MHA (required, positive integer). */
  nKvHeads: number;
  /** Dimension per attention head (required, positive integer, typically 64, 128, or 256). */
  headDim: number;
  /** Native trained context length in tokens (defaults to 131072). */
  nativeContext?: number;
  /** Optional vision projector (mmproj) weight size in binary GiB. */
  visionMmprojGiB?: number;
  /** Optional vision activation buffer in binary GiB (defaults to 0.25 when visionMmprojGiB > 0). */
  visionActivationGiB?: number;
  /** Optional visual tokens per image (defaults to 256 when visionMmprojGiB > 0). */
  tokensPerImage?: number;
  /** Optional default quantization ID (defaults to q4_k_m). */
  defaultQuant?: QuantId;
  /** Optional KV cache architecture (defaults to gqa). */
  kvCacheType?: KvCacheArchitecture;
  mlaCompressedDim?: number;
  globalAttentionLayers?: number;
  slidingWindowTokens?: number;
  attentionLayers?: number;
}

export interface QuantOption {
  id: QuantId;
  label: string;
  shortLabel: string;
  bitsPerWeight: number;
  ggufTag: string;
  qualityNote: string;
}

export interface KvQuantOption {
  id: KvQuantId;
  label: string;
  shortLabel: string;
  bytesPerElement: number;
  note: string;
}

export interface RuntimePreset {
  id: RuntimeId;
  label: string;
  shortLabel: string;
  baseOverheadGB: number;
  weightOverheadRatio: number;
  perBatchActivationGB: number;
  bandwidthEfficiency: number;
  description: string;
}

export interface HardwareInput {
  /** VRAM per GPU card in GiB (or total unified memory pool in GiB when unified is true). */
  vramGiB: number;
  /** Number of GPU cards (1..64; must be 1 when unified is true). Defaults to 1. */
  gpus?: number;
  /** True for Apple Silicon unified memory (applies 75% macOS default wired GPU cap). Defaults to false. */
  unified?: boolean;
  /** Optional explicit usable memory ratio in [0.1, 1] (defaults to 0.75 when unified=true, else 1.0). */
  usableRatio?: number;
  /** Multi-GPU interconnect topology (defaults to pcie). */
  interconnect?: MultiGpuInterconnect;
  /** Optional explicit multi-GPU bandwidth efficiency factor in (0, 1]. */
  multiGpuEfficiency?: number;
  /** Optional memory bandwidth in GB/s (total across GPUs) for tok/s estimation. */
  bandwidthGBs?: number;
  /** Optional flag indicating Blackwell native NVFP4 support. */
  supportsNvfp4?: boolean;
  /** Optional label for reporting. */
  name?: string;
}

export interface EffectiveMemoryBreakdown {
  gpuCount: number;
  vramPerCardGiB: number;
  rawTotalGiB: number;
  usableRatio: number;
  rawUsableGiB: number;
  /** Extra CUDA/NCCL communicator contexts + replicated tensor/sharding buffers for multi-GPU setups (0 for single GPU). */
  multiGpuOverheadGiB: number;
  /** Effective usable VRAM budget available for weights + KV cache + runtime overhead. */
  effectiveUsableGiB: number;
  /** Effective bandwidth scaling factor across cards (1.0 for single GPU). */
  bandwidthEfficiency: number;
  interconnect: MultiGpuInterconnect;
  unified: boolean;
}

export interface EstimateVramInput {
  /** Built-in starter catalog model ID (mutually exclusive with customModel). */
  model?: string;
  /** Arbitrary custom model architecture config (mutually exclusive with model). */
  customModel?: CustomModelConfig;
  /** Weight quantization (defaults to model.defaultQuant or q4_k_m). */
  quant?: QuantId;
  /** Context length in tokens (defaults to 8192). */
  contextLength?: number;
  /** KV cache precision (defaults to fp16). */
  kvQuant?: KvQuantId;
  /** Concurrent sequences / batch size (1..64, defaults to 1). */
  batchSize?: number;
  /** Inference engine overhead preset (defaults to ollama). */
  runtime?: RuntimeId;
  /** Include vision mmproj weights, activations, and image tokens (only applies to vision-capable models). */
  includeVision?: boolean;
  /** Optional target hardware for fit evaluation. */
  hardware?: HardwareInput;
}

export interface VramBreakdown {
  /** Model weights in binary GiB (1 GiB = 1024^3 bytes). */
  modelWeightsGiB: number;
  /** Active MoE weights read per decode step in binary GiB. */
  activeWeightsGiB: number;
  /** KV cache in binary GiB (includes GGML block scale overhead for Q8_0 / Q4_0). */
  kvCacheGiB: number;
  /** KV cache footprint per token in binary KiB. */
  kvCachePerTokenKiB: number;
  /** Runtime context & activation reserve in binary GiB. */
  overheadGiB: number;
  /** Vision mmproj weights + activation reserve in binary GiB (0 when off or text-only). */
  visionMmprojGiB: number;
  /** Extra visual image tokens added to effective context when vision is active. */
  visionImageTokens: number;
  /** True only when includeVision was requested AND the model defines vision metadata. */
  visionEnabled: boolean;
  /** Effective total context tokens (text contextLength + visionImageTokens). */
  effectiveContext: number;
  /** Total required memory in binary GiB. */
  totalVramGiB: number;
  weightsSharePct: number;
  kvSharePct: number;
  overheadSharePct: number;
  visionSharePct: number;
  kvFormula: KvCacheArchitecture;
  usedMeasuredWeights: boolean;
  exceedsNativeContext: boolean;
}

export interface RuntimeCompatibility {
  runtime: RuntimeId;
  supported: boolean;
  platformCompatible: boolean;
  quantCompatible: boolean;
  kvCacheCompatible: boolean;
  suggestedKvQuant?: KvQuantId;
  issues: string[];
}

export interface HardwareEvaluation {
  hardwareName: string;
  capacity: EffectiveMemoryBreakdown;
  verdict: FitVerdict;
  verdictLabel: string;
  headroomGiB: number;
  headroomPct: number;
  /** Minimum number of identical GPUs (1..64) required to fit after multi-GPU reserves, or null if infeasible on UMA or >64 GPUs. */
  requiredGpus: number | null;
  estimatedTokPerSec: number;
  aggregateTokPerSec: number;
  effectiveBandwidthGBs: number;
}

export interface EstimateVramResult {
  model: {
    id: string;
    name: string;
    totalParamsB: number;
    activeParamsB: number;
    isMoE: boolean;
    layers: number;
    nHeads: number;
    kvHeads: number;
    headDim: number;
    nativeContext: number;
    kvCacheType: KvCacheArchitecture;
    hasVision: boolean;
    hfRepo?: string;
  };
  config: {
    quant: QuantId;
    bitsPerWeight: number;
    contextLength: number;
    kvQuant: KvQuantId;
    kvBytesPerElement: number;
    batchSize: number;
    runtime: RuntimeId;
    includeVision: boolean;
  };
  breakdown: VramBreakdown;
  runtimeCompatibility: RuntimeCompatibility;
  hardwareFit?: HardwareEvaluation;
  warnings: string[];
}

export interface FindFittingModelsInput {
  /** Target hardware specification (required). */
  hardware: HardwareInput;
  /** Context length in tokens (defaults to 8192). */
  contextLength?: number;
  /** KV cache precision (defaults to fp16; fp8 is normalized to q8_0 on ollama for accuracy). */
  kvQuant?: KvQuantId;
  /** Inference runtime overhead preset (defaults to ollama). */
  runtime?: RuntimeId;
  /** Optional use-case filter (defaults to all). */
  useCase?: "all" | ModelUseCase;
  /** Include vision mmproj overhead for vision-capable models (defaults to false, auto-true if useCase='vision'). */
  includeVision?: boolean;
  /** Optional custom model list override (defaults to the 12 flagship starter models). */
  models?: readonly ModelSpec[];
}

export interface FitModelResult {
  modelId: string;
  modelName: string;
  totalParamsB: number;
  activeParamsB: number;
  isMoE: boolean;
  nativeContext: number;
  recommendedQuant: QuantId | null;
  recommendedQuantLabel: string;
  totalVramGiB: number;
  headroomGiB: number;
  headroomPct: number;
  tier: ReverseFitTier;
  tierLabel: string;
  exceedsNativeContext: boolean;
  estimatedTokPerSec: number;
  breakdown: VramBreakdown;
  fitNote: string;
}

export interface FindFittingModelsResult {
  hardware: {
    name: string;
    capacity: EffectiveMemoryBreakdown;
  };
  config: {
    contextLength: number;
    requestedKvQuant: KvQuantId;
    effectiveKvQuant: KvQuantId;
    kvNormalized: boolean;
    kvNormalizedFromFp8: boolean;
    runtime: RuntimeId;
    useCase: "all" | ModelUseCase;
    includeVision: boolean;
  };
  counts: {
    total: number;
    comfortable: number;
    tight: number;
    exceedsNativeContext: number;
    offload: number;
    wontFit: number;
    unsupported: number;
  };
  matches: FitModelResult[];
  warnings: string[];
}

export interface VramSizingReport {
  schemaVersion: "1.0.0";
  tool: "llm-vram-calc";
  generatedAt: string;
  model: {
    id: string;
    name: string;
    totalParamsB: number;
    activeParamsB: number;
    isMoE: boolean;
    layers: number;
    nHeads: number;
    kvHeads: number;
    headDim: number;
    nativeContext: number;
    kvCacheType: KvCacheArchitecture;
    hasVision: boolean;
    hfRepo?: string;
  };
  configuration: {
    quant: QuantId;
    bitsPerWeight: number;
    contextLength: number;
    kvQuant: KvQuantId;
    kvBytesPerElement: number;
    batchSize: number;
    runtime: RuntimeId;
    includeVision: boolean;
  };
  hardware: {
    name: string;
    vramPerCardGiB: number;
    gpuCount: number;
    unified: boolean;
    usableRatio: number;
    interconnect: MultiGpuInterconnect;
    rawTotalGiB: number;
    multiGpuOverheadGiB: number;
    effectiveUsableGiB: number;
  };
  breakdown: {
    modelWeightsGiB: number;
    activeWeightsGiB: number;
    kvCacheGiB: number;
    kvCachePerTokenKiB: number;
    overheadGiB: number;
    visionMmprojGiB: number;
    visionImageTokens: number;
    visionEnabled: boolean;
    effectiveContext: number;
    totalVramGiB: number;
    weightsSharePct: number;
    kvSharePct: number;
    overheadSharePct: number;
    visionSharePct: number;
    kvFormula: KvCacheArchitecture;
    usedMeasuredWeights: boolean;
    exceedsNativeContext: boolean;
  };
  evaluation: {
    verdict: FitVerdict;
    verdictLabel: string;
    fitsInMemory: boolean;
    headroomGiB: number;
    headroomPct: number;
    requiredGpus: number | null;
    estimatedTokPerSec: number;
    aggregateTokPerSec: number;
    runtimeCompatible: boolean;
    quantCompatible: boolean;
    kvCacheCompatible: boolean;
  };
  warnings: string[];
}

export class ValidationError extends Error {
  readonly code: string;
  constructor(code: string, message: string) {
    super(message);
    this.name = "ValidationError";
    this.code = code;
  }
}
