export {
  STARTER_MODELS,
  QUANT_OPTIONS,
  KV_QUANT_OPTIONS,
  RUNTIME_PRESETS,
  VALID_QUANT_IDS,
  VALID_KV_QUANT_IDS,
  VALID_RUNTIME_IDS,
  getModelById,
  getQuantById,
  getKvQuantById,
  getRuntimeById,
  validateModelSpec,
  buildCustomModelSpec,
} from "./catalog.js";

export {
  CUSTOM_VRAM_MIN_GIB,
  CUSTOM_VRAM_MAX_GIB,
  MIN_VRAM_PER_CARD_GIB,
  MAX_VRAM_PER_CARD_GIB,
  MIN_USABLE_RATIO,
  MAX_GPU_COUNT,
  APPLE_SILICON_USABLE_RATIO,
  normalizeZero,
  formatGiB,
  formatPercent,
  validateCustomVramInput,
  estimateDefaultBandwidthGBs,
  validateHardwareInput,
  calculateMultiGpuCapacity,
  getEffectiveHardwareMemoryGiB,
  type CustomVramValidationResult,
} from "./hardware.js";

export {
  MIN_CONTEXT_LENGTH,
  MAX_CONTEXT_LENGTH,
  MIN_BATCH_SIZE,
  MAX_BATCH_SIZE,
  resolveModel,
  calculateVramBreakdown,
  evaluateRuntimeCompatibility,
  findRequiredGpus,
  evaluateHardwareFit,
  estimateVram,
  buildSizingReport,
} from "./calculator.js";

export { findFittingModels } from "./finder.js";

export {
  isValidRfc3339DateTime,
  unicodeCodePointLength,
} from "./rfc3339.js";

export {
  validateSizingReport,
  assertValidSizingReport,
  type ReportValidationResult,
} from "./validator.js";

export {
  ValidationError,
  type ModelFamily,
  type ModelUseCase,
  type QuantId,
  type KvQuantId,
  type RuntimeId,
  type MultiGpuInterconnect,
  type FitVerdict,
  type ReverseFitTier,
  type KvCacheArchitecture,
  type VisionMmprojSpec,
  type ModelSpec,
  type CustomModelConfig,
  type QuantOption,
  type KvQuantOption,
  type RuntimePreset,
  type HardwareInput,
  type EffectiveMemoryBreakdown,
  type EstimateVramInput,
  type VramBreakdown,
  type RuntimeCompatibility,
  type HardwareEvaluation,
  type EstimateVramResult,
  type FindFittingModelsInput,
  type FitModelResult,
  type FindFittingModelsResult,
  type VramSizingReport,
} from "./types.js";
