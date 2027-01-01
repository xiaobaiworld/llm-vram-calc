import { unicodeCodePointLength } from "./rfc3339.js";
import {
  ValidationError,
  type EffectiveMemoryBreakdown,
  type HardwareInput,
  type MultiGpuInterconnect,
} from "./types.js";

export const CUSTOM_VRAM_MIN_GIB = 4;
export const CUSTOM_VRAM_MAX_GIB = 512;
export const MIN_VRAM_PER_CARD_GIB = 0.25;
export const MAX_VRAM_PER_CARD_GIB = 16384;
export const MIN_USABLE_RATIO = 0.1;
export const MAX_GPU_COUNT = 64;
export const APPLE_SILICON_USABLE_RATIO = 0.75;

const HARDWARE_ALLOWED_KEYS = new Set([
  "vramGiB",
  "gpus",
  "unified",
  "usableRatio",
  "interconnect",
  "multiGpuEfficiency",
  "bandwidthGBs",
  "supportsNvfp4",
  "name",
]);

/**
 * Normalizes IEEE-754 negative zero (-0) to canonical +0 and optionally rounds cleanly
 * so outputs never display "-0.0%" or "-0.00 GiB".
 * Throws ValidationError if a non-finite number (NaN / Infinity) reaches normalization.
 */
export function normalizeZero(value: number, decimals?: number): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new ValidationError(
      "NON_FINITE_VALUE",
      "Calculation produced a non-finite numeric value",
    );
  }
  const rounded = decimals !== undefined ? Number(value.toFixed(decimals)) : value;
  return Object.is(rounded, -0) || rounded === 0 ? 0 : rounded;
}

export function formatGiB(gib: number, decimals = 2): string {
  const clean = normalizeZero(gib, decimals);
  return `${clean.toFixed(decimals)} GiB`;
}

export function formatPercent(pct: number, decimals = 1): string {
  const clean = normalizeZero(pct, decimals);
  return `${clean.toFixed(decimals)}%`;
}

export interface CustomVramValidationResult {
  valid: boolean;
  value?: number;
  error?: string;
}

/**
 * Strict validator for integer custom VRAM presets in [4, 512] GiB (matching vram-calculator).
 * Rejects NaN, Infinity, <= 0, decimals, empty strings, and out-of-range values.
 */
export function validateCustomVramInput(
  raw: string | number | null | undefined,
): CustomVramValidationResult {
  if (raw === null || raw === undefined) {
    return {
      valid: false,
      error: `Enter a VRAM value between ${CUSTOM_VRAM_MIN_GIB} and ${CUSTOM_VRAM_MAX_GIB} GiB.`,
    };
  }
  if (typeof raw === "number" && !Number.isFinite(raw)) {
    return {
      valid: false,
      error: `VRAM must be a finite whole number between ${CUSTOM_VRAM_MIN_GIB} and ${CUSTOM_VRAM_MAX_GIB} GiB.`,
    };
  }
  const str = String(raw).trim();
  if (str.length === 0) {
    return {
      valid: false,
      error: `Enter a VRAM value between ${CUSTOM_VRAM_MIN_GIB} and ${CUSTOM_VRAM_MAX_GIB} GiB.`,
    };
  }
  if (!/^\d+$/.test(str)) {
    return {
      valid: false,
      error: `VRAM must be a whole number between ${CUSTOM_VRAM_MIN_GIB} and ${CUSTOM_VRAM_MAX_GIB} GiB.`,
    };
  }
  const parsed = Number(str);
  if (
    !Number.isFinite(parsed) ||
    parsed < CUSTOM_VRAM_MIN_GIB ||
    parsed > CUSTOM_VRAM_MAX_GIB
  ) {
    return {
      valid: false,
      error: `VRAM must be between ${CUSTOM_VRAM_MIN_GIB} and ${CUSTOM_VRAM_MAX_GIB} GiB.`,
    };
  }
  return { valid: true, value: parsed };
}

export function estimateDefaultBandwidthGBs(
  vramPerCardGiB: number,
  gpuCount: number,
  unified: boolean,
): number {
  if (unified) {
    if (vramPerCardGiB >= 192) return 819;
    if (vramPerCardGiB >= 64) return 546;
    if (vramPerCardGiB >= 36) return 410;
    if (vramPerCardGiB >= 24) return 273;
    return 120;
  }
  const perCard =
    vramPerCardGiB >= 140
      ? 4800
      : vramPerCardGiB >= 80
        ? 2039
        : vramPerCardGiB >= 48
          ? 864
          : vramPerCardGiB >= 32
            ? 1792
            : vramPerCardGiB >= 24
              ? 1008
              : vramPerCardGiB >= 16
                ? 672
                : vramPerCardGiB >= 12
                  ? 360
                  : 272;
  return perCard * gpuCount;
}

/**
 * Validates HardwareInput strictly BEFORE defaults or coercion:
 * rejects NaN, Infinity, < 0.25 GiB, non-boolean flags, non-string name, unknown keys,
 * invalid gpuCount, or multi-GPU combined with Apple Silicon unified memory.
 */
export function validateHardwareInput(input: HardwareInput): {
  vramPerCardGiB: number;
  gpuCount: number;
  unified: boolean;
  usableRatio: number;
  interconnect: MultiGpuInterconnect;
  multiGpuEfficiency?: number;
  bandwidthGBs: number;
  supportsNvfp4: boolean;
  name: string;
} {
  if (typeof input !== "object" || input === null || Array.isArray(input)) {
    throw new ValidationError("INVALID_HARDWARE", "hardware must be an object");
  }

  const rawObj = input as unknown as Record<string, unknown>;
  const unknownKeys = Object.keys(rawObj).filter((k) => !HARDWARE_ALLOWED_KEYS.has(k));
  if (unknownKeys.length > 0) {
    throw new ValidationError(
      "INVALID_HARDWARE",
      `hardware contains unexpected property(ies): ${unknownKeys.join(", ")}`,
    );
  }

  const vramGiB = rawObj.vramGiB;
  if (
    typeof vramGiB !== "number" ||
    !Number.isFinite(vramGiB) ||
    vramGiB < MIN_VRAM_PER_CARD_GIB ||
    vramGiB > MAX_VRAM_PER_CARD_GIB
  ) {
    throw new ValidationError(
      "INVALID_VRAM",
      `vramGiB must be a finite number in [${MIN_VRAM_PER_CARD_GIB}, ${MAX_VRAM_PER_CARD_GIB}]`,
    );
  }

  const unified = rawObj.unified === undefined ? false : rawObj.unified;
  if (typeof unified !== "boolean") {
    throw new ValidationError("INVALID_HARDWARE", "unified must be a boolean");
  }

  const gpuCount = rawObj.gpus === undefined ? 1 : rawObj.gpus;
  if (
    typeof gpuCount !== "number" ||
    !Number.isFinite(gpuCount) ||
    !Number.isInteger(gpuCount) ||
    gpuCount < 1 ||
    gpuCount > MAX_GPU_COUNT
  ) {
    throw new ValidationError(
      "INVALID_GPU_COUNT",
      `gpus must be an integer between 1 and ${MAX_GPU_COUNT}`,
    );
  }

  if (unified && gpuCount > 1) {
    throw new ValidationError(
      "INVALID_HARDWARE",
      "Unified memory (Apple Silicon) does not support multi-GPU sharding (gpus must be 1)",
    );
  }

  const usableRatio =
    rawObj.usableRatio === undefined
      ? unified
        ? APPLE_SILICON_USABLE_RATIO
        : 1.0
      : rawObj.usableRatio;
  if (
    typeof usableRatio !== "number" ||
    !Number.isFinite(usableRatio) ||
    usableRatio < MIN_USABLE_RATIO ||
    usableRatio > 1.0
  ) {
    throw new ValidationError(
      "INVALID_USABLE_RATIO",
      `usableRatio must be a finite number in [${MIN_USABLE_RATIO}, 1]`,
    );
  }

  const interconnect = rawObj.interconnect === undefined ? "pcie" : rawObj.interconnect;
  if (
    interconnect !== "pcie" &&
    interconnect !== "nvlink" &&
    interconnect !== "rdma"
  ) {
    throw new ValidationError(
      "INVALID_INTERCONNECT",
      'interconnect must be one of "pcie", "nvlink", "rdma"',
    );
  }

  let multiGpuEfficiency: number | undefined;
  if (rawObj.multiGpuEfficiency !== undefined) {
    if (
      typeof rawObj.multiGpuEfficiency !== "number" ||
      !Number.isFinite(rawObj.multiGpuEfficiency) ||
      rawObj.multiGpuEfficiency <= 0 ||
      rawObj.multiGpuEfficiency > 1.0
    ) {
      throw new ValidationError(
        "INVALID_HARDWARE",
        "multiGpuEfficiency must be a finite number in (0, 1]",
      );
    }
    multiGpuEfficiency = rawObj.multiGpuEfficiency;
  }

  let bandwidthGBs: number;
  if (rawObj.bandwidthGBs !== undefined) {
    if (
      typeof rawObj.bandwidthGBs !== "number" ||
      !Number.isFinite(rawObj.bandwidthGBs) ||
      rawObj.bandwidthGBs <= 0 ||
      rawObj.bandwidthGBs > 1_000_000
    ) {
      throw new ValidationError(
        "INVALID_HARDWARE",
        "bandwidthGBs must be a positive finite number <= 1000000",
      );
    }
    bandwidthGBs = rawObj.bandwidthGBs;
  } else {
    bandwidthGBs = estimateDefaultBandwidthGBs(vramGiB, gpuCount, unified);
  }

  const supportsNvfp4 =
    rawObj.supportsNvfp4 === undefined ? false : rawObj.supportsNvfp4;
  if (typeof supportsNvfp4 !== "boolean") {
    throw new ValidationError("INVALID_HARDWARE", "supportsNvfp4 must be a boolean");
  }

  if (unified && supportsNvfp4) {
    throw new ValidationError(
      "INVALID_HARDWARE",
      "Apple Silicon unified memory (unified: true) cannot be combined with NVIDIA Blackwell NVFP4 (supportsNvfp4: true)",
    );
  }

  let name: string;
  if (rawObj.name !== undefined) {
    if (typeof rawObj.name !== "string") {
      throw new ValidationError("INVALID_HARDWARE", "hardware.name must be a string");
    }
    const rawLen = unicodeCodePointLength(rawObj.name);
    if (rawLen < 1 || rawLen > 120 || rawObj.name.trim().length === 0) {
      throw new ValidationError(
        "INVALID_HARDWARE",
        "hardware.name must be a non-empty string of at most 120 Unicode characters",
      );
    }
    name = rawObj.name.trim();
  } else {
    name = unified
      ? `Apple Silicon ${vramGiB} GiB Unified`
      : gpuCount > 1
        ? `${gpuCount}x ${vramGiB} GiB GPU (${normalizeZero(vramGiB * gpuCount, 4)} GiB)`
        : `${vramGiB} GiB GPU`;
  }

  return {
    vramPerCardGiB: vramGiB,
    gpuCount,
    unified,
    usableRatio,
    interconnect,
    ...(multiGpuEfficiency !== undefined ? { multiGpuEfficiency } : {}),
    bandwidthGBs,
    supportsNvfp4,
    name,
  };
}

/**
 * Single source of truth for single-GPU, Apple Silicon unified memory, and multi-GPU capacity
 * (exact parity with vram-calculator on shared capacity equations):
 * 1. Applies platform usable ratio (0.75 Apple Silicon wired cap, 1.0 discrete GPU, or explicit ratio).
 * 2. For multi-GPU (gpus > 1), deducts per-extra-card CUDA/NCCL communicator contexts
 *    (PCIe 0.55 GiB, NVLink 0.65 GiB, RDMA 0.85 GiB) plus replicated tensor/sharding buffer
 *    (2% per extra card, capped at 10%).
 * 3. For single GPU (gpus === 1), multiGpuOverheadGiB is strictly 0.
 */
export function calculateMultiGpuCapacity(
  input: HardwareInput,
): EffectiveMemoryBreakdown {
  const hw = validateHardwareInput(input);
  const rawTotalGiB = normalizeZero(hw.vramPerCardGiB * hw.gpuCount);
  const rawUsableGiB = normalizeZero(rawTotalGiB * hw.usableRatio);

  if (hw.gpuCount <= 1) {
    return {
      gpuCount: 1,
      vramPerCardGiB: normalizeZero(hw.vramPerCardGiB),
      rawTotalGiB,
      usableRatio: hw.usableRatio,
      rawUsableGiB,
      multiGpuOverheadGiB: 0,
      effectiveUsableGiB: rawUsableGiB,
      bandwidthEfficiency: 1.0,
      interconnect: hw.interconnect,
      unified: hw.unified,
    };
  }

  const perExtraCardCommGiB =
    hw.interconnect === "rdma"
      ? 0.85
      : hw.interconnect === "nvlink"
        ? 0.65
        : 0.55;
  const commReserveGiB = (hw.gpuCount - 1) * perExtraCardCommGiB;
  const shardingBufferRatio = Math.min(0.1, (hw.gpuCount - 1) * 0.02);
  const shardingOverheadGiB = rawUsableGiB * shardingBufferRatio;
  const multiGpuOverheadGiB = normalizeZero(
    commReserveGiB + shardingOverheadGiB,
    2,
  );
  const effectiveUsableGiB = Math.max(
    0.02,
    normalizeZero(rawUsableGiB - multiGpuOverheadGiB, 2),
  );

  const defaultEfficiency =
    hw.interconnect === "nvlink"
      ? hw.gpuCount <= 2
        ? 0.88
        : hw.gpuCount <= 4
          ? 0.85
          : 0.8
      : hw.interconnect === "rdma"
        ? 0.78
        : hw.gpuCount <= 2
          ? 0.78
          : hw.gpuCount <= 4
            ? 0.68
            : 0.6;

  return {
    gpuCount: hw.gpuCount,
    vramPerCardGiB: normalizeZero(hw.vramPerCardGiB),
    rawTotalGiB,
    usableRatio: hw.usableRatio,
    rawUsableGiB,
    multiGpuOverheadGiB,
    effectiveUsableGiB,
    bandwidthEfficiency: hw.multiGpuEfficiency ?? defaultEfficiency,
    interconnect: hw.interconnect,
    unified: hw.unified,
  };
}

/**
 * Convenience single-source accessor returning effective usable VRAM in binary GiB
 * for any validated HardwareInput (rejects NaN / Infinity / < 0.25 / invalid configs).
 */
export function getEffectiveHardwareMemoryGiB(input: HardwareInput): number {
  return calculateMultiGpuCapacity(input).effectiveUsableGiB;
}
