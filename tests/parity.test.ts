import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  buildCustomModelSpec,
  calculateMultiGpuCapacity,
  calculateVramBreakdown,
  estimateVram,
  findFittingModels,
  formatGiB,
  formatPercent,
  getEffectiveHardwareMemoryGiB,
  getModelById,
  getQuantById,
  normalizeZero,
  STARTER_MODELS,
  validateCustomVramInput,
  ValidationError,
} from "../src/index.js";

const GIB = 1024 ** 3;
const paramsToGiB = (paramsB: number, bpw: number): number =>
  (paramsB * 1e9 * (bpw / 8)) / GIB;

function assertClose(actual: number, expected: number, tolerance = 1e-3, msg?: string): void {
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `${msg ? `${msg}: ` : ""}expected ${actual} to be within ${tolerance} of ${expected}`,
  );
}

describe("Starter Catalog & Quantization Parity", () => {
  it("contains exactly 12 flagship HF-verified starter models with unique IDs", () => {
    assert.equal(STARTER_MODELS.length, 12);
    const ids = STARTER_MODELS.map((m) => m.id);
    assert.equal(new Set(ids).size, 12);

    const expectedIds = [
      "llama-3.3-70b",
      "llama-3.1-8b",
      "qwen-3-32b",
      "qwen-3-30b-a3b",
      "qwen2.5-vl-7b",
      "deepseek-r1-distill-qwen-32b",
      "gemma-3-27b",
      "mistral-small-3.1-24b",
      "phi-4-14b",
      "qwq-32b",
      "gpt-oss-20b",
      "gpt-oss-120b",
    ];
    for (const id of expectedIds) {
      assert.ok(getModelById(id), `missing starter model ${id}`);
    }
  });

  it("matches exact bits-per-weight parity across all supported quantizations", () => {
    const expectedBpw: Record<string, number> = {
      fp16: 16.0,
      bf16: 16.0,
      q8_0: 8.5,
      fp8: 8.0,
      q6_k: 6.56,
      q5_k_m: 5.7,
      q4_k_m: 4.85,
      q4_0: 4.5,
      mxfp4: 4.5,
      nvfp4: 4.5,
      fp4: 4.25,
      q3_k_m: 3.9,
      q2_k: 3.35,
    };

    const llama70b = getModelById("llama-3.3-70b")!;
    for (const [quant, bpw] of Object.entries(expectedBpw)) {
      const qOpt = getQuantById(quant as Parameters<typeof getQuantById>[0]);
      assert.equal(qOpt.bitsPerWeight, bpw, `bpw mismatch for ${quant}`);

      const br = calculateVramBreakdown(llama70b, {
        quant: qOpt.id,
        contextLength: 8192,
        kvQuant: "fp16",
        batchSize: 1,
        runtime: "ollama",
      });
      assertClose(br.modelWeightsGiB, paramsToGiB(70.6, bpw), 1e-4, `weights for ${quant}`);
    }
  });

  it("uses verified native MXFP4 Ollama artifact sizes for gpt-oss-20b (12.85 GiB) and gpt-oss-120b (60.88 GiB)", () => {
    const oss20 = estimateVram({
      model: "gpt-oss-20b",
      contextLength: 8192,
      kvQuant: "fp16",
      runtime: "ollama",
    });
    assert.equal(oss20.config.quant, "mxfp4");
    assert.equal(oss20.breakdown.usedMeasuredWeights, true);
    assert.equal(oss20.breakdown.modelWeightsGiB, 12.85);
    assert.equal(oss20.breakdown.kvFormula, "swa");
    // Exact vram-calculator parity: 12.85 weights + 0.18799 KV + (0.6 + 12.85*0.04 + 0.15) = 14.302 GiB
    assertClose(oss20.breakdown.totalVramGiB, 14.302, 0.01);

    const oss120 = estimateVram({
      model: "gpt-oss-120b",
      contextLength: 8192,
      kvQuant: "fp16",
      runtime: "ollama",
    });
    assert.equal(oss120.config.quant, "mxfp4");
    assert.equal(oss120.breakdown.usedMeasuredWeights, true);
    assert.equal(oss120.breakdown.modelWeightsGiB, 60.88);
    assertClose(oss120.breakdown.activeWeightsGiB, 60.88 * (5.1 / 116.83), 1e-4);
  });
});

describe("KV Cache & Architecture Math Parity (GQA, SWA, MLA, Hybrid, Vision)", () => {
  it("computes exact GQA KV cache with GGML block scale overhead (FP16, FP8, Q8_0=34/32, Q4_0=18/32)", () => {
    const llama70b = getModelById("llama-3.3-70b")!;

    const ctx8kFp16 = calculateVramBreakdown(llama70b, {
      quant: "q4_k_m",
      contextLength: 8192,
      kvQuant: "fp16",
      batchSize: 1,
      runtime: "ollama",
    });
    const ctx32kFp16 = calculateVramBreakdown(llama70b, {
      quant: "q4_k_m",
      contextLength: 32768,
      kvQuant: "fp16",
      batchSize: 1,
      runtime: "ollama",
    });
    const ctx128kFp8 = calculateVramBreakdown(llama70b, {
      quant: "q4_k_m",
      contextLength: 131072,
      kvQuant: "fp8",
      batchSize: 1,
      runtime: "vllm",
    });
    const ctx128kQ8 = calculateVramBreakdown(llama70b, {
      quant: "q4_k_m",
      contextLength: 131072,
      kvQuant: "q8_0",
      batchSize: 1,
      runtime: "ollama",
    });
    const ctx128kQ4 = calculateVramBreakdown(llama70b, {
      quant: "q4_k_m",
      contextLength: 131072,
      kvQuant: "q4_0",
      batchSize: 1,
      runtime: "ollama",
    });

    assertClose(ctx8kFp16.kvCacheGiB, 2.5, 1e-6);
    assertClose(ctx8kFp16.kvCachePerTokenKiB, 320, 1e-6);
    assertClose(ctx32kFp16.kvCacheGiB, 10.0, 1e-6);
    assertClose(ctx128kFp8.kvCacheGiB, 20.0, 1e-6);
    assertClose(ctx128kQ8.kvCacheGiB, 21.25, 1e-6);
    assertClose(ctx128kQ4.kvCacheGiB, 11.25, 1e-6);
  });

  it("computes Gemma 3 27B 5:1 SWA KV cache using pure text backbone (27.01B) and optional SigLIP mmproj", () => {
    const textOnly = estimateVram({
      model: "gemma-3-27b",
      quant: "q4_k_m",
      contextLength: 131072,
      kvQuant: "fp16",
      runtime: "ollama",
      includeVision: false,
    });
    const withVision = estimateVram({
      model: "gemma-3-27b",
      quant: "q4_k_m",
      contextLength: 131072,
      kvQuant: "fp16",
      runtime: "ollama",
      includeVision: true,
    });

    // Uses 27.01B pure text backbone (not 27.4B)
    assertClose(textOnly.breakdown.modelWeightsGiB, paramsToGiB(27.01, 4.85), 1e-4);
    assert.equal(textOnly.breakdown.kvFormula, "swa");
    // 2 * 16 * 128 * 2 B = 8192 B/layer/tok; (10 * 131072 + 52 * 1024) * 8192 / 1024^3 = 10.40625 GiB
    assertClose(textOnly.breakdown.kvCacheGiB, (8192 * (10 * 131072 + 52 * 1024)) / GIB, 1e-5);
    assert.equal(textOnly.breakdown.visionEnabled, false);
    assert.equal(textOnly.breakdown.visionMmprojGiB, 0);

    // Vision ON adds 0.80 + 0.25 = 1.05 GiB + 256 image tokens without changing base text weights
    assert.equal(withVision.breakdown.visionEnabled, true);
    assertClose(withVision.breakdown.visionMmprojGiB, 1.05, 1e-6);
    assert.equal(withVision.breakdown.visionImageTokens, 256);
    assert.equal(withVision.breakdown.modelWeightsGiB, textOnly.breakdown.modelWeightsGiB);
    // Effective context = 131072 + 256 = 131328 > 131072 -> triggers native context warning!
    assert.equal(withVision.breakdown.exceedsNativeContext, true);
    assert.ok(withVision.warnings.some((w) => w.startsWith("NATIVE_CONTEXT_EXCEEDED:")));
  });

  it("never adds vision overhead to text-only models when includeVision=true", () => {
    const res = estimateVram({
      model: "llama-3.1-8b",
      quant: "q4_k_m",
      contextLength: 8192,
      includeVision: true,
    });
    assert.equal(res.breakdown.visionEnabled, false);
    assert.equal(res.breakdown.visionMmprojGiB, 0);
    assert.equal(res.breakdown.visionImageTokens, 0);
    assert.ok(res.warnings.some((w) => w.startsWith("VISION_IGNORED_TEXT_ONLY_MODEL:")));
  });

  it("supports arbitrary custom models including DeepSeek MLA, Hybrid Mamba/Attn, MoE, and custom Vision mmproj", () => {
    // DeepSeek-V3 MLA parity: 61L * 576 dim * 2 B * 32768 / 1024^3 = 2.14453125 GiB
    const mla = estimateVram({
      customModel: {
        name: "DeepSeek-R1 671B Custom",
        paramsB: 671,
        activeParamsB: 37,
        nLayers: 61,
        nHeads: 128,
        nKvHeads: 128,
        headDim: 128,
        nativeContext: 128000,
        kvCacheType: "mla",
        mlaCompressedDim: 576,
      },
      quant: "q4_k_m",
      contextLength: 32768,
      kvQuant: "fp16",
      runtime: "vllm",
    });
    assert.equal(mla.breakdown.kvFormula, "mla");
    assert.equal(mla.model.isMoE, true);
    assertClose(mla.breakdown.kvCacheGiB, 2.14453125, 1e-4);
    assertClose(mla.breakdown.modelWeightsGiB, paramsToGiB(671, 4.85), 1e-3);
    assertClose(mla.breakdown.activeWeightsGiB, paramsToGiB(37, 4.85), 1e-3);

    // Hybrid model (e.g. Qwen3.5 9B style: 32L total, 8 attention layers, 4 KV heads, 256 headDim)
    const hybrid = estimateVram({
      customModel: {
        paramsB: 8.95,
        nLayers: 32,
        nKvHeads: 4,
        headDim: 256,
        kvCacheType: "hybrid",
        attentionLayers: 8,
        visionMmprojGiB: 1.1,
        visionActivationGiB: 0.3,
        tokensPerImage: 512,
      },
      quant: "q4_k_m",
      contextLength: 8192,
      includeVision: true,
    });
    assert.equal(hybrid.breakdown.kvFormula, "hybrid");
    assert.equal(hybrid.breakdown.visionEnabled, true);
    assertClose(hybrid.breakdown.visionMmprojGiB, 1.4, 1e-6);
    assert.equal(hybrid.breakdown.effectiveContext, 8704);
    // 2 * 8 * 4 * 256 * 2 * 8704 / 1024^3
    assertClose(hybrid.breakdown.kvCacheGiB, (2 * 8 * 4 * 256 * 2 * 8704) / GIB, 1e-6);
  });
});

describe("Effective Hardware Capacity, Verdicts, Runtime Gating & Negative-Zero", () => {
  it("matches Apple Silicon 75% wired cap and Multi-GPU PCIe/NVLink/RDMA reserves exactly", () => {
    // Apple Silicon 75% wired cap
    assert.equal(getEffectiveHardwareMemoryGiB({ vramGiB: 16, unified: true }), 12);
    assert.equal(getEffectiveHardwareMemoryGiB({ vramGiB: 48, unified: true }), 36);
    assert.equal(getEffectiveHardwareMemoryGiB({ vramGiB: 64, unified: true }), 48);
    assert.equal(getEffectiveHardwareMemoryGiB({ vramGiB: 128, unified: true }), 96);

    // 2x 24 GiB PCIe = 48 - (0.55 + 48 * 0.02) = 48 - 1.51 = 46.49 GiB (vram-calculator P0-02 exact)
    const dual4090 = calculateMultiGpuCapacity({
      vramGiB: 24,
      gpus: 2,
      interconnect: "pcie",
    });
    assert.equal(dual4090.multiGpuOverheadGiB, 1.51);
    assert.equal(dual4090.effectiveUsableGiB, 46.49);

    // 4x 80 GiB NVLink = 320 - (3*0.65 + 320*0.06) = 320 - (1.95 + 19.2) = 298.85 GiB
    const quadH100 = calculateMultiGpuCapacity({
      vramGiB: 80,
      gpus: 4,
      interconnect: "nvlink",
    });
    assert.equal(quadH100.multiGpuOverheadGiB, 21.15);
    assert.equal(quadH100.effectiveUsableGiB, 298.85);

    // 2x 128 GiB DGX Spark GB10 RDMA @ 0.88 usableRatio = 225.28 - (0.85 + 225.28*0.02) = 219.92 GiB
    const dualGb10 = calculateMultiGpuCapacity({
      vramGiB: 128,
      gpus: 2,
      usableRatio: 0.88,
      interconnect: "rdma",
    });
    assert.equal(dualGb10.multiGpuOverheadGiB, 5.36);
    assert.equal(dualGb10.effectiveUsableGiB, 219.92);

    // Single discrete GPU has strictly 0 multiGpuOverheadGiB
    const single = calculateMultiGpuCapacity({ vramGiB: 24, gpus: 1 });
    assert.equal(single.multiGpuOverheadGiB, 0);
    assert.equal(single.effectiveUsableGiB, 24);
  });

  it("assigns accurate verdicts (comfortable / tight / offload / wont_fit) across discrete and UMA hardware", () => {
    // Llama 3.3 70B Q4_K_M @ 8K (~45.39 GiB):
    // - M4 Max 128GB (96 GiB usable) -> comfortable
    const m128 = estimateVram({
      model: "llama-3.3-70b",
      quant: "q4_k_m",
      contextLength: 8192,
      hardware: { vramGiB: 128, unified: true },
    });
    assert.equal(m128.hardwareFit?.verdict, "comfortable");

    // - 2x RTX 4090 (46.49 GiB usable) -> tight (+1.78 GiB)
    const dual4090 = estimateVram({
      model: "llama-3.3-70b",
      quant: "q4_k_m",
      contextLength: 8192,
      hardware: { vramGiB: 24, gpus: 2, interconnect: "pcie" },
    });
    assert.equal(dual4090.hardwareFit?.verdict, "tight");
    assertClose(dual4090.breakdown.totalVramGiB, 44.7062, 0.001);
    assertClose(dual4090.hardwareFit!.headroomGiB, 1.7838, 0.001);

    // - Single RTX 4090 24GB -> offload (needs 2x GPU)
    const single4090 = estimateVram({
      model: "llama-3.3-70b",
      quant: "q4_k_m",
      contextLength: 8192,
      hardware: { vramGiB: 24, gpus: 1 },
    });
    assert.equal(single4090.hardwareFit?.verdict, "offload");
    assert.equal(single4090.hardwareFit?.requiredGpus, 2);

    // - Apple M4 Pro 48GB (36 GiB usable) -> wont_fit (CPU offload cannot bypass shared UMA)
    const m48 = estimateVram({
      model: "llama-3.3-70b",
      quant: "q4_k_m",
      contextLength: 8192,
      hardware: { vramGiB: 48, unified: true },
    });
    assert.equal(m48.hardwareFit?.verdict, "wont_fit");

    // - Llama 70B FP16 (~142 GiB) on RTX 3060 12GB -> wont_fit (>8 GPUs)
    const fp16On12 = estimateVram({
      model: "llama-3.3-70b",
      quant: "fp16",
      contextLength: 8192,
      hardware: { vramGiB: 12, gpus: 1 },
    });
    assert.equal(fp16On12.hardwareFit?.verdict, "wont_fit");
  });

  it("gates incompatible runtime + KV/weight combinations without silent misreporting", () => {
    const ollamaFp8Kv = estimateVram({
      model: "qwen-3-32b",
      quant: "q4_k_m",
      contextLength: 8192,
      kvQuant: "fp8",
      runtime: "ollama",
    });
    assert.equal(ollamaFp8Kv.runtimeCompatibility.kvCacheCompatible, false);
    assert.equal(ollamaFp8Kv.runtimeCompatibility.supported, false);
    assert.equal(ollamaFp8Kv.runtimeCompatibility.suggestedKvQuant, "q8_0");
    assert.ok(ollamaFp8Kv.warnings.some((w) => w.includes("INCOMPATIBLE_RUNTIME_KV_QUANT")));

    const vllmQ4Kv = estimateVram({
      model: "qwen-3-32b",
      quant: "fp8",
      contextLength: 8192,
      kvQuant: "q4_0",
      runtime: "vllm",
    });
    assert.equal(vllmQ4Kv.runtimeCompatibility.kvCacheCompatible, false);
    assert.equal(vllmQ4Kv.runtimeCompatibility.suggestedKvQuant, "fp8");
    assert.equal(vllmQ4Kv.runtimeCompatibility.quantCompatible, true);

    const vllmFp8Valid = estimateVram({
      model: "qwen-3-32b",
      quant: "fp8",
      contextLength: 8192,
      kvQuant: "fp8",
      runtime: "vllm",
    });
    assert.equal(vllmFp8Valid.runtimeCompatibility.supported, true);
    assert.equal(vllmFp8Valid.warnings.length, 0);
  });

  it("normalizes negative zero cleanly across numbers and formatted strings", () => {
    assert.ok(!Object.is(normalizeZero(-0), -0));
    assert.ok(!Object.is(normalizeZero(-0.0001, 2), -0));
    assert.equal(formatPercent(-0.0001, 1), "0.0%");
    assert.equal(formatPercent(-0, 1), "0.0%");
    assert.equal(formatGiB(-0.0001, 2), "0.00 GiB");
    assert.equal(formatGiB(-0, 2), "0.00 GiB");

    // Exact boundary test: hardware usable === totalVramGiB (headroom = 0, never -0)
    const probe = estimateVram({ model: "llama-3.1-8b", quant: "q4_k_m", contextLength: 8192 });
    const exactBoundary = estimateVram({
      model: "llama-3.1-8b",
      quant: "q4_k_m",
      contextLength: 8192,
      hardware: { vramGiB: probe.breakdown.totalVramGiB },
    });
    assert.ok(!Object.is(exactBoundary.hardwareFit!.headroomGiB, -0));
    assert.ok(!Object.is(exactBoundary.hardwareFit!.headroomPct, -0));
    assert.equal(formatPercent(exactBoundary.hardwareFit!.headroomPct), "0.0%");
  });
});

describe("Hardware-First Reverse Finder (findFittingModels)", () => {
  it("normalizes Ollama FP8 KV -> Q8_0, downgrades native context overflow, and sorts deterministically", () => {
    const res = findFittingModels({
      hardware: { vramGiB: 24, gpus: 1 },
      contextLength: 32768,
      kvQuant: "fp8",
      runtime: "ollama",
    });

    assert.equal(res.config.requestedKvQuant, "fp8");
    assert.equal(res.config.effectiveKvQuant, "q8_0");
    assert.equal(res.config.kvNormalizedFromFp8, true);
    assert.ok(res.warnings.some((w) => w.startsWith("KV_NORMALIZED_FP8_TO_Q8_0:")));

    // Phi-4 14B has nativeContext=16384; at 32768 it fits 24GB memory but MUST be downgraded!
    const phi4 = res.matches.find((m) => m.modelId === "phi-4-14b")!;
    assert.equal(phi4.exceedsNativeContext, true);
    assert.equal(phi4.tier, "exceeds_native_context");

    // Deterministic sort check: calling twice yields identical order
    const res2 = findFittingModels({
      hardware: { vramGiB: 24, gpus: 1 },
      contextLength: 32768,
      kvQuant: "fp8",
      runtime: "ollama",
    });
    assert.deepEqual(
      res.matches.map((m) => `${m.tier}:${m.modelId}:${m.recommendedQuant}`),
      res2.matches.map((m) => `${m.tier}:${m.modelId}:${m.recommendedQuant}`),
    );

    // Check tier ordering invariant
    const tierOrder = ["comfortable", "tight", "exceeds_native_context", "offload", "wont_fit"];
    for (let i = 1; i < res.matches.length; i += 1) {
      const prev = res.matches[i - 1]!;
      const curr = res.matches[i]!;
      const prevRank = tierOrder.indexOf(prev.tier);
      const currRank = tierOrder.indexOf(curr.tier);
      assert.ok(prevRank <= currRank, `tier order violated at index ${i}`);
      if (prevRank === currRank && prev.tier !== "offload" && prev.tier !== "wont_fit") {
        assert.ok(
          prev.totalParamsB >= curr.totalParamsB,
          `params desc order violated between ${prev.modelId} and ${curr.modelId}`,
        );
      }
    }
  });

  it("marks non-fitting models as wont_fit on Apple Silicon UMA and filters vision use case", () => {
    const mac16 = findFittingModels({
      hardware: { vramGiB: 16, unified: true },
      contextLength: 8192,
    });
    assert.equal(mac16.hardware.capacity.effectiveUsableGiB, 12);
    assert.equal(mac16.counts.offload, 0);
    assert.ok(mac16.counts.wontFit > 0);
    const llama70 = mac16.matches.find((m) => m.modelId === "llama-3.3-70b")!;
    assert.equal(llama70.tier, "wont_fit");

    const vision = findFittingModels({
      hardware: { vramGiB: 24 },
      contextLength: 8192,
      useCase: "vision",
    });
    assert.equal(vision.config.includeVision, true);
    assert.equal(vision.matches.length, 3); // qwen2.5-vl-7b, gemma-3-27b, mistral-small-3.1-24b
    assert.ok(vision.matches.every((m) => m.breakdown.visionEnabled));
  });
});

describe("Adversarial Input Validation", () => {
  it("rejects NaN, Infinity, -Infinity, <= 0, and non-finite VRAM & hardware configs", () => {
    const badVrams = [NaN, Infinity, -Infinity, 0, -1, -24, 999999];
    for (const vramGiB of badVrams) {
      assert.throws(
        () => getEffectiveHardwareMemoryGiB({ vramGiB }),
        ValidationError,
        `expected rejection for vramGiB=${String(vramGiB)}`,
      );
    }

    assert.throws(
      () => getEffectiveHardwareMemoryGiB({ vramGiB: 64, unified: true, gpus: 2 }),
      ValidationError,
    );
    assert.throws(
      () => getEffectiveHardwareMemoryGiB({ vramGiB: 24, gpus: 0 }),
      ValidationError,
    );
    assert.throws(
      () => getEffectiveHardwareMemoryGiB({ vramGiB: 24, gpus: 1.5 }),
      ValidationError,
    );
    assert.throws(
      () => getEffectiveHardwareMemoryGiB({ vramGiB: 24, usableRatio: 0 }),
      ValidationError,
    );
    assert.throws(
      () => getEffectiveHardwareMemoryGiB({ vramGiB: 24, usableRatio: 1.5 }),
      ValidationError,
    );

    // Custom VRAM string/number validator [4, 512]
    assert.equal(validateCustomVramInput(0).valid, false);
    assert.equal(validateCustomVramInput(3).valid, false);
    assert.equal(validateCustomVramInput(513).valid, false);
    assert.equal(validateCustomVramInput(NaN).valid, false);
    assert.equal(validateCustomVramInput(Infinity).valid, false);
    assert.equal(validateCustomVramInput("24.5").valid, false);
    assert.equal(validateCustomVramInput("").valid, false);
    assert.deepEqual(validateCustomVramInput("24"), { valid: true, value: 24 });
  });

  it("rejects invalid model configs, ambiguous inputs, and out-of-range context/batch", () => {
    assert.throws(() => estimateVram({}), ValidationError);
    assert.throws(
      () =>
        estimateVram({
          model: "llama-3.1-8b",
          customModel: { paramsB: 8, nLayers: 32, nKvHeads: 8, headDim: 128 },
        }),
      ValidationError,
    );
    assert.throws(() => estimateVram({ model: "nonexistent-model" }), ValidationError);
    assert.throws(
      () => estimateVram({ model: "llama-3.1-8b", contextLength: 0 }),
      ValidationError,
    );
    assert.throws(
      () => estimateVram({ model: "llama-3.1-8b", contextLength: NaN }),
      ValidationError,
    );
    assert.throws(
      () => estimateVram({ model: "llama-3.1-8b", batchSize: 0 }),
      ValidationError,
    );
    assert.throws(
      () => estimateVram({ model: "llama-3.1-8b", batchSize: 65 }),
      ValidationError,
    );
    assert.throws(
      () =>
        buildCustomModelSpec({
          paramsB: 10,
          activeParamsB: 12,
          nLayers: 32,
          nKvHeads: 8,
          headDim: 128,
        }),
      ValidationError,
    );
    assert.throws(
      () =>
        buildCustomModelSpec({
          paramsB: 10,
          nLayers: 32,
          nHeads: 4,
          nKvHeads: 8,
          headDim: 128,
        }),
      ValidationError,
    );
  });
});
