# Design Decisions (`llm-vram-calc`)

This document records the core architectural, mathematical, and protocol decisions for `llm-vram-calc` (`v0.1.0`, MIT, zero runtime dependencies), including alternatives evaluated and reopen triggers.

---

## DD-001: Shared Core Equation Parity with `vram.shellnav.com` & Scoped Divergences

- **Date**: 2027-01-01 (Updated after R1 audit)
- **Status**: Accepted & Verified
- **Problem**: Users moving between the web UI (`vram.shellnav.com`), CLI pipelines, and local MCP agents expect identical core memory sizing equations, while the standalone micro-package also requires strict contract guarantees (nullable `requiredGpus`, runtime-eligible reverse finder, official `qwen-3-32b` native context `32768`, and extra `bf16`/`q4_0`/`q2_k` weight quantizations).
- **Decision**: Maintain exact equation parity on the shared memory breakdown and multi-GPU capacity formulas (binary GiB `1024^3`, GGML block scales `34/32` and `18/32`, SWA/MLA/hybrid KV formulas, verified MXFP4 Ollama artifacts `12.85` / `60.88 GiB`, Apple Silicon `0.75` wired cap, and PCIe/NVLink/RDMA communicator + sharding reserves), while explicitly documenting package-specific improvements (`requiredGpus` iterative reserve search with `null`, strict runtime/hardware filtering in `findFittingModels`, and `qwen-3-32b` native context `32768`).
- **Reopen Trigger**: Only if upstream `vram-calculator` updates calibrated bpw constants or runtime reserve ratios based on new empirical benchmark data.

---

## DD-002: Open-Core Lean Starter Catalog (12 Flagship Models) + Arbitrary Custom Configs

- **Date**: 2027-01-01
- **Status**: Accepted & Verified
- **Problem**: Balance out-of-the-box developer ergonomics with package size (`< 64 KiB` tarball) and open-core product boundaries.
- **Decision**: Ship 12 flagship open-weight models spanning dense, MoE, SWA, multimodal vision (`mmproj`), and native MXFP4, plus full arbitrary `customModel` support (`paramsB`, `activeParamsB`, `nLayers`, `nHeads`, `nKvHeads`, `headDim`, `nativeContext`, `visionMmprojGiB`, `kvCacheType`, `defaultQuant`).
- **Reopen Trigger**: When major flagship open-weight model families supersede current starter defaults.

---

## DD-003: Single Shared Platform, Runtime & Hardware Eligibility Gate Across Estimator and Finder

- **Date**: 2027-01-01 (Updated after R1 P0-01 & R2 Item A)
- **Status**: Accepted & Verified
- **Problem**: Allowing `findFittingModels` to pick GGUF K-quants on `vllm`/`trt`, `nvfp4` on `ollama`, unnormalized `q4_0`/`q8_0` KV on `vllm`/`trt`, or TensorRT-LLM / ExLlamaV2 (`trt`) / Blackwell NVFP4 on Apple Silicon (`unified: true`) produced impossible deployment recommendations.
- **Decision**:
  1. Share `evaluateRuntimeCompatibility` (including platform identity `unified` and hardware capability `supportsNvfp4`) across `estimateVram`, `buildSizingReport`, and `findFittingModels`.
  2. Reject contradictory `unified: true && supportsNvfp4: true` hardware specs up front (`ValidationError` / `-32602` / CLI exit 1).
  3. On `unified: true` + `runtime: "trt"`, mark `platformCompatible: false` / `runtimeCompatible: false` with `INCOMPATIBLE_PLATFORM_RUNTIME`, label forward estimates as capacity-only, and return 0 runnable candidates (`tier: "unsupported"`) in `findFittingModels`.
  4. In `findFittingModels`, explicitly normalize unsupported KV precision before ranking (`ollama` `fp8` → `q8_0`; `vllm`/`trt` `q8_0`/`q4_0` → `fp8`) with a clear warning, filter EVERY quant ladder and fallback candidate by platform, runtime, and hardware eligibility, and re-verify every positive recommendation.
- **Reopen Trigger**: If Ollama/`llama.cpp` adds native `1.0 B/elem` FP8 KV cache, vLLM adds native GGML block KV support, or TensorRT-LLM adds native Apple Silicon Metal support.

---

## DD-004: Iterative Multi-GPU `requiredGpus` Search & Nullable Infeasible Representation

- **Date**: 2027-01-01 (Added after R1 audit P0-02 & P1-03)
- **Status**: Accepted & Verified
- **Problem**: Linearly extrapolating GPU count from existing average usable memory per GPU understated card count when extra cards add incremental communicator and sharding reserves (e.g. 69.47 GiB on 24 GiB PCIe needs 4 cards, not 3); emitting values > 64 or `Infinity` violated report schema bounds.
- **Decision**: Iterate candidate discrete counts `n = 1..64` calling `calculateMultiGpuCapacity` at each `n` with the exact same per-card VRAM, interconnect, and `usableRatio`, returning the smallest `n` where `effectiveUsableGiB(n) >= totalVramGiB`. Keep unified memory (UMA) distinct (`1` if it fits, else `null`), and return `null` (with an explicit warning) when >64 discrete GPUs would be required. Represent `requiredGpus` as `["integer", "null"]` (`1..64`) in the Draft-07 schema.
- **Reopen Trigger**: If single-cluster multi-node sizing expands beyond 64 GPUs.

---

## DD-005: Zero-Dependency Runtime Structural Validator Paired with Draft-07 SchemaStore Schema

- **Date**: 2027-01-01 (Updated after R1 audit P1-03 & P1-04)
- **Status**: Accepted & Verified
- **Problem**: `validate-report <path>` must validate `*.vram-report.json` with zero runtime dependencies while matching JSON Schema Draft-07 (`ajv` + `ajv-formats`) on calendar-aware RFC 3339 `date-time`, Unicode code point lengths, and numeric boundaries.
- **Decision**:
  1. Share one calendar-aware RFC 3339 validator (`isValidRfc3339DateTime`) and Unicode code point counter (`unicodeCodePointLength`) across `buildSizingReport` and `validateSizingReport`.
  2. Enforce representable hardware bounds (`vramGiB >= 0.25`, `usableRatio >= 0.1`) and never round a small negative memory deficit up to `0` so `fitsInMemory === (headroomGiB >= 0)` always holds across producer, Ajv Draft-07, and `validateSizingReport`.
  3. Document clearly that `validateSizingReport` adds three semantic invariants (`activeParamsB <= totalParamsB`, `unified => gpuCount === 1`, `fitsInMemory === (headroomGiB >= 0)`) on top of Draft-07 structural validation, and does not re-verify all arithmetic equations.
- **Reopen Trigger**: If the report schema grows complex recursive combinators where hand-maintained parity becomes error-prone.

---

## DD-006: Strict Pre-Default Raw Validation, Safe-Integer Envelope Hardening & Final Wire Budget Encoder

- **Date**: 2027-01-01 (Updated after R1 P1-05..07 & R2 Items B–D)
- **Status**: Accepted & Verified
- **Problem**: Nullish coalescing swallowed explicit `null`, `Boolean("false")` coerced strings to `true`, raw whitespace bypassed published MCP enum/maxLength rules, fractional (`1.5`) or unsafe integer (`9007199254740993`) JSON-RPC IDs lost identity under `JSON.parse`, and missing CLI flag values could silently consume the next flag (`--name --unified`).
- **Decision**:
  1. Validate all raw untrimmed inputs (including exported helper arguments, full `ModelSpec` metadata/extra keys, inactive architecture/vision branches, and unknown keys) strictly before trimming or defaulting; map failures to `ValidationError` / `-32602`.
  2. Inspect raw JSON-RPC lines before `JSON.parse` precision loss to reject non-safe-integer numeric IDs (`1.5`, `9007199254740993`), `null`/boolean/object/array IDs, and `> 1,024`-byte string IDs with `-32600` and `id: null`; reject non-object `params` and validate required `initialize` fields.
  3. Enforce the 4 MiB UTF-8 byte ceiling at the single final wire encoder (`enforceWireBudget`) covering every outgoing response, error, and batch, with a fixed `< 1 KiB` fallback frame.
  4. Reject recognized CLI flags appearing in a value flag's argument slot (`--name --unified` → exit 1; use `--name=--unified` for literal flag-like labels).
- **Reopen Trigger**: When future MCP protocol revisions change envelope or lifecycle requirements.
