# Design Decisions (`llm-vram-calc`)

This document records the core architectural, mathematical, and protocol decisions for `llm-vram-calc` (`v0.1.0`, MIT, zero runtime dependencies), including alternatives evaluated and reopen triggers.

---

## DD-001: Exact Formula Parity with `vram.shellnav.com` (`vram-calculator`)

- **Date**: 2027-01-01
- **Status**: Accepted & Verified
- **Problem**: Users moving between the web UI (`vram.shellnav.com`), CLI pipelines, and local MCP agents expect identical GiB numbers, headroom percentages, and hardware capacity calculations.
- **Options Considered**:
  1. Simplified rule-of-thumb approximations (`params * bpw / 8 * 1.2`).
  2. Exact binary GiB (`1024^3`) weight, GGML block-scaled KV cache (`34/32` for `q8_0`, `18/32` for `q4_0`), SWA/MLA/hybrid KV formulas, verified MXFP4 artifact overrides (`gpt-oss-20b` = `12.85 GiB`, `gpt-oss-120b` = `60.88 GiB`), Apple Silicon 75% wired cap, and Multi-GPU PCIe/NVLink/RDMA communicator + sharding reserves (`2%` per extra card capped at `10%`).
- **Decision**: **Option 2**.
- **Rationale**: Eliminates drift between web UI and CLI/MCP outputs and prevents OOM surprises on tight configurations (e.g. `llama-3.3-70b` Q4_K_M on `2× 24 GiB` PCIe = `44.71 GiB` vs `46.49 GiB` usable).
- **Reopen Trigger**: Only if upstream `vram-calculator` updates calibrated bpw constants or runtime reserve ratios based on new empirical benchmark data.

---

## DD-002: Open-Core Lean Starter Catalog (12 Flagship Models) + Arbitrary Custom Configs

- **Date**: 2027-01-01
- **Status**: Accepted & Verified
- **Problem**: Balance out-of-the-box developer ergonomics with package size (`< 64 KiB` tarball) and open-core product boundaries.
- **Options Considered**:
  1. Ship the entire 43+ model web catalog, hardware pricing tables, and SEO comparison data.
  2. Ship zero built-in models (custom parameters only).
  3. Ship 12 flagship HF-verified models spanning dense, MoE, SWA, multimodal vision (`mmproj`), and native MXFP4, plus full arbitrary `customModel` support.
- **Decision**: **Option 3**.
- **Rationale**: Covers all architecture codepaths (`gqa`, `swa`, MoE, `vision`, `textParamsB`, native `mxfp4`) while keeping the npm tarball minimal and leaving commercial UI/comparison datasets in `vram.shellnav.com`.
- **Reopen Trigger**: When major flagship open-weight model families supersede current starter defaults.

---

## DD-003: Strict Runtime & KV Precision Compatibility Gating

- **Date**: 2027-01-01
- **Status**: Accepted & Verified
- **Problem**: Silently substituting `fp8` KV (`1.0 B/elem`) for GGML `q8_0` (`1.0625 B/elem`) on Ollama/`llama.cpp`, or ignoring unsupported GGML KV types on vLLM, can turn a tight fit into a runtime OOM.
- **Decision**:
  1. `estimateVram` preserves exact mathematical computation for the requested `kvQuant` while surfacing explicit `runtimeCompatibility` flags (`quantCompatible`, `kvCacheCompatible`, `supported`, `suggestedKvQuant`) and warning codes.
  2. `findFittingModels` normalizes `kvQuant: "fp8"` to `"q8_0"` when `runtime === "ollama"` before computing fit tiers and records `kvNormalizedFromFp8: true` plus an explicit warning.
- **Reopen Trigger**: If Ollama or `llama.cpp` adds native `1.0 B/elem` FP8 KV cache support or vLLM adds native GGML block KV support.

---

## DD-004: Zero-Dependency Runtime Structural Validator Paired with Draft-07 SchemaStore Schema

- **Date**: 2027-01-01
- **Status**: Accepted & Verified
- **Problem**: `llm-vram-calc validate-report <path>` must strictly validate `*.vram-report.json` files at runtime without pulling `ajv` into production `"dependencies"`.
- **Options Considered**:
  1. Add `ajv` and `ajv-formats` to runtime `dependencies`.
  2. Implement a pure TypeScript zero-dependency validator (`src/validator.ts`) enforcing every Draft-07 schema constraint + semantic invariants, and cross-verify parity against `ajv` + `ajv-formats` in `devDependencies` tests.
- **Decision**: **Option 2**.
- **Rationale**: Preserves `"dependencies": {}`, keeps install/pack size tiny, and guarantees runtime validation never diverges from `schemas/vram-sizing-report.schema.json` via dual-validator test assertions.
- **Reopen Trigger**: If the report schema grows complex recursive combinators where hand-maintained parity becomes error-prone.

---

## DD-005: JSON Schema Draft-07 & File Match Convention (`*.vram-report.json`)

- **Date**: 2027-01-01
- **Status**: Accepted & Verified
- **Problem**: Ensure compatibility with SchemaStore catalog submission guidelines (mirroring `SchemaStore/schemastore#7163`).
- **Decision**: Author `schemas/vram-sizing-report.schema.json` strictly in JSON Schema Draft-07 (`http://json-schema.org/draft-07/schema#`), using `definitions`, `additionalProperties: false` on every object, explicit enums/bounds, `format: "date-time"`, valid `$id`, and validated `examples`.
- **Reopen Trigger**: If a breaking schema v2.0.0 is introduced.

---

## DD-006: Clean Negative-Zero Normalization & Strict Non-Finite Rejection

- **Date**: 2027-01-01
- **Status**: Accepted & Verified
- **Problem**: Floating-point rounding near zero (e.g. `-0.0001` formatted to 1 decimal place) emits `"-0.0%"` in JS; permissive `|| fallback` coercions silently hide `NaN`, `Infinity`, or `<= 0` VRAM inputs.
- **Decision**: Route all rounded numeric outputs and formatters through `normalizeZero`, and strictly throw `ValidationError` (mapped to JSON-RPC `-32602` in MCP and exit code `1` in CLI) on any `NaN`, `Infinity`, `<= 0`, or non-finite numeric input.
- **Reopen Trigger**: None; permanent safety invariant.

---

## DD-007: Local `stdio` MCP Server Error Semantics (`-32602` / `-32601`)

- **Date**: 2027-01-01
- **Status**: Accepted & Verified
- **Problem**: MCP hosts rely on clean JSON-RPC 2.0 responses over `stdout` with no diagnostic logs leaking onto `stdout` and unambiguous error codes.
- **Decision**: Return `-32601` for unknown methods AND unknown tool names, `-32602` for invalid or unexpected tool parameters, `-32600` for malformed JSON-RPC envelopes (or batch arrays under protocol `2025-06-18`), and `-32700` for invalid JSON lines; perform zero network calls and zero disk writes.
- **Reopen Trigger**: When future MCP protocol revisions introduce mandatory new capability handshakes.
