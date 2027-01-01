# llm-vram-calc

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-xiaobaiworld-llm-vram-calc-93695545/badge.svg)](https://www.tensorblock.co/mcp/servers/github-xiaobaiworld-llm-vram-calc-93695545)

Zero-dependency TypeScript library, CLI, and local `stdio` MCP server for deterministic LLM GPU VRAM estimation, hardware-first model selection, and SchemaStore-ready sizing reports (`*.vram-report.json`).

For the interactive web calculator with extended hardware tables, GGUF inspection, and side-by-side comparisons, see **[vram.shellnav.com](https://vram.shellnav.com)**. For measured hardware benchmark data, see **[xiaobaiworld/llm-vram-benchmarks](https://github.com/xiaobaiworld/llm-vram-benchmarks)**.

## Why

Back-of-the-envelope VRAM rules (`params × 0.5 GB`) break in production because they ignore:

- **GGML block scale overhead**: `Q4_K_M` averages `~4.85 bpw` (not `4.0`), `Q8_0` is `8.5 bpw` (`34 B / 32 weights`), and `Q4_0` KV cache is `18/32 = 0.5625 B/elem` (not `0.5`).
- **KV cache architecture differences**: Standard GQA, DeepSeek MLA latent compression, and hybrid Sliding Window Attention (Gemma 3 5:1 SWA-1024, OpenAI `gpt-oss` 1:1 SWA-128) diverge by up to 10× at long context.
- **Runtime KV precision boundaries**: Ollama / `llama.cpp` do not support 1.0 B/elem FP8 KV cache (their 8-bit KV is GGML `Q8_0` at `34/32` B/elem), while vLLM does not support GGML `Q8_0`/`Q4_0` KV cache.
- **Effective hardware capacity**: Apple Silicon enforces a ~75% default macOS wired GPU cap on Unified Memory, and multi-GPU setups lose per-extra-card CUDA/NCCL communicator and tensor-sharding reserves (`2× 24 GiB` PCIe yields `46.49 GiB` usable, not `48.00 GiB`).

## Before / After Example

### Naive Rule vs. `llm-vram-calc`

| Scenario | Naive Estimate | `llm-vram-calc` Result | Why It Matters |
| --- | --- | --- | --- |
| `llama-3.3-70b` (`Q4_K_M`, 8K ctx) on `2× 24 GiB` PCIe GPUs | `35.3 GiB` weights vs `48.0 GiB` raw ("plenty of room") | `44.71 GiB` total vs `46.49 GiB` effective usable (**Tight**, `+1.78 GiB` / `3.8%`) | `4.85 bpw` weights (`39.86 GiB`) + `2.50 GiB` GQA KV + `2.34 GiB` runtime + `1.51 GiB` PCIe NCCL/sharding reserve leave only `1.78 GiB` headroom |
| `llama-3.3-70b` (`Q4_K_M`, 8K ctx) on Apple Silicon `48 GiB` Unified | `35.3 GiB` vs `48.0 GiB` ("fits") | `44.71 GiB` vs `36.00 GiB` usable (**Won't Fit**, `-8.71 GiB`) | macOS 75% wired GPU cap limits usable GPU memory to `36 GiB`, and CPU offload cannot bypass shared UMA |
| `gemma-3-27b` (`Q4_K_M`, 128K ctx, Vision ON) | `62L` full GQA = `62.0 GiB` KV + double-counted vision tower | `15.25 GiB` text weights + `10.43 GiB` 5:1 SWA KV + `1.05 GiB` SigLIP mmproj | Uses verified `27.01B` pure text backbone + 10 global / 52 SWA-1024 layers |
| `phi-4-14b` at `32768` context on `24 GiB` GPU | "Fits in VRAM" | Flags `NATIVE_CONTEXT_EXCEEDED` (native `16384`) and downgrades reverse-finder tier | Memory fit never silently hides native context window overflow |

## Installation

```bash
npm install llm-vram-calc
```

Or run directly via CLI / `npx`:

```bash
npx llm-vram-calc estimate --model qwen-3-32b --quant q4_k_m --context 8192 --vram 24
```

## CLI Usage

### 1. Estimate VRAM (`estimate`)

```bash
# Built-in starter model on a 24 GiB GPU
llm-vram-calc estimate --model qwen-3-32b --quant q4_k_m --context 8192 --vram 24

# Multimodal vision model with verified mmproj overhead enabled
llm-vram-calc estimate --model gemma-3-27b --quant q4_k_m --context 32768 --vision --vram 32

# Multi-GPU PCIe rig with JSON sizing report output (*.vram-report.json)
llm-vram-calc estimate --model llama-3.3-70b --quant q4_k_m --context 8192 --vram 24 --gpus 2 --report > llama70b.vram-report.json

# Arbitrary custom model architecture
llm-vram-calc estimate --params-b 14.8 --layers 40 --heads 40 --kv-heads 8 --head-dim 128 --quant q4_k_m --context 32768 --vram 16 --json
```

### 2. Hardware-First Reverse Finder (`fit`)

```bash
# What fits on a 24 GiB GPU at 8K context?
llm-vram-calc fit --vram 24 --context 8192

# Apple Silicon 64 GiB Unified Memory (enforces 75% = 48 GiB cap)
llm-vram-calc fit --vram 64 --unified --context 16384 --kv-quant q8_0 --json

# 2x 24 GiB PCIe GPUs (46.49 GiB effective usable)
llm-vram-calc fit --vram 24 --gpus 2 --interconnect pcie --context 8192
```

### 3. Validate Sizing Reports (`validate-report`)

```bash
llm-vram-calc validate-report examples/sample.vram-report.json
```

### 4. Local `stdio` MCP Server (`mcp`)

```bash
llm-vram-calc mcp
```

## Node / TypeScript API

```ts
import {
  estimateVram,
  findFittingModels,
  buildSizingReport,
  validateSizingReport,
  getEffectiveHardwareMemoryGiB,
} from "llm-vram-calc";

// 1. Effective usable memory (2x 24 GiB PCIe = 46.49 GiB; Apple 64 GiB UMA = 48.0 GiB)
const usable = getEffectiveHardwareMemoryGiB({ vramGiB: 24, gpus: 2, interconnect: "pcie" });
console.log(usable); // 46.49

// 2. Estimate VRAM for a starter model or custom architecture
const est = estimateVram({
  model: "llama-3.3-70b",
  quant: "q4_k_m",
  contextLength: 8192,
  kvQuant: "fp16",
  runtime: "ollama",
  hardware: { vramGiB: 24, gpus: 2, interconnect: "pcie" },
});
console.log(est.breakdown.totalVramGiB.toFixed(2)); // "44.71"
console.log(est.hardwareFit?.verdict); // "tight"

// 3. Hardware-first reverse model finder
const finder = findFittingModels({
  hardware: { vramGiB: 64, unified: true },
  contextLength: 16384,
  kvQuant: "q8_0",
});
console.log(finder.counts);

// 4. Generate and validate a SchemaStore-conformant *.vram-report.json
const report = buildSizingReport({
  model: "qwen-3-32b",
  quant: "q4_k_m",
  contextLength: 8192,
  hardware: { vramGiB: 24 },
});
console.log(validateSizingReport(report).valid); // true
```

## Starter Model Catalog (12 HF-Verified Models)

`llm-vram-calc` ships a compact starter catalog of 12 open-weight models (`llama-3.3-70b`, `llama-3.1-8b`, `qwen-3-32b`, `qwen-3-30b-a3b`, `qwen2.5-vl-7b`, `deepseek-r1-distill-qwen-32b`, `gemma-3-27b`, `mistral-small-3.1-24b`, `phi-4-14b`, `qwq-32b`, `gpt-oss-20b`, `gpt-oss-120b`), plus full support for arbitrary `customModel` specifications (`paramsB`, `activeParamsB`, `nLayers`, `nHeads`, `nKvHeads`, `headDim`, `nativeContext`, `visionMmprojGiB`, `kvCacheType`, `defaultQuant`).

### Methodology, Fit Thresholds & Scope

- **Shared core equations**: Weight sizing, GQA/MLA/SWA/hybrid KV cache sizing, runtime overhead presets, and multi-GPU capacity reserves share the same core equations as `vram.shellnav.com`.
- **Distinct behavior in this package**:
  - `qwen-3-32b` uses its official `32768` native context window (`131072` requires YaRN scaling).
  - **Platform & hardware gating**: `unified: true` (Apple Silicon) cannot be combined with `supportsNvfp4: true` (NVIDIA Blackwell) or `gpus > 1`. Evaluating `runtime: "trt"` (TensorRT-LLM / ExLlamaV2) on `unified: true` sets `runtimeCompatible: false` (`INCOMPATIBLE_PLATFORM_RUNTIME`), marks forward estimates as capacity-only, and returns 0 runnable candidates in `findFittingModels`.
  - Forward `estimateVram` marks `comfortable` at `>= 15%` headroom and `tight` at `0%..15%`; reverse `findFittingModels` marks `comfortable` at `>= 0.8 GiB && >= 12%` headroom and filters every candidate & fallback through the shared platform/runtime/hardware gate.
  - `requiredGpus` searches candidate GPU counts `1..64` using exact multi-GPU reserves at each step, and returns `null` when unified memory cannot fit or `> 64` discrete GPUs would be required.
  - Structural report validation (`validateSizingReport`) enforces Draft-07 schema rules (calendar-aware RFC 3339 `date-time` including UTC month-end leap-second bounds, Unicode code point lengths, `additionalProperties: false`) plus three semantic invariants (`activeParamsB <= totalParamsB`, `unified => gpuCount === 1`, `fitsInMemory === (headroomGiB >= 0)`). Structural validity does not re-verify all arithmetic formulas.

## Local `stdio` MCP Server

`llm-vram-calc` includes a 100% local, zero-network, zero-disk-write JSON-RPC 2.0 `stdio` MCP server (`llm-vram-calc mcp` or `llm-vram-calc-mcp`) exposing 3 tools:

- `estimate_vram` — Compute weights, KV cache, runtime overhead, vision mmproj, runtime compatibility, and optional hardware fit verdict for starter or custom models.
- `find_fitting_models` — Rank runtime- and hardware-compatible starter models against target hardware with deterministic sorting and explicit KV normalization (`ollama` FP8→Q8_0, `vllm`/`trt` GGML Q8_0/Q4_0→FP8).
- `build_sizing_report` — Emit a SchemaStore-conformant `*.vram-report.json` document (`schemaVersion: "1.0.0"`).

### MCP Client Configuration

```json
{
  "mcpServers": {
    "llm-vram-calc": {
      "command": "npx",
      "args": ["-y", "llm-vram-calc", "mcp"]
    }
  }
}
```

Or using a local installation:

```json
{
  "mcpServers": {
    "llm-vram-calc": {
      "command": "./node_modules/.bin/llm-vram-calc",
      "args": ["mcp"]
    }
  }
}
```

## Sizing Report JSON Schema (Draft-07)

Sizing reports (`*.vram-report.json`, `vram-sizing-report.json`) conform to JSON Schema Draft-07:

- Schema: [`schemas/vram-sizing-report.schema.json`](./schemas/vram-sizing-report.schema.json)
- Example: [`examples/sample.vram-report.json`](./examples/sample.vram-report.json)

## Related Projects

- **[vram.shellnav.com](https://vram.shellnav.com)** — Full web VRAM calculator, GGUF header inspector, and GPU comparison matrices.
- **[xiaobaiworld/llm-vram-benchmarks](https://github.com/xiaobaiworld/llm-vram-benchmarks)** — Open benchmark measurements validating real GPU memory & decode speeds.
- **[xiaobaiworld/balance-mask](https://github.com/xiaobaiworld/balance-mask)** — Sister zero-dependency MIT micro-package + local stdio MCP server following the same architecture (merged in [SchemaStore/schemastore#7163](https://github.com/SchemaStore/schemastore/pull/7163) and [TensorBlock/awesome-mcp-servers#14195](https://github.com/TensorBlock/awesome-mcp-servers/pull/14195)).

## Security & Privacy

- Zero runtime dependencies (`"dependencies": {}`).
- Zero outbound network requests and zero telemetry.
- Local MCP server performs zero disk writes, validates raw wire parameters, JSON-RPC envelopes (requiring string `<= 1,024` bytes or safe-integer IDs in `[-2^53+1, 2^53-1]`), and required `initialize` fields, enforces a 4 MiB wire limit across all outgoing frames, and returns `-32602` on invalid params, `-32601` on unknown method/tool, and `-32600` on malformed envelopes.
- See [`PRIVACY.md`](./PRIVACY.md) and [`SECURITY.md`](./SECURITY.md).

## License

MIT © [xiaobaiworld](https://github.com/xiaobaiworld)
