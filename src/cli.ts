#!/usr/bin/env node
import { readFileSync, realpathSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  buildSizingReport,
  estimateVram,
  findFittingModels,
  formatGiB,
  formatPercent,
  STARTER_MODELS,
  validateSizingReport,
  ValidationError,
  type CustomModelConfig,
  type HardwareInput,
  type KvCacheArchitecture,
  type KvQuantId,
  type ModelUseCase,
  type MultiGpuInterconnect,
  type QuantId,
  type RuntimeId,
} from "./index.js";
import { startStdioServer } from "./mcp.js";

const CLI_VERSION = "0.1.0";
const MAX_REPORT_FILE_BYTES = 2 * 1024 * 1024; // 2 MiB

const HELP_TEXT = `llm-vram-calc v${CLI_VERSION} — Zero-dependency LLM VRAM estimator & local MCP server

Usage:
  llm-vram-calc estimate [options]
  llm-vram-calc fit --vram <GiB> [options]
  llm-vram-calc validate-report <path> [--json]
  llm-vram-calc models [--json]
  llm-vram-calc mcp

Estimate options:
  --model <id>              Starter catalog model ID (run 'models' to list all 12)
  --params-b <num>          Custom model total parameters in billions
  --text-params-b <num>     Custom pure text-backbone params in billions
  --active-params-b <num>   Custom MoE active params in billions
  --layers <int>            Custom transformer layer count
  --heads <int>             Custom query head count
  --kv-heads <int>          Custom KV head count (GQA/MQA/MHA)
  --head-dim <int>          Custom head dimension
  --native-context <int>    Custom native context window (default: 131072)
  --vision-mmproj-gib <num> Custom vision projector (mmproj) size in GiB
  --kv-arch <type>          Custom KV architecture: gqa | mla | swa | hybrid
  --mla-dim <int>           Custom MLA compressed dim (requires --kv-arch mla)
  --global-layers <int>     Custom global layers (requires --kv-arch swa)
  --sliding-window <int>    Custom sliding window tokens (requires --kv-arch swa)
  --attn-layers <int>       Custom attention layers (requires --kv-arch hybrid)
  --quant <id>              fp16 | bf16 | q8_0 | fp8 | q6_k | q5_k_m | q4_k_m | q4_0 | mxfp4 | nvfp4 | fp4 | q3_k_m | q2_k
  --context <int>           Context length in tokens (default: 8192)
  --batch <int>             Batch size / concurrent sequences (default: 1)
  --kv-quant <id>           KV cache precision: fp16 | fp8 | q8_0 | q4_0 (default: fp16)
  --runtime <id>            ollama | vllm | trt (default: ollama)
  --vision                  Include multimodal vision mmproj overhead
  --vram <GiB>              Target VRAM per GPU (>= 0.25 GiB, or unified pool with --unified)
  --gpus <int>              GPU count (default: 1; must be 1 with --unified)
  --unified                 Apple Silicon unified memory mode (75% wired cap)
  --usable-ratio <num>      Override usable memory ratio in [0.1, 1]
  --interconnect <type>     Multi-GPU interconnect: pcie | nvlink | rdma (default: pcie)
  --bandwidth <GB/s>        Override total memory bandwidth in GB/s
  --nvfp4                   Hardware supports Blackwell native NVFP4
  --name <label>            Optional custom hardware display name
  --report                  Emit a SchemaStore-conformant *.vram-report.json document (requires --vram)
  --generated-at <rfc3339>  Optional RFC 3339 timestamp for --report
  --json                    Emit machine-readable JSON output

Fit (reverse finder) options:
  --vram <GiB>              Required VRAM per GPU (>= 0.25 GiB, or unified pool with --unified)
  --gpus <int>              GPU count (default: 1)
  --unified                 Apple Silicon unified memory mode (75% wired cap)
  --usable-ratio <num>      Override usable memory ratio in [0.1, 1]
  --interconnect <type>     pcie | nvlink | rdma (default: pcie)
  --bandwidth <GB/s>        Override total memory bandwidth in GB/s
  --name <label>            Optional custom hardware display name
  --context <int>           Context length in tokens (default: 8192)
  --kv-quant <id>           fp16 | fp8 | q8_0 | q4_0 (default: fp16)
  --runtime <id>            ollama | vllm | trt (default: ollama)
  --use-case <filter>       all | coding | reasoning | vision | edge (default: all)
  --vision                  Include vision mmproj overhead
  --nvfp4                   Hardware supports Blackwell native NVFP4
  --json                    Emit machine-readable JSON output
`;

interface ParsedArgs {
  flags: Map<string, string | boolean>;
  positionals: string[];
}

const VALUE_FLAGS = new Set([
  "--model",
  "--params-b",
  "--text-params-b",
  "--active-params-b",
  "--layers",
  "--heads",
  "--kv-heads",
  "--head-dim",
  "--native-context",
  "--vision-mmproj-gib",
  "--kv-arch",
  "--mla-dim",
  "--global-layers",
  "--sliding-window",
  "--attn-layers",
  "--quant",
  "--context",
  "--batch",
  "--kv-quant",
  "--runtime",
  "--vram",
  "--gpus",
  "--usable-ratio",
  "--interconnect",
  "--bandwidth",
  "--use-case",
  "--name",
  "--generated-at",
]);

const BOOLEAN_FLAGS = new Set([
  "--unified",
  "--vision",
  "--json",
  "--report",
  "--nvfp4",
  "--help",
  "-h",
  "--version",
  "-v",
]);

const CUSTOM_MODEL_FLAGS = new Set([
  "--params-b",
  "--text-params-b",
  "--active-params-b",
  "--layers",
  "--heads",
  "--kv-heads",
  "--head-dim",
  "--native-context",
  "--vision-mmproj-gib",
  "--kv-arch",
  "--mla-dim",
  "--global-layers",
  "--sliding-window",
  "--attn-layers",
]);

const MODELS_ALLOWED_FLAGS = new Set(["--json", "--help", "-h"]);
const VALIDATE_ALLOWED_FLAGS = new Set(["--json", "--help", "-h"]);
const FIT_ALLOWED_FLAGS = new Set([
  "--vram",
  "--gpus",
  "--unified",
  "--usable-ratio",
  "--interconnect",
  "--bandwidth",
  "--name",
  "--context",
  "--kv-quant",
  "--runtime",
  "--use-case",
  "--vision",
  "--nvfp4",
  "--json",
  "--help",
  "-h",
]);
const ESTIMATE_ALLOWED_FLAGS = new Set([
  "--model",
  ...CUSTOM_MODEL_FLAGS,
  "--quant",
  "--context",
  "--batch",
  "--kv-quant",
  "--runtime",
  "--vision",
  "--vram",
  "--gpus",
  "--unified",
  "--usable-ratio",
  "--interconnect",
  "--bandwidth",
  "--nvfp4",
  "--name",
  "--report",
  "--generated-at",
  "--json",
  "--help",
  "-h",
]);

function parseFlags(
  args: string[],
  allowedFlags: ReadonlySet<string>,
  commandName: string,
): ParsedArgs {
  const flags = new Map<string, string | boolean>();
  const positionals: string[] = [];

  for (let i = 0; i < args.length; i += 1) {
    const token = args[i]!;
    if (!token.startsWith("-")) {
      positionals.push(token);
      continue;
    }

    let key = token;
    let inlineVal: string | undefined;
    const eqIdx = token.indexOf("=");
    if (eqIdx !== -1) {
      key = token.slice(0, eqIdx);
      inlineVal = token.slice(eqIdx + 1);
    }

    if (!allowedFlags.has(key)) {
      if (VALUE_FLAGS.has(key) || BOOLEAN_FLAGS.has(key)) {
        throw new ValidationError(
          "INVALID_CLI_FLAG",
          `Flag '${key}' is not supported by '${commandName}'`,
        );
      }
      throw new ValidationError("INVALID_CLI_FLAG", `Unknown flag: ${key}`);
    }

    if (flags.has(key)) {
      throw new ValidationError(
        "DUPLICATE_CLI_FLAG",
        `Duplicate flag '${key}' is not allowed`,
      );
    }

    if (BOOLEAN_FLAGS.has(key)) {
      if (inlineVal !== undefined) {
        if (inlineVal === "true" || inlineVal === "1") {
          flags.set(key, true);
        } else if (inlineVal === "false" || inlineVal === "0") {
          flags.set(key, false);
        } else {
          throw new ValidationError(
            "INVALID_CLI_FLAG",
            `Boolean flag '${key}' cannot accept value '${inlineVal}'`,
          );
        }
      } else {
        flags.set(key, true);
      }
      continue;
    }

    if (VALUE_FLAGS.has(key)) {
      let value = inlineVal;
      if (value === undefined) {
        if (i + 1 >= args.length) {
          throw new ValidationError("INVALID_CLI_FLAG", `Flag '${key}' requires a value`);
        }
        const next = args[i + 1]!;
        const nextKey = next.includes("=") ? next.slice(0, next.indexOf("=")) : next;
        if (VALUE_FLAGS.has(nextKey) || BOOLEAN_FLAGS.has(nextKey)) {
          throw new ValidationError(
            "INVALID_CLI_FLAG",
            `Flag '${key}' requires a value (got flag '${next}'; use '${key}=${next}' to pass a literal flag-like value)`,
          );
        }
        value = next;
        i += 1;
      }
      flags.set(key, value);
      continue;
    }

    throw new ValidationError("INVALID_CLI_FLAG", `Unknown flag: ${key}`);
  }

  return { flags, positionals };
}

function getStringFlag(flags: Map<string, string | boolean>, key: string): string | undefined {
  const val = flags.get(key);
  return typeof val === "string" ? val : undefined;
}

function getBoolFlag(flags: Map<string, string | boolean>, key: string): boolean {
  return flags.get(key) === true;
}

function parseStrictNumber(raw: string | undefined, flagName: string): number | undefined {
  if (raw === undefined) return undefined;
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    throw new ValidationError("INVALID_NUMBER", `${flagName} requires a finite numeric value`);
  }
  const num = Number(trimmed);
  if (!Number.isFinite(num)) {
    throw new ValidationError("INVALID_NUMBER", `${flagName} must be a finite number (got '${raw}')`);
  }
  return num;
}

function buildHardwareFromFlags(flags: Map<string, string | boolean>): HardwareInput | undefined {
  const vram = parseStrictNumber(getStringFlag(flags, "--vram"), "--vram");
  const gpus = parseStrictNumber(getStringFlag(flags, "--gpus"), "--gpus");
  const unified = getBoolFlag(flags, "--unified");
  const usableRatio = parseStrictNumber(getStringFlag(flags, "--usable-ratio"), "--usable-ratio");
  const interconnect = getStringFlag(flags, "--interconnect") as MultiGpuInterconnect | undefined;
  const bandwidthGBs = parseStrictNumber(getStringFlag(flags, "--bandwidth"), "--bandwidth");
  const supportsNvfp4 = getBoolFlag(flags, "--nvfp4");
  const name = getStringFlag(flags, "--name");

  if (vram === undefined) {
    if (
      gpus !== undefined ||
      unified ||
      usableRatio !== undefined ||
      interconnect !== undefined ||
      bandwidthGBs !== undefined ||
      supportsNvfp4 ||
      name !== undefined
    ) {
      throw new ValidationError(
        "MISSING_VRAM",
        "Hardware flags (--gpus, --unified, --interconnect, --usable-ratio, --bandwidth, --nvfp4, --name) require --vram <GiB>",
      );
    }
    return undefined;
  }

  return {
    vramGiB: vram,
    ...(gpus !== undefined ? { gpus } : {}),
    ...(unified ? { unified: true } : {}),
    ...(usableRatio !== undefined ? { usableRatio } : {}),
    ...(interconnect !== undefined ? { interconnect } : {}),
    ...(bandwidthGBs !== undefined ? { bandwidthGBs } : {}),
    ...(supportsNvfp4 ? { supportsNvfp4: true } : {}),
    ...(name !== undefined ? { name } : {}),
  };
}

function buildCustomModelFromFlags(
  flags: Map<string, string | boolean>,
  hasCatalogModel: boolean,
): CustomModelConfig | undefined {
  const suppliedCustomFlags = Array.from(CUSTOM_MODEL_FLAGS).filter((f) => flags.has(f));
  if (suppliedCustomFlags.length === 0) return undefined;

  if (hasCatalogModel) {
    throw new ValidationError(
      "AMBIGUOUS_MODEL",
      `Custom model flags (${suppliedCustomFlags.join(", ")}) cannot be combined with --model`,
    );
  }

  const paramsB = parseStrictNumber(getStringFlag(flags, "--params-b"), "--params-b");
  const nLayers = parseStrictNumber(getStringFlag(flags, "--layers"), "--layers");
  const nKvHeads = parseStrictNumber(getStringFlag(flags, "--kv-heads"), "--kv-heads");
  const headDim = parseStrictNumber(getStringFlag(flags, "--head-dim"), "--head-dim");

  if (paramsB === undefined || nLayers === undefined || nKvHeads === undefined || headDim === undefined) {
    throw new ValidationError(
      "INVALID_MODEL_CONFIG",
      "Custom model estimation requires --params-b, --layers, --kv-heads, and --head-dim",
    );
  }

  const kvCacheType = (getStringFlag(flags, "--kv-arch") ?? "gqa") as KvCacheArchitecture;
  if (flags.has("--mla-dim") && kvCacheType !== "mla") {
    throw new ValidationError("INVALID_CLI_FLAG", "--mla-dim requires --kv-arch mla");
  }
  if ((flags.has("--global-layers") || flags.has("--sliding-window")) && kvCacheType !== "swa") {
    throw new ValidationError(
      "INVALID_CLI_FLAG",
      "--global-layers and --sliding-window require --kv-arch swa",
    );
  }
  if (flags.has("--attn-layers") && kvCacheType !== "hybrid") {
    throw new ValidationError("INVALID_CLI_FLAG", "--attn-layers requires --kv-arch hybrid");
  }

  const textParamsB = parseStrictNumber(getStringFlag(flags, "--text-params-b"), "--text-params-b");
  const activeParamsB = parseStrictNumber(getStringFlag(flags, "--active-params-b"), "--active-params-b");
  const nHeads = parseStrictNumber(getStringFlag(flags, "--heads"), "--heads");
  const nativeContext = parseStrictNumber(getStringFlag(flags, "--native-context"), "--native-context");
  const visionMmprojGiB = parseStrictNumber(getStringFlag(flags, "--vision-mmproj-gib"), "--vision-mmproj-gib");
  const mlaCompressedDim = parseStrictNumber(getStringFlag(flags, "--mla-dim"), "--mla-dim");
  const globalAttentionLayers = parseStrictNumber(getStringFlag(flags, "--global-layers"), "--global-layers");
  const slidingWindowTokens = parseStrictNumber(getStringFlag(flags, "--sliding-window"), "--sliding-window");
  const attentionLayers = parseStrictNumber(getStringFlag(flags, "--attn-layers"), "--attn-layers");

  return {
    paramsB,
    nLayers,
    nKvHeads,
    headDim,
    ...(textParamsB !== undefined ? { textParamsB } : {}),
    ...(activeParamsB !== undefined ? { activeParamsB } : {}),
    ...(nHeads !== undefined ? { nHeads } : {}),
    ...(nativeContext !== undefined ? { nativeContext } : {}),
    ...(visionMmprojGiB !== undefined ? { visionMmprojGiB } : {}),
    ...(flags.has("--kv-arch") ? { kvCacheType } : {}),
    ...(mlaCompressedDim !== undefined ? { mlaCompressedDim } : {}),
    ...(globalAttentionLayers !== undefined ? { globalAttentionLayers } : {}),
    ...(slidingWindowTokens !== undefined ? { slidingWindowTokens } : {}),
    ...(attentionLayers !== undefined ? { attentionLayers } : {}),
  };
}

export interface CliIo {
  stdout: (text: string) => void;
  stderr: (text: string) => void;
}

const DEFAULT_IO: CliIo = {
  stdout: (text) => process.stdout.write(text),
  stderr: (text) => process.stderr.write(text),
};

export function runCli(argv: string[], io: CliIo = DEFAULT_IO): number {
  if (argv.length === 0 || argv[0] === "--help" || argv[0] === "-h" || argv[0] === "help") {
    io.stdout(HELP_TEXT);
    return 0;
  }
  if (argv[0] === "--version" || argv[0] === "-v") {
    io.stdout(`${CLI_VERSION}\n`);
    return 0;
  }

  const command = argv[0]!;
  const rest = argv.slice(1);

  try {
    if (command === "mcp") {
      if (rest.length > 0) {
        throw new ValidationError(
          "INVALID_CLI_FLAG",
          `'mcp' subcommand does not accept extra arguments: ${rest.join(" ")}`,
        );
      }
      startStdioServer();
      return 0;
    }

    if (command === "models") {
      const { flags, positionals } = parseFlags(rest, MODELS_ALLOWED_FLAGS, "models");
      if (getBoolFlag(flags, "--help") || getBoolFlag(flags, "-h")) {
        io.stdout(HELP_TEXT);
        return 0;
      }
      if (positionals.length > 0) {
        throw new ValidationError("INVALID_CLI_FLAG", `Unexpected positional argument(s): ${positionals.join(", ")}`);
      }
      const asJson = getBoolFlag(flags, "--json");
      if (asJson) {
        io.stdout(`${JSON.stringify(STARTER_MODELS, null, 2)}\n`);
        return 0;
      }
      io.stdout("Starter Flagship Models (12 HF-verified):\n");
      for (const m of STARTER_MODELS) {
        const moeTag = m.isMoE ? `MoE ${m.activeParamsB}B active` : "Dense";
        const visTag = m.vision ? " + Vision" : "";
        io.stdout(
          `  ${m.id.padEnd(28)} ${String(m.totalParamsB).padStart(6)}B  ${moeTag.padEnd(18)} ${m.kvCacheType.toUpperCase().padEnd(4)}  ctx=${m.nativeContext}${visTag}\n`,
        );
      }
      return 0;
    }

    if (command === "estimate") {
      const { flags, positionals } = parseFlags(rest, ESTIMATE_ALLOWED_FLAGS, "estimate");
      if (getBoolFlag(flags, "--help") || getBoolFlag(flags, "-h")) {
        io.stdout(HELP_TEXT);
        return 0;
      }
      if (positionals.length > 0) {
        throw new ValidationError("INVALID_CLI_FLAG", `Unexpected positional argument(s): ${positionals.join(", ")}`);
      }
      const model = getStringFlag(flags, "--model");
      const customModel = buildCustomModelFromFlags(flags, model !== undefined);
      const quant = getStringFlag(flags, "--quant") as QuantId | undefined;
      const contextLength = parseStrictNumber(getStringFlag(flags, "--context"), "--context");
      const batchSize = parseStrictNumber(getStringFlag(flags, "--batch"), "--batch");
      const kvQuant = getStringFlag(flags, "--kv-quant") as KvQuantId | undefined;
      const runtime = getStringFlag(flags, "--runtime") as RuntimeId | undefined;
      const includeVision = getBoolFlag(flags, "--vision");
      const hardware = buildHardwareFromFlags(flags);
      const asReport = getBoolFlag(flags, "--report");
      const asJson = getBoolFlag(flags, "--json");
      const generatedAt = getStringFlag(flags, "--generated-at");

      if (generatedAt !== undefined && !asReport) {
        throw new ValidationError("INVALID_CLI_FLAG", "--generated-at requires --report");
      }

      if (asReport) {
        if (!hardware) {
          throw new ValidationError("MISSING_HARDWARE", "--report requires --vram <GiB>");
        }
        const report = buildSizingReport({
          hardware,
          ...(model !== undefined ? { model } : {}),
          ...(customModel !== undefined ? { customModel } : {}),
          ...(quant !== undefined ? { quant } : {}),
          ...(contextLength !== undefined ? { contextLength } : {}),
          ...(batchSize !== undefined ? { batchSize } : {}),
          ...(kvQuant !== undefined ? { kvQuant } : {}),
          ...(runtime !== undefined ? { runtime } : {}),
          ...(includeVision ? { includeVision: true } : {}),
          ...(generatedAt !== undefined ? { generatedAt } : {}),
        });
        io.stdout(`${JSON.stringify(report, null, 2)}\n`);
        return 0;
      }

      const result = estimateVram({
        ...(model !== undefined ? { model } : {}),
        ...(customModel !== undefined ? { customModel } : {}),
        ...(quant !== undefined ? { quant } : {}),
        ...(contextLength !== undefined ? { contextLength } : {}),
        ...(batchSize !== undefined ? { batchSize } : {}),
        ...(kvQuant !== undefined ? { kvQuant } : {}),
        ...(runtime !== undefined ? { runtime } : {}),
        ...(includeVision ? { includeVision: true } : {}),
        ...(hardware !== undefined ? { hardware } : {}),
      });

      if (asJson) {
        io.stdout(`${JSON.stringify(result, null, 2)}\n`);
        return 0;
      }

      const b = result.breakdown;
      io.stdout(`Model:    ${result.model.name} (${result.model.totalParamsB}B${result.model.isMoE ? `, ${result.model.activeParamsB}B active` : ""})\n`);
      io.stdout(`Config:   quant=${result.config.quant} (${result.config.bitsPerWeight} bpw) | ctx=${result.config.contextLength} | kv=${result.config.kvQuant} | batch=${result.config.batchSize} | runtime=${result.config.runtime}\n`);
      io.stdout(`Weights:  ${formatGiB(b.modelWeightsGiB)} (${formatPercent(b.weightsSharePct)})${b.usedMeasuredWeights ? " [verified artifact]" : ""}\n`);
      io.stdout(`KV Cache: ${formatGiB(b.kvCacheGiB)} (${formatPercent(b.kvSharePct)}, ${b.kvCachePerTokenKiB.toFixed(1)} KiB/tok, ${b.kvFormula.toUpperCase()})\n`);
      io.stdout(`Overhead: ${formatGiB(b.overheadGiB)} (${formatPercent(b.overheadSharePct)})\n`);
      if (b.visionEnabled) {
        io.stdout(`Vision:   ${formatGiB(b.visionMmprojGiB)} (${formatPercent(b.visionSharePct)}, +${b.visionImageTokens} img tokens)\n`);
      }
      io.stdout(`Total:    ${formatGiB(b.totalVramGiB)}\n`);
      if (result.hardwareFit) {
        const fit = result.hardwareFit;
        const reqLabel = fit.requiredGpus === null ? "n/a" : String(fit.requiredGpus);
        io.stdout(
          `Hardware: ${fit.hardwareName} -> usable ${formatGiB(fit.capacity.effectiveUsableGiB)} | verdict=${fit.verdict} (${fit.verdictLabel}) | reqGpus=${reqLabel} | headroom=${formatGiB(fit.headroomGiB)} (${formatPercent(fit.headroomPct)}) | est=${fit.estimatedTokPerSec.toFixed(1)} tok/s\n`,
        );
      }
      if (result.warnings.length > 0) {
        io.stdout("Warnings:\n");
        for (const w of result.warnings) {
          io.stdout(`  - ${w}\n`);
        }
      }
      return 0;
    }

    if (command === "fit") {
      const { flags, positionals } = parseFlags(rest, FIT_ALLOWED_FLAGS, "fit");
      if (getBoolFlag(flags, "--help") || getBoolFlag(flags, "-h")) {
        io.stdout(HELP_TEXT);
        return 0;
      }
      if (positionals.length > 0) {
        throw new ValidationError("INVALID_CLI_FLAG", `Unexpected positional argument(s): ${positionals.join(", ")}`);
      }
      const hardware = buildHardwareFromFlags(flags);
      if (!hardware) {
        throw new ValidationError("MISSING_HARDWARE", "'fit' requires --vram <GiB>");
      }
      const contextLength = parseStrictNumber(getStringFlag(flags, "--context"), "--context");
      const kvQuant = getStringFlag(flags, "--kv-quant") as KvQuantId | undefined;
      const runtime = getStringFlag(flags, "--runtime") as RuntimeId | undefined;
      const useCase = getStringFlag(flags, "--use-case") as ("all" | ModelUseCase) | undefined;
      const includeVision = getBoolFlag(flags, "--vision");
      const asJson = getBoolFlag(flags, "--json");

      const result = findFittingModels({
        hardware,
        ...(contextLength !== undefined ? { contextLength } : {}),
        ...(kvQuant !== undefined ? { kvQuant } : {}),
        ...(runtime !== undefined ? { runtime } : {}),
        ...(useCase !== undefined ? { useCase } : {}),
        ...(includeVision ? { includeVision: true } : {}),
      });

      if (asJson) {
        io.stdout(`${JSON.stringify(result, null, 2)}\n`);
        return 0;
      }

      io.stdout(
        `Hardware: ${result.hardware.name} (effective usable: ${formatGiB(result.hardware.capacity.effectiveUsableGiB)})\n`,
      );
      io.stdout(
        `Config:   ctx=${result.config.contextLength} | kv=${result.config.effectiveKvQuant} | runtime=${result.config.runtime} | useCase=${result.config.useCase}\n`,
      );
      for (const m of result.matches) {
        const quantCol = (m.recommendedQuant ?? "none").padEnd(7);
        io.stdout(
          `  ${m.tier.padEnd(23)} ${m.modelId.padEnd(28)} ${quantCol} ${formatGiB(m.totalVramGiB).padStart(10)}  headroom=${formatGiB(m.headroomGiB).padStart(10)} (${formatPercent(m.headroomPct).padStart(6)})  ~${m.estimatedTokPerSec.toFixed(1)} tok/s\n`,
        );
      }
      if (result.warnings.length > 0) {
        io.stdout("Warnings:\n");
        for (const w of result.warnings) {
          io.stdout(`  - ${w}\n`);
        }
      }
      return 0;
    }

    if (command === "validate-report") {
      const { flags, positionals } = parseFlags(rest, VALIDATE_ALLOWED_FLAGS, "validate-report");
      if (getBoolFlag(flags, "--help") || getBoolFlag(flags, "-h")) {
        io.stdout(HELP_TEXT);
        return 0;
      }
      if (positionals.length !== 1) {
        throw new ValidationError(
          "INVALID_CLI_FLAG",
          "Usage: llm-vram-calc validate-report <path-to-report.json> [--json]",
        );
      }
      const targetPath = positionals[0]!;
      const asJson = getBoolFlag(flags, "--json");

      let st;
      try {
        st = statSync(targetPath);
      } catch {
        throw new ValidationError("FILE_NOT_FOUND", `Cannot read report file: ${targetPath}`);
      }
      if (!st.isFile()) {
        throw new ValidationError("INVALID_FILE", `Path is not a regular file: ${targetPath}`);
      }
      if (st.size > MAX_REPORT_FILE_BYTES) {
        throw new ValidationError("FILE_TOO_LARGE", `Report file exceeds 2 MiB limit: ${targetPath}`);
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(readFileSync(targetPath, "utf8"));
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        const invalidRes = { valid: false, errors: [`Invalid JSON: ${msg}`] };
        if (asJson) {
          io.stdout(`${JSON.stringify(invalidRes, null, 2)}\n`);
        } else {
          io.stderr(`INVALID: JSON parse error (${msg})\n`);
        }
        return 1;
      }

      const validation = validateSizingReport(parsed);
      if (asJson) {
        io.stdout(`${JSON.stringify(validation, null, 2)}\n`);
      } else if (validation.valid) {
        io.stdout(`VALID: ${targetPath}\n`);
      } else {
        io.stderr(`INVALID: ${targetPath} (${validation.errors.length} error(s))\n`);
        for (const e of validation.errors) {
          io.stderr(`  - ${e}\n`);
        }
      }
      return validation.valid ? 0 : 1;
    }

    throw new ValidationError(
      "UNKNOWN_COMMAND",
      `Unknown command '${command}'. Run 'llm-vram-calc --help' for usage.`,
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    io.stderr(`Error: ${msg}\n`);
    return 1;
  }
}

function isExecutedDirectly(): boolean {
  if (!process.argv[1]) {
    return false;
  }
  try {
    return realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
}

if (isExecutedDirectly()) {
  process.stdout.on("error", (err: NodeJS.ErrnoException) => {
    if (err.code === "EPIPE") {
      process.exit(0);
    }
    throw err;
  });
  const code = runCli(process.argv.slice(2));
  if (code !== 0) {
    process.exitCode = code;
  }
}
