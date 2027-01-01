#!/usr/bin/env node
import { realpathSync } from "node:fs";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import {
  buildSizingReport,
  estimateVram,
  findFittingModels,
  KV_QUANT_OPTIONS,
  QUANT_OPTIONS,
  RUNTIME_PRESETS,
  STARTER_MODELS,
  ValidationError,
  type CustomModelConfig,
  type EstimateVramInput,
  type FindFittingModelsInput,
  type HardwareInput,
  type KvQuantId,
  type ModelUseCase,
  type QuantId,
  type RuntimeId,
} from "./index.js";

const SERVER_NAME = "llm-vram-calc";
const SERVER_VERSION = "0.1.0";
const SUPPORTED_PROTOCOL_VERSIONS = new Set(["2025-06-18", "2025-03-26", "2024-11-05"]);
const DEFAULT_PROTOCOL_VERSION = "2025-03-26";
const MAX_MCP_RESPONSE_BYTES = 4 * 1024 * 1024; // 4 MiB

interface JsonRpcRequest {
  jsonrpc: "2.0";
  id?: string | number | null;
  method: string;
  params?: Record<string, unknown>;
}

interface JsonRpcSuccess {
  jsonrpc: "2.0";
  id: string | number | null;
  result: unknown;
}

interface JsonRpcError {
  jsonrpc: "2.0";
  id: string | number | null;
  error: {
    code: number;
    message: string;
    data?: unknown;
  };
}

export type JsonRpcResponse = JsonRpcSuccess | JsonRpcError;

class InvalidParamsError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "InvalidParamsError";
  }
}

const QUANT_ENUM = QUANT_OPTIONS.map((q) => q.id);
const KV_QUANT_ENUM = KV_QUANT_OPTIONS.map((k) => k.id);
const RUNTIME_ENUM = RUNTIME_PRESETS.map((r) => r.id);
const MODEL_ENUM = STARTER_MODELS.map((m) => m.id);

const CUSTOM_MODEL_JSON_SCHEMA = {
  type: "object",
  additionalProperties: false,
  required: ["paramsB", "nLayers", "nKvHeads", "headDim"],
  properties: {
    name: { type: "string", minLength: 1, maxLength: 120 },
    paramsB: { type: "number", exclusiveMinimum: 0, maximum: 5000 },
    textParamsB: { type: "number", exclusiveMinimum: 0, maximum: 5000 },
    activeParamsB: { type: "number", exclusiveMinimum: 0, maximum: 5000 },
    nLayers: { type: "integer", minimum: 1, maximum: 512 },
    nHeads: { type: "integer", minimum: 1, maximum: 512 },
    nKvHeads: { type: "integer", minimum: 1, maximum: 512 },
    headDim: { type: "integer", minimum: 16, maximum: 1024 },
    nativeContext: { type: "integer", minimum: 256, maximum: 10000000 },
    visionMmprojGiB: { type: "number", minimum: 0, maximum: 64 },
    visionActivationGiB: { type: "number", minimum: 0, maximum: 32 },
    tokensPerImage: { type: "integer", minimum: 0, maximum: 65536 },
    defaultQuant: { type: "string", enum: QUANT_ENUM },
    kvCacheType: { type: "string", enum: ["gqa", "mla", "swa", "hybrid"] },
    mlaCompressedDim: { type: "integer", minimum: 16, maximum: 16384 },
    globalAttentionLayers: { type: "integer", minimum: 0, maximum: 512 },
    slidingWindowTokens: { type: "integer", minimum: 64, maximum: 10000000 },
    attentionLayers: { type: "integer", minimum: 1, maximum: 512 },
  },
} as const;

const HARDWARE_JSON_SCHEMA = {
  type: "object",
  additionalProperties: false,
  required: ["vramGiB"],
  properties: {
    vramGiB: {
      type: "number",
      exclusiveMinimum: 0,
      maximum: 16384,
      description: "VRAM per GPU card in GiB, or total unified memory pool when unified=true.",
    },
    gpus: {
      type: "integer",
      minimum: 1,
      maximum: 64,
      default: 1,
      description: "Number of GPUs (must be 1 when unified=true).",
    },
    unified: {
      type: "boolean",
      default: false,
      description: "True for Apple Silicon unified memory (applies 75% wired GPU limit).",
    },
    usableRatio: {
      type: "number",
      exclusiveMinimum: 0,
      maximum: 1,
      description: "Optional explicit usable memory ratio in (0, 1].",
    },
    interconnect: {
      type: "string",
      enum: ["pcie", "nvlink", "rdma"],
      default: "pcie",
    },
    multiGpuEfficiency: {
      type: "number",
      exclusiveMinimum: 0,
      maximum: 1,
    },
    bandwidthGBs: {
      type: "number",
      exclusiveMinimum: 0,
      maximum: 1000000,
    },
    supportsNvfp4: { type: "boolean", default: false },
    name: { type: "string", minLength: 1, maxLength: 120 },
  },
} as const;

export const MCP_TOOLS = [
  {
    name: "estimate_vram",
    description:
      "Estimate LLM GPU memory breakdown (weights, GQA/MLA/SWA KV cache, runtime overhead, optional vision mmproj) for a starter catalog model or custom architecture, with optional hardware fit evaluation and runtime compatibility checks. 100% local, zero network, zero disk writes.",
    inputSchema: {
      type: "object",
      additionalProperties: false,
      properties: {
        model: {
          type: "string",
          enum: MODEL_ENUM,
          description: "Starter catalog model ID (mutually exclusive with customModel).",
        },
        customModel: CUSTOM_MODEL_JSON_SCHEMA,
        quant: { type: "string", enum: QUANT_ENUM },
        contextLength: { type: "integer", minimum: 256, maximum: 10000000, default: 8192 },
        kvQuant: { type: "string", enum: KV_QUANT_ENUM, default: "fp16" },
        batchSize: { type: "integer", minimum: 1, maximum: 64, default: 1 },
        runtime: { type: "string", enum: RUNTIME_ENUM, default: "ollama" },
        includeVision: { type: "boolean", default: false },
        hardware: HARDWARE_JSON_SCHEMA,
      },
    },
  },
  {
    name: "find_fitting_models",
    description:
      "Hardware-first reverse finder: evaluate starter open-weight models against a target GPU, multi-GPU rig, or Apple Silicon unified memory pool, select the highest-quality quantization that fits, and return deterministically sorted recommendations.",
    inputSchema: {
      type: "object",
      additionalProperties: false,
      required: ["hardware"],
      properties: {
        hardware: HARDWARE_JSON_SCHEMA,
        contextLength: { type: "integer", minimum: 256, maximum: 10000000, default: 8192 },
        kvQuant: { type: "string", enum: KV_QUANT_ENUM, default: "fp16" },
        runtime: { type: "string", enum: RUNTIME_ENUM, default: "ollama" },
        useCase: {
          type: "string",
          enum: ["all", "coding", "reasoning", "vision", "edge"],
          default: "all",
        },
        includeVision: { type: "boolean", default: false },
      },
    },
  },
  {
    name: "build_sizing_report",
    description:
      "Generate a SchemaStore-conformant VRAM sizing report (*.vram-report.json, schemaVersion 1.0.0) combining model weights, KV cache math, hardware capacity reserves, fit verdict, and runtime compatibility diagnostics.",
    inputSchema: {
      type: "object",
      additionalProperties: false,
      required: ["hardware"],
      properties: {
        model: {
          type: "string",
          enum: MODEL_ENUM,
          description: "Starter catalog model ID (mutually exclusive with customModel).",
        },
        customModel: CUSTOM_MODEL_JSON_SCHEMA,
        hardware: HARDWARE_JSON_SCHEMA,
        quant: { type: "string", enum: QUANT_ENUM },
        contextLength: { type: "integer", minimum: 256, maximum: 10000000, default: 8192 },
        kvQuant: { type: "string", enum: KV_QUANT_ENUM, default: "fp16" },
        batchSize: { type: "integer", minimum: 1, maximum: 64, default: 1 },
        runtime: { type: "string", enum: RUNTIME_ENUM, default: "ollama" },
        includeVision: { type: "boolean", default: false },
        generatedAt: {
          type: "string",
          description: "Optional ISO 8601 UTC timestamp override for deterministic reports.",
        },
      },
    },
  },
] as const;

const ESTIMATE_ALLOWED_KEYS = new Set([
  "model",
  "customModel",
  "quant",
  "contextLength",
  "kvQuant",
  "batchSize",
  "runtime",
  "includeVision",
  "hardware",
]);

const FINDER_ALLOWED_KEYS = new Set([
  "hardware",
  "contextLength",
  "kvQuant",
  "runtime",
  "useCase",
  "includeVision",
]);

const REPORT_ALLOWED_KEYS = new Set([
  "model",
  "customModel",
  "hardware",
  "quant",
  "contextLength",
  "kvQuant",
  "batchSize",
  "runtime",
  "includeVision",
  "generatedAt",
]);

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

function isPlainObject(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null && !Array.isArray(val);
}

function assertAllowedKeys(
  obj: Record<string, unknown>,
  allowed: ReadonlySet<string>,
  label: string,
): void {
  const unknown = Object.keys(obj).filter((k) => !allowed.has(k));
  if (unknown.length > 0) {
    throw new InvalidParamsError(`${label}: unexpected argument(s): ${unknown.join(", ")}`);
  }
}

function validateHardwareObject(raw: unknown): HardwareInput {
  if (!isPlainObject(raw)) {
    throw new InvalidParamsError("hardware must be an object");
  }
  assertAllowedKeys(raw, HARDWARE_ALLOWED_KEYS, "hardware");
  return raw as unknown as HardwareInput;
}

function validateCustomModelObject(raw: unknown): CustomModelConfig {
  if (!isPlainObject(raw)) {
    throw new InvalidParamsError("customModel must be an object");
  }
  assertAllowedKeys(raw, CUSTOM_MODEL_ALLOWED_KEYS, "customModel");
  return raw as unknown as CustomModelConfig;
}

function makeToolSuccess(
  id: string | number | null,
  payload: unknown,
): JsonRpcResponse {
  const result = {
    content: [
      {
        type: "text",
        text: JSON.stringify(payload),
      },
    ],
    structuredContent: payload,
    isError: false,
  };
  const response: JsonRpcSuccess = {
    jsonrpc: "2.0",
    id,
    result,
  };
  const wireBytes = Buffer.byteLength(`${JSON.stringify(response)}\n`, "utf8");
  if (wireBytes > MAX_MCP_RESPONSE_BYTES) {
    return {
      jsonrpc: "2.0",
      id,
      error: {
        code: -32000,
        message: "Encoded JSON-RPC response exceeds 4 MiB wire budget",
      },
    };
  }
  return response;
}

export interface McpServerInstance {
  getNegotiatedProtocolVersion: () => string | null;
  handleMessage: (raw: unknown) => JsonRpcResponse | null;
  handlePayload: (parsed: unknown) => JsonRpcResponse | JsonRpcResponse[] | null;
}

export function createMcpServer(): McpServerInstance {
  let negotiatedProtocolVersion: string | null = null;

  const handleMessage = (raw: unknown): JsonRpcResponse | null => {
    if (!isPlainObject(raw)) {
      return {
        jsonrpc: "2.0",
        id: null,
        error: { code: -32600, message: "Invalid Request" },
      };
    }

    const req = raw as Partial<JsonRpcRequest>;
    const hasId = Object.prototype.hasOwnProperty.call(req, "id") && req.id !== undefined;
    const id = hasId ? (req.id as string | number | null) : null;

    if (req.jsonrpc !== "2.0" || typeof req.method !== "string") {
      return {
        jsonrpc: "2.0",
        id,
        error: { code: -32600, message: "Invalid JSON-RPC 2.0 request" },
      };
    }

    // Notifications (no id) must not receive a response.
    if (!hasId) {
      return null;
    }

    const params =
      req.params !== undefined && isPlainObject(req.params) ? req.params : {};

    switch (req.method) {
      case "initialize": {
        const requestedVersion =
          typeof params.protocolVersion === "string"
            ? params.protocolVersion
            : DEFAULT_PROTOCOL_VERSION;
        const protocolVersion = SUPPORTED_PROTOCOL_VERSIONS.has(requestedVersion)
          ? requestedVersion
          : DEFAULT_PROTOCOL_VERSION;
        negotiatedProtocolVersion = protocolVersion;
        return {
          jsonrpc: "2.0",
          id,
          result: {
            protocolVersion,
            capabilities: {
              tools: { listChanged: false },
            },
            serverInfo: {
              name: SERVER_NAME,
              version: SERVER_VERSION,
            },
          },
        };
      }

      case "ping": {
        return {
          jsonrpc: "2.0",
          id,
          result: {},
        };
      }

      case "tools/list": {
        return {
          jsonrpc: "2.0",
          id,
          result: {
            tools: MCP_TOOLS,
          },
        };
      }

      case "tools/call": {
        const toolName = params.name;
        if (typeof toolName !== "string" || toolName.trim().length === 0) {
          return {
            jsonrpc: "2.0",
            id,
            error: { code: -32602, message: "Missing required parameter: name" },
          };
        }

        if (params.arguments !== undefined && !isPlainObject(params.arguments)) {
          return {
            jsonrpc: "2.0",
            id,
            error: { code: -32602, message: "Parameter 'arguments' must be an object" },
          };
        }
        const args = (params.arguments as Record<string, unknown> | undefined) ?? {};

        try {
          if (toolName === "estimate_vram") {
            assertAllowedKeys(args, ESTIMATE_ALLOWED_KEYS, toolName);
            const input: EstimateVramInput = {
              ...(args.model !== undefined ? { model: args.model as string } : {}),
              ...(args.customModel !== undefined
                ? { customModel: validateCustomModelObject(args.customModel) }
                : {}),
              ...(args.quant !== undefined ? { quant: args.quant as QuantId } : {}),
              ...(args.contextLength !== undefined
                ? { contextLength: args.contextLength as number }
                : {}),
              ...(args.kvQuant !== undefined ? { kvQuant: args.kvQuant as KvQuantId } : {}),
              ...(args.batchSize !== undefined ? { batchSize: args.batchSize as number } : {}),
              ...(args.runtime !== undefined ? { runtime: args.runtime as RuntimeId } : {}),
              ...(args.includeVision !== undefined
                ? { includeVision: args.includeVision as boolean }
                : {}),
              ...(args.hardware !== undefined
                ? { hardware: validateHardwareObject(args.hardware) }
                : {}),
            };
            const estimate = estimateVram(input);
            return makeToolSuccess(id, estimate);
          }

          if (toolName === "find_fitting_models") {
            assertAllowedKeys(args, FINDER_ALLOWED_KEYS, toolName);
            if (args.hardware === undefined) {
              throw new InvalidParamsError("find_fitting_models requires parameter: hardware");
            }
            const input: FindFittingModelsInput = {
              hardware: validateHardwareObject(args.hardware),
              ...(args.contextLength !== undefined
                ? { contextLength: args.contextLength as number }
                : {}),
              ...(args.kvQuant !== undefined ? { kvQuant: args.kvQuant as KvQuantId } : {}),
              ...(args.runtime !== undefined ? { runtime: args.runtime as RuntimeId } : {}),
              ...(args.useCase !== undefined
                ? { useCase: args.useCase as "all" | ModelUseCase }
                : {}),
              ...(args.includeVision !== undefined
                ? { includeVision: args.includeVision as boolean }
                : {}),
            };
            const result = findFittingModels(input);
            return makeToolSuccess(id, result);
          }

          if (toolName === "build_sizing_report") {
            assertAllowedKeys(args, REPORT_ALLOWED_KEYS, toolName);
            if (args.hardware === undefined) {
              throw new InvalidParamsError("build_sizing_report requires parameter: hardware");
            }
            const report = buildSizingReport({
              hardware: validateHardwareObject(args.hardware),
              ...(args.model !== undefined ? { model: args.model as string } : {}),
              ...(args.customModel !== undefined
                ? { customModel: validateCustomModelObject(args.customModel) }
                : {}),
              ...(args.quant !== undefined ? { quant: args.quant as QuantId } : {}),
              ...(args.contextLength !== undefined
                ? { contextLength: args.contextLength as number }
                : {}),
              ...(args.kvQuant !== undefined ? { kvQuant: args.kvQuant as KvQuantId } : {}),
              ...(args.batchSize !== undefined ? { batchSize: args.batchSize as number } : {}),
              ...(args.runtime !== undefined ? { runtime: args.runtime as RuntimeId } : {}),
              ...(args.includeVision !== undefined
                ? { includeVision: args.includeVision as boolean }
                : {}),
              ...(args.generatedAt !== undefined
                ? { generatedAt: args.generatedAt as string }
                : {}),
            });
            return makeToolSuccess(id, report);
          }

          return {
            jsonrpc: "2.0",
            id,
            error: { code: -32601, message: `Unknown tool: ${toolName}` },
          };
        } catch (err) {
          if (err instanceof InvalidParamsError || err instanceof ValidationError) {
            return {
              jsonrpc: "2.0",
              id,
              error: { code: -32602, message: err.message },
            };
          }
          return {
            jsonrpc: "2.0",
            id,
            error: { code: -32603, message: "Internal error" },
          };
        }
      }

      default: {
        return {
          jsonrpc: "2.0",
          id,
          error: { code: -32601, message: `Method not found: ${req.method}` },
        };
      }
    }
  };

  const handlePayload = (
    parsed: unknown,
  ): JsonRpcResponse | JsonRpcResponse[] | null => {
    if (Array.isArray(parsed)) {
      if (negotiatedProtocolVersion === "2025-06-18") {
        return {
          jsonrpc: "2.0",
          id: null,
          error: {
            code: -32600,
            message:
              "JSON-RPC batching is not supported in MCP protocolVersion 2025-06-18",
          },
        };
      }
      if (parsed.length === 0) {
        return {
          jsonrpc: "2.0",
          id: null,
          error: { code: -32600, message: "Invalid Request: empty batch array" },
        };
      }
      const responses: JsonRpcResponse[] = [];
      for (const item of parsed) {
        const res = handleMessage(item);
        if (res !== null) {
          responses.push(res);
        }
      }
      if (responses.length === 0) {
        return null;
      }
      const batchWireBytes = Buffer.byteLength(`${JSON.stringify(responses)}\n`, "utf8");
      if (batchWireBytes > MAX_MCP_RESPONSE_BYTES) {
        return {
          jsonrpc: "2.0",
          id: null,
          error: {
            code: -32000,
            message: "Encoded JSON-RPC batch response exceeds 4 MiB wire budget",
          },
        };
      }
      return responses;
    }

    return handleMessage(parsed);
  };

  return {
    getNegotiatedProtocolVersion: () => negotiatedProtocolVersion,
    handleMessage,
    handlePayload,
  };
}

const defaultServer = createMcpServer();

export function handleJsonRpcMessage(raw: unknown): JsonRpcResponse | null {
  return defaultServer.handleMessage(raw);
}

export function startStdioServer(): void {
  const server = createMcpServer();
  const rl = createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  });

  rl.on("line", (line) => {
    const trimmed = line.trim();
    if (!trimmed) {
      return;
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      const parseErr: JsonRpcError = {
        jsonrpc: "2.0",
        id: null,
        error: { code: -32700, message: "Parse error" },
      };
      process.stdout.write(`${JSON.stringify(parseErr)}\n`);
      return;
    }

    const response = server.handlePayload(parsed);
    if (response !== null) {
      process.stdout.write(`${JSON.stringify(response)}\n`);
    }
  });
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
  startStdioServer();
}
