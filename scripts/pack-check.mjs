import { execFileSync, execSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const cwd = process.cwd();

// 1. Enforce zero runtime dependencies
const deps = JSON.parse(execSync("npm ls --omit=dev --json", { encoding: "utf8" })).dependencies || {};
if (Object.keys(deps).length !== 0) {
  throw new Error(`Expected 0 runtime dependencies, found: ${Object.keys(deps).join(", ")}`);
}

// 2. Collect all compiled dist/*.js and dist/*.d.ts files currently on disk
function listDistFiles(dir, prefix = "dist") {
  if (!existsSync(dir)) return [];
  const results = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const rel = `${prefix}/${entry.name}`;
    const abs = join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...listDistFiles(abs, rel));
    } else if (entry.isFile() && (entry.name.endsWith(".js") || entry.name.endsWith(".d.ts"))) {
      results.push(rel);
    }
  }
  return results.sort();
}

const diskDistFiles = listDistFiles(join(cwd, "dist"));

const tmpDir = mkdtempSync(join(tmpdir(), "llm-vram-calc-packcheck-"));
try {
  // 3. Pack the ACTUAL tarball without rebuilding (--ignore-scripts skips prepack)
  const packOut = execFileSync(
    "npm",
    ["pack", "--ignore-scripts", "--json", "--pack-destination", tmpDir],
    { encoding: "utf8" },
  );
  const [pkg] = JSON.parse(packOut);
  const paths = pkg.files.map((f) => f.path).sort();
  const pathSet = new Set(paths);

  // 4. Verify required entries, full dist/*.js + dist/*.d.ts coverage, and strict allowlist
  const required = [
    "LICENSE",
    "README.md",
    "PRIVACY.md",
    "SECURITY.md",
    "package.json",
    "bin/llm-vram-calc.js",
    "bin/llm-vram-calc-mcp.js",
    "dist/index.js",
    "dist/index.d.ts",
    "dist/mcp.js",
    "dist/mcp.d.ts",
    "dist/cli.js",
    "schemas/vram-sizing-report.schema.json",
    "examples/sample.vram-report.json",
  ];
  const missingRequired = required.filter((p) => !pathSet.has(p));
  if (missingRequired.length > 0) {
    throw new Error(
      `Missing required files in tarball (run npm run build first): ${missingRequired.join(", ")}`,
    );
  }

  // Every compiled dist/*.js and dist/*.d.ts on disk must be present in the actual tarball
  const missingFromArchive = diskDistFiles.filter((p) => !pathSet.has(p));
  if (missingFromArchive.length > 0) {
    throw new Error(
      `Built dist files omitted from tarball (check .npmignore): ${missingFromArchive.join(", ")}`,
    );
  }

  // Every packed dist/*.js must have a matching dist/*.d.ts declaration inside the tarball
  const packedJs = paths.filter((p) => p.startsWith("dist/") && p.endsWith(".js"));
  const missingDts = packedJs
    .map((p) => p.slice(0, -3) + ".d.ts")
    .filter((dts) => !pathSet.has(dts));
  if (missingDts.length > 0) {
    throw new Error(`Missing TypeScript declarations in tarball: ${missingDts.join(", ")}`);
  }

  const allowed = (p) =>
    p === "LICENSE" ||
    p === "README.md" ||
    p === "PRIVACY.md" ||
    p === "SECURITY.md" ||
    p === "package.json" ||
    p === "bin/llm-vram-calc.js" ||
    p === "bin/llm-vram-calc-mcp.js" ||
    p === "schemas/vram-sizing-report.schema.json" ||
    p === "examples/sample.vram-report.json" ||
    (p.startsWith("dist/") && (p.endsWith(".js") || p.endsWith(".d.ts")));
  const bad = paths.filter((p) => !allowed(p));
  if (bad.length > 0) {
    throw new Error(`Unexpected files in tarball: ${bad.join(", ")}`);
  }

  if (pkg.size > 65536) {
    throw new Error(`Tarball exceeds 64 KiB budget: ${pkg.size}`);
  }

  // 5. Extract the ACTUAL packed tarball into an isolated consumer directory and verify:
  //    (a) ESM imports of both "llm-vram-calc" and "llm-vram-calc/mcp" succeed cleanly
  //    (b) Strict TypeScript consumer typecheck passes against the extracted declarations
  const consumerDir = join(tmpDir, "consumer");
  const pkgInstallDir = join(consumerDir, "node_modules", "llm-vram-calc");
  mkdirSync(pkgInstallDir, { recursive: true });
  writeFileSync(
    join(consumerDir, "package.json"),
    JSON.stringify({ name: "pack-check-consumer", private: true, type: "module" }),
    "utf8",
  );

  const tarballPath = join(tmpDir, pkg.filename);
  execFileSync("tar", ["-xzf", tarballPath, "--strip-components=1", "-C", pkgInstallDir]);

  execFileSync(
    process.execPath,
    [
      "--input-type=module",
      "-e",
      'const api = await import("llm-vram-calc"); const mcp = await import("llm-vram-calc/mcp"); const est = api.estimateVram({ model: "qwen-3-32b", hardware: { vramGiB: 24 } }); if (api.STARTER_MODELS.length !== 12 || mcp.MCP_TOOLS.length !== 3 || !est.hardwareFit) { throw new Error("Packed module smoke failed"); }',
    ],
    { cwd: consumerDir, stdio: "inherit" },
  );

  const tscBin = resolve(cwd, "node_modules", ".bin", "tsc");
  if (existsSync(tscBin)) {
    const checkMts = join(consumerDir, "check.mts");
    writeFileSync(
      checkMts,
      [
        'import { estimateVram, findFittingModels, buildSizingReport, validateSizingReport, type VramSizingReport } from "llm-vram-calc";',
        'import { createMcpServer, MCP_TOOLS } from "llm-vram-calc/mcp";',
        'const r: VramSizingReport = buildSizingReport({ model: "qwen-3-32b", hardware: { vramGiB: 24 } });',
        'const v = validateSizingReport(r);',
        'const f = findFittingModels({ hardware: { vramGiB: 24 } });',
        'const e = estimateVram({ model: "qwen-3-32b" });',
        'const s = createMcpServer();',
        'void [v, f, e, s, MCP_TOOLS];',
      ].join("\n"),
      "utf8",
    );
    execFileSync(
      tscBin,
      [
        "--ignoreConfig",
        "--module",
        "nodenext",
        "--moduleResolution",
        "nodenext",
        "--target",
        "es2022",
        "--noEmit",
        "--strict",
        checkMts,
      ],
      { cwd: consumerDir, stdio: "inherit" },
    );
  }

  console.log(
    JSON.stringify({
      name: pkg.name,
      version: pkg.version,
      size: pkg.size,
      unpackedSize: pkg.unpackedSize,
      entryCount: pkg.entryCount,
      runtimeDeps: 0,
      tarballVerified: true,
    }),
  );
} finally {
  rmSync(tmpDir, { recursive: true, force: true });
}
