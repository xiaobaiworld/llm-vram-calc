#!/usr/bin/env node
import { runCli } from "../dist/cli.js";

process.stdout.on("error", (err) => {
  if (err && typeof err === "object" && "code" in err && err.code === "EPIPE") {
    process.exit(0);
  }
  throw err;
});

const exitCode = runCli(process.argv.slice(2));
if (typeof exitCode === "number" && exitCode !== 0) {
  process.exitCode = exitCode;
}
