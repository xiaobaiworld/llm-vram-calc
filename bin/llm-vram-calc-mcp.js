#!/usr/bin/env node
import { startStdioServer } from "../dist/mcp.js";

process.stdout.on("error", (err) => {
  if (err && typeof err === "object" && "code" in err && err.code === "EPIPE") {
    process.exit(0);
  }
  throw err;
});

startStdioServer();
