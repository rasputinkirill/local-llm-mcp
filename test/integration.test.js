import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "child_process";
import path from "path";
import { fileURLToPath } from "url";
import { startMockLlamaServer } from "./helpers/mockLlamaServer.js";
import fs from "node:fs/promises";
import os from "node:os";

// Runs the actual `node index.js` entry point as a subprocess and talks MCP
// JSON-RPC over its stdio, the same way Claude Code does. Unlike server.test.js
// (which calls class methods directly), this exercises the real tool-schema
// registration and request-routing switch in setupToolHandlers().

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const INDEX_PATH = path.join(__dirname, "..", "index.js");

let mock;
let proc;
let buffer = "";
let nextId = 1;
let statsDir;

function send(method, params) {
  const id = nextId++;
  proc.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
  return id;
}

function waitForResponse(id, timeoutMs = 5000) {
  return new Promise((resolve, reject) => {
    const start = Date.now();
    const iv = setInterval(() => {
      for (const line of buffer.split("\n")) {
        if (!line.trim()) continue;
        let parsed;
        try {
          parsed = JSON.parse(line);
        } catch {
          continue;
        }
        if (parsed.id === id) {
          clearInterval(iv);
          resolve(parsed);
          return;
        }
      }
      if (Date.now() - start > timeoutMs) {
        clearInterval(iv);
        reject(new Error(`timeout waiting for response id ${id}`));
      }
    }, 20);
  });
}

let initializeResponse;

before(async () => {
  mock = await startMockLlamaServer();
  statsDir = await fs.mkdtemp(path.join(os.tmpdir(), "local-llm-stats-test-"));
  await fs.copyFile(path.join(__dirname, "fixtures", "journal.cjs"), path.join(statsDir, "journal.cjs"));
  proc = spawn("node", [INDEX_PATH], {
    stdio: ["pipe", "pipe", "pipe"],
    env: { ...process.env, LOCAL_LLM_BASE_URL: mock.url, CODEX_AGENT_STATS_DIR: statsDir },
  });
  proc.stdout.on("data", (d) => (buffer += d.toString()));

  send("initialize", {
    protocolVersion: "2024-11-05",
    capabilities: {},
    clientInfo: { name: "test", version: "0.0.1" },
  });
  initializeResponse = await waitForResponse(1);
  proc.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");
});

after(async () => {
  proc.kill();
  await mock.close();
  await fs.rm(statsDir, { recursive: true, force: true });
});

test("initialize response includes server instructions steering the calling agent toward the file-aware tools", () => {
  const { instructions } = initializeResponse.result;
  assert.equal(typeof instructions, "string");
  assert.match(instructions, /local_llm_review_file/);
  assert.match(instructions, /no internet access/);
});

test("tools/list exposes all 17 local_llm_* tools", async () => {
  const id = send("tools/list", {});
  const response = await waitForResponse(id);
  const names = response.result.tools.map((t) => t.name);
  assert.equal(names.length, 17);
  assert.ok(names.every((n) => n.startsWith("local_llm_")));
  assert.ok(names.includes("local_llm_digest_file"));
  assert.ok(names.includes("local_llm_review_diff"));
  assert.ok(names.includes("local_llm_server_info"));
  assert.ok(names.includes("local_llm_session_stats"));
  assert.ok(names.includes("local_llm_tokenize"));
  assert.ok(names.includes("local_llm_semantic_similarity"));
});

test("tools/call routes local_llm_generate_code through to the local LLM backend", async () => {
  const id = send("tools/call", {
    name: "local_llm_generate_code",
    arguments: { prompt: "reverse a string", language: "python" },
  });
  const response = await waitForResponse(id);
  assert.match(response.result.content[0].text, /reverse a string/);
  const captured = JSON.parse((await fs.readFile(path.join(statsDir, "captured.jsonl"), "utf8")).trim());
  assert.equal(captured.options.tool, "local_llm_generate_code");
  assert.equal(captured.result.status, "success");
  assert.equal(captured.result.model, "mock-org/mock-model-7b");
  assert.equal(captured.result.inputTokens, 10);
  assert.equal(captured.result.outputTokens, 20);
  assert.doesNotMatch(JSON.stringify(captured), /reverse a string/);
});

test("records failed file-aware calls without logging file contents", async () => {
  const id = send("tools/call", { name: "local_llm_review_file", arguments: { file_path: path.join(statsDir, "missing.py") } });
  await waitForResponse(id);
  const lines = (await fs.readFile(path.join(statsDir, "captured.jsonl"), "utf8")).trim().split("\n");
  const captured = JSON.parse(lines.at(-1));
  assert.equal(captured.options.tool, "local_llm_review_file");
  assert.equal(captured.result.status, "error");
  assert.equal(captured.result.inputTokens, null);
  assert.doesNotMatch(JSON.stringify(captured), /missing\.py/);
});

test("tools/call returns a friendly error payload for an unknown tool instead of crashing", async () => {
  const id = send("tools/call", { name: "not_a_real_tool", arguments: {} });
  const response = await waitForResponse(id);
  assert.match(response.result.content[0].text, /Unknown tool/);
});

test("tools/call on local_llm_server_info reports the mock model", async () => {
  const id = send("tools/call", { name: "local_llm_server_info", arguments: {} });
  const response = await waitForResponse(id);
  const info = JSON.parse(response.result.content[0].text);
  assert.equal(info.model_id, "mock-org/mock-model-7b");
});

test("tools/call on local_llm_session_stats reflects the earlier generate_code call", async () => {
  const id = send("tools/call", { name: "local_llm_session_stats", arguments: {} });
  const response = await waitForResponse(id);
  const stats = JSON.parse(response.result.content[0].text);
  assert.equal(stats.calls, 1);
  assert.equal(stats.promptTokens, 10);
  assert.equal(stats.completionTokens, 20);
  assert.equal(stats.totalTokens, 30);
  assert.deepEqual(stats.perTool.generate_code, { calls: 1, promptTokens: 10, completionTokens: 20, totalTokens: 30 });
});

test("records missing usage as null and preserves an explicitly linked retry", async () => {
  mock.state.usage = undefined;
  const related = "12345678-1234-4123-8123-123456789abc";
  const id = send("tools/call", { name: "local_llm_general_task", arguments: { task: "retry" }, _meta: { related_delegation_id: related } });
  const response = await waitForResponse(id);
  assert.ok(response.result);
  const lines = (await fs.readFile(path.join(statsDir, "captured.jsonl"), "utf8")).trim().split("\n");
  const captured = JSON.parse(lines.at(-1));
  assert.equal(captured.options.relatedDelegationId, related);
  assert.equal(captured.result.inputTokens, null);
  assert.equal(captured.result.outputTokens, null);
  mock.state.usage = { prompt_tokens: 10, completion_tokens: 20, total_tokens: 30 };
});

test("keeps telemetry for simultaneous tool calls separate", async () => {
  const first = send("tools/call", { name: "local_llm_general_task", arguments: { task: "first" } });
  const second = send("tools/call", { name: "local_llm_generate_code", arguments: { prompt: "second", language: "python" } });
  await Promise.all([waitForResponse(first), waitForResponse(second)]);
  const lines = (await fs.readFile(path.join(statsDir, "captured.jsonl"), "utf8")).trim().split("\n").map(JSON.parse);
  assert.deepEqual(new Set(lines.slice(-2).map(item => item.options.tool)), new Set(["local_llm_general_task", "local_llm_generate_code"]));
  assert.ok(lines.slice(-2).every(item => item.result.inputTokens === 10 && item.result.status === "success"));
});
