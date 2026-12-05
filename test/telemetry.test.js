import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import axios from "axios";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";

test("timeout is recorded without changing the MCP error response", async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "local-telemetry-test-"));
  const root = path.dirname(fileURLToPath(import.meta.url));
  await fs.copyFile(path.join(root, "fixtures", "journal.cjs"), path.join(dir, "journal.cjs"));
  process.env.CODEX_AGENT_STATS_DIR = dir;
  const { LocalLlmServer } = await import("../index.js");
  const server = new LocalLlmServer();
  const client = new Client({ name: "test", version: "1" });
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  const originalPost = axios.post;
  axios.post = async () => { const error = new Error("timeout"); error.code = "ECONNABORTED"; throw error; };
  try {
    await Promise.all([server.server.connect(serverTransport), client.connect(clientTransport)]);
    const response = await client.callTool({ name: "local_llm_general_task", arguments: { task: "private", model: "mock-model" } });
    assert.match(response.content[0].text, /timeout/);
    const captured = JSON.parse((await fs.readFile(path.join(dir, "captured.jsonl"), "utf8")).trim());
    assert.equal(captured.result.status, "timeout");
    assert.equal(captured.result.model, "mock-model");
    assert.doesNotMatch(JSON.stringify(captured), /private/);
  } finally {
    axios.post = originalPost;
    await client.close();
    await server.server.close();
    await fs.rm(dir, { recursive: true, force: true });
  }
});

test("records distinct chat and preflight outcomes under their returned IDs", async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "local-telemetry-outcomes-"));
  await fs.copyFile(path.join(path.dirname(fileURLToPath(import.meta.url)), "fixtures", "journal.cjs"), path.join(dir, "journal.cjs"));
  const previousDirectory = process.env.CODEX_AGENT_STATS_DIR;
  process.env.CODEX_AGENT_STATS_DIR = dir;
  process.env.LOCAL_LLM_INPUT_TOKEN_BUDGET = "5500";
  const { LocalLlmServer } = await import("../index.js?outcomes");
  const server = new LocalLlmServer();
  const client = new Client({ name: "test", version: "1" });
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  const originalPost = axios.post;
  const originalRead = fs.readFile;
  let backendCalls = 0;
  let scenario = "stop";
  axios.post = async () => {
    backendCalls++;
    if (["overflow", "400"].includes(scenario)) {
      const error = new Error("HTTP 400");
      error.response = { status: 400, data: { error: { message: scenario === "overflow" ? "Prompt exceeds the context window" : "Invalid sampling parameter" } } };
      throw error;
    }
    return { data: {
      choices: [{ finish_reason: scenario, message: { content: "private answer" } }],
      usage: { prompt_tokens: 42, completion_tokens: 7, completion_tokens_details: { reasoning_tokens: 0 } },
    } };
  };
  fs.readFile = async (file, ...args) => {
    if (file === "blocked.log") throw Object.assign(new Error("private file error"), { code: "EPERM" });
    return originalRead(file, ...args);
  };
  try {
    await Promise.all([server.server.connect(serverTransport), client.connect(clientTransport)]);
    const call = (task, extra = {}) => client.callTool({
      name: "local_llm_general_task",
      arguments: { task, model: "qwen4-35b-a3b", task_type: "log_analysis", ...extra },
    });
    const good = await call("private prompt");
    const budget = await call("x".repeat(20000));
    scenario = "overflow";
    const overflow = await call("private prompt");
    scenario = "length";
    const length = await call("private prompt");
    scenario = "400";
    const invalid = await call("private prompt");
    const eperm = await client.callTool({
      name: "local_llm_analyze_files", arguments: { file_paths: ["blocked.log"], task: "private prompt", model: "qwen4-35b-a3b" },
    });
    const rows = (await fs.readFile(path.join(dir, "captured.jsonl"), "utf8")).trim().split("\n").map(line => JSON.parse(line));
    assert.equal(backendCalls, 4);
    assert.deepEqual(rows.map(row => row.id), [good, budget, overflow, length, invalid, eperm].map(item => item.structuredContent.delegation_id));
    assert.equal(new Set(rows.map(row => row.id)).size, 6);
    assert.deepEqual(rows.map(row => row.result.technicalOutcome), [
      "success", "mcp_input_budget", "backend_context", "generation_truncated", "technical_error", "file_access",
    ]);
    assert.equal(rows[0].options.taskType, "log_analysis");
    assert.equal(rows[0].result.reasoningTokens, 0);
    assert.equal(rows[0].result.tokenSource, "api_usage");
    assert.equal(rows[1].result.inputTokenBudget, 5500);
    assert.ok(rows[1].result.estimatedInputTokens > 5500);
    assert.equal(rows[1].result.inputTokens, null);
    assert.match(budget.content[0].text, /LOCAL_CONTEXT_TOO_LARGE/);
    assert.equal(rows[3].result.truncationReason, "unknown");
    assert.equal(rows[4].result.errorCode, "HTTP_400");
    assert.equal(rows[5].result.errorCode, "EPERM");
    assert.equal(rows[5].result.model, "qwen4-35b-a3b");
    assert.doesNotMatch(JSON.stringify(rows), /private|blocked\.log/);
  } finally {
    fs.readFile = originalRead;
    axios.post = originalPost;
    if (previousDirectory === undefined) delete process.env.CODEX_AGENT_STATS_DIR;
    else process.env.CODEX_AGENT_STATS_DIR = previousDirectory;
    await client.close();
    await server.server.close();
    await fs.rm(dir, { recursive: true, force: true });
  }
});
