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
