#!/usr/bin/env node

import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
} from "@modelcontextprotocol/sdk/types.js";
import axios from "axios";
import fs from "fs/promises";
import { realpathSync } from "fs";
import { pathToFileURL } from "url";
import { createRequire } from "module";
import { AsyncLocalStorage } from "async_hooks";
import os from "os";
import path from "path";
import { execFile } from "child_process";
import { promisify, stripVTControlCharacters } from "util";
import { buildMessages, resolveFamily, TOOL_MODEL_PREFERENCES, TOOL_REASONING_OVERRIDES } from "./prompts.js";
import packageJson from "./package.json" with { type: "json" };

const require = createRequire(import.meta.url);
let delegationStats;
try {
  delegationStats = require(path.join(process.env.CODEX_AGENT_STATS_DIR || path.join(os.homedir(), ".codex", "agent-stats"), "journal.cjs"));
} catch {
  delegationStats = null;
}
const MODEL_TOOLS = new Set([
  "local_llm_generate_code", "local_llm_explain_code", "local_llm_review_code",
  "local_llm_refactor_code", "local_llm_fix_code", "local_llm_write_tests",
  "local_llm_general_task", "local_llm_review_file", "local_llm_explain_file",
  "local_llm_analyze_files", "local_llm_generate_code_with_context", "local_llm_review_diff", "local_llm_digest_file",
  "local_llm_semantic_similarity", "local_llm_tokenize",
]);
const TASK_TYPES = {
  local_llm_generate_code: "generation",
  local_llm_generate_code_with_context: "generation",
  local_llm_review_code: "review",
  local_llm_review_file: "review",
  local_llm_explain_code: "analysis",
  local_llm_explain_file: "analysis",
  local_llm_analyze_files: "analysis",
  local_llm_review_diff: "review",
  local_llm_digest_file: "log_analysis",
  local_llm_refactor_code: "coding",
  local_llm_fix_code: "coding",
  local_llm_write_tests: "coding",
  local_llm_semantic_similarity: "embedding",
  local_llm_tokenize: "tokenization",
};
const TASK_TYPE_OVERRIDES = ["review", "defect_search", "cross_file_analysis", "coding", "refactor", "test", "log_analysis", "analysis", "generation"];

function beginDelegationStats(name, meta, taskType) {
  const project = meta?.project_dir;
  try {
    return MODEL_TOOLS.has(name) && delegationStats
      ? delegationStats.createTracker({ executor: "local_llm", tool: name,
          relatedDelegationId: meta?.related_delegation_id, project: typeof project === "string" && path.isAbsolute(project) ? project : null,
          taskType: TASK_TYPE_OVERRIDES.includes(taskType) ? taskType : TASK_TYPES[name] ?? null })
      : null;
  } catch {
    return null;
  }
}
function classifyDelegationError(error) {
  try {
    return delegationStats?.classifyStatus(error) || "error";
  } catch {
    return "error";
  }
}

const execFileAsync = promisify(execFile);

const LOCAL_LLM_BASE_URL = process.env.LOCAL_LLM_BASE_URL || "http://localhost:8080";
// Defensive ceiling on generated tokens per call. With a reasoning model and no cap, a
// single tool call can spend an unbounded number of hidden <think> tokens before ever
// producing a visible answer -- this bounds worst-case latency without being tight enough
// to routinely truncate legitimate output. Override via LOCAL_LLM_MAX_TOKENS if needed.
const MAX_TOKENS = Number(process.env.LOCAL_LLM_MAX_TOKENS) || 16384;
const REASONING_EFFORT = process.env.LOCAL_LLM_REASONING_EFFORT?.trim();
const INPUT_TOKEN_BUDGET =
  Number(process.env.LOCAL_LLM_INPUT_TOKEN_BUDGET) || 5500;
const CHARS_PER_TOKEN_ESTIMATE = 3;
const MODEL_CACHE_TTL_MS = 30_000;
const DIGEST_CHAR_BUDGET = 100_000;
const DIGEST_HEAD_SHARE = 0.2;
const GIT_TIMEOUT_MS = 30_000;
const GIT_MAX_BUFFER = 50 * 1024 * 1024;
// What review_diff accepts as a ref (branch, tag, HEAD~2, origin/main, a SHA). It can never
// start with "-", so it can't be read as an option: `git diff --output=<file>` writes files.
const SAFE_GIT_REF = /^[A-Za-z0-9_./@{}~^][A-Za-z0-9_./@{}~^-]*$/;
// Always passed to git for review_diff, so a repository's own config can't make it run
// programs: fsmonitor hooks are switched off, external diff drivers and textconv filters are
// skipped by the diff flags.
const GIT_SAFE_CONFIG = ["-c", "core.fsmonitor=false"];
const GIT_DIFF_FLAGS = ["--no-color", "--no-ext-diff", "--no-textconv"];
const GLOB_METACHARACTERS = /[*?[{]/;
const MAX_GLOB_MATCHES = 50;
const CODEGRAPH_CONTEXT_CHAR_LIMIT = 4000;
const CODEGRAPH_TIMEOUT_MS = 5000;

const SERVER_INSTRUCTIONS = `Offloads code-shaped work (generation, review, refactoring, explanation, test-writing) to a local LLM, saving your own context budget.

For anything already on disk, prefer the file-aware tools (local_llm_review_file, local_llm_explain_file, local_llm_analyze_files, local_llm_generate_code_with_context) over reading the file yourself and pasting it into the string-based tools -- the file-aware tools read server-side, at roughly 50 tokens of your context versus thousands for a full read. local_llm_analyze_files also works well for cross-file consistency checks (e.g. "do these docs agree with each other"), not just dependency/relationship analysis.

This server has no internet access and no knowledge of anything outside the files you point it at. Don't use it for questions needing current external knowledge (library APIs, changelogs, GitHub issues, current docs) -- it will confabulate specifics rather than refuse. Verify its output before trusting it, the same way you would a fast but occasionally-wrong reviewer.`;

const MODEL_ARG_SCHEMA = {
  type: "string",
  description:
    "Optional model override. If omitted, the model currently loaded by the local LLM server is auto-detected.",
};

function cosineSimilarity(a, b) {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

// Prefixes each line with its 1-based line number and a tab, matching the format the
// orchestrating agent's own Read tool returns. Without this, the local model has no way to
// know real line numbers and will confabulate them when a review/analysis response cites a
// location -- used only for review_file/explain_file/analyze_files, not
// generate_code_with_context, since generation output shouldn't risk copying the numbering.
function numberLines(content) {
  return content
    .split("\n")
    .map((line, i) => `${i + 1}\t${line}`)
    .join("\n");
}

function digestContent(raw) {
  const content = stripVTControlCharacters(raw);
  const lines = content.split("\n");
  const numbered = (from, to) => lines.slice(from, to).map((line, i) => `${from + i + 1}\t${line}`);
  if (content.length <= DIGEST_CHAR_BUDGET) {
    const text = numbered(0, lines.length).join("\n");
    if (text.length <= DIGEST_CHAR_BUDGET) {
      return { text, totalLines: lines.length, omitted: null };
    }
  }

  // Counts each line as sent: its line-number prefix, the line and its newline.
  const take = (budget, indices) => {
    let used = 0;
    let count = 0;
    for (const index of indices) {
      used += String(index + 1).length + 1 + lines[index].length + 1;
      if (used > budget) break;
      count += 1;
    }
    return count;
  };
  const headCount = take(DIGEST_CHAR_BUDGET * DIGEST_HEAD_SHARE, lines.keys());
  const tailIndices = Array.from({ length: lines.length - headCount }, (_, i) => lines.length - 1 - i);
  const tailCount = take(DIGEST_CHAR_BUDGET * (1 - DIGEST_HEAD_SHARE), tailIndices);
  const omitted = { from: headCount + 1, to: lines.length - tailCount };
  const marker = `[... lines ${omitted.from}-${omitted.to} omitted (${omitted.to - omitted.from + 1} lines) ...]`;
  return {
    text: [...numbered(0, headCount), marker, ...numbered(lines.length - tailCount, lines.length)].join("\n"),
    totalLines: lines.length,
    omitted,
  };
}

function annotateDiff(diff) {
  let newLine = null;
  return diff
    .split("\n")
    .map((line) => {
      const hunk = /^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(line);
      if (hunk) {
        newLine = Number(hunk[1]);
        return line;
      }
      if (newLine === null || line.startsWith("diff --git ")) {
        newLine = null;
        return line;
      }
      if (line.startsWith("-")) return `${"".padStart(6)} ${line}`;
      if (line.startsWith("+") || line.startsWith(" ")) return `${String(newLine++).padStart(6)} ${line}`;
      return line; // "\ No newline at end of file" and the like
    })
    .join("\n");
}

// Expands any glob patterns (entries containing *, ?, [, or {) into absolute file paths;
// plain literal paths pass through unchanged. Relative patterns resolve against
// process.cwd(). Throws if the total expansion exceeds MAX_GLOB_MATCHES, so a broad
// pattern like "**/*.js" can't silently balloon a request into hundreds of files.
async function expandFilePaths(patterns) {
  const expanded = [];
  for (const pattern of patterns) {
    if (!GLOB_METACHARACTERS.test(pattern)) {
      expanded.push(pattern);
      continue;
    }
    for await (const match of fs.glob(pattern)) {
      expanded.push(path.resolve(match));
    }
  }

  if (expanded.length > MAX_GLOB_MATCHES) {
    throw new Error(
      `Glob pattern(s) matched ${expanded.length} files, which exceeds the limit of ${MAX_GLOB_MATCHES}. Narrow your pattern(s).`
    );
  }

  return expanded;
}

// Best-effort CodeGraph enrichment: if the target project has a .codegraph/ index, runs
// `codegraph explore <query>` and folds its output (call paths, blast radius) into the
// prompt sent to the local model. Returns null on any failure -- no .codegraph/ directory,
// the `codegraph` binary missing from PATH, a timeout, or a non-zero exit -- since this is
// strictly additive and must never block a tool response or require CodeGraph to be
// installed. The binary name is overridable via CODEGRAPH_BIN for testing.
async function getCodeGraphContext(query, cwd = process.cwd()) {
  try {
    await fs.access(path.join(cwd, ".codegraph"));
  } catch {
    return null;
  }

  try {
    const bin = process.env.CODEGRAPH_BIN || "codegraph";
    const { stdout } = await execFileAsync(bin, ["explore", query], {
      cwd,
      timeout: CODEGRAPH_TIMEOUT_MS,
    });
    return stdout.slice(0, CODEGRAPH_CONTEXT_CHAR_LIMIT);
  } catch {
    return null;
  }
}

class LocalLlmServer {
  constructor() {
    this.server = new Server(
      {
        name: "local-llm-mcp",
        version: packageJson.version,
      },
      {
        capabilities: {
          tools: {},
        },
        instructions: SERVER_INSTRUCTIONS,
      }
    );

    this.modelsCache = null;
    this.modelsCacheAt = 0;
    this.tokenStats = { calls: 0, promptTokens: 0, completionTokens: 0, totalTokens: 0, perTool: {} };
    this.delegationContext = new AsyncLocalStorage();

    this.setupToolHandlers();

    this.server.onerror = (error) => console.error("[MCP Error]", error);
  }

  setupToolHandlers() {
    this.server.setRequestHandler(ListToolsRequestSchema, async () => ({
      tools: [
        {
          name: "local_llm_generate_code",
          description: "Generate code using your local LLM server. Use this for writing new functions, classes, or code snippets. Provide detailed requirements and context. If you have reference files to base the generated code on, use local_llm_generate_code_with_context instead so they're read server-side.",
          inputSchema: {
            type: "object",
            properties: {
              prompt: {
                type: "string",
                description: "Detailed description of the code to generate, including requirements, language, and context",
              },
              language: {
                type: "string",
                description: "Programming language (e.g., javascript, python, rust)",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["prompt", "language"],
          },
        },
        {
          name: "local_llm_explain_code",
          description: "Explain how code works using your local LLM server. Use this to understand complex code sections, algorithms, or patterns already in the conversation. If the code is in a file instead, use local_llm_explain_file so it's read server-side.",
          inputSchema: {
            type: "object",
            properties: {
              code: {
                type: "string",
                description: "The code to explain",
              },
              context: {
                type: "string",
                description: "Additional context about what you want to understand",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["code"],
          },
        },
        {
          name: "local_llm_review_code",
          description: "Review code for issues, bugs, or improvements using your local LLM server. Use this for code already in the conversation. If the code is in a file instead, use local_llm_review_file so it's read server-side.",
          inputSchema: {
            type: "object",
            properties: {
              code: {
                type: "string",
                description: "The code to review",
              },
              focus: {
                type: "string",
                description: "What to focus on (e.g., 'performance', 'security', 'best practices', 'bugs')",
                default: "general code quality",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["code"],
          },
        },
        {
          name: "local_llm_refactor_code",
          description: "Refactor code to improve quality, readability, or structure using your local LLM server.",
          inputSchema: {
            type: "object",
            properties: {
              code: {
                type: "string",
                description: "The code to refactor",
              },
              goal: {
                type: "string",
                description: "Refactoring goal (e.g., 'improve readability', 'reduce complexity', 'modernize syntax')",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["code", "goal"],
          },
        },
        {
          name: "local_llm_fix_code",
          description: "Fix bugs or errors in code using your local LLM server. Provide the broken code and error details.",
          inputSchema: {
            type: "object",
            properties: {
              code: {
                type: "string",
                description: "The code with issues",
              },
              error: {
                type: "string",
                description: "Error message or description of the problem",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["code", "error"],
          },
        },
        {
          name: "local_llm_write_tests",
          description: "Generate unit tests for code using your local LLM server.",
          inputSchema: {
            type: "object",
            properties: {
              code: {
                type: "string",
                description: "The code to write tests for",
              },
              framework: {
                type: "string",
                description: "Testing framework to use (e.g., 'jest', 'pytest', 'mocha')",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["code", "framework"],
          },
        },
        {
          name: "local_llm_general_task",
          description: "Execute any general coding task grounded in code/text you provide, using your local LLM server. Use this for tasks that don't fit other categories. This server has no internet access -- don't use it for questions needing current external knowledge (library APIs, docs, GitHub issues), since it will confabulate rather than refuse.",
          inputSchema: {
            type: "object",
            properties: {
              task: {
                type: "string",
                description: "Detailed description of the task to perform",
              },
              context: {
                type: "string",
                description: "Any relevant context, code, or background information",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["task"],
          },
        },
        {
          name: "local_llm_review_file",
          description: "Review a file by path using your local LLM server. Prefer this over reading the file yourself and passing it to local_llm_review_code -- the MCP server reads the file directly, at a fraction of the token cost of a full read. Findings cite real line numbers (the file is sent to the model pre-numbered), so file:line locations in the response can be trusted without re-deriving them yourself -- though the findings themselves still warrant the usual verification.",
          inputSchema: {
            type: "object",
            properties: {
              file_path: {
                type: "string",
                description: "Absolute path to the file to review",
              },
              focus: {
                type: "string",
                description: "What to focus on (e.g., 'performance', 'security', 'best practices', 'bugs')",
                default: "general code quality",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["file_path"],
          },
        },
        {
          name: "local_llm_explain_file",
          description: "Explain a file by path using your local LLM server. Prefer this over reading the file yourself and passing it to local_llm_explain_code -- the MCP server reads the file directly, at a fraction of the token cost of a full read. The file is sent to the model pre-numbered, so it can reference real line numbers in its explanation.",
          inputSchema: {
            type: "object",
            properties: {
              file_path: {
                type: "string",
                description: "Absolute path to the file to explain",
              },
              context: {
                type: "string",
                description: "Additional context about what you want to understand",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["file_path"],
          },
        },
        {
          name: "local_llm_digest_file",
          description: "Digest a long log or command output file (test run, build, CI log, stack traces) with your local LLM server: it reports the outcome, each distinct error or failure with its line numbers and exact message, and the likely cause, instead of you reading thousands of lines. Redirect a command's output to a file first (e.g. `npm test > /tmp/test.log 2>&1`). Very long files are cut to their start and end, where failures and summaries usually are.",
          inputSchema: {
            type: "object",
            properties: {
              file_path: {
                type: "string",
                description: "Absolute path to the log or output file",
              },
              question: {
                type: "string",
                description: "What to look for, if more specific than errors and failures (e.g. \"why did the integration tests time out?\")",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["file_path"],
          },
        },
        {
          name: "local_llm_review_diff",
          description: "Review git changes with your local LLM server. The server runs `git diff` itself (read-only) and reviews the result, so the diff never enters your context. Use it for changes you didn't write or no longer have in view: a branch against main, a checked-out PR, or a long session's uncommitted work before committing. Findings cite file:line in the new version. Untracked files aren't included.",
          inputSchema: {
            type: "object",
            properties: {
              repo_path: {
                type: "string",
                description: "Absolute path to the git repository (or any directory inside it)",
              },
              base: {
                type: "string",
                description: "Review what the current branch adds since it left this ref, like a pull request (git diff <base>...HEAD), e.g. \"main\" or \"origin/main\". Omit to review uncommitted changes (staged and unstaged) instead.",
              },
              staged: {
                type: "boolean",
                description: "Review only staged changes (git diff --cached). Can't be combined with base.",
                default: false,
              },
              paths: {
                type: "array",
                items: { type: "string" },
                description: "Limit the review to these files or directories (relative to the repository)",
              },
              focus: {
                type: "string",
                description: "What to focus on (e.g., \"security\", \"error handling\"); defaults to bugs, regressions and risky changes",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["repo_path"],
          },
        },
        {
          name: "local_llm_analyze_files",
          description: "Analyze multiple files together using your local LLM server, reading them server-side instead of you reading each one. Useful for understanding relationships/dependencies between files, or for cross-file consistency checks (e.g. do these docs agree with each other, does this doc match the current code) -- prefer this over reading each file yourself first. Each file is sent to the model pre-numbered, so findings can cite real file:line locations -- verify a citation before acting on it if precision matters, the same way you'd verify any of its other output.",
          inputSchema: {
            type: "object",
            properties: {
              file_paths: {
                type: "array",
                items: { type: "string" },
                description: "Array of absolute paths to files to analyze together",
              },
              task: {
                type: "string",
                description: "What analysis to perform (e.g., 'find dependencies', 'check consistency', 'summarize architecture')",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["file_paths", "task"],
          },
        },
        {
          name: "local_llm_generate_code_with_context",
          description: "Generate code using your local LLM server with context from existing files. Reads reference files server-side to understand patterns -- prefer this over reading the reference files yourself and pasting them into local_llm_generate_code.",
          inputSchema: {
            type: "object",
            properties: {
              prompt: {
                type: "string",
                description: "Detailed description of the code to generate",
              },
              language: {
                type: "string",
                description: "Programming language (e.g., javascript, python, rust)",
              },
              context_files: {
                type: "array",
                items: { type: "string" },
                description: "Array of file paths to use as context/examples",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["prompt", "language"],
          },
        },
        {
          name: "local_llm_server_info",
          description: "Report which model the local LLM server currently has loaded, its context size, and its capabilities. Use this to check what's actually running before assuming a model or capability.",
          inputSchema: {
            type: "object",
            properties: {},
          },
        },
        {
          name: "local_llm_session_stats",
          description: "Report cumulative token usage sent to/received from the local LLM server so far in this session, with a per-tool breakdown. Use this to see how many tokens have been offloaded from the orchestrating agent's own context.",
          inputSchema: {
            type: "object",
            properties: {},
          },
        },
        {
          name: "local_llm_tokenize",
          description: "Count how many tokens a piece of text would consume according to the local LLM server's currently loaded tokenizer. Useful for checking context-window fit before sending large content.",
          inputSchema: {
            type: "object",
            properties: {
              text: {
                type: "string",
                description: "The text to tokenize",
              },
              include_tokens: {
                type: "boolean",
                description: "If true, also return the raw token ID array (omitted by default to keep output small)",
                default: false,
              },
            },
            required: ["text"],
          },
        },
        {
          name: "local_llm_semantic_similarity",
          description: "Rank a list of candidate texts by semantic similarity to a query, using the local LLM server's embedding model. Returns similarity scores only, never raw embedding vectors, to keep output small.",
          inputSchema: {
            type: "object",
            properties: {
              query: {
                type: "string",
                description: "The text to compare candidates against",
              },
              candidates: {
                type: "array",
                items: { type: "string" },
                description: "Texts to rank by similarity to the query",
              },
              model: MODEL_ARG_SCHEMA,
            },
            required: ["query", "candidates"],
          },
        },
      ].map((tool) => {
        if (!MODEL_TOOLS.has(tool.name)) return tool;
        return {
          ...tool,
          inputSchema: {
            ...tool.inputSchema,
            properties: {
              ...tool.inputSchema.properties,
              task_type: { type: "string", enum: TASK_TYPE_OVERRIDES, description: "Optional known task type for delegation statistics." },
            },
          },
        };
      }),
    }));

    this.server.setRequestHandler(CallToolRequestSchema, async (request, extra) => {
      const { name, arguments: args } = request.params;

      const meta = request.params._meta;
      const tracker = beginDelegationStats(name, meta, args?.task_type ?? meta?.task_type);
      const state = { status: "success", stage: "prepare", inputTokens: null, outputTokens: null, model: args?.model || null };
      if (tracker && name !== "local_llm_semantic_similarity" && name !== "local_llm_tokenize") {
        Object.assign(state, { inputTokenBudget: INPUT_TOKEN_BUDGET, maxTokens: MAX_TOKENS, reasoningEffort: REASONING_EFFORT });
      }
      const result = await this.delegationContext.run(state, async () => {
      try {
        switch (name) {
          case "local_llm_generate_code":
            return await this.generateCode(args);
          case "local_llm_explain_code":
            return await this.explainCode(args);
          case "local_llm_review_code":
            return await this.reviewCode(args);
          case "local_llm_refactor_code":
            return await this.refactorCode(args);
          case "local_llm_fix_code":
            return await this.fixCode(args);
          case "local_llm_write_tests":
            return await this.writeTests(args);
          case "local_llm_general_task":
            return await this.generalTask(args);
          case "local_llm_review_file":
            return await this.reviewFile(args);
          case "local_llm_explain_file":
            return await this.explainFile(args);
          case "local_llm_digest_file":
            return await this.digestFile(args);
          case "local_llm_review_diff":
            return await this.reviewDiff(args);
          case "local_llm_analyze_files":
            return await this.analyzeFiles(args);
          case "local_llm_generate_code_with_context":
            return await this.generateCodeWithContext(args);
          case "local_llm_server_info":
            return await this.serverInfo();
          case "local_llm_session_stats":
            return this.sessionStats();
          case "local_llm_tokenize":
            return await this.tokenize(args);
          case "local_llm_semantic_similarity":
            return await this.semanticSimilarity(args);
          default:
            throw new Error(`Unknown tool: ${name}`);
        }
      } catch (error) {
        state.status = classifyDelegationError(error);
        state.technicalOutcome ??= state.status === "timeout" ? "timeout" : "technical_error";
        return {
          content: [
            {
              type: "text",
              text: `Error: ${error.message}`,
            },
          ],
        };
      } finally {
        if (extra?.signal?.aborted) {
          state.status = "cancelled";
          state.technicalOutcome = "cancelled";
        }
      }
      });
      if (!tracker) return result;
      const recorded = await tracker.finish(state).catch(() => false);
      if (!tracker.id) return result;
      return {
        ...result,
        _meta: { ...result._meta, delegation_id: tracker.id, delegation_recorded: recorded },
        structuredContent: { ...result.structuredContent, delegation_id: tracker.id, delegation_recorded: recorded },
      };
    });
  }

  connectionErrorMessage() {
    return `Cannot connect to local LLM server. Make sure it's running and OpenAI-compatible (llama-server, vLLM, LM Studio, etc.) at ${LOCAL_LLM_BASE_URL}.`;
  }

  async fetchAvailableModels() {
    const now = Date.now();
    if (this.modelsCache && now - this.modelsCacheAt < MODEL_CACHE_TTL_MS) {
      return this.modelsCache;
    }

    try {
      const response = await axios.get(`${LOCAL_LLM_BASE_URL}/v1/models`, {
        timeout: 5000,
      });
      const models = response.data?.data ?? [];
      if (models.length === 0) {
        throw new Error("local LLM server reported no loaded model");
      }

      this.modelsCache = models;
      this.modelsCacheAt = now;
      return models;
    } catch (error) {
      this.modelsCache = null;
      if (error.code === "ECONNREFUSED") {
        throw new Error(this.connectionErrorMessage(), { cause: error });
      }
      throw new Error(`Failed to discover model from local LLM server: ${error.message}`, { cause: error });
    }
  }

  // Picks a model when the caller didn't specify one. With a single model loaded (the
  // common case), always resolves to it. Behind a multi-model router (e.g. llama-swap),
  // consults TOOL_MODEL_PREFERENCES for the given tool before falling back to whichever
  // model /v1/models lists first.
  async resolveModel(explicitModel, toolName) {
    if (explicitModel) {
      return { id: explicitModel, family: resolveFamily(explicitModel) };
    }

    const models = await this.fetchAvailableModels();

    const preferredFamilies = TOOL_MODEL_PREFERENCES[toolName];
    if (preferredFamilies) {
      for (const family of preferredFamilies) {
        const match = models.find((model) => resolveFamily(model.id) === family);
        if (match) return { id: match.id, family, contextWindow: match.context_length };
      }
    }

    const [first] = models;
    return { id: first.id, family: resolveFamily(first.id), contextWindow: first.context_length };
  }

  async callLocalLlm(toolName, args) {
    const { model: explicitModel, ...promptArgs } = args;
    const telemetry = this.delegationContext.getStore();
    if (telemetry) telemetry.stage = "model_resolution";
    let resolved;
    try {
      resolved = await this.resolveModel(explicitModel, toolName);
    } catch (error) {
      if (telemetry) {
        telemetry.errorCode = "MODEL_RESOLUTION_FAILED";
        telemetry.technicalOutcome = classifyDelegationError(error) === "timeout" ? "timeout" : "model_unavailable";
      }
      throw error;
    }
    if (telemetry) Object.assign(telemetry, { model: resolved.id, stage: "input_budget", contextWindow: resolved.contextWindow });
    const messages = buildMessages(toolName, promptArgs, resolved.family);
    const promptText = messages
      .map((message) => {
        if (typeof message.content === "string") {
          return message.content;
        }

        return JSON.stringify(message.content);
      })
      .join("\n");

    const estimatedInputTokens = Math.ceil(
      promptText.length / CHARS_PER_TOKEN_ESTIMATE
    );

    if (telemetry) telemetry.estimatedInputTokens = estimatedInputTokens;
    if (estimatedInputTokens > INPUT_TOKEN_BUDGET) {
      if (telemetry) Object.assign(telemetry, { errorCode: "LOCAL_CONTEXT_TOO_LARGE", technicalOutcome: "mcp_input_budget" });
      throw new Error(
        [
          "LOCAL_CONTEXT_TOO_LARGE",
          `Estimated input size: ~${estimatedInputTokens} tokens.`,
          `Configured input budget: ${INPUT_TOKEN_BUDGET} tokens.`,
          "Reduce the number or size of files and retry.",
          "Prefer splitting the task into several smaller local_llm calls.",
        ].join("\n")
      );
    }
    const body = {
      model: resolved.id,
      messages,
      stream: false,
      max_tokens: MAX_TOKENS,
    };
    const enableThinking = TOOL_REASONING_OVERRIDES[toolName];
    if (REASONING_EFFORT) {
      body.reasoning_effort = REASONING_EFFORT;
    } else if (enableThinking !== undefined) {
      body.chat_template_kwargs = { enable_thinking: enableThinking };
    }

    if (telemetry) telemetry.stage = "inference";
    try {
      const response = await axios.post(`${LOCAL_LLM_BASE_URL}/v1/chat/completions`, body, {
        timeout: 900000, // 15 minute timeout (overly long, to account for slow local models)
      });

      const { usage } = response.data;
      if (telemetry) telemetry.stage = "response";
      const choice = response.data.choices[0];
      this.recordTokenUsage(toolName, usage);
      const inputTruncated = response.data.input_truncated === true || choice.input_truncated === true;
      const outputTruncated = choice.finish_reason === "length";
      const reachedMaxTokens = outputTruncated && Number.isSafeInteger(usage?.completion_tokens) && usage.completion_tokens >= MAX_TOKENS;
      if (telemetry) Object.assign(telemetry, {
        inputTokens: usage?.prompt_tokens ?? null, outputTokens: usage?.completion_tokens ?? null,
        tokenSource: usage && "api_usage",
        reasoningTokens: usage?.completion_tokens_details?.reasoning_tokens,
        finishReason: choice.finish_reason,
        inputTruncated: inputTruncated ? true : response.data.input_truncated ?? choice.input_truncated,
        outputTruncated: typeof choice.finish_reason === "string" ? outputTruncated : null,
        truncationReason: outputTruncated ? (reachedMaxTokens && !inputTruncated ? "max_tokens" : "unknown") : null,
        technicalOutcome: inputTruncated ? "backend_context" : outputTruncated ? "generation_truncated" : "success",
      });
      if (outputTruncated) {
        const reason = reachedMaxTokens && !inputTruncated ? ` at the ${MAX_TOKENS}-token generation limit (LOCAL_LLM_MAX_TOKENS)` : " for an unknown reason";
        return `${choice.message.content ?? ""}\n\n[WARNING: response was truncated${reason} (finish_reason=length).]`;
      }
      return choice.message.content;
    } catch (error) {
      if (telemetry) {
        const backendError = error.response?.data?.error;
        const code = backendError?.code;
        const message = typeof backendError === "string" ? backendError : backendError?.message ?? error.response?.data?.message;
        const contextError = ["context_length_exceeded", "input_too_long", "context_window_exceeded"].includes(code) ||
          /(?:exceed|larger|longer|overflow|truncat|over Limit)[^.!\n]{0,80}(?:context (?:window|length|size)|n_ctx)|(?:context (?:window|length|size)|n_ctx)[^.!\n]{0,80}(?:exceed|overflow)|(?:prompt|input) (?:is )?too long for (?:the )?context|(?:prompt|input) (?:was |has been )?truncated|tokens to keep from the initial prompt .*context length/i.test(message ?? "");
        const modelUnavailable = error.code === "ECONNREFUSED" || ["model_not_found", "model_not_loaded"].includes(code) ||
          /no models? loaded|model (?:is )?not (?:found|loaded)/i.test(message ?? "");
        telemetry.technicalOutcome = contextError ? "backend_context" : modelUnavailable ? "model_unavailable" :
          classifyDelegationError(error) === "timeout" ? "timeout" : "technical_error";
        telemetry.errorCode = contextError ? "BACKEND_CONTEXT_LIMIT" : modelUnavailable ? "MODEL_UNAVAILABLE" :
          error.response ? `HTTP_${error.response.status}` : error.code ?? "CHAT_REQUEST_FAILED";
        if (contextError && /(?:prompt|input) (?:was |has been )?truncated/i.test(message ?? "")) telemetry.inputTruncated = true;
        telemetry.contextWindow ??= backendError?.context_length ?? backendError?.n_ctx;
      }
      if (error.code === "ECONNREFUSED") {
        throw new Error(this.connectionErrorMessage(), { cause: error });
      }
      throw new Error(`local LLM error: ${error.message}`, { cause: error });
    }
  }

  recordTokenUsage(toolName, usage) {
    if (!usage) return;
    const promptTokens = usage.prompt_tokens ?? 0;
    const completionTokens = usage.completion_tokens ?? 0;
    const totalTokens = usage.total_tokens ?? promptTokens + completionTokens;

    this.tokenStats.calls += 1;
    this.tokenStats.promptTokens += promptTokens;
    this.tokenStats.completionTokens += completionTokens;
    this.tokenStats.totalTokens += totalTokens;

    const perTool = this.tokenStats.perTool[toolName] ?? {
      calls: 0,
      promptTokens: 0,
      completionTokens: 0,
      totalTokens: 0,
    };
    perTool.calls += 1;
    perTool.promptTokens += promptTokens;
    perTool.completionTokens += completionTokens;
    perTool.totalTokens += totalTokens;
    this.tokenStats.perTool[toolName] = perTool;
  }

  sessionStats() {
    return { content: [{ type: "text", text: JSON.stringify(this.tokenStats, null, 2) }] };
  }

  async tokenize(args) {
    const { text, include_tokens } = args;
    try {
      const response = await axios.post(
        `${LOCAL_LLM_BASE_URL}/tokenize`,
        { content: text },
        { timeout: 10000 }
      );
      const tokens = response.data?.tokens ?? [];
      const info = { token_count: tokens.length };
      if (include_tokens) info.tokens = tokens;
      return { content: [{ type: "text", text: JSON.stringify(info, null, 2) }] };
    } catch (error) {
      if (error.code === "ECONNREFUSED") {
        throw new Error(this.connectionErrorMessage(), { cause: error });
      }
      throw new Error(`Failed to tokenize text: ${error.message}`, { cause: error });
    }
  }

  async semanticSimilarity(args) {
    const { query, candidates, model: explicitModel } = args;
    const resolved = await this.resolveModel(explicitModel, "semantic_similarity");
    const telemetry = this.delegationContext.getStore();
    if (telemetry) telemetry.model = resolved.id;

    try {
      const response = await axios.post(
        `${LOCAL_LLM_BASE_URL}/v1/embeddings`,
        { model: resolved.id, input: [query, ...candidates] },
        { timeout: 60000 }
      );

      if (telemetry) {
        telemetry.inputTokens = response.data.usage?.prompt_tokens ?? null;
        telemetry.outputTokens = response.data.usage?.completion_tokens ?? null;
      }

      const vectors = response.data?.data?.map((entry) => entry.embedding) ?? [];
      const [queryVector, ...candidateVectors] = vectors;

      const results = candidateVectors
        .map((vector, index) => ({
          candidate: index,
          score: Math.round(cosineSimilarity(queryVector, vector) * 10000) / 10000,
        }))
        .sort((a, b) => b.score - a.score);

      return { content: [{ type: "text", text: JSON.stringify({ results }, null, 2) }] };
    } catch (error) {
      if (error.code === "ECONNREFUSED") {
        throw new Error(this.connectionErrorMessage(), { cause: error });
      }
      throw new Error(`Failed to compute semantic similarity: ${error.message}`, { cause: error });
    }
  }

  async generateCode(args) {
    const response = await this.callLocalLlm("generate_code", args);
    return { content: [{ type: "text", text: response }] };
  }

  async explainCode(args) {
    const response = await this.callLocalLlm("explain_code", args);
    return { content: [{ type: "text", text: response }] };
  }

  async reviewCode(args) {
    const response = await this.callLocalLlm("review_code", args);
    return { content: [{ type: "text", text: response }] };
  }

  async refactorCode(args) {
    const response = await this.callLocalLlm("refactor_code", args);
    return { content: [{ type: "text", text: response }] };
  }

  async fixCode(args) {
    const response = await this.callLocalLlm("fix_code", args);
    return { content: [{ type: "text", text: response }] };
  }

  async writeTests(args) {
    const response = await this.callLocalLlm("write_tests", args);
    return { content: [{ type: "text", text: response }] };
  }

  async generalTask(args) {
    const response = await this.callLocalLlm("general_task", args);
    return { content: [{ type: "text", text: response }] };
  }

  async readFile(filePath) {
    try {
      const content = await fs.readFile(filePath, "utf-8");
      return content;
    } catch (error) {
      const telemetry = this.delegationContext.getStore();
      if (telemetry) Object.assign(telemetry, { stage: "file_read", errorCode: error.code ?? "FILE_READ_FAILED", technicalOutcome: "file_access" });
      throw new Error(`Failed to read file ${filePath}: ${error.message}`, { cause: error });
    }
  }

  async reviewFile(args) {
    const { file_path, focus, model } = args;
    const code = await this.readFile(file_path);
    const fileName = path.basename(file_path);
    const codeGraphContext = await getCodeGraphContext(fileName);

    const response = await this.callLocalLlm("review_file", {
      code: numberLines(code),
      focus,
      fileName,
      filePath: file_path,
      codeGraphContext,
      model,
    });
    return { content: [{ type: "text", text: response }] };
  }

  async explainFile(args) {
    const { file_path, context, model } = args;
    const code = await this.readFile(file_path);
    const fileName = path.basename(file_path);
    const codeGraphContext = await getCodeGraphContext(fileName);

    const response = await this.callLocalLlm("explain_file", {
      code: numberLines(code),
      context,
      fileName,
      filePath: file_path,
      codeGraphContext,
      model,
    });
    return { content: [{ type: "text", text: response }] };
  }

  async analyzeFiles(args) {
    const { file_paths, task, model } = args;
    const expandedPaths = await expandFilePaths(file_paths);

    const filesContent = await Promise.all(
      expandedPaths.map(async (filePath) => {
        const content = await this.readFile(filePath);
        const fileName = path.basename(filePath);
        return `FILE: ${fileName}\nPATH: ${filePath}\n\nCODE:\n${numberLines(content)}\n\n${"=".repeat(80)}\n`;
      })
    );
    const codeGraphContext = await getCodeGraphContext(expandedPaths.map((p) => path.basename(p)).join(" "));

    const response = await this.callLocalLlm("analyze_files", {
      task,
      filesContent: filesContent.join("\n"),
      codeGraphContext,
      model,
    });
    return { content: [{ type: "text", text: response }] };
  }

  async generateCodeWithContext(args) {
    const { prompt, language, context_files, model } = args;

    let contextSection = "";
    let codeGraphContext = null;
    if (context_files && context_files.length > 0) {
      const expandedContextFiles = await expandFilePaths(context_files);
      const contextContent = await Promise.all(
        expandedContextFiles.map(async (filePath) => {
          const content = await this.readFile(filePath);
          const fileName = path.basename(filePath);
          return `EXAMPLE FILE: ${fileName}\n${content}\n\n${"=".repeat(80)}\n`;
        })
      );
      contextSection = `\n\nREFERENCE FILES (for context and patterns):\n${contextContent.join("\n")}`;
      codeGraphContext = await getCodeGraphContext(expandedContextFiles.map((p) => path.basename(p)).join(" "));
    }

    const response = await this.callLocalLlm("generate_code_with_context", {
      prompt,
      language,
      contextSection,
      codeGraphContext,
      model,
    });
    return { content: [{ type: "text", text: response }] };
  }

  async digestFile(args) {
    const { file_path, question, model } = args;
    if (typeof file_path !== "string" || !path.isAbsolute(file_path)) {
      throw new Error("file_path must be an absolute path to a log file.");
    }
    const raw = await this.readFile(file_path);
    const { text, totalLines, omitted } = digestContent(raw);
    const response = await this.callLocalLlm("digest_file", {
      content: text,
      question,
      fileName: path.basename(file_path),
      filePath: file_path,
      totalLines,
      omitted,
      model,
    });
    const notice = omitted ? `[Log lines ${omitted.from}-${omitted.to} omitted before analysis.]\n\n` : "";
    return { content: [{ type: "text", text: notice + response }] };
  }

  async reviewDiff(args) {
    const { repo_path, base, staged, paths = [], focus, model } = args;
    if (!repo_path || !path.isAbsolute(repo_path)) {
      throw new Error("repo_path must be an absolute path to a git repository.");
    }
    if (base !== undefined && staged) {
      throw new Error("Use either base or staged, not both.");
    }
    if (base !== undefined && (typeof base !== "string" || !SAFE_GIT_REF.test(base))) {
      throw new Error(`Not a valid git ref: ${JSON.stringify(base)}. Use a branch, tag or commit such as "main" or "origin/main".`);
    }
    if (!Array.isArray(paths) || paths.some((entry) => typeof entry !== "string")) {
      throw new Error("paths must be an array of strings.");
    }

    const range = staged ? ["--cached"] : base !== undefined ? [`${base}...HEAD`] : ["HEAD"];
    const description = staged
      ? "staged changes"
      : base !== undefined
        ? `changes on the current branch since ${base}`
        : "uncommitted changes (staged and unstaged)";
    // Paths go after "--", where git treats everything as a path, never as an option.
    const git = async (extra) => {
      try {
        const { stdout } = await execFileAsync(
          "git",
          [...GIT_SAFE_CONFIG, "diff", ...GIT_DIFF_FLAGS, ...extra, ...range, "--", ...paths],
          { cwd: repo_path, timeout: GIT_TIMEOUT_MS, maxBuffer: GIT_MAX_BUFFER }
        );
        return stdout;
      } catch (error) {
        const telemetry = this.delegationContext.getStore();
        if (telemetry) telemetry.errorCode = "GIT_DIFF_FAILED";
        const reason = error.stderr?.trim() || error.message;
        throw new Error(`git diff failed in ${repo_path}: ${reason}`, { cause: error });
      }
    };

    const changedFiles = (await git(["--name-only"])).split("\n").filter(Boolean);
    if (changedFiles.length === 0) {
      return { content: [{ type: "text", text: `No changes to review: ${description} are empty.` }] };
    }
    const diff = await git([]);
    const codeGraphContext = await getCodeGraphContext(changedFiles.map((file) => path.basename(file)).join(" "), repo_path);

    const response = await this.callLocalLlm("review_diff", {
      diff: annotateDiff(diff),
      changedFiles,
      description,
      focus,
      codeGraphContext,
      model,
    });
    return { content: [{ type: "text", text: response }] };
  }

  async serverInfo() {
    let modelsResponse;
    try {
      modelsResponse = await axios.get(`${LOCAL_LLM_BASE_URL}/v1/models`, { timeout: 5000 });
    } catch (error) {
      if (error.code === "ECONNREFUSED") {
        throw new Error(this.connectionErrorMessage(), { cause: error });
      }
      throw new Error(`Failed to fetch local LLM server info: ${error.message}`, { cause: error });
    }

    // /props is a llama.cpp-specific extension, not part of the OpenAI-compatible surface
    // every backend implements -- best-effort only, so this tool still works against
    // vLLM, LM Studio, etc. that don't have it.
    let props = null;
    try {
      props = (await axios.get(`${LOCAL_LLM_BASE_URL}/props`, { timeout: 5000 })).data;
    } catch {
      // no-op: props stays null, matching a backend that doesn't implement /props
    }

    const model = modelsResponse.data?.data?.[0];
    const info = {
      base_url: LOCAL_LLM_BASE_URL,
      model_id: model?.id ?? null,
      model_family: model?.id ? resolveFamily(model.id) : null,
      context_size: props?.default_generation_settings?.n_ctx ?? props?.n_ctx ?? null,
      total_slots: props?.total_slots ?? null,
      has_chat_template: props ? Boolean(props.chat_template) : null,
    };

    return {
      content: [{ type: "text", text: JSON.stringify(info, null, 2) }],
    };
  }

  async run() {
    const transport = new StdioServerTransport();
    await this.server.connect(transport);
    process.on("SIGINT", async () => {
      await this.server.close();
      process.exit(0);
    });
    console.error(`local LLM MCP server running on stdio (target: ${LOCAL_LLM_BASE_URL})`);
  }
}

export { LocalLlmServer };

if (
    process.argv[1] &&
    import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href
) {
    const server = new LocalLlmServer();
    server.run();
}
