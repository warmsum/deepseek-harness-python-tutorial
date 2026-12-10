<p align="center">
  <img src="docs/images/logo.svg" alt="mini-harness" width="480">
</p>

<h1 align="center">mini-harness: Build DeepSeek Harness in Python</h1>

<p align="center"><b>From a single streaming request to a plugin-based headless Agent Harness in 16 standalone Python chapters</b></p>
<p align="center">
  <a href="README.md">中文</a>
</p>

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

</div>

---

## Why This Tutorial Exists

Calling an LLM API takes twenty lines of code. Turning that call into an agent that finishes real work is a different engineering problem: assembling streaming chunks into immutable history, keeping a model out of tool-call loops, bounding long contexts without losing raw logs, applying multi-file patches safely, folding repetitive tool rounds into code execution, and wiring dozens of capabilities without turning the main loop into an unmaintainable tangle.

[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (DSH) solves these problems in TypeScript on top of an "everything is a plugin" architecture. **mini-harness** breaks that core runtime into 16 self-contained, runnable Python chapters. Every chapter starts from a concrete failure or bottleneck, builds the mechanism from scratch, and connects cleanly into the final headless CLI agent.

Basic Python fluency (functions, classes, dicts, exceptions, and JSON) is all you need—no TypeScript or prior agent-framework experience required.

## Quick Start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/) (runtime dependencies: `httpx`, `httpx-sse`, `python-dotenv`):

```bash
uv sync
cp .env.example .env
# Edit .env and add your DEEPSEEK_API_KEY
```

Run Chapter 01 to observe non-streaming output, SSE streaming chunks, and immutable message assembly:

```bash
uv run python chapters/01-streaming-agent/src/demo.py
```

To try local-only components without configuring an API key first, run the mini-Cordis plugin kernel in Chapter 15 or inspect the CLI options:

```bash
uv run python chapters/15-python-cordis/src/demo.py
uv run mini-harness --help
```

## Curriculum: 16 Chapters in 5 Stages

The chapters follow how an agent actually grows in practice: start with a minimal loop, harden the runtime, add real-world capabilities, scale to code orchestration and multi-agent collaboration, and finally unify everything under a plugin kernel once you have felt why monolithic wiring breaks down.

### Stage 1: Minimal Working Agent

| Chapter | Core Problem | Mode |
| --- | --- | --- |
| [01｜Streaming & Message Assembly](chapters/01-streaming-agent/README.md) | Display SSE chunks live while committing only complete, immutable messages to history | DeepSeek API |
| [02｜Tool Calling & Minimal Loop](chapters/02-tool-calling/README.md) | Pair `tool_calls` with safe local execution to close the first multi-step loop | DeepSeek API |

### Stage 2: Turning a Script into an Engine

| Chapter | Core Problem | Mode |
| --- | --- | --- |
| [03｜Event-Sourced Session Log](chapters/03-session-log/README.md) | Separate append-only runtime facts from model-visible message projections | DeepSeek API |
| [04｜Prompts, KV Cache & Conditional Tools](chapters/04-prompt-tools/README.md) | Deterministic prompt assembly, tail-appended time context, and step-level `when` admission (`ResolvedToolSet`) | DeepSeek API |
| [05｜Multi-Turn Scheduling, Inbox & Loop Guard](chapters/05-agent-inbox/README.md) | Turn/step boundaries, evented `followup`/`steer` queues, retries, and `repeat-tool-reminder` | DeepSeek API |
| [06｜Session Persistence & Crash Recovery](chapters/06-persistence/README.md) | Append-only JSONL atomic publishing, checkpoints, torn-tail repair, and `TOOL_OUTCOME_UNKNOWN` | DeepSeek API |
| [07｜Context Engineering](chapters/07-context-engineering/README.md) | 1M-window token metering, token-budget Spill, append-only pruning, and summary compaction | DeepSeek API |

### Stage 3: Interacting with the Real World

| Chapter | Core Problem | Mode |
| --- | --- | --- |
| [08｜Filesystem & Structured Patching](chapters/08-filesystem/README.md) | Path fencing, file tools, Codex-style `apply_patch` with 4-level fuzzy matching, and optional read-before-write | DeepSeek API |
| [09｜Shell Execution & Approval](chapters/09-shell-sandbox/README.md) | Permission modes, dangerous syntax checks, approval callbacks, and process-group timeout cleanup | DeepSeek API |
| [10｜Skills & Progressive Loading](chapters/10-instructions-skills/README.md) | Keep a compact skill catalog in the system prompt and load full `SKILL.md` bodies on demand | DeepSeek API |
| [11｜Web Search & Safe Page Fetch](chapters/11-external-capabilities/README.md) | Multi-query round-robin `web_search` with structured provenance, plus SSRF-hardened `web_fetch` | DeepSeek API + Web |

### Stage 4: Planning, Code Orchestration & Multi-Agent Work

| Chapter | Core Problem | Mode |
| --- | --- | --- |
| [12｜Goals, Plan Mode & Todos](chapters/12-goal-plan-todo/README.md) | Separate short-term checklists, boundary-committed Plan Mode with user review, and revision-checked Goals | DeepSeek API |
| [13｜Programmatic Tool Calling (PTC) & Workflows](chapters/13-ptc-workflow/README.md) | Persistent Scoped REPL (`run_code`), `tool/ptc-dispatch` logging, and ephemeral-scope workflows | Local + DeepSeek API |
| [14｜Subagents, Jobs & Agent Teams](chapters/14-subagents-teams/README.md) | Spawn/Fork, `list_agents`/`wait_agent` controls, background jobs, and a revision-checked shared task board | Local + DeepSeek API |

### Stage 5: "Everything Is a Plugin"

| Chapter | Core Problem | Mode |
| --- | --- | --- |
| [15｜Hand-Built mini-Cordis Kernel](chapters/15-python-cordis/README.md) | Fiber lifecycle, LIFO cleanup, dependency injection, strict proxies, waterfalls, and `emit()` error isolation | Local |
| [16｜Complete Headless Capstone](chapters/16-headless-capstone/README.md) | 37 active fibers, 29 services, 32 tools (with conditional admission), layered settings, `--rpc`, `--session-id`, and `--json` | DeepSeek API |

## Architecture Baseline

This repository tracks DeepSeek Harness [`dsh-v0.2.3-alpha.4`](https://github.com/deepseek-ai/deepseek-harness/tree/da0d9842537f4ce472691d53ad9467eaa5a0b0a8) (commit `da0d9842537f4ce472691d53ad9467eaa5a0b0a8`). Each chapter's `src/` directory is self-contained and includes direct links to the corresponding upstream TypeScript packages. The curriculum centers on the headless core runtime and intentionally omits desktop/web UI layers, account sign-in, plugin marketplace/HMR, multimodal image pipelines, IM connectors, browser/computer use, and OS-level sandbox wrappers.

## Repository Layout

```text
mini-harness/
├── chapters/
│   ├── 01-streaming-agent/      # Self-contained chapter README.md + runnable src/
│   ├── ...
│   └── 16-headless-capstone/    # Complete plugin-wired mini_harness package & CLI
├── docs/images/logo.svg
├── .env.example
└── pyproject.toml
```

## License

MIT License. Third-party attributions are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
