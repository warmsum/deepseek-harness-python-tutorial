<p align="center">
  <img src="docs/images/logo.svg" alt="mini-harness" width="480">
</p>

<h1 align="center">mini-harness：用 Python 从零手写 DeepSeek Harness</h1>

<p align="center"><b>从一次流式模型调用出发，用 16 个可独立运行的 Python 章节拆透现代 Agent Harness</b></p>
<p align="center">
  <a href="README_EN.md">English</a>
</p>

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

</div>

---

## 这套教程讲什么

调一次大模型 API 只需要二十行代码，但把模型变成能持续完成真实工程任务的智能体，难点全在 API 外面：流式分片怎样聚合成不可变历史？模型陷入重复调工具死循环怎么办？上下文快装满时先外存、先剪枝还是先摘要？文件编辑怎样兼顾精确和容错？几十个工具如何按需暴露、甚至折叠成一段可执行代码？当系统越长越大，怎样用“一切皆插件”避免主循环烂成一团？

[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness)（简称 DSH）用 TypeScript 给出了这套问题的完整工程答案。mini-harness 把它的核心架构、数据流和生命周期拆成 16 个由浅入深的 Python 章节——不依赖黑盒教学框架，每一章都是独立、可读、可直接运行的代码，带你从 0 到 1 亲手把一个最小循环养大成完整的命令行智能体（headless）。

只要具备基础 Python 读写能力（函数、类、字典、异常和 JSON），就能直接从第 01 章开始跟着写，不需要 TypeScript 或 Agent 框架背景。

## 三步开始

项目使用 [uv](https://docs.astral.sh/uv/) 管理环境与依赖（Python 3.11+，运行时仅依赖 `httpx`、`httpx-sse`、`python-dotenv`）：

```bash
uv sync
cp .env.example .env
# 编辑 .env，填入你的 DEEPSEEK_API_KEY
```

运行第 01 章，亲眼观察一次非流式调用、一次 SSE 流式读取和完整消息组装：

```bash
uv run python chapters/01-streaming-agent/src/demo.py
```

不想立刻配 API Key 时，也可以先运行纯本地的第 15 章手写插件内核，或查看完整 CLI 帮助：

```bash
uv run python chapters/15-python-cordis/src/demo.py
uv run mini-harness --help
```

## 课程路线：16 章五个成长阶段

课程按真实开发时的演进痛点编排——先跑通最小 Agent，再打牢运行引擎、接入真实工具、升级多步协作与多智能体，最后等亲手体会过“能力越多越难维护”之后，再手写插件内核完成整机合龙。

### 第一阶段：让模型动起来

| 章节 | 解决的核心问题 | 运行方式 |
| --- | --- | --- |
| [01｜流式输出与消息组装](chapters/01-streaming-agent/README.md) | 怎样一边把 SSE 分片实时刷到终端，一边只把完整不可变消息写进历史？ | DeepSeek API |
| [02｜工具调用与最小循环](chapters/02-tool-calling/README.md) | 模型如何通过 `tool_calls` 驱动本地函数，形成多步闭环？ | DeepSeek API |

### 第二阶段：把脚本打磨成运行引擎

| 章节 | 解决的核心问题 | 运行方式 |
| --- | --- | --- |
| [03｜事件溯源会话（Session）](chapters/03-session-log/README.md) | 为什么不能直接修改 `messages` 列表？怎样用只追加事件日志分离事实与模型视图？ | DeepSeek API |
| [04｜提示词组装、KV Cache 与条件工具](chapters/04-prompt-tools/README.md) | 提示词与时间上下文怎样保住前缀缓存？工具怎样按步骤条件准入（`when` + `ResolvedToolSet`）？ | DeepSeek API |
| [05｜多轮调度、消息队列与防死循环](chapters/05-agent-inbox/README.md) | Turn/Step 边界、事件化 `followup`/`steer` 收件箱、有限重试与 `repeat-tool-reminder` 守卫 | DeepSeek API |
| [06｜会话持久化与崩溃恢复](chapters/06-persistence/README.md) | 仅追加 JSONL 原子发布、关键检查点、断尾修复与 `TOOL_OUTCOME_UNKNOWN` 语义 | DeepSeek API |
| [07｜上下文工程](chapters/07-context-engineering/README.md) | 1M 窗口计量、按 token 预算外存（Spill）、只追加剪枝与模型摘要压缩 | DeepSeek API |

### 第三阶段：接入真实世界

| 章节 | 解决的核心问题 | 运行方式 |
| --- | --- | --- |
| [08｜文件系统与结构化补丁](chapters/08-filesystem/README.md) | 路径围栏、文件六件套、Codex 风格 `apply_patch` 四级容错匹配与可选读后写策略 | DeepSeek API |
| [09｜命令执行与权限审批](chapters/09-shell-sandbox/README.md) | Shell 权限分级、危险语法拦截、人工审批回调与进程组超时回收 | DeepSeek API |
| [10｜技能与按需加载](chapters/10-instructions-skills/README.md) | 用常驻摘要菜单 + 按需读取 `SKILL.md` 把操作手册的上下文成本降到最低 | DeepSeek API |
| [11｜联网搜索与网页抓取](chapters/11-external-capabilities/README.md) | 多查询轮询合并与结构化来源校验（`web_search`），以及带 SSRF 防护的 `web_fetch` | DeepSeek API + 网络 |

### 第四阶段：规划、代码编排与多智能体

| 章节 | 解决的核心问题 | 运行方式 |
| --- | --- | --- |
| [12｜任务规划与人机协作](chapters/12-goal-plan-todo/README.md) | 拆清三层状态：Todo 清单、边界提交的 Plan Mode + User Questions，以及带乐观锁的 Goal | DeepSeek API |
| [13｜程序化工具调用（PTC）与工作流](chapters/13-ptc-workflow/README.md) | 对比 Native 与 PTC，用持久化 Scoped REPL（`run_code`）与临时作用域工作流一次完成多步编排 | 本地 + DeepSeek API |
| [14｜子智能体、后台任务与 Agent Teams](chapters/14-subagents-teams/README.md) | Spawn/Fork、`list_agents`/`wait_agent` 控制工具、后台 Jobs 与带依赖图和乐观锁的共享任务板 | 本地 + DeepSeek API |

### 第五阶段：“一切皆插件”的架构收束

| 章节 | 解决的核心问题 | 运行方式 |
| --- | --- | --- |
| [15｜手写 mini-Cordis 插件内核](chapters/15-python-cordis/README.md) | 句柄状态机、逆序清理、依赖注入、严格代理、Waterfall 链与 `emit()` 错误隔离/移除跳过 | 纯本地 |
| [16｜组装完整的 DeepSeek Harness（Headless）](chapters/16-headless-capstone/README.md) | 37 个插件句柄、29 项服务、32 个工具（含条件准入）、分层配置、`--rpc`、`--session-id` 续跑与 `--json` 流 | DeepSeek API |

## 完整系统如何运转

第 16 章把前面 15 章装进同一棵插件树。一次任务从命令行或 `--rpc` 进入后，沿下面这条闭环走完：

```mermaid
flowchart TB
    BUNDLE["第 15 章 mini-Cordis 与 Bundle<br>装配 37 个插件句柄与 29 项服务"] --> INBOX
    TASK["CLI 任务 / --session-id / --rpc"] --> INBOX["第 05 章收件箱<br>followup 与 steer 写入日志"]
    INBOX --> LOOP["第 05 章主循环<br>Turn / Step 边界"]
    LOOP --> ADMIT["第 04 章条件准入<br>解析 ResolvedToolSet（27~32 个工具）"]
    ADMIT --> LOG["第 03 章事件溯源会话<br>追加事件并投影模型消息"]
    LOG --> METER["第 07 章上下文计量与剪枝<br>达到 80% 压力自动裁剪旧大结果"]
    METER --> CALL["第 01/02/05 章模型请求<br>Retry 外层重试 + Checkpoint 请求前落盘"]
    CALL -->|最终文本| PERSIST
    CALL -->|tool_calls| TOOLS["第 08–14 章工具目录<br>FS/apply_patch · Shell · Skill · Web · Goal/Plan · PTC · Subagent/Teams"]
    TOOLS --> POST["第 05/07 章后置策略<br>按 12,500 token 外存 Spill + repeat-tool-reminder 防死循环"]
    POST --> LOG
    LOG --> PERSIST["第 06 章 JSONL 持久化<br>增量追加与崩溃检查点"]
    PERSIST --> OUT["第 16 章输出<br>文本 / --json 事件流 / 退出码"]
```

## 怎么读这套教程效率最高

每一章的 `src/` 目录都自包含完整可跑的代码，方便你边读正文边修改实验。推荐按 01 到 16 顺序推进；如果已有 Agent 开发经验、想快速抓全书骨架，可以直接串联阅读 **02（最小循环）→ 03（事件溯源）→ 07（上下文工程）→ 13（PTC）→ 15（mini-Cordis）→ 16（完整组装）**。

## 对齐的官方基线与源码索引

本教程全部架构设计与行为语义对齐 DeepSeek Harness 预发布版本 [`dsh-v0.2.3-alpha.4`](https://github.com/deepseek-ai/deepseek-harness/tree/da0d9842537f4ce472691d53ad9467eaa5a0b0a8)（commit `da0d9842537f4ce472691d53ad9467eaa5a0b0a8`）。课程聚焦命令行 headless 核心引擎，不覆盖官方产品侧的桌面/Web 界面、账号登录、插件市场、HMR 热重载、多模态图片附件、IM 连接器、Browser/Computer Use 与操作系统级沙箱包装。

<details>
<summary>展开查看 16 章与官方 DSH 源码逐章对照</summary>

| 章 | 主题 | 官方源码入口 |
| --- | --- | --- |
| 01 | 流式协议与消息组装 | [`packages/llm/llm-deepseek/src/adapter.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/llm/llm-deepseek/src/adapter.ts)、[`packages/llm/llm/src/assembler.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/llm/llm/src/assembler.ts) |
| 02 | 工具调用与最小循环 | [`packages/core/agent-loop/src/agent.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/agent-loop/src/agent.ts)、[`packages/core/tool-registry-native/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/tool-registry-native/README.zh.md) |
| 03 | 事件溯源会话 | [`packages/core/session/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/session/README.zh.md)、[`packages/core/session-store/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/session-store/README.zh.md) |
| 04 | 提示词、时钟提醒与条件工具 | [`packages/core/system-prompt/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/system-prompt/README.zh.md)、[`packages/context/time-context/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/context/time-context/README.zh.md)、[`packages/core/tools/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/tools/README.zh.md) |
| 05 | 多轮收件箱、重试与防死循环 | [`packages/core/agent-loop/src/inbox.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/agent-loop/src/inbox.ts)、[`packages/llm/llm-retry/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/llm/llm-retry/README.zh.md)、[`packages/guard/repeat-tool-reminder/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/guard/repeat-tool-reminder/README.zh.md) |
| 06 | 持久化与检查点 | [`packages/core/session-data/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/session-data/README.zh.md)、[`packages/session/session-persistence-jsonl/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/session/session-persistence-jsonl/README.zh.md)、[`packages/session/session-persistence-sqlite/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/session/session-persistence-sqlite/README.zh.md)、[`packages/session/session-checkpoint-policy/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/session/session-checkpoint-policy/README.zh.md) |
| 07 | 上下文计量、外存、剪枝与压缩 | [`packages/llm/token-meter/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/llm/token-meter/README.zh.md)、[`packages/spill/spill-policy/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/spill/spill-policy/README.zh.md)、[`packages/compaction/compaction-tool-result-pruner/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/compaction/compaction-tool-result-pruner/README.zh.md)、[`packages/compaction/compaction-basic/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/compaction/compaction-basic/README.zh.md) |
| 08 | 文件围栏、补丁与观察策略 | [`packages/fs/fs-sandbox/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/fs/fs-sandbox/README.zh.md)、[`packages/fs/fs-patch/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/fs/fs-patch/README.zh.md)、[`packages/fs/fs-observation-policy/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/fs/fs-observation-policy/README.zh.md)、[`packages/fs/tool-fs/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/fs/tool-fs/README.zh.md) |
| 09 | 命令执行与审批 | [`packages/shell/bash-sandbox/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/shell/bash-sandbox/README.zh.md)、[`packages/interaction/user-approval/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/interaction/user-approval/README.zh.md) |
| 10 | 技能按需加载 | [`packages/skill/skill/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/skill/skill/README.zh.md)、[`packages/skill/tool-skill/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/skill/tool-skill/README.zh.md) |
| 11 | 网络搜索与抓取 | [`packages/web/tool-web/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/web/tool-web/README.zh.md)、[`packages/web/web-search-deepseek/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/web/web-search-deepseek/README.zh.md)、[`packages/web/web-deepseek-api/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/web/web-deepseek-api/README.zh.md)、[`packages/web/web-fetch-http/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/web/web-fetch-http/README.zh.md) |
| 12 | 目标、计划模式、问答与清单 | [`packages/goal/goal/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/goal/goal/README.zh.md)、[`packages/plan/plan-mode/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/plan/plan-mode/README.zh.md)、[`packages/interaction/user-questions/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/interaction/user-questions/README.zh.md)、[`packages/todo/tool-todo/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/todo/tool-todo/README.zh.md) |
| 13 | 程序化工具调用与工作流 | [`packages/core/tool-registry-ptc/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/tool-registry-ptc/README.zh.md)、[`packages/ptc-runtime/ptc-runtime-node/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/ptc-runtime/ptc-runtime-node/README.zh.md)、[`packages/workflow/workflow-ptc/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/workflow/workflow-ptc/README.zh.md) |
| 14 | 子智能体、后台任务与团队任务板 | [`packages/subagent/subagent/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/subagent/subagent/README.zh.md)、[`packages/subagent/tool-subagent-control/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/subagent/tool-subagent-control/README.zh.md)、[`packages/jobs/jobs-local/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/jobs/jobs-local/README.zh.md)、[`packages/team/agent-team/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/team/agent-team/README.zh.md) |
| 15 | Cordis 插件内核 | [`vendor/cordis/src/context.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/vendor/cordis/src/context.ts)、[`vendor/cordis/src/fiber.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/vendor/cordis/src/fiber.ts)、[`vendor/cordis/src/reflect.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/vendor/cordis/src/reflect.ts)、[`vendor/cordis/src/events.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/vendor/cordis/src/events.ts) |
| 16 | 配置、RPC 与 Headless 完整装配 | [`packages/settings/settings/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/settings/settings/README.zh.md)、[`packages/api/gateway/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/api/gateway/README.zh.md)、[`packages/bundle/base/cordis.patch.yml`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/bundle/base/cordis.patch.yml)、[`packages/bundle/headless/cordis.patch.yml`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/bundle/headless/cordis.patch.yml) |

</details>

## 仓库目录

```text
mini-harness/
├── chapters/
│   ├── 01-streaming-agent/      # 每章自包含 README.md 与可独立运行的 src/
│   ├── ...
│   └── 16-headless-capstone/    # 完整插件化 mini_harness 包与 CLI 入口
├── docs/images/logo.svg
├── .env.example
└── pyproject.toml
```

## 许可

本项目采用 MIT License，第三方开源参考声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
