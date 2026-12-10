# 16｜组装完整的 DeepSeek Harness（Headless）

> 运行方式：连接 DeepSeek API（`--help` 与只读 `--rpc` 可直接本地运行） ｜ 源码目录：`chapters/16-headless-capstone/src/mini_harness/`

前面 15 章，我们已经逐一造好了流式客户端、事件溯源会话、条件工具准入、收件箱与防死循环守卫、持久化检查点、上下文剪枝与按 token 外存、文件系统与补丁、终端审批、技能目录、联网搜索、计划/目标/清单、PTC 运行时、子智能体与团队任务板，以及手写的 `mini-cordis` 插件内核。

这一章迎来总装：把全部能力用一份显式插件清单（Bundle）插进同一个 `Context`，再接上分层配置、stdio JSON-RPC、持久化会话续跑与逐行 JSON 事件流，打包成可直接运行的命令行智能体 `mini-harness`。

这里的运行形态对应官方的 **headless** 模式——不启动浏览器界面、桌面壳或网络监听端口，直接从命令行参数、管道或标准输入输出接收任务并交出结果，既适合脚本自动化和 CI 集成，也能把整个 Agent Harness 的骨架毫无遮挡地摊开观察。

## 先把命令行智能体跑起来

在仓库根目录安装依赖后，直接调用已注册的 `mini-harness` 命令：

```bash
# 查看命令行选项（不启动 Agent、不读 API Key）
uv run mini-harness --help

# 运行一次性任务，结果写到 stdout，日志自动落盘到 .mini-harness/sessions/
uv run mini-harness "列出当前目录的顶层文件，并总结项目入口"

# 输出逐行 JSON 事件流，方便其他程序消费
uv run mini-harness --json "计算 (12 + 8) * 3"

# 拿上一步首行输出的 session_id 无缝续跑同一段对话
uv run mini-harness --session-id session-<id> "把刚才的结果再除以 5"

# 开启 Agent Teams 共享任务板模式
uv run mini-harness --team "把检查 README 和检查脚本拆成两项共享任务"

# 也可以通过管道喂任务，或跑本章综合自检 demo
echo "1+2*3 等于几？" | uv run mini-harness
uv run python chapters/16-headless-capstone/src/demo.py
```

无 API Key 时也能直接验证只读与控制型 JSON-RPC（不打开任何端口，逐行从 stdin 读请求、向 stdout 写响应）：

```bash
printf '%s\n%s\n%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"settings.get","params":{"namespace":"agent"}}' \
  '{"jsonrpc":"2.0","id":2,"method":"plan.set","params":{"active":true}}' \
  '{"jsonrpc":"2.0","id":3,"method":"team.set","params":{"enabled":true}}' \
  | DEEPSEEK_API_KEY="" uv run mini-harness --rpc
```

实测输出：

```json
{"jsonrpc": "2.0", "id": 1, "result": {"sandbox_mode": "workspace-write", "shell_mode": "read-only", "approval_policy": "never", "shell_timeout_seconds": 30, "skills_root": ".agents/skills", "jobs_max_concurrency": 4, "workflow_max_agents": 16, "retry_max_retries": 5, "spill_max_inline_tokens": 12500, "prune_threshold_chars": 8192, "prune_head_chars": 4096, "prune_tail_chars": 1024}}
{"jsonrpc": "2.0", "id": 2, "result": {"outcome": "committed"}}
{"jsonrpc": "2.0", "id": 3, "result": {"enabled": true}}
```

## `build_agent()`：没有一行业务逻辑的组装入口

看 `src/mini_harness/__main__.py` 里的 `build_agent()`，这就是第 15 章“一切皆插件”带来的最终形态：

```python
def build_agent(
    *,
    enable_console_questions: bool = True,
    checkpoint_flush: Callable[[Session], None] | None = None,
    session: Session | None = None,
    session_id: str | None = None,
    team_mode: bool = False,
) -> Agent:
    ctx = Context()
    ctx.plugin(
        headless_bundle,
        BundleConfig(
            settings_document=load_settings_document(),
            enable_console_questions=enable_console_questions,
            checkpoint_flush=checkpoint_flush,
            session=session,
            session_id=session_id,
            team_mode=team_mode,
        ),
    )
    agents = cast(AgentRegistry, ctx.require("agents"))
    agent = agents.get("main")
    if agent is None:
        raise RuntimeError("headless Bundle 未创建 main Agent")
    return agent
```

整套默认装配会拉起 **37 个活动插件句柄**、提供 **29 项服务**、向注册表登记 **32 个模型工具**。`Agent` 自身由 `AgentRegistry` 统一管理（不再挂全局单例 `ctx.agent`），`interaction_consumer`、`delegation_consumer` 和 `rpc_provider` 作为 `agent_provider` 的子插件直接绑定到这个精确实例上。调用 `agent.close()` 后，根 `Context` 逆序清理全部插件，活动句柄数与服务数全部归零。

## 策略插件如何按顺序包裹主循环

`Agent` 构造器不直接接收重试、检查点、剪枝、外存或防死循环对象。所有横切策略都在 `src/mini_harness/policies.py` 里通过事件和 `waterfall` 挂载，并且安装顺序直接决定嵌套层次：

```mermaid
flowchart TB
    PRE["1. agent/pre-step<br>checkpoint 先落盘 -> Plan Mode 提交边界切换"] --> RESOLVE["2. registry.resolve()<br>冻结当前步工具集合 ResolvedToolSet（27~32 个工具）"]
    RESOLVE --> PREP["3. agent/prepare-request<br>TokenMeter（1,048,576）测压 -> 超 80% 触发 ToolResultPruner"]
    PREP --> LLM["4. llm/request (waterfall)<br>retry_plugin 外层重试 -> checkpoint_plugin 请求前落盘 -> DeepSeekClient"]
    LLM -->|有 tool_calls| EXEC["5. tools/execute (waterfall)<br>checkpoint_plugin 执行前落盘 -> 执行本步已准入工具"]
    EXEC --> POST["6. tools/post-execute<br>spill_plugin 按 12,500 token 外存 -> repeat_reminder_plugin 检测重复调用"]
    POST --> CTX["7. 写入 tool/result 与 additional_contexts<br>重复提醒以合成 user/message 追加在尾部，不破坏 KV Cache"]
```

在 `bundle.py` 里有两个顺序细节非常关键：

- `retry_plugin` 必须装在 `checkpoint_plugin` 外层——重试失败触发退避时，下一次 `next_fn()` 会重新穿过 `checkpoint_plugin` 落盘；
- `checkpoint_plugin` 必须早于 `plan_provider` 监听 `agent/pre-step`——确保先把旧状态安全刷盘，再提交计划模式边界切换。

## 32 个已注册工具与步骤级条件准入

虽然 `ToolRegistry` 一共登记了 32 个工具，但普通任务启动时的首步请求只会向模型声明 27 个：

| 类别 | 工具清单 | 准入方式 |
| --- | --- | --- |
| 基础计算 | `calculator` | 常驻 |
| 文件系统（第 08 章） | `read`、`write`、`edit`、`apply_patch`、`grep`、`glob` | 常驻 |
| 命令与技能（第 09–10 章） | `shell`、`skill` | 常驻 |
| 联网能力（第 11 章） | `web_search`、`web_fetch` | 常驻 |
| 目标、清单与问答（第 12 章） | `get_goal`、`create_goal`、`update_goal`、`todo_write`、`ask_user_question` | 常驻 |
| PTC 代码执行（第 13 章） | `run_code` | 常驻 |
| 委派、控制与后台（第 13–14 章） | `subagent`、`subagent_fork`、`list_agents`、`wait_agent`、`send_message`、`interrupt_agent`、`job_output`、`job_list`、`job_kill`、`workflow` | 常驻 |
| 计划退出（第 12 章） | `exit_plan_mode` | 条件准入：`controller.ever_entered` |
| 团队任务板（第 14 章） | `team_task_create`、`team_task_list`、`team_task_get`、`team_task_update` | 条件准入：`board.enabled` |

一旦会话通过 `--team` 或 RPC 打开 Team 模式，4 个 `team_task_*` 工具和协作提示词就会在下一步自动显现；一旦进入过 Plan Mode，`exit_plan_mode` 也会自动进入本步 `ResolvedToolSet`。

## 分层配置（`Settings`）与外部入口（`--rpc` / `--session-id` / `--json`）

把智能体从自用脚本变成能被 IDE、CI 或其他服务集成的底座，离不开三项接口契约：

1. **三层配置合并与版本校验（`src/mini_harness/settings.py`）**：每个能力拥有独立命名空间（默认 `agent`），按 `defaults < base < user` 递归合并，支持从 `.mini-harness/settings.json` 加载用户覆写；读取返回不可变快照，更新必须带精确的 `expected_revision` 防止旧写入覆盖新设置。
2. **stdio JSON-RPC 2.0（`src/mini_harness/rpc.py`）**：通过 `--rpc` 启动，暴露 `settings.get`、`plan.set`、`team.set` 和 `agent.run` 四个方法。任何损坏的 JSON、非法 `id` 类型（如布尔值）、非有限数字（如 `NaN`）或工具内部错误都会被转换为标准 JSON-RPC 错误对象返回，绝不让服务进程崩溃。
3. **精准续跑与事件流（`src/mini_harness/__main__.py`）**：默认每次运行分配独立的 `session-<uuid>.jsonl` 避免互相覆盖；传入 `--session-id <id>` 时只沿用已存在的持久化日志，找不到该文件立刻报错退出（退出码 1），绝不静默开空会话假装续上了。传入 `--json` 时，运行器订阅已提交的 `Session` 事件，按行输出 `session`、`assistant`、`tool_call`、`tool_result` 与终态 `final` 事件，方便外部进程实时解析。

## 延伸：对照 DSH 官方源码

总装层对应官方的 [`packages/bundle/base/cordis.patch.yml`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/bundle/base/cordis.patch.yml)、[`packages/bundle/headless/cordis.patch.yml`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/bundle/headless/cordis.patch.yml) 与 [`packages/bundle/headless/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/bundle/headless/README.zh.md)，配置与 RPC 接口对应 [`packages/settings/settings/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/settings/settings/README.zh.md) 和 [`packages/api/gateway/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/api/gateway/README.zh.md)。官方用声明式 YAML patch 叠放 `web`、`headless`、`sdk`、`acp` 等多个 profile，并用自有协议 Typert 承载远程连接；但“把全部能力拆成 Provider/Consumer 挂到 Cordis 插件树、让主循环保持极薄”的核心骨架与本章完全一致。

## 动手试试

1. 用 `uv run mini-harness --json "计算 6 * 7"` 跑一次任务，从首行 JSON 里记下 `session_id`，再用 `uv run mini-harness --session-id <id> "把刚才的答案加上 8"` 续跑，然后打开 `.mini-harness/sessions/<id>.jsonl` 核对两轮对话如何接力写入同一份日志。
2. 不修改 `agent.py` 一行代码，仿照 `policies.py` 写一个全新的 `metrics_plugin`：通过 `ctx.on("llm/request", ...)` 和 `ctx.on("tools/result", ...)` 统计每次任务的模型调用耗时和工具成功率，挂进 `bundle.py` 后验证卸载时监听器是否自动清零。
3. 把第 07 章的摘要压缩模块接入第 16 章插件树：写一个 `compaction_plugin` 监听 `agent/prepare-request`，插在 `pruner_plugin` 之后——当剪枝旧工具结果后压力依然超过 80% 时，自动触发模型生成摘要检查点并继续执行。
