# 04｜提示词组装、KV Cache 与条件工具

> 运行方式：连接 DeepSeek API ｜ 源码目录：`chapters/04-prompt-tools/src/`

如果智能体只有两三个固定工具，把系统提示词写成一段多行字符串、工具塞进一个列表就能凑合。但当系统陆续长出文件读写、终端审批、计划模式、子智能体和团队任务板以后，两类隐蔽问题立刻会把朴素写法拖垮。

第一类问题出在提示词稳定性与缓存成本上。系统提示词不再属于某一个模块，人设、输出规范、工作区边界、技能菜单各自贡献一段。如果大家都去拼同一个字符串，最终顺序会随模块加载顺序漂移；更致命的是，不少人习惯在系统提示词开头写一句“当前时间：`2026-12-09 14:32:18`”。表面看很贴心，实际上每一秒发出去的请求前缀都变了，导致模型服务端的 **KV Cache（前缀键值缓存）** 次次击穿——成千上万 token 的前缀每一步都要重算一遍，延迟和费用双双飙升。

第二类问题出在工具的动态可见性上。工具涨到几十个时，很多工具只在特定状态下才有意义。比如 `exit_plan_mode`，如果用户压根没进入计划模式，把它暴露在 `tools` 列表里只会诱惑模型误调。但如果允许外围模块在组装提示词时随手去删改共享的工具列表，又极易出现“发给模型的声明里隐藏了工具 A，本地分发器却还能执行工具 A”的割裂。

这一章用三套互相配合的机制把这两个问题一起解决：按 `(order, name)` 确定性拼接的 `PromptAssembler`、把易变时间放到对话尾部的 `format_time_context()`，以及按步冻结的条件工具准入（`when` + `ResolvedToolSet`）。

## 运行这一章

```bash
uv run python chapters/04-prompt-tools/src/demo.py
```

脚本会先在本地展示三件事——稳定系统提示词配尾部时间提醒、普通模式与计划模式下 `ResolvedToolSet` 自动增减工具（且普通模式强行调用 `exit_plan_mode` 返回 `UNKNOWN_TOOL`）、模型侧工具说明书投影——再发起一次真实 DeepSeek 对话：

```text
=== ① 固定系统提示词 + 尾部时间提醒（不破坏前缀缓存） ===
你是 小算，一个数学助手。遇到算式先调用 calculator 计算，再给出回答。

先给结论，再简述步骤。
---
Current time: 2026-12-09 14:30:00 (Asia/Shanghai)
Elapsed since previous visible message: 0s

=== ② 条件工具准入（ResolvedToolSet） ===
普通模式可见工具: ['calculator']
计划模式可见工具: ['calculator', 'exit_plan_mode']
普通模式强行调用 exit_plan_mode -> is_error=True, [UNKNOWN_TOOL] 工具 'exit_plan_mode' 在当前步骤未注册或未准入
```

## 确定性提示词组装与尾部时钟提醒

打开 `src/prompt.py`，`PromptAssembler` 把“贡献段落”和“拼接渲染”拆成两步。每个模块用 `section(name, text, order)` 注册自己的段落，禁止重名覆盖；用 `variable(name, provider)` 注册运行时变量。渲染时严格按 `(order, name)` 排序，再统一替换 `{{变量}}` 占位符，并检查是否残留未注册的变量名：

```python
def render(self, variables: dict[str, str] | None = None) -> str:
    ordered = sorted(self._sections, key=lambda s: (s.order, s.name))
    text = "\n\n".join(section.text for section in ordered)
    resolved = {name: provider() for name, provider in self._variables.items()}
    resolved.update(variables or {})
    for name, value in resolved.items():
        text = text.replace("{" + name + "}", value)
    unresolved = sorted(set(re.findall(r"{([a-zA-Z_][a-zA-Z0-9_]*)}", text)))
    if unresolved:
        raise KeyError(f"未注册的提示词变量: {', '.join(unresolved)}")
    return text
```

因为排序键完全由 `(order, name)` 决定，同一组段落无论按什么先后顺序注册，渲染结果在字节级都完全一致。这让请求最头部的系统提示词保持纹丝不动。

而像“当前时间、时区、距上条消息经过了多少秒”这类必然会变化的上下文，`src/prompt.py` 提供了独立的 `format_time_context()`。在 `src/agent.py` 里，它被作为一条带 `source={"kind": "time-context"}` 的消息追加到对话尾部，而不是塞进系统提示词开头——前面的系统提示词和历史对话一字未变，KV Cache 前缀继续命中。

## 步骤级条件工具准入：`when` + `ResolvedToolSet`

在 `src/registry.py` 里，注册工具时可以附带一个条件判断回调 `when(step_context) -> bool`：

```python
registry = ToolRegistry()
registry.register(calculator)
registry.register(exit_plan_mode, when=lambda ctx: bool(ctx.get("plan_mode")))
```

每个步骤开始前，主循环先调用 `registry.resolve(step_context)`，按工具名称排序逐一求值 `when` 条件，产出一份冻结的 `ResolvedToolSet`：

```python
def resolve(self, context: Mapping[str, Any] | None = None) -> ResolvedToolSet:
    step_ctx: Mapping[str, Any] = context if context is not None else {}
    admitted: list[Tool] = []
    for name in sorted(self._entries):
        entry = self._entries[name]
        if entry.when is None:
            admitted.append(entry.tool)
            continue
        try:
            enabled = bool(entry.when(step_ctx))
        except Exception as error:
            raise ToolActivationError(
                f'条件工具 "{name}" 准入检查失败: {error}'
            ) from error
        if enabled:
            admitted.append(entry.tool)
    return ResolvedToolSet(tuple(admitted))
```

这份快照在同一 step 内一举守住三条关键不变量：

1. **声明与可执行集合严格一致**：发给模型和写入 `request/header` 的 schema 来自 `tool_set.schemas()`；模型返回 `tool_calls` 后，本地分发也只走 `tool_set.execute()`。如果模型硬调了一个当前步没准入的工具，`execute()` 直接返回 `[UNKNOWN_TOOL]`，绝不执行底层函数。
2. **工具排序固定**：`sorted(self._entries)` 保证每次请求里的 `tools` 数组顺序稳定，不会因为字典插入顺序不同打碎 KV Cache。
3. **条件求值出错立即显式失败**：如果某个工具的 `when` 回调抛异常，`resolve()` 抛出带 `code="TOOL_ACTIVATION_FAILED"` 的 `ToolActivationError`，在发模型请求之前就终止本轮并记入 `turn/end (reason="error")`，绝不带着残缺工具集偷偷往下跑。

## 请求头指纹去重

`src/agent.py` 在每个 step 拼出 `header = {"config": ..., "tools": schemas}` 后，会计算一份键排序后的 JSON 指纹。如果指纹和上一步完全一致且日志表层没被替换，就不会重复写入多余的 `request/header`；一旦条件工具集合在某一步发生变化（比如进入计划模式后多出了 `exit_plan_mode`），指纹立刻变化，日志会自动记一条 `reason="changed"` 的请求头，精确留下工具变更的历史坐标。

## 延伸：对照 DSH 官方源码

这一章对应官方三个包：[`packages/core/system-prompt/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/system-prompt/README.zh.md) 管理有序提示词段，[`packages/context/time-context/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/context/time-context/README.zh.md) 实现按刷新间隔追加的时钟提醒，[`packages/core/tools/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/tools/README.zh.md) 定义了步骤级 `when` 准入与 `ResolvedToolSet`（在官方 `dsh-v0.2.1-rc.2` 之后，工具过滤完全从提示词组装事件里剥离，统一收敛到工具注册表）。

## 动手试试

1. 在 `src/demo.py` 中给 `calculator` 也加上 `when=lambda ctx: bool(ctx.get("allow_math", True))`，分别用 `allow_math=True` 和 `allow_math=False` 跑一遍 `run_agent()`，对比两次事件日志里的 `request/header` 与模型行为。
2. 注册一个 `when` 回调里直接 `raise RuntimeError("配置读取失败")` 的工具，调用 `run_agent()`，检查日志里是否未发出任何模型请求就以 `turn/end (reason="error")` 干净闭合。
3. 思考 KV Cache 的一个微妙问题：为什么官方在计划模式下把 `exit_plan_mode` 的条件设成“会话首次进入计划模式后就一直保留声明”，而不是退出计划模式后又把它从 `tools` 数组里删掉？结合请求前缀缓存的命中条件分析原因。
