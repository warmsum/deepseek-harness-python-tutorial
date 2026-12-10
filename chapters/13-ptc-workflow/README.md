# 13｜程序化工具调用（PTC）与工作流

> 运行方式：本地演示 + DeepSeek API ｜ 源码目录：`chapters/13-ptc-workflow/src/`

先看一个日常开发里随处可见的批量操作：商品目录里有 20 件商品，你需要让智能体把所有 `category == "hardware"` 的商品挑出来并算出总价。

用第 02 章学过的传统 JSON 工具调用（Native Tool Calling），整个过程会显得非常别扭：模型先发一次 `list_items()` 拿回 20 个名字；接着发 20 个 `get_item()`，把 20 段完整 JSON 全倒进会话历史里，自己一行一行扫过去挑出硬件再心算求和。如果目录扩大到 200 件，光是把无用的中间数据塞进模型上下文就要白烧几万 token，来回往返好几步，还容易数漏。

换个角度想，程序员干这件事只需要 6 行 Python：写一个 `for` 循环在本地查完、过滤、累加，最后只把总价打印出来。**程序化工具调用（PTC，Programmatic Tool Calling）** 就是把这种能力交回给模型——不再把一堆底层工具的 JSON Schema 全暴露给模型逐个来回点，而是只暴露一个保留工具 `run_code`，把底层工具作为绑定函数注入一个持久化代码环境。模型写一小段代码，一次就把循环、条件筛选、数据聚合全跑完；中间数据留在代码运行时的内存里，只有最终要看的结果才进入对话历史。

## 运行这一章

```bash
uv run python chapters/13-ptc-workflow/src/demo.py
```

脚本前半段完全在本地确定性跑通四件事：单次 `run_code` 完成 6 次底层绑定调用并求和、第二次 `run_code` 直接读取上次留下的顶层变量、直接调用被隐藏底层工具名被 `UNKNOWN_TOOL` 拦下，以及基于同一套运行时的临时作用域工作流；后半段驱动真实 DeepSeek 模型自己写代码筛选并汇总：

```text
=== ① PTC 单次 run_code 批量循环 + 持久化作用域 ===
  第 1 次 run_code（内部子调用 6 次）:
  硬件清单: [{"name": "keyboard", "price": 299}, {"name": "monitor", "price": 1499}, {"name": "mouse", "price": 129}]
1927
  第 2 次 run_code 直接复用上次留下的 total 计算九折 -> 1734.3

=== ② 直接调用被隐藏的底层工具名 -> UNKNOWN_TOOL ===
  is_error=True: [UNKNOWN_TOOL] 工具 'get_item' 不可直接调用；当前模式只允许直接调用: run_code

=== ③ 基于 PTC 临时作用域的 WorkflowEngine（不污染主 REPL） ===
  workflow 结果（调用 3 次子任务）: ["完成[总结 Session]", "完成[总结 Spill]", "完成[总结 PTC]"]
  主 REPL 访问 wf_local（已隔离）-> is_error=True: [CODE_RUN_FAILED] NameError: name 'wf_local' is not defined
```

## Native vs PTC：两种工具呈现范式

DeepSeek Harness 在 `dsh-v0.2` 里把工具注册表拆成了两条并列实现——`tool-registry-native` 和 `tool-registry-ptc`。它们共享同一套工具定义与执行策略，区别只在于怎样把能力交给模型：

| 对比维度 | Native（传统 JSON 调用） | PTC（程序化工具调用） |
| --- | --- | --- |
| 模型看到的工具 | 每个底层工具各占一份 JSON Schema | 只看到保留的 `run_code`（说明书列出绑定函数签名） |
| 批处理与过滤 | 依赖模型多轮反复发起 `tool_calls` | 用代码里的 `for` / `if` / 列表推导一步跑完 |
| 中间结果去向 | 全部写成 `tool/result` 挤占上下文窗口 | 留在 REPL 作用域，只有最后表达式或 `inspect()` 输出给模型 |
| 跨步状态复用 | 只能靠模型重读历史上下文 | 持久化 Scoped REPL 自动保留顶层变量 |

## 持久化 Scoped REPL：`ScopedPythonRepl`

官方在 `dsh-v0.2.2-rc.5` 将 PTC 运行时的默认模式定为持久化 **Scoped REPL**。打开 `src/ptc.py`，`ScopedPythonRepl.execute()` 用不到 90 行 Python 精准表达了它的四条契约：

```python
tree = ast.parse(code, mode="exec")
_reject_top_level_return(tree)  # 拒绝顶层 return

env: dict[str, Any] = {} if ephemeral else self._scope
env["__builtins__"] = _SAFE_BUILTINS
env["inspect"] = inspect
env.update(bindings)

last_expr: ast.Expression | None = None
if tree.body and isinstance(tree.body[-1], ast.Expr):
    expr_stmt = tree.body.pop()
    last_expr = ast.Expression(body=expr_stmt.value)
    ast.fix_missing_locations(last_expr)

if tree.body:
    exec(compile(tree, "<ptc>", "exec"), env, env)
final_value = eval(compile(last_expr, "<ptc>", "eval"), env, env) if last_expr else None
```

仔细看这四处设计：

1. **顶层变量跨调用存活**：`ephemeral=False` 时，代码在持久字典 `self._scope` 中执行。运行结束时清理掉每次临时注入的绑定键，但模型自己算出来的 `hardware`、`total` 等变量完好保留，下一轮 `run_code` 直接就能接着算。
2. **禁止顶层 `return`，最后一条表达式即返回值**：通过 AST 拆出末尾的 `ast.Expr` 单独 `eval()`，再加上代码里显式调 `inspect(...)` 打印的中间观察，拼成最终返回文本。这让代码读起来像真正的交互式笔记本。
3. **受限内置函数与失败诊断**：代码只能使用白名单内置函数 `_SAFE_BUILTINS`，执行中途抛错时保留此前已经 `inspect()` 出的部分输出，连同异常类型一起包成 `[CODE_RUN_FAILED]` 返回给模型修正。
4. **输出截断提醒**：一旦输出超过 `max_output_chars`，截断正文并标记 `output_truncated=True`，明确提示模型先查看当前变量状态，不要盲目把已经产生副作用的代码重跑一遍。

## `PtcToolRegistry`：拒绝直调，且子调用全留痕

把底层工具藏在 `run_code` 背后之后，注册表必须守住两条纪律：

- **声明与可直接调用集合严格一致**：`dispatch_model_call()` 只接受 `tool_name == "run_code"`。如果模型凭习惯直接发了一条 `get_item` 工具调用，分发器立刻返回 `[UNKNOWN_TOOL]`，把底层工具从直接调用路径彻底封死。
- **每次绑定调用都落 `tool/ptc-dispatch` 事件**：注入 REPL 的并不是赤裸的 `tool.execute`，而是一层受管包装器——每次代码里调用 `get_item(name=...)`，包装器先自动反序列化 JSON 结果让代码直接拿到 Python 字典/列表，同时生成 `<parent_call_id>:ptc:<n>` 编号并往 `Session` 写入一条 `tool/ptc-dispatch` 审计事件：

```python
sub_call_id = f"{parent_call_id}:ptc:{counter}"
session.append(
    "tool/ptc-dispatch",
    {
        "root_call_id": parent_call_id,
        "parent_call_id": parent_call_id,
        "sub_call_id": sub_call_id,
        "name": tool.name,
        "arguments": kwargs,
        "content": raw_result,
        "is_error": is_error,
    },
)
```

这样既让模型享受到写代码批处理的效率，又不丢失任何一条工具调用日志。

## 工作流引擎收口到 PTC：`WorkflowEngine`

早期版本的 DSH 单独维护了一套基于 Worker 线程的工作流包；在 `dsh-v0.2` 中，官方移除了旧的 `workflow-worker-thread`，把工作流统一收口到 PTC 运行时上（`workflow-ptc`）。

`src/workflow.py` 展示了这种收口带来的极简结构：`WorkflowEngine.run()` 直接复用同一个 `ScopedPythonRepl`，只是传入 **`ephemeral=True`** 在临时字典里跑工作流脚本，并注入三个编排原语：

- `parallel(items, fn)`：通过线程池并发处理条目，受 `max_concurrency` 和 `max_items_per_call` 双重约束；
- `pipeline(items, fn, initial=None)`：按序把上一步结果喂给下一步做归约；
- `agent(task)`：派发子任务，强制执行 `max_total_agents` 上限；普通子任务失败时向脚本返回 `None` 而不是直接炸掉整条工作流，让脚本自己决定跳过还是汇总。

因为跑在临时作用域里，工作流里的局部变量 `wf_local` 执行完就地回收，绝不会串味污染主 Agent 的持久化 REPL。

## 延伸：对照 DSH 官方源码

这一章对应官方三个新核心包：[`packages/core/tool-registry-ptc/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/tool-registry-ptc/README.zh.md) 实现 `run_code` 呈现、类型化 SDK 绑定与共享工具流水线，[`packages/ptc-runtime/ptc-runtime-node/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/ptc-runtime/ptc-runtime-node/README.zh.md) 用独立 Node 子进程承载持久化 TypeScript Scoped REPL 并施加进程级沙箱与内存/超时上限，[`packages/workflow/workflow-ptc/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/workflow/workflow-ptc/README.zh.md) 在同一运行时上执行顶层 `await` 工作流脚本。

## 动手试试

1. 在 `src/demo.py` 的本地演示中故意给 `execute_program()` 传一段包含顶层 `return total` 的代码，确认 `ScopedPythonRepl` 抛出 `[CODE_RUN_FAILED]`，再改成末尾表达式验证通过。
2. 给 `build_ptc_registry()` 新增一个绑定工具 `apply_discount(price, rate)`，让真实 DeepSeek 模型在一次 `run_code` 里把全部硬件打 85 折、按折后价降序排列并输出明细，数一数产生了几条 `tool/ptc-dispatch` 事件、模型一共走了几步。
3. 思考一个架构取舍：既然 PTC 这么省上下文和轮数，为什么 DSH 依然把 `tool-registry-native` 作为默认模式、而把 `tool-registry-ptc` 做成可切换选项？分别举一个 Native 更顺手、一个 PTC 优势压倒性的场景。
