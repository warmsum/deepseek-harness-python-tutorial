# 15｜手写 mini-Cordis 插件内核

> 运行方式：纯本地运行，无需 API Key ｜ 源码目录：`chapters/15-python-cordis/src/`

走到第 15 章，你已经把现代 Agent Harness 的全部核心器官亲手造了个遍：流式客户端、工具注册表、事件溯源会话、条件工具准入、多轮收件箱、防死循环守卫、持久化检查点、上下文剪枝与按 token 外存、文件系统与补丁、命令审批、技能目录、联网搜索、计划/目标/清单、PTC 运行时、子智能体与团队任务板。

现在面临一个非常真实的架构难题：如果把前面 14 章写出的二三十个组件全硬编码塞进一个 `Agent.__init__()` 里，会发生什么？

- 构造器参数会膨胀到三十多项，任何一个环节改动都要开膛破肚动主循环；
- 写单测时想换一个假的 LLM 客户端、或者想关闭某个策略插件，不得不拉扯一堆耦合代码；
- 进程结束或热替换组件时，事件监听器、提示词段落、工具注册表条目、后台线程池和 PTC 运行时只要漏清理一条，就会留下内存泄漏和幽灵回调。

DeepSeek Harness 用来根治这种耦合的底层框架是 [Cordis](https://github.com/cordiverse/cordis)，核心哲学只有五个字：**一切皆插件**。内核本身不认识大模型、不知道什么叫文件读写，它只管三件事：插件生命周期、服务依赖注入、事件分发与可逆清理。这一章不调任何网络接口，我们用不到 280 行纯 Python 写出完整的 `mini-cordis` 内核。

## 运行这一章

```bash
uv run python chapters/15-python-cordis/src/demo.py
```

一次运行就能看到七项核心机制的实际行为：

```text
=== ① 依赖未齐先 pending，服务后到自动启动 ===
  agent 当前状态: pending
  [llm] 服务已就绪
  装完 llm 后 agent 状态: pending
  [agent] 启动！llm={'provider': 'deepseek-official', 'model': 'deepseek-flash'} tools={'calculator': 'v1'}
  [tools] 服务已就绪 (v1)
  装完 tools 后 agent 状态: active

=== ② 未声明 inject 直接读取服务 -> 立刻报错 ===
  捕获 AttributeError: 读取服务 "llm" 前必须在 inject 里声明

=== ③ 热替换 Provider：卸载旧版 -> agent 回退 pending -> 安装新版自动重启 ===
  [tools] 服务已卸载 (v1)
  [agent] 停止并释放资源
  卸载 tools v1 后 agent 状态: pending
  [agent] 启动！llm={'provider': 'deepseek-official', 'model': 'deepseek-flash'} tools={'calculator': 'v2'}
  [tools] 服务已就绪 (v2)
  安装 tools v2 后 agent 状态: active

=== ④ Waterfall 拦截链：审计 + 权限否决 ===
  [audit] 调用前: calculator({'expr': '1+2'})
  [audit] 调用后: exec:calculator
  安全调用: exec:calculator
  [audit] 调用前: shell({'cmd': 'rm -rf /'})
  [audit] 调用后: [DENIED] 拦截高危命令
  危险调用: [DENIED] 拦截高危命令

=== ⑤ emit() 错误隔离：单个监听器崩溃不阻断后续监听器 ===
  汇总异常数量: 1, 后续监听器仍执行: ['second:1']

=== ⑥ 活跃分发中注销监听器：同一次分发立刻跳过 ===
  实际触发列表（second 已被跳过）: ['first']

=== ⑦ 根 Context 逆序级联清理 ===
  [tools] 服务已卸载 (v2)
  [agent] 停止并释放资源
  [llm] 服务已卸载
```

## 三层架构分工：Definition / Provider / Consumer

在 Cordis 的世界里，任何一项能力都拆成三层：

- **服务定义（Service Definition）**：约定稳定的服务名和接口形状（例如 `llm`、`tools`、`filesystem`）；
- **服务提供者（Provider）**：负责实现具体能力并调用 `ctx.provide(name, impl)` 注册进环境，可以随时整体替换；
- **服务使用者（Consumer）**：用 `@depends("llm", "tools")` 声明依赖，把服务接到模型工具、提示词段落或事件管道上。

这里有一条至关重要的区分：**一切皆插件，不等于一切皆模型工具**。`apply_patch`、`skill`、`run_code` 是插件向模型注册的工具；而 `retry`、`checkpoint`、`pruner`、`spill`、`repeat-tool-reminder`、`session` 同样是平等的插件，但它们只在内部通过服务和事件协作，绝不会出现在模型的 `tools` 清单里。

## 句柄状态机、逆序清理与依赖重算

打开 `src/context.py`，每次调用 `ctx.plugin(fn, config)` 都会创建一个 `PluginHandle`，经历四种清晰状态：

```mermaid
stateDiagram-v2
    [*] --> pending: 安装句柄
    pending --> active: 依赖齐全且执行成功
    pending --> failed: 初始化抛错并回滚已注册资源
    active --> pending: 上游依赖被卸载或替换
    active --> disposed: dispose() 逆序释放全部资源
    failed --> [*]
```

核心驱动力是 `_recheck()` 的依赖签名（epoch）机制：

```python
def _recheck(self) -> None:
    if self.state in {"disposed", "failed"}:
        return
    resolved: dict[str, object] = {}
    tokens: list[str] = []
    for name in self.inject:
        impl = self._ctx._services.get(name)
        if impl is not None:
            resolved[name] = impl[0]
            tokens.append(f"{name}={impl[1]}:{impl[2]}")
        else:
            tokens.append(f"{name}=-")
    epoch = ",".join(tokens)
    if epoch == self._epoch:
        return
    self._epoch = epoch

    if self.state == "active":
        self._unload()  # 依赖版本变化 -> 先彻底清理旧状态

    if any(name not in resolved for name in self.inject):
        self.state = "pending"
    else:
        self._store = resolved
        self._run()
```

把这段代码和其余两个部件放在一起看，就能明白整个插件树为什么丝滑且安全：

1. **资源与句柄强绑定**：插件执行期间通过 `ctx.provide()`、`ctx.on()`、`ctx.effect()` 注册的任何副作用、以及子插件的 `dispose()`，都会自动收进当前 `PluginHandle._disposers`。卸载或初始化失败时按**逆序（LIFO）**逐个调用清理函数，且由 `_once()` 包装保证每个清理函数至多执行一次。
2. **`__getattr__` 严格代理**：插件必须先通过 `@depends("llm")` 声明依赖，依赖就绪后服务会被快照进 `handle._store`。如果插件没声明就直接读 `ctx.llm`，`Context.__getattr__` 会立刻抛 `AttributeError('读取服务 "llm" 前必须在 inject 里声明')`——把“靠凑巧先加载而隐式成立的依赖”直接暴露在开发期。

## Waterfall 与 `dsh-v0.2.3` 的两条事件健壮性保证

除了同步通知 `emit()`，Cordis 还提供顺序拦截链 `waterfall()`：每个监听器接收 `(*args, next_fn)`，调用 `next_fn()` 继续把请求传给内层并可以对返回值做后置改写；不调用 `next_fn()` 就当场否决（正如上面示例里 `guard_plugin` 拦下 `rm -rf /`，同时外层的 `audit_plugin` 依然能记录到 `[DENIED]`）。

对应官方 `dsh-v0.2.3-alpha.3` 同步上游 Cordis 的两项关键修复，我们的事件总线内置了 `_ListenerRecord(fn, active=True)` 并实现两条强语义：

```python
def emit(self, event: str, *args: Any) -> None:
    errors: list[Exception] = []
    for record in list(self._root_context()._listeners.get(event, [])):
        if not record.active:
            continue
        try:
            record.fn(*args)
        except Exception as error:
            errors.append(error)
    if errors:
        raise ExceptionGroup(
            f'one or more listeners of event "{event}" failed', errors
        )
```

- **`emit()` 隔离单监听器错误**：第 1 个监听器抛异常时，不再把排在后面的第 2、第 3 个监听器一起掐断；所有活跃监听器都会执行完毕，最后把收集到的异常汇总为一个 Python 3.11+ 的 `ExceptionGroup` 抛出（对应 TypeScript 的 `AggregateError`）。
- **活跃分发中注销的监听器立即跳过**：注销监听器时立刻将 `record.active = False`。如果在一次 `emit()` 或 `waterfall()` 遍历途中，前面的监听器把后面的监听器注销了（或者 `dispose()` 了它所属的插件），同一次分发轮到它时直接跳过，在 `waterfall` 中无缝顺延到下一个存活监听器。

## 延伸：对照 DSH 官方源码

这一章精准映射 DeepSeek Harness 内置的 Cordis 内核源码：[`vendor/cordis/src/context.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/vendor/cordis/src/context.ts)、[`vendor/cordis/src/fiber.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/vendor/cordis/src/fiber.ts)、[`vendor/cordis/src/reflect.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/vendor/cordis/src/reflect.ts) 和 [`vendor/cordis/src/events.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/vendor/cordis/src/events.ts)。官方 TypeScript 版本还支持异步插件、基于 YAML patch 的声明式组合树、HMR 热重载和隔离作用域（isolate）；我们的同步 Python 内核已经足够在下一章把全部 14 章能力组装成一个真正的插件化命令行智能体。

## 动手试试

1. 在 `src/demo.py` 的 `audit_plugin` 和 `guard_plugin` 之间插入第三个插件 `rewrite_plugin`，在 `waterfall` 里把 `calculator` 的 `expr` 参数自动包上一层括号后再调 `nxt(name, new_args)`，观察参数如何沿链向下改写、结果如何沿链向上回传。
2. 写一个故障插件：它先调用 `ctx.provide("broken_svc", 123)` 并注册一个事件监听器，紧接着故意 `raise RuntimeError("boom")`。捕获异常后检查 `ctx.get("broken_svc")` 是否为 `None`，验证初始化失败是否触发了完整的自动回滚。
3. 在 `waterfall` 的第一个监听器里先调用第二个监听器的 disposer，再调用 `nxt()`，确认链条会跳过被移除的第二个监听器直接把参数送进最终执行器。
