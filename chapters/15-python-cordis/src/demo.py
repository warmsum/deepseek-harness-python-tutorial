"""第 15 章 demo：手写 mini-cordis 插件内核（纯本地运行）。

运行（在项目根目录，无需 API Key）：
    uv run python chapters/15-python-cordis/src/demo.py
"""

from __future__ import annotations

from typing import Any

from context import Context, Disposer, depends


def llm_provider(ctx: Context, _config: Any) -> Disposer:
    ctx.provide("llm", {"provider": "deepseek-official", "model": "deepseek-flash"})
    print("  [llm] 服务已就绪")
    return lambda: print("  [llm] 服务已卸载")


def tools_provider(ctx: Context, version: str = "v1") -> Disposer:
    ctx.provide("tools", {"calculator": version})
    print(f"  [tools] 服务已就绪 ({version})")
    return lambda: print(f"  [tools] 服务已卸载 ({version})")


@depends("llm", "tools")
def agent_consumer(ctx: Context, _config: Any) -> Disposer:
    print(f"  [agent] 启动！llm={ctx.llm} tools={ctx.tools}")
    return lambda: print("  [agent] 停止并释放资源")


def undeclared_consumer(ctx: Context, _config: Any) -> None:
    _ = ctx.llm


def main() -> None:
    ctx = Context()

    print("=== ① 依赖未齐先 pending，服务后到自动启动 ===")
    agent = ctx.plugin(agent_consumer)
    print(f"  agent 当前状态: {agent.state}")
    ctx.plugin(llm_provider)
    print(f"  装完 llm 后 agent 状态: {agent.state}")
    tools_v1 = ctx.plugin(tools_provider, "v1")
    print(f"  装完 tools 后 agent 状态: {agent.state}")

    print()
    print("=== ② 未声明 inject 直接读取服务 -> 立刻报错 ===")
    try:
        ctx.plugin(undeclared_consumer)
    except AttributeError as error:
        print(f"  捕获 AttributeError: {error}")

    print()
    print("=== ③ 热替换 Provider：卸载旧版 -> agent 回退 pending -> 安装新版自动重启 ===")
    tools_v1.dispose()
    print(f"  卸载 tools v1 后 agent 状态: {agent.state}")
    ctx.plugin(tools_provider, "v2")
    print(f"  安装 tools v2 后 agent 状态: {agent.state}")

    print()
    print("=== ④ Waterfall 拦截链：审计 + 权限否决 ===")

    def audit_plugin(c: Context, _cfg: Any) -> None:
        def on_tool(name: str, args: dict[str, Any], nxt: Any) -> str:
            print(f"  [audit] 调用前: {name}({args})")
            out = str(nxt())
            print(f"  [audit] 调用后: {out}")
            return out

        c.on("tool/execute", on_tool)

    def guard_plugin(c: Context, _cfg: Any) -> None:
        def on_tool(name: str, args: dict[str, Any], nxt: Any) -> str:
            if name == "shell" and "rm" in str(args.get("cmd", "")):
                return "[DENIED] 拦截高危命令"
            return str(nxt())

        c.on("tool/execute", on_tool)

    ctx.plugin(audit_plugin)
    ctx.plugin(guard_plugin)
    print("  安全调用:", ctx.waterfall("tool/execute", "calculator", {"expr": "1+2"}, lambda n, a: f"exec:{n}"))
    print("  危险调用:", ctx.waterfall("tool/execute", "shell", {"cmd": "rm -rf /"}, lambda n, a: f"exec:{n}"))

    print()
    print("=== ⑤ emit() 错误隔离：单个监听器崩溃不阻断后续监听器 ===")
    seen: list[str] = []
    ctx.on("tick", lambda v: (_ for _ in ()).throw(RuntimeError(f"bad:{v}")))
    ctx.on("tick", lambda v: seen.append(f"second:{v}"))
    try:
        ctx.emit("tick", 1)
    except ExceptionGroup as eg:
        print(f"  汇总异常数量: {len(eg.exceptions)}, 后续监听器仍执行: {seen}")

    print()
    print("=== ⑥ 活跃分发中注销监听器：同一次分发立刻跳过 ===")
    fired: list[str] = []
    off_second: Disposer | None = None

    def first_listener() -> None:
        fired.append("first")
        if off_second is not None:
            off_second()

    ctx.on("ping", first_listener)
    off_second = ctx.on("ping", lambda: fired.append("second"))
    ctx.emit("ping")
    print(f"  实际触发列表（second 已被跳过）: {fired}")

    print()
    print("=== ⑦ 根 Context 逆序级联清理 ===")
    ctx.dispose_all()


if __name__ == "__main__":
    main()
