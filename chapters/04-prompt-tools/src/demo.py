"""第 04 章 demo：提示词组装、KV Cache 友好的时间提醒与条件工具准入。

运行（在项目根目录，需要 .env）：
    uv run python chapters/04-prompt-tools/src/demo.py
"""

from __future__ import annotations

import json

from agent import run_agent
from calculator import calculator
from client import DeepSeekClient, Tool
from prompt import PromptAssembler, format_time_context
from registry import ToolRegistry

exit_plan_mode = Tool(
    name="exit_plan_mode",
    description="提交计划并退出计划模式。",
    parameters={"type": "object", "properties": {"plan": {"type": "string"}}, "required": ["plan"]},
    execute=lambda args: f"计划已提交：{args['plan']}",
)


def main() -> None:
    assembler = PromptAssembler()
    assembler.section(
        "persona",
        "你是 {{name}}，一个数学助手。遇到算式先调用 calculator 计算，再给出回答。",
        order=0,
    )
    assembler.section("rules", "先给结论，再简述步骤。", order=100)

    registry = ToolRegistry()
    registry.register(calculator)
    registry.register(exit_plan_mode, when=lambda ctx: bool(ctx.get("plan_mode")))

    print("=== ① 固定系统提示词 + 尾部时间提醒（不破坏前缀缓存） ===")
    print(assembler.render(variables={"name": "小算"}))
    print("---")
    print(format_time_context(tz_name="Asia/Shanghai", elapsed_seconds=0))

    print()
    print("=== ② 条件工具准入（ResolvedToolSet） ===")
    normal_tools = registry.resolve({"plan_mode": False})
    plan_tools = registry.resolve({"plan_mode": True})
    print("普通模式可见工具:", [t.name for t in normal_tools.all()])
    print("计划模式可见工具:", [t.name for t in plan_tools.all()])
    is_error, blocked = normal_tools.execute("exit_plan_mode", '{"plan": "# 计划"}')
    print(f"普通模式强行调用 exit_plan_mode -> is_error={is_error}, {blocked}")

    print()
    print("=== ③ 模型侧工具说明书 ===")
    print(json.dumps(normal_tools.schemas(), ensure_ascii=False, indent=2))

    print()
    print("=== ④ 真实模型调用 ===")
    client = DeepSeekClient()
    session = run_agent(
        client,
        registry=registry,
        assembler=assembler,
        user_prompt="1+2*3 等于几？",
        max_steps=10,
        variables={"name": "小算"},
        step_context={"plan_mode": False},
        include_time_context=True,
    )
    for message in session.derive_messages():
        if message.role == "assistant" and message.content:
            print(f"  [assistant] {message.content}")


if __name__ == "__main__":
    main()
