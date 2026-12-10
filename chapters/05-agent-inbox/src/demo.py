"""第 05 章 demo：多轮对话、收件箱队列与防死循环守卫。

运行（在项目根目录，需要 .env）：
    uv run python chapters/05-agent-inbox/src/demo.py
"""

from __future__ import annotations

from agent import Agent
from calculator import calculator
from client import DeepSeekClient
from guard import RepeatToolReminder
from prompt import PromptAssembler
from registry import ToolRegistry


def main() -> None:
    print("=== ① 防死循环守卫（repeat-tool-reminder） ===")
    guard = RepeatToolReminder(thresholds=(3, 5))
    samples = [
        ("grep", '{"pattern": "TODO", "path": "src"}'),
        ("todo_write", '{"items": []}'),  # 记账工具不打断计数链
        ("grep", '{"path": "src", "pattern": "TODO"}'),  # 键序不同仍视为相同调用
        ("grep", '{"pattern": "TODO", "path": "src"}'),  # 第 3 次：温和提醒
        ("grep", '{"pattern": "TODO", "path": "src"}'),  # 第 4 次：不重复刷屏
        ("grep", '{"pattern": "TODO", "path": "src"}'),  # 第 5 次：详细提醒
        ("wait_agent", '{"timeout_ms": 5000}'),  # 等待外部状态后清零计数
        ("grep", '{"pattern": "TODO", "path": "src"}'),
    ]
    for index, (name, raw_args) in enumerate(samples, start=1):
        reminder = guard.observe(name, raw_args)
        if reminder is not None:
            first_line = reminder.splitlines()[0]
            print(f"  第 {index} 次 {name}: 触发提醒 -> {first_line}")
        else:
            print(f"  第 {index} 次 {name}: 放行")

    assembler = PromptAssembler()
    assembler.section(
        "persona",
        "你是 {{name}}，一个数学助手。遇到算式先调用 calculator 计算，再基于结果回答。",
        order=0,
    )
    assembler.section("rules", "先给结论，再简述过程。", order=100)

    registry = ToolRegistry()
    registry.register(calculator)

    agent = Agent(
        DeepSeekClient(),
        registry,
        assembler,
        variables={"name": "小算"},
        repeat_reminder=RepeatToolReminder(),
    )

    print()
    print("=== ② 第 1 轮：问 1+2*3 ===")
    agent.followup("1+2*3 等于几？")
    agent.run()
    for message in agent.session.derive_messages():
        if message.role == "assistant" and message.content:
            print(f"  [assistant] {message.content}")

    print()
    print("=== ③ 第 2 轮：followup 再问 8/4（同一会话延续历史） ===")
    agent.followup("再帮我算 8/4")
    agent.run()
    for message in agent.session.derive_messages():
        if message.role == "assistant" and message.content:
            print(f"  [assistant] {message.content}")

    print()
    print("=== ④ 事件日志：两个轮次边界 ===")
    for event in agent.session.snapshot_events():
        marker = "  ← 轮次边界" if event.type in ("turn/start", "turn/end") else ""
        print(f"  #{event.seq:<2} {event.type:<20}{marker}")


if __name__ == "__main__":
    main()
