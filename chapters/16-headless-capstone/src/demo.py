"""第 16 章 demo：完整插件化 mini-harness 装配与端到端运行。

运行（在项目根目录，需要 .env）：
    uv run python chapters/16-headless-capstone/src/demo.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from mini_harness.__main__ import build_agent, run_task
from mini_harness.persistence import JsonlStore


def main() -> None:
    print("=== ① 完整插件树装配自检 ===")
    probe = build_agent(enable_console_questions=False)
    try:
        active_fibers = sum(1 for h in probe.context.handles if h.state == "active")
        print(f"  活动插件句柄: {active_fibers}")
        print(f"  注册服务数量: {len(probe.context.service_names)}")
        print(
            f"  已注册工具: {len(probe.tool_names)} 个"
            f"（普通首步准入 {len(probe.active_tool_names)} 个，其余按 Plan/Team 条件激活）"
        )
    finally:
        probe.close()

    print()
    print("=== ② 运行真实任务并落盘 ===")
    with tempfile.TemporaryDirectory() as tmp:
        session_file = str(Path(tmp) / "session.jsonl")
        final_text, completed = run_task("1+2*3 等于几？", session_file=session_file)
        print(f"  [stdout] {final_text}")
        print(f"  [exit] {'0（正常完成）' if completed else '1（异常）'}")

        print()
        print("=== ③ 从磁盘读回持久化日志 ===")
        loaded = JsonlStore(session_file).load()
        print(f"  读回 {len(loaded.snapshot_events())} 条事件")


if __name__ == "__main__":
    main()
