"""第 14 章 demo：子智能体控制、后台任务与 Agent Teams 共享任务板。

运行（在项目根目录，需要 .env）：
    uv run python chapters/14-subagents-teams/src/demo.py
"""

from __future__ import annotations

import json
import time

from client import DeepSeekClient, Message, Tool
from jobs import LocalJobs
from session import Session
from subagent import SubagentManager, create_subagent_tool, run_subagents_parallel
from team import TeamTaskBoard


class ScriptedClient(DeepSeekClient):
    """本地演示用脚本客户端，无需网络请求。"""

    def __init__(self) -> None:
        self.api_key = "local-demo"

    def chat(
        self,
        messages: list[Message],
        tools: list[Tool] | None = None,
    ) -> Message:
        del tools
        return Message(role="assistant", content=f"已处理：{messages[-1].content}")


def run_local_lifecycles() -> None:
    print("=== ① fork + continuable + list_agents / wait_agent ===")
    parent = Session()
    parent.append("turn/start", {"turn": 1})
    parent.append("step/start", {"turn": 1, "step": 1})
    parent.record_system_prompt("你是父 Agent。", turn=1, step=1)
    parent.append("user/message", {"content": "已完成的父任务"})
    parent.append("step/end", {"turn": 1, "step": 1})
    parent.append("turn/end", {"turn": 1, "reason": "completed"})
    parent.append("turn/start", {"turn": 2})
    parent.append("user/message", {"content": "未完成轮次，不会进入 fork"})

    manager = SubagentManager(ScriptedClient(), "你是本地演示子 Agent。")
    child = manager.create(
        "root-1",
        parent_session=parent,
        fork=True,
        name="researcher",
        description="核对日志与接口边界",
    )
    future = child.submit_message("核对第一项")
    waited = manager.wait_agent("root-1", timeout_ms=2000, root_call_id="call-1")
    first = future.result()
    print(f"  wait_agent 唤醒: timed_out={waited.timed_out}, pending={waited.pending_count}")
    print(f"  list_agents: {[(e.name, e.status) for e in manager.list_agents('root-1')]}")
    print(f"  子智能体回复: {first.output}")
    manager.close()

    print()
    print("=== ② Agent Teams 共享任务板（CAS 版本、依赖图与写范围冲突提示） ===")
    root_session = Session()
    board = TeamTaskBoard(root_session, default_enabled=True)
    t1 = board.create_task(
        "补充补丁解析测试",
        "为四级容错匹配增加单元测试",
        owner="coder-a",
        write_scopes=("src/patch.py", "tests/"),
    )
    t2 = board.create_task(
        "整理集成验证",
        "在补丁解析测试通过后更新文档示例",
        blocked_by=(t1.id,),
        write_scopes=("tests/", "README.md"),
    )
    print(f"  {t1.id}: ready={t1.ready}, owner={t1.owner}")
    print(
        f"  {t2.id}: ready={t2.ready}（被 {t2.blocked_by} 阻塞）, "
        f"warnings={t2.write_scope_warnings}"
    )
    t1_done = board.update_task(t1.id, expected_revision=t1.revision, status="completed")
    t2_after = board.get_task(t2.id)
    print(f"  {t1_done.id} 完成后 -> {t2_after.id} ready={t2_after.ready}")
    # 从同一份 Session 重放任务板状态
    replayed = TeamTaskBoard.from_session(root_session)
    print(f"  重放任务板条目数: {len(replayed.list_tasks())}, enabled={replayed.enabled}")

    print()
    print("=== ③ Jobs：后台执行与首次终态 ===")
    jobs = LocalJobs(max_concurrency=2)
    job = jobs.start(
        "root-1", lambda cancelled: "后台任务已完成" if not cancelled.is_set() else ""
    )
    settled = jobs.wait("root-1", job.id, timeout=2)
    print(f"  {settled.id}: {settled.status}, output={settled.output}")
    jobs.close()


def main() -> None:
    run_local_lifecycles()

    client = DeepSeekClient()
    subagent_tool = create_subagent_tool(
        client, child_system_prompt="你是一个速算助手，直接给出答案。"
    )

    print()
    print("=== ④ 主 Agent 请求并行委派 ===")
    main_history: list[Message] = [
        Message(
            role="system",
            content=(
                "你是一个任务协调者。遇到多个独立子问题时，"
                "在同一轮里用 subagent 工具并行委派，拿到全部结果后再汇总回答。"
            ),
        ),
        Message(role="user", content="同时帮我算两件事：3+3 等于几？7*2 等于几？"),
    ]

    reply = client.chat(main_history, [subagent_tool])
    main_history.append(reply)
    for call in reply.tool_calls:
        print(f"  [主 Agent -> {call.name}] {call.arguments}")

    specs = [
        (json.loads(call.arguments)["task"], "你是一个速算助手，直接给出答案。")
        for call in reply.tool_calls
    ]
    started = time.monotonic()
    results = run_subagents_parallel(specs, client)
    elapsed = time.monotonic() - started
    for index, result in enumerate(results, start=1):
        print(f"  [子 Agent#{index}] {result.output} ({result.stop_reason})")
    print(f"  并行总耗时: {elapsed:.1f}s")

    for call, result in zip(reply.tool_calls, results, strict=True):
        main_history.append(
            Message(
                role="tool",
                content=f"[{result.stop_reason}]\n{result.output}",
                tool_call_id=call.id,
            )
        )
    final = client.chat(main_history, [subagent_tool])
    print(f"  [主 Agent 汇总] {final.content}")


if __name__ == "__main__":
    main()
