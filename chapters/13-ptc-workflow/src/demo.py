"""第 13 章 demo：程序化工具调用（PTC）与基于 PTC 的工作流编排。

运行（在项目根目录，需要 .env）：
    uv run python chapters/13-ptc-workflow/src/demo.py
"""

from __future__ import annotations

import json
from typing import Any

from client import DeepSeekClient, Message, Tool
from ptc import PtcToolRegistry, ScopedPythonRepl
from session import Session
from workflow import WorkflowEngine, WorkflowMeta

CATALOG: dict[str, dict[str, Any]] = {
    "keyboard": {"price": 299, "category": "hardware"},
    "mouse": {"price": 129, "category": "hardware"},
    "monitor": {"price": 1499, "category": "hardware"},
    "book": {"price": 68, "category": "books"},
    "notebook": {"price": 25, "category": "stationery"},
}


def build_ptc_registry() -> PtcToolRegistry:
    registry = PtcToolRegistry(ScopedPythonRepl())
    registry.bind(
        Tool(
            name="list_items",
            description="返回商品目录中的所有商品名称列表（无参数）",
            parameters={"type": "object", "properties": {}},
            execute=lambda _args: json.dumps(sorted(CATALOG), ensure_ascii=False),
        )
    )
    registry.bind(
        Tool(
            name="get_item",
            description="按名称查询商品，返回含 price 和 category 字段的字典",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            execute=lambda args: json.dumps(
                CATALOG[str(args["name"])], ensure_ascii=False
            ),
        )
    )
    return registry


def run_local_ptc_and_workflow() -> None:
    session = Session()
    registry = build_ptc_registry()

    print("=== ① PTC 单次 run_code 批量循环 + 持久化作用域 ===")
    step1 = registry.execute_program(
        "names = list_items()\n"
        "hardware = []\n"
        "for name in names:\n"
        "    info = get_item(name=name)\n"
        "    if info['category'] == 'hardware':\n"
        "        hardware.append({'name': name, 'price': info['price']})\n"
        "total = sum(item['price'] for item in hardware)\n"
        "inspect('硬件清单:', hardware)\n"
        "total",
        parent_call_id="call_demo_1",
        session=session,
    )
    print(f"  第 1 次 run_code（内部子调用 {step1.sub_calls} 次）:\n  {step1.output}")

    step2 = registry.execute_program(
        "round(total * 0.9, 2)",
        parent_call_id="call_demo_2",
        session=session,
    )
    print(f"  第 2 次 run_code 直接复用上次留下的 total 计算九折 -> {step2.output}")

    print()
    print("=== ② 直接调用被隐藏的底层工具名 -> UNKNOWN_TOOL ===")
    is_err, msg = registry.dispatch_model_call(
        "get_item", '{"name": "keyboard"}', call_id="call_bad", session=session
    )
    print(f"  is_error={is_err}: {msg}")

    print()
    print("=== ③ 基于 PTC 临时作用域的 WorkflowEngine（不污染主 REPL） ===")
    engine = WorkflowEngine(
        registry.runtime,
        agent_runner=lambda task: f"完成[{task}]",
        max_concurrency=2,
        max_total_agents=4,
    )
    wf = engine.run(
        WorkflowMeta("batch-review", "并行处理三个文档摘要"),
        "wf_local = parallel(args['topics'], lambda t: agent(f'总结 {t}'))\n"
        "pipeline(wf_local, lambda acc, cur, _i: acc + [cur], [])",
        args={"topics": ["Session", "Spill", "PTC"]},
    )
    print(f"  workflow 结果（调用 {wf.agents_used} 次子任务）: {wf.output}")
    is_err_leak, leak_msg = registry.dispatch_model_call(
        "run_code",
        json.dumps({"code": "wf_local"}),
        call_id="call_check_leak",
        session=session,
    )
    print(f"  主 REPL 访问 wf_local（已隔离）-> is_error={is_err_leak}: {leak_msg}")


def main() -> None:
    run_local_ptc_and_workflow()

    print()
    print("=== ④ 真实模型调用 run_code 一次搞定多步查询与汇总 ===")
    session = Session()
    registry = build_ptc_registry()
    run_code_tool = registry.run_code_tool(session)

    client = DeepSeekClient()
    messages: list[Message] = [
        Message(
            role="system",
            content=(
                "你是一个商品分析助手。你通过 run_code 编写 Python 代码调用绑定函数。"
                "绑定函数 list_items() 返回字符串列表，get_item(name=...) 返回含 price 和 category 的字典。"
                "请用一次 run_code 循环筛选并计算结果。"
            ),
        ),
        Message(
            role="user",
            content="找出目录里所有 category 为 hardware 的商品，算出总价并列出明细。",
        ),
    ]

    for _step in range(1, 5):
        reply = client.chat(messages, [run_code_tool])
        messages.append(reply)
        if not reply.tool_calls:
            print(f"  [assistant] {reply.content}")
            break
        for call in reply.tool_calls:
            print(f"  [model -> {call.name}] {call.arguments}")
            is_err, content = registry.dispatch_model_call(
                call.name, call.arguments, call_id=call.id, session=session
            )
            print(f"  [ptc result is_error={is_err}] {content}")
            messages.append(Message(role="tool", content=content, tool_call_id=call.id))

    dispatches = [e for e in session.snapshot_events() if e.type == "tool/ptc-dispatch"]
    print(f"  日志记录的 tool/ptc-dispatch 子调用数: {len(dispatches)}")


if __name__ == "__main__":
    main()
