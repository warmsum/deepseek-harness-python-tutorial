"""第 04 章：使用组装提示词、条件工具准入与时间提醒的 Agent 循环。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from client import DeepSeekClient
from prompt import PromptAssembler, format_time_context
from registry import ToolRegistry
from session import Session


def run_agent(
    client: DeepSeekClient,
    registry: ToolRegistry,
    assembler: PromptAssembler,
    user_prompt: str,
    max_steps: int = 10,
    variables: dict[str, str] | None = None,
    step_context: Mapping[str, Any] | None = None,
    include_time_context: bool = False,
) -> Session:
    """每个 step 先解析条件工具集合，再组装提示词并发起模型请求。"""
    session = Session()
    session.append("turn/start", {"turn": 1})
    request_header: str | None = None
    request_generation = 0

    try:
        for step in range(1, max_steps + 1):
            # 在 step 正式开始前先求值条件工具：失败直接终止本轮
            tool_set = registry.resolve(step_context)
            session.append("step/start", {"turn": 1, "step": step})
            completed = False
            try:
                system_prompt = assembler.render(variables)
                session.record_system_prompt(system_prompt, turn=1, step=step)
                if step == 1:
                    if include_time_context:
                        session.append(
                            "user/message",
                            {
                                "content": format_time_context(),
                                "source": {"kind": "time-context"},
                            },
                        )
                    session.append("user/message", {"content": user_prompt})

                tools = tool_set.all()
                schemas = tool_set.schemas()
                header: dict[str, object] = {
                    "config": {
                        "provider": "deepseek-official",
                        "model": client.MODEL,
                    }
                }
                if schemas:
                    header["tools"] = schemas
                header_fingerprint = json.dumps(
                    header, ensure_ascii=False, sort_keys=True
                )
                if (
                    request_header is None
                    or header_fingerprint != request_header
                    or session.replace_generation != request_generation
                ):
                    reason = (
                        "initial"
                        if request_header is None
                        else "changed"
                        if header_fingerprint != request_header
                        else "series"
                    )
                    session.append("request/header", {"header": header, "reason": reason})
                    request_header = header_fingerprint
                    request_generation = session.replace_generation

                reply = client.chat(session.derive_messages(), tools)
                session.append(
                    "assistant/message",
                    {
                        "content": reply.content,
                        **(
                            {"reasoning_content": reply.reasoning_content}
                            if reply.reasoning_content
                            else {}
                        ),
                        "tool_calls": [
                            {"id": c.id, "name": c.name, "arguments": c.arguments}
                            for c in reply.tool_calls
                        ],
                    },
                )

                if not reply.tool_calls:
                    completed = True
                else:
                    for call in reply.tool_calls:
                        session.append(
                            "tool/call",
                            {
                                "call_id": call.id,
                                "name": call.name,
                                "arguments": call.arguments,
                            },
                        )
                        is_error, result = tool_set.execute(call.name, call.arguments)
                        session.append(
                            "tool/result",
                            {"call_id": call.id, "content": result, "is_error": is_error},
                        )
            finally:
                session.append("step/end", {"turn": 1, "step": step})
            if completed:
                session.append("turn/end", {"turn": 1, "reason": "completed"})
                return session
    except Exception as error:
        session.append(
            "turn/end", {"turn": 1, "reason": "error", "message": str(error)}
        )
        raise

    session.append("turn/end", {"turn": 1, "reason": "max-steps"})
    raise RuntimeError(f"Agent 在 {max_steps} 个 step 内没有结束")
