"""mini_harness 命令行入口：一次性任务运行、会话续跑、JSON 事件流与 stdio RPC。

用法：
    uv run mini-harness "你的任务"
    uv run mini-harness --json "你的任务"
    uv run mini-harness --session-id <id> "继续上一次会话"
    uv run mini-harness --team "分工协作任务"
    echo "总结改动" | uv run mini-harness
    uv run mini-harness --rpc
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TextIO, cast
from uuid import uuid4

from .agent import Agent, AgentRegistry
from .bundle import BundleConfig, headless_bundle
from .capabilities import load_settings_document
from .cordis import Context
from .persistence import JsonlStore
from .session import Session, SessionEvent

SESSION_DIR = Path(".mini-harness") / "sessions"


def build_agent(
    *,
    enable_console_questions: bool = True,
    checkpoint_flush: Callable[[Session], None] | None = None,
    session: Session | None = None,
    session_id: str | None = None,
    team_mode: bool = False,
) -> Agent:
    """创建根 Context 并挂载 headless Bundle，返回注册表中的 main Agent。"""
    ctx = Context()
    ctx.plugin(
        headless_bundle,
        BundleConfig(
            settings_document=load_settings_document(),
            enable_console_questions=enable_console_questions,
            checkpoint_flush=checkpoint_flush,
            session=session,
            session_id=session_id,
            team_mode=team_mode,
        ),
    )
    agents = cast(AgentRegistry, ctx.require("agents"))
    agent = agents.get("main")
    if agent is None:
        raise RuntimeError("headless Bundle 未创建 main Agent")
    return agent


def _emit_json_line(sink: TextIO, payload: dict[str, object]) -> None:
    sink.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sink.flush()


def _project_event_for_json(event: SessionEvent) -> dict[str, object] | None:
    if event.type == "assistant/message":
        return {
            "type": "assistant",
            "seq": event.seq,
            "content": event.data.get("content", ""),
            "tool_calls": list(event.data.get("tool_calls", ())),
        }
    if event.type == "tool/call":
        return {
            "type": "tool_call",
            "seq": event.seq,
            "call_id": event.data.get("call_id"),
            "name": event.data.get("name"),
            "arguments": event.data.get("arguments"),
        }
    if event.type == "tool/result":
        return {
            "type": "tool_result",
            "seq": event.seq,
            "call_id": event.data.get("call_id"),
            "is_error": bool(event.data.get("is_error")),
            "content": event.data.get("content", ""),
        }
    return None


def _session_path_for_id(session_id: str, session_dir: Path = SESSION_DIR) -> Path:
    safe_id = session_id.strip()
    if not safe_id or "/" in safe_id or "\\" in safe_id or safe_id in {".", ".."}:
        raise ValueError(f"非法 session_id: {session_id!r}")
    return session_dir / f"{safe_id}.jsonl"


def run_task(
    task: str,
    session_file: str | Path | None = None,
    *,
    session_id: str | None = None,
    session_dir: Path = SESSION_DIR,
    json_stream: TextIO | None = None,
    team_mode: bool = False,
) -> tuple[str, bool]:
    """运行一次性任务或续跑已有会话，返回最终回复与完成状态。"""
    loaded_session: Session | None = None
    if session_file is not None:
        path = Path(session_file)
        resolved_id = session_id or path.stem
        if path.exists():
            loaded_session = JsonlStore(path).load()
    elif session_id is not None:
        path = _session_path_for_id(session_id, session_dir)
        resolved_id = session_id
        if not path.exists():
            raise FileNotFoundError(
                f"找不到持久化会话 {session_id!r} ({path})，拒绝静默开启空会话"
            )
        loaded_session = JsonlStore(path).load()
    else:
        resolved_id = f"session-{uuid4().hex}"
        path = session_dir / f"{resolved_id}.jsonl"

    store = JsonlStore(path)
    agent = build_agent(
        checkpoint_flush=store.save,
        session=loaded_session,
        session_id=resolved_id,
        team_mode=team_mode,
    )

    unsubscribe: Callable[[], None] | None = None
    if json_stream is not None:
        _emit_json_line(
            json_stream,
            {
                "type": "session",
                "session_id": resolved_id,
                "resumed": loaded_session is not None,
                "cwd": str(Path.cwd()),
            },
        )

        def on_event(event: SessionEvent) -> None:
            projected = _project_event_for_json(event)
            if projected is not None:
                _emit_json_line(json_stream, projected)

        unsubscribe = agent.session.subscribe(on_event)

    try:
        agent.followup(task)
        session = agent.run()
        final_text = ""
        for message in session.derive_messages():
            if message.role == "assistant" and message.content:
                final_text = message.content
        turn_ends = [
            event for event in session.snapshot_events() if event.type == "turn/end"
        ]
        reason = str(turn_ends[-1].data.get("reason")) if turn_ends else "incomplete"
        completed = reason == "completed"
        if json_stream is not None:
            _emit_json_line(
                json_stream,
                {
                    "type": "final",
                    "session_id": resolved_id,
                    "reason": reason,
                    "text": final_text,
                },
            )
        return final_text, completed
    finally:
        if unsubscribe is not None:
            unsubscribe()
        try:
            store.save(agent.session)
        finally:
            agent.close()


def _new_session_file() -> Path:
    return SESSION_DIR / f"session-{uuid4().hex}.jsonl"


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mini-harness",
        description="运行一个任务并输出最终回答，支持会话续跑、JSON 事件流或 stdio JSON-RPC。",
    )
    parser.add_argument(
        "--rpc", action="store_true", help="从标准输入逐行处理 JSON-RPC 请求"
    )
    parser.add_argument(
        "--session-id",
        dest="session_id",
        default=None,
        help="沿用指定的持久化会话 ID（不存在时报错）",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="向标准输出逐行打印结构化 JSON 事件流",
    )
    parser.add_argument(
        "--team",
        action="store_true",
        help="开启 Agent Teams 共享任务板模式",
    )
    parser.add_argument("task", nargs="*", help="一次性任务文本；传 - 或留空配合管道从 stdin 读取")
    return parser


def _resolve_task_input(raw_task: list[str]) -> str:
    joined = " ".join(raw_task).strip()
    if joined == "-":
        return sys.stdin.read().strip()
    if joined:
        return joined
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()
    return ""


def main() -> None:
    parser = _argument_parser()
    arguments = parser.parse_args()
    if arguments.rpc:
        if arguments.task or arguments.session_id or arguments.json_output:
            parser.error("--rpc 不能与任务文本、--session-id 或 --json 同时使用")
        _run_rpc(team_mode=bool(arguments.team))
        return
    task = _resolve_task_input(arguments.task)
    if not task:
        parser.print_usage(sys.stderr)
        print(
            'mini-harness: error: 缺少任务，例如 mini-harness "运行测试"',
            file=sys.stderr,
        )
        sys.exit(1)
    try:
        final_text, completed = run_task(
            task,
            session_id=arguments.session_id,
            json_stream=sys.stdout if arguments.json_output else None,
            team_mode=bool(arguments.team),
        )
    except Exception as error:  # noqa: BLE001 - CLI 将运行失败映射为退出码 1
        print(f"mini-harness: {error}", file=sys.stderr)
        sys.exit(1)
    if not arguments.json_output and final_text:
        print(final_text)
    sys.exit(0 if completed else 1)


def _run_rpc(*, team_mode: bool = False) -> None:
    """stdio 上的 JSON-RPC line transport；不打开监听端口。"""
    store = JsonlStore(_new_session_file())
    agent = build_agent(
        enable_console_questions=False,
        checkpoint_flush=store.save,
        team_mode=team_mode,
    )
    dispatcher = agent.rpc_dispatcher
    if dispatcher is None:
        raise RuntimeError("JSON-RPC dispatcher 未组装")
    try:
        for line in sys.stdin:
            response = dispatcher.dispatch(line)
            print(json.dumps(response, ensure_ascii=False), flush=True)
    finally:
        try:
            store.save(agent.session)
        finally:
            agent.close()


if __name__ == "__main__":
    main()
