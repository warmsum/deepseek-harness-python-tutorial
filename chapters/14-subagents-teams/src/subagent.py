"""第 14 章：子智能体委派、分支与控制工具（list_agents / wait_agent / send_message / interrupt_agent）。

对应官方 packages/subagent/subagent、packages/subagent/tool-subagent 与
packages/subagent/tool-subagent-control：
- spawn 隔离上下文，fork 只复制父会话已闭合的完整 turn 前缀；
- continuable 子智能体通过单 worker FIFO 队列串行接收后续消息；
- 控制工具集提供 list_agents（查看整棵子智能体树状态）、send_message、
  interrupt_agent 和 wait_agent（阻塞等待新消息到达，不提前消费且避免对已报告消息空转）。
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Condition, Event, Lock
from typing import Any, Protocol
from uuid import uuid4

from client import DeepSeekClient, Tool
from session import Session

ROOT_AGENT_NAME = "root"


@dataclass(frozen=True)
class SubagentResult:
    """子 Agent 的一次运行结果：output 与 diagnostic 严格分离。"""

    output: str
    stop_reason: str  # "completed" / "max-steps" / "interrupted" / "error"
    diagnostic: str | None = None


@dataclass(frozen=True)
class AgentTreeEntry:
    """list_agents 返回的单个树成员摘要。"""

    name: str
    status: str  # "running" | "inactive"
    description: str | None = None


@dataclass(frozen=True)
class WaitResult:
    """wait_agent 返回结果：区分收到新输入还是超时。"""

    timed_out: bool
    pending_count: int


class CancellationSignal(Protocol):
    def is_set(self) -> bool: ...


class _EitherCancellation:
    def __init__(self, first: CancellationSignal, second: CancellationSignal) -> None:
        self._first = first
        self._second = second

    def is_set(self) -> bool:
        return self._first.is_set() or self._second.is_set()


def run_subagent(
    client: DeepSeekClient,
    task: str,
    system_prompt: str,
    max_steps: int = 3,
    session: Session | None = None,
    cancelled: CancellationSignal | None = None,
) -> SubagentResult:
    """在独立或指定 Session 中运行子 Agent。"""
    child_session = session or Session()
    turn = 1 + sum(
        1 for event in child_session.snapshot_events() if event.type == "turn/start"
    )
    child_session.append("turn/start", {"turn": turn})

    partial = ""
    try:
        for step in range(1, max_steps + 1):
            if cancelled is not None and cancelled.is_set():
                child_session.append("turn/end", {"turn": turn, "reason": "interrupted"})
                return SubagentResult(partial, "interrupted")
            child_session.append("step/start", {"turn": turn, "step": step})
            interrupted = False
            completed = False
            try:
                child_session.record_system_prompt(system_prompt, turn=turn, step=step)
                if step == 1:
                    child_session.append("user/message", {"content": task})
                reply = client.chat(child_session.derive_messages())
                if cancelled is not None and cancelled.is_set():
                    interrupted = True
                else:
                    child_session.append(
                        "assistant/message",
                        {
                            "content": reply.content,
                            **(
                                {"reasoning_content": reply.reasoning_content}
                                if reply.reasoning_content
                                else {}
                            ),
                            "tool_calls": [],
                        },
                    )
                    partial = reply.content or ""
                    completed = bool(reply.content)
            finally:
                child_session.append("step/end", {"turn": turn, "step": step})
            if interrupted:
                child_session.append("turn/end", {"turn": turn, "reason": "interrupted"})
                return SubagentResult(partial, "interrupted")
            if completed:
                child_session.append("turn/end", {"turn": turn, "reason": "completed"})
                return SubagentResult(output=partial, stop_reason="completed")
        child_session.append("turn/end", {"turn": turn, "reason": "max-steps"})
        return SubagentResult(output=partial, stop_reason="max-steps")
    except Exception as error:
        child_session.append(
            "turn/end", {"turn": turn, "reason": "error", "message": str(error)}
        )
        return SubagentResult(output=partial, stop_reason="error", diagnostic=str(error))


def fork_session(parent: Session) -> Session:
    """复制父日志的最后完整 turn 前缀；开放中的当前轮完全排除。"""
    last_turn_end = -1
    events = parent.snapshot_events()
    for index, event in enumerate(events):
        if event.type == "turn/end":
            last_turn_end = index
    if last_turn_end < 0:
        return Session()
    return Session.from_log(events[: last_turn_end + 1])


class ContinuableSubagent:
    """可继续对话的子 Agent，单 worker FIFO 串行处理后续消息。"""

    def __init__(
        self,
        client: DeepSeekClient,
        system_prompt: str,
        *,
        seed: Session | None = None,
        subagent_id: str | None = None,
        description: str | None = None,
        on_settled: Callable[[str, SubagentResult], None] | None = None,
    ) -> None:
        self.id = subagent_id or f"sub-{uuid4().hex[:8]}"
        self.description = description
        self._client = client
        self._system_prompt = system_prompt
        self._session = seed or Session()
        self._cancelled = Event()
        self._state_lock = Lock()
        self._status = "idle"
        self._closed = False
        self._on_settled = on_settled
        self._executor = ThreadPoolExecutor(max_workers=1)

    @property
    def session(self) -> Session:
        return self._session

    @property
    def status(self) -> str:
        with self._state_lock:
            return self._status

    def submit_message(
        self, content: str, cancelled: CancellationSignal | None = None
    ) -> Future[SubagentResult]:
        if not content.strip():
            raise ValueError("content 必须是非空字符串")
        with self._state_lock:
            if self._closed:
                raise RuntimeError("subagent 已关闭")
            return self._executor.submit(self._run_message, content, cancelled)

    def send_message(
        self, content: str, cancelled: CancellationSignal | None = None
    ) -> SubagentResult:
        return self.submit_message(content, cancelled).result()

    def _run_message(
        self, content: str, cancelled: CancellationSignal | None
    ) -> SubagentResult:
        with self._state_lock:
            if self._closed:
                return SubagentResult("", "interrupted")
            self._cancelled.clear()
            self._status = "running"
        signal: CancellationSignal = self._cancelled
        if cancelled is not None:
            signal = _EitherCancellation(self._cancelled, cancelled)
        result = run_subagent(
            self._client,
            content,
            self._system_prompt,
            session=self._session,
            cancelled=signal,
        )
        with self._state_lock:
            self._status = (
                "interrupted" if result.stop_reason == "interrupted" else "idle"
            )
        if self._on_settled is not None:
            self._on_settled(self.id, result)
        return result

    def interrupt(self) -> None:
        self._cancelled.set()

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        self.interrupt()
        self._executor.shutdown(wait=True, cancel_futures=True)


class SubagentManager:
    """按 owner 管理 continuable 子 Agent，提供 list_agents 与 wait_agent 语义。"""

    def __init__(self, client: DeepSeekClient, system_prompt: str) -> None:
        self._client = client
        self._system_prompt = system_prompt
        self._children: dict[str, tuple[str, ContinuableSubagent]] = {}
        self._cond = Condition()
        self._notifications: dict[str, list[tuple[str, str]]] = {}
        self._reported: dict[tuple[str, str], set[str]] = {}

    def _push_notification(self, owner_id: str, child_id: str, result: SubagentResult) -> None:
        with self._cond:
            note_id = f"msg-{uuid4().hex[:8]}"
            summary = f"[{child_id} {result.stop_reason}] {result.output}"
            self._notifications.setdefault(owner_id, []).append((note_id, summary))
            self._cond.notify_all()

    def create(
        self,
        owner_id: str,
        *,
        parent_session: Session | None = None,
        fork: bool = False,
        name: str | None = None,
        description: str | None = None,
    ) -> ContinuableSubagent:
        seed = (
            fork_session(parent_session) if fork and parent_session is not None else None
        )
        child = ContinuableSubagent(
            self._client,
            self._system_prompt,
            seed=seed,
            subagent_id=name,
            description=description,
            on_settled=lambda cid, res: self._push_notification(owner_id, cid, res),
        )
        if child.id in self._children:
            child.close()
            raise ValueError(f'subagent "{child.id}" 已存在')
        self._children[child.id] = (owner_id, child)
        return child

    def get(self, owner_id: str, child_id: str) -> ContinuableSubagent:
        record = self._children.get(child_id)
        if record is None or record[0] != owner_id:
            raise KeyError("subagent 不存在或不属于当前 owner")
        return record[1]

    def list(self, owner_id: str) -> tuple[ContinuableSubagent, ...]:
        return tuple(
            child for owner, child in self._children.values() if owner == owner_id
        )

    def list_agents(self, owner_id: str) -> tuple[AgentTreeEntry, ...]:
        """对齐官方 list_agents：返回根 Agent 及其下属成员的规范状态（running / inactive）。"""
        entries: list[AgentTreeEntry] = [
            AgentTreeEntry(name=ROOT_AGENT_NAME, status="running")
        ]
        for child in self.list(owner_id):
            status = "running" if child.status == "running" else "inactive"
            entries.append(
                AgentTreeEntry(
                    name=child.id, status=status, description=child.description
                )
            )
        return tuple(entries)

    def post_owner_message(self, owner_id: str, message: str) -> str:
        """向 owner 收件箱投递一条外部消息并唤醒 wait_agent。"""
        with self._cond:
            note_id = f"msg-{uuid4().hex[:8]}"
            self._notifications.setdefault(owner_id, []).append((note_id, message))
            self._cond.notify_all()
            return note_id

    def drain_notifications(self, owner_id: str) -> tuple[str, ...]:
        """消费当前 owner 收件箱中的待处理通知。"""
        with self._cond:
            items = self._notifications.pop(owner_id, [])
            return tuple(text for _mid, text in items)

    def wait_agent(
        self,
        owner_id: str,
        *,
        timeout_ms: int = 5000,
        root_call_id: str = "default",
    ) -> WaitResult:
        """对齐官方 wait_agent：阻塞等待未报告过的新输入到达，不提前消费。

        同一 root_call_id 内已经报告过的消息不会再次触发返回，避免循环空转。
        """
        if not isinstance(timeout_ms, int) or isinstance(timeout_ms, bool) or timeout_ms <= 0:
            raise ValueError("[WAIT_INVALID_TIMEOUT] timeout_ms 必须是正整数")

        key = (owner_id, root_call_id)
        timeout_sec = timeout_ms / 1000.0
        with self._cond:
            seen = self._reported.setdefault(key, set())

            def has_unseen() -> bool:
                pending = self._notifications.get(owner_id, [])
                return any(mid not in seen for mid, _ in pending)

            if not has_unseen():
                self._cond.wait_for(has_unseen, timeout=timeout_sec)

            pending = self._notifications.get(owner_id, [])
            unseen = [mid for mid, _ in pending if mid not in seen]
            if unseen:
                seen.update(unseen)
                return WaitResult(timed_out=False, pending_count=len(pending))
            return WaitResult(timed_out=True, pending_count=len(pending))

    def close(self) -> None:
        for _owner, child in self._children.values():
            child.close()
        self._children.clear()
        with self._cond:
            self._notifications.clear()
            self._reported.clear()
            self._cond.notify_all()


def run_subagents_parallel(
    specs: list[tuple[str, str]],
    client: DeepSeekClient,
) -> list[SubagentResult]:
    if not specs:
        return []
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        futures = [
            pool.submit(run_subagent, client, task, system_prompt)
            for task, system_prompt in specs
        ]
        return [future.result() for future in futures]


def create_subagent_tool(client: DeepSeekClient, child_system_prompt: str) -> Tool:
    def execute(args: dict[str, Any]) -> str:
        task = args.get("task")
        if not isinstance(task, str) or not task.strip():
            raise ValueError("参数 task 必须是非空字符串")
        result = run_subagent(client, task, child_system_prompt)
        parts = [f"[{result.stop_reason}]"]
        if result.diagnostic is not None:
            parts.append(f"Diagnostic: {result.diagnostic}")
        if result.output:
            parts.append(result.output)
        return "\n".join(parts)

    return Tool(
        name="subagent",
        description=(
            "把独立子任务委派给子 Agent 执行并等待结果。子 Agent 不共享父对话历史，"
            "因此任务描述必须自包含。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "自包含的子任务描述",
                }
            },
            "required": ["task"],
        },
        execute=execute,
    )
