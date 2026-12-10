"""基于 PTC 临时作用域的工作流引擎（第 13 章首次实现）。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from typing import Any

from .ptc import PtcError, ScopedPythonRepl


@dataclass(frozen=True)
class WorkflowMeta:
    name: str
    description: str


@dataclass(frozen=True)
class WorkflowResult:
    meta: WorkflowMeta
    value: Any
    agents_used: int


class WorkflowEngine:
    """支持确定性并行任务列表与 PTC 临时作用域脚本编排。"""

    def __init__(
        self,
        *,
        runtime: ScopedPythonRepl | None = None,
        max_concurrency: int = 4,
        max_agents: int = 16,
        max_items_per_call: int = 128,
    ) -> None:
        if max_concurrency <= 0 or max_agents <= 0 or max_items_per_call <= 0:
            raise ValueError("工作流并发与数量上限必须是正整数")
        self._runtime = runtime or ScopedPythonRepl()
        self._max_concurrency = max_concurrency
        self._max_agents = max_agents
        self._max_items_per_call = max_items_per_call

    def run(
        self,
        meta: WorkflowMeta,
        tasks: Sequence[Callable[[], Any]],
    ) -> WorkflowResult:
        if not meta.name.strip() or not meta.description.strip():
            raise ValueError("WorkflowMeta.name 和 description 不能为空")
        if len(tasks) > self._max_agents:
            raise ValueError(f"工作流最多启动 {self._max_agents} 个任务")
        if not tasks:
            return WorkflowResult(meta, [], 0)
        with ThreadPoolExecutor(max_workers=self._max_concurrency) as pool:
            futures = [pool.submit(task) for task in tasks]
            values = [future.result() for future in futures]
        return WorkflowResult(meta, values, len(tasks))

    def run_script(
        self,
        meta: WorkflowMeta,
        script: str,
        *,
        agent_runner: Callable[[str], str],
        args: dict[str, Any] | None = None,
    ) -> WorkflowResult:
        if not meta.name.strip() or not meta.description.strip():
            raise ValueError("WorkflowMeta.name 和 description 不能为空")
        lock = Lock()
        agents_used = 0

        def agent(task: str) -> str | None:
            nonlocal agents_used
            if not isinstance(task, str) or not task.strip():
                raise ValueError("agent(task) 需要非空字符串")
            with lock:
                if agents_used >= self._max_agents:
                    raise PtcError(
                        "WORKFLOW_LIMIT",
                        f"工作流最多允许启动 {self._max_agents} 次 agent() 调用",
                    )
                agents_used += 1
            try:
                return agent_runner(task)
            except Exception:
                return None

        def parallel(items: Sequence[Any], fn: Callable[[Any], Any]) -> list[Any]:
            if len(items) > self._max_items_per_call:
                raise PtcError(
                    "WORKFLOW_LIMIT",
                    f"单次 parallel() 最多处理 {self._max_items_per_call} 项",
                )
            if not items:
                return []
            with ThreadPoolExecutor(max_workers=self._max_concurrency) as pool:
                futures = [pool.submit(fn, item) for item in items]
                return [future.result() for future in futures]

        def pipeline(
            items: Sequence[Any], fn: Callable[[Any, Any, int], Any], initial: Any = None
        ) -> Any:
            if len(items) > self._max_items_per_call:
                raise PtcError(
                    "WORKFLOW_LIMIT",
                    f"单次 pipeline() 最多处理 {self._max_items_per_call} 项",
                )
            value = initial
            for index, item in enumerate(items):
                value = fn(value, item, index)
            return value

        output, _truncated = self._runtime.execute(
            script,
            {
                "meta": {"name": meta.name, "description": meta.description},
                "args": dict(args or {}),
                "agent": agent,
                "parallel": parallel,
                "pipeline": pipeline,
            },
            ephemeral=True,
        )
        return WorkflowResult(meta=meta, value=output, agents_used=agents_used)

    def pipeline(
        self,
        items: Sequence[Any],
        step: Callable[[Any, Any, int], Any],
        initial: Any = None,
    ) -> list[Any]:
        value = initial
        outputs: list[Any] = []
        for index, item in enumerate(items):
            value = step(item if index == 0 and initial is None else value, item, index)
            outputs.append(value)
        return outputs
