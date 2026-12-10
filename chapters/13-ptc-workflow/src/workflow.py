"""第 13 章：基于 PTC 运行时的工作流引擎（workflow-ptc）。

对应官方 packages/workflow/workflow-ptc：
- 官方已移除独立的 workflow-worker-thread，改由 PTC 运行时执行工作流脚本；
- 工作流在临时作用域（ephemeral=True）运行，避免局部变量污染 Agent 的持久化 REPL；
- 提供 parallel()、pipeline() 和 agent() 编排原语，并对单次运行的条目数与子任务总数施加硬上限。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from typing import Any

from ptc import PtcError, ScopedPythonRepl


@dataclass(frozen=True)
class WorkflowMeta:
    name: str
    description: str


@dataclass(frozen=True)
class WorkflowResult:
    meta: WorkflowMeta
    output: str
    agents_used: int
    output_truncated: bool = False


class WorkflowEngine:
    """在 PTC 临时作用域内编排批量任务与子智能体调用。"""

    def __init__(
        self,
        runtime: ScopedPythonRepl,
        *,
        agent_runner: Callable[[str], str],
        max_concurrency: int = 4,
        max_total_agents: int = 16,
        max_items_per_call: int = 128,
    ) -> None:
        if max_concurrency <= 0 or max_total_agents <= 0 or max_items_per_call <= 0:
            raise ValueError("工作流并发与数量上限必须是正整数")
        self._runtime = runtime
        self._agent_runner = agent_runner
        self._max_concurrency = max_concurrency
        self._max_total_agents = max_total_agents
        self._max_items_per_call = max_items_per_call

    def run(
        self,
        meta: WorkflowMeta,
        script: str,
        *,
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
                if agents_used >= self._max_total_agents:
                    raise PtcError(
                        "WORKFLOW_LIMIT",
                        f"工作流最多允许启动 {self._max_total_agents} 次 agent() 调用",
                    )
                agents_used += 1
            try:
                return self._agent_runner(task)
            except Exception:
                # 对齐官方 workflow-ptc：普通子任务失败向脚本返回 None，由脚本决定如何汇总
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

        output, truncated = self._runtime.execute(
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
        return WorkflowResult(
            meta=meta,
            output=output,
            agents_used=agents_used,
            output_truncated=truncated,
        )
