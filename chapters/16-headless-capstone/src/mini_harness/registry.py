"""工具注册表与步骤级条件准入（第 04 章首次实现）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .client import Tool

ToolCondition = Callable[[Mapping[str, Any]], bool]


class ToolActivationError(RuntimeError):
    """条件工具准入检查抛出异常。"""

    code = "TOOL_ACTIVATION_FAILED"


@dataclass(frozen=True)
class _ToolEntry:
    tool: Tool
    when: ToolCondition | None = None


class ResolvedToolSet:
    """单个 step 冻结的工具准入快照。"""

    def __init__(self, tools: tuple[Tool, ...]) -> None:
        self._tools = tools
        self._by_name = {tool.name: tool for tool in tools}

    def all(self) -> list[Tool]:
        return list(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._by_name.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
            for tool in self._tools
        ]


class ToolRegistry:
    """工具注册表：支持可逆注册、条件准入与步骤快照。"""

    def __init__(self) -> None:
        self._entries: dict[str, _ToolEntry] = {}

    def register(
        self, tool: Tool, *, when: ToolCondition | None = None
    ) -> Callable[[], None]:
        if tool.name in self._entries:
            raise ValueError(f'工具 "{tool.name}" 已被注册')
        entry = _ToolEntry(tool=tool, when=when)
        self._entries[tool.name] = entry

        def unregister() -> None:
            if self._entries.get(tool.name) is entry:
                del self._entries[tool.name]

        return unregister

    def unregister(self, name: str) -> None:
        del self._entries[name]

    def get(self, name: str) -> Tool | None:
        entry = self._entries.get(name)
        return entry.tool if entry is not None else None

    def all(self) -> list[Tool]:
        return [self._entries[name].tool for name in sorted(self._entries)]

    def schemas(self) -> list[dict[str, Any]]:
        return ResolvedToolSet(tuple(self.all())).schemas()

    def resolve(self, context: Mapping[str, Any] | None = None) -> ResolvedToolSet:
        step_ctx: Mapping[str, Any] = context if context is not None else {}
        admitted: list[Tool] = []
        for name in sorted(self._entries):
            entry = self._entries[name]
            if entry.when is None:
                admitted.append(entry.tool)
                continue
            try:
                enabled = bool(entry.when(step_ctx))
            except Exception as error:
                raise ToolActivationError(
                    f'条件工具 "{name}" 准入检查失败: {error}'
                ) from error
            if enabled:
                admitted.append(entry.tool)
        return ResolvedToolSet(tuple(admitted))
