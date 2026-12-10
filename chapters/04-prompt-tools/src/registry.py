"""第 04 章：支持条件准入的工具注册表。

对应官方 packages/core/tools 的步骤准入语义（when + ResolvedToolSet）：
- 注册工具时可以声明 when(step_context) 条件；
- 每个 step 开始前调用 resolve(step_context) 固定该步骤的工具集合；
- 模型声明、工具执行都只认这个已解析集合，未准入工具统一返回 UNKNOWN_TOOL；
- 条件求值抛出异常时立即以 TOOL_ACTIVATION_FAILED 终止本轮。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from client import Tool

ToolCondition = Callable[[Mapping[str, Any]], bool]


class ToolActivationError(RuntimeError):
    """条件工具在步骤准入阶段求值失败。"""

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
        """返回发送给模型的工具说明，不包含本地 execute 函数。"""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
            for tool in self._tools
        ]

    def execute(self, name: str, raw_arguments: str) -> tuple[bool, str]:
        """只允许执行本步骤已准入的工具，返回 (is_error, content)。"""
        tool = self._by_name.get(name)
        if tool is None:
            return True, f"[UNKNOWN_TOOL] 工具 {name!r} 在当前步骤未注册或未准入"
        try:
            args = json.loads(raw_arguments)
            if not isinstance(args, dict):
                return True, "[INVALID_ARGS] 工具参数必须是 JSON 对象"
            return False, tool.execute(args)
        except Exception as error:
            return True, f"工具执行出错: {error}"


class ToolRegistry:
    """工具注册表：登记、条件求值与步骤准入快照。"""

    def __init__(self) -> None:
        self._entries: dict[str, _ToolEntry] = {}

    def register(self, tool: Tool, *, when: ToolCondition | None = None) -> None:
        """注册一个工具；可选的 when 条件决定它在哪些步骤对模型可见。"""
        if tool.name in self._entries:
            raise ValueError(f'工具 "{tool.name}" 已被注册')
        self._entries[tool.name] = _ToolEntry(tool=tool, when=when)

    def unregister(self, name: str) -> None:
        del self._entries[name]

    def get(self, name: str) -> Tool | None:
        entry = self._entries.get(name)
        return entry.tool if entry is not None else None

    def all(self) -> list[Tool]:
        """按名称排序返回全部已注册工具（忽略条件）。"""
        return [self._entries[name].tool for name in sorted(self._entries)]

    def schemas(self) -> list[dict[str, Any]]:
        """返回全部无条件投影的工具说明书。"""
        return ResolvedToolSet(tuple(self.all())).schemas()

    def resolve(self, context: Mapping[str, Any] | None = None) -> ResolvedToolSet:
        """按当前 step 上下文求值每个工具的 when 条件，生成冻结快照。"""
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
