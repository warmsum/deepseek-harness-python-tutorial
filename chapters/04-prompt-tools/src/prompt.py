"""第 04 章：系统提示词组装器与 KV Cache 友好的时间上下文。

对应官方 packages/core/system-prompt 与 packages/context/time-context：
- 稳定的行为规则放进系统提示词，按 (order, name) 确定性排序，尽量保持前缀不变以复用 KV Cache；
- 会随时间变化的运行态信息（例如当前时间）不混进系统提示词，而是在需要时作为独立消息追加。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class PromptSection:
    """系统提示词中的一个具名段落，order 越小越靠前。"""

    order: int
    name: str
    text: str


class PromptAssembler:
    """按 order 和 name 组装多个来源贡献的系统提示词段。"""

    def __init__(self) -> None:
        self._sections: list[PromptSection] = []
        self._variables: dict[str, Callable[[], str]] = {}

    def section(self, name: str, text: str, order: int = 0) -> None:
        """贡献一段提示词，禁止同层重名覆盖。"""
        if any(section.name == name for section in self._sections):
            raise ValueError(f'提示词段 "{name}" 已被注册')
        self._sections.append(PromptSection(order=order, name=name, text=text))

    def variable(self, name: str, provider: Callable[[], str]) -> None:
        """注册具名变量，渲染时动态求值。"""
        if name in self._variables:
            raise ValueError(f'提示词变量 "{name}" 已被注册')
        self._variables[name] = provider

    def render(self, variables: dict[str, str] | None = None) -> str:
        """按 (order, name) 排序拼接全部段，并替换 {{变量}} 占位符。"""
        ordered = sorted(self._sections, key=lambda s: (s.order, s.name))
        text = "\n\n".join(section.text for section in ordered)
        resolved = {name: provider() for name, provider in self._variables.items()}
        resolved.update(variables or {})
        for name, value in resolved.items():
            text = text.replace("{{" + name + "}}", value)
        unresolved = sorted(set(re.findall(r"{{([a-zA-Z_][a-zA-Z0-9_]*)}}", text)))
        if unresolved:
            raise KeyError(f"未注册的提示词变量: {', '.join(unresolved)}")
        return text

    @property
    def sections(self) -> tuple[PromptSection, ...]:
        return tuple(sorted(self._sections, key=lambda s: (s.order, s.name)))


def format_time_context(
    *,
    now: datetime | None = None,
    tz_name: str = "UTC",
    elapsed_seconds: int | None = None,
) -> str:
    """生成追加到对话尾部的时钟提醒，避免修改系统提示词导致前缀 KV Cache 失效。"""
    current = now or datetime.now(timezone.utc)
    lines = [f"Current time: {current.strftime('%Y-%m-%d %H:%M:%S')} ({tz_name})"]
    if elapsed_seconds is not None and elapsed_seconds >= 0:
        lines.append(f"Elapsed since previous visible message: {elapsed_seconds}s")
    return "\n".join(lines)
