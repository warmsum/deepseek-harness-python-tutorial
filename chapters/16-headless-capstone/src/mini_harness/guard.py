"""第 05 章：连续重复工具调用守卫（repeat-tool-reminder）。

对应官方 packages/guard/repeat-tool-reminder：
- 对工具参数做深度键排序规范化，按 (tool_name, canonical_args) 统计连续重复次数；
- 达到阈值 [3, 5, 8] 时生成提醒文本，由循环作为合成 user/message 追加到日志尾部，
  既不篡改原 tool/result，也不会使前面的 KV Cache 失效；
- 记账工具（exclude）对计数链透明，状态等待工具（restart_count_after）成功后重置计数。
"""

from __future__ import annotations

import fnmatch
import json
from collections.abc import Sequence
from typing import Any

DEFAULT_THRESHOLDS: tuple[int, ...] = (3, 5, 8)
DEFAULT_EXCLUDE: tuple[str, ...] = ("todo_write", "team_task_update", "update_goal")
DEFAULT_RESTART_AFTER: tuple[str, ...] = (
    "wait_agent",
    "job_output",
    "ask_user_question",
)
DEFAULT_PREVIEW_CHARS = 500

GENTLE_REMINDER = (
    "You are repeating the exact same tool call with identical arguments. "
    "Carefully analyze the previous result before calling again: if the task is "
    "not complete, try a different approach or different arguments instead of "
    "repeating the call."
)


def _sort_json_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_sort_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _sort_json_value(value[key]) for key in sorted(value)}
    return value


def canonical_arguments(raw_arguments: str) -> str:
    """对合法 JSON 做深度键排序；解析失败时保留原字符串。"""
    try:
        parsed = json.loads(raw_arguments)
    except (ValueError, TypeError):
        return raw_arguments
    return json.dumps(
        _sort_json_value(parsed), ensure_ascii=False, separators=(",", ":")
    )


def _matches_any(tool_name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(tool_name, pattern) for pattern in patterns)


def _preview_arguments(canonical: str, limit: int) -> str:
    if len(canonical) <= limit:
        return canonical
    omitted = len(canonical) - limit
    return f"{canonical[:limit]}… (+{omitted} more chars)"


def _detailed_reminder(tool_name: str, count: int, preview: str) -> str:
    return (
        "Repeated tool call detected:\n"
        f"- tool: {tool_name}\n"
        f"- consecutive_calls: {count}\n"
        f"- arguments: {preview}\n"
        "The repeated calls are not making progress. Do not call this tool with "
        "these exact arguments again. Inspect the latest result and choose a "
        "different action, different arguments, or finish the task if enough "
        "evidence has been gathered."
    )


class RepeatToolReminder:
    """按单个 Agent 追踪连续重复工具调用的轻量守卫。"""

    def __init__(
        self,
        *,
        thresholds: Sequence[int] = DEFAULT_THRESHOLDS,
        include: Sequence[str] = (),
        exclude: Sequence[str] = DEFAULT_EXCLUDE,
        restart_count_after: Sequence[str] = DEFAULT_RESTART_AFTER,
        arguments_preview_chars: int = DEFAULT_PREVIEW_CHARS,
    ) -> None:
        parsed_thresholds = tuple(thresholds)
        if not parsed_thresholds:
            raise ValueError("thresholds 不能为空")
        if any(
            not isinstance(item, int) or isinstance(item, bool) or item < 2
            for item in parsed_thresholds
        ):
            raise ValueError("thresholds 中的每一项都必须是 >= 2 的整数")
        if len(set(parsed_thresholds)) != len(parsed_thresholds):
            raise ValueError("thresholds 不能包含重复项")
        if (
            not isinstance(arguments_preview_chars, int)
            or isinstance(arguments_preview_chars, bool)
            or arguments_preview_chars <= 0
        ):
            raise ValueError("arguments_preview_chars 必须是正整数")

        self._thresholds = tuple(sorted(parsed_thresholds))
        self._threshold_set = frozenset(self._thresholds)
        self._include = tuple(include)
        self._exclude = tuple(exclude)
        self._restart_after = tuple(restart_count_after)
        self._preview_chars = arguments_preview_chars
        self._last_key: tuple[str, str] | None = None
        self._streak = 0

    def reset(self) -> None:
        self._last_key = None
        self._streak = 0

    def observe(
        self, tool_name: str, raw_arguments: str, *, is_error: bool = False
    ) -> str | None:
        """观察一次已结算的工具调用；精确命某个阈值时返回提醒文本。"""
        if not is_error and _matches_any(tool_name, self._restart_after):
            self.reset()
            return None
        if _matches_any(tool_name, self._exclude):
            return None
        if self._include and not _matches_any(tool_name, self._include):
            return None

        canonical = canonical_arguments(raw_arguments)
        key = (tool_name, canonical)
        if key == self._last_key:
            self._streak += 1
        else:
            self._last_key = key
            self._streak = 1

        if self._streak not in self._threshold_set:
            return None
        if self._streak == self._thresholds[0]:
            return GENTLE_REMINDER
        return _detailed_reminder(
            tool_name,
            self._streak,
            _preview_arguments(canonical, self._preview_chars),
        )
