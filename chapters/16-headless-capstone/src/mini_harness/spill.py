"""第 07 章：按 token 预算裁剪的大结果外存（Spill）。

对应官方 packages/spill/spill 与 packages/spill/spill-policy（dsh-v0.2.3）：
- 外存预算从字节数统一为估算 token 数（默认 max_inline_tokens=12_500），
  与 TokenMeter 使用同一套计量标尺；
- 超过预算时把完整文本写入 session 私有目录，只把首尾预览、省略标记和读取提示交回模型；
- read 工具本身、嵌套调用或落盘失败时保留原文，避免丢失内容或引发递归外存。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from .meter import CHARS_PER_TOKEN, estimate_tokens

DEFAULT_MAX_INLINE_TOKENS = 12_500
_GAP = "\n\n[...]\n\n"


@dataclass(frozen=True)
class SaveTextSpill:
    session_id: str
    tool_name: str
    call_id: str
    label: str
    suggested_name: str
    content: str


@dataclass(frozen=True)
class SpillRef:
    locator: str
    bytes: int
    retrieval_hint: str


class SpillStore(Protocol):
    def save_text(self, request: SaveTextSpill) -> SpillRef: ...


class LocalSpillStore:
    """把完整结果保存到 session 私有目录，suggested_name 仅作为文件名提示。"""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def save_text(self, request: SaveTextSpill) -> SpillRef:
        owner = _safe_segment(request.session_id, "session")
        stem = _safe_segment(Path(request.suggested_name).stem, "spill")
        suffix = Path(request.suggested_name).suffix
        if not re.fullmatch(r"\.[a-zA-Z0-9]{1,10}", suffix):
            suffix = ".txt"
        directory = self.root / owner
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        target = directory / f"{stem}-{uuid4().hex}{suffix}"
        target.write_text(request.content, encoding="utf-8")
        try:
            target.chmod(0o600)
        except OSError:
            pass
        return SpillRef(
            locator=str(target),
            bytes=len(request.content.encode("utf-8")),
            retrieval_hint="Use the read tool with offset and limit to inspect this file.",
        )


class SpillPolicy:
    """按估算 token 上限把过大工具结果外存到本地文件，返回预算内预览。"""

    def __init__(
        self,
        max_inline_tokens: int | None = DEFAULT_MAX_INLINE_TOKENS,
        store: SpillStore | None = None,
    ) -> None:
        if max_inline_tokens is not None and (
            not isinstance(max_inline_tokens, int)
            or isinstance(max_inline_tokens, bool)
            or max_inline_tokens < 0
        ):
            raise ValueError("max_inline_tokens 必须是非负整数或 None")
        self.max_inline_tokens = max_inline_tokens
        self.store = store

    def transform(
        self,
        text: str,
        *,
        session_id: str,
        tool_name: str,
        call_id: str,
        nested: bool = False,
    ) -> str:
        """超过 token 预算时落盘并保留首尾预览；保存失败、read 或嵌套调用保留原文。"""
        cap = self.max_inline_tokens
        if (
            cap is None
            or estimate_tokens(text) <= cap
            or nested
            or tool_name == "read"
            or self.store is None
        ):
            return text
        try:
            ref = self.store.save_text(
                SaveTextSpill(
                    session_id=session_id,
                    tool_name=tool_name,
                    call_id=call_id,
                    label="result",
                    suggested_name=f"{tool_name}.txt",
                    content=text,
                )
            )
        except Exception:
            return text

        total_bytes = len(text.encode("utf-8"))
        worst_notice = _notice(total_bytes, ref)
        if estimate_tokens(worst_notice) > cap:
            return text

        footer_tokens = estimate_tokens(f"\n\n{worst_notice}")
        gap_tokens = estimate_tokens(_GAP)
        preview_tokens = max(0, cap - footer_tokens - gap_tokens)
        head, tail = _head_tail_by_tokens(text, preview_tokens)

        if head or tail:
            kept_bytes = len(head.encode("utf-8")) + len(tail.encode("utf-8"))
            notice = _notice(max(0, total_bytes - kept_bytes), ref)
            replacement = f"{head}{_GAP}{tail}\n\n{notice}"
        else:
            replacement = _notice(total_bytes, ref)

        if estimate_tokens(replacement) > cap:
            return text
        return replacement


def _notice(omitted_bytes: int, ref: SpillRef) -> str:
    return (
        f"(Omitted {omitted_bytes} bytes. Full formatted result stored at: "
        f"{ref.locator}. {ref.retrieval_hint})"
    )


def _head_tail_by_tokens(text: str, token_budget: int) -> tuple[str, str]:
    char_budget = token_budget * CHARS_PER_TOKEN
    if char_budget <= 0:
        return "", ""
    if char_budget >= len(text):
        return text, ""
    head_chars = (char_budget + 1) // 2
    tail_chars = char_budget // 2
    head = text[:head_chars]
    remaining = text[head_chars:]
    tail = remaining[-tail_chars:] if tail_chars > 0 else ""
    return head, tail


def _safe_segment(value: str, fallback: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip(".-")
    return safe[:80] or fallback
