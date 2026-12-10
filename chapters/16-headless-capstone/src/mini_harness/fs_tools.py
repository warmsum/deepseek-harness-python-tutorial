"""供模型调用的文件操作与结构化补丁工具（第 08 章首次实现）。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .patch import AddFileOp, DeleteFileOp, UpdateFileOp, apply_hunks, parse_patch
from .sandbox import SandboxPolicy


@dataclass
class ObservationTracker:
    """读后写版本检查：记录模型最后一次读取文件时的修改时间。"""

    _observed: dict[str, int] = field(default_factory=dict)

    def record_read(self, path: Path) -> None:
        key = str(path.resolve())
        try:
            self._observed[key] = path.stat().st_mtime_ns
        except FileNotFoundError:
            self._observed.pop(key, None)

    def check_write(self, path: Path) -> None:
        key = str(path.resolve())
        if key not in self._observed:
            raise PermissionError(f"[FS_NOT_OBSERVED] 修改 {path} 之前必须先 read 它")
        current = path.stat().st_mtime_ns
        if current != self._observed[key]:
            raise PermissionError(
                f"[FS_STALE_VERSION] {path} 自上次读取后被外部修改"
                "（mtime 变化），请重新 read 后再写"
            )


def _resolve_in_workspace(workspace: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else workspace / candidate


def read_file(
    path: Path,
    tracker: ObservationTracker | None = None,
    *,
    offset: int = 1,
    limit: int = 200,
) -> str:
    """分页读文件，保留真实行号；启用 tracker 时记录观察版本。"""
    text = path.read_text(encoding="utf-8")
    if tracker is not None:
        tracker.record_read(path)
    lines = text.splitlines()
    start = min(offset - 1, len(lines))
    end = min(start + limit, len(lines))
    numbered = "\n".join(
        f"{line_number:>4}: {line}"
        for line_number, line in enumerate(lines[start:end], start=start + 1)
    )
    if end < len(lines):
        footer = (
            f"(Showing lines {start + 1}-{end} of {len(lines)}. "
            f"Use offset={end + 1} to continue.)"
        )
    else:
        footer = f"(End of file - total {len(lines)} lines)"
    return f"{numbered}\n\n{footer}"


def write_file(
    path: Path,
    content: str,
    policy: SandboxPolicy,
    tracker: ObservationTracker | None = None,
) -> str:
    target = policy.fence_write(path)
    if target.exists() and tracker is not None:
        tracker.check_write(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    if tracker is not None:
        tracker.record_read(target)
    return f"written {len(content)} chars to {target}"


def edit_file(
    path: Path,
    old_string: str,
    new_string: str,
    policy: SandboxPolicy,
    tracker: ObservationTracker | None = None,
    replace_all: bool = False,
) -> str:
    target = policy.fence_write(path)
    if not target.exists():
        raise FileNotFoundError(f"[FS_NOT_FOUND] {target} 不存在")
    if not old_string:
        raise ValueError("[FS_INVALID_EDIT] old_string 不能为空")
    if tracker is not None:
        tracker.check_write(target)
    text = target.read_text(encoding="utf-8")
    count = text.count(old_string)
    if count == 0:
        raise ValueError(f"[FS_EDIT_NOT_FOUND] old_string 未在 {target} 中找到")
    if count > 1 and not replace_all:
        raise ValueError(
            f"[FS_AMBIGUOUS_EDIT] old_string 在 {target} 中匹配了 {count} 处；"
            "请提供更具体的 old_string，或设置 replace_all=True"
        )
    updated = text.replace(old_string, new_string)
    target.write_text(updated, encoding="utf-8")
    if tracker is not None:
        tracker.record_read(target)
    return f"updated {target} ({count} 处替换)"


def apply_patch_file(
    patch_text: str,
    workspace: Path,
    policy: SandboxPolicy,
    tracker: ObservationTracker | None = None,
) -> str:
    """解析并应用 Codex 风格结构化补丁，全部验证通过后再落盘。"""
    operations = parse_patch(patch_text)
    if not operations:
        return "empty patch (0 operations)"

    staged_writes: list[tuple[Path, str]] = []
    staged_deletes: list[Path] = []
    summary: list[str] = []

    for op in operations:
        if isinstance(op, AddFileOp):
            target = policy.fence_write(_resolve_in_workspace(workspace, op.path))
            if target.exists() and tracker is not None:
                tracker.check_write(target)
            staged_writes.append((target, op.content))
            summary.append(f"A {op.path}")
            continue
        if isinstance(op, DeleteFileOp):
            target = policy.fence_write(_resolve_in_workspace(workspace, op.path))
            if not target.exists():
                raise FileNotFoundError(f"[FS_NOT_FOUND] {target} 不存在")
            if tracker is not None:
                tracker.check_write(target)
            staged_deletes.append(target)
            summary.append(f"D {op.path}")
            continue

        assert isinstance(op, UpdateFileOp)
        source = policy.fence_write(_resolve_in_workspace(workspace, op.path))
        if not source.exists():
            raise FileNotFoundError(f"[FS_NOT_FOUND] {source} 不存在")
        if tracker is not None:
            tracker.check_write(source)
        original = source.read_text(encoding="utf-8")
        use_crlf = "\r\n" in original
        result = apply_hunks(original, op.hunks)
        if not result.ok or result.after is None:
            assert result.failure is not None
            raise ValueError(
                f"[PATCH_MATCH_FAILED] {op.path} 第 {result.failure.line_number} 行 "
                f"({result.failure.phase}) 未匹配"
            )
        final_text = result.after.replace("\n", "\r\n") if use_crlf else result.after
        if op.move_to is not None:
            dest = policy.fence_write(_resolve_in_workspace(workspace, op.move_to))
            staged_writes.append((dest, final_text))
            if dest != source:
                staged_deletes.append(source)
            summary.append(f"M {op.path} -> {op.move_to}")
        else:
            staged_writes.append((source, final_text))
            summary.append(f"M {op.path}")

    for target, content in staged_writes:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        if tracker is not None:
            tracker.record_read(target)
    for target in staged_deletes:
        if target.exists():
            target.unlink()
        if tracker is not None:
            tracker.record_read(target)

    return "applied patch:\n" + "\n".join(summary)


def grep(workspace: Path, pattern: str) -> str:
    compiled = re.compile(pattern)
    hits: list[str] = []
    for file in sorted(workspace.rglob("*")):
        if not file.is_file():
            continue
        try:
            text = file.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            if compiled.search(line):
                hits.append(f"{file.relative_to(workspace)}:{line_no}: {line.strip()}")
    return "\n".join(hits) if hits else "(无匹配)"


def glob(workspace: Path, pattern: str) -> str:
    matched = sorted(
        str(p.relative_to(workspace)) for p in workspace.rglob(pattern) if p.is_file()
    )
    return "\n".join(matched) if matched else "(无匹配)"
