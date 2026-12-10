"""第 08 章：Codex 风格结构化补丁解析与四级容错匹配（apply_patch）。

对应官方 packages/fs/fs-patch：
- 纯文本解析与匹配，不直接执行文件系统 I/O；
- 支持 Add File / Delete File / Update File（含 Move to、@@ 锚点、*** End of File）；
- 四级容错匹配（精确 → 去尾空白 → 去首尾空白 → Unicode 标点归一化），
  每一级扫完候选后再降级到下一级，避免微小格式差异导致整个补丁失败。
"""

from __future__ import annotations

from dataclasses import dataclass

BEGIN_PATCH = "*** Begin Patch"
END_PATCH = "*** End Patch"
ADD_FILE = "*** Add File: "
DELETE_FILE = "*** Delete File: "
UPDATE_FILE = "*** Update File: "
MOVE_TO = "*** Move to: "
END_OF_FILE = "*** End of File"

_UNICODE_PUNCT_MAP = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u00a0": " ",
        "\u2002": " ",
        "\u2003": " ",
        "\u2004": " ",
        "\u2005": " ",
        "\u2006": " ",
        "\u2007": " ",
        "\u2008": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\u202f": " ",
        "\u205f": " ",
        "\u3000": " ",
    }
)


class PatchParseError(ValueError):
    """补丁语法错误，带原始 1-based 行号。"""

    def __init__(self, line_number: int, reason: str) -> None:
        self.line_number = line_number
        self.reason = reason
        super().__init__(f"[PATCH_PARSE_ERROR] 第 {line_number} 行: {reason}")


@dataclass(frozen=True)
class PatchHunk:
    line_number: int
    context_anchor: str | None
    old_lines: tuple[str, ...]
    new_lines: tuple[str, ...]
    is_eof: bool = False


@dataclass(frozen=True)
class AddFileOp:
    path: str
    content: str


@dataclass(frozen=True)
class DeleteFileOp:
    path: str


@dataclass(frozen=True)
class UpdateFileOp:
    path: str
    move_to: str | None
    hunks: tuple[PatchHunk, ...]


PatchOperation = AddFileOp | DeleteFileOp | UpdateFileOp


@dataclass(frozen=True)
class MatchFailure:
    line_number: int
    phase: str  # "context" | "old_lines"
    cursor: int
    pattern: tuple[str, ...]


@dataclass(frozen=True)
class ApplyResult:
    ok: bool
    after: str | None = None
    failure: MatchFailure | None = None


def _normalize_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _strip_heredoc(lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    start = 0
    end = len(lines)
    while start < end and not lines[start][1].strip():
        start += 1
    while end > start and not lines[end - 1][1].strip():
        end -= 1
    if start < end:
        first = lines[start][1].strip()
        if first in {"<<EOF", "<<'EOF'", '<<"EOF"'}:
            if end - 1 <= start or not lines[end - 1][1].rstrip().endswith("EOF"):
                raise PatchParseError(lines[start][0], "heredoc 缺少结束行 EOF")
            start += 1
            end -= 1
    while start < end and not lines[start][1].strip():
        start += 1
    while end > start and not lines[end - 1][1].strip():
        end -= 1
    return lines[start:end]


def parse_patch(patch_text: str) -> tuple[PatchOperation, ...]:
    """解析完整 Codex 风格补丁文本为有序操作序列。"""
    raw_lines = [
        (idx + 1, line) for idx, line in enumerate(_normalize_lf(patch_text).split("\n"))
    ]
    lines = _strip_heredoc(raw_lines)
    if not lines or lines[0][1].strip() != BEGIN_PATCH:
        line_no = lines[0][0] if lines else 1
        raise PatchParseError(line_no, f"补丁必须以 {BEGIN_PATCH!r} 开头")
    if lines[-1][1].strip() != END_PATCH:
        raise PatchParseError(lines[-1][0], f"补丁必须以 {END_PATCH!r} 结尾")

    body = lines[1:-1]
    ops: list[PatchOperation] = []
    idx = 0
    while idx < len(body):
        line_no, line = body[idx]
        stripped = line.strip()
        if not stripped:
            idx += 1
            continue
        if stripped.startswith(ADD_FILE):
            path = stripped[len(ADD_FILE) :].strip()
            if not path:
                raise PatchParseError(line_no, "Add File 缺少路径")
            idx += 1
            added: list[str] = []
            while idx < len(body) and not _is_file_header(body[idx][1]):
                ln, raw = body[idx]
                if not raw.startswith("+"):
                    raise PatchParseError(ln, "Add File 的内容行必须以 '+' 开头")
                added.append(raw[1:])
                idx += 1
            content = "".join(f"{item}\n" for item in added)
            ops.append(AddFileOp(path=path, content=content))
            continue

        if stripped.startswith(DELETE_FILE):
            path = stripped[len(DELETE_FILE) :].strip()
            if not path:
                raise PatchParseError(line_no, "Delete File 缺少路径")
            ops.append(DeleteFileOp(path=path))
            idx += 1
            continue

        if stripped.startswith(UPDATE_FILE):
            path = stripped[len(UPDATE_FILE) :].strip()
            if not path:
                raise PatchParseError(line_no, "Update File 缺少路径")
            idx += 1
            move_to: str | None = None
            if idx < len(body) and body[idx][1].strip().startswith(MOVE_TO):
                move_to = body[idx][1].strip()[len(MOVE_TO) :].strip()
                if not move_to:
                    raise PatchParseError(body[idx][0], "Move to 缺少目标路径")
                idx += 1

            hunks: list[PatchHunk] = []
            first_hunk = True
            while idx < len(body) and not _is_file_header(body[idx][1]):
                hunk_line_no, raw = body[idx]
                if raw.strip() == END_PATCH:
                    idx += 1
                    continue
                context_anchor: str | None = None
                if raw.startswith("@@"):
                    anchor = raw[2:].strip()
                    context_anchor = anchor if anchor else None
                    idx += 1
                elif not first_hunk:
                    raise PatchParseError(hunk_line_no, "后续修改块必须以 '@@' 开头")
                first_hunk = False

                old_lines: list[str] = []
                new_lines: list[str] = []
                is_eof = False
                while idx < len(body) and not _is_file_header(body[idx][1]):
                    ln, hline = body[idx]
                    if hline.startswith("@@"):
                        break
                    if hline.strip() == END_OF_FILE:
                        is_eof = True
                        idx += 1
                        while idx < len(body) and not body[idx][1].strip():
                            idx += 1
                        break
                    if hline == "":
                        old_lines.append("")
                        new_lines.append("")
                    elif hline.startswith(" "):
                        old_lines.append(hline[1:])
                        new_lines.append(hline[1:])
                    elif hline.startswith("-"):
                        old_lines.append(hline[1:])
                    elif hline.startswith("+"):
                        new_lines.append(hline[1:])
                    else:
                        raise PatchParseError(
                            ln, "Update File 修改行必须以空格、'+' 或 '-' 开头"
                        )
                    idx += 1
                if not old_lines and not new_lines:
                    raise PatchParseError(hunk_line_no, "修改块不能为空")
                hunks.append(
                    PatchHunk(
                        line_number=hunk_line_no,
                        context_anchor=context_anchor,
                        old_lines=tuple(old_lines),
                        new_lines=tuple(new_lines),
                        is_eof=is_eof,
                    )
                )
            if not hunks:
                raise PatchParseError(line_no, "Update File 至少需要一个非空修改块")
            ops.append(UpdateFileOp(path=path, move_to=move_to, hunks=tuple(hunks)))
            continue

        raise PatchParseError(line_no, f"无法识别的补丁头: {stripped!r}")

    return tuple(ops)


def _is_file_header(line: str) -> bool:
    stripped = line.strip()
    return (
        stripped.startswith(ADD_FILE)
        or stripped.startswith(DELETE_FILE)
        or stripped.startswith(UPDATE_FILE)
    )


def _norm_exact(line: str) -> str:
    return line


def _norm_rstrip(line: str) -> str:
    return line.rstrip()


def _norm_strip(line: str) -> str:
    return line.strip()


def _norm_unicode(line: str) -> str:
    return line.strip().translate(_UNICODE_PUNCT_MAP)


_MATCH_LEVELS = (_norm_exact, _norm_rstrip, _norm_strip, _norm_unicode)


def _seek_sequence(
    source_lines: list[str],
    pattern: tuple[str, ...],
    start: int,
    *,
    eof: bool = False,
) -> int | None:
    if not pattern:
        return start
    pat_len = len(pattern)
    if pat_len > len(source_lines):
        return None
    search_start = max(0, len(source_lines) - pat_len) if eof else max(0, start)
    max_index = len(source_lines) - pat_len
    if search_start > max_index:
        return None
    for normalizer in _MATCH_LEVELS:
        norm_pat = [normalizer(item) for item in pattern]
        for pos in range(search_start, max_index + 1):
            if all(
                normalizer(source_lines[pos + offset]) == norm_pat[offset]
                for offset in range(pat_len)
            ):
                return pos
    return None


def apply_hunks(content: str, hunks: tuple[PatchHunk, ...]) -> ApplyResult:
    """将有序 hunk 应用到 LF 文本，返回新文本或结构化匹配失败。"""
    normalized = _normalize_lf(content)
    source_lines = normalized.split("\n")
    if source_lines and source_lines[-1] == "":
        source_lines.pop()

    replacements: list[tuple[int, int, tuple[str, ...]]] = []
    cursor = 0

    for hunk in hunks:
        if hunk.context_anchor is not None:
            anchor_pos = _seek_sequence(source_lines, (hunk.context_anchor,), cursor)
            if anchor_pos is None:
                return ApplyResult(
                    ok=False,
                    failure=MatchFailure(
                        line_number=hunk.line_number,
                        phase="context",
                        cursor=cursor,
                        pattern=(hunk.context_anchor,),
                    ),
                )
            cursor = anchor_pos + 1

        if not hunk.old_lines:
            insert_at = len(source_lines)
            replacements.append((insert_at, 0, hunk.new_lines))
            continue

        pattern = hunk.old_lines
        new_lines = hunk.new_lines
        found = _seek_sequence(source_lines, pattern, cursor, eof=hunk.is_eof)
        if found is None and pattern and pattern[-1] == "":
            # 末尾空行容错重试
            trimmed_pattern = pattern[:-1]
            trimmed_new = new_lines[:-1] if new_lines and new_lines[-1] == "" else new_lines
            found = _seek_sequence(
                source_lines, trimmed_pattern, cursor, eof=hunk.is_eof
            )
            if found is not None:
                pattern = trimmed_pattern
                new_lines = trimmed_new
        if found is None:
            return ApplyResult(
                ok=False,
                failure=MatchFailure(
                    line_number=hunk.line_number,
                    phase="old_lines",
                    cursor=cursor,
                    pattern=hunk.old_lines,
                ),
            )
        replacements.append((found, len(pattern), new_lines))
        cursor = found + len(pattern)

    # 按起始位置稳定排序后反序替换，避免偏移相互影响
    rebuilt = list(source_lines)
    for start, old_len, new_lines in reversed(
        sorted(replacements, key=lambda item: item[0])
    ):
        rebuilt[start : start + old_len] = list(new_lines)

    after = "\n".join(rebuilt) + "\n" if rebuilt else ""
    return ApplyResult(ok=True, after=after)
