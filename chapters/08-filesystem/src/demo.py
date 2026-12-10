"""第 08 章 demo：结构化补丁 apply_patch 与受围栏保护的文件编辑。

运行（在项目根目录，需要 .env）：
    uv run python chapters/08-filesystem/src/demo.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from agent import DeepSeekClient, Tool, run_agent
from fs_tools import (
    ObservationTracker,
    apply_patch_file,
    edit_file,
    glob,
    grep,
    read_file,
    write_file,
)
from sandbox import WORKSPACE_WRITE, SandboxPolicy


def _path(workspace: Path, arguments: dict[str, Any]) -> Path:
    raw = arguments.get("path")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("path 必须是非空字符串")
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else workspace / candidate


def _optional_bool(arguments: dict[str, Any], name: str, default: bool) -> bool:
    value = arguments.get(name, default)
    if not isinstance(value, bool):
        raise TypeError(f"{name} 必须是布尔值")
    return value


def build_tools(
    workspace: Path, policy: SandboxPolicy, tracker: ObservationTracker
) -> list[Tool]:
    return [
        Tool(
            "read",
            "读取工作区文件。修改已有文件前必须先调用 read。",
            {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            lambda args: read_file(_path(workspace, args), tracker),
        ),
        Tool(
            "write",
            "创建文件或覆盖已经读取且未被外部修改的文件。",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            lambda args: write_file(
                _path(workspace, args), str(args["content"]), policy, tracker
            ),
        ),
        Tool(
            "edit",
            "按精确字符串替换文件中的一段原文；文件必须先读取。",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["path", "old_string", "new_string"],
            },
            lambda args: edit_file(
                _path(workspace, args),
                str(args["old_string"]),
                str(args["new_string"]),
                policy,
                tracker,
                _optional_bool(args, "replace_all", False),
            ),
        ),
        Tool(
            "apply_patch",
            (
                "应用 Codex 风格结构化补丁（支持 Add/Delete/Update File 与多块修改）。"
                "格式：*** Begin Patch / *** Update File: <path> / @@ / -old / +new / *** End Patch。"
            ),
            {
                "type": "object",
                "properties": {"patch": {"type": "string"}},
                "required": ["patch"],
            },
            lambda args: apply_patch_file(
                str(args["patch"]), workspace, policy, tracker
            ),
        ),
        Tool(
            "grep",
            "在工作区文本文件中搜索正则表达式。",
            {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
            },
            lambda args: grep(workspace, str(args["pattern"])),
        ),
        Tool(
            "glob",
            "按 glob 模式列出工作区文件。",
            {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
            },
            lambda args: glob(workspace, str(args["pattern"])),
        ),
    ]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp) / "workspace"
        workspace.mkdir()
        policy = SandboxPolicy(WORKSPACE_WRITE, workspace)
        tracker = ObservationTracker()

        print("=== ① 本地验证 apply_patch 四级容错匹配（含弯引号/破折号归一化） ===")
        sample = workspace / "notes.txt"
        sample.write_text("主题：学习\u2014补丁\n状态：\u201c待办\u201d\n", encoding="utf-8")
        read_file(sample, tracker)
        patch_summary = apply_patch_file(
            "*** Begin Patch\n"
            "*** Update File: notes.txt\n"
            "@@\n"
            " 主题：学习-补丁\n"
            '-状态："待办"\n'
            '+状态："完成"\n'
            "*** End Patch\n",
            workspace,
            policy,
            tracker,
        )
        print(patch_summary)
        print("更新后内容:\n" + sample.read_text(encoding="utf-8"))

        print("=== ② 模型真实调用文件工具完成修改 ===")
        target = workspace / "todo.txt"
        target.write_text("学习 sandbox\n学习 subagent\n", encoding="utf-8")
        result = run_agent(
            DeepSeekClient(),
            build_tools(workspace, policy, tracker),
            (
                f"你是文件维护助手。工作区是 {workspace}。路径优先使用相对路径。"
                "修改已有文件前必须先 read，修改后再次 read 确认。"
            ),
            (
                "请实际使用文件工具：读取 todo.txt，用 apply_patch 或 edit 把"
                "“学习 sandbox”改为“复习 sandbox”，再读取确认并汇报结果。"
            ),
        )

        for trace in result.traces:
            print(f"{trace.name}({trace.arguments})")
            print(trace.result)
        print(f"\n模型最终回答: {result.final_text}")
        print(f"\n磁盘最终内容:\n{target.read_text(encoding='utf-8')}")


if __name__ == "__main__":
    main()
