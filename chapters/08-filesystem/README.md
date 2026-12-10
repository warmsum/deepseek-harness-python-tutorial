# 08｜文件系统与结构化补丁

> 运行方式：连接 DeepSeek API ｜ 源码目录：`chapters/08-filesystem/src/`

前七章的智能体已经把对话、日志、持久化和上下文管理全部理顺，但它手里还只有内存里的计算器。要让它真正进入代码仓库改文件，光把 Python 的 `open()` 和 `write_text()` 包成工具远远不够。只要允许模型动硬盘，马上要正面解决三个真实工程问题：

- **写边界**：模型或网页里的恶意提示试图写入 `../../.ssh/authorized_keys`，或者写入工作区内部一个指向 `/etc` 的符号链接，怎样在落盘之前把它拦死？
- **编辑形态与容错**：全量 `write` 重写几百行代码又贵又容易误删无关代码；单处精确替换 `edit` 碰到多文件改造、或者模型把中文弯引号打成 ASCII 直引号时，又动不动匹配失败。
- **并发覆盖**：模型五分钟前读了 `app.py`，期间你在编辑器里顺手改了两行并保存，模型接着基于旧印象写回去，你的改动就会被无声无息覆盖。

这一章实现完整的文件能力层：路径围栏 `SandboxPolicy`、六个文件工具（`read`、`write`、`edit`、`apply_patch`、`grep`、`glob`）以及可插拔的读后写版本检查 `ObservationTracker`。

## 运行这一章

```bash
uv run python chapters/08-filesystem/src/demo.py
```

脚本会在临时工作区里先演练 `apply_patch` 的四级容错匹配（磁盘文件里是中文破折号 `—` 和弯引号 `“”`，补丁里写普通 `-` 和 `"` 照样准确命中），接着让真实 DeepSeek 模型先读 `todo.txt`、调用工具修改、再复读确认磁盘内容：

```text
=== ① 本地验证 apply_patch 四级容错匹配（含弯引号/破折号归一化） ===
applied patch:
M notes.txt
更新后内容:
主题：学习-补丁
状态："完成"

=== ② 模型真实调用文件工具完成修改 ===
read({"path": "todo.txt"})
   1: 学习 sandbox
   2: 学习 subagent
(End of file - total 2 lines)
apply_patch(...) / edit(...)
read({"path": "todo.txt"})
   1: 复习 sandbox
   2: 学习 subagent
```

## 路径围栏：`SandboxPolicy`

`src/sandbox.py` 划分了三档写权限：`read-only`（禁止一切写入）、`workspace-write`（仅允许写工作区目录树内）、`danger-full-access`（放开路径限制）。所有写、改、删、移动操作动盘前都必须过一遍 `policy.fence_write(path)`：

```python
def fence_write(self, path: str | Path) -> Path:
    resolved = Path(path).resolve()
    if self.mode == READ_ONLY:
        raise SandboxDeniedError("当前为 read-only 模式，禁止写入文件")
    if self.mode == WORKSPACE_WRITE and not resolved.is_relative_to(self.workspace):
        raise SandboxDeniedError(
            f"路径 {resolved} 超出工作区 {self.workspace}"
        )
    return resolved
```

这里最容易犯错的是直接用字符串 `startswith` 比对路径。`Path(path).resolve()` 会把 `..` 相对跳转和符号链接全部展开成真实的物理规范路径，再用 `is_relative_to()` 判定归属，彻底堵住 `workspace/../outside` 和符号链接穿透两条旁路。

## `edit` 与结构化补丁 `apply_patch`

改单个小片段时，`edit_file()` 的 `old_string -> new_string` 非常直接：默认要求 `old_string` 在目标文件中恰好出现一次；找不到报 `[FS_EDIT_NOT_FOUND]`，出现多次报 `[FS_AMBIGUOUS_EDIT]`，迫使模型补充前后几行上下文或者显式开启 `replace_all=True`。

但只要碰到“一次同时改三个文件”或者“同一个文件里改两段不相邻的代码”，反复发五六次 `edit` 既慢又碎。DeepSeek Harness 从 `dsh-v0.2.3-alpha.2` 起默认在 `edit` 旁同时提供 Codex 风格的 **`apply_patch`** 工具，一段结构化补丁就能声明 `Add File`、`Delete File`、`Update File` 和 `Move to`：

```text
*** Begin Patch
*** Update File: notes.txt
@@
 主题：学习-补丁
-状态："待办"
+状态："完成"
*** End Patch
```

`src/patch.py` 是完全不碰文件系统 I/O 的纯文本解析与匹配引擎。`parse_patch()` 遇到语法错误会抛出带原始 1-based 行号的 `PatchParseError`；`apply_hunks()` 落地最核心的**四级容错匹配**：

```python
_MATCH_LEVELS = (_norm_exact, _norm_rstrip, _norm_strip, _norm_unicode)

def _seek_sequence(source_lines, pattern, start, *, eof=False) -> int | None:
    ...
    for normalizer in _MATCH_LEVELS:
        norm_pat = [normalizer(item) for item in pattern]
        for pos in range(search_start, max_index + 1):
            if all(
                normalizer(source_lines[pos + offset]) == norm_pat[offset]
                for offset in range(pat_len)
            ):
                return pos
    return None
```

四级顺序依次是：逐字精确匹配 → 去掉行尾空白 → 去掉首尾空白 → 把 Unicode 破折号、弯引号和不间断空格映射到 ASCII。每一级都会先扫完当前游标之后的全部候选位置，确实找不到才降级到下一级。找到所有 hunk 后，按起始行号排序再**反序替换**，避免前面插入或删除行把后面 hunk 的行号偏移搞乱。

`apply_patch_file()` 还把“全部校验并算出新文本”和“真正落盘写文件”分成两个阶段：多文件补丁里只要第 3 个文件匹配失败或越出围栏，前 2 个文件也不会被改坏一半。

## 可插拔的读后写保护：`ObservationTracker`

`src/fs_tools.py` 里的 `ObservationTracker` 用极小代价防止模型盲覆盖用户改动：

- 每次 `read_file()` 读取文件时，以规范化绝对路径为键记下 `path.stat().st_mtime_ns`；
- 之后 `write_file()`、`edit_file()` 和 `apply_patch_file()` 修改已有文件前先调用 `tracker.check_write(target)`：从未读过报 `[FS_NOT_OBSERVED]`，读过但磁盘上的 `mtime` 变了报 `[FS_STALE_VERSION]`，提示模型重新 `read` 再写。

所有文件工具的 `tracker` 参数都支持传入 `None`。在官方 `dsh-v0.2.3` 中，先读后改被抽成独立的策略插件 `fs-observation-policy`（默认按需启用），不再焊死在底层文件工具里——用策略与执行分离，把选择权留给具体部署。

## 延伸：对照 DSH 官方源码

文件层在官方由四个包协作完成：[`packages/fs/fs-sandbox/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/fs/fs-sandbox/README.zh.md) 管理写边界，[`packages/fs/fs-patch/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/fs/fs-patch/README.zh.md) 实现完整的 Codex 风格补丁解析与四级匹配，[`packages/fs/fs-observation-policy/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/fs/fs-observation-policy/README.zh.md) 监听 `fs/write-intent` 与 `fs/edit-intent` 实现可选的先读后改守卫，[`packages/fs/tool-fs/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/fs/tool-fs/README.zh.md) 暴露最终模型工具并内置 ripgrep 搜索。

## 动手试试

1. 在临时工作区里建一个指向工作区外部文件的符号链接 `ln -s /tmp/outside.txt workspace/link.txt`，分别用 `write_file` 和 `apply_patch_file` 尝试写入它，确认 `SandboxPolicy.fence_write()` 在展开符号链接后准确拦截。
2. 先 `read_file()` 读一个文件，再用普通 Python 写入修改它的内容（改变 `mtime`），接着调 `edit_file()` 或 `apply_patch_file()`，验证 `[FS_STALE_VERSION]` 触发并保住外部改动。
3. 写一段包含两个 `@@` 修改块的补丁同时修改同一文件的第 2 行和第 10 行（其中第 2 行多插入 3 行），单步跟踪 `apply_hunks()` 里的反序替换逻辑，体会如果改成正序替换会发生什么错位。
