# 06｜会话持久化与崩溃恢复

> 运行方式：连接 DeepSeek API ｜ 源码目录：`chapters/06-persistence/src/`

到第 05 章为止，会话事件全部待在进程内存里。用户按一次 Ctrl+C、笔记本合盖休眠、或者机器突然断电，跑了二十分钟的对话和工具记录就会荡然无存。

把日志存到磁盘听起来不难，但真正动手写一个经得起崩溃考验的存储层，会立刻撞上三个具体难题：

- 首次建文件写到一半断电，磁盘上留下半个残缺文件；
- 每加一条事件就把整个几十兆的文件重写一遍，既慢又会在并发写入时互相覆盖；
- 进程在发起工具调用之后、写回结果之前崩溃，重启时日志里挂着一条孤零零的 `tool/call`，下一次请求直接因为缺少配对 `tool/result` 被模型接口拒收。

这一章用“首行版本头 + 首次硬链接原子发布 + 后续增量追加 + 关键检查点 + 断尾修复”解决这四个问题。

## 运行这一章

```bash
uv run python chapters/06-persistence/src/demo.py
```

脚本会在临时目录里跑完一次带检查点保存的真实工具对话，展示第二次保存只追加新增事件；随后故意往文件末尾写入一段不完整的残缺 JSON 和一条未配对的 `tool/call`，再调用 `load()` 把会话完整救回，输出类似下面这样：

```text
=== ① 带检查点运行真实任务 ===
  检查点触发次数: 4
  持久化事件总数: 13

=== ② 模拟写入中断（torn tail）与未闭合工具调用 ===
  load() 修复前文件字节数: ... -> 修复后截断到最后一个完整换行符
  恢复器自动补齐事件: tool/result [TOOL_OUTCOME_UNKNOWN] -> step/end -> turn/end (interrupted)
  重放 derive_messages() 合法性校验通过
```

## 首次原子发布，后续只追加：`JsonlStore.save()`

JSONL（JSON Lines）的磁盘格式极度克制：第 1 行写格式和版本头（`{"format": "mini-harness-jsonl", "version": 2}`），之后每一行是一个独立的 JSON 事件对象。它与第 03 章的只追加事件日志天生绝配——新增事件只需往文件末尾追加一行，根本不用碰前面已经落盘的历史。

打开 `src/persistence.py`，`save()` 明确区分“首次创建”和“后续增量追加”：

```python
def save(self, session: Session) -> None:
    self.path.parent.mkdir(parents=True, exist_ok=True)
    if not self.path.exists():
        lines = [
            _header_line(),
            *(_event_line(event) for event in session.snapshot_events()),
        ]
        tmp_path = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
        try:
            with tmp_path.open("x", encoding="utf-8") as file:
                file.write("\n".join(lines) + "\n")
                file.flush()
                os.fsync(file.fileno())
            os.link(tmp_path, self.path)
        except FileExistsError as error:
            raise RuntimeError(f"会话文件已由另一个写入方创建: {self.path}") from error
        finally:
            tmp_path.unlink(missing_ok=True)
        return

    persisted, torn_offset = self._read_records()
    if torn_offset is not None:
        raise ValueError("会话文件存在残缺尾行；请先 load() 修复后再保存")
    current = session.snapshot_events()
    if len(persisted) > len(current) or tuple(persisted) != current[: len(persisted)]:
        raise ValueError("会话文件不是当前日志的前缀，拒绝覆盖既有历史")
    pending = current[len(persisted) :]
    if not pending:
        return
    with self.path.open("a", encoding="utf-8") as file:
        for event in pending:
            file.write(_event_line(event) + "\n")
        file.flush()
        os.fsync(file.fileno())
```

这段代码里有两处很见功夫的保护：

- 首次发布先写同目录唯一临时文件并调用 `os.fsync()` 刷盘，再用 `os.link()` 硬链接成正式文件。相比直接 `os.replace()`，`os.link()` 在目标已经存在时会抛出 `FileExistsError`，防止两个进程同时建同名会话时悄悄覆盖对方。
- 后续追加前先核对磁盘上已有事件确实是当前内存日志的精确前缀，再只把多出来的 `pending` 几行追加到末尾并 `fsync`，已经写好的历史字节永不重写。

## 检查点（Checkpoint）：副作用发生前先落盘

等到整轮结束才调一次 `save()` 会留下危险的空白窗：如果模型刚执行完一个修改文件的工具，结果还没写入磁盘进程就崩了，重启后日志里连“曾经调过这个工具”都查不到。

`src/checkpoint.py` 里的 `CheckpointPolicy` 在四道关口之前强制刷盘：

```python
class CheckpointPolicy:
    def before_model(self, session: Session) -> None:
        self.flush(session)  # 请求前缀落盘后再发网络请求

    def before_tool(self, session: Session, *, nested: bool = False) -> None:
        if not nested:
            self.flush(session)  # tool/call 落盘后再执行外部副作用

    def before_step(self, session: Session) -> None:
        self.flush(session)  # 上一步结果落盘后再进下一步

    def before_retry(self, session: Session) -> None:
        self.flush(session)  # 重试调度事件落盘后再开始退避等待
```

一旦任何一道检查点保存失败（比如磁盘满、目录只读），异常直接打断后续操作，确保不会在丢失日志的情况下悄悄产生外部副作用。

## 崩溃修复：只修残缺尾行，绝不遮盖中间损坏

打开已有日志时，`JsonlStore.load()` 对损坏的态度黑白分明：

1. **只有文件末尾缺少换行符的最后一段**，才能断定是一次被崩溃掐断的残缺写入（torn tail）。`_read_records()` 记下上一个完整换行符的偏移量 `torn_offset`，`load()` 将文件精确截断到该位置并 `fsync`，保住前面全部完好记录。
2. **文件中间任何一行坏了、哪怕末行带了换行符却不是合法 JSON、或者 `seq` 不连续**，立刻抛异常拒绝加载。绝不能借着“自动修复”偷偷丢掉损坏行后面的数据。

截断残缺尾行后，`_append_recovery_closers()` 还会扫描所有事件，把崩溃时晾在半空的开放边界逐一闭合：

- 对于已经落盘 `tool/call` 却缺少对应 `tool/result` 的调用，自动补一条带 `[TOOL_OUTCOME_UNKNOWN]` 的错误结果——明确告诉模型“这次调用可能已经执行过也可能没执行，结果未知，请先检查现场”，而不是撒谎说工具从未运行过；
- 对于未闭合的 `step/start` 和 `turn/start`，依次补齐 `step/end` 与 `turn/end (reason="interrupted")`。

恢复后的 `Session` 立刻重新满足所有协议不变量，可以无缝接着下一轮对话继续跑。

## 延伸：对照 DSH 官方源码（JSONL 与 SQLite 双后端）

在官方 `dsh-v0.2.3` 中，会话存储拆成了统一数据层接口 [`packages/core/session-data/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/session-data/README.zh.md) 和可插拔持久化后端：[`packages/session/session-persistence-jsonl/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/session/session-persistence-jsonl/README.zh.md)（增加 zstd 压缩帧、进程锁与 V0→V4 历史格式迁移）以及新增的 [`packages/session/session-persistence-sqlite/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/session/session-persistence-sqlite/README.zh.md)（把事件按行存入 SQLite 表并维护派生索引，显著加速多会话检索）。检查点策略则独立在 [`packages/session/session-checkpoint-policy/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/session/session-checkpoint-policy/README.zh.md) 中。掌握了“前缀校验 + 检查点 + 崩溃闭合”三条核心不变量后，无论底层落盘到 JSONL 还是 SQLite，上层循环的语义都完全一致。

## 动手试试

1. 把 `src/demo.py` 里的临时路径改成当前目录下的 `debug_session.jsonl`，跑完后直接打开文件逐行对照，看看每一条事件与 `surface_op` 在磁盘上的真实表示。
2. 人工在 `debug_session.jsonl` 第 3 行删掉一个右花括号再调用 `JsonlStore.load()`，确认程序立刻拒绝；再还原第 3 行、往文件末尾追加一段不含换行符的 `{"seq": 99, "ty`，验证 `load()` 会精准截断回上一个换行符并恢复全部前置事件。
3. 尝试用 Python 标准库 `sqlite3` 写一个极简 `SqliteStore`（建表 `events(seq INTEGER PRIMARY KEY, payload TEXT NOT NULL)`），实现和 `JsonlStore` 同名的 `save(session)` 与 `load()`，体会官方把存储抽象为可替换服务的好处。
