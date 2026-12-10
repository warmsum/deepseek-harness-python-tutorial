# 03｜事件溯源会话（Session）

> 运行方式：连接 DeepSeek API ｜ 源码目录：`chapters/03-session-log/src/`

第 02 章用一个普通的 `history: list[Message]` 就跑通了工具循环。但只要把智能体再往前推进一步——同时加上磁盘持久化、实时终端展示和长上下文压缩——这张列表立刻就会处处打架：

1. 过程记录和模型输入混在一起。界面和排障需要知道“现在是第几轮第几步、发给模型的是哪套工具清单、工具耗时多久”，但把这些过程事件塞进 `messages` 发给模型只会浪费 token、制造噪音。
2. 多方消费容易失步。模型请求要读它、持久化要写它、UI 要渲染它，如果各自拷贝一份列表维护，很快就会出现“屏幕显示的、磁盘存的和发给模型的各不相同”。
3. 上下文压缩要“改视图不改历史”。第 07 章我们要把几万字的旧工具输出缩成几行摘要发给模型，但审计和崩溃恢复依然要求保留完整原文。直接拿普通 `list` 删改元素，原文一覆盖就彻底没了。

DeepSeek Harness 用**事件溯源（Event Sourcing）**一劳永逸地解开这个死结：系统只维护一份**只允许追加、写入后永久不可改**的事件日志 `Session`；发给模型的 `messages` 数组不再是源数据，而是随时从日志投影出来的派生视图。

## 运行这一章

```bash
uv run python chapters/03-session-log/src/demo.py
```

输出分四块，把事件日志、实时订阅、消息投影和无损重放串成一条完整链路：

```text
=== ① 订阅者视角 ===
  [订阅者] 看到新事件 #0 turn/start
  ...

=== ② 事件日志原文（唯一事实来源） ===
  #0  turn/start           {'turn': 1}
  #1  step/start           {'turn': 1, 'step': 1}
  #2  system/message       {'turn': 1, 'step': 1, 'content': '你是一个数学助手……'}
  #3  user/message         {'content': '1+2*3 等于几？'}
  #4  request/header       {'header': {'config': {...}, 'tools': (...)}, 'reason': 'initial'}
  #5  assistant/message    {'content': '', 'tool_calls': ({'id': 'call_00_...', ...},)}
  #6  tool/call            {'call_id': 'call_00_...', 'name': 'calculator', 'arguments': '{"expression": "1+2*3"}'}
  #7  tool/result          {'call_id': 'call_00_...', 'content': '7.0', 'is_error': False}
  #8  step/end             {'turn': 1, 'step': 1}
  #9  step/start           {'turn': 1, 'step': 2}
  #10 assistant/message    {'content': '1 + 2 × 3 = 7。', 'tool_calls': ()}
  #11 step/end             {'turn': 1, 'step': 2}
  #12 turn/end             {'turn': 1, 'reason': 'completed'}

=== ③ 派生消息：模型看到的历史（derive_messages 投影） ===
  [system] 你是一个数学助手……
  [user] 1+2*3 等于几？
  [assistant → 请求工具] calculator({"expression": "1+2*3"})
  [tool → 结果] 7.0
  [assistant] 1 + 2 × 3 = 7。

=== ④ 重放：同一份日志 → 新会话 → 完全相同的消息历史 ===
  重放派生 5 条消息，与原始派生一致: True
```

13 条原始事件里，`turn/start`、`step/start`、`request/header`、`tool/call`、`step/end`、`turn/end` 完整保留了运行轨迹，却自动不进入模型消息；投影后干干净净只剩模型真正需要的 5 条消息。

## 一份日志，多份视图

拆成“不可变事件日志 + 多路派生投影”后，整张数据流非常清晰：

```text
                     ┌──────────────────────────┐
   append() ───────▶ │  Session（不可变事件日志）  │
   (唯一写入入口)      │  #0 turn/start           │
                     │  #1 step/start           │
                     │  #2 system/message       │───▶ derive_messages() ──▶ 发给模型
                     │  #3 user/message         │───▶ subscribe()       ──▶ 实时展示 / 持久化
                     │  #4 request/header       │───▶ from_log()        ──▶ 崩溃恢复与调试重放
                     │  #5 assistant/message    │
                     │  #6 tool/call / result   │
                     └──────────────────────────┘
```

## 事件信封与深层冻结

看 `src/session.py` 中单条事件的数据结构：

```python
@dataclass(frozen=True)
class SessionEvent:
    seq: int
    type: str
    time: int
    data: Mapping[str, Any]
    surface_op: str | Mapping[str, Any] | None = None
    source_event_seqs: tuple[int, ...] = ()
```

每个字段都有硬职责：

- `seq` 从 0 开始严格连续递增，重放时缺一条或乱序立刻暴露；
- `time` 是 Unix 毫秒时间戳；
- `surface_op` 与 `source_event_seqs` 描述模型可见层（表层，surface）的演化方式。常规消息事件自动带 `surface_op="append"`；等到第 07 章做剪枝或摘要压缩时，我们往日志尾部追加一条 `surface_op={"op": "replace", "start_seq": ..., "end_seq": ...}` 的新事件，并用 `source_event_seqs` 列出被覆盖的全部旧序号——原事件一字不改，模型视图却立刻变短。

在 Python 里光靠 `@dataclass(frozen=True)` 防不住深层篡改：虽然不能改 `event.data = ...`，调用方依然可以偷偷执行 `event.data["tool_calls"].append(...)`。所以 `Session.append()` 在入库前会跑一遍递归校验 `_freeze_json()`：

- 把嵌套 `dict` 全部包装成禁止写入的 `FrozenDict`（调用 `__setitem__`、`pop`、`update` 全抛 `TypeError`）；
- 把所有 `list` 转为 `tuple`；
- 直接拒绝 `NaN`、`Infinity`、`-0.0`、循环引用和非 JSON 对象（如函数、集合），保证写进日志的每一条事件都能无损序列化到磁盘。

哪怕调用方在 `session.append("user/message", payload)` 之后立刻去改原 `payload` 字典，已经落进 `Session` 的事件快照也丝毫不受影响。

## Session V3 表层语义与系统提示词

按照 DeepSeek Harness 的 Session V3 语义，只有四类事件进入模型可见表层：

```python
SURFACE_EVENT_TYPES = frozenset(
    {"system/message", "user/message", "assistant/message", "tool/result"}
)
```

系统提示词不再藏在请求头配置里，而是作为正式的 `system/message` 表层事件记录。`record_system_prompt()` 很克制：如果新提示词和上一条记录完全一样且表层没发生过替换，就不重复追加；如果变了，就记一条新事件。而 `request/header` 只记录模型路由与工具 schema（并且禁止把 `system` 或空 `tools` 塞进 header）。

投影时，`derive_messages()` 先调用 `_surface_events()` 折叠全部表层操作——逐条校验每次 `replace` 引用的旧节点真实存在、范围合法、`source_event_seqs` 覆盖完整、以及 `tool/result` 替换只能修改 `content` 而不许改 `call_id`——再通过 `_derive_event_message()` 把折叠后的表层节点映射成发给模型的 `list[Message]`。

## `from_log()`：用重放验证日志自洽

`Session.from_log(events)` 接收任意事件序列，重新跑一遍连续 `seq` 校验、整数时间戳校验、深层冻结和表层折叠检查，重建出一份全新 `Session`。只要日志完好，换一台机器、换一个时间点重放，得到的 `derive_messages()` 永远和当年一模一样。后面第 06 章的磁盘恢复、第 14 章的子智能体 `fork` 全都建立在这个方法之上。

## 延伸：对照 DSH 官方源码

在官方 `dsh-v0.2.3` 中，这一层拆成了三个职责清晰的包：[`packages/core/session/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/session/README.zh.md) 定义事件类型、表层规则与接口，[`packages/core/session-store/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/session-store/README.zh.md) 提供内存 `Session` 实现与增量投影（不必每次从头扫全量日志），[`packages/core/session-data/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/session-data/README.zh.md) 负责对接持久化后端打开和分支会话数据。

## 动手试试

1. 在 `src/demo.py` 中尝试把一段含 `float("nan")` 或自引用列表的字典喂给 `session.append()`，再尝试修改 `session.event_at(0).data["turn"] = 99`，观察校验与深层冻结如何把脏数据挡在门外。
2. 给 `Session` 写一个独立的投影函数 `derive_tool_stats(session)`，只读 `tool/call` 和 `tool/result` 事件，统计每个工具的调用次数与失败率，感受“一份日志支撑多路视图”的便利。
3. 思考一个真实合规需求：事件日志原则上只追加不删改，但如果用户误把一段生产私钥粘进了对话并要求彻底擦除，你会把“脱敏/清除”放在哪一层实现，既能清掉敏感字节，又不破坏事件序号 `seq` 的连续性？
