# 07｜上下文工程

> 运行方式：连接 DeepSeek API ｜ 源码目录：`chapters/07-context-engineering/src/`

哪怕 DeepSeek-V4.1-Flash 的上下文窗口已经达到 1,048,576 token，在真实开发任务里依然很容易遇到上下文膨胀：跑一次测试吐出八万字堆栈日志、连续读十几个大源文件、或者长会话聊到第五十轮，不仅离触顶报错越来越近，更早出现的副作用是每一步输入越来越慢、费用线性上涨、模型对早期约束的注意力明显下降。

解决长上下文不能靠“满了就把前半截对话全删了”。工具刚吐出的巨型输出、几十步前留下的老旧大结果、以及整段历史对话，各自的信息密度和丢失代价截然不同。DeepSeek Harness 把上下文控制拆成四道从轻到重、层层配合的防线：

1. **计量（`TokenMeter`）**：请求前估算当前消息与工具说明占窗口的百分比；
2. **外存（`SpillPolicy`）**：工具刚返回超大结果时，按 token 预算把完整正文存盘，只把首尾预览和读取路径交给模型；
3. **剪枝（`ToolResultPruner`）**：上下文压力越过 80% 时，把历史中较早的大工具结果原地替换成短预览，原日志一字不丢；
4. **摘要压缩（`compact`）**：压力仍高时，保留尾部最近对话，让模型把较早的一整段历史浓缩成结构化检查点消息。

## 运行这一章

```bash
uv run python chapters/07-context-engineering/src/demo.py
```

脚本用 4,000 token 的教学小窗口让压力迅速跨过 80%，依次演示剪枝、按 token 预算外存和真实模型摘要压缩：

```text
=== ① 工具结果剪枝：表层变短，原事件仍保留 ===
  replacement: 1 条
  表层字符数: 330 → 96
  原事件仍完整: True

=== ② spill：完整结果落盘，模型只收预算内预览 ===
  原文长度: 1205 字符 -> 模型收到预览: ... 字符（含落盘路径与分页读取提示）

=== ③ 计量：压力爬升 ===
  [18 条]  83.3%  ← 达到 80% 阈值
  ...
  [24 条] 110.8%  ← 达到 80% 阈值

=== ⑤ 压缩结果 ===
  ok: True（压力降到阈值以下，压缩收敛）
  消息数：25 → 5
  token：4430 → 1554
  占用率：110.8% → 38.9%
```

## 先量血压再开药：`TokenMeter`

发请求前，客户端拿不到服务端的精确分词数，且不同模型分词表各异。`src/meter.py` 采用简单透明的启发式估算：每 4 个字符向上取整计 1 token，再加上角色开销、推理内容块开销以及全部工具 schema 的 JSON 长度：

```python
CHARS_PER_TOKEN = 4
ROLE_OVERHEAD = 4
BLOCK_OVERHEAD = 4

def estimate_tokens(text: str) -> int:
    return -(-len(text) // CHARS_PER_TOKEN)

class TokenMeter:
    def __init__(self, context_window: int = DEFAULT_CONTEXT_WINDOW) -> None:
        self.context_window = context_window  # 默认对齐官方 1_048_576

    def pressure(self, measurement: Measurement) -> Pressure:
        ratio = measurement.total_tokens / self.context_window
        return Pressure(
            total_tokens=measurement.total_tokens,
            context_window=self.context_window,
            ratio=ratio,
            over_threshold=ratio >= PRESSURE_THRESHOLD,  # 0.8
        )
```

`TokenMeter` 只负责测量和计算压力比例，不越权决定超阈值后要剪枝、压缩还是终止。把“量度”和“处置”拆开，后面无论加几种上下文策略都能共用同一把尺子。

## 刚出炉的超大结果：按 Token 预算外存（Spill）

工具刚执行完返回几万字日志时，最好当场挡在历史之外。在 `dsh-v0.2` 之后，官方将外存阈值从原来的字节数（50,000 bytes）统一升级为 **token 预算**（`maxInlineTokens: 12500`），让外存和 `TokenMeter` 用同一套标尺衡量成本。

看 `src/spill.py` 里 `SpillPolicy.transform()` 的核心流程：

```python
if (
    cap is None
    or estimate_tokens(text) <= cap
    or nested
    or tool_name == "read"
    or self.store is None
):
    return text

ref = self.store.save_text(...)
total_bytes = len(text.encode("utf-8"))
worst_notice = _notice(total_bytes, ref)
if estimate_tokens(worst_notice) > cap:
    return text

footer_tokens = estimate_tokens(f"\n\n{worst_notice}")
gap_tokens = estimate_tokens(_GAP)
preview_tokens = max(0, cap - footer_tokens - gap_tokens)
head, tail = _head_tail_by_tokens(text, preview_tokens)
```

这里有三个实战细节：

- 完整结果写入会话私有目录 `LocalSpillStore` 后，先从预算里扣掉路径提示语和 `\n\n[...]\n\n` 省略标记占用的 token，再把剩余预算均分给原文开头和结尾，确保拼出来的最终结果严格落在 `max_inline_tokens` 内；
- 模型收到预览末尾的提示（`Use the read tool with offset and limit to inspect this file.`），真需要细看中间某几百行时可以按行分页读回来；
- **`read` 工具本身绝不外存**，否则模型去分页读外存文件时又被外存成另一个文件，直接陷入无限套娃；磁盘写入失败时也立刻回退原文，绝不让内容凭空消失。

## 历史里的陈年大结果：只追加剪枝（Pruner）

有些工具结果刚返回时只有几千 token，没触发外存，但随着对话拉长，七八条陈旧结果叠在一起把总压力推过了 80%。这时 `src/pruner.py` 的 `ToolResultPruner` 就会出场。

它完全顺着第 03 章的事件溯源机制运作：扫描表层里超过字符阈值的旧 `tool/result`，不去修改原事件，而是在日志尾部追加一条审计事件 `compaction/prune` 和一条 `surface_op={"op": "replace", "start_seq": seq, "end_seq": seq}` 的精简版 `tool/result`（保留开头 `head_chars` 与结尾 `tail_chars`）。下一轮发请求时模型只看到短预览，而完整原事件依然稳稳躺在日志前面。

## 最后的兜底：结构化摘要压缩（Compaction）

如果剪完工具结果，上下文压力依然高于 80%，`src/compaction.py` 会启动整段历史压缩：

1. **留尾压头**：`select_shadowed_start()` 从对话末尾倒着累计 token，保留最近 16% 窗口预算的鲜活上下文（`messages[0]` 系统提示词保持不动），把 `[1..tail_start)` 划入待压缩区；
2. **复用前缀调用模型**：`build_summary_prompt()` 把 `system` 原文加被压缩区原文逐字重放，只在末尾追加官方结构化压缩指令，让服务端尽可能命中已有 KV Cache；
3. **必须真的变短才采纳**：摘要套上 `<compacted-summary>` 包装成检查点消息后，重新测算 token。如果新摘要比原来还长，或者压缩调用失败，按 `retries` 重试后直接保留原文继续运行，绝不做越压越长的负优化。

## 延伸：对照 DSH 官方源码

这一章对应官方四个独立包：[`packages/llm/token-meter/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/llm/token-meter/README.zh.md)（结合服务端返回的真实 usage 校准）、[`packages/spill/spill-policy/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/spill/spill-policy/README.zh.md)（按共享 token 预算同时管控文本与图片外存）、[`packages/compaction/compaction-tool-result-pruner/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/compaction/compaction-tool-result-pruner/README.zh.md) 和 [`packages/compaction/compaction-basic/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/compaction/compaction-basic/README.zh.md)。官方还针对多模态场景新增了 `compaction-image-offload` 插件，在图片超限时自动用占位符替换最老的图片。

## 动手试试

1. 在 `src/demo.py` 中把 `SpillPolicy(160, ...)` 的预算分别改成 `10`（装不下提示语）和 `500`（装得下整段），对比三种预算下的返回值。
2. 观察 `select_shadowed_start()`：假设对话倒数第二条是 `assistant(tool_calls)`、倒数第一条是对应的 `tool(result)`，且 `retain_ratio` 刚好卡在两条消息之间——切在中间会造成什么协议错误？动手给 `select_shadowed_start()` 补上“遇到 `role=='tool'` 时向前多退一步把对应 `assistant` 一起保留”的边界保护。
3. 拿一段 2,000 字纯中文和一段 2,000 字符纯英文分别测试 `estimate_tokens()`，思考为什么每 4 字符算 1 token 会低估中文，试着写一个区分 ASCII 与非 ASCII 字符的 5 行估算函数。
