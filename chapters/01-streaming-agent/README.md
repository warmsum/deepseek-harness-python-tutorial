# 01｜流式输出与消息组装

> 运行方式：连接 DeepSeek API ｜ 源码目录：`chapters/01-streaming-agent/src/`

打开任何大模型聊天界面，提交问题后文字都会像打字机一样逐字涌出来。把这层体验背后的代码摊开，马上会撞上写智能体要面对的第一个工程矛盾：终端上希望每收到几个字就立刻显示，对话历史里却绝不能存一堆零散分片。

如果每收到一个数据块就往历史里追加一条消息，下一轮发请求就会把几十条碎句子喂给模型；如果网络断在半路，连那半句话算不算有效回复都说不清。这一章从最底层的 HTTP 协议出发，用一百来行 Python 写出支持非流式、SSE 流式和完整消息组装的客户端，把“实时展示给用户”和“提交完整消息进历史”彻底拆成两层。

## 先把环境配好并跑通示例

确认本机有 Python 3.11+ 和 [uv](https://docs.astral.sh/uv/)，在仓库根目录安装依赖、配置 DeepSeek API Key，然后运行第 01 章：

```bash
uv sync
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY=sk-你的密钥
uv run python chapters/01-streaming-agent/src/demo.py
```

脚本会向 DeepSeek 发起三次真实请求：演示 1 等待整段回复一次返回，演示 2 边收分片边打印，演示 3 在收齐全部内容后组装出一条不可变的 `Message` 对象：

```text
============================================================
演示 1：非流式调用（一次拿回完整回答）
============================================================
完整回答：流式输出是指服务器在生成内容的同时，将数据分成小块连续发送给客户端，无需等待全部生成完毕即可逐步呈现。

============================================================
演示 2：流式调用（边生成边显示）
============================================================
逐分片输出：流式输出是一种边生成边传输的响应方式……
（总计收到 42 个分片）

============================================================
演示 3：组装（流式接收 → 提交一条不可变完整消息）
============================================================
进入历史的消息：role='assistant', 长度=48 字
```

## 一次模型调用在网络上究竟发了什么

调大模型不需要任何神秘封装，本质就是往 `https://api.deepseek.com/chat/completions` 发一个 HTTP POST 请求。请求体是 JSON，骨架就三个字段：

```json
{
  "model": "deepseek-flash",
  "messages": [
    { "role": "system", "content": "你是一个简洁的助手。" },
    { "role": "user", "content": "什么是流式输出？" }
  ],
  "stream": false
}
```

大语言模型接口本身是无状态的。服务端不会替你记住上一轮聊过什么，所以每一次请求都必须把希望模型看到的对话历史放进 `messages` 数组重新传过去。数组里的每条记录用 `role` 区分身份：

| role | 含义 | 作用 |
| --- | --- | --- |
| `system` | 系统指令 | 放在最前面，规定助手的身份与规则 |
| `user` | 用户输入 | 人提出的问题、补充要求或新任务 |
| `assistant` | 模型回复 | 模型自己之前说过的话 |

当 `stream` 设为 `false` 时，服务端会把整段回答生成完再一次性返回 JSON，正文在 `choices[0].message.content` 里。下一章加入工具调用时，只是在同一个 `message` 对象里多出一个 `tool_calls` 字段。

## 密钥读取顺序与不可变消息

打开 `src/client.py`，前两段代码定下了后面全书都要遵守的两条规矩。

第一条是凭据优先级。`load_api_key()` 先检查当前进程的环境变量 `os.getenv("DEEPSEEK_API_KEY")`，没有时才去项目根目录的 `.env` 文件中读取 `dotenv_values(env_path)`。这样当你在终端里临时用 `DEEPSEEK_API_KEY=sk-test uv run ...` 切换账号时，本地 `.env` 文件不会偷偷把它盖掉；如果两处都没配，程序在发请求前就给出清晰指引直接报错。

第二条是把消息锁死为不可变数据：

```python
@dataclass(frozen=True)
class Message:
    role: str
    content: str
```

后续章节里，同一条 `Message` 会同时被终端界面、事件日志、上下文长度估算器和持久化模块引用。只要有任何一个角落能顺手改写 `message.content`，排查“为什么发给模型的历史和屏幕看到的不一样”就会极其痛苦。加上 `frozen=True` 后，谁想篡改字段都会在运行时立刻触发 `FrozenInstanceError`（可以取消 `src/demo.py` 末尾的注释亲手试一次）。

## 非流式调用：最直白的基线

非流式版本 `DeepSeekClient.chat()` 只有二十行，用 `httpx.Client` 同步发 POST、检查 HTTP 状态码，然后取回 `choices[0]["message"]["content"]`：

```python
def chat(self, messages: list[Message]) -> str:
    with httpx.Client(timeout=60) as client:
        response = client.post(
            f"{self.BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.MODEL,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "stream": False,
            },
        )
        response.raise_for_status()
        data = response.json()
        return cast(str, data["choices"][0]["message"]["content"])
```

它简单、好调试，非常适合在后台做摘要压缩或短答复。但只要模型要写一整段代码或长分析，用户就得盯着空白终端干等十几秒。

## 流式调用：用异步生成器读取 SSE

把请求体里的 `"stream"` 改成 `True` 后，HTTP 响应不再是一整块 JSON，而是改走 SSE（Server-Sent Events，服务器推送事件）协议——服务端保持连接打开，每吐出几个字就往连接里推一帧 `data: ...` 文本：

```text
data: {"choices":[{"delta":{"content":"流式"}}]}

data: {"choices":[{"delta":{"content":"输出"}}]}

data: [DONE]
```

对比非流式响应，核心变化只有两点：正文从 `message.content` 变成了每一帧的增量 `delta.content`，最后以一条字面量 `[DONE]` 宣告正常结束。

在 Python 里，消费一条持续到来的网络流最顺手的写法是异步生成器（`async def` 配合 `yield`）。每解析出一片非空文本就立刻 `yield` 交给调用方打印，等待下一帧网络数据时挂起让出控制权：

```python
async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
    completed = False
    async with httpx.AsyncClient(timeout=60) as client:
        async with aconnect_sse(
            client,
            "POST",
            f"{self.BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.MODEL,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "stream": True,
            },
        ) as event_source:
            event_source.response.raise_for_status()
            async for event in event_source.aiter_sse():
                if event.data == "[DONE]":
                    completed = True
                    break
                chunk = json.loads(event.data)
                choices = chunk.get("choices") or []
                if not choices:
                    continue  # 跳过只含 usage 统计、没有 choices 的尾部帧
                piece = choices[0]["delta"].get("content")
                if piece:
                    yield piece
    if not completed:
        raise RuntimeError("流在收到 [DONE] 之前中断，未提交消息")
```

最后两行对 `completed` 的校验非常关键。HTTP 长连接如果在传输半路被网关掐断，`aiter_sse()` 往往会正常跳出循环而不抛异常；如果没有显式确认 `[DONE]` 到过，上层就会误把半截回答当成正常结束。

## 组装器：展示归展示，入库归入库

有了逐片吐字的 `stream()`，把实时展示和写入历史拆开就水到渠成：

```python
async def stream_message(self, messages: list[Message]) -> Message:
    pieces: list[str] = []
    async for piece in self.stream(messages):
        pieces.append(piece)
    return Message(role="assistant", content="".join(pieces))
```

分片到达期间可以随时推给屏幕，但暂存列表 `pieces` 只留在函数内部；只有等整个流收到 `[DONE]` 正常收尾，函数才用 `"".join(pieces)` 拼出一条冻结的 `Message` 返回给上层进入历史。一旦中途抛异常或缺少 `[DONE]`，函数直接异常退出，残缺内容不会污染对话状态。

“增量用于展示，完整块才进状态”是 DeepSeek Harness 贯穿全书的设计纪律。第 02 章加入工具调用、第 03 章引入事件日志后，依然严守这条边界。

## 延伸：对照 DSH 官方源码

在 DeepSeek Harness 官方仓库中，这一层分为两个协作模块：[`packages/llm/llm-deepseek/src/adapter.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/llm/llm-deepseek/src/adapter.ts) 负责对接 DeepSeek 接口并把正常完成、长度截断、中止与错误转成标准结束原因；[`packages/llm/llm/src/assembler.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/llm/llm/src/assembler.ts) 中的 `BlockAssembler` 负责把文本、思考内容与工具调用分片拼成完整内容块，并在用户主动取消时按规则保留已展示的非空文本前缀、丢弃半截工具调用。

## 动手试试

1. 修改 `src/demo.py` 的流式演示，用 `time.monotonic()` 记录首个分片到达的时间（TTFT）与最后一个分片结束的总耗时，直观对比非流式和流式在体感延迟上的差别。
2. 给 `stream_message()` 增加一个可选回调 `on_chunk: Callable[[str], None] | None = None`，做到“一边实时把文字刷到终端，一边在结束后返回冻结好的完整 `Message`”。
3. 设想连接在输出到一半时突然断开：界面上已经显示了 200 字，你会选择保留这 200 字并打上中断提示，还是把屏幕内容整段撤回？分别从代码生成和医疗问答两个场景给出你的设计取舍。
