# 02｜工具调用与最小循环

> 运行方式：连接 DeepSeek API ｜ 源码目录：`chapters/02-tool-calling/src/`

第 01 章的客户端已经能和模型畅通对话，但它仍然困在纯文本里：让它算 `17389 * 48291`，模型靠预测下一个词元去猜，算错是家常便饭；让它看一眼项目目录，它根本碰不到你的硬盘。要让模型真正帮人干活，必须把外部函数包装成工具交给它。

工具调用协议（Function Calling / Tool Calling）其实并不复杂。模型永远不会自己跑你的 Python 代码，它只是在回复里多了一种表达方式：要么直接用文字回答，要么声明“请帮我执行某某工具，参数是这段 JSON”。你的程序在本地把函数执行完，把结果包装成一条 `role="tool"` 的新消息塞回历史，再发一次请求给模型。模型拿到结果后继续思考——如果需要就再调下一个工具，信息够了就直接用文字作答。

这个 `请求模型 → 执行工具 → 回灌结果 → 再请求模型` 的闭环，就是整个 Agent Loop 的最小骨架。

## 运行这一章

```bash
uv run python chapters/02-tool-calling/src/demo.py
```

脚本把算式 `1+2*3` 和一个本地计算器工具交给 DeepSeek，终端会完整打印出消息历史里的四步接龙：

```text
  [system] 你是一个数学助手。遇到算式时必须调用 calculator 工具计算，再基于计算结果回答。
  [user] 1+2*3 等于几？
  [assistant → 请求工具] calculator({"expression": "1+2*3"})
  [tool → 结果] 7.0
  [assistant] 根据计算，1 + 2 × 3 = 7。
```

## 两条输出通道与配对规则

当 HTTP 请求体里附带了 `tools` 数组时，模型返回 `assistant` 消息可以在两条通道里二选一：

1. 直接回答：`content` 填最终文本，`tool_calls` 为空；
2. 申请调工具：`tool_calls` 列表里列出本次想执行的一个或多个调用请求：

```json
{
  "role": "assistant",
  "content": null,
  "tool_calls": [
    {
      "id": "call_00_xxxx",
      "type": "function",
      "function": {
        "name": "calculator",
        "arguments": "{\"expression\": \"1+2*3\"}"
      }
    }
  ]
}
```

写 `src/client.py` 解析与回传时，有三处协议细节必须严格对齐：

- `arguments` 是 JSON 字符串，不是字典。协议规定参数以字符串形式传输，执行前必须先 `json.loads(call.arguments)`。
- `tool_call_id` 必须精准配对。模型可以在一轮回复里同时提出多个工具调用，每执行完一个，回传的 `Message(role="tool", content=..., tool_call_id=call.id)` 都必须带着对应的 `id`，漏掉任何一个都会让下一次 API 请求直接报 400 错误。
- 保留 `reasoning_content`。当模型开启深度推理模式时，回复消息里除了 `content` 和 `tool_calls` 还可能包含思考过程字段 `reasoning_content`；`src/client.py` 里的 `_wire_message()` 在工具往返期间会把它原样存下来并随历史回传，避免打断模型的推理链。

## 把工具说明书和本地函数装在一起，但绝不用 `eval`

发给模型的是 JSON Schema 说明书，留在本地执行的是 Python 回调，`src/client.py` 用一个只读数据类把它们成对管理：

```python
@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    execute: Callable[[dict[str, Any]], str]
```

发请求时客户端只序列化 `name`、`description` 和 `parameters`，`execute` 绝不出本进程。

具体到 `src/calculator.py`，写教学计算器最省事的偷懒写法是 `str(eval(args["expression"]))`。但在智能体系统里，工具参数来自不可信的模型输出（而模型上下文里又可能混进网页或外部文件中的恶意提示），把外部字符串送进 `eval()` 等于把整台机器的 Python 解释器拱手让人。我们用不到 80 行手写了一个只接受数字、括号和四则运算的递归下降解析器：

```python
# 语法优先级：加减 -> 乘除 -> 括号/一元负号/数字
def parse_expression() -> float:
    value = parse_term()
    while peek() in ("+", "-"):
        operator = take()
        right = parse_term()
        value = value + right if operator == "+" else value - right
    return value

def parse_term() -> float:
    value = parse_factor()
    while peek() in ("*", "/"):
        operator = take()
        right = parse_factor()
        if operator == "*":
            value *= right
        else:
            if right == 0:
                raise ValueError("除数为零")
            value /= right
    return value
```

遇到任意非法字符、未闭合括号、除零或结果溢出为 `inf`/`nan`，解析器立刻抛出 `ValueError`。关键在于：这些异常不会把智能体进程炸掉，而是由外层循环捕获成文本结果回灌给模型，模型读到报错后往往能自己纠正表达式重新再试一次。

## 50 行写出最小 Agent Loop

打开 `src/agent.py`，整个运行循环清晰得像教科书：

```python
def run_agent(
    client: DeepSeekClient,
    tools: list[Tool],
    system_prompt: str,
    user_prompt: str,
    max_steps: int = 10,
) -> list[Message]:
    tools_by_name = {tool.name: tool for tool in tools}
    history: list[Message] = [
        Message(role="system", content=system_prompt),
        Message(role="user", content=user_prompt),
    ]

    for _step in range(max_steps):
        reply = client.chat(history, tools)
        history.append(reply)

        if not reply.tool_calls:
            return history

        for call in reply.tool_calls:
            tool = tools_by_name.get(call.name)
            if tool is None:
                result = f"Error: 模型请求了未注册的工具 {call.name!r}"
            else:
                try:
                    args = json.loads(call.arguments)
                    result = tool.execute(args)
                except Exception as error:
                    result = f"工具执行出错: {error}"
            history.append(
                Message(role="tool", content=result, tool_call_id=call.id)
            )

    raise RuntimeError(f"Agent 在 {max_steps} 个 step 内没有结束")
```

这短短几十行立住了后面所有章节都绕不开的三条底线：循环何时停由模型不再发起 `tool_calls` 决定；必须设置硬步数上限 `max_steps` 防止烧穿预算；每一次工具调用——无论成功、拼错工具名还是参数坏掉——都必须配对产出一条 `role="tool"` 消息。

到这里，最小智能体已经真正能动起来了。但只要你想再往上加持久化存盘、进度展示或上下文压缩，就会立刻发现一个硬伤：现在全部历史就挤在一张赤裸的 `list[Message]` 里，过程信息和发给模型的消息搅在一团，谁都能随意改写。第 03 章我们先拆开这团乱麻。

## 延伸：对照 DSH 官方源码

这一章的最小循环对应官方 [`packages/core/agent-loop/src/agent.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/agent-loop/src/agent.ts) 的步进主干，工具协议定义与原生执行分发位于 [`packages/core/tools/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/tools/README.zh.md) 和 [`packages/core/tool-registry-native/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/tool-registry-native/README.zh.md)。官方的流式适配器还会增量拼接 `tool_calls` 的参数分片，并支持并发执行多个只读工具调用。

## 动手试试

1. 在 `src/demo.py` 里新增一个 `unit_convert` 工具（比如摄氏度与华氏度互转），把问题改成“把 (100-32)*5/9 算出来，再顺便把 25 摄氏度转成华氏度”，运行观察模型是一轮同时发起两个工具调用，还是分两轮接力完成。
2. 故意给 `calculator` 传一条会除零的问题（例如“帮我用计算器算 10/0”），看报错字符串如何被当成工具结果回灌给模型，以及模型最终如何向用户解释。
3. 给 `run_agent()` 增加调用统计：在结束时打印一共发了几次模型请求、每个工具被调了几次，以及每次工具调用的毫秒耗时。
