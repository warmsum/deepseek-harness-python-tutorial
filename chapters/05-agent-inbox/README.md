# 05｜多轮调度、消息队列与防死循环

> 运行方式：连接 DeepSeek API ｜ 源码目录：`chapters/05-agent-inbox/src/`

把第 04 章的 `run_agent()` 拿去跑真实任务，很快就会遇到三个绕不开的现场状况。

第一，智能体正在连续调用三四个工具时，用户突然插话。如果用户说的是“顺便也把 README 改一下”，那是下一项任务，应当等当前工作做完再开启新一轮；如果用户说的是“停，别改旧目录，去改 `v2/`”，那是纠偏，必须在当前轮次的下一步立刻生效。

第二，网络抖动、服务端 429 限流和偶发空响应随时都会发生。直接抛异常会让跑了五分钟的上下文付之东流，但不加区分地死命重试又会把 401 鉴权失败这类硬错误拖成死等。

第三，写过 Agent 的人都撞过一个经典故障：模型有时会陷入执念，反复拿一模一样的参数去调同一个工具，连续七八步原地打转，直到步数耗尽。

这一章把一次性的 `run_agent()` 升级为常驻多轮对象 `Agent`，一次性立住四块运行时支柱：轮次/步骤边界、事件化收件箱（`Inbox`）、同步骤内有限重试（`RetryPolicy`）和防死循环守卫（`RepeatToolReminder`）。

## 运行这一章

```bash
uv run python chapters/05-agent-inbox/src/demo.py
```

脚本先用一组确定性调用演示防死循环守卫的触发规律，再驱动同一个 `Agent` 连续完成两轮真实对话并打印出轮次边界：

```text
=== ① 防死循环守卫（repeat-tool-reminder） ===
  第 1 次 grep: 放行
  第 2 次 todo_write: 放行
  第 3 次 grep: 放行
  第 4 次 grep: 触发提醒 -> You are repeating the exact same tool call with identical arguments. ...
  第 5 次 grep: 放行
  第 6 次 grep: 触发提醒 -> Repeated tool call detected:
  第 7 次 wait_agent: 放行
  第 8 次 grep: 放行

=== ② 第 1 轮：问 1+2*3 ===
  [assistant] 1 + 2 × 3 = 7。

=== ③ 第 2 轮：followup 再问 8/4（同一会话延续历史） ===
  [assistant] 8 ÷ 4 = 2。

=== ④ 事件日志：两个轮次边界 ===
  #0  turn/start            ← 轮次边界
  ...
  #14 turn/end              ← 轮次边界
  #16 turn/start            ← 轮次边界
  ...
  #29 turn/end              ← 轮次边界
```

## 切清两个坐标：轮次（Turn）与步骤（Step）

多轮会话的日志如果不分层次，维护动作就找不到安全的落脚点。DeepSeek Harness 用两层嵌套边界划分运行轨迹：

- **轮次（turn）** 表示“接下一批输入并给出完整回复”的整个区间，由 `turn/start` 和 `turn/end` 夹住。轮次边界处没有跑到一半的模型请求或未配对的工具调用，最适合做归档、摘要和分支。
- **步骤（step）** 表示轮次内部的一次“模型推理 + 工具执行”，由 `step/start` 和 `step/end` 夹住。模型如果不调工具直接答复，一轮只有 1 个步骤；连调两次工具再作答，一轮就有 3 个步骤。

坐标定下来，新消息的两个投递入口与生效时机就彻底清楚了：

| 投递入口 | 队列名 | 领取时机 | 适用场景 |
| --- | --- | --- | --- |
| `agent.followup(text)` | `next-turn` | 当前轮次结束后，开启新的一轮 | 提新问题、安排下一项任务 |
| `agent.steer(text)` | `next-step` | 当前轮次的下一个步骤开始前 | 中途纠偏、补充限制条件 |

## 把收件箱写进 Session 日志

如果随手在 `Agent` 上挂两个内存列表当队列，程序在消息刚入队、还没被消费时崩溃，重启后用户刚发的话就会凭空消失。

`src/inbox.py` 沿用第 03 章的事件溯源思路：`Inbox` 自身不维护独立内存状态，无论是入队还是被主循环领走，全部追加一条 `agent/inbox/spliced` 事件到 `Session`：

```python
class Inbox:
    def followup(self, message: Message) -> None:
        self._insert("next-turn", message)

    def steer(self, message: Message) -> None:
        self._insert("next-step", message)

    def claim_turn(self) -> list[Message]:
        # 优先领走所有 pending 的 next-step，外加一条队头的 next-turn
        ...
```

每次查询待处理队列时，`Inbox._state()` 按序重放全部 `agent/inbox/spliced` 事件还原出精确队列。哪怕进程在任何瞬间中断，只要持久化日志在，未消费的 `followup` 和 `steer` 一条也不会丢。

再看 `src/agent.py` 收尾时的一个关键判断：

```python
if completed and not self._inbox.has_next_step:
    return
```

即使模型在这一步没有发起任何工具调用、看似已经答完，主循环在退出本轮前仍会看一眼 `next-step` 队列——如果就在刚才有一条 `steer` 进来了，当前轮次会接着进入下一步，把用户的最后补充消化完再收工。

## 同一步骤内的有限重试：`RetryPolicy`

`src/retry.py` 把错误分成“值得重来”和“立刻放弃”两类。`classify_failure()` 将 429 限流、5xx 服务端错误、网络超时、连接中断和空响应标为可重试，其余 400 参数错误、401 鉴权失败直接向上抛出。

重试发生时，等待与重发都在**当前打开的同一个 `step`** 内完成，不会重复记录 `step/start` 或再插一条重复的 `user/message`：

```python
while True:
    try:
        reply = self._client.chat(self._session.derive_messages(), tools)
        if not reply.content and not reply.reasoning_content and not reply.tool_calls:
            raise _EmptyResponseError("model returned a completed response with no content")
    except Exception as error:
        if self._retry_policy is None or not self._retry_policy.recover(
            self._session, turn=self._turn_no, step=step, error=error
        ):
            raise
        continue
    break
```

每次退避优先遵守服务端响应头里的 `Retry-After`，否则按带随机抖动的指数退避等待；等待前写入 `llm/retry` 事件，等待结束后写 `llm/retry-started`，重试耗尽则记 `assistant/attempt` 留证。

## 防死循环守卫：`RepeatToolReminder`

遇到模型拿相同参数反复调同一个工具时，粗暴熔断容易误杀正常查询，放任不管又会白烧 token。DeepSeek Harness 在 `dsh-v0.2` 里给出的方案优雅且克制，实现在 `src/guard.py` 中：

```python
def canonical_arguments(raw_arguments: str) -> str:
    try:
        parsed = json.loads(raw_arguments)
    except (ValueError, TypeError):
        return raw_arguments
    return json.dumps(
        _sort_json_value(parsed), ensure_ascii=False, separators=(",", ":")
    )
```

整套守卫由三条规则咬合：

1. **深度键排序规范化**：`{"pattern": "TODO", "path": "src"}` 与 `{"path": "src", "pattern": "TODO"}` 规范化后完全等价，键序变化骗不过计数器。
2. **三类工具区别对待**：
   - `exclude`（默认 `todo_write`、`team_task_update`、`update_goal`）：记账工具对计数链透明——模型在两次重复 `grep` 之间顺手勾了一下待办清单，绝不能借此清零计数掩盖死循环。
   - `restart_count_after`（默认 `wait_agent`、`job_output`、`ask_user_question`）：等待外部状态改变的工具在**成功**返回后清零计数，因为等来子智能体回复或后台任务进展后，再查一次同样状态是合理操作。
   - 其余工具按 `(tool_name, canonical_arguments)` 累计连续次数。
3. **渐进提醒 + 保 KV Cache**：默认在精确命中第 3 次时给出温和提醒，第 5 次、第 8 次升级为列出工具名、连续次数和截断参数预览（默认最多 500 字符，超长截尾为 `… (+N more chars)`）的详细提醒。提醒绝不篡改原始 `tool/result`，而是作为一条带 `source={"kind": "repeat-tool-reminder"}` 的合成 `user/message` 追加在工具结果之后——完全只追加，前面缓存的请求前缀一字不动。

## 延伸：对照 DSH 官方源码

这一章对应官方三个包：[`packages/core/agent-loop/src/inbox.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/agent-loop/src/inbox.ts) 与 [`packages/core/agent-loop/src/agent.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/core/agent-loop/src/agent.ts) 实现事件化收件箱与常驻异步驱动器，[`packages/llm/llm-retry/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/llm/llm-retry/README.zh.md) 实现支持异步取消信号的重试中间件，[`packages/guard/repeat-tool-reminder/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/guard/repeat-tool-reminder/README.zh.md) 实现按 Agent 隔离的循环卫生守卫。

## 动手试试

1. 在 `src/demo.py` 里包一层 `calculator` 执行函数：当它被第 1 轮调用完时顺手执行 `agent.steer("把结果再乘以 2")`，运行并核对日志，确认这条中途引导在**第 1 轮第 2 步**就生效了，而不是拖到第 2 轮。
2. 查看 `src/guard.py` 的 `observe()`：为什么 `restart_count_after` 要求 `not is_error` 才清零计数？如果模型传错参数导致 `wait_agent` 连续报错 3 次，应该重置计数还是提醒它？
3. `RepeatToolReminder` 目前检测“相邻两次完全相同的调用”（周期为 1 的死循环）。如果模型在两个固定调用 `A → B → A → B → A → B` 之间来回震荡，怎样用不超过 15 行代码把守卫扩展到能识破周期为 2 的来回打转？
