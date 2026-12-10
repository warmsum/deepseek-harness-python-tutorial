# 14｜子智能体、后台任务与 Agent Teams

> 运行方式：本地演示 + DeepSeek API ｜ 源码目录：`chapters/14-subagents-teams/src/`

面对大型仓库的调研或重构任务，如果把所有读文件、查日志、试错和修改全塞进一个主对话，上下文很快就会沦为杂物堆——你明明只想对比三个模块的设计，结果读完三个模块后，主会话里已经多出两万字无关代码，后面的每一步推理都在为这些噪音买单。

解决思路和人带工程团队完全一致：把独立子任务委派出去。随着协作场景从简单变复杂，DeepSeek Harness 提供了逐级递进的三套机制：

1. **委派与分支（Spawn / Fork）**：让子智能体在隔离会话里把脏活干完只交结论，或者从父会话最后一个完整轮次处分叉（Fork）带着前情继续探索；
2. **持续对话、控制工具与后台作业（Control & Jobs）**：用 `list_agents`、`wait_agent`、`send_message`、`interrupt_agent` 管理整棵子智能体树，并用 `LocalJobs` 管理后台耗时任务；
3. **Agent Teams 共享任务板**：当多个队友需要共享同一个工作区协作推进复杂工程时，用挂载在根 Session 上的持久化任务板统一管理依赖图、乐观锁认领与写范围冲突提示。

## 运行这一章

```bash
uv run python chapters/14-subagents-teams/src/demo.py
```

脚本前半段在本地完整演练子智能体控制、Agent Teams 任务板与后台作业，后半段驱动真实 DeepSeek 主智能体在一轮内并发派出两个子智能体完成计算并汇总：

```text
=== ① fork + continuable + list_agents / wait_agent ===
  wait_agent 唤醒: timed_out=False, pending=1
  list_agents: [('root', 'running'), ('researcher', 'inactive')]
  子智能体回复: 已处理：核对第一项

=== ② Agent Teams 共享任务板（CAS 版本、依赖图与写范围冲突提示） ===
  task-1: ready=True, owner=coder-a
  task-2: ready=False（被 ('task-1',) 阻塞）, warnings=("写范围 'tests/' 与任务 task-1 ('tests/') 重叠",)
  task-1 完成后 -> task-2 ready=True
  重放任务板条目数: 2, enabled=True

=== ③ Jobs：后台执行与首次终态 ===
  job-e3f3b2f93a5542878294e00e220ab224: completed, output=后台任务已完成
```

## 隔离与分支：Spawn vs Fork，以及结果与诊断分离

打开 `src/subagent.py`，`run_subagent()` 默认给子智能体创建一个全新的空白 `Session`：子智能体看不到父会话的历史，只看系统提示词和派给它的 `task`。这同时解决了两件事——父会话不会被子任务的探索噪音撑大，且多个独立子任务可以直接通过 `run_subagents_parallel()` 并发执行，总耗时取决于最慢的那个子任务。

如果子任务确实需要继承父会话已经达成的共识，就调用 `fork_session(parent)`：

```python
def fork_session(parent: Session) -> Session:
    last_turn_end = -1
    events = parent.snapshot_events()
    for index, event in enumerate(events):
        if event.type == "turn/end":
            last_turn_end = index
    if last_turn_end < 0:
        return Session()
    return Session.from_log(events[: last_turn_end + 1])
```

注意它只复制到父日志中**最后一个 `turn/end`**，正在进行中的当前轮次全部排除。这保证了子会话绝不会继承一条尚未配对 `tool/result` 的孤立 `tool/call`。

子智能体退出时返回 `SubagentResult(output, stop_reason, diagnostic)`，明确区分四类终态（`completed`、`max-steps`、`interrupted`、`error`）并把报错放进独立的 `diagnostic` 字段，绝不把异常堆栈当成子智能体得出的答案塞进 `output`。

## 子智能体控制面：`list_agents` 与 `wait_agent`

长寿子智能体 `ContinuableSubagent` 内部用一个单 worker `ThreadPoolExecutor(max_workers=1)` 串行消费发来的消息，保证多条 `submit_message()` 严格按 FIFO 顺序推进、不会并发写花同一份子 Session。

在 `SubagentManager` 里，围绕所有权隔离补齐了官方 `tool-subagent-control` 的四项控制语义：

- **owner 隔离**：`get(owner_id, child_id)` 核对归属，其他根 Agent 既读不到也打断不了别人的下属；
- **`list_agents(owner_id)`**：列出根 Agent 与全部受管子成员的名称、描述与规范状态（`running` / `inactive`）；
- **`wait_agent(owner_id, timeout_ms, root_call_id)`**：用 `threading.Condition` 阻塞等待新通知到达或超时，**不提前消费收件箱**。还有一个极容易踩坑的防空转设计——按 `(owner_id, root_call_id)` 记录已经报告过的消息 ID：

```python
def has_unseen() -> bool:
    pending = self._notifications.get(owner_id, [])
    return any(mid not in seen for mid, _ in pending)

if not has_unseen():
    self._cond.wait_for(has_unseen, timeout=timeout_sec)
```

这样如果代码或循环在同一次 `root_call_id` 内连续调了两次 `wait_agent`（期间收件箱还没回到模型消费），第二次不会因为看到同一条旧消息就瞬间返回导致 CPU 空转。

## 后台作业：`LocalJobs`

对于不需要多轮交互、只需要“先放后台跑，过会儿来查结果或终止”的任务，`src/jobs.py` 的 `LocalJobs` 提供了与任务类型无关的后台池（对应 `job_output`、`job_list`、`job_kill`）。每个 `owner` 享有独立并发上限；即使发起了 `kill()`，只要后台任务仍处在 `stopping` 尚未真正退净，它就继续占着并发名额，防止旧线程还没回收完就不断启动新任务把进程挤爆。

## Agent Teams：事件溯源的共享任务板

在 `dsh-v0.2` 中，`agent-team` 从实验区正式转正。它没有另起一套分布式协调集群，而是把一张共享任务板直接挂在子智能体树的根 `Session` 上（`src/team.py` 里的 `TeamTaskBoard`），所有开关与任务变更以 `team/mode`、`team/task` 事件写入日志，随时可通过 `TeamTaskBoard.from_session(session)` 无损重放。

每项任务包含 `id`、`revision`、`status`、`owner`、`blocked_by`、`write_scopes`、以及动态计算出的 `ready` 与 `write_scope_warnings`：

```python
if current.revision != expected_revision:
    raise ValueError(
        f"[REVISION_CONFLICT] 任务 {task_id} 当前版本为 r{current.revision}，"
        f"不能用陈旧版本 r{expected_revision} 更新"
    )
```

三项核心机制让多智能体共享同一工作区而不乱套：

1. **乐观锁 CAS**：任何认领、改状态或改依赖都必须带上精确的 `expected_revision`。两个队友同时去抢 `task-1 (r1)` 时，先提交者成功升到 `r2`，后提交者当场拿到 `[REVISION_CONFLICT]`，被迫重新拉列表换别的活。
2. **依赖图与环检测**：创建或更新 `blocked_by` 时通过 DFS 拒绝自依赖与循环依赖；只有 `status == "pending"` 且所有前置依赖都达到 `completed` 时，`ready` 才变为 `True`。
3. **写范围重叠提示（Advisory）**：所有队友共享同一份本地文件系统，编辑实时互见。任务上标明预期改动目录或文件（如 `write_scopes=("src/patch.py", "tests/")`）后，若与另一个活跃任务范围存在前缀重叠，`write_scope_warnings` 会自动给出提醒，帮助团队拆清写边界，而不引入容易死锁的强制文件锁。

记住职责边界：任务板变动不会自动唤醒空闲队友或结束 `wait_agent`，需要队友接手下一步工作时，显式通过 `send_message` 通知对方。

## 延伸：对照 DSH 官方源码

本章涵盖官方五个协作模块：[`packages/subagent/subagent/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/subagent/subagent/README.zh.md)、[`packages/subagent/tool-subagent/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/subagent/tool-subagent/README.zh.md)、[`packages/subagent/tool-subagent-control/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/subagent/tool-subagent-control/README.zh.md)、[`packages/jobs/jobs-local/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/jobs/jobs-local/README.zh.md)，以及 [`packages/team/agent-team/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/team/agent-team/README.zh.md) 与 [`packages/team/tool-agent-team/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/team/tool-agent-team/README.zh.md)。

## 动手试试

1. 在 `TeamTaskBoard` 里先建 `t1`、再建依赖 `t1` 的 `t2`，然后尝试更新 `t1` 让它反过来依赖 `t2`，验证 DFS 环检测立刻拒绝；接着用陈旧的 `expected_revision` 去更新 `t1`，观察 `[REVISION_CONFLICT]`。
2. 在同一 `root_call_id` 下连续两次调用 `SubagentManager.wait_agent("root-1", timeout_ms=50, root_call_id="call-x")`，确认第一次立即因新通知返回 `timed_out=False`，第二次不空转并正常在 50ms 后返回 `timed_out=True`。
3. 思考一下：为什么 Agent Teams 选择把任务板变更设计成“纯被动状态”，需要队友干活时必须由 `send_message` 显式通信，而不是让任务变成 `ready=True` 时自动拉起一个新子智能体？从成本控制和避免多智能体互相无限触发的角度分析。
