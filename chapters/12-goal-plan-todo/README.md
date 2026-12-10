# 12｜任务规划与人机协作

> 运行方式：连接 DeepSeek API ｜ 源码目录：`chapters/12-goal-plan-todo/src/`

给智能体派一道十秒能答完的算术题，一轮循环就够了。但真实软件工程任务经常跨几十个步骤、甚至横跨好几轮人机往返：“先摸清旧鉴权模块的调用方，拿出迁移方案给我确认，通过后再分步替换并跑通回归。”

把所有进度、方案确认和目标状态全塞在普通对话文本里，长任务跑着跑着就会出现三种典型失控：聊到第三十步时忘了总目标是什么；还没跟用户对齐设计就动手改了十个文件；程序崩掉重启后，要么把做到一半的目标彻底忘了，要么在用户明明喊过暂停的情况下一开机又自作主张接着烧额度。

这一章把长任务的控制面拆成四个职责干净、全部落进 `Session` 事件日志的组件：

- **Todo（短期清单）**：当前手头拆出的几步小动作，每次全量覆写，让模型和 UI 随时看清当下焦点；
- **User Questions（结构化人机问答）**：需要人类做选择时暂停收集结构化回答，并限制只有根 Agent 有权提问；
- **Plan Mode（计划模式）**：先只调查不改代码，提交完整 Markdown 方案请用户评审，且模式切换严格在步骤边界生效；
- **Goal（跨轮长期目标）**：带生命周期状态机、乐观锁 `revision` 校验与进程内续行权限的总目标管理。

## 运行这一章

```bash
uv run python chapters/12-goal-plan-todo/src/demo.py
```

脚本把这四类工具全部接进真实 DeepSeek 模型循环，并挂上一个教学用 `TeachingProvider` 自动审批提交的计划，完整跑通建目标、写清单、问答、退出计划模式，最后打印事件日志里的 `goal/change`、`todo/write` 和 `plan/mode` 轨迹。

## Todo：极简结构化进度条

`src/todo.py` 刻意克制：`todo_write(session, items)` 接收完整清单列表，校验每条内容非空、状态属于 `pending` / `in_progress` / `completed`（并按 `allow_parallel_in_progress` 决定是否允许同时有多项正在进行），然后往日志追加一条 `todo/write` 事件。读取当前进度只需要看日志里最后一条 `todo/write`，简单、确定、天然可回放。

## User Questions 与 Plan Mode：把切换卡在步骤边界

`src/user_questions.py` 的 `UserQuestionService` 负责把模型构造的结构化选项交给终端或前端收集答案。其中 `AgentAuthority` 守住了一条很实用的体验红线：只允许当前存活的最外层**根 Agent**向用户发问，后台悄悄运行的子智能体试图弹问题会被立刻拒绝，免得无人值守的后台分支把整条主线卡死。

`src/plan.py` 里的 `PlanModeController` 复用了这套问答通道来做方案评审，并且把“何时生效”拿捏得非常精准：

```python
def set(self, active: bool) -> str:
    logged = fold_plan_mode(self._session.snapshot_events())
    target = logged if self._pending is None else self._pending
    if active == target:
        return "noop"
    if _has_open_turn(self._session.snapshot_events()):
        self._pending = active
        self._narrate = True
        return "cancelled" if active == logged else "queued"
    self._session.append("plan/mode", {"active": active})
    self._pending = None
    return "committed"
```

注意这个分叉逻辑：

- 会话空闲时切换计划模式，立刻写入 `plan/mode` 事件生效；
- 轮次正在运行期间切换（包括用户在 `exit_plan_mode` 评审里点了 `Approve` 批准退出），控制器**绝不在工具执行到一半时直接改写当前模式**，而是先把新值放进 `_pending`，等到下一个步骤开始前由 `apply_boundary()` 统一写入日志并附上一句切换通知。这样同一批模型工具调用的前半段和后半段始终处在完全一致的提示词和工具规则下。

模型调用 `exit_plan_mode(plan)` 时也有三条硬门槛：当前必须确实处于计划模式；提交的 `plan` 必须是以 `# 标题` 开头的非空 Markdown；评审结果必须是用户唯一选择了 `Approve` 且没有附带修改意见——只要用户选了 `Keep planning` 或补充了修改建议，就继续留在计划模式里完善方案。

## Goal：乐观锁与“持久状态 vs 进程内续行权”分离

`src/goal.py` 里的 `GoalStore` 用 `goal/change` 事件维护当前唯一目标，有两处工业级细节值得逐行细品：

```python
def _require(self, ref: GoalRef) -> Goal:
    if self._current is None:
        raise ValueError("没有当前目标")
    if self._current.id != ref.id:
        raise ValueError(f"引用指向不同的目标（ref={ref.id} != 当前={self._current.id}）")
    if self._current.revision != ref.revision:
        raise ValueError(
            f"陈旧的引用（ref r{ref.revision} != 当前 r{self._current.revision}），"
            "请重新 get() 后再操作"
        )
    return self._current
```

1. **乐观并发控制（CAS `revision`）**：每次修改（`edit` / `pause` / `resume` / `complete` / `block`）都会把 `revision` 加 1，调用方必须交出自己刚读到的精确 `GoalRef(id, revision)`。第 16 章面向模型的 `update_goal` 工具也绝不替模型自动偷填最新版本，强迫模型先调 `get_goal` 确认现状再落笔，防止基于陈旧印象覆盖用户或协作者的新改动。
2. **恢复后默认 `disarmed`（不自动瞎跑）**：一个目标在持久层有四个阶段（`active` / `paused` / `blocked` / `completed`）和默认 `256` 轮的 `max_rounds` 上限，但“此刻是否自动续跑”这一进程内开关 `_armed` **故意不写入持久化日志**。程序从崩溃或重启中通过 `GoalStore.from_session(session)` 重放恢复时，哪怕目标仍是 `active`，`_armed` 也一律复位为 `False`，必须由新的直接用户指令显式重新唤醒；而被用户主动设为 `paused` 的目标，模型工具无权自己 `resume`，解暂停权限严格归属用户控制入口。

## 延伸：对照 DSH 官方源码

本章四项机制在官方各自成包：[`packages/goal/goal/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/goal/goal/README.zh.md)、[`packages/plan/plan-mode/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/plan/plan-mode/README.zh.md)、[`packages/interaction/user-questions/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/interaction/user-questions/README.zh.md) 和 [`packages/todo/tool-todo/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/todo/tool-todo/README.zh.md)。在第 16 章的完整装配中，`exit_plan_mode` 还会结合第 04 章的条件准入，只在会话首次进入计划模式后才向模型声明。

## 动手试试

1. 用 `GoalStore` 依次执行 `create("迁移接口")` → `pause(ref)` → 尝试拿着旧的 `revision=1` 去 `edit`，确认乐观锁拒绝陈旧更新；再对同一个 `session` 调用 `GoalStore.from_session(session)`，检查恢复后 `phase` 与 `armed` 分别是什么值。
2. 在 `src/demo.py` 的 `TeachingProvider` 中，把对 `plan-review` 的回答改成选择 `Approve` 但附带 `custom_text="请补上回滚步骤"`，观察 `PlanModeController.exit()` 是否拒绝退出并把修改意见反馈给模型。
3. 对比 Todo、Plan Mode 和 Goal 的生命周期：分别说明它们在“跨轮存续时间”“是否阻止模型动手改文件”“谁有权切换状态”这三个维度上的根本区别。
