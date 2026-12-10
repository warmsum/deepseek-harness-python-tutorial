"""第 14 章：Agent Teams 持久化共享任务板。

对应官方 packages/team/agent-team 与 packages/team/tool-agent-team：
- 任务板依附在子智能体树的根 Session 上，所有变更以 team/mode 和 team/task 事件落日志；
- 成员共享同一工作区，通过 write_scopes 声明预期改动范围（重叠只做 advisory 提示，不是硬锁）；
- 更新任务必须携带当前 revision（乐观锁 CAS），防止两个队友互相覆盖归属与状态；
- 支持 blocked_by 依赖图、循环依赖拒绝与自动计算 ready 状态。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .session import Session

TASK_STATUSES = frozenset({"pending", "in_progress", "completed", "deleted"})
DEFAULT_MAX_TASKS = 256


@dataclass(frozen=True)
class TeamTaskView:
    id: str
    revision: int
    subject: str
    description: str
    status: str
    owner: str | None
    blocked_by: tuple[str, ...]
    write_scopes: tuple[str, ...]
    ready: bool
    write_scope_warnings: tuple[str, ...]


@dataclass(frozen=True)
class _StoredTask:
    id: str
    revision: int
    subject: str
    description: str
    status: str
    owner: str | None
    blocked_by: tuple[str, ...]
    write_scopes: tuple[str, ...]


def _scopes_overlap(left: str, right: str) -> bool:
    a = left.strip("/")
    b = right.strip("/")
    if not a or not b:
        return True
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


class TeamTaskBoard:
    """挂载在根 Session 上的共享任务板。"""

    def __init__(
        self,
        session: Session,
        *,
        default_enabled: bool = False,
        max_tasks: int = DEFAULT_MAX_TASKS,
    ) -> None:
        if max_tasks <= 0:
            raise ValueError("max_tasks 必须是正整数")
        self._session = session
        self._max_tasks = max_tasks
        self._enabled = False
        self._has_mode_event = False
        self._tasks: dict[str, _StoredTask] = {}
        self._next_id = 1
        self._replay()
        if not self._has_mode_event and default_enabled:
            self.set_enabled(True)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        if self._has_mode_event and self._enabled == enabled:
            return
        self._session.append("team/mode", {"enabled": enabled})
        self._enabled = enabled
        self._has_mode_event = True

    def _require_enabled(self) -> None:
        if not self._enabled:
            raise RuntimeError("[TEAM_DISABLED] 当前会话未开启 Team 模式")

    def _replay(self) -> None:
        for event in self._session.snapshot_events():
            if event.type == "team/mode":
                self._enabled = bool(event.data["enabled"])
                self._has_mode_event = True
            elif event.type == "team/task":
                raw = event.data["task"]
                task = _StoredTask(
                    id=str(raw["id"]),
                    revision=int(raw["revision"]),
                    subject=str(raw["subject"]),
                    description=str(raw["description"]),
                    status=str(raw["status"]),
                    owner=str(raw["owner"]) if raw.get("owner") is not None else None,
                    blocked_by=tuple(str(x) for x in raw.get("blocked_by", ())),
                    write_scopes=tuple(str(x) for x in raw.get("write_scopes", ())),
                )
                self._tasks[task.id] = task
                if task.id.startswith("task-"):
                    try:
                        num = int(task.id.split("-", 1)[1])
                        self._next_id = max(self._next_id, num + 1)
                    except ValueError:
                        pass

    def _active_count(self) -> int:
        return sum(1 for task in self._tasks.values() if task.status != "deleted")

    def _check_dependencies(self, task_id: str, blocked_by: tuple[str, ...]) -> None:
        for dep_id in blocked_by:
            if dep_id == task_id:
                raise ValueError(f"任务 {task_id} 不能依赖自身")
            dep = self._tasks.get(dep_id)
            if dep is None or dep.status == "deleted":
                raise ValueError(f"前置依赖任务 {dep_id!r} 不存在")

        # DFS 检测依赖环
        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(node_id: str) -> None:
            if node_id in visiting:
                raise ValueError(f"检测到任务循环依赖: {node_id}")
            if node_id in visited:
                return
            visiting.add(node_id)
            deps = (
                blocked_by
                if node_id == task_id
                else self._tasks[node_id].blocked_by
            )
            for nxt in deps:
                if nxt in self._tasks and self._tasks[nxt].status != "deleted":
                    dfs(nxt)
            visiting.remove(node_id)
            visited.add(node_id)

        dfs(task_id)

    def _to_view(self, task: _StoredTask) -> TeamTaskView:
        ready = task.status == "pending" and all(
            dep_id in self._tasks and self._tasks[dep_id].status == "completed"
            for dep_id in task.blocked_by
        )
        warnings: list[str] = []
        if task.status in {"pending", "in_progress"} and task.write_scopes:
            for other in self._tasks.values():
                if other.id == task.id or other.status not in {"pending", "in_progress"}:
                    continue
                for scope in task.write_scopes:
                    for other_scope in other.write_scopes:
                        if _scopes_overlap(scope, other_scope):
                            warnings.append(
                                f"写范围 {scope!r} 与任务 {other.id} ({other_scope!r}) 重叠"
                            )
        return TeamTaskView(
            id=task.id,
            revision=task.revision,
            subject=task.subject,
            description=task.description,
            status=task.status,
            owner=task.owner,
            blocked_by=task.blocked_by,
            write_scopes=task.write_scopes,
            ready=ready,
            write_scope_warnings=tuple(dict.fromkeys(warnings)),
        )

    def _record(self, operation: str, task: _StoredTask) -> TeamTaskView:
        self._session.append(
            "team/task",
            {
                "operation": operation,
                "task": {
                    "id": task.id,
                    "revision": task.revision,
                    "subject": task.subject,
                    "description": task.description,
                    "status": task.status,
                    "owner": task.owner,
                    "blocked_by": list(task.blocked_by),
                    "write_scopes": list(task.write_scopes),
                },
            },
        )
        self._tasks[task.id] = task
        return self._to_view(task)

    def create_task(
        self,
        subject: str,
        description: str,
        *,
        owner: str | None = None,
        blocked_by: Sequence[str] = (),
        write_scopes: Sequence[str] = (),
    ) -> TeamTaskView:
        self._require_enabled()
        if not subject.strip() or not description.strip():
            raise ValueError("subject 和 description 不能为空")
        if self._active_count() >= self._max_tasks:
            raise ValueError(f"任务数量已达上限 {self._max_tasks}")
        task_id = f"task-{self._next_id}"
        self._next_id += 1
        deps = tuple(dict.fromkeys(str(item) for item in blocked_by))
        scopes = tuple(dict.fromkeys(str(item) for item in write_scopes if str(item).strip()))
        self._check_dependencies(task_id, deps)
        task = _StoredTask(
            id=task_id,
            revision=1,
            subject=subject.strip(),
            description=description.strip(),
            status="pending",
            owner=owner.strip() if isinstance(owner, str) and owner.strip() else None,
            blocked_by=deps,
            write_scopes=scopes,
        )
        return self._record("create", task)

    def get_task(self, task_id: str) -> TeamTaskView:
        self._require_enabled()
        task = self._tasks.get(task_id)
        if task is None:
            raise KeyError(f"任务 {task_id!r} 不存在")
        return self._to_view(task)

    def list_tasks(
        self,
        *,
        status: str | None = None,
        owner: str | None = None,
        include_deleted: bool = False,
    ) -> tuple[TeamTaskView, ...]:
        self._require_enabled()
        result: list[TeamTaskView] = []
        for task in self._tasks.values():
            if not include_deleted and task.status == "deleted":
                continue
            if status is not None and task.status != status:
                continue
            if owner is not None and task.owner != owner:
                continue
            result.append(self._to_view(task))
        return tuple(result)

    def update_task(
        self,
        task_id: str,
        *,
        expected_revision: int,
        status: str | None = None,
        owner: str | None = None,
        subject: str | None = None,
        description: str | None = None,
        blocked_by: Sequence[str] | None = None,
        write_scopes: Sequence[str] | None = None,
    ) -> TeamTaskView:
        self._require_enabled()
        current = self._tasks.get(task_id)
        if current is None:
            raise KeyError(f"任务 {task_id!r} 不存在")
        if current.revision != expected_revision:
            raise ValueError(
                f"[REVISION_CONFLICT] 任务 {task_id} 当前版本为 r{current.revision}，"
                f"不能用陈旧版本 r{expected_revision} 更新"
            )
        next_status = current.status if status is None else status
        if next_status not in TASK_STATUSES:
            raise ValueError(f"非法任务状态: {next_status!r}")
        next_deps = (
            current.blocked_by
            if blocked_by is None
            else tuple(dict.fromkeys(str(item) for item in blocked_by))
        )
        self._check_dependencies(task_id, next_deps)
        next_scopes = (
            current.write_scopes
            if write_scopes is None
            else tuple(
                dict.fromkeys(str(item) for item in write_scopes if str(item).strip())
            )
        )
        updated = _StoredTask(
            id=current.id,
            revision=current.revision + 1,
            subject=current.subject if subject is None else subject.strip(),
            description=(
                current.description if description is None else description.strip()
            ),
            status=next_status,
            owner=current.owner if owner is None else (owner.strip() or None),
            blocked_by=next_deps,
            write_scopes=next_scopes,
        )
        return self._record("update", updated)

    @classmethod
    def from_session(cls, session: Session) -> TeamTaskBoard:
        return cls(session)
