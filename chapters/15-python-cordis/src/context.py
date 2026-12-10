"""第 15 章：完整版 mini-cordis 插件内核。

在不到 300 行 Python 中完整保留 DeepSeek Harness 底层 Cordis 的六项核心语义：
1. PluginHandle 状态机（pending / active / failed / disposed）与资源逆序清理；
2. 父子插件级联卸载；
3. provide / inject 依赖注入：服务后到自动启动、提供者卸载/替换自动重载；
4. __getattr__ 严格访问代理：读服务前必须显式声明依赖；
5. 事件系统（对齐 dsh-v0.2.3-alpha.3）：
   - ctx.emit() 隔离单个监听器异常，跑完所有监听器后汇总为 ExceptionGroup；
   - 活跃分发期间被注销的监听器（含所属插件被 dispose）立即跳过，不再执行；
6. waterfall 顺序拦截链：支持参数改写、后置处理、否决，并同样跳过分发中移除的监听器。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

Disposer = Callable[[], None]
PluginFn = Callable[["Context", Any], Disposer | None]


def _once(disposer: Disposer) -> Disposer:
    """包装清理函数，确保手动释放与插件卸载合计只执行一次。"""
    active = True

    def run() -> None:
        nonlocal active
        if not active:
            return
        active = False
        disposer()

    return run


@dataclass
class _ListenerRecord:
    fn: Callable[..., Any]
    active: bool = True


class PluginHandle:
    """一次插件安装的句柄，负责状态机、依赖重算与资源回收。"""

    _next_uid = 1

    def __init__(self, ctx: Context, plugin: PluginFn, config: Any) -> None:
        self.uid = PluginHandle._next_uid
        PluginHandle._next_uid += 1
        self.name = getattr(plugin, "__name__", f"plugin#{self.uid}")
        self.config = config
        self.state = "pending"

        self._ctx = ctx._root_context()
        self._plugin = plugin
        self._disposers: list[Disposer] = []
        self._error: Exception | None = None

        self.inject: tuple[str, ...] = tuple(dict.fromkeys(getattr(plugin, "inject", ())))
        self._store: dict[str, object] = {}
        self._epoch: str | None = None

        self._ctx._handles.append(self)
        parent = ctx._owner or self._ctx._current
        if parent is not None:
            parent.collect(_once(self.dispose))

        self._recheck()

    def _recheck(self) -> None:
        """重算依赖签名（epoch），只在签名变化时启停或重载插件。"""
        if self.state in {"disposed", "failed"}:
            return
        resolved: dict[str, object] = {}
        tokens: list[str] = []
        for name in self.inject:
            impl = self._ctx._services.get(name)
            if impl is not None:
                resolved[name] = impl[0]
                tokens.append(f"{name}={impl[1]}:{impl[2]}")
            else:
                tokens.append(f"{name}=-")
        epoch = ",".join(tokens)
        if epoch == self._epoch:
            return
        self._epoch = epoch

        if self.state == "active":
            self._unload()

        missing = any(name not in resolved for name in self.inject)
        if missing:
            self.state = "pending"
        else:
            self._store = resolved
            self._run()

    def _run(self) -> None:
        previous = self._ctx._current
        self._ctx._current = self
        try:
            result = self._plugin(self._ctx._view(self), self.config)
            if result is not None:
                self.collect(_once(result))
            self.state = "active"
        except Exception as error:
            self.state = "failed"
            self._error = error
            try:
                self._unload()
            except Exception as cleanup_error:
                raise ExceptionGroup(
                    "插件安装失败，回滚清理也失败", [error, cleanup_error]
                ) from None
            raise
        finally:
            self._ctx._current = previous

    def _unload(self) -> None:
        disposers = list(reversed(self._disposers))
        self._disposers.clear()
        errors: list[Exception] = []
        for disposer in disposers:
            try:
                disposer()
            except Exception as error:
                errors.append(error)
        self._store.clear()
        if errors:
            raise ExceptionGroup("插件资源清理失败", errors)

    def collect(self, disposer: Disposer) -> None:
        self._disposers.append(disposer)

    def dispose(self) -> None:
        if self.state == "disposed":
            return
        self.state = "disposed"
        try:
            self._unload()
        finally:
            if self in self._ctx._handles:
                self._ctx._handles.remove(self)


def depends(*services: str) -> Callable[[PluginFn], PluginFn]:
    """声明插件依赖的服务名（对应官方 Object.assign(fn, { inject })）。"""

    def decorator(fn: PluginFn) -> PluginFn:
        setattr(fn, "inject", tuple(services))
        return fn

    return decorator


class Context:
    """mini-cordis 插件运行环境。"""

    def __init__(self, *, _root: Context | None = None, _owner: PluginHandle | None = None) -> None:
        self._root = _root
        self._owner = _owner
        self._handles: list[PluginHandle] = [] if _root is None else _root._handles
        self._listeners: dict[str, list[_ListenerRecord]] = (
            {} if _root is None else _root._listeners
        )
        self._current: PluginHandle | None = None
        self._services: dict[str, tuple[object, int, int]] = (
            {} if _root is None else _root._services
        )
        self._service_version = 0

    def _root_context(self) -> Context:
        return self if self._root is None else self._root

    def _view(self, owner: PluginHandle) -> Context:
        return Context(_root=self._root_context(), _owner=owner)

    def plugin(self, plugin: PluginFn, config: Any = None) -> PluginHandle:
        return PluginHandle(self, plugin, config)

    def provide(self, name: str, impl: object) -> Disposer:
        root = self._root_context()
        if name in root._services:
            raise ValueError(f'服务 "{name}" 已被提供')
        owner = self._owner or root._current
        provider_uid = owner.uid if owner is not None else 0
        root._service_version += 1
        version = root._service_version
        root._services[name] = (impl, provider_uid, version)

        def remove() -> None:
            current = root._services.get(name)
            if current is not None and current[2] == version:
                del root._services[name]
                root._recheck_all()

        disposer = _once(remove)
        if owner is not None:
            owner.collect(disposer)
        root._recheck_all()
        return disposer

    def get(self, name: str) -> object | None:
        entry = self._root_context()._services.get(name)
        return entry[0] if entry is not None else None

    def require(self, name: str) -> object:
        value = self.get(name)
        if value is None:
            raise KeyError(f'服务 "{name}" 尚未提供')
        return value

    def _recheck_all(self) -> None:
        root = self._root_context()
        for handle in list(root._handles):
            handle._recheck()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        root = self._root_context()
        handle = self._owner or root._current
        if handle is not None:
            if name in handle._store:
                return handle._store[name]
            if name in handle.inject:
                raise AttributeError(f'服务 "{name}" 已声明依赖但尚未就绪')
        if name in root._services:
            raise AttributeError(f'读取服务 "{name}" 前必须在 inject 里声明')
        raise AttributeError(f"Context 没有属性 {name!r}")

    def on(self, event: str, listener: Callable[..., Any]) -> Disposer:
        root = self._root_context()
        record = _ListenerRecord(fn=listener)
        root._listeners.setdefault(event, []).append(record)

        def remove_listener() -> None:
            record.active = False
            listeners = root._listeners.get(event)
            if listeners is not None and record in listeners:
                listeners.remove(record)

        remove = _once(remove_listener)
        owner = self._owner or root._current
        if owner is not None:
            owner.collect(remove)
        return remove

    def emit(self, event: str, *args: Any) -> None:
        """同步分发事件：跳过分发途中已注销的监听器，并隔离单个监听器错误。"""
        errors: list[Exception] = []
        for record in list(self._root_context()._listeners.get(event, [])):
            if not record.active:
                continue
            try:
                record.fn(*args)
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup(
                f'one or more listeners of event "{event}" failed', errors
            )

    def waterfall(self, event: str, *args: Any) -> Any:
        """执行 waterfall 顺序拦截链，同样跳过分发途中被注销的监听器。"""
        *call_args, next_fn = args
        listeners = list(self._root_context()._listeners.get(event, []))

        def dispatch(index: int, *inner_args: Any) -> Any:
            while index < len(listeners) and not listeners[index].active:
                index += 1
            if index >= len(listeners):
                return next_fn(*inner_args)
            record = listeners[index]

            def deeper(*new_args: Any) -> Any:
                return dispatch(index + 1, *(new_args if new_args else inner_args))

            return record.fn(*inner_args, deeper)

        return dispatch(0, *call_args)

    def effect(self, fn: Callable[[], Disposer | None]) -> Disposer:
        raw_disposer = fn()
        disposer = _once(raw_disposer) if raw_disposer is not None else None
        root = self._root_context()
        owner = self._owner or root._current
        if disposer is not None and owner is not None:
            owner.collect(disposer)
        return disposer if disposer is not None else (lambda: None)

    def dispose_all(self) -> None:
        root = self._root_context()
        errors: list[Exception] = []
        for handle in list(reversed(root._handles)):
            try:
                handle.dispose()
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup("根 Context 清理失败", errors)
