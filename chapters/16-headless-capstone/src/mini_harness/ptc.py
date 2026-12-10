"""第 13 章：程序化工具调用（PTC）与持久化 Scoped REPL。

对应官方 packages/core/tool-registry-ptc 与 packages/ptc-runtime/ptc-runtime-node：
- 不把所有底层工具直接做成 JSON tool_calls，而是只向模型暴露一个 run_code 工具；
- 底层工具以绑定函数注入代码运行环境，模型可以写一段 Python 代码完成循环、过滤和聚合；
- REPL 在同一 Agent 生命周期内保留顶层变量（persistent scoped REPL），拒绝顶层 return，
  以最后一条表达式语句或 inspect() 收集的值作为输出；
- 每次绑定调用都在共享流水线中记录 tool/ptc-dispatch 事件，子调用 ID 形如 <parent>:ptc:<n>；
- 模型直接调用被绑定工具名时返回 UNKNOWN_TOOL，保持“声明与可直接调用集合严格一致”。
"""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .client import Tool
from .session import Session

DEFAULT_MAX_OUTPUT_CHARS = 8_000


class PtcError(RuntimeError):
    """PTC 运行时错误，保留稳定错误码。"""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class PtcRunResult:
    output: str
    sub_calls: int
    output_truncated: bool = False


_SAFE_BUILTINS: dict[str, Any] = {
    "Exception": Exception,
    "KeyError": KeyError,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "zip": zip,
}


def _reject_top_level_return(tree: ast.Module) -> None:
    """Scoped REPL 约定：禁止顶层 return，最后一条表达式语句即完成值。"""
    for node in tree.body:
        if isinstance(node, ast.Return):
            raise PtcError(
                "CODE_RUN_FAILED",
                "Scoped REPL 不支持顶层 return，请将结果写成最后一条表达式或传给 inspect()",
            )


class ScopedPythonRepl:
    """教学版持久化 Python Scoped REPL，跨 run_code 保留顶层变量。"""

    def __init__(self, *, max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS) -> None:
        if max_output_chars <= 0:
            raise ValueError("max_output_chars 必须是正整数")
        self._max_output_chars = max_output_chars
        self._scope: dict[str, Any] = {}
        self._closed = False

    def reset(self) -> None:
        self._scope.clear()

    def close(self) -> None:
        self._closed = True
        self._scope.clear()

    def execute(
        self,
        code: str,
        bindings: dict[str, Any],
        *,
        ephemeral: bool = False,
    ) -> tuple[str, bool]:
        """运行一段代码并返回 (渲染后的输出文本, output_truncated)。

        ephemeral=True 时在临时字典中执行，不读写持久化作用域（workflow 模式使用）。
        """
        if self._closed:
            raise PtcError("CODE_RUN_UNAVAILABLE", "PTC 运行时已关闭")
        if not isinstance(code, str) or not code.strip():
            raise PtcError("INVALID_ARGS", "code 必须是非空字符串")

        try:
            tree = ast.parse(code, mode="exec")
        except SyntaxError as error:
            raise PtcError("CODE_RUN_FAILED", f"语法错误: {error}") from error

        _reject_top_level_return(tree)

        inspected: list[str] = []

        def inspect(*values: Any) -> None:
            formatted = " ".join(
                value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                for value in values
            )
            inspected.append(formatted)

        env: dict[str, Any] = {} if ephemeral else self._scope
        env["__builtins__"] = _SAFE_BUILTINS
        env["inspect"] = inspect
        env["print"] = inspect
        env.update(bindings)

        last_expr: ast.Expression | None = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            expr_stmt = tree.body.pop()
            assert isinstance(expr_stmt, ast.Expr)
            last_expr = ast.Expression(body=expr_stmt.value)
            ast.fix_missing_locations(last_expr)

        try:
            if tree.body:
                exec(compile(tree, "<ptc>", "exec"), env, env)
            final_value: Any = (
                eval(compile(last_expr, "<ptc>", "eval"), env, env)
                if last_expr is not None
                else None
            )
        except PtcError:
            raise
        except Exception as error:
            partial = "\n".join(inspected)
            prefix = f"[Partial output]\n{partial}\n" if partial else ""
            raise PtcError("CODE_RUN_FAILED", f"{prefix}{type(error).__name__}: {error}") from error
        finally:
            # 清理每次注入的临时绑定键，仅保留用户创建的顶层变量
            if not ephemeral:
                env.pop("__builtins__", None)
                env.pop("inspect", None)
                env.pop("print", None)
                for name in bindings:
                    env.pop(name, None)

        lines = list(inspected)
        if final_value is not None:
            lines.append(
                final_value
                if isinstance(final_value, str)
                else json.dumps(final_value, ensure_ascii=False)
            )
        rendered = "\n".join(lines) if lines else "(no output)"
        truncated = False
        if len(rendered) > self._max_output_chars:
            truncated = True
            rendered = (
                rendered[: self._max_output_chars]
                + "\n[output truncated; inspect current state before repeating work]"
            )
        return rendered, truncated


class PtcToolRegistry:
    """PTC 工具注册表：向模型隐藏单个绑定工具，统一通过 run_code 暴露。"""

    def __init__(self, runtime: ScopedPythonRepl | None = None) -> None:
        self._runtime = runtime or ScopedPythonRepl()
        self._bindings: dict[str, Tool] = {}

    @property
    def runtime(self) -> ScopedPythonRepl:
        return self._runtime

    def bind(self, tool: Tool) -> None:
        if tool.name in self._bindings:
            raise ValueError(f'绑定工具 "{tool.name}" 已被注册')
        if tool.name == "run_code":
            raise ValueError('"run_code" 为 PTC 保留工具名')
        self._bindings[tool.name] = tool

    def binding_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._bindings))

    def _binding_docs(self) -> str:
        lines: list[str] = []
        for name in sorted(self._bindings):
            tool = self._bindings[name]
            props = tool.parameters.get("properties", {})
            sig = ", ".join(f"{k}" for k in props)
            lines.append(f"- {name}({sig}): {tool.description}")
        return "\n".join(lines)

    def run_code_tool(self, session: Session) -> Tool:
        """构造模型唯一可见的 run_code 工具，绑定函数按关键字参数调用。"""
        docs = self._binding_docs()
        description = (
            "在持久化 Python Scoped REPL 中执行代码以组合调用底层工具。"
            "顶层变量会在后续 run_code 调用中保留；不要使用顶层 return，"
            "用最后一条表达式或 inspect(...) 输出结果。可用绑定函数：\n"
            f"{docs}"
        )

        def _execute(args: dict[str, Any]) -> str:
            code = args.get("code")
            if not isinstance(code, str) or not code.strip():
                raise PtcError("INVALID_ARGS", "参数 code 必须是非空字符串")
            result = self.execute_program(code, parent_call_id="direct", session=session)
            return result.output

        return Tool(
            name="run_code",
            description=description,
            parameters={
                "type": "object",
                "properties": {
                    "description": {
                        "type": "string",
                        "description": "简述这段代码要完成的操作",
                    },
                    "code": {
                        "type": "string",
                        "description": "要执行的 Python 代码片段",
                    },
                },
                "required": ["code"],
            },
            execute=_execute,
        )

    def execute_program(
        self,
        code: str,
        *,
        parent_call_id: str,
        session: Session,
    ) -> PtcRunResult:
        """运行一段 PTC 程序，并把每次绑定调用记为 tool/ptc-dispatch。"""
        counter = 0

        def make_wrapper(tool: Tool) -> Callable[..., Any]:
            param_names = tuple(tool.parameters.get("properties", {}).keys())

            def wrapper(*args: Any, **kwargs: Any) -> Any:
                nonlocal counter
                if len(args) > len(param_names):
                    raise TypeError(
                        f"{tool.name}() 最多接受 {len(param_names)} 个位置参数，收到 {len(args)} 个"
                    )
                bound_args = dict(kwargs)
                for key, value in zip(param_names, args, strict=False):
                    if key in bound_args:
                        raise TypeError(f"{tool.name}() 参数 {key!r} 重复传入")
                    bound_args[key] = value
                counter += 1
                sub_call_id = f"{parent_call_id}:ptc:{counter}"
                is_error = False
                raw_result = ""
                try:
                    raw_result = tool.execute(bound_args)
                    try:
                        return json.loads(raw_result)
                    except (ValueError, TypeError):
                        return raw_result
                except Exception as error:
                    is_error = True
                    raw_result = f"Error: {error}"
                    raise
                finally:
                    session.append(
                        "tool/ptc-dispatch",
                        {
                            "root_call_id": parent_call_id,
                            "parent_call_id": parent_call_id,
                            "sub_call_id": sub_call_id,
                            "name": tool.name,
                            "arguments": bound_args,
                            "content": raw_result,
                            "is_error": is_error,
                        },
                    )

            return wrapper

        bindings = {name: make_wrapper(tool) for name, tool in self._bindings.items()}
        output, truncated = self._runtime.execute(code, bindings, ephemeral=False)
        return PtcRunResult(output=output, sub_calls=counter, output_truncated=truncated)

    def dispatch_model_call(
        self,
        tool_name: str,
        raw_arguments: str,
        *,
        call_id: str,
        session: Session,
    ) -> tuple[bool, str]:
        """模拟官方 PTC 根注册表分发：直接调底层绑定名直接拒绝。"""
        if tool_name != "run_code":
            return (
                True,
                f"[UNKNOWN_TOOL] 工具 {tool_name!r} 不可直接调用；"
                "当前模式只允许直接调用: run_code",
            )
        try:
            args = json.loads(raw_arguments)
            if not isinstance(args, dict):
                raise PtcError("INVALID_ARGS", "参数必须是 JSON 对象")
            code = args.get("code")
            if not isinstance(code, str) or not code.strip():
                raise PtcError("INVALID_ARGS", "code 必须是非空字符串")
            result = self.execute_program(code, parent_call_id=call_id, session=session)
            return False, result.output
        except Exception as error:
            return True, str(error)
