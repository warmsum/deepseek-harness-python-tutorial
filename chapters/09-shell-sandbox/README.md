# 09｜命令执行与权限审批

> 运行方式：连接 DeepSeek API ｜ 源码目录：`chapters/09-shell-sandbox/src/`

有了第 08 章的文件工具，智能体能改代码了，但它还验证不了改得对不对——跑测试、看 `git status`、数文件行数、跑构建脚本，全都离不开终端命令。

把 Shell 交给模型比给它文件工具棘手得多。一条命令既可能是无害的 `ls`，也可能是卡死半小时的 `sleep 9999`，或者藏着 `ls; rm -rf build` 这种拼接破坏。写命令执行层时，真正关键的不是调一句 `subprocess.run`，而是把**权限判断、审批协议、命令执行和超时回收**拆清楚。

这一章实现 `run_command()` 执行器与 `ShellPolicy` 策略层，演示一次性授权（`allowed-once`）、只读白名单免 shell 解析以及无人值守下的默认拒绝（fail closed）。

## 运行这一章

```bash
uv run python chapters/09-shell-sandbox/src/demo.py
```

脚本把模型放进临时工作区，使用 `mode="read-only"` 和 `approval_policy="ask"`，并配置了一个只批准两条精确命令的审批回调，观察模型如何发出命令、命中白名单或审批、以及未获批命令如何被当场挡下：

```text
=== 模型发起的命令执行 ===
shell({"command": "ls"})
  exit_code=0, stdout="README.txt\nnotes.txt\n"
shell({"command": "wc -l README.txt"})
  exit_code=0, stdout="       3 README.txt\n"
模型最终回答: 当前目录包含 README.txt（共 3 行）和 notes.txt。
```

## 权限模式与四值审批枚举

打开 `src/shell.py`，`ShellPolicy` 把“运行模式”和“审批策略”正交分开：

- 三种运行模式：`read-only`（只放行白名单只读命令）、`workspace-write`、`danger-full-access`；
- 两种审批策略：`ask`（需要放行时询问审批回调）、`never`（无人值守，不能自动放行就立刻拒绝）；
- 四种审批结果（与官方 `dsh-user-approval` 枚举一一对应）：`allowed-once`、`rejected`、`cancelled`、`unavailable`。

其中只有 `allowed-once` 会放行，而且它被严格限定为**一次性精确授权**：

```python
def grant_once(self, command: str) -> None:
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command 必须是非空字符串")
    self._granted_once = command
```

`decide(command)` 按固定优先级做判断：

1. 先检查有没有待消费的 `grant_once` 精确匹配当前整条命令——匹配则放行并**立即清空**，绝不会把“批准过这一次 `rm temp.log`”变成“以后所有 `rm` 都放行”；
2. 如果当前是 `read-only` 模式，解析首词是否在 `READ_ONLY_COMMANDS`（`ls`、`cat`、`head`、`tail`、`grep`、`pwd`、`wc`）且不含危险 shell 元字符，命中则直接放行；
3. 其余命令一律走审批通道：若 `approval_policy == "never"` 直接拒绝；否则调用 `approver(command)`，只有显式返回 `allowed-once` 才通过，遇到 `cancelled` 或 `unavailable` 全部 fail closed（默认拒绝）。

## 为什么只读白名单要绕过 `/bin/sh`

直接把用户或模型给的字符串传给 `subprocess.run(command, shell=True)`，会碰到一个非常隐蔽的绕过：命令 `ls; rm -rf src` 或者 `cat a.txt > b.txt` 的第一个词明明是白名单里的 `ls` 或 `cat`，一旦交给 `/bin/sh -c` 解析，分号和重定向就会立刻生效。

`ShellPolicy.execute()` 的解法干脆利落：

```python
direct_read_only = reason == "read-only 白名单放行"
return run_command(
    command,
    cwd,
    timeout_seconds,
    use_shell=not direct_read_only,
)
```

只读白名单命中的命令以 `use_shell=False` 运行，由 `shlex.split(command)` 拆成参数数组直接传给操作系统执行，根本不经过 shell 解释器——分号、管道和 `>` 重定向全都会被当成普通字面参数，不会触发任何额外命令或文件写入。只有显式经过审批获准的命令，才允许按 shell 语法运行。

## 输出捕获与超时终止

`run_command()` 统一捕获 `stdout` 与 `stderr`，并用 `timeout` 给每条命令戴上硬时间上限：

```python
try:
    argv: str | list[str] = command if use_shell else shlex.split(command)
    completed = subprocess.run(
        argv,
        shell=use_shell,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    return CommandResult(
        exit_code=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )
except subprocess.TimeoutExpired as error:
    return CommandResult(
        exit_code=-1,
        stdout=(error.stdout or b"").decode() if isinstance(error.stdout, bytes) else "",
        stderr=f"命令超时（>{timeout_seconds}s），已强制终止",
        timed_out=True,
    )
```

超时、非零退出码或策略拒绝都不会让 Agent 循环崩溃，而是整理成带 `exit_code`、`stdout`、`stderr`、`timed_out` 的结构化结果回传给模型，让模型自己决定换命令、缩小范围或向用户说明情况。

## 延伸：对照 DSH 官方源码

命令执行与用户审批在官方分别位于 [`packages/shell/bash-sandbox/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/shell/bash-sandbox/README.zh.md) 和 [`packages/interaction/user-approval/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/interaction/user-approval/README.zh.md)。官方在 macOS 和 Linux 上还会通过 `sandbox-exec` 或 `bwrap` 把文件系统和网络隔离下推到操作系统内核层，即使放开 `shell=True` 也由内核拦截越界写入。

## 动手试试

1. 用 `ShellPolicy(mode="read-only", approval_policy="never").execute("ls; echo pwned", ".")` 实测命令注入：观察 `use_shell=False` 如何让 `;` 和 `echo` 被当成 `ls` 的参数名而不是第二条命令。
2. 连续调用两次 `policy.execute("echo hello", ".")`，只在第一次之前调一次 `policy.grant_once("echo hello")`，验证第二次是否被拒绝，确认一次性授权确实即用即销。
3. 尝试用 `run_command("python3 -c 'import time; time.sleep(5)'", ".", timeout_seconds=0.5)` 触发超时；思考如果这条命令内部又 `fork` 了一个后台孙子进程，为什么工业级执行器还会配合 `start_new_session=True` 与 `os.killpg()` 按进程组回收？
