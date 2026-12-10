# 10｜技能与按需加载

> 运行方式：连接 DeepSeek API ｜ 源码目录：`chapters/10-instructions-skills/src/`

给智能体配齐文件和终端工具后，实际项目里很快会冒出大量领域操作规程：团队的 Git 提交格式、发布说明模板、数据库迁移检查清单、代码审查标准……每一份手册少则几百字、多则几千字。

如果把几十份操作手册全塞进系统提示词，每发一次请求都要凭空多付几万 token，无关手册还会稀释模型注意力，让它把 A 规范和 B 规范混在一起。

DeepSeek Harness 用 **Skills（技能）与渐进式加载** 把这笔成本压到极低：平时系统提示词里只放一份极薄的“目录菜单”，每项技能只有名字和一句话说明；等模型遇到对口任务时，再主动调用 `skill` 工具把那一份 `SKILL.md` 的完整正文加载进上下文。

## 运行这一章

```bash
uv run python chapters/10-instructions-skills/src/demo.py
```

脚本会扫描 `src/skills/` 下的示例技能，先算出“常驻摘要目录”与“把所有全文直接塞进提示词”之间的 token 差值，再交给真实 DeepSeek 模型一个需要按规范执行的任务，观察它先调 `skill` 读手册、再严格按手册作答的全过程：

```text
=== ① 渐进加载节省的常驻上下文 ===
  摘要目录（每轮常驻）: ~35 token
  全部正文（若全量塞入）: ~420 token

=== ② 模型按需调用 skill 工具 ===
  skill({"name": "release-notes"}) -> 返回 <skill_content name="release-notes">...</skill_content>
  [assistant] （严格按照刚加载的技能规范生成的输出）
```

## 目录约定与 Frontmatter 校验

每项技能独立存放在 `skills/<name>/SKILL.md` 中。文件开头用两行 `---` 包围 frontmatter 元数据（`name` 和 `description`），后面写给模型看的完整操作指令：

```markdown
---
name: release-notes
description: 按团队约定整理变更日志并生成发布说明
---

# 发布说明写作规范
...
```

打开 `src/skills.py`，`SkillCatalog.list()` 扫描目录时顺手做两层校验：目录名必须符合小写短横线规范（`^[a-z0-9]+(?:-[a-z0-9]+)*$`），且 frontmatter 里的 `name` 必须与所在目录名完全一致。如果不一致就立刻抛 `ValueError`，绝不留着目录名和声明名打架的脏数据把模型绕晕。

`catalog_text()` 把全部技能压成一张极简清单放进系统提示词：

```python
def catalog_text(self) -> str:
    lines = ["可用技能："]
    for summary in self.list():
        lines.append(f"- {summary.name}: {summary.description}")
    return "\n".join(lines)
```

## 不缓存正文：每次调用都重新读盘

再看 `load()` 和 `render()` 的实现：

```python
def load(self, name: str) -> str:
    if not SKILL_NAME.fullmatch(name):
        raise ValueError(f"无效的技能名: {name!r}")
    skill_file = self.root / name / "SKILL.md"
    if not skill_file.is_file():
        raise FileNotFoundError(f"技能 {name} 不存在")
    text = skill_file.read_text(encoding="utf-8")
    frontmatter = _parse_frontmatter(text)
    if frontmatter["name"] != name:
        raise ValueError(f"{skill_file} 的 name 必须与目录名 {name!r} 一致")
    return _strip_frontmatter(text)

def render(self, name: str) -> str:
    body = self.load(name)
    base = (self.root / name).resolve()
    return "\n".join(
        [
            f'<skill_content name="{name}">',
            "<skill_resources>",
            f"Base directory for this skill: {base}",
            "Resolve relative paths mentioned by this skill against the base "
            "directory before using them. Load referenced resources only as needed.",
            "</skill_resources>",
            "",
            "<skill_instructions>",
            body,
            "</skill_instructions>",
            "</skill_content>",
        ]
    )
```

这里有两处非常贴合真实开发的巧思：

1. **故意不缓存正文**：每次模型调用 `skill` 都重新从硬盘读 `SKILL.md`。当你在调试一份新技能时，改完 Markdown 保存，下一轮对话模型就能立刻读到最新指令，无需重启进程。
2. **附带 `<skill_resources>` 基准目录**：复杂技能往往不仅有一个 `SKILL.md`，同目录下还附带脚本或参考文档。`render()` 把技能目录的规范路径一并告诉模型，并提醒它按需再读附属文件，做到二级渐进加载。

## 延伸：对照 DSH 官方源码

技能体系在官方拆分为两个包：[`packages/skill/skill/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/skill/skill/README.zh.md) 负责从工作区、用户目录和插件包多层合并发现技能并提供无缓存的 `get()` 接口，[`packages/skill/tool-skill/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/skill/tool-skill/README.zh.md) 把技能目录注入系统提示词并向模型注册 `skill` 工具。

## 动手试试

1. 在 `chapters/10-instructions-skills/src/skills/` 下新建一个目录 `commit-style/SKILL.md`，规定每条提交信息必须以 `[feat]` 或 `[fix]` 开头并限制 20 字以内；改一下 `demo.py` 的提问，验证模型会自动挑中 `commit-style` 并按格式输出。
2. 故意把新建技能的 frontmatter `name` 改成 `wrong-name`，跑 `SkillCatalog.list()` 看报错位置；再试试给 `load()` 传 `../etc/passwd`，观察正则校验 `SKILL_NAME` 如何提前挡住路径遍历。
3. 如果一个大型团队沉淀了 300 份技能，连“一句话目录”本身都膨胀到了上万 token，你会怎样结合关键词检索或分组目录把常驻提示词重新压回几百 token？
