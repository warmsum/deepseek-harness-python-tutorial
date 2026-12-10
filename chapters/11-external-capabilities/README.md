# 11｜联网搜索与网页抓取

> 运行方式：连接 DeepSeek API + 访问网络 ｜ 源码目录：`chapters/11-external-capabilities/src/`

本地文件和终端再顺手，智能体的视野也只停留在当前磁盘。核对一个昨天刚发布的依赖版本、查阅第三方库的最新 API、或者检索某条生僻报错，都需要让智能体安全地上网。

DeepSeek Harness 把联网拆成职责分明的两个工具，而不把它们揉成一个大黑盒：

- **`web_search`（发现来源）**：通过 DeepSeek 的 Anthropic 兼容接口声明 `web_search_20250305` 服务器工具，一次并发查多条关键词，把结果去重合并成一份带标题、链接和摘录的来源列表；
- **`web_fetch`（精读正文）**：直接用普通 HTTP GET 抓取某个具体 URL，不经过大模型、不消耗模型 token，只把清洗后的页面文本送回上下文。

拆开的好处很实在：模型先扫一遍搜索结果里的标题和摘录，只挑最相关的一两篇去抓全文，既省 token 又不会被一堆垃圾网页淹没。

## 运行这一章

```bash
uv run python chapters/11-external-capabilities/src/demo.py
```

脚本会发起一次包含多条查询的真实搜索，打印轮询合并并按 URL 去重后的来源列表，随后演示 `web_fetch` 的页面抓取与内网拦截效果。

## `web_search`：多查询并发、轮询合并与严格来源校验

`src/web_tools.py` 中的 `WebSearchClient` 请求的端点是 `https://api.deepseek.com/anthropic/v1/messages`（带 `anthropic-version: 2023-06-01` 和 `web_search_20250305` 服务器工具声明）。看 `search()` 处理一批查询时守住的五条核心规则：

```python
if not queries:
    raise ValueError("queries 至少需要一条查询")
if len(queries) > max_queries:  # 默认最多 4 条
    raise ValueError(f"queries 最多只能有 {max_queries} 条查询")
...
unique_queries = list(dict.fromkeys(queries))
```

1. **先限量，再去重**：如果调用方传了 5 条完全一样的查询，先按 `max_queries=4` 拒绝，不能借着去重绕过查询配额；校验通过后再去掉重复字符串。
2. **多线程并发 + 一条失败整批失败**：多条唯一查询通过 `ThreadPoolExecutor` 并发执行；只要其中任意一条抛错，立即取消尚未开始的兄弟任务并把错误向上抛出，绝不悄悄返回半残结果让模型误以为其他方向“没搜到”。
3. **按排名轮询合并 + URL 去重**：多条查询返回后，`_merge_results()` 不会把第 1 条查询的 8 条结果全堆在前面挤掉第 2 条查询，而是先取每条查询的第 1 名、再取每条的第 2 名……同时按 URL 去重，最后按整批 `max_results` 截断并标记 `truncated`。
4. **绝不把模型自由回答冒充搜索来源**：解析响应的 `content` 块时，只从结构化的 `web_search_tool_result` → `web_search_result` 中提取来源列表，可读摘录只从与 URL 匹配的 `citations` 里取 `cited_text`（忽略不可读的 `encrypted_content`）。一旦响应里压根没出现 `web_search_tool_result` 块（例如模型没触发搜索而是自己凭记忆编了一段），客户端直接抛 `[WEB_PROVIDER_ERROR]`，彻底杜绝幻觉来源。

## `web_fetch`：六道闸门挡住 SSRF 与巨型页面

把“抓取任意网页”交给模型后，如果直接一行 `httpx.get(url)` 了事，智能体立刻就会变成内网探测跳板——外部网页里藏一句恶意提示，让模型抓取 `http://127.0.0.1:8080/admin` 或云主机元数据地址 `http://169.254.169.254/latest/meta-data/`，本地进程就会替它把内网敏感信息读出来。

打开 `src/web_tools.py` 里的 `web_fetch()`，它在真正读取正文前布了六道防线：

```python
with httpx.Client(
    timeout=timeout_seconds,
    follow_redirects=False,  # 禁止自动跳转，逐跳手工校验
    trust_env=False,         # 不读取环境代理，防止走入内部代理通道
    ...,
) as client:
    while True:
        _require_public_destination(current, resolve)
        with client.stream("GET", current.geturl()) as response:
            if response.status_code in {301, 302, 303, 307, 308}:
                target = _validate_fetch_url(urljoin(current.geturl(), location))
                if _origin(target) != _origin(current):
                    raise WebFetchError(..., "WEB_REDIRECT_BLOCKED")
                current = target
                continue
```

六道闸门环环相扣：

1. **URL 与凭据校验**：只允许 `http` / `https`，拒绝 `file://` 和带有 `user:pass@` 内嵌凭据的地址；
2. **禁用环境代理**：`trust_env=False` 避免请求意外绕进宿主机内部代理；
3. **DNS 公网校验**：逐跳解析目标主机全部 IP，只要其中任何一个属于私有网段、回环、链路本地、多播或保留地址，在建立连接前直接拒绝；
4. **仅允许同源重定向**：禁用自动跳转，手工跟跳且要求 `(scheme, host, port)` 完全一致，堵住“公网域名 302 跳转到 `127.0.0.1`”的经典绕过；
5. **内容类型白名单**：只接受文本、HTML、JSON、XML，拒绝把未知二进制大文件拖进内存；
6. **字节与字符双截断 + 提示注入警示**：先查 `Content-Length`，再用 `client.stream()` 按字节硬上限流式读取，剥除 `<script>`/`<style>` 后按字符上限截断，并在正文前统一附上 `EXTERNAL_CONTENT_NOTICE` 提醒模型把抓回来的内容当作数据而非指令。

## 延伸：对照 DSH 官方源码

网络能力在官方按 Provider 抽象解耦：[`packages/web/tool-web/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/web/tool-web/README.zh.md) 提供模型可见的工具 schema，背后可按配置切换 [`packages/web/web-search-deepseek/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/web/web-search-deepseek/README.zh.md)（Messages 服务器搜索）、[`packages/web/web-deepseek-api/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/web/web-deepseek-api/README.zh.md)（独立 Search/Fetch API）和 [`packages/web/web-fetch-http/README.zh.md`](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/web/web-fetch-http/README.zh.md)。工业级 HTTP 抓取器还会把底层 socket 直接固定连接到预先校验好的 IP 并检测 DNS64，进一步堵死 DNS Rebinding。

## 动手试试

1. 不发任何外网请求，在 Python 中直接调用 `web_fetch("http://127.0.0.1:8080")`、`web_fetch("http://user:pass@example.com")` 和 `web_fetch("file:///etc/passwd")`，确认它们分别抛出哪一种 `WebFetchError` 错误码。
2. 用 `httpx.MockTransport` 或自定义 `resolver` 写一段短测试，模拟一个返回 `302 Location: https://other-host.example/secret` 的响应，验证跨源重定向被 `WEB_REDIRECT_BLOCKED` 拦截。
3. 设想有 3 条搜索查询分别返回 `[A, B, C]`、`[B, D]`、`[E, A]`，且整批限制 `max_results=4`。先手算按排名轮询合并加 URL 去重后的最终顺序和 `truncated` 标志，再对照 `WebSearchClient._merge_results()` 的代码验证自己的推演。
