# 右侧面板：把 DSH 嵌进阅读器

阅读器的右侧面板不是"接了一个终端"，而是**一个 iframe，src 指向 DSH Web GUI**。
本文件说明为什么这么选、怎么配置、以及 DSH 换版本时你要改什么（通常只改一个
URL）。

## 1. 为什么是 iframe

原来的 Rust 课程阅读器在侧栏跑一个 PTY，里面执行 `grok`/`codex`/`claude`。那种做法
的耦合点很多：伪终端尺寸、按键序列、终端渲染、agent 命令行参数。换成 DSH 后，
如果照搬 PTY，就要处理 DSH 的 TUI/Web 差异，版本一换就断。

iframe 的耦合点只有一个：**一个能渲染出 DSH Web GUI 的 URL**。DSH 内部的认证、
WebSocket、路由、前端资源、版本升级，全部留在 DSH 自己那边。这正是"兼容相近版本"
最省事的位置：地址没变就零改动，地址变了就改一行环境变量。

## 2. 地址解析顺序

阅读器只认一个地址，按下列顺序解析（`viewer/serve.py` 的 `default_dsh_url()`）：

1. `LEARN_DEEPINFER_DSH_URL`
2. `DSH_WEB_URL`（DSH 自己会导出，通常是 `http://127.0.0.1:3080`）
3. 兜底 `http://127.0.0.1:3080/`

前端还有两个覆盖层，优先级更高：

- 浏览器内的设置（面板头部齿轮图标，存 `localStorage["lv.dshUrl"]`）；
- 页面查询参数 `?dsh=http://127.0.0.1:3081/`（一次性覆盖，不写盘）。

所以三种典型用法：

```bash
# A. 默认：DSH 跑在 3080
python3 viewer/serve.py

# B. 显式指定（比如 DSH 换了端口）
LEARN_DEEPINFER_DSH_URL=http://127.0.0.1:3081/ python3 viewer/serve.py

# C. 同一台机器上开多个阅读器，指向不同 DSH
#    http://localhost:8000/?dsh=http://127.0.0.1:9000/
```

## 3. DSH 的登录：为什么第一次可能要粘 token

`dsh web` 启动时打印的 URL 带一个随机 `?token=`。DSH 的浏览器认证流程大致是
（读 `@deepseek-ai/dsh-client-connection` 的实现）：

1. `GET /?token=<launch token>` 成功 → 303 到 `./`，并下发一个
   `HttpOnly; SameSite=Strict` 的签名 cookie；
2. 之后的请求（含 iframe 内的页面与 WebSocket 握手）凭这个 cookie 通过校验；
3. 没有 cookie 时返回 `401` 与一行纯文本提示。

对 iframe 而言关键有两点：

- **cookie 绑定 authority**（`host:port`）。`127.0.0.1:8000` 里的 iframe 请求
  `127.0.0.1:3080` 属于**同站**（SameSite 只看 scheme+registrable domain，不看
  端口），所以 `SameSite=Strict` 的 cookie 会被带上。
- **跨源不算跨站**，但浏览器的"阻止第三方 cookie"设置仍可能拦它。本机用无头
  Chromium 验证过同站 iframe 会携带该 cookie；若你的浏览器开了严格的第三方
  cookie 拦截，走下面的"粘 token"路径即可在 iframe 内完成一次握手，cookie 存在
  DSH 自己的源上，不依赖第三方存储。

### 粘 token 的具体操作

1. 面板顶部会显示 `auth needed`，并浮出一层提示；
2. 点"设置地址"，把 `dsh web` 打印的完整 URL（形如
   `http://127.0.0.1:3080/?token=AbC…`）粘进去，点"应用并加载"；
3. iframe 先访问带 token 的地址，303 后落到 `./`，cookie 写入；
4. 之后可以把地址改回不带 token 的形式（token 每次进程重启都会变，cookie 有
   有效期，通常能撑过多次重启）。

设置保存在 `localStorage`，不会写到服务端，也不会进 git。

## 4. 面板会做什么探测

`GET /api/dsh/probe?url=…` 由**服务端**去访问 DSH（带 cookie jar，会跟随 303），
返回：

| 字段 | 含义 | 面板表现 |
|---|---|---|
| `reachable` | 连不上（进程没起/端口错） | 提示"连不上 DSH"，给重试/设置/新窗口 |
| `status` | HTTP 状态码 | — |
| `authRequired` | `401` | 提示粘贴 token URL |
| `frameBlocked` | 响应头 `X-Frame-Options: deny/sameorigin` 或 CSP `frame-ancestors 'none'/'self'` | 提示被禁止嵌入，引导新窗口或反代 |

探测只是**提示**，不参与加载：iframe 无论如何都会尝试加载，因为探测通过不代表
浏览器端一定成功（cookie、混合内容等只有浏览器知道）。这也意味着 DSH 侧新增
任何认证方式，面板最多显示错误提示，不会把整页卡死。

## 5. 版本兼容性一览

| DSH 侧变化 | 面板需要改什么 |
|---|---|
| 默认端口/路径变化 | 改 `LEARN_DEEPINFER_DSH_URL`，或用齿轮图标 |
| 认证 token 格式变化 | 无（只要 `?token=` 能完成握手）；不行就新窗口打开 |
| 前端资源路径变化 | 无（iframe 内部自己管） |
| 新增 `X-Frame-Options: DENY` | 新窗口打开，或按第 6 节加反代 |
| 引擎/插件行为变化 | 无（面板不感知） |

相反，如果哪天要换回"在侧栏跑一个 CLI agent"，改动只在
`viewer/static/index.html` 的面板部分；`serve.py` 的文件服务、视图上报、引用校验
都不受影响。

## 6. 如果 DSH 禁止被嵌入

先确认是不是 `X-Frame-Options`/CSP（`/api/dsh/probe` 会报 `frameBlocked`）。两种解法：

1. **新窗口**：面板头部"↗"按钮直接 `window.open(url)`，功能完整，只是不再并排。
2. **同源反代**：让阅读器把 `/dsh/` 转发到 DSH，iframe 用同源地址，自然没有
   第三方 cookie 与 frame 限制。注意 DSH 用 WebSocket 传增量，反代必须支持
   `Upgrade`；Python 的 `http.server` 不适合做这件事，建议用 Caddy/nginx：

```caddyfile
# Caddyfile：同源反代（示意）
:8080 {
    handle_path /dsh/* {
        reverse_proxy 127.0.0.1:3080 {
            header_up Host 127.0.0.1:3080
        }
    }
    handle {
        root * /home/zhaochen/learning/learn_deepinfer/viewer/static
        file_server
    }
}
```

要点：`header_up Host` 必须保持 DSH 的 authority（它的 cookie 绑定 host:port）；
否则会一直 401。反代方案与 DSH 版本无关，属于"最后手段"。

## 7. 让 agent 知道你在读哪一节

面板是 iframe，跨源拿不到阅读器状态，所以两者通过**文件**通信：

- 阅读器在滚动/切换文档时 `POST /api/view`，服务端把
  `{currentDocument, currentHeading, scrollPercent, workspace, dshUrl}` 写到
  `/tmp/learn-deepinfer-viewer-state.json`（可用 `LEARN_DEEPINFER_VIEW_STATE` 改路径）。
- 在 DSH 里对 agent 说"这一节"时，agent 读这个文件即可（本仓库 `AGENTS.md` 已经
  把这条约定写进去）。
- 想要工具化，就注册 `viewer/mcp_server.py`（stdio MCP，无第三方依赖）：

```json
{
  "mcpServers": {
    "deepinfer-viewer": {
      "command": "python3",
      "args": ["viewer/mcp_server.py"],
      "cwd": "/home/zhaochen/learning/learn_deepinfer"
    }
  }
}
```

Kimi Code / Claude Code 用 `.mcp.json` 这类文件；DSH 用 profile patch 里的
`@deepseek-ai/dsh-mcp-client` 条目（`transport: stdio` + `command/args/cwd`）。
两种方式的共同点是：MCP server 只读状态文件，不依赖 DSH 与阅读器的版本。

## 8. 安全边界

- 面板嵌入的是**本机** DSH，它能在本机执行命令。不要把阅读器（`0.0.0.0:8000`）
  暴露到不可信网络，这一点和原 Rust 课程的警告一致。
- token URL 是凭据：只存在浏览器 `localStorage`，不要提交进仓库，也不要贴到公开
  聊天里。
- `viewer/serve.py` 只读项目内的 `.md`（`_document` 会做路径逃逸检查），
  `/api/file` 也只服务 `.md`。
