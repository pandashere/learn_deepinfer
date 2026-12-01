# AGENTS.md

本仓库是 **DeepInfer 源码解读课程**（不是 DeepInfer 本身）。正文在 `lessons/`，笔记在
`notes/`，阅读器在 `viewer/`，写作规范在 `docs/course-style.md`，源码地图在
`docs/source-map.md`，图表规范在 `docs/diagram-style.md`。

DeepInfer 源码副本默认在 `../.deepinfer-src`（可用 `DEEPINFER_SRC` 覆盖），基线 commit 见
`docs/source-map.md`。**不要修改源码副本。**

## 写课程内容时

1. 先读 `docs/course-style.md`（结构、引用、图表、术语）和 `docs/diagram-style.md`
   （SVG 生成器用法），按固定结构写：本课定位 / 术语先行 / 总览 / 数据结构 /
   主流程 / 细节 / 边界 / 源码坐标 / 常见误读 / 自测 / 延伸阅读。
2. 所有代码引用写成 `python/deepinfer/srt/...py:732-770`，行号必须能在当前 commit 复核。
   （必要时也引用 `sgl-kernel/`、`docs/` 下的文件。）写完运行：

   ```bash
   python3 tools/check_refs.py lessons/<slug>/README.md
   ```

   必须输出 `all references resolve`，且 `figures` 计数不为 0。
3. **图只有一种做法**：`tools/diagram.py` 生成 SVG。不许在正文里用 ````text` 拼
   ASCII 框图。每章至少 2 张图；数据流章节至少 1 张 `flow` 动画图。生成后跑
   `python3 tools/diagram.py --validate`。
4. 代码片段是真实源码摘录，不允许手写"示意代码"冒充。省略中间行用 `# …` 标注。
5. 术语统一按 `docs/course-style.md` 的术语表；首次出现给中英对照。
6. 不写营销腔、不写"顾名思义"、不写没有信息量的表格。
7. 交叉引用用相对链接，例如 `[第 7 章](../07-cpp-scheduler/README.md)`。

## Viewer 集成（右侧 DSH 面板）

阅读器 `python3 viewer/serve.py`（默认 `0.0.0.0:8000`）把 DSH Web GUI 嵌在右侧
面板里。面板是普通 iframe，配置见 `docs/embedding.md`。

当用户说"这一节""我正在看的""当前章节"时：

1. 读 `/tmp/learn-deepinfer-viewer-state.json`，取 `currentDocument`、`currentHeading`、
   `scrollPercent`、`workspace`。
2. 按 `currentHeading` 在对应 Markdown 里定位小节（从该标题到同级或更高级标题），
   直接回答，不必读整章。
3. 需要更多上下文时才读整个文件。

若文件不存在或时间戳很旧（> 1 小时），说明用户可能没开阅读器，先问一句。

## 回答风格

- 用户的判断正确时，第一句直接肯定并顺着补充细节，不要用"对，但……"式转折。
- 补充内容要包含用户没提到的增量信息；核心结论用户已说过时，一句话确认即可。
- 纠正只在用户确实说错时使用，并给出用户没说过的新证据。

## 用户提问归纳

与课程内容相关的问题，回答完后按日期追加到 `notes/user_questions.md`，格式：

```markdown
## 2026-12-01

- **问**：……
  **答**：……（一两句核心结论）
```

工程性请求（起服务、改端口、调样式）不必记录。
