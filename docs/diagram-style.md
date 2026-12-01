# 图表规范（预渲染 SVG + 动图）

本课程的**所有**结构图、流程图、示意图都由 `tools/diagram.py` 生成 SVG 文件，
正文不再出现字符画（````text` 围栏里的框图）。理由有四个：

1. **确定性**：同样的 spec 永远生成同样的文件，可 git diff、可重生成。
2. **清晰**：SVG 矢量，任意缩放不糊；深色主题下对比度可控。
3. **能动**：数据流用 SVG 的 SMIL 动画沿箭头移动，不需要 JS、不依赖外部服务。
4. **可校验**：`tools/diagram.py --validate` 会解析每个 SVG；`tools/check_refs.py`
   会检查正文引用的图是否真的存在。

## 一、调色板与字体（生成器内置，不要手改）

| 用途 | 色值 |
|---|---|
| 画布 | `#0e1118` |
| 节点底色 | `#141924` / 强调 `#1a2130` |
| 边框 | `#2a3548` |
| 正文 | `#e4e9f1`，次要 `#97a3b4`，注释 `#5f6b7d` |
| 主强调 | `#ff7a3c`（accent）与 `#ffb86b` |
| 信息蓝 | `#58a6ff` |
| 成功绿 | `#3fb950` |
| 紫 | `#bc8cff` |
| 黄 | `#d29922` |

字体：界面字体（含中文 fallback）；节点内的代码/标识符用等宽字体。

## 二、三种图

### 1. `flow`：数据流（会动）

一侧是参与者（进程/组件），纵轴是时间；每一步是一次跨组件调用，圆点沿箭头移动。

```json
{
  "type": "flow",
  "title": "一次 chat 请求的数据流",
  "subtitle": "HTTP → TokenizerManager → Scheduler → Worker → Detokenizer → SSE",
  "width": 1200,
  "actors": [
    {"id": "client", "label": "Client", "kind": "blue"},
    {"id": "tm", "label": "TokenizerManager"},
    {"id": "sched", "label": "Scheduler", "kind": "green"},
    {"id": "worker", "label": "TP Worker", "sub": "rank 0"}
  ],
  "steps": [
    {"from": "client", "to": "tm", "label": "POST /generate", "note": "JSON"},
    {"from": "tm", "to": "sched", "label": "TokenizedReq"},
    {"from": "sched", "to": "worker", "label": "ScheduleBatch"},
    {"from": "worker", "to": "sched", "label": "logits", "color": "green"},
    {"from": "sched", "to": "client", "label": "stream", "dashed": true, "color": "blue"}
  ]
}
```

可选字段：`note`（箭头下方小字）、`color`（`accent`/`blue`/`green`/`dim`）、
`dashed`、`noPacket`（只画箭头不做动画）、`stepHeight`、`legend: false`。

### 2. `arch`：分层/组件图（静态）

```json
{
  "type": "arch",
  "title": "DeepInfer 进程与组件",
  "width": 1100,
  "rows": [
    {"label": "serving", "nodes": [
      {"id": "http", "label": "HTTP Server", "kind": "accent"},
      {"id": "tm", "label": "TokenizerManager"},
      {"id": "dm", "label": "DetokenizerManager"}
    ]},
    {"label": "engine", "nodes": [
      {"id": "sched", "label": "Scheduler", "kind": "green"},
      {"id": "kv", "label": "KV cache"}
    ]}
  ],
  "links": [
    {"from": "http", "to": "tm"},
    {"from": "tm", "to": "sched", "label": "IPC"},
    {"from": "sched", "to": "kv", "color": "green", "dashed": true}
  ]
}
```

`kind` 可选 `default/accent/blue/green/purple/yellow/ghost`；`links[].label` 会
画成线上的小胶囊；同一行的长距离连线会自动绕行。

### 3. `tree`：树（静态）

```json
{
  "type": "tree",
  "title": "MTP 草稿树：一条序列的变长草稿",
  "root": {"label": "root", "kind": "ghost", "children": [
    {"label": "draft[0]", "sub": "1 tok", "kind": "green",
     "children": [{"label": "\" world\"", "sub": "6 tok", "edge": "hit", "edge_label": "match"}]}
  ]}
}
```

`edge` 取 `hit`（绿）/`miss`（橙）会改变连线颜色；`edge_label` 是边上的小字；
`sub` 是节点右下角的注释（token 数、block id 等）。

## 三、命名与存放

```text
lessons/07-scheduler/
├── README.md
├── img/
│   ├── fig-1-loop.spec.json    # 输入（提交进仓库，便于重生成）
│   ├── fig-1-loop.svg          # 输出（正文引用它）
│   ├── fig-2-flow.spec.json
│   └── fig-2-flow.svg
```

正文引用：

```markdown
![图 7-1 调度循环的三种状态](img/fig-1-loop.svg)
```

## 四、硬性要求

1. **每章至少 2 张图**，其中至少 1 张是 `flow`/带 `note` 的数据流；讲"数据怎么
   流动"的章节（请求旅程、调度、KV、执行、投机、分离式）必须有**动画**。
2. 正文**禁止**用 ````text` 画 ASCII 框图（状态机、时序图、组件图都算）。代码
   块只放代码、命令、真实日志。
3. 图里的术语与正文一致；图题写在图下方，格式 `图 <章>-<序号> <一句话>`。
4. 生成命令（在项目根目录）：

   ```bash
   python3 tools/diagram.py lessons/07-scheduler/img/fig-1-loop.spec.json \
       -o lessons/07-scheduler/img/fig-1-loop.svg
   ```

5. 提交前：

   ```bash
   python3 tools/diagram.py --validate
   python3 tools/check_refs.py lessons/07-scheduler/README.md
   ```

   第二条会检查正文引用的每张图都存在（`figures=N` 统计在 `--stats` 里）。

## 五、动画的可读性约定

- 动画周期 = `步骤数 × 0.9s + 1.6s`；圆点在每步的前 18% 时间走完箭头，其余时间
  停在终点，避免"一直在飞"的噪声。
- 每步都配一条静态文字标签，**暂停动画也能读懂图**：动图是强调，不是唯一信息载体。
- 不使用闪烁、不改变布局、不做超过 3 层的嵌套动画。
- 对 `prefers-reduced-motion` 的用户：动画是装饰，静态帧已包含完整信息。
