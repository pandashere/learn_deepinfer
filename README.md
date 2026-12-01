# learn_deepinfer

DeepInfer 源码解读课程：自顶向下读一遍 DeepSeek 的推理框架（`deepinfer/` 250 个 Python
文件 + `csrc/` 7,391 行 C++），从"为什么调度器在 C++ 里"讲到 DSpark 与 SWA bounded replay：22 章、约 1.68 万行、51 张预渲染 SVG（21 张带动画）。

课程锚定同一份源码基线：

```text
commit 700814822b63fd04b73146b7deb346380cd90351
date   2026-12-01（main 分支）
```

## 源码基线（Source baseline）

| 项 | 值 |
|---|---|
| 上游仓库 | <https://github.com/deepseek-ai/DeepInfer> |
| 基线 commit | `700814822b63fd04b73146b7deb346380cd90351` |
| commit 日期 | 2026-12-01（main 分支） |
| 规模 | `deepinfer/`+`deep_cluster/` 250 个 `.py`（约 5.24 万行）；`csrc/` 42 个 C++/CUDA 文件（7,391 行） |
| 硬件 | NVIDIA SM100、Huawei Ascend 950（aarch64） |
| 课程默认路径 | `/home/zhaochen/learning/.deepinfer-src`（换机器用 `DEEPINFER_SRC` 覆盖） |

复现（tarball 比浅克隆稳，仓库很小、几秒下完）：

```bash
SHA=700814822b63fd04b73146b7deb346380cd90351
curl -L --retry 5 -o deepinfer.tar.gz \
  "https://codeload.github.com/deepseek-ai/DeepInfer/tar.gz/$SHA"
mkdir .deepinfer-src && tar xzf deepinfer.tar.gz -C .deepinfer-src --strip-components=1
```

换到相近版本后跑一遍：

```bash
DEEPINFER_SRC=/path/to/newer/deepinfer python3 tools/check_refs.py
```

## 快速开始

```bash
python3 viewer/serve.py 8002      # 阅读器，默认 0.0.0.0:8002
```

打开 `http://localhost:8002`。左侧按目录分组的章节，右侧面板内嵌 DSH，边读边问。

面板是**普通 iframe**，只依赖一个地址：

```bash
LEARN_DEEPINFER_DSH_URL="http://127.0.0.1:3080/" python3 viewer/serve.py 8002
```

深链与纯阅读：

```text
http://localhost:8002/?doc=lessons/07-cpp-scheduler/README.md
http://localhost:8002/?panel=off&doc=lessons/02-architecture-highlights/README.md
```

## 图：预渲染 SVG + 动画

所有图由 `tools/diagram.py`（`arch`/`flow`/`tree`）或 `tools/custom_figs.py`
（`gantt`/`budget`）生成，正文不出现字符画：

```bash
python3 tools/diagram.py lessons/07-cpp-scheduler/img/fig-1.spec.json -o lessons/07-cpp-scheduler/img/fig-1.svg
python3 tools/custom_figs.py lessons/07-cpp-scheduler/img/fig-2.spec.json -o lessons/07-cpp-scheduler/img/fig-2.svg
python3 tools/diagram.py --validate
```

## 目录

```text
learn_deepinfer/
├── README.md               你在这里
├── AGENTS.md               agent 约定
├── lessons/                22 章正文（每章一个目录 + img/），约 1.68 万行
├── notes/                  术语表、提问归纳
├── docs/                   写作规范、源码地图、图表规范、嵌入说明、评审报告
├── viewer/                 阅读器（serve.py / mcp_server.py / static）
└── tools/                  diagram.py / custom_figs.py / check_refs.py
```

## 校验

```bash
python3 tools/check_refs.py                 # 引用坐标 + 内部链接 + 图是否存在
python3 tools/check_refs.py --stats         # 每章行数/引用数/图数
python3 tools/diagram.py --validate         # 所有 SVG 可解析、无裁切
```

## 注意

- DeepInfer 是**离线推理**框架：在线 KV cache 系统、P/D 分离编排、跨副本 LB 不在仓库里，
  课程在对应章节标注"未包含"。
- 右侧 DSH 在本机执行命令；不要把阅读器暴露到不可信网络。
- 课程只读源码副本，不修改它。
