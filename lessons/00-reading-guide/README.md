# 第 0 章：阅读指南——基线、源码地图与读码方法

DeepInfer 的仓库不大（250 个 Python 文件、42 个 C++/CUDA 文件），但它是**混合栈**：
你在 Python 里调用的 `Scheduler` 其实定义在 `csrc/engine/scheduler.hpp`，你在
`deepinfer/engine/llm_engine.py` 里看到的 `step()` 有一半工作在 C++ 里完成。第一次读
很容易在"这个类到底在哪"上耗掉半天。

这一章只做五件事：把源码钉在一个 commit 上；把引用变成可机器校验的坐标；说明混合栈
该怎么读（`.py` → `_C` → `.hpp`）；教会你读本课程的图（预渲染 SVG，数据流带**动画**）；
给出四条可复用的读码方法。

![图 0-1 课程的四类资产与校验链](img/fig-1-assets.svg)

图 0-1 是本课程的事实链：源码（含 C++）是唯一事实来源，章节只是带坐标的注解，
注解是否成立由脚本验收。

## 本课定位

### 你将学会

- 拿到并锚定一份 DeepInfer 源码，知道为什么用 tarball。
- 用 `路径:行号` 写可复核引用（Python 与 C++ 都适用），并用 `tools/check_refs.py` 批量校验。
- 用四条方法定位任意功能：入口反查、数据结构优先、时序优先、边界穷举。
- 在 Python 与 C++ 之间跳转：从 `deepinfer._C.engine` 的导入，找到 `.hpp` 里的 `struct`/`class`。
- 看懂 `flow` 动画图：圆点沿箭头移动，表示数据在组件之间的流动方向与顺序。

### 前置知识

Python（`dataclass`、`numpy`、`torch`）、C++ 基础语法（`struct`、`std::vector`、
智能指针）、Transformer 推理概念（prefill/decode、KV cache、TP/EP）。

### 本章不深入

不解释调度、KV 缓存、DSpark、SWA replay——那是第 2 章之后的事。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 引擎 | LLMEngine | 编排"调度 → 执行 → 处理输出"的 Python 对象 | `deepinfer/engine/llm_engine.py:131` |
| C++ 调度器 | Scheduler | 决定每步批组成、块分配、预算的 C++ 结构 | `csrc/engine/scheduler.hpp:81` |
| 调度输出 | SchedulerOutputs | 调度器交给执行侧的"这一步算什么" | `csrc/engine/scheduler.hpp:44` |
| 序列 | Sequence / SequenceMetadata | 请求在 C++ 侧的状态（状态机、block 表） | `csrc/engine/sequence.hpp:329` |
| 块管理器 | BlockManager | 分配/回收 KV 块（引用计数、free list） | `csrc/engine/block_manager.hpp:29` |
| 执行器 | Worker | 一次 forward + 采样的执行单元 | `deepinfer/worker/worker.py:52` |
| 模型执行器 | ModelRunner | 组装输入张量、跑模型、采样、后处理 | `deepinfer/worker/model_runner.py:55` |
| 零开销调度 | ZOS | 异步调度里"不让 CPU 调度暴露在关键路径"的做法 | `csrc/engine/zos.cpp` |
| DSpark | DSpark | 本框架的投机解码形态（变长草稿 + 置信度验证） | `csrc/engine/mtp_varlen.hpp` |
| 有界重放 | bounded replay | SWA 下 prefill 只重放一段有界后缀 | `deepinfer/model_executor/input_metadata/yoco.py` |
| 批不变 | batch-invariant | 不同 batch 组合下结果一致 | `DEEPINFER_BATCH_INVARIANT` |

## 一、先把源码钉在基线上

### 1.1 为什么用 tarball

仓库只有 6 MB，GitHub 的 `codeload` 一次 HTTP 请求就能下完，还能按 commit 精确复现：

```bash
SHA=700814822b63fd04b73146b7deb346380cd90351
curl -L --retry 5 -o deepinfer.tar.gz \
  "https://codeload.github.com/deepseek-ai/DeepInfer/tar.gz/$SHA"
mkdir .deepinfer-src && tar xzf deepinfer.tar.gz -C .deepinfer-src --strip-components=1
```

代价是没有 `.git` 历史；本课程只需要文件内容。

### 1.2 目录先扫一眼

```text
.deepinfer-src/
  deepinfer/         Python 主包：engine / worker / model_executor / structure_output / ve
  deep_cluster/      硬件与拓扑：hardware/（nvidia/ascend/cpu）、topology/（NUMA/绑核）
  csrc/              C++/CUDA：engine/scheduler.hpp、sequence.hpp、zos.cpp、shm_broadcast.cpp
  vendor/            FlashMLA / DeepGEMM / DeepEP / DeepSelect 占位
  doc/               inference_deployment_qa.md（生产部署架构问答）
  examples/          _launch.py、_structured_output.py、benchmark.py…
  tests/             25 个测试文件
```

### 1.3 版本号从哪里来

`pyproject.toml` 只声明依赖，版本由构建/发布决定；判断基线请用 commit，不要用
`deepinfer.__version__`。

## 二、把引用变成可验证的坐标

### 2.1 引用格式

统一写成 `deepinfer/engine/llm_engine.py:889` 或 `csrc/engine/scheduler.hpp:81`：

- 路径相对源码根；
- 单点 `:889`，区间 `:889-980`；
- 不写 `L889`、不写超链接。

### 2.2 用脚本兜底

```bash
python3 tools/check_refs.py
python3 tools/check_refs.py lessons/07-cpp-scheduler/README.md
python3 tools/check_refs.py --stats
```

它检查三件事：文件是否存在、行号是否越界、正文里的图是否存在。换版本后先跑一遍，
越界的坐标就是需要重新定位的地方。

![图 0-2 读一章的工作流](img/fig-2-workflow.svg)

### 2.3 混合栈怎么读：`.py` → `_C` → `.hpp`

DeepInfer 的调度器不在 Python 里。读它的入口是这一行导入：

```python
# deepinfer/engine/llm_engine.py:19-31
from deepinfer._C.engine import (
    BlockManager,
    Scheduler,
    SchedulerOutputs,
    SequenceMetadata,
    ...
)
```

读法：

1. 先看 `deepinfer/_C/engine.pyi`（类型存根），知道 Python 能拿到什么；
2. 再看 `csrc/engine/pybind_scheduler.cpp`，知道每个方法的参数/返回值怎么映射；
3. 最后读 `csrc/engine/scheduler.hpp` 的实现。

`_C` 下每个 `.pyi` 对应一个 C++ 源文件，这就是 Python 与 C++ 的接口清单。

## 三、本课程的图：预渲染 SVG + 动画

| 类型 | 长什么样 | 用来讲什么 |
|---|---|---|
| `arch` | 分层/并排方框 + 箭头（静态） | 组件关系、进程拓扑、模块分层 |
| `flow` | 参与者为列、时间为轴，圆点沿箭头移动 | **数据在组件间怎么流动**（时序） |
| `tree` | 树节点 + 边（静态） | MTP 草稿树、块表、队列 |
| `gantt` / `budget` | 时间轴/预算条（`tools/custom_figs.py`） | 重叠调度、批预算 |

`flow` 的动画是 SMIL：每步的圆点在 18% 周期内走完箭头，然后停在终点等待下一轮。
**暂停也能读懂**——每步都有静态标签，动画只是把顺序与方向变直观。

生成与校验：

```bash
python3 tools/diagram.py lessons/07-cpp-scheduler/img/fig-1.spec.json \
    -o lessons/07-cpp-scheduler/img/fig-1.svg
python3 tools/diagram.py --validate
```

## 四、四条读码方法

### 4.1 入口反查：先找调用者

DeepInfer 的主干：

```text
LLM.generate → LLMEngine.add_request → LLMEngine.step
→ Scheduler.schedule（C++）→ Worker.execute_model_step
→ ModelRunner.execute_main_model / execute_sample → RequestOutput
```

反查命令：

```bash
grep -rn "def step" deepinfer/engine/llm_engine.py
grep -rn "\.step()" deepinfer | head
```

### 4.2 数据结构优先

先读四类结构，再读逻辑：

- `SchedulerOutputs`（`csrc/engine/scheduler.hpp:44`）：一步要算什么；
- `SequenceMetadata`（`csrc/engine/sequence.hpp:329`）：请求状态机与 block 表；
- `InputMetadata`（`deepinfer/model_executor/input_metadata/input_metadata.py`）：一次 forward 的输入；
- `SamplingParams`（`deepinfer/sampling_params.py:15`）：采样参数。

### 4.3 时序优先于类图

调度是纯时序问题：一步里"组批 → 分配 → 执行 → 回收"的先后决定吞吐。第 6、7、10 章
都是时序章；读的时候先画时间轴，再读代码。

### 4.4 边界穷举

- KV 块不够时调度器怎么办？（第 7、9 章）
- 异步调度下结果晚一步到，怎么保证不释放正在被读的 KV？（第 10 章）
- 投机草稿被拒，KV 与序列长度怎么回滚？（第 16 章）
- SWA 截断保留多少 token 才安全？（第 17 章）
- 图捕获失败或 batch 不在捕获尺寸里，回退路径是什么？（第 12 章）

## 五、DeepInfer 与别的推理框架差在哪

| 维度 | 典型 Python 推理框架 | DeepInfer |
|---|---|---|
| 调度器 | Python 类 | **C++ `struct Scheduler`**，Python 只调用 |
| 服务形态 | 在线 server | **离线推理**（在线 KV/编排不在本仓库） |
| 模型 | 通用 HF 模型 | 只支持 DeepSeek-V4.1-Flash（含 VL） |
| 投机 | 通用 EAGLE/draft | **DSpark + 置信度调度验证** |
| 长上下文 | 普通 prefill | **SWA bounded replay**（只重放有界后缀） |
| 可复现 | 默认不保证 | batch-invariant + deterministic sampling 开关 |
| 硬件 | NVIDIA 为主 | SM100 + Ascend 950 双栈 |

一句话：它是**把 DeepSeek 生产服务的核心路径开源出来的离线引擎**，所以每一处都偏向
"固定模型 + 固定硬件 + 极致调度"，而不是"通用可插拔"。

## 六、课程地图

| 部分 | 章节 |
|---|---|
| 一、全局 | 0 指南、1 项目全景、2 架构亮点、3 端到端时序 |
| 二、入口 | 4 LLM 入口、5 配置系统 |
| 三、核心 | 6 LLMEngine、7 C++ 调度器、8 序列与采样、9 KV 缓存、10 异步/ZOS |
| 四、执行 | 11 Worker/ModelRunner、12 CUDA Graph、13 DeepSeek 模型 |
| 五、并行与算子 | 14 并行/EPLB、15 算子、16 DSpark |
| 六、特性与运维 | 17 SWA replay、18 结构化输出、19 多模态、20 PD/部署、21 性能与工程 |

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `deepinfer/engine/llm_engine.py` | 1,050 行 | `LLMEngine`（131）、`step`（889） |
| `csrc/engine/scheduler.hpp` | 1,431 行 | `SchedulerOutputs`（44）、`Scheduler`（81） |
| `csrc/engine/sequence.hpp` | 425 行 | `SequenceMetadata`（329） |
| `csrc/engine/block_manager.hpp` | — | `BlockManager`（29） |
| `deepinfer/worker/worker.py` | 304 行 | `Worker`（52）、`execute_model_step`（90） |
| `deepinfer/worker/model_runner.py` | 690 行 | `ModelRunner`（55） |
| `deepinfer/config.py` | 244 行 | 四个 config（19/135/160/195） |
| `deepinfer/_C/engine.pyi` | — | Python↔C++ 的接口清单 |

## 常见误读

**误读 1：`Scheduler` 是 Python 类。**
实际：它在 `csrc/engine/scheduler.hpp:81`，Python 侧只是 `_C.engine` 的导入。

**误读 2：DeepInfer 是 vLLM/SGLang 那样的在线服务。**
实际：本仓库只开源离线推理；在线 KV 系统、P/D 编排、跨副本 LB 不在其中（README 明说）。

**误读 3：`deepinfer/` 就是全部。**
实际：调度与大量输入准备在 `csrc/`；硬件/拓扑在 `deep_cluster/`；内核在 `vendor/`。

**误读 4：异步调度只是"提前组批"。**
实际：它要求延迟释放（`DeferredRelease`）与流/广播配合，否则会释放正在被 GPU 读的 KV。

**误读 5：`deepinfer.__version__` 是基线版本。**
实际：版本由构建决定；基线用 commit。

## 自测

**1.** 为什么 DeepInfer 把调度器放在 C++ 里？给出两条理由。

<details><summary>参考答案</summary>

调度是每步都跑的 CPU 热路径（组批、块分配、预算记账），Python 对象与 GIL 开销会直接
变成 GPU 空转；把它放到 C++ 后，Python 只负责请求进出与模型执行。另外 C++ 侧可以直接
持有 block 表与序列状态，减少跨语言拷贝。

</details>

**2.** 你看到 `from deepinfer._C.engine import Scheduler`，接下来该读哪三个文件？

<details><summary>参考答案</summary>

`deepinfer/_C/engine.pyi`（接口）、`csrc/engine/pybind_scheduler.cpp`（绑定/参数映射）、
`csrc/engine/scheduler.hpp`（实现）。

</details>

**3.** `flow` 图里圆点沿箭头移动表达什么？暂停后还能读懂吗？

<details><summary>参考答案</summary>

表达数据在组件之间、按什么顺序流动。每步都有静态标签，暂停后仍能按时序读懂；动画只是
强调方向与先后。

</details>

**4.** 课程为什么把"在线服务"排除在外？

<details><summary>参考答案</summary>

本仓库只开源离线推理；在线 KV cache 系统、P/D 分离编排、跨 DP 副本负载均衡不在其中
（README 的 "Required for a complete inference service (not included in this release)"）。

</details>

**5.** 一个 Scheduler 进程里有几个 worker？

<details><summary>参考答案</summary>

没有"每 rank 一个 Scheduler 进程"这种设计——这是离线引擎：一个 `LLMEngine` 在一组
进程里初始化 worker，调度器在 C++ 侧按 DP rank 组织。具体数量取决于 `ParallelConfig`
（第 14 章）。

</details>

**6.** 为什么课程要求每章至少两张图、数据流章节至少一张动画？

<details><summary>参考答案</summary>

这个画像的读者缺的是"数据怎么流动、顺序如何"的直觉；静态组件图讲不清时序，字符画又
不可读、不可校验。预渲染 SVG 兼顾清晰、可 diff、可动画与可脚本校验。

</details>

## 延伸阅读

- `docs/source-map.md`：源码地图（模块、主干、各章入口）。
- `docs/diagram-style.md`：图的规范与生成器用法。
- `doc/inference_deployment_qa.md`：生产部署架构（第 20 章的二手材料）。
- 下一章：[第 1 章 项目全景](../01-project-map/README.md)。
