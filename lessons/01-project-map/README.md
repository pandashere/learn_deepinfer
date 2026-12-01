# 第 1 章：项目全景——DeepInfer 是什么，仓库长什么样

第 0 章给了你坐标与读法，这一章给地图。DeepInfer 的仓库只有 6 MB，但它的分层与常见
Python 推理框架不同：**入口与执行在 Python，调度与状态在 C++，硬件与拓扑在
`deep_cluster/`，高性能内核在 `vendor/` 的独立仓库里**。把四层分清，后面读任何文件
都能立刻回答"它属于哪层、和谁说话"。

![图 1-1 DeepInfer 仓库的分层](img/fig-1-layers.svg)

图 1-1 的读法：请求从 `LLM` 进来，`LLMEngine` 一次调度要走 `_C` 到 C++ 的 `Scheduler`，
执行落回 Python 的 `Worker/ModelRunner`；真正跑算子的内核来自 `vendor/` 与 `csrc/`。

## 本课定位

### 你将学会

- 用一句话说清 DeepInfer 的定位：**DeepSeek 生产服务的离线推理内核**，只支持
  DeepSeek-V4.1-Flash，只面向 SM100 与 Ascend 950。
- 读懂 `deepinfer/` 的 9 个子包与三张"外部依赖"（`csrc`、`deep_cluster`、`vendor`）。
- 解释为什么调度器在 C++、为什么在线服务不在本仓库。
- 按五条入口各走一遍：`LLM.generate`、`LLMEngine.step`、`Scheduler.schedule`、
  `Worker.execute_model_step`、`ModelRunner.execute_main_model`。

### 前置知识

第 0 章；KV cache、TP/EP 的基本概念。

### 本章不深入

各模块实现分别在第 4—21 章；本章只给"谁在哪、负责什么"。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 运行时 | runtime | `deepinfer/` 下的 Python 部分 | `deepinfer/` |
| C++ 核心 | C++ core | 调度、序列、块管理、ZOS、共享内存 | `csrc/engine/` |
| 集群层 | cluster | 硬件探测与拓扑（NUMA、绑核） | `deep_cluster/` |
| 外部内核 | vendor kernels | FlashMLA/DeepGEMM/DeepEP/DeepSelect 的占位与封装 | `vendor/` |
| 绑定层 | binding | `_C` 扩展：Python 调用 C++ 的唯一入口 | `deepinfer/_C/` |
| 引擎 | engine | `LLMEngine`：把请求、调度、执行串起来 | `deepinfer/engine/` |
| 执行器 | worker | `Worker`：一步 forward+采样 | `deepinfer/worker/` |
| 模型执行 | model executor | 模型、层、并行、EPLB、输入元数据 | `deepinfer/model_executor/` |

## 一、DeepInfer 到底卖什么

README 的定位很直接："DeepInfer is the high-performance inference framework that powers
DeepSeek's large-scale production services. This open-source release provides offline
inference with the core features needed for serving at scale."

拆开看三件事：

| 组成 | 解决什么 | 落点 |
|---|---|---|
| **离线引擎** | 用 `LLM.generate` 跑批量请求，不提供 HTTP server | `deepinfer/entrypoints/llm.py` |
| **DeepSeek 特化** | V4.1-Flash 的 attention/MoE/MTP、VL 变体 | `deepinfer/model_executor/models/` |
| **生产级调度** | C++ 零开销调度、异步、EPLB、DSpark | `csrc/engine/`、`deepinfer/worker/` |

它的边界也写在 README 里：**"Required for a complete inference service (not included in
this release)"**——在线 KV cache 系统、VE/Prefill/Decode 分离编排、跨 DP 副本负载均衡
不在仓库。课程严格按这个边界讲，第 20 章会把"缺的部分"列清楚。

## 二、仓库顶层：四个世界

```text
.deepinfer-src/
  deepinfer/        Python 主包（250 个 .py 里绝大多数）
  deep_cluster/     硬件与拓扑（hardware/、topology/）
  csrc/             C++/CUDA 扩展（scheduler.hpp 等 42 个文件）
  vendor/           外部内核占位（FlashMLA/DeepGEMM/DeepEP/DeepSelect）
  doc/              部署架构问答
  examples/         13 个示例（含多进程启动、结构化输出、benchmark）
  tests/            25 个测试
  eval/             评测脚本（aime/gpqa/hle）
  scripts/ Makefile build.sh   构建与格式化
```

两个判断"该读哪"的经验：

- 看到 **`_C`** 就是 Python↔C++ 边界，去 `csrc/` 找实现；
- 看到 **`tilelang_ops` / `npu_ops` / `vendor`** 就是算子层，别在主逻辑里找。

## 三、`deepinfer/` 子包地图

![图 1-2 deepinfer/ 子包地图](img/fig-2-modules.svg)

| 子包 | 文件数 | 职责 | 章节 |
|---|---|---|---|
| `model_executor/` | 179 | 模型、层、kernel 封装、并行、EPLB、输入元数据 | 11—15 |
| `worker/` | 11 | `Worker`、`ModelRunner`、KV 缓存、CUDA Graph | 10—12 |
| `ve/` | 9 | 多模态（Vision Encoder）输入 | 19 |
| `hugging_face/` | 8 | HF tokenizer/config 适配 | 4 |
| `engine/` | 6 | `LLMEngine`、`EngineArgs`、统计、profile | 4、6 |
| `structure_output/` | 5 | 结构化输出编译器/匹配器/mask | 18 |
| `npu_ops/` | 3 | Ascend 算子封装 | 15 |
| `entrypoints/` | 2 | `LLM` | 4 |
| `distributed/` | 2 | 共享内存广播 | 10 |

顶层单文件同样重要：`config.py`（四个 config）、`sequence.py`（Python 侧采样/输出结构）、
`sampling_params.py`、`environ.py`（环境变量开关）、`model_config_loader.py`、
`shared_memory.py`、`timer.py`、`platform.py`。

## 四、`csrc/`：调度器在这里

| 文件 | 行数 | 内容 |
|---|---|---|
| `engine/scheduler.hpp` | 1,431 | `SchedulerOutputs`（44）、`Scheduler`（81） |
| `engine/sequence.hpp` | 425 | `SequenceStatus`（30）、`SequenceMetadata`（329） |
| `engine/block_manager.hpp` | — | `BlockManager`（29） |
| `engine/mtp_varlen.hpp` | 343 | 变长草稿的调度 |
| `engine/zos.cpp` | 307 | 零开销调度 |
| `engine/input_metadata/prepare_tensor_input_v4.cpp` | 809 | 调度结果 → 张量 |
| `shm_broadcast.cpp` | 331 | 共享内存广播 |

为什么调度在 C++：

1. 调度是每步都跑的 CPU 热路径（组批、块分配、预算记账），Python 的对象与 GIL 开销
   会直接变成 GPU 空转；
2. C++ 侧可以直接持有 `Sequence` 与 block 表，避免每步跨语言拷贝；
3. 与 `zos.cpp` 的异步语义配合，可以把"调度"藏进"GPU 执行"的时间里。

## 五、`deep_cluster/` 与 `vendor/`

- `deep_cluster/hardware/`：`nvidia.py`、`ascend.py`、`cpu.py` 探测设备能力（算力上限、
  显存、HBM 带宽）；`get_bf16_tflops_limit` 这类函数被调度/估算使用。
- `deep_cluster/topology/`：NUMA 与绑核（`bind.py`），决定进程/线程落在哪些核与内存节点。
- `vendor/`：FlashMLA（attention）、DeepGEMM（GEMM）、DeepEP（专家并行通信）、
  DeepSelect（筛选）的占位目录——真正的内核由 `scripts/build_vendor.sh` 拉取构建。

## 六、五条进入源码的路线

| 目的 | 入口（`文件:行`） | 下一步 |
|---|---|---|
| 离线怎么跑 | `deepinfer/entrypoints/llm.py:90`（`generate`） | 第 3、4 章 |
| 一步做了什么 | `deepinfer/engine/llm_engine.py:889`（`step`） | 第 6 章 |
| 调度怎么决定 | `csrc/engine/scheduler.hpp:81`（`Scheduler`） | 第 7 章 |
| 模型怎么执行 | `deepinfer/worker/worker.py:90`（`execute_model_step`） | 第 11 章 |
| 一次 forward | `deepinfer/worker/model_runner.py:318`（`execute_main_model`） | 第 11—12 章 |

## 七、版本演进留下的痕迹

| 现象 | 说明 |
|---|---|
| `models/v4_modules/` 与 `deepseek.py` 并存 | 新特化模块（engram/hc/compress）拆进子目录，主组装仍在 `deepseek.py` |
| `input_metadata/` 下 `yoco.py`、`dflash.py` | SWA bounded replay 与 DFlash 各自独立的输入准备 |
| `worker/` 里多个 `*_cuda_graph_runner.py` | 主模型、target sampling、DFlash 分别捕图 |
| `npu_ops/` 与 `tilelang_ops/{cuda,asc}` | 同一算子的 NVIDIA / Ascend 双实现 |

判断"读哪份实现"的原则：看设备分支（`platform.py`）与配置开关，不要按文件名新旧猜。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `deepinfer/entrypoints/llm.py` | 200 行 | `LLM`（23）、`generate`（90） |
| `deepinfer/engine/llm_engine.py` | 1,050 行 | `LLMEngine`（131）、`step`（889） |
| `deepinfer/engine/arg_utils.py` | 115 行 | `EngineArgs`（18） |
| `deepinfer/config.py` | 244 行 | 四个 config（19/135/160/195） |
| `csrc/engine/scheduler.hpp` | 1,431 行 | `Scheduler`（81） |
| `csrc/engine/sequence.hpp` | 425 行 | `SequenceMetadata`（329） |
| `deep_cluster/hardware/nvidia.py` | — | 设备探测 |
| `doc/inference_deployment_qa.md` | — | 生产部署问答 |

## 常见误读

**误读 1：`deepinfer/` 就是全部实现。**
实际：调度、序列、块管理、ZOS 在 `csrc/`；硬件与拓扑在 `deep_cluster/`。

**误读 2：没有 server 是因为"还没写"。**
实际：README 明确本开源版本只提供离线推理；在线部分（KV 系统、P/D 编排、LB）属于
生产栈，不在这个仓库。

**误读 3：`vendor/` 里能看到内核源码。**
实际：那是占位目录，真正的内核由构建脚本从独立仓库拉取。

**误读 4：`models/` 支持很多模型。**
实际：只支持 DeepSeek-V4.1-Flash（含 VL 变体）。

**误读 5：`_C` 是纯 Python 包。**
实际：`deepinfer/_C/*.pyi` 是类型存根，实现在 `csrc/` 编译出的扩展里。

## 自测

**1.** 为什么调度器放在 C++，而不是 Python？

<details><summary>参考答案</summary>

调度是每步都跑的 CPU 热路径，Python 的对象/GIL 开销会变成 GPU 空转；C++ 还能直接持有
sequence 与 block 表，避免每步跨语言拷贝，并与 ZOS 的异步语义配合。

</details>

**2.** `deepinfer/_C/engine.pyi` 的作用是什么？

<details><summary>参考答案</summary>

类型存根：告诉 Python 侧哪些 C++ 方法/类可用、签名是什么。读它就能知道 Python 与 C++
之间的接口清单，再去 `csrc/engine/` 找实现。

</details>

**3.** 想找"块是怎么分配的"，去哪个文件？

<details><summary>参考答案</summary>

`csrc/engine/block_manager.hpp`（`BlockManager` 在 29 行），调度器通过它分配/回收块。

</details>

**4.** 本仓库缺了哪三块才能构成完整在线服务？

<details><summary>参考答案</summary>

按 README：在线 KV cache 系统、VE/Prefill/Decode 分离编排、跨 DP 副本负载均衡。

</details>

**5.** `deep_cluster/` 与推理性能有什么关系？

<details><summary>参考答案</summary>

它探测硬件能力（算力/显存/带宽）并做 NUMA 与绑核；调度器的 batch 上限与进程落点都依赖
这些信息。

</details>

**6.** 看到 `tilelang_ops/` 目录，应该期待它里面是什么？

<details><summary>参考答案</summary>

TileLang 写的算子，分 `cuda/` 与 `asc/` 两套实现；属于算子层（第 15 章），不是主逻辑。

</details>

## 延伸阅读

- `doc/inference_deployment_qa.md`：生产架构与部署问答。
- `docs/source-map.md`：本章的详细版。
- 下一章：[第 2 章 架构亮点](../02-architecture-highlights/README.md)。
