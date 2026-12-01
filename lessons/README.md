# DeepInfer 源码解读课程目录

本课程只读**源码**，不读二手笔记。所有章节锚定同一份源码基线：

| 基线项 | 值 |
|---|---|
| commit | `700814822b63fd04b73146b7deb346380cd90351` |
| 日期 | 2026-12-01（main 分支） |
| 规模 | `deepinfer/` + `deep_cluster/` 250 个 `.py`；`csrc/` 42 个 C++/CUDA 文件 |
| 源码副本 | `/home/zhaochen/learning/.deepinfer-src`（可用 `DEEPINFER_SRC` 覆盖） |

完整说明与复现命令见 [项目 README 的"源码基线"一节](../README.md#源码基线source-baseline)。

> DeepInfer 是**离线推理**框架（README 明确说明）：在线服务的 KV cache 系统、VE/P/D
> 分离、跨副本负载均衡不在本仓库。课程按这个边界讲，缺的部分在章节里注明。

阅读顺序是**自顶向下**：先建立全局地图与端到端时序，再沿一条请求的真实路径
（`LLM.generate` → `Engine` → C++ Scheduler → Worker → ModelRunner → Sampler）逐层下钻，
最后读 DeepSeek 特化：DSpark、SWA bounded replay、batch-invariant、EPLB。

> 图：所有结构图/流程图都是预渲染 SVG，数据流用动画表示；规则见
> [`docs/diagram-style.md`](../docs/diagram-style.md)。正文不出现 ASCII 框图。

## 第一部分 · 全局视角

### 0. [阅读指南：基线、源码地图与读码方法](00-reading-guide/README.md)

源码怎么放、commit 怎么锚、`路径:行号` 怎么复核、四条读码方法、图的约定，以及
"Python 前端 + C++ 调度器"这种混合栈该怎么读。

### 1. [项目全景：DeepInfer 是什么，仓库长什么样](01-project-map/README.md)

`deepinfer/` 的 9 个子包、`deep_cluster/` 的硬件与拓扑、`csrc/` 的 C++ 调度器、
`vendor/` 的内核占位、`doc/` 的部署问答；为什么调度器放在 C++。**图 2 张。**

### 2. [架构亮点：离线优先、C++ 零开销调度与 DeepSeek 特化](02-architecture-highlights/README.md)

七个关键设计：C++ 调度器、异步调度（ZOS）、DSpark 与置信度验证、SWA bounded replay、
batch-invariant + deterministic sampling、EPLB、PD 分离预留。**图 3 张，含数据流动画。**

### 3. [一次请求的完整旅程（端到端时序）](03-request-lifecycle/README.md)

从 `LLM.generate` 到最后一个 `RequestOutput`：加请求、调度、执行、采样、回收。
只给主干与接口。**图 2 张，其中请求数据流必须是动画。**

## 第二部分 · 入口与配置

### 4. [LLM 入口与 EngineArgs](04-llm-entry/README.md)

`LLM` 的构造与 `generate`；`EngineArgs` 如何变成四个 config；HF tokenizer 适配；
`examples/_launch.py` 的最小启动路径。

### 5. [配置系统：四个 config、环境变量与模型配置](05-config-system/README.md)

`ModelConfig / CacheConfig / ParallelConfig / SchedulerConfig` 的职责与互相约束；
`environ.py` 的开关；`model_config_loader.py` 如何解析 HF 配置。

## 第三部分 · 引擎核心

### 6. [LLMEngine 与 step 循环](06-llm-engine/README.md)

`LLMEngine` 的初始化顺序（worker → cache → scheduler）；`add_request` 的准入；
`step()` 的一轮：调度 → 执行 → 处理输出；`_process_model_outputs` 的状态机。

### 7. [C++ 调度器：Sequence、BlockManager 与 SchedulerOutputs](07-cpp-scheduler/README.md)

`csrc/engine/scheduler.hpp` 的批组成、chunked prefill、抢占与 MTP 预算；`sequence.hpp`
的状态机；`BlockManager` 的块分配；Python 侧如何通过 `_C.engine` 调用。**图 3 张，
含调度循环动画。**

### 8. [序列、采样参数与确定性](08-sequence-sampling/README.md)

`sequence.py` 与 `sampling_params.py`；`seq_seed`、deterministic sampling 的实现；
batch-invariant 开关如何影响 kernel 选择与结果可复现性。

### 9. [KV 缓存引擎](09-kv-cache/README.md)

`worker/cache_engine.py`：块大小、层数、每层 KV 的布局与显存计算；与 `BlockManager`
的接口；SWA 窗口对缓存的影响；容量估算与 profile run 的关系。

### 10. [异步调度、ZOS 与延迟释放](10-async-scheduling/README.md)

异步调度如何把 CPU 组批与 GPU 执行重叠；`zos.cpp` 的 zero-overhead 语义；
`DeferredRelease` 为什么必须延迟释放；copy stream 与 `shm_broadcast` 的角色。

## 第四部分 · 执行

### 11. [Worker 与 ModelRunner](11-worker-model-runner/README.md)

`Worker.execute_model_step` 的输入输出；`ModelRunner` 的 `_prepare_input`、
`execute_main_model`、`execute_sample`、`post_process`；`InputMetadata` 的字段与
`prepare_tensor_input_v4.cpp` 的分工。

### 12. [CUDA Graph 与解码性能缓存](12-cuda-graph/README.md)

普通图、target-sampling 图、DFlash 图的捕获与重放；`decode_perf_cache` 如何估算
不同 batch 的解码耗时；捕获失败/尺寸不匹配时的回退。

### 13. [模型层：DeepSeek V4.1](13-model-deepseek/README.md)

`models/deepseek.py` 的组装；`decoder_layer.py` 一层里的 attention/MoE/MTP；
`v4_modules/` 的特化模块（engram、hc、compress 等）；权重加载。

## 第五部分 · 并行与算子

### 14. [并行：Attention DP/CP、MoE EP 与 EPLB](14-parallel-eplb/README.md)

`parallel_utils/` 的通信组（TP/DP/CP/EP）；`communication_op.py` 的 all-reduce/all-to-all；
`eplb/` 的专家重排策略与 shuffle kernel。

### 15. [算子层：attention、linear、rotary 与 TileLang](15-kernels/README.md)

`layers/attention_backend.py` 的后端选择；`linear.py`、`layernorm.py`、
`rotary_embedding.py`；`tilelang_ops/` 与 `csrc/`、`vendor/` 内核的边界。

### 16. [DSpark 与置信度调度验证](16-dspark/README.md)

投机解码在本框架里的形态：草稿（MTP varlen）、置信度估计、验证预算如何调度；
`mtp_varlen.hpp` 的变长草稿；接受率与回滚。

## 第六部分 · 特性与运维

### 17. [SWA bounded replay](17-swa-replay/README.md)

滑动窗口注意力下，prefill 只重放"有界后缀"为什么成立；`yoco.py` 的截断参数
（`KEEP_TOKENS`）；保留长度的下界推导（必须覆盖窗口 + 最大回滚）；错误配置会怎样。

### 18. [结构化输出](18-structured-output/README.md)

`structure_output/` 的 compiler/matcher/mask 三段；正则/JSON schema/EBNF 的编译；
每步 mask 如何进入采样；`examples/_structured_output.py` 的用法。

### 19. [多模态与 VE](19-multimodal/README.md)

`ve/` 的 processor 与 schema；多模态 token 如何进入序列；`models/deepseek_vl.py`
与 `vision_encoder/`；图像预处理与张量输入。

### 20. [PD 分离与部署](20-pd-deployment/README.md)

`init_pd_split` 与 `pe_*` 接口预留了什么；生产部署架构（`doc/inference_deployment_qa.md`）；
`deep_cluster/topology/` 的绑核与 NUMA；本仓库缺的三块（KV cache 系统、分离编排、LB）。

### 21. [性能、可观测与工程实践](21-perf-engineering/README.md)

`stats_logger.py` 的指标与日志；`profile_server.py`；`FlopsEstimator` 如何估算上限；
`eval/` 的评测；`tests/` 的组织；`Makefile`/`build.sh` 与 C++ 扩展构建。

## 附录

- [术语表（全课程统一）](../notes/glossary.md)
- [源码坐标地图](../docs/source-map.md)
- [图表规范](../docs/diagram-style.md)
