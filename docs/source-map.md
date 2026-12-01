# 源码坐标地图

课程所有引用锚定同一份源码快照：

| 项 | 值 |
|---|---|
| 源码路径 | `/home/zhaochen/learning/.deepinfer-src` |
| 基线 commit | `700814822b63fd04b73146b7deb346380cd90351` |
| commit 日期 | 2026-12-01（main 分支） |
| 获取方式 | GitHub tarball（`codeload.github.com/deepseek-ai/DeepInfer/tar.gz/<sha>`），解压 6.2 MB |
| Python | `>=3.10`（`pyproject.toml`）；运行时依赖 `torch`、`transformers` |
| 规模 | `deepinfer/` + `deep_cluster/` 共 250 个 `.py`（约 5.24 万行）；`csrc/` 42 个 C++/CUDA 文件（约 7,391 行）；`tests/` 25 个；`examples/` 13 个；`doc/` 7 个文件 |
| 硬件 | NVIDIA SM100、Huawei Ascend 950（aarch64 host） |

> 这是**离线推理**（offline inference）框架：官方 README 明确说"本开源版本提供离线推理"，
> 在线服务的 KV cache 系统、VE/Prefill/Decode 分离、跨 DP 副本负载均衡不在本仓库内。
> 课程按这个边界讲：仓库里有什么就讲什么，缺的部分在对应章节注明"未包含"。

## 一、顶层目录

| 目录 | 作用 |
|---|---|
| `deepinfer/` | Python 主包：入口、引擎、worker、模型执行、结构化输出、多模态 VE |
| `deep_cluster/` | 主机与设备拓扑：`hardware/`（nvidia/ascend/cpu）、`topology/`（NUMA/绑核） |
| `csrc/` | C++/CUDA 扩展：**调度器就在这**（`engine/scheduler.hpp`）、序列、MTP、ZOS、shm |
| `vendor/` | 外部内核占位（FlashMLA / DeepGEMM / DeepEP / DeepSelect，各平台） |
| `examples/` | 13 个可运行示例：`_launch.py`、`_structured_output.py`、`benchmark.py`… |
| `tests/` | 25 个测试文件 |
| `eval/` | 评测脚本（aime / gpqa / hle） |
| `doc/` | `inference_deployment_qa.md`：生产部署架构问答 |
| `scripts/` `Makefile` `build.sh` | 构建 C++ 扩展、生成 stub、格式化 |

## 二、`deepinfer/` 子包

| 子包 | 文件数 | 职责 | 章节 |
|---|---|---|---|
| `model_executor/` | 179 | 模型、层、kernel、并行、EPLB、输入元数据 | 11—15 |
| `worker/` | 11 | `Worker`、`ModelRunner`、KV 缓存引擎、CUDA Graph | 10—12 |
| `engine/` | 6 | `LLMEngine`、`EngineArgs`、统计日志、profile server | 4、6 |
| `ve/` | 9 | 多模态（Vision Encoder）输入处理 | 19 |
| `hugging_face/` | 8 | HF tokenizer/config 适配 | 4 |
| `structure_output/` | 5 | 结构化输出（compiler/matcher/mask） | 18 |
| `npu_ops/` | 3 | Ascend NPU 算子封装 | 15 |
| `entrypoints/` | 2 | `LLM` 离线入口 | 4 |
| `distributed/` | 2 | 共享内存广播 | 10 |

顶层单文件也很重要：`config.py`（4 个配置 dataclass）、`sequence.py`、`sampling_params.py`、
`environ.py`（环境变量）、`model_config_loader.py`、`shared_memory.py`、`timer.py`、
`platform.py`。

## 三、C++ 扩展（`csrc/`）

| 文件 | 行数 | 内容 |
|---|---|---|
| `engine/scheduler.hpp` | 1,431 | **调度器**：批组成、chunked prefill、抢占、MTP 预算 |
| `engine/sequence.hpp` | 425 | 序列状态机与 block 表 |
| `engine/mtp_varlen.hpp` | 343 | MTP/投机变长草稿的调度 |
| `engine/zos.cpp` | 307 | 零开销调度（ZOS）相关 |
| `engine/prepare_sample.cpp` | 326 | 采样输入准备 |
| `engine/flops_estimator.hpp` | 315 | 算力/耗时估算（只喂 MFU 统计，不参与调度；见 `scheduler.hpp:742`） |
| `engine/input_metadata/prepare_tensor_input_v4.cpp` | 809 | 把调度结果摊成张量 |
| `shm_broadcast.cpp` | 331 | 共享内存广播 |
| `eplb/…` | — | 专家并行重排（UDMA 等） |

Python 侧通过 `deepinfer._C.engine` 导入：`Scheduler`、`SequenceMetadata`、`SchedulerOutputs`、
`BlockManager`、`FlopsEstimator`、`RequestOutputPool` 等（见 `_C/engine.pyi`）。

## 四、一条请求的主干（第 3 章逐站展开）

```text
LLM.generate            deepinfer/entrypoints/llm.py:90
  → _add_request        deepinfer/entrypoints/llm.py:146
  → LLMEngine.add_request   deepinfer/engine/llm_engine.py:495
  → LLMEngine.step      deepinfer/engine/llm_engine.py:889
  → Scheduler.schedule  csrc/engine/scheduler.hpp（经 _C 绑定）
  → Worker.execute_model_step  deepinfer/worker/worker.py:90
  → ModelRunner.execute_main_model / execute_sample
  → LLMEngine._process_model_outputs  deepinfer/engine/llm_engine.py:716
  → RequestOutput
```

## 五、各章主入口

| 章 | 主入口 |
|---|---|
| 3 | `deepinfer/entrypoints/llm.py`、`engine/llm_engine.py`、`worker/worker.py` |
| 4 | `entrypoints/llm.py`、`engine/arg_utils.py`、`hugging_face/` |
| 5 | `deepinfer/config.py`、`environ.py`、`model_config_loader.py` |
| 6 | `engine/llm_engine.py`、`engine/stats_logger.py` |
| 7 | `csrc/engine/scheduler.hpp`、`sequence.hpp`、`csrc/engine/pybind_scheduler.cpp` |
| 8 | `sequence.py`、`sampling_params.py`、`worker/target_sampling*` |
| 9 | `worker/cache_engine.py`、`model_executor/layers/mtp_info_pool.py` |
| 10 | `worker/base.py`、`engine/llm_engine.py` 的异步路径、`csrc/engine/zos.cpp`、`distributed/shm_broadcast.py` |
| 11 | `worker/worker.py`、`worker/model_runner.py`、`model_executor/input_metadata/` |
| 12 | `worker/cuda_graph_runner.py`、`worker/decode_perf_cache.py`、`worker/dflash_cuda_graph_runner.py` |
| 13 | `model_executor/models/deepseek.py`、`decoder_layer.py`、`models/v4_modules/` |
| 14 | `model_executor/parallel_utils/`、`model_executor/eplb/` |
| 15 | `model_executor/layers/`、`csrc/`、`vendor/` |
| 16 | `csrc/engine/mtp_varlen.hpp`、`models/mtp/`、`layers/target_sampling.py` |
| 17 | `engine/llm_engine.py`（`pe_*` 系列）、`model_executor/input_metadata/yoco.py` |
| 18 | `structure_output/`、`examples/_structured_output.py` |
| 19 | `ve/`、`models/deepseek_vl.py`、`models/vision_encoder/` |
| 20 | `engine/llm_engine.py:830`（`init_pd_split`）、`doc/inference_deployment_qa.md`、`deep_cluster/topology/` |
| 21 | `engine/stats_logger.py`、`engine/profile_server.py`、`timer.py`、`tests/`、`Makefile` |
