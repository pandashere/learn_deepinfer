# 第 5 章：配置系统——四个 config、环境变量与模型配置

第 4 章讲的是"参数怎么进来"：`LLM(...)` 的 kwargs 变成 `EngineArgs`。这一章讲"参数进来
之后变成了什么"。在 DeepInfer 里，一个数字从调用方传进来到真正影响调度，中间要过五道手：
`EngineArgs` → 四个 config 的构造函数 → 各自的推导函数与断言 → Python 侧引擎/worker 的
消费 → C++ `Scheduler` 构造函数里的 `attr().cast<int>()`。任何一道手都可能改变这个数字，
也可能直接抛异常让引擎起不来。

不读这一章会卡在三个地方。第一，你要是照着 vLLM 的经验写 `max_num_batched_tokens=2048,
max_model_len=32768`，非 chunked 模式下启动就会失败，而报错来自 `SchedulerConfig._verify_args`
里一句很长的 `ValueError`，搜索关键词不在你手边。第二，`max_model_len` 和
`runtime_max_model_len` 是两个不同的值，后者才是 C++ 里用来校验 position 上界的那个；
把它们当同一个值读 `scheduler.hpp` 会看不懂那些 `position_end` 断言。第三，环境变量在
DeepInfer 里是**读一次就缓存**的描述符，不是 `os.getenv`，所以"我在构造 LLM 之后改
`os.environ` 为什么没生效"是一个必然会被问到的坑（`environ.py` 专门提供了 `rearm()`
来解这个坑）。

和前后章的分工：第 4 章讲入口和 tokenizer，不讲 config 的内部结构；第 7 章讲 C++ 调度
算法，会用到本章算出来的 `max_num_batched_tokens`、`max_num_seqs`、`runtime_max_model_len`，
但不再解释它们怎么来的；第 9 章讲 KV cache 的显存计算，从 `CacheConfig` 的
`num_gpu_blocks` 开始，而那一节之前要先用本章的 `_init_cache` 顺序。本章只关心
"配置怎么成型、怎么被校验、怎么被消费"。

## 本课定位

### 你将学会

- 说出四个 config 各自的职责、字段来源、以及哪些字段是"构造时算出来的"、哪些是"profile 之后回填的"。
- 复述 `SchedulerConfig._verify_args` 的两条硬约束，并解释每条约束在防什么。
- 推导 `max_num_batched_tokens` 与 `runtime_max_model_len`，包括 `DEEPINFER_USE_NEXTN_DECODE`
  和 `DEEPINFER_ZERO_OVERHEAD_SCHEDULING` 各贡献了什么。
- 解释 `environ.py` 的 `EnvVar` 描述符为什么不是普通 `os.getenv`，以及 `rearm()` 什么时候必须用。
- 说明 `model_config_loader.py` 如何把 HF `config.json` 变成一个带 `gpt` / `vl_aligner`
  的 `AttrDict`，以及 `platform.py` 如何选择 NVIDIA / Ascend 实现。
- 追踪一个参数从 `examples/offline_inference.py` 到 `csrc/engine/scheduler.hpp` 的完整调用链。

### 前置知识

第 4 章（`LLM` 入口与 `EngineArgs`）以及 [第 1 章 项目全景](../01-project-map/README.md)
里 `deepinfer/` 的目录划分。需要知道 prefill / decode、`max_num_seqs`（同时在跑的序列
上限）这两个概念；chunked prefill 只要知道"一个长 prompt 可以拆成几步算"，细节在第 7 章。

### 本章不深入

- 调度算法本身：`_schedule_prefill` / `_schedule_decode` 如何选序列，见第 7 章。
- KV cache 的显存公式与块布局：见第 9 章；本章只讲 `CacheConfig` 的字段谁写谁读。
- 异步调度（ZOS）如何用 `runtime_max_model_len` 里多出来的那一段：见第 10 章。
- MTP / DSpark 的草稿调度：见第 16 章；本章只讲 `nextn` 这个数字怎么进配置。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 引擎参数 | engine args | 调用方能传的全部字段，dataclass | `deepinfer/engine/arg_utils.py:17` |
| 模型配置 | ModelConfig | 模型/分词器/序列长度上限，并持有解析后的 HF 配置 | `deepinfer/config.py:19` |
| 缓存配置 | CacheConfig | 块大小、显存占比、profile 后回填的块数 | `deepinfer/config.py:135` |
| 并行配置 | ParallelConfig | DP/CP/EP 与其推导出的 rank、world size | `deepinfer/config.py:160` |
| 调度配置 | SchedulerConfig | 每步 token 预算、并发序列上限、chunked prefill 开关 | `deepinfer/config.py:195` |
| 序列上限 | max_model_len | 用户声明的 prompt + 输出总长上限 | `deepinfer/config.py:69` |
| 运行时上限 | runtime_max_model_len | 所有 position 的开区间上界，比上面那个大 | `deepinfer/config.py:11` |
| 投机宽度 | nextn | 一次解码顺带猜测的草稿 token 数 | `deepinfer/environ.py:130` |
| 环境变量描述符 | EnvVar | 首次访问时求值并缓存的非数据描述符 | `deepinfer/environ.py:38` |
| 重新装载 | rearm | 清掉缓存，让下一次访问重新读 `os.environ` | `deepinfer/environ.py:238` |
| 块 | block | KV cache 的分配单位，本章只关心它的 token 数 | `deepinfer/config.py:142` |
| 引擎类型 | EngineType | NORMAL / PROMPT / COMPLETION 三种角色 | `deepinfer/engine/engine_type.py:4` |

## 一、模块总览：它在系统里的位置

配置系统的职责是：**把一堆异构来源（用户 kwargs、环境变量、HF `config.json`、硬件探测）
收敛成四个不可变的值对象，并在构造期就把矛盾组合挡掉**。它不负责的事情有三件：
不做资源分配（`num_gpu_blocks` 是 profile 之后回填的）、不做调度决策（预算怎么花是 C++
的事）、不做运行期热更新（改配置要重建引擎）。

![图 5-1 配置系统：四个 config 谁写、谁读](img/fig-1-configs.svg)

图 5-1 的读法：左边是"来源"，`EngineArgs` 是唯一入口（`LLM(...)` 的 kwargs 全部落到它
身上，环境变量只在 `__post_init__` 里补默认值）；中间是四个 config，它们之间**没有互相
引用**，只有一个方向的数据流——`ModelConfig.max_model_len` 同时喂给 `SchedulerConfig` 和
自己的两个推导函数；右边是消费者，其中 C++ `Scheduler` 通过 pybind 拿的是
`SchedulerConfig` 这个 Python 对象的**属性**，所以 Python 侧给它加字段（`engine_type`、
`driver_gpu_id`）不需要改 C++ 构造签名。

配置的创建只有一个入口：`EngineArgs.create_engine_configs`（`deepinfer/engine/arg_utils.py:62-64`）。
`LLMEngine.from_engine_args`（`deepinfer/engine/llm_engine.py:483-492`）调它，把返回的
四元组直接展开成 `LLMEngine.__init__` 的四个位置参数。也就是说，**四个 config 在
`LLMEngine` 存在之前就已经全部构造完毕**，引擎构造函数里不再做任何配置推导。

## 二、关键数据结构

四个 config 都是普通 class（不是 dataclass），字段全部在 `__init__` 里赋值。下面四张表
按"谁写 / 谁读"列字段，只收本章会用到的。注意一个共同点：**没有 setter，也没有
`frozen` 保护**，所谓"不可变"只是约定——唯一的合法写入方是 profile 阶段回填。

### 2.1 ModelConfig

| 字段 | 类型/来源 | 谁写 | 谁读 | 说明 |
|---|---|---|---|---|
| `model` / `tokenizer` | 用户 | `__init__` | `_load_model_cfg`、`get_hf_tokenizer` | 必须指向含 `config.json` 的 HF 目录 |
| `load_format` | `"auto"` / `"dummy"` | `_verify_load_format` | `_run_workers("load_model")` | `dummy` 用于 profile，不读权重 |
| `max_num_seqs` | 用户 | `__init__` | 写进 `model_cfg.gpt` | 见 2.1 的代码块 |
| `max_model_len` | 用户，缺省 4096 | `__init__` | 两个推导函数、C++ | 用户声明的上限 |
| `runtime_max_model_len` | 推导 | `_get_runtime_max_model_len` | C++ `Scheduler`、`validate_candidate_block_capacity` | 见 3.3 |
| `max_num_batched_tokens` | 推导/用户 | `_get_max_num_batched_tokens` | C++、`build_request_outputs` | 见 3.3 |
| `model_cfg` | HF `config.json` | `_load_model_cfg` | 全仓库（`gpt` / `vl_aligner`） | `AttrDict`，**不可 pickle** |
| `architecture` | 从 `model_cfg` 取 | `_load_model_cfg` | `_get_model_architecture` | 已在 HF 解析期校验过 |
| `use_compressed_tokenizer` / `engram_tokenizer` | 默认值 | `create_engine_configs` 覆盖 | `add_request` | Engram 模型专用 |
| `engine_type` | 用户 | `__init__` | `LLMEngine`、C++ | 见 2.4 表下注 |

`ModelConfig` 有一个不寻常的动作：它把自己的一部分字段**写回 HF 配置对象**。

```python
# deepinfer/config.py:89-103
    def _load_model_cfg_and_validate(self) -> AttrDict:
        cfg = load_model_config(self.model)
        max_nextn = get_max_nextn(cfg.gpt)
        nextn = envs.DEEPINFER_USE_NEXTN_DECODE
        if not 0 <= nextn <= max_nextn:
            raise ValueError(f"DEEPINFER_USE_NEXTN_DECODE={nextn} outside the model's supported range [0, {max_nextn}] ({self.model})")
        return cfg

    def _load_model_cfg(self) -> None:
        self.model_cfg = self._load_model_cfg_and_validate()
        self.architecture = self.model_cfg.architecture

        for attr in self._GPT_RUNTIME_ATTRS:
            setattr(self.model_cfg.gpt, attr, getattr(self, attr))
        validate_candidate_block_capacity(self.model_cfg.gpt, self.max_model_len)
```

这段代码解决两个问题。第一，把"环境变量里的投机宽度"和"checkpoint 支持的宽度"对齐：
`get_max_nextn` 读的是 HF 的 `dspark_block_size`（`deepinfer/model_config_loader.py:8-16`），
所以 `DEEPINFER_USE_NEXTN_DECODE=5` 在一个只支持 3 的 checkpoint 上会在**构造期**报错，
而不是等到第一次 decode 才崩。第二，`_GPT_RUNTIME_ATTRS`（`config.py:82-87`：`max_num_seqs`、
`max_num_batched_tokens`、`runtime_max_model_len`、`engine_type`）被塞进 `model_cfg.gpt`，
只拿到 `gpt` 的代码（`ModelMetadata`、kernel 选择）也能看到这些运行时参数。

### 2.2 CacheConfig

| 字段 | 来源 | 谁写 | 谁读 |
|---|---|---|---|
| `block_size` | `ModelMetadata.resolved_tokens_per_block` | `create_engine_configs` | `Scheduler`、`CacheEngine`、`Sequence` |
| `gpu_memory_utilization` | 用户，缺省 0.90 | 用户 | `profile_num_available_blocks` |
| `lookahead_tokens` | 用户，缺省 0 | 用户 | `Scheduler._schedule_prefill`（前视要求） |
| `num_gpu_blocks` | profile 后回填 | `worker/base.py:289` | `BlockManager` |
| `num_state_seqs` / `bytes_of_state_per_seqs` / `bytes_per_block` | init cache 后回填 | `worker/cache_engine.py:898-899` | `BlockManager`（state 池）、日志 |

`__init__`（`config.py:142-153`）把后四个字段显式初始化成 `None`，并在注释里写明回填时机：
`num_gpu_blocks` 在 profile 之后、其余三个在 init cache 之后。这就是"配置对象在引擎构造
期间会被写"的唯一场景。

`_verify_args`（`config.py:155-157`）只有一条：`gpu_memory_utilization > 1.0` 时报错。
它只管"不能大于 1"；小到连权重都装不下不在这里拦——那是 `profile_num_available_blocks`
的事，最终表现为 `num_gpu_blocks <= 0` 时的 `ValueError`（`llm_engine.py:464-467`）。

`block_size` 值得单独说一句：它不是用户参数，而是 `ModelMetadata` 的一个硬编码属性。

```python
# deepinfer/model_executor/model_metadata_utils.py:132-134
    @property
    def resolved_tokens_per_block(self) -> int:
        return 128
```

`kvcache_align_to`（`:136-139`）同样返回 128，注释说明理由是 MXFP8 / sparse FP4 cache
需要 128 字节块对齐。

`create_engine_configs` 先构造 `ModelMetadata`，把 `resolved_tokens_per_block` 传给
`CacheConfig`，然后断言用户如果显式传了 `tokens_per_block` 就必须等于它
（`deepinfer/engine/arg_utils.py:83-86`）。所以这个版本里块大小恒为 128 token，
用户传 `tokens_per_block=16` 会直接 `AssertionError`。

### 2.3 ParallelConfig

| 字段 | 来源 | 说明 |
|---|---|---|
| `data_parallel_size` | 用户，0 表示推导 | 0 时取 `max(1, expert_parallel_size // context_parallel_size)` |
| `context_parallel_size` | 用户，缺省 1 | 同时是 `model_parallel_size` |
| `expert_parallel_size` | 用户，缺省 1 | MoE 专家并行度 |
| `engram_parallel_size` | 用户，0 表示推导 | 0 时取 `model_parallel_size * data_parallel_size` |
| `engine_rank` / `engine_group_rank` | 用户 | `data_parallel_rank = engine_rank % data_parallel_size` |
| `world_size` | 推导 | `max(model_parallel_size * dp, engram_parallel_size)` |

```python
# deepinfer/config.py:171-192
        if data_parallel_size == 0:
            data_parallel_size = max(1, expert_parallel_size // context_parallel_size)
        self.data_parallel_size = data_parallel_size
        self.context_parallel_size = context_parallel_size
        self.expert_parallel_size = expert_parallel_size
        self.engine_rank = engine_rank
        self.data_parallel_rank = engine_rank % data_parallel_size
        self.engine_group_rank = engine_group_rank
        self.engine_type = engine_type

        self.model_parallel_size = self.context_parallel_size
        self.engram_parallel_size = engram_parallel_size or (self.model_parallel_size * data_parallel_size)
        self.world_size = max(self.model_parallel_size * data_parallel_size, self.engram_parallel_size)
        self._verify_args()

    def _verify_args(self) -> None:
        assert self.expert_parallel_size > 0
        assert (self.model_parallel_size * self.data_parallel_size) % self.expert_parallel_size == 0
        assert self.engram_parallel_size > 0
        assert self.world_size % (self.model_parallel_size * self.data_parallel_size) == 0
        assert self.world_size % self.engram_parallel_size == 0
        assert 0 <= self.engine_rank < self.world_size // self.model_parallel_size
```

这里没有 TP 这个字段：`model_parallel_size` 就等于 `context_parallel_size`，attention 的
张量切分和上下文切分在本框架里是同一个进程组（第 14 章）。全部断言都是 `assert` 而不是
`raise ValueError`，含义是"这是调用方算错了 rank/尺寸，属于编程错误"，同时意味着
`python -O` 会关掉它们——不要把并行合法性交给运行时去保证。

### 2.4 SchedulerConfig

| 字段 | 来源 | 谁读 | 说明 |
|---|---|---|---|
| `max_num_batched_tokens` | 推导/用户，见 3.3 | C++ `Scheduler`、`build_request_outputs` | 一步之内所有序列的 q token 预算 |
| `max_num_seqs` | 用户，缺省 256 | C++ `Scheduler` | 同时在跑（含 prefill 完成的）序列上限 |
| `max_model_len` | `ModelConfig.max_model_len` | C++ `Scheduler` | 用于 `_check_stop` 的长度判定 |
| `runtime_max_model_len` | 推导 | C++ `Scheduler` | position 上界断言 |
| `stop_preempted_request` | 用户，缺省 `True` | C++ `_preempt` | 见 3.2 |
| `chunked_prefill` | 用户，缺省 `False` | C++ `_schedule_prefill` | 见 3.2 |
| `prefill_attempt_interval` | 环境变量，缺省 70 | C++ `_schedule` | NORMAL 引擎的 ALL 投票点间隔 |
| `prefill_any_attempt_interval` | 环境变量，缺省 100 | C++ `_schedule` | ANY 保底投票点间隔 |
| `mtp_dp_sync_algorithm` | 环境变量，缺省 `auto` | C++ `_mtp_varlen` | 只允许 `auto/simple/complex/disable` |
| `engine_type` / `driver_gpu_id` | **构造后由引擎写入** | C++ `Scheduler` | 见下 |

最后一行是本章唯一"构造完之后还会被写"的例子，写入点在引擎里：

```python
# deepinfer/engine/llm_engine.py:252-254
        # Create the scheduler.
        scheduler_config.engine_type = engine_type.value
        scheduler_config.driver_gpu_id = self.driver_gpu_id
```

`engine_type` 在 `SchedulerConfig.__init__` 里并不存在，`LLMEngine` 才补上。C++ 构造函数
无条件读它（`scheduler.hpp:102`），所以任何绕过 `LLMEngine` 直接构造 `Scheduler` 的代码
都会因为缺属性而在 pybind 层报 `AttributeError`。

## 三、主流程逐步拆解

### 3.1 四个 config 的成型顺序

`EngineArgs.create_engine_configs` 的顺序是有依赖的，不能重排：**`ModelConfig`**
（`arg_utils.py:65-79`，它的 `max_model_len` 是后面两个的输入）→ **`ModelMetadata`**
（`:81-84`，从 `model_cfg.gpt` 推出 `resolved_tokens_per_block`，并在 `engram_enabled` 时
改写 `model_config` 的两个 tokenizer 字段）→ **`CacheConfig`**（`:93-97`，吃上一步的块
大小）→ **`ParallelConfig`**（`:98-106`，只吃 `EngineArgs`）→ **`SchedulerConfig`**
（`:107-114`，吃 `ModelConfig.max_model_len`，并显式把
`envs.DEEPINFER_MTP_DP_SYNC_ALGORITHM` 传进去）。

```python
# deepinfer/engine/arg_utils.py:107-114
        scheduler_config = SchedulerConfig(
            self.max_num_batched_tokens,
            self.max_num_seqs,
            model_config.max_model_len,
            self.stop_preempted_request,
            self.chunked_prefill,
            mtp_dp_sync_algorithm=environ.envs.DEEPINFER_MTP_DP_SYNC_ALGORITHM,
        )
```

注意 `max_model_len` 用的是 `model_config.max_model_len`（缺省已被填成 4096 的那个），
不是 `self.max_model_len`（可能是 `None`）。这是四个 config 之间**唯一**的值传递，
也是为什么 `ModelConfig` 必须最先构造。

### 3.2 两条硬约束

`SchedulerConfig._verify_args` 一共四条检查，前两条是硬约束：

```python
# deepinfer/config.py:222-232
    def _verify_args(self) -> None:
        # 恢复抢占重算前，需解决多个未完成 prefill chunk 超过 90% KV 水位后无法续跑的问题。
        assert self.stop_preempted_request, "Preemption recompute is disabled; stop_preempted_request must be True"
        if (not self.chunked_prefill) and self.max_num_batched_tokens < self.max_model_len:
            raise ValueError(
                f"max_num_batched_tokens ({self.max_num_batched_tokens}) is smaller than max_model_len ({self.max_model_len}). This effectively limits the maximum sequence length to max_num_batched_tokens and makes DeepInfer reject longer sequences. Please increase max_num_batched_tokens or decrease max_model_len."
            )
        if self.prefill_attempt_interval < 1:
            raise ValueError(f"prefill_attempt_interval ({self.prefill_attempt_interval}) should be >= 1")
        if self.prefill_any_attempt_interval < 1:
            raise ValueError(f"prefill_any_attempt_interval ({self.prefill_any_attempt_interval}) should be >= 1")
```

**约束一：`stop_preempted_request` 必须为 True。** 这个字段控制 KV 不够时被抢占的请求怎么
处理。C++ 侧的分支在 `csrc/engine/scheduler.hpp:812-836`：`stop_preempted_request` 为真时
把序列置成 `FINISHED_PREEMPTED` 并归还块；为假时走"抢占后重算"——`reset_for_recompute()`
把序列退回 `WAITING` 重新 prefill。重算路径被禁用的原因写在断言上面的注释里：多个未完成的
prefill chunk 一旦把 KV 水位推过 90%，重算队列可能再也排不上，形成活锁。所以这个版本
**只提供"抢占即终止"这一种语义**，字段留着是为了保持与上游 vLLM 的参数兼容。

同一个约束在 C++ 构造函数里还有一条针对 COMPLETION 引擎的加固（`csrc/engine/scheduler.hpp:104-106`）：
`TORCH_CHECK(engine_type != EngineType::COMPLETION || stop_preempted_request, ...)`。
它在当前版本不会触发（Python 侧已断言为真），是给"以后放开 Python 断言"留的护栏，也说明
了为什么 COMPLETION 引擎（PD 分离里的 decode 侧）没有重算能力：它根本没有 prefill 通道。

**约束二：非 chunked 时 `max_num_batched_tokens >= max_model_len`。** 这条约束是从
C++ 的 `prompt_limit` 反推出来的：

```python
# csrc/engine/scheduler.hpp:123
        prompt_limit = chunked_prefill ? max_model_len : std::min(max_model_len, max_num_batched_tokens);
```

`prompt_limit` 是**一条 prompt 能被调度的最大长度**，超出它的 prompt 在
`_schedule_prefill` 里会被直接置成 `FINISHED_IGNORED`（`scheduler.hpp:423-431`，
finish_reason 为 `prompt_length_exceeded`）。不开 chunked prefill 时一个 prompt 必须在一
步之内算完，于是"能调度的 prompt 长度"被 `max_num_batched_tokens` 卡住了；如果它小于
`max_model_len`，用户声明的长度上限就是虚的——所以配置期直接拒绝，而不是运行期静默截断。

### 3.3 两个推导函数

**`_get_max_num_batched_tokens`**（`deepinfer/config.py:235-244`，`ModelConfig` 与
`SchedulerConfig` 各调一次；`max_model_len` 本身不重算，它是原样传进 `SchedulerConfig`
的（`arg_utils.py:110`），重算的只有 token 预算）：

```python
# deepinfer/config.py:235-244
def _get_max_num_batched_tokens(
    max_model_len: int,
    max_num_batched_tokens: int | None,
    max_num_seqs: int,
) -> int:
    max_num_decoding_tokens = max_num_seqs * (1 + envs.DEEPINFER_USE_NEXTN_DECODE)
    if max_num_batched_tokens is not None:
        assert max_num_batched_tokens >= max_num_decoding_tokens
        return max_num_batched_tokens
    return max(max_model_len, 4096, max_num_decoding_tokens)
```

拆开看三件事：

1. **decode 的硬下限**：一步 decode 每个序列要提交 `1 + nextn` 个 q（主 token 加草稿位），
   `max_num_seqs` 个序列同时在跑，所以预算至少是 `max_num_seqs * (1 + nextn)`；用户显式
   传了更小的值会 `assert` 失败。
2. **未指定时**取 `max(max_model_len, 4096, 底线)`：`max_model_len` 保证"最长 prompt 一步
   算完"（3.2 的约束二自动成立），4096 是短模型的吞吐兜底。所以
   `LLM(max_model_len=4096)` 不传预算时得到 `max(4096, 4096, 256*6) = 4096`。
3. **用户指定时原样返回**，只断言。

注意 `nextn` 来自环境变量 `DEEPINFER_USE_NEXTN_DECODE`（缺省 5），所以**同一个模型在不同
环境变量下会算出不同的 token 预算**，即使 `EngineArgs` 完全一样。这是本章最容易被忽略的
一处环境变量耦合。

**`_get_runtime_max_model_len`**（`deepinfer/config.py:11-16`）：

```python
# deepinfer/config.py:11-16
def _get_runtime_max_model_len(max_model_len: int) -> int:
    """Return the exclusive upper bound of every runtime position."""
    nextn = envs.DEEPINFER_USE_NEXTN_DECODE
    scheduler_overhead = nextn + (nextn + 1 if envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING else 0)
    draft_overhead = nextn
    return max_model_len + scheduler_overhead + draft_overhead
```

![图 5-2 runtime_max_model_len 的三段加数](img/fig-2-runtime-len.svg)

图 5-2 把三项摊开。为什么需要它：`max_model_len` 是"一条序列能有多长"，而
`runtime_max_model_len` 是"任何按 position 索引的张量（RoPE cache、position 数组）要准备
多少行"。两者差在三处可能**越过**序列长度的地方：`draft_overhead = nextn`（草稿 token 的
position 在最后一个已生成 token 之后）、`scheduler_overhead = nextn`（投机解码一步提交
`1 + nextn` 个 q，最后一个 position 比"一个 token"的情形多 `nextn`）、以及 ZOS 打开时再加
`nextn + 1`（异步调度允许上一步的在途 token 与本步的 q 同时存在于 position 空间里，第 10 章）。

所以 ZOS 开关会改变这个值：`nextn=5`、`max_model_len=32768` 时，ZOS 打开是
`32768 + (5+6) + 5 = 32784`，关闭是 `32768 + 5 + 5 = 32778`。这个值不是装饰——C++
调度器每一步都拿它做断言，越界就抛异常：

```python
# csrc/engine/scheduler.hpp:750-757
            // 本步 position 的开区间上界：prefill 止于 seqlen_k；decode 的 seqlen_q 在 GPU 上至多补到 max_seqlen_q（同
            // zos.cpp 的 max_k），DFlash draft 再往后 nextn。RoPE cache 等按 position 索引的 buffer 都只有
            // runtime_max_model_len 行。
            int position_end = scheduler_outputs.prompt_run ? seqlen_k : seqlen_k - seqlen_q + max_seqlen_q + nextn;
            TORCH_CHECK(position_end <= runtime_max_model_len,
                std::format("position_end={} exceeds runtime_max_model_len={}: request_id={} branch={} len={} num_tokens={} inflight={} "
                            "seqlen_q={} prompt_run={}",
```

同一章要记住的第三个约束在引擎里，不在 config 里：`_init_cache` 会检查
`model_config.runtime_max_model_len <= block_size * num_gpu_blocks * 0.8`
（`llm_engine.py:468-474`）。也就是说配置算出来的 position 上界还必须能被 KV cache 装下，
否则引擎起不来——这是"配置合法但硬件不够"的唯一入口。

### 3.4 environ.py：不是 os.getenv，是描述符

`deepinfer/environ.py` 用一个**非数据描述符**统一管理环境变量：

```python
# deepinfer/environ.py:47-64
    def __set_name__(self, owner: type[envs], name: str) -> None:
        self.name = name
        _descriptors[name] = self

    def __get__(self, instance: envs | None, owner: type[envs]) -> T:
        with self.lock:
            cached = owner.__dict__.get(self.name, self)
            if cached is not self:
                return cached
            try:
                value = self.init(os.getenv(self.name))
            except Exception as e:  # noqa: BLE001
                try:
                    raise type(e)(f"{self.name}: {e}") from e
                except TypeError:
                    raise e from None
            setattr(owner, self.name, value)
            return value
```

三个设计点：**首次访问才求值**（`envs.DEEPINFER_USE_NEXTN_DECODE` 这类类属性访问走的正是
`__get__`，在此之前 `os.getenv` 从未被调用）；**把结果写回类属性**（
`setattr(owner, self.name, value)` 之后 `envs.__dict__` 里就有了同名值，因为描述符是
**非数据**的（没有 `__set__`），后续访问直接命中类字典、不再进 `__get__`，锁只保护第一次
求值）；**错误信息带变量名**（`raise type(e)(f"{self.name}: {e}")` 让 `int("abc")` 的
`ValueError` 变成 `DEEPINFER_XXX: invalid literal for int()...`）。

代价就是"读一次就冻结"。要改必须显式清缓存：`rearm(name)`（`environ.py:238-240`）
把 `envs` 类字典里那个缓存值换回描述符对象，`rearm_all()` 对全部变量做同样的事。
`EngineArgs.__post_init__` 是仓库里最标准的用法：

```python
# deepinfer/engine/arg_utils.py:48-60
    def __post_init__(self) -> None:
        if self.tokenizer is None:
            self.tokenizer = self.model
        os.environ.setdefault(
            "DEEPINFER_ZERO_OVERHEAD_SCHEDULING",
            "1" if self.engine_type.default_zero_overhead_scheduling else "0",
        )
        environ.rearm("DEEPINFER_ZERO_OVERHEAD_SCHEDULING")
        os.environ.setdefault(
            "DEEPINFER_USE_MULTIMODAL_POOL",
            "1" if self.engine_type != EngineType.COMPLETION else "0",
        )
        environ.rearm("DEEPINFER_USE_MULTIMODAL_POOL")
```

`setdefault` 保证"用户显式设置的值优先"，`rearm` 保证"如果这个变量在更早的代码里已经被
读过，现在要重新读"。注意 `rearm` 救不回"值已经被算进某个 config 字段"的情形——所以这两个
变量必须在**任何** config 构造之前处理，`__post_init__` 正是这个时机。

### 3.5 十一个关键开关

下表按"改了会影响什么"排序，坐标都在 `deepinfer/environ.py`。约定：`bool()` 缺省 False，
`int()` 缺省 0，`str()` 缺省 `""`。

| 变量 | 缺省 | 语义（一句话） | 坐标 |
|---|---|---|---|
| `DEEPINFER_USE_NEXTN_DECODE` | 5 | 投机宽度 `nextn`；0 表示关闭投机。它同时进 token 预算与 position 上界，必须 ≤ checkpoint 的 `dspark_block_size` | `:130` |
| `DEEPINFER_ENABLE_MTP_VARLEN` | False | 打开 MTP 变长草稿（DSpark）；只在 `nextn > 0` 时有意义 | `:132` |
| `DEEPINFER_MTP_DP_SYNC_ALGORITHM` | `"auto"` | 多 DP rank 之间的 MTP 预算同步算法：`auto`/`disable` 各 rank 自行决定，`simple` 取上中位数，`complex` 还额外归约收益与耗时；所有 rank 必须一致 | `:133` |
| `DEEPINFER_MAX_BACKTRACKING_TOKENS` | 0 | 业务允许的回滚 token 上限；`get_runtime_backtracking_tokens` 会把它抬到 `3*max_nextn+1` | `:138` |
| `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` | `"off"` | YoCo consumer prefill 截断：`mask` 收窄 SWA 可见域、`compact` 真正删 query | `:207` |
| `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` | 0 | 截断时保留的末尾 query 数，必须 ≥ `window_size + MAX_BACKTRACKING_TOKENS` | `:210` |
| `DEEPINFER_BATCH_INVARIANT` | False | 固定归约顺序，使同一请求在不同 batch 组合下 logits 一致（第 8 章） | `:216` |
| `DEEPINFER_ZERO_OVERHEAD_SCHEDULING` | False | 异步调度（ZOS）：CPU 组下一步与 GPU 执行重叠；`EngineArgs` 按引擎类型 setdefault（NORMAL/COMPLETION 默认开） | `:199` |
| `DEEPINFER_LOGGING_INTERVAL_STEP` | 100 | 统计日志的打印间隔（步）| `:202` |
| `DEEPINFER_KV_BLOCK_ALLOCATOR` | `"freelist"` | KV 块分配器：`freelist` 或 `buddy`；state 槽永远用 freelist | `:178` |
| `DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K` / `PREFILL_ATTEMPT_INTERVAL` | 2 Mi / 70 | 前者是一步 prefill 内 `sum(seqlen_k)` 的上限（防止超长 prompt 组合把注意力算爆，`:126`）；后者是 NORMAL 引擎的 ALL 投票间隔（`:194`） | `:126`、`:194` |

前四条（MTP 相关）里只有 `USE_NEXTN_DECODE` 会改变 3.3 的推导结果，其余影响调度与回滚预算。
`PREFILL_MAX_SUM_SEQLEN_K` 在本章只点名：它在 `_create_scheduler` 里被夹了一层
`or DEFAULT_PREFILL_MAX_SUM_SEQLEN_K`（`llm_engine.py:318`），因为 `EnvVar.int()` 的缺省是
0，而 0 是一个非法预算（C++ 构造函数会断言 `prefill_max_sum_seqlen_k >= prompt_limit`）。

### 3.6 model_config_loader：从 HF 配置到 ModelConfig

`load_model_config` 只有 15 行，但它是"DeepInfer 只支持一种模型"这一事实的落点：

```python
# deepinfer/model_config_loader.py:43-58
def load_model_config(model: str) -> AttrDict:
    """加载 V4.1 的 model_cfg（AttrDict）。

    `model` 必须指向 HF 目录；配置与权重来自同一目录。

    返回的 model_cfg 至少包含：
    - model_cfg.architecture：HF architectures 中声明且通过注册表校验的架构名
    - model_cfg.gpt：模型结构（num_attention_heads / hidden_size / vocab_size / kv_lora_rank ...）
    - model_cfg.vl_aligner：必需的 HF 视觉/投影结构
    """
    # HF 配置解析只处理数据，不导入模型实现。
    from deepinfer.hugging_face import load_hf_model_config

    model_cfg = load_hf_model_config(Path(model) / "config.json")
    assert "vl_aligner" in model_cfg, "Only multimodal HF models with vl_aligner are supported"
    return model_cfg
```

真正的解析在 `deepinfer/hugging_face/config.py:241-339`，四道硬校验：`architectures` 必须是
恰好一个已注册的架构名（`:245-251`）、`model_type` 必须是 `deepseek_v41`（`:252-253`）、
`quantization_config` 的五个字段必须精确匹配（`fp8`/`fp4`/`dynamic`/`[32,32]`/`ue8m0`，
`:257-266`）、解析结果必须带 `vl_aligner`。然后把 `text_config` 摊成 `gpt`：
`num_hidden_layers`、`hidden_size`、`kv_lora_rank = head_dim - qk_rope_head_dim`（`:293`）、
`window_size=(sliding_window, 0)`、`moe`、`dflash_cfg`、`engram`、`attn_module_list` 等。
其中与本章直接相关的是 `dflash_cfg.dspark_block_size`（`_build_dflash_cfg`，`:181-196`）
——它就是 `get_max_nextn` 返回的那个上界。

```python
# deepinfer/model_config_loader.py:8-16
def get_max_nextn(gpt: AttrDict) -> int:
    """Maximum speculative width supported by this checkpoint."""
    dflash_cfg = gpt.get("dflash_cfg")
    if dflash_cfg is None:
        return 0
    block_size = dflash_cfg.get("dspark_block_size")
    if type(block_size) is not int or block_size <= 0:
        raise ValueError(f"dflash_cfg.dspark_block_size must be a positive integer, got {block_size!r}")
    return block_size
```

所以"HF 配置里的一个整数"决定了"`DEEPINFER_USE_NEXTN_DECODE` 的合法上界"，也间接决定了
`max_num_batched_tokens` 与 `runtime_max_model_len`。这条链是本章最值得记住的一条：
**环境变量 → 推导函数 → C++ 断言**，起点却在一个 JSON 文件里。

### 3.7 platform.py：NVIDIA / Ascend 的分叉点

平台选择是一个**被缓存的函数**，用一个 `@functools.cache` 加两行分支：

```python
# deepinfer/platform.py:278-283
@functools.cache
def get_platform() -> Platform:
    from deep_cluster.hardware import accelerator_kind

    platform_class = PlatformNPU if accelerator_kind() == "ascend" else PlatformGPU
    return platform_class()
```

判定顺序写在 `deep_cluster/hardware/device.py:17-23`：先看 `/dev/davinci_manager` 在不在
（Ascend），再看 NVIDIA 设备节点，都没有就返回 `"cpu"`——注意 `"cpu"` 会落到
`PlatformGPU`，也就是说**纯 CPU 机器不会得到第三个实现，而是拿 GPU 实现继续跑**，
真正的失败会推迟到 `import torch` 之后的 CUDA 调用。

两个实现的差别集中在三处，都在 `platform.py` 里：

| 能力 | `PlatformGPU`（`:59-85`） | `PlatformNPU`（`:88-169`） |
|---|---|---|
| TileLang 后端目录 | `tilelang_ops_backend = "cuda"` | `"asc"` |
| 集合通信 | `nccl`，`ProcessGroupNCCL.Options`，`max_ctas = DEEPINFER_NCCL_NUM_SMS` | `hccl`，`ProcessGroupHCCL.Options` |
| host 内存 pin | `cudaHostRegister` | `aclrtHostRegisterV2` + `ACL_HOST_REG_PINNED`，失败逐次告警 |

`PlatformNPU.__init__`（`platform.py:93-104`）里有两条副作用值得记：只设了
`ASCEND_RT_VISIBLE_DEVICES` 时会被复制成 `CUDA_VISIBLE_DEVICES` 并告警；两个变量都设了
但不相等则直接 `RuntimeError`。原因是 `torch_npu.contrib.transfer_to_npu` 之后大量代码
仍然读 `torch.cuda.*`，两套变量必须指向同一组设备。这也解释了 `deepinfer/__init__.py:57-68`
为什么把 `PLATFORM` 做成模块级 `__getattr__` 的惰性属性——NPU 初始化会 patch `torch.cuda`
并启动 ACL runtime，必须等可见设备变量设好之后才能发生；模块级 `PLATFORM` 第一次被访问时
才 `from deepinfer.platform import get_platform`。

`LLMEngine.__init__` 读 `os.environ["CUDA_VISIBLE_DEVICES"]` 定 `driver_gpu_id`
（`llm_engine.py:189-190`）时，平台可能还没初始化——顺序由调用方（`examples/_config.py`
的 `setup_cuda_visible_devices`）保证：先设 device 环境变量，再 import torch，最后才
构造 `LLM`。

同一个 tag 逻辑（`deepinfer/__init__.py:13-36`）还决定了 C++ 扩展从哪个目录加载：
`_so_platform_tag()` 先读 `DEEPINFER_ACCELERATOR`（缺省 `"nvidia"`），为空时才去探测
`accelerator_kind()`，非法值兜底成 `nvidia`，最终拼成 `<accelerator>-<uname -m>`
（如 `nvidia-x86_64`），只在 `deepinfer/_so/<tag>/` 存在时才挂到 `__path__` 上。
两条判据是独立的：Ascend 机器忘了设 `DEEPINFER_ACCELERATOR=ascend` 也能靠设备节点探测
对；没有设备的容器里则固定按 nvidia 找 so，找不到就等到 `import deepinfer._C` 时才报错。

### 3.8 一个参数的完整旅程

![图 5-3 max_num_batched_tokens 的旅程](img/fig-3-token-budget.svg)

图 5-3 是这一节的动画版（6 个 actor：调用脚本、`LLM`、`EngineArgs`、config 构造函数、
`LLMEngine`、C++ `Scheduler`）。文字版按调用点列出，每步都可复核：

1. **调用方**（`examples/offline_inference.py:49-51`）：`max_num_batched_tokens=32768`、
   `max_model_len=32768`、`max_num_seqs=4`。
2. **`LLM.__init__`**（`deepinfer/entrypoints/llm.py:70-84`）→ **`EngineArgs.__post_init__`**
   （`arg_utils.py:48-60`）：kwargs 原样进 `EngineArgs`，后者只补三个字段默认值并用
   `setdefault` + `rearm` 处理两个环境变量，此时还没碰 token 预算。
3. **`create_engine_configs`**（`arg_utils.py:62-114`）：先 `ModelConfig(...)`，它的
   `__init__` 里调 `_get_max_num_batched_tokens`（用户给了 32768 ≥ 4*6=24，原样返回 32768）；
   再 `SchedulerConfig(...)`，**同一个函数再算一次**，结果相同。
4. **`SchedulerConfig._verify_args`**（`config.py:222-232`）：`chunked_prefill=True`（`examples/_config.py:120`
   的公共默认值），所以约束二不检查；`stop_preempted_request=True`（`llm.py:68` 的默认值）。
5. **`LLMEngine.__init__` → `_init_cache`**：token 预算这一段还没被用到，但
   `runtime_max_model_len` 要在这里和 KV 容量对账（`llm_engine.py:468-474`）。
6. **`_create_scheduler`**（`llm_engine.py:308-328`）：把 `self.scheduler_config` 作为第 6 个
   位置参数传给 `Scheduler(...)`；同一次调用还传了 `block_size`、两个 `BlockManager`、
   `yoco_truncate_len`、`lookahead_tokens`、`prefill_max_sum_seqlen_k`、`FlopsEstimator`、
   CP 组大小、词表大小。
7. **C++ 构造函数**（`csrc/engine/scheduler.hpp:96-127`）：`attr("max_num_batched_tokens").cast<int>()`
   落到成员变量，紧接着算出 `prompt_limit`，并断言 `max_num_batched_tokens >= block_size`。
8. **每步调度**（`scheduler.hpp:515-552`）：这个数字变成"这一步还能塞多少 q token"的剩余
   额度，`(max_num_batched_tokens - num_batched_tokens)` 被反复用来切 chunk。

第 8 步里最直观的一段：

```python
# csrc/engine/scheduler.hpp:512-520
            // 满足下面的条件才会对 prompt 做截断 (截断到基础长度)：
            // 加上当前这个 prompt 后会超过基础长度
            /// @note 算剩余token时要考虑到cp的pad
            if (seq_workload > (max_num_batched_tokens - num_batched_tokens) / cp_align * cp_align) {
                new_workload = std::min(seq_workload, (max_num_batched_tokens - num_batched_tokens) / cp_align * cp_align);
                seqlen_q = new_workload;
                TORCH_CHECK(
                    seqlen_q < seq_workload, "_schedule: is_chunked must be true:, seqlen_q:", seqlen_q, " seq_workload: ", seq_workload);
            }
```

`cp_align` 是 context parallel 的对齐粒度（`cp_size > 1` 时是 `cp_size * 2`，否则 1），
所以剩余额度要先向下取整到 `cp_align` 的倍数再切——这是"预算"这个词在 DeepInfer 里的
确切含义：**不是一步最多算多少 token，而是一步最多提交多少 q token，且按 CP 对齐**。

## 四、实现细节与设计取舍

**为什么 `max_model_len` 要再派生出 `runtime_max_model_len`。** 如果直接把 `max_model_len`
当成 position 上界，投机解码和 ZOS 都会越界：草稿 token 的 position 在序列末尾之后，
在途 token 与本步 q 可能同时存在。派生一个更大的数，让"按 position 索引的 buffer"按它分配、
"序列能有多长"仍按 `max_model_len` 管，两件事解耦。代价是 RoPE cache 等 buffer 的显存
跟着变（`nextn=5` 时多 16 行，可忽略），以及**读代码时必须区分两个名字**。

**为什么 token 预算要算两遍。** `ModelConfig` 里那份是为了让 `model_cfg.gpt` 携带运行时
参数（`ModelMetadata` 与 kernel 选择会读 `gpt`）；`SchedulerConfig` 里那份才是 C++ 用的。
两处调同一个函数、传同样的参数，保证一致；代价是未来若只改一处的入参，两份值会悄悄分叉。

**为什么 `block_size` 不给用户调。** 128 同时被三处依赖：KV cache 的 128 字节对齐
（`kvcache_align_to`）、MXFP8/FP4 的 scale 粒度、以及 C++ 里 `max_num_batched_tokens >= block_size`
的断言。开放成参数等于要求用户理解这三处耦合；不如硬编码 + 断言（`arg_utils.py:85-86`）。

**为什么 `ModelConfig` 要实现 pickle 协议。** `model_cfg` 这个 `AttrDict` 不可 pickle，
而 `ModelConfig` 要送进 worker 子进程。`__getstate__`（`config.py:105-114`）把
`model_cfg` 摘掉、只留 `_GPT_RUNTIME_ATTRS` 四个标量；`__setstate__`（`:116-123`）重新
`load_model_config` 再回填。代价是每个 worker 重读一遍 `config.json`（毫秒级），收益是
子进程的 `gpt` 与父进程同源同值，且 `nextn` 校验在子进程里又跑一次——父子进程环境变量
不一致会在这里暴露，而不是在推理时崩。

**为什么环境变量用描述符而不是模块常量。** 模块常量在 import 时求值，而 DeepInfer 的
import 顺序很讲究（`deepinfer/__init__.py` 顶部注释明确禁止 import torch），很多环境变量
必须在 import 之后、构造 `LLM` 之前设置。描述符把求值推迟到第一次访问，同时保留"只读一次"
的快照语义，避免同一次运行里读到两个不同的值。

## 五、边界、并发与错误路径

**配置错误分三层暴露，报错位置不同**：

| 层 | 触发条件 | 表现 |
|---|---|---|
| Python `assert` | `ParallelConfig` 的并行整除、`stop_preempted_request`、用户 token 预算 < 底线 | `AssertionError`（`-O` 下失效） |
| Python `raise ValueError` | `gpu_memory_utilization > 1`、非 chunked 预算不足、`nextn` 超出 checkpoint 范围、`load_format` 非 `auto/dummy` | 构造期 `ValueError`，信息里带两个数字 |
| C++ `TORCH_CHECK` | `max_num_batched_tokens < block_size`、`prefill_max_sum_seqlen_k < prompt_limit`、COMPLETION + 非 stop | pybind 抛 `RuntimeError`，消息是 C++ 的 |

**profile 之后才可能失败的情况**：`gpu_memory_utilization` 合法（比如 0.3）但装不下 KV，
`_init_cache` 报 `No available memory for the cache blocks`；或者装得下块但装不下
`runtime_max_model_len`，报 "runtime max seq len is larger than ... KV cache"。两者都发生在
worker 已经开始跑之后，`LLMEngine.__init__` 抛异常、进程退出——所以离线脚本一定要
`try/finally: llm.close()`，否则子进程只能靠 daemon 标志回收。

**多进程下的配置一致性**：四个 config 里只有 `ModelConfig` 有显式 pickle 协议，其余走默认。
`_init_workers`（`llm_engine.py:233`）先把 `scheduler_config` 塞进每个 CP 子进程的 args
元组（`:397-415`）spawn 出去，之后才在 `:253-254` 写 `scheduler_config.engine_type` /
`driver_gpu_id`。所以 CP 子进程拿到的是**没有这两个字段的快照**——它们不构造 `Scheduler`，
因此不会踩到；driver worker 则是本进程 `Worker(...)`（`:425-436`）直接用同一个对象，
写入对它立即可见。结论：跨进程 config 是快照，同进程 config 是共享对象。

**环境变量的线程安全**：`EnvVar` 的锁保证首次求值只发生一次。真正危险的是**两个线程同时写
`os.environ` 再 `rearm`**，那时缓存值取决于时序——仓库只在初始化阶段单线程改环境变量。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `deepinfer/config.py` | 244 行 | 四个 config、两个推导函数、pickle 协议 |
| `deepinfer/environ.py` | 246 行 | `EnvVar` 描述符、62 个环境变量、`rearm` |
| `deepinfer/model_config_loader.py` | 58 行 | `get_max_nextn`、`load_model_config`、候选块容量校验 |
| `deepinfer/hugging_face/config.py` | 339 行 | HF `config.json` → `AttrDict`（`load_hf_model_config` 在 `:241`） |
| `deepinfer/platform.py` | 283 行 | `PlatformGPU` / `PlatformNPU` / `get_platform` |
| `deepinfer/__init__.py` | 68 行 | `_so_platform_tag`、惰性 `PLATFORM` |
| `deepinfer/engine/arg_utils.py` | 115 行 | `EngineArgs`、`create_engine_configs` |
| `deepinfer/engine/engine_type.py` | 17 行 | `EngineType` 与 ZOS 缺省策略 |
| `csrc/engine/scheduler.hpp` | 1,431 行 | 消费配置的 `Scheduler` 构造函数（`:84-144`） |

## 常见误读

**误读 1：`max_model_len` 和 `runtime_max_model_len` 是同一个东西。**
实际是后者 = 前者 + `3*nextn`（ZOS 时再多 `nextn+1`）。C++ 里的 position 断言用后者，
`_check_stop` 判长度用前者。把两者混起来读 `scheduler.hpp` 会以为断言写错了。

**误读 2：`max_num_batched_tokens` 是"一步最多算多少 token"。**
实际是"一步最多提交多少 q token，且按 `cp_align` 对齐"。KV 侧的 `seqlen_k` 可能远大于它
（一条 32k 的 prompt 续跑时 q 只有几百），`PREFILL_MAX_SUM_SEQLEN_K` 管的是 `sum(seqlen_k)`。

**误读 3：`chunked_prefill=False` 时 `max_num_batched_tokens` 可以随便设小。**
不能。约束二要求它 ≥ `max_model_len`，否则配置期直接 `ValueError`。原因在 `prompt_limit`：
不开 chunked 时一条 prompt 必须在一步内算完。

**误读 4：`stop_preempted_request=False` 可以省掉抢占时的重算。**
不是"省掉重算"，而是**这个版本根本不支持重算**：`assert` 强制为真，C++ 侧只保留
`FINISHED_PREEMPTED` 一条路径。字段存在的意义是参数兼容。

**误读 5：环境变量可以在构造 `LLM` 之后随便改。**
`EnvVar` 首次访问后就把值写进了 `envs` 的类字典，之后改 `os.environ` 不生效。必须
`environ.rearm(name)`；而如果那个值已经被算进某个 config 字段，`rearm` 也救不回来。

**误读 6：`block_size` 来自 `EngineArgs.tokens_per_block`。**
反过来：`EngineArgs.tokens_per_block` 是**校验用**的，真值来自
`ModelMetadata.resolved_tokens_per_block`（当前版本硬编码 128）。传 `-1` 表示"不校验"。

**误读 7：`create_engine_configs` 里四个 config 互相独立、可以任意重排。**
`SchedulerConfig` 依赖 `ModelConfig.max_model_len`，`CacheConfig` 依赖 `ModelMetadata`，
而 `ModelMetadata` 依赖 `ModelConfig.model_cfg`。顺序是 `ModelConfig → ModelMetadata →
CacheConfig → ParallelConfig → SchedulerConfig`。

## 自测

**1.** `ModelConfig(max_model_len=8192, max_num_seqs=8)`，环境变量 `DEEPINFER_USE_NEXTN_DECODE=3`、
`DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1`、不传 `max_num_batched_tokens`。求
`max_num_batched_tokens`、`runtime_max_model_len`，以及非 chunked 模式下配置是否合法。

<details>
<summary>答案</summary>

`max_num_decoding_tokens = 8 * (1 + 3) = 32`；未指定预算 → `max(8192, 4096, 32) = 8192`。
`runtime_max_model_len = 8192 + (3 + 4) + 3 = 8202`。
非 chunked 时约束二要求 `8192 >= 8192`，成立 → 合法。
</details>

**2.** 把上一题的 `max_num_batched_tokens` 显式设为 4096，其它不变。会发生什么？

<details>
<summary>答案</summary>

`_get_max_num_batched_tokens` 里 `assert 4096 >= 32` 通过，返回 4096；随后
`SchedulerConfig._verify_args` 的约束二（`chunked_prefill=False`）发现 `4096 < 8192`，
抛 `ValueError`，信息里同时给出两个数字。把 `chunked_prefill=True` 就能通过，
`prompt_limit` 变成 `max_model_len`（8192）。
</details>

**3.** 为什么 `_verify_args` 对 `stop_preempted_request` 用 `assert`，对 token 预算用
`raise ValueError`？

<details>
<summary>答案</summary>

前者是"当前版本不支持的功能开关"，属于内部不变量，用 `assert` 表达"不该发生"；后者是
用户输入违反约束，用 `ValueError` 并给出可操作的修复建议（改大预算或改小长度）。两者在
`python -O` 下的行为也不同，这是真实差异而非风格问题。
</details>

**4.** `DEEPINFER_USE_NEXTN_DECODE` 从 5 改成 0，`runtime_max_model_len` 差多少（ZOS 打开）？

<details>
<summary>答案</summary>

`nextn=5`：`scheduler_overhead = 5 + 6 = 11`，`draft_overhead = 5`，共 +16。
`nextn=0`：`0 + 1 = 1`（ZOS 的 `nextn+1` 仍在），`+0`，共 +1。差值 15。
注意 `nextn=0` 时 ZOS 的加数不消失，因为"在途一步"仍然存在。
</details>

**5.** 你在 `LLM(...)` 构造前忘了设 `DEEPINFER_BATCH_INVARIANT=1`，构造后又设了一次。
会生效吗？怎么补救？

<details>
<summary>答案</summary>

要看它在构造期间是否已被访问过。若已被访问（值缓存在 `envs.__dict__`），改 `os.environ`
不生效；补救是 `environ.rearm("DEEPINFER_BATCH_INVARIANT")`，但它只对**之后**的访问生效——
已经派生出 kernel 选择或 graph 捕获的结果不会回滚。正确做法是重建引擎。
</details>

**6.** `load_hf_model_config` 在什么情况下拒绝一个 HF 目录？举三类。

<details>
<summary>答案</summary>

(1) `architectures` 不是"恰好一个"已注册的架构名；(2) `model_type != "deepseek_v41"`；
(3) `quantization_config` 的 `quant_method`/`expert_dtype`/`activation_scheme`/
`weight_block_size`/`scale_fmt` 任一不匹配。此外 `load_model_config` 还会
`assert "vl_aligner" in model_cfg`。
</details>

**7.** 为什么 `EngineArgs.__post_init__` 要用 `os.environ.setdefault` 而不是直接赋值？

<details>
<summary>答案</summary>

因为用户显式设置的环境变量必须优先。`setdefault` 只在变量未设置时写入缺省值；直接赋值会
覆盖用户在 shell 里的意图，而 `engine_type` 只是"缺省策略"（NORMAL/COMPLETION 默认开 ZOS，
PROMPT 默认关）。
</details>

## 延伸阅读

- vLLM 的 `EngineArgs` / `SchedulerConfig` 设计：DeepInfer 的 `config.py` 头部注明
  "Derived from vLLM; modified by DeepSeek"，约束二的报错文案直接继承自上游。
- `doc/inference_deployment_qa.md` 的部署参数问答（离线部署时 `gpu_memory_utilization`
  与 `max_model_len` 怎么一起调）。
- 第 9 章从 `CacheConfig.num_gpu_blocks` 开始讲显存；第 10 章解释
  `runtime_max_model_len` 里 ZOS 那一段为什么是 `nextn + 1` 而不是 `nextn`。
