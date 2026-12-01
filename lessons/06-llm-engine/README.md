# 第 6 章：LLMEngine 与 step 循环

第 5 章把配置变成了四个值对象。这一章看这四个对象怎么装配成一个能跑推理的引擎，以及
`step()` 这一轮里发生了什么。`LLMEngine` 是整条链路上最长的一个类：它持有 tokenizer、
worker、KV 块管理器、C++ 调度器、输出池和统计器，而它对外只有三个动作——`add_request`
（收请求）、`step`（推一步）、`has_unfinished_requests`（还有活吗）。上一章的配置在这里
第一次被真正消费：`parallel_config` 决定起几个 worker 进程，`cache_config` 决定
`BlockManager` 有多少块，`scheduler_config` 决定 C++ 调度器每步花多少预算。

不读这一章会卡在四个地方。第一，`step()` 的返回值不是"这一步生成的 token"，而是一个
`np.ndarray[np.uint64]`——里面装的是 `RequestOutput` 的**指针**，而且这些对象在下一轮
就会被回收（`step` 的 docstring 明确要求调用方 `clone`）。第二，"序列 finished"和"KV 块释放"
不是同一件事，中间隔着一整步；把 `_check_stop` 和 `free_finished_seqs` 当成同一处逻辑读，
会以为块泄漏了。第三，`_process_model_outputs` 不在 `step()` 的调用栈上——它是 worker 回调
进引擎的（`post_process`），所以读 `step()` 会找不到"输出到底在哪处理"。第四，异步调度
（ZOS，NORMAL/COMPLETION 引擎默认开）打开后，`step()` 返回的是**上一轮**的输出，`has_unfinished_requests` 变假时还要
再 `flush_inflight_reqs()` 一次才收完所有结果。

和前后章的分工：调度**算法**（选哪些序列、切多大 chunk、块怎么分配）在第 7 章，本章只在
"一次 `schedule()` 调用的输入输出"这个层面用它；`Worker` / `ModelRunner` 内部（forward、
sampling、CUDA Graph）在第 11 章；ZOS 的在途语义、`DeferredRelease` 为什么必须延迟、
`shm_broadcast` 在第 10 章；`RequestOutput` 与统计指标在第 21 章。本章的目标是：读完能
自己在纸上画出 `step()` 一轮的时序，并算出给定请求数下大致要跑几步。

## 本课定位

### 你将学会

- 复述 `LLMEngine.__init__` 的初始化顺序（worker → cache → scheduler），并说出每一段失败时报什么错。
- 说明 `add_request` 在引擎侧做哪些准入检查、哪些拒绝推迟到调度器、返回值 `None` 意味着什么。
- 画出 `step()` 一轮的三段：`_C` 调度 → 执行 → `_process_model_outputs`，并指出每段的输入输出。
- 解释 `_process_model_outputs` 里序列进入 `FINISHED_*` 的各项条件，以及为什么块的释放晚一步。
- 说出 `has_unfinished_requests` 的判据（四个队列 + SO 未完成 + DP 归约）与循环的终止方式。
- 给定请求数与 `max_num_seqs`，估算 chunked prefill 开/关下的步数，并解释为什么有时会空跑。

### 前置知识

第 5 章（四个 config 的字段与推导）、第 3 章（一次请求的端到端主干）。需要知道
prefill / decode 的区别、`max_num_seqs` 的语义，以及"KV cache 按块分配"的概念（细节在
第 9 章）。异步调度只要知道"结果晚一步到"；3.6 只点名，细节在第 10 章。

### 本章不深入

- 调度算法本身：`_schedule_prefill` / `_schedule_decode` 的挑选顺序、抢占细节，见第 7 章。
- worker 的 forward / sampling / graph 重放，见第 11、12 章。
- ZOS 的在途请求、copy stream、延迟释放的实现，见第 10 章。
- `RequestOutput` 的字段与统计口径，见第 21 章。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 引擎 | LLMEngine | 持有 worker/cache/scheduler 的 Python 门面 | `deepinfer/engine/llm_engine.py:131` |
| 步 | step | 一次 `schedule()` + 一次执行 + 一次输出处理 | `deepinfer/engine/llm_engine.py:889` |
| 调度输出 | SchedulerOutputs | 一步的批：序列、seqlens_q、finished/ignored | `csrc/engine/scheduler.hpp:44` |
| 序列元数据 | SequenceMetadata | 从 pool 分配、只活一步的调度描述 | `deepinfer/_C/engine.pyi:553` |
| 采样输出 | SamplerOutput | 一步的 token、logprobs、草稿与置信度 | `deepinfer/sequence.py:189` |
| 输出池 | RequestOutputPool | 预分配 10000 个 `RequestOutput` 的对象池 | `csrc/engine/outputs.hpp:45` |
| 延迟释放 | DeferredRelease | 上一轮的元数据/输出/克隆 pin，下一轮才放 | `deepinfer/engine/llm_engine.py:68` |
| 占位步（空步） | placeholder step | `scheduled_seqs` 为空、仍要跑一次空 forward 的步；本章简称空步 | `csrc/engine/scheduler.hpp:54` |
| 准入 | admission | 请求能否在这一步被调度（长度、块、槽位） | `csrc/engine/scheduler.hpp:405` |
| 在途请求 | inflight reqs | ZOS 下已下发但结果未处理完的请求 | `deepinfer/engine/llm_engine.py:996` |
| 引擎类型 | EngineType | NORMAL / PROMPT / COMPLETION | `deepinfer/engine/engine_type.py:4` |

## 一、模块总览：它在系统里的位置

`LLMEngine` 的职责是**把"请求"翻译成"每个 step 的批"，并把批的结果翻译回"每个请求的新
token"**。它不负责：分词（那是 `LLM` 与 tokenizer）、kernel 选择（worker）、调度决策
（C++ scheduler）、显存分配策略（BlockManager / CacheEngine）。它是一层装配与编排。

![图 6-1 LLMEngine.__init__ 的初始化顺序与每段的失败面](img/fig-1-init.svg)

图 6-1 的读法是"从上到下、不能跳步"：第 1 段建 tokenizer 与输出池；第 2 段起 worker
（cp 子进程先起、driver worker 在**本进程**构造）；第 3 段用 worker 做 profile 定 KV 块数；
第 4 段用块数建 `BlockManager` 与 C++ `Scheduler`（图里没画的第 5 段是 `StatsLogger`，
它只读前四段的产物，失败也不影响推理）。关键依赖有两条：
**cache 段要用 worker 的显存探测结果**，**scheduler 段要用 cache 段的块数**。所以顺序不是
风格问题，换了就是 `AttributeError` 或 `None` 参与运算。

对外接口只有三个（`deepinfer/engine/llm_engine.py`）：

- `add_request(...) -> Sequence | None`（`:494`）：收一个请求，可能返回 `None` 表示被丢弃。
- `step() -> np.ndarray[np.uint64]`（`:889`）：推一步，返回本轮（ZOS 下是上一轮）的输出指针数组。
- `has_unfinished_requests() -> bool`（`:694`）：还有没有活，含 DP 归约。

`LLM._run_engine`（`deepinfer/entrypoints/llm.py:170-197`）就是这三个接口的循环：

```python
# deepinfer/entrypoints/llm.py:176-188
        # Run the engine.
        outputs: dict[str, list[RequestOutput]] = defaultdict(list)
        while True:
            unfinished = self.llm_engine.has_unfinished_requests()
            step_outputs = self.llm_engine.step() if unfinished else self.llm_engine.flush_inflight_reqs()
            for raw_output in step_outputs:
                # clone step_outputs since step_outputs will be released in the next step
                output = RequestOutput.clone(raw_output)
                outputs[output.request_id].append(output)
                if output.finished and use_tqdm:
                    pbar.update(1)
            if not unfinished:
                break
```

注意两件事：`has_unfinished_requests()` 为假的那一轮**不是**直接退出，而是先
`flush_inflight_reqs()` 把在途结果收干净；每个输出必须 `RequestOutput.clone`，因为
`step_outputs` 里的对象下一轮就被池回收了。这两点合起来解释了"为什么最后一个 token 不会丢"。

## 二、关键数据结构

### 2.1 LLMEngine 的字段

| 字段 | 写入点 | 谁读 | 说明 |
|---|---|---|---|
| `model_config` / `cache_config` / `parallel_config` / `scheduler_config` | `:192-195` | 全类 | 第 5 章的四个 config |
| `driver_gpu_id` | `:189-190` | `ProfileManager`、`so_matcher_builder` | `CUDA_VISIBLE_DEVICES` 的第一个 |
| `tokenizer` / `eos_id` | `:201-206`、`:225` | `add_request`、SO | HF tokenizer |
| `multi_modal_processor` | `:212-221` | `add_request`、`step` | 无多模态模型时为 `None` |
| `request_output_pool` | `:230` | `_process_model_outputs` | C++ 对象池的句柄 |
| `driver_worker` | `_init_workers`，`:425-436` | `step`、`_run_workers` | 本进程内的 0 号 worker |
| `block_manager` / `state_manager` | `:266-267` | `scheduler` | KV 块 / state 槽 |
| `scheduler` | `:268` | `add_request`、`step` | `_C.engine.Scheduler` |
| `sequence_metadata_pool` | `:272` | `step` | 每步分配/归还 |
| `deferred_release` | `:273-275` | `pre_sampler_sync` | 延迟释放 |
| `stats_logger` | `:299-306` | `_process_model_outputs` | 统计 |

三个字段没有出现在这张表里，但决定了步数：`yoco_prefill_truncation_mode` /
`yoco_truncate_len`（`:260-261`，给 `Scheduler` 的截断参数）与 `generate_step`（`:283`，
每步自增的计数器，只用于统计）。

### 2.2 SchedulerOutputs：一步的批

由 C++ 构造，Python 侧只读。字段见 `csrc/engine/scheduler.hpp:44-79`：

| 字段 | 含义 | 谁消费 |
|---|---|---|
| `scheduled_seqs` | 本步真正要执行（或陪跑）的序列 | `Worker`、`process_outputs`、`build_request_outputs` |
| `prompt_run` | 本步是 prefill 步还是 decode 步 | `Worker`（选 prepare_prompt/decode）、`step` |
| `num_batched_tokens` | 本步提交的 q token 总数 | `Worker`（decode 的 total_q）、统计 |
| `seqlens_q` | 每条序列的 q 长度 | `Worker`、`process_outputs` |
| `finished_seqs` | **上一步**判定结束的序列 | 统计、`pre_sampler_sync`（`free_seq`） |
| `ignored_seqs` | 没跑就被判死的序列（超长、abort、VE 失败） | `build_request_outputs` |
| `is_empty()` | `scheduled_seqs.empty()` | `step` → `is_placeholder` |

### 2.3 SamplerOutput：一步的结果

`deepinfer/sequence.py:189-287` 的 dataclass，字段大多有默认值，所以"空输出"就是
`SamplerOutput()`。下表是**属性视图**：实体字段只有两个 `SampledInfo`（`sampled_token` /
`verified_tokens`，`sequence.py:115-185`）加一个 `post_funcs`，`token_ids` /
`accepted_token_ids` / `next_n_*` 全是 property，分别转指两个 `SampledInfo` 的成员。
`_process_model_outputs` 用到的有：

| 字段 | 形状 | 用途 |
|---|---|---|
| `token_ids` / `token_logprobs` | `[num_reqs]` | 每条序列本步采到的主 token |
| `accepted_token_ids` | `[total_q]` flat | 投机验证通过的草稿 token，`-1` 表示未通过 |
| `first_token_positions` | `[num_reqs]` int32 | 每个请求在 flat tensor 里的起始偏移 |
| `next_n_token_ids` / `next_n_token_confidence_rates` | `[bs, nextn]` | 下一步的草稿与置信度 |
| `so_status` | `list[int]` | 结构化输出状态：`-1` abort / `0` 非 SO / `1` 刚开始 / `2` 进行中 |

`token_ids.size(0)` 就是本步"有输出的序列数"，`_process_model_outputs` 第一件事就是拿它当
`num_reqs`。

## 三、主流程逐步拆解

### 3.1 初始化：worker → cache → scheduler

`__init__` 里真正决定成败的是 4 次 `_run_workers` 调用与它们之间的赋值，核心顺序只有五行：

```python
# deepinfer/engine/llm_engine.py:230-247
        self.request_output_pool = RequestOutputPool()

        # Create the parallel GPU workers.
        self._init_workers()

        # 运行时 profiling 的 HTTP 接口，见 profile_server.py。slave worker 不构造 LLMEngine，不会重复占端口。
        self.profile_manager: ProfileManager | None = None
        if envs.DEEPINFER_PROFILE_HTTP_ENABLE:
            self.profile_manager = ProfileManager(self.driver_gpu_id, self.driver_worker.global_rank)
            self.profile_manager.start_http_server()

        with prepare_multi_modal_pool(enabled=mm_enabled):
            self._run_workers("load_model", skip_load=self.model_config.load_format == "dummy")
        logger.info("load_model done.")
        # Profile the memory usage and initialize the cache.
        self._init_cache()
        # After init_cache, cache_config will be updated with real params
        logger.info("init_cache done.")
```

**第 1 段：worker。** `_init_workers`（`:388-437`）先为 `cp_rank > 0` 起
`SpawnProcessWithCrashHeader` 子进程（daemon），再在**当前进程**构造 `Worker(...)` 作为
`driver_worker`，并把两个回调塞进去：`post_process_fn=self.post_process`、
`pre_sampler_sync_fn=self.pre_sampler_sync`（`:418-423`）。这两个回调是理解全章的钥匙：
**`post_process` 是 worker 反过来调引擎的入口**，`_process_model_outputs` 就在里面。

**第 2 段：cache。** `_init_cache`（`:439-481`）的顺序是 profile → 校验 → 分配 → 预热：

```python
# deepinfer/engine/llm_engine.py:460-480
        self._run_workers("profile_num_available_blocks")
        num_gpu_blocks = self.cache_config.num_gpu_blocks
        logger.info(f"RANK {dist.get_rank()}, # GPU blocks: {num_gpu_blocks}")

        if num_gpu_blocks <= 0:
            raise ValueError(
                "No available memory for the cache blocks. Try increasing `gpu_memory_utilization` when initializing the engine."
            )
        max_seq_len = int(self.cache_config.block_size * num_gpu_blocks * 0.8)
        if self.model_config.runtime_max_model_len > max_seq_len:
            raise ValueError(
                f"The model's runtime max seq len ({self.model_config.runtime_max_model_len}, "
                f"derived from max_model_len={self.model_config.max_model_len}) is larger than the maximum number of tokens that can be stored in KV cache ({max_seq_len}). "
                f"Try increasing `gpu_memory_utilization` or decreasing `max_model_len` when initializing the engine."
            )

        self._run_workers("init_cache_engine")
        if self.engine_type != EngineType.NORMAL:
            self.init_pd_split()
        logger.info("init_cache_engine done.")
        self._run_workers("warm_up_model")
        logger.info("warm_up_model done.")
```

`0.8` 这个系数是预留：KV 池按 100% 算块数，但实际可用长度只按 80% 认账，剩下的留给 MTP
在途、state 槽和碎片。`runtime_max_model_len`（第 5 章 3.3）在这里第二次出场——第一次是
配置推导，这次是"能不能装下"。注意 `profile_num_available_blocks` 会**写回**
`cache_config.num_gpu_blocks`（`deepinfer/worker/base.py:288-290`：跨 world 求和再均分、
NPU 按 1 GiB 对齐、最后向下取偶数）。

**第 3 段：scheduler。**

```python
# deepinfer/engine/llm_engine.py:266-276
        self.block_manager = BlockManager(cache_config.num_gpu_blocks, allocator=envs.DEEPINFER_KV_BLOCK_ALLOCATOR)
        self.state_manager = BlockManager(cache_config.num_state_seqs) if cache_config.bytes_of_state_per_seqs > 0 else None
        self.scheduler = self._create_scheduler()
        self.scheduler.decode_perf_curve = self.driver_worker.decode_perf_curve
        if self.multi_modal_processor is not None:
            self.multi_modal_processor.scheduler = self.scheduler
        self.sequence_metadata_pool = SequenceMetadataPool()
        self.deferred_release = DeferredRelease(
            self.sequence_metadata_pool, self.request_output_pool, self.state_manager, self.block_manager
        )
        logger.info("init Scheduler done.")
```

两个 `BlockManager` 是分开的：`block_manager` 管 KV 块，`state_manager` 管"每条序列的状态槽"
（只有模型需要 state 才存在）。`decode_perf_curve` 从 driver worker 抄过来，是 CUDA Graph
章节里那张"batch 大小 → 解码耗时"的曲线（第 12 章）。

**每一段失败的样子**：

| 失败点 | 异常 | 现场 |
|---|---|---|
| `_init_workers` 里子进程起不来 | `RuntimeError`（启动器）/ `AssertionError`（并行参数） | cp 子进程是 daemon，父进程退出时一起死 |
| `Worker.__init__` 内部（import torch、绑定设备） | 原始异常直抛 | 此时 `self.driver_worker` 尚未赋值 |
| `load_model` 权重缺失 / 架构不支持 | `ValueError` / `RuntimeError` | 来自 `hugging_face` 层，信息里有路径 |
| profile 后 `num_gpu_blocks <= 0` | `ValueError`（`No available memory ...`） | 权重已加载，显存被权重吃光 |
| `runtime_max_model_len` 装不下 | `ValueError`（`runtime max seq len ...`） | 配置与显存不匹配 |
| C++ `Scheduler` 构造函数断言 | `RuntimeError`（`TORCH_CHECK`） | 见第 5 章五节的三层表 |

### 3.2 add_request：准入与排队

`add_request`（`:494-657`）做四件事：补默认值、多模态改写 prompt、构造 `Sequence`、入队。
真正决定"收还是不收"的检查只有三处，其余全部推迟到调度器。

```python
# deepinfer/engine/llm_engine.py:604-613
        # token 取值校验
        max_valid_token_id = vocab_size + (ImageTokenOffset.NUM_SPECIAL if multi_modal_data is not None else 0)
        if prompt_token_ids.size > 0:
            min_token_id, max_token_id = prompt_token_ids.min(), prompt_token_ids.max()
            if min_token_id < 0 or max_token_id >= max_valid_token_id:
                logger.info(
                    f"Drop request {request_id} from {user_id=} due to invalid token "
                    f"(min={min_token_id}, max={max_token_id}, expected in [0, {max_valid_token_id}))"
                )
                return None
```

三处检查分别是：空 prompt（`:576-577` 抛 `ValueError`）、token id 越界（上面这段，**返回
`None`**，不抛异常）、`sampling_params.so_args` 存在时要先构建结构化输出的 matcher（异步，
构建期间序列的 `schedulable=False`，调度器会跳过它）。`None` 与异常的区别有实际后果：
`LLM._add_request` 会把 `add_request` 的返回值直接返回给调用方（`llm.py:162-168`），
拿到 `None` 表示"这个请求已经被丢弃，不会有输出"，调用方要自己记数。

入队这一步有一个双路径：

```python
# deepinfer/engine/llm_engine.py:642-657
        if enqueue:

            def _enqueue(s: Sequence) -> None:
                if s.so_matcher is not None and s.so_matcher.is_aborted():
                    s.status = SequenceStatus.FINISHED_SO_FAILED
                if s.is_finished():
                    s.schedulable = True
                self.scheduler.add_sequence(s)
                if not s.is_finished() and self.multi_modal_processor is not None:
                    self.multi_modal_processor.add(request_id, multi_modal_data)

            if so_pending:
                self.so_matcher_builder.submit(seq, sampling_params.so_args, _enqueue)
            else:
                _enqueue(seq)
        return seq
```

`enqueue=False` 的路径给 PROMPT 引擎（PD 分离的 prefill 侧）用：调用方自己管调度，
不让引擎把它塞进 `waiting`。`s.schedulable = True` 只对"入队前就已判死"的序列补一次，
原因是要让调度器能把它从 `waiting` 里弹出来并上报（`_schedule_prefill` 会检查
`schedulable`，见 `scheduler.hpp:414-416`）。

C++ 侧的 `add_sequence`（`scheduler.hpp:146-153`）只做两件预备工作就 `push_back` 到
`waiting`：为 NORMAL 引擎预留输出 token 数组、为 block table 预留容量。**它不做任何准入
判断**——长度、块、槽位全在 `_schedule_prefill` 里判（第 7 章）。

### 3.3 step() 的一轮

![图 6-2 step() 的一轮（ZOS 打开）：调度 → 执行 → 处理输出](img/fig-2-step-flow.svg)

图 6-2 是这一节的动画，画的是**默认路径（ZOS 打开）**：`forward 本步 → post_process 上一步
→ sample 本步`，所以这一轮交出去的 `request_outputs` 是上一轮的产物。`step()` 本体
（`:889-978`）只有三段：

**第一段：调度。** 一次 `self.scheduler.schedule(self.sequence_metadata_pool)` 调用返回
两个东西——`seq_metadata_list`（从 pool 分配的、每序列一条的调度描述）和
`scheduler_outputs`。围绕它还有三件配套动作：`has_clone_or_zero` 时下发块/state 的克隆与
清零（`:918-929`，结果记进 `deferred_release` 等下一轮才 unpin）、`post_schedule` 虚函数钩子
（`:931-932`，PD 分离用）、以及 prompt 步里对结构化输出最后一个 chunk 的检查（`:934-952`）。

**第二段：执行。** 只有一行：

```python
# deepinfer/engine/llm_engine.py:970-978
        # model execution
        request_outputs = self._execute_model_async_step(seq_metadata_list, scheduler_outputs)

        if self.log_stats:
            self.stats_logger.log_nccl_memory()

        self.generate_step += 1

        return request_outputs
```

`_execute_model_async_step`（`:980-994`）调 `_run_workers("execute_model_step", ...)`，把
`is_prompt` / `is_placeholder` 一起传下去，然后把返回的输出指针数组登记到
`deferred_release` 里，返回给调用方。注意名字里的 "async" 不是"异步函数"——它是一个同步
调用，异步性来自 ZOS 把 post_process 推迟到下一步（第 10 章）。

**第三段：处理输出（不在 step 的调用栈上）。** `Worker.execute_model_step` 的内部顺序是
"forward 本步 → post_process 上一步 → sample 本步 → pre_sampler_sync"（`worker.py:97-104`
的 docstring 写得很清楚）。第 2 步会回调 `engine_callbacks.post_process_fn`，也就是
`LLMEngine.post_process`（`llm_engine.py:1003-1036`），后者调 `_process_model_outputs`。
ZOS 关闭时，本步的输出在返回前就处理完了；ZOS 打开时，本步的输出留到下步再处理：

```python
# deepinfer/worker/worker.py:188-196
        # ZOS defers both prefill and decode post-processing to overlap the next forward.
        if not envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING:
            # 先完成本步 GPU 等待，避免把整段 forward/sample 的 GPU 执行时间算进 worker.post_process。
            sample_end_evt.synchronize()
            assert self.prev_step_state is None and len(request_outputs) == 0
            request_outputs = self._post_process_step(curr_step_state, skip_sync=True)
        else:
            self.prev_step_state = curr_step_state
```

所以 `step()` 的返回值在两种模式下含义不同：**ZOS 关时是本轮输出，ZOS 开时是上一轮输出**。
这也是循环为什么要 `flush_inflight_reqs`：最后一轮的输出还在 worker 里。

### 3.4 _process_model_outputs 的状态机

`_process_model_outputs`（`:715-814`）拿到 `(output, scheduler_outputs)`，做六件事：

1. `output = output or SamplerOutput()`（`:722`）——占位步传进来的是 `None`。
2. 整理 `accepted_token_ids` 与 `first_token_positions`，必要时给 `next_n_token_ids` 补 pad
   （`:727-744`，只有 NORMAL 引擎补，PROMPT 引擎置空）。
3. `process_MTPInfo(...)`（`:746-752`）：把本步的草稿与置信度写回 C++ 侧的序列状态。
4. `self.scheduler.process_outputs(...)`（`:756-761`）：**真正的状态变更在 C++ 里**，返回值
   是两个数组——每条序列的首 token 延迟、以及"在结束前被 push 进去的 token 数"。
5. `get_finished_seqs_info` + 计数（`:766-770`），`build_request_outputs`（`:772-790`）。
6. 组装 `StepStats` 并返回一个 `log_stats_func` 闭包（`:792-814`），由调用方 `post_process`
   在合适时机执行（`:1025-1029`，异常被吞掉，只打日志）。

第 4 步的关键签名在 pyi 里写得很明确：`process_outputs(scheduler_outputs, accepted_token_ids,
output_token_ids, so_status) -> tuple`，返回的两个数组**零拷贝借用进程级静态缓冲**，下一次调用
就会覆写，禁止跨 step 持有（`deepinfer/_C/engine.pyi:335-338`）。

状态到底怎么变，看 C++ 里的 `_check_stop`：

```python
# csrc/engine/scheduler.hpp:1129-1145
    void _check_stop(Sequence &seq) {
        int token_id = seq.get_last_token_id();

        if (!seq.generation.stopping.ignore_eos && token_id == eos_token_id) {
            seq.schedule.status = SequenceStatus::FINISHED_STOPPED;
            return;
        }

        if (seq.input.tokens.get_len() > max_model_len) {
            seq.schedule.status = SequenceStatus::FINISHED_LENGTH_CAPPED;
            return;
        }

        if (seq.get_output_len() == seq.generation.stopping.max_tokens) {
            seq.schedule.status = SequenceStatus::FINISHED_LENGTH_CAPPED;
            return;
        }
    }
```

![图 6-3 本轮结束之后，一条序列可能落在哪些状态](img/fig-3-states.svg)

图 6-3 摊开 6 个终点（`FINISHED_VE_FAILED` 只在下表列出，避免图过挤），边上只标**判定
条件**。要记住的是**它们不在同一处被置位**——`_check_stop`、准入、`_preempt`、`abort_sequence`
各管一段，所以图里所有边都从同一个根出发只是排布方便，不代表置位点只有一个：

| 状态 | 置位点 | finish_reason |
|---|---|---|
| `FINISHED_STOPPED` | `_check_stop`，eos 且未设 `ignore_eos` | `stop` |
| `FINISHED_LENGTH_CAPPED` | `_check_stop`，`len > max_model_len` 或 `out == max_tokens` | `length` |
| `FINISHED_IGNORED` | `_schedule_prefill`，prompt 超 `prompt_limit` 或块装不下 | `prompt_length_exceeded` |
| `FINISHED_PREEMPTED` | `_preempt`，KV 不够且 `stop_preempted_request` | `insufficient_system_resource` |
| `FINISHED_ABORTED` | `abort_sequence`（外部 abort） | `abort` |
| `FINISHED_SO_FAILED` | `process_outputs` 或 `add_request`，结构化输出 matcher 异常 | `xgrammar runtime errors or timeout` |
| `FINISHED_VE_FAILED` | `add_request`，多模态数据损坏 | `ve_error` |

这些字符串来自 `get_finished_reason`（`csrc/engine/sequence.hpp:45-64`），不是枚举名的小写。
最容易猜错的是 `FINISHED_PREEMPTED`：它对外报的是 `insufficient_system_resource`
（`:55-56`，注释说明"KVCache 即将溢出时，占用 KVCache 最多的任务被强制终止"），
而不是 `preempt`。

`is_finished(status)` 的实现是 `status >= FINISHED_STOPPED`（`sequence.hpp:43`）——用枚举
顺序当判据，所以这七个值必须排在 `WAITING/RUNNING/SWAPPED` 之后，加新状态时只能往后加。

**为什么说块释放晚一步。** `process_outputs` 只置状态、把它留在 `running` 里（`scheduler.hpp:1085-1088`
只释放 MTP 槽位）；真正的回收发生在**下一次** `schedule()` 开头的 `free_finished_seqs()`
（`scheduler.hpp:798-809`），把已结束的序列从 `running` 里摘出来放进 `SchedulerOutputs.finished_seqs`；
再由同一步的 `pre_sampler_sync` 调用 `finalize_seq` → `scheduler.free_seq`（`llm_engine.py:873-875`）
归还 KV 块与 state。三步分开的理由是：置状态时这一步的输出还没被消费，而块必须撑到输出
构建完（`RequestOutput` 里的 token 已复制，但 `Sequence` 还挂着 prompt logprobs 等引用）。

### 3.5 has_unfinished_requests 与循环终止

```python
# deepinfer/engine/llm_engine.py:694-708
    def has_unfinished_requests(self) -> bool:
        """Returns True if there are unfinished requests."""
        if envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING:
            dp_group = PG.cpu_data_parallel_group()
            device = "cpu"
        else:
            dp_group = PG.data_parallel_group()
            device = "cuda"
        unfinished = self.scheduler.has_unfinished_seqs()
        unfinished = unfinished or self.so_builder_has_pending()
        if dp_group.size() > 1:
            unfinished = torch.full((1,), unfinished, dtype=torch.int64, device=device)
            dist.all_reduce(unfinished, op=dist.ReduceOp.MAX, group=dp_group)
            unfinished = unfinished.item() > 0
        return unfinished
```

三个判据叠加：C++ 侧四个队列非空（`waiting + running + prompted + _prefill_inflight`，
`scheduler.hpp:183`）、引擎侧还有结构化输出的 matcher 没建完、以及 **DP 组内取 MAX**。
最后一条是分布式正确性的关键：DP 各 rank 必须同步进出循环，任何一个 rank 还有活，全体
都不能停（`all_reduce(MAX)`）；否则先停的 rank 不再参与集合通信，其余 rank 会挂死。
ZOS 打开时归约走 CPU 进程组（gloo），因为此时不该为了一个布尔值去碰 GPU。

终止条件因此是：**所有 rank 的四个队列都空、没有待建 matcher**，此时 `LLM` 的循环再调一次
`flush_inflight_reqs()` 收尾。

### 3.6 异步路径（点名）

ZOS 打开时，`step()` 的执行段还多两条入口：

- `_execute_model_async_step`（`:980-994`）——就是普通执行，名字里的 async 指"结果晚一步"；
- `flush_inflight_reqs`（`:996-1001`）——把 worker 里滞留的 `prev_step_state` 全部处理掉，
  并把输出登记进 `deferred_release`。

```python
# deepinfer/engine/llm_engine.py:996-1001
    def flush_inflight_reqs(self) -> np.ndarray[np.uint64]:
        """flush 并 post process ZOS 中所有在途请求。"""
        request_outputs = self._run_workers("flush_inflight_reqs")
        self.deferred_release.collect_request_outputs(request_outputs)
        self.process_output(request_outputs)
        return request_outputs
```

`process_output` 是一个虚函数（`:853-857`）：ZOS 关时处理当前步、ZOS 开时处理上一步。
这两个函数在**本章只需要知道"存在且被循环调用"**；`prev_step_state`、`seqlens_q` 的
GPU 侧修正、copy stream、`shm_broadcast` 的配合全在第 10 章。

### 3.7 一个可算的例子：3 个请求，max_num_seqs=2

固定参数：3 个请求各 24 token prompt、`max_tokens=2`、`ignore_eos=True`；
`max_num_seqs=2`、`max_model_len=32`、`max_num_batched_tokens=32`、`nextn=0`（关投机）；
请求在第一步之前全部入队（`LLM.generate` 的行为）。为了让步数可读，把
`DEEPINFER_PREFILL_ATTEMPT_INTERVAL` 从默认 70 调到 **2**。

下面的账按 **ZOS 关闭**推，共 7 步。ZOS 打开时账会变，但**不是简单加一步**：判停依赖
`process_outputs` 的结果，而它要等到下一步的 `post_process` 才执行（`worker.py:188-196`），
所以刚结束的序列会多排进一个 decode 步（白跑一次 forward），占位窗口与投票点因此整体位移；
总数还取决于"哪个投票点被这次位移空耗掉"。第 3 章对它的 6 请求例子给过同样的结论
（"总数仍是 135 步，组成变成 2 prefill + 127 decode + 6 占位"），可以对照读。本章的步数一律
指 ZOS 关闭，ZOS 的流水线语义见第 10 章。

先记三条规则，它们都来自第 7 章的调度器，但在这里只用它的结论：

- **NORMAL 引擎的步型**：只有 `decode_step % prefill_attempt_interval == 0` 的步才尝试
  prefill（`scheduler.hpp:353-357`）；prefill 步会把 `decode_step` 清零（`:728-729`），
  所以连续的 prefill 步是可能的。
- **槽位**：`num_curr_seqs` 初值是 `running.size()`，只有 prefill **完成**的序列才 +1
  （`scheduler.hpp:567-571`），超过 `max_num_prompts = max_num_seqs` 就 `break`（`:486-488`）。
- **chunk**：开 chunked 时一个长 prompt 可以被切，切完继续留在 `waiting`，且 NORMAL 引擎
  切完就 `break`（`:587-589`）；关 chunked 时一旦要切就整条不调度（`:549-552`）。

**A. chunked prefill 关**

| 步 | 步型 | 调度结果 | 累计输出 |
|---|---|---|---|
| 1 | prefill | r1 24 token（r2 需要 24 但只剩 8，非 chunked 直接 `break`） | r1: 1 |
| 2 | prefill | r2 24 token（r3 被 `max_num_seqs` 挡住） | r2: 1 |
| 3 | decode | r1、r2 各 1 token，都达到 `max_tokens=2` → `FINISHED_LENGTH_CAPPED` | r1: 2, r2: 2 |
| 4 | decode | 空步：`free_finished_seqs` 收走 r1/r2，`running` 空；`decode_step=1` 不是尝试点 | — |
| 5 | prefill | 尝试点（`decode_step=2`）→ r3 24 token | r3: 1 |
| 6 | decode | r3 1 token → 结束 | r3: 2 |
| 7 | decode | 空步：收走 r3，之后 `has_unfinished_requests()` 变假 | — |

**B. chunked prefill 开**

| 步 | 步型 | 调度结果 | 累计输出 |
|---|---|---|---|
| 1 | prefill | r1 24 + r2 前 8 token（chunk，不占槽位），用满 32 | r1: 1 |
| 2 | prefill | r2 余下 16 token，prefill 完成 → 占第 2 个槽 | r2: 1 |
| 3 | decode | r1、r2 各 1 token，都结束 | r1: 2, r2: 2 |
| 4 | decode | 空步（同 A 的第 4 步） | — |
| 5 | prefill | r3 24 token | r3: 1 |
| 6 | decode | r3 结束 | r3: 2 |
| 7 | decode | 空步收尾 | — |

**两种模式都是 7 步，其中 5 步有活、2 步空跑**。这个结果值得强调：本例的瓶颈是
`max_num_seqs=2` 而不是 token 预算，所以 chunked prefill 只是让第 1 步的 32 token 预算用满
（A 只用了 24），并没有减少步数。它真正的价值在另一种输入上：

- 若某个 prompt 长 48、而 `max_num_batched_tokens` 只有 24：**不开 chunked 时这个配置根本
  不合法**（第 5 章约束二要求预算 ≥ `max_model_len`）；把 `max_model_len` 调到 48 后，
  预算 24 仍然小于模型长度，只能开 chunked，此时该 prompt 需要 `ceil(48/24)=2` 个 prefill
  步。这就是"分块预填充用步数换预算"的确切含义。
- 若把 `DEEPINFER_PREFILL_ATTEMPT_INTERVAL` 换回默认 70，A/B 里第 4 步之后会多出 68 个空步，
  r3 要等到 `decode_step=70` 才被 prefill——这是"新请求要等下一个尝试点"的代价，
  也是为什么离线批量推理要把请求一次性塞满入口。

## 四、实现细节与设计取舍

**为什么 `step()` 返回 `uint64` 指针数组而不是对象列表。** `RequestOutput` 是 C++ 结构
（`outputs.hpp:18-43`），一步可能有上千个，每步构造/析构 Python 对象会把 GIL 和 GC 拖进
热路径。解法是 `RequestOutputPool` 预分配 10000 个对象（`outputs.hpp:51-59`），
`build_request_outputs` 直接在池上 placement-new，把指针装进 `np.ndarray` 返回；
`DeferredRelease.release()` 在下一轮的 `pre_sampler_sync` 里统一 `destroy_at` 并归还
（`llm_engine.py:101-120`）。代价是**调用方必须 clone**，这一点在 `step` 的 docstring
（`:895-899`）和 `_run_engine` 的注释里各写了一遍。

**为什么调度结果要经过 `SequenceMetadataPool`。** 每步要给 C++ 调度器传"每条序列的
seqlen_q / seqlen_k / golden token"，如果每步新建 Python 对象，同样是热路径开销。pool 让
这些元数据对象复用，用完由 `deferred_release.collect_sequence_metadata` 统一归还
（`:1034`）——晚一轮归还的原因是 GPU 侧的输入准备可能还在读它们。

**为什么 `finished` 与 `free` 分两步。** 见 3.4 末尾：`RequestOutput` 与统计（`get_finished_seqs_info`）
都要在序列还活着的时候读它。把释放推到下一轮的 `pre_sampler_sync`，还能和 GPU 计算 overlap。

**为什么 `post_process` 由 worker 回调、而不是 `step()` 直接调。** 因为只有 worker 知道
"上一步的 sample 事件有没有同步完"。`_post_process_step` 先 `sample_end_evt.synchronize()`
（`worker.py:281-283`）再调引擎回调，引擎侧就不必关心 CUDA 事件。代价是控制流反向，
读代码时要在 `worker.py` 和 `llm_engine.py` 之间来回跳。

**为什么 `EngineType` 要在 `step` 里 assert。** PROMPT 引擎只做 prefill，`step` 里有一条
`assert scheduler_outputs.prompt_run`（`:966-968`）。这不是防御性编程，而是把"PROMPT 引擎
跑出了 decode"这种配置/状态错配变成**立刻可见的崩溃**，而不是悄悄算错。

## 五、边界、并发与错误路径

**空步（placeholder）**：`scheduled_seqs` 为空时 `is_empty()` 为真，`step` 把
`is_placeholder=True` 传给 worker；worker 会造一条占位 `SequenceMetadata` 跑一次空 forward
（`worker.py:127-129`）。空步在两种情况下出现：新请求还没到 prefill 尝试点（3.7 的第 4 步）、
以及 DP 组内其他 rank 在做 prompt 而本 rank 陪跑（`scheduler.hpp:384-385`）。

**KV 不够**：`_schedule_decode` 里块分配失败就抢占（`scheduler.hpp:672-687`），抢占走
`_preempt`：`stop_preempted_request=True` → 置 `FINISHED_PREEMPTED` 并立即 `free_seq_nolock`。
所以"KV 不够"在引擎层的表现是**请求被提前结束**，`finish_reason` 是
`insufficient_system_resource`（不是 `preempt`，也不是 OOM）。
真正的 OOM 只可能发生在权重加载或 `warm_up_model`（图捕获）阶段。

**worker 挂了**：driver worker 在本进程，异常直接冒到 `step()` 的调用方；cp 子进程是
`SpawnProcessWithCrashHeader` + daemon，父进程异常退出时被回收。`LLM.close()`
（`llm_engine.py:351-369`）的顺序是 `stats_logger.close()` → `_close_so_matcher_builder()`
→ `_run_workers("stop")` → `multi_modal_processor.stop()`，三层 `finally` 保证前一层失败
也继续回收后面的进程，原始异常保留在异常链里。

**并发**：`step()` 不是线程安全的——它写 `self.step_start`、`self.generate_step`、
`self.prev_step_state`（在 worker 里）。整个仓库的用法是单线程驱动；`add_request` 与
`step` 也不能并发（`add_request` 会改 `scheduler` 的 `waiting` 队列）。`abort_request`
（`:659-685`）在 ZOS 下要先 `flush_inflight_reqs()`，因为 abort 会归还 KV/图像缓冲，而在途的
prefill 可能还在写它们（注释在 `:677-679`）。

**跨进程的配置一致性**：所有 worker 收到的是同一个 `scheduler_config` 的快照（第 5 章 五节）。
引擎随后对 `cache_config` 的回填（`num_gpu_blocks` 等）只发生在 driver 侧的 worker 里，
再通过 `_run_workers` 的返回值汇总——`cache_config` 本身在父进程里被写入一次，之后不再变。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `deepinfer/engine/llm_engine.py` | 1,050 行 | `LLMEngine`：初始化、`add_request`、`step`、输出处理 |
| `deepinfer/engine/arg_utils.py` | 115 行 | `EngineArgs` → 四个 config（第 5 章） |
| `deepinfer/engine/stats_logger.py` | — | `StatsLogger` / `StepStats`（第 21 章） |
| `deepinfer/worker/worker.py` | 304 行 | `execute_model_step`、`_post_process_step`、回调 |
| `deepinfer/sequence.py` | 300 行 | `SamplerOutput`、`Sequence` 的 Python 侧封装 |
| `csrc/engine/scheduler.hpp` | 1,431 行 | `SchedulerOutputs`、`schedule`、`process_outputs`、`_check_stop` |
| `csrc/engine/outputs.hpp` | 308 行 | `RequestOutput`、`RequestOutputPool`、`build_request_outputs` |
| `csrc/engine/sequence.hpp` | 425 行 | `SequenceStatus` 与 `is_finished` |
| `deepinfer/entrypoints/llm.py` | 200 行 | `LLM.generate` 与循环终止 |

## 常见误读

**误读 1：`step()` 返回的是"这一步生成的 token"。**
返回的是 `RequestOutput` 的指针数组；ZOS 打开时它们还是**上一轮**的产物（第 10 章）。
真正的 token 在 `RequestOutput.token_id` 里，且每个对象只带"这一步新增的一个 token"。

**误读 2：`_process_model_outputs` 是 `step()` 里被直接调用的。**
它由 worker 的 `_post_process_step` 通过 `engine_callbacks.post_process_fn` 回调进来
（`worker.py:292`）。在 `step()` 的源码里搜不到这个调用。

**误读 3：序列一 `finished`，KV 就释放了。**
不是。`process_outputs` 只置状态，块在下一轮 `schedule` 的 `free_finished_seqs` 收走、
`pre_sampler_sync` 的 `finalize_seq` 才归还（3.4 末尾）。

**误读 4：`max_num_seqs` 限制的是"同时在 decode 的序列数"。**
它同时限制 prefill 的准入（`num_curr_seqs + 1 > max_num_prompts` 就 `break`）。一个
prefill 完成的序列才占槽位；chunked 中的序列不占。

**误读 5：请求太长会在 `add_request` 抛异常。**
不会。长度检查在 `_schedule_prefill` 里，表现是序列被置成 `FINISHED_IGNORED`，
`finish_reason="prompt_length_exceeded"`，作为一条正常输出返回。`add_request` 只在
空 prompt、token id 越界、`Sequence` 构造异常时拒绝；token 越界返回 `None` 而不是抛异常。

**误读 6：`has_unfinished_requests` 只查本地。**
有多 DP rank 时它会 `all_reduce(MAX)`（ZOS 开时走 CPU 组）。漏掉这一步会导致 rank 间
退出时机不一致、集合通信挂死。

**误读 7：空步是 bug 或浪费。**
空步至少有两个正当来源：prefill 尝试点未到（新请求要攒到下一次集体 prefill）、以及
DP 组内陪跑（保持步型一致）。它们仍然要跑一次空 forward，因为 ZOS 下的流水线需要保持
节奏（第 10 章）。

**误读 8：`step()` 可以被多个线程并发调用以榨吞吐。**
吞吐来自 batch，不来自并发 `step`。`step` 会写多个引擎字段，并发调用会让
`prev_step_state`、`generate_step`、`scheduler` 的队列互相踩。

## 自测

**1.** 按顺序列出 `LLMEngine.__init__` 必须完成的三段，以及"把 scheduler 段提前到 cache 段
之前"会报什么错。

<details>
<summary>答案</summary>

worker → cache → scheduler。`BlockManager` 需要 `cache_config.num_gpu_blocks`，而这个值在
`_init_cache` 之前是 `None`（`config.py:147`），提前构造会把 `None` 传给 C++ 构造函数，
在 pybind 层报类型错误；`_create_scheduler` 还依赖 `driver_worker` 的 `decode_perf_curve`。
</details>

**2.** `add_request` 返回 `None` 与抛 `ValueError` 各对应什么情况？调用方怎么区分？

<details>
<summary>答案</summary>

`None`：token id 越界（`:604-613`），请求被静默丢弃，不会有输出。`ValueError`：prompt 为空
（`:576-577`）或 `Sequence` 构造失败（`:617-625`，会先打日志再抛）。调用方看返回值是否为
`None` 即可区分"丢弃"与"异常"。
</details>

**3.** 一步里 `post_process` 被谁调用、在什么时机？ZOS 开/关有什么不同？

<details>
<summary>答案</summary>

由 `Worker._post_process_step` 调 `engine_callbacks.post_process_fn`（`worker.py:292`），
时机在"forward 本步之后、sample 本步之前"。ZOS 关：本步的 post_process 在返回前完成；
ZOS 开：本步的 `WorkerStepState` 存进 `prev_step_state`，到下一步的 `execute_model_step`
里、forward 之后才处理。
</details>

**4.** 一个序列在第 N 步采到 eos（`ignore_eos=False`）。从第 N 步到它的 KV 被归还，中间发
生哪几件事？

<details>
<summary>答案</summary>

第 N 步 `process_outputs` 里 `_check_stop` 置 `FINISHED_STOPPED`，`RequestOutput` 当步带
`finished=True`（`build_request_outputs` 里 `is_finished()`）；序列仍留在 `running`。第 N+1 步
`schedule` 里 `free_finished_seqs` 把它摘进 `SchedulerOutputs.finished_seqs`；
同一步的 `pre_sampler_sync` 调 `finalize_seq` → `scheduler.free_seq` 归还块与 state。
</details>

**5.** `has_unfinished_requests()` 为假时，`LLM._run_engine` 还做了什么？为什么必须做？

<details>
<summary>答案</summary>

调 `flush_inflight_reqs()` 把 ZOS 在途的结果收干净，然后才 `break`。因为 ZOS 打开时最后一轮的
输出还在 worker 的 `prev_step_state` 里，不 flush 就会丢最后一个 token。
</details>

**6.** 用 3.7 的参数（3 请求 ×24 token、`max_num_seqs=2`、`max_tokens=2`、
`prefill_attempt_interval=2`、`nextn=0`），如果改为 `max_num_seqs=3`，chunked 关闭时
一共几步？

<details>
<summary>答案</summary>

第 1 步三个 prompt 一起 prefill？不行：预算 32 < 3×24=72，第 2 个就要 chunk，非 chunked
直接 `break`，所以第 1 步只有 r1。第 2 步 r2（预算 32，r3 被 token 预算挡：24+24>32）……实际
每步只能进一个 prompt：第 1、2、3 步各 prefill 一条，第 4 步 decode 三条全部到 `max_tokens=2`
结束，第 5 步空步收尾 → **5 步**（4 步有活 + 1 步空跑）。
</details>

**7.** 为什么 `build_request_outputs` 里 `finished` 是按"本步结束"判定的，而
`get_finished_seqs_info` 统计的是 `scheduler_outputs.finished_seqs`？

<details>
<summary>答案</summary>

因为 `finished_seqs` 装的是**上一次 schedule 时**收集到的已结束序列（`free_finished_seqs`
在 schedule 里调用），而 `finished` 标志是在 process_outputs 置状态后、对**本步参与了调度的
序列**判定的。两者相差一步，是"先出结果、后回收"这个顺序的直接后果；统计因此也晚一步。
</details>

**8.** 一个请求在 `add_request` 时带了 `sampling_params.so_args`，它的 `schedulable` 什么时候
变真？期间调度器怎么处理它？

<details>
<summary>答案</summary>

序列初始 `schedulable = (multi_modal_data is None)`（`pybind_sequence.cpp:36`），结构化输出
的 matcher 在 `so_matcher_builder` 里异步构建，构建完成后（`_enqueue` 或
`multimodal_processor` 路径）才置真。期间 `_schedule_prefill` 遇到队头 `!schedulable` 直接
`break`（`scheduler.hpp:414-416`），`_has_prefill_waiting` 也只探队头（`:318`），所以整个队列
跟着等，不会跳过它去调度后面的。
</details>

## 延伸阅读

- vLLM 的 `LLMEngine.step` / `_process_model_outputs` 设计：DeepInfer 的
  `llm_engine.py` 头部同样注明 "Derived from vLLM; modified by DeepSeek"，但把调度状态
  整体搬进了 C++，`process_outputs` 的语义与上游差别最大。
- `doc/inference_deployment_qa.md` 里关于 batch 与 KV 占用的问答，可以和 3.7 的步数账
  对照读。
- 第 7 章逐段拆 `_schedule_prefill` / `_schedule_decode`，本章 3.7 用到的三条规则在那里
  有完整推导；第 10 章解释 `prev_step_state` 与 `flush_inflight_reqs` 背后的流水线。
