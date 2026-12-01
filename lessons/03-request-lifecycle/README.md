# 第 3 章：一次请求的完整旅程（端到端时序）

第 2 章讲了 DeepInfer 为什么这样切分模块，这一章沿着一条真实请求走完全程：从用户调用
`LLM.generate` 开始，到最后一个 `RequestOutput` 被交回 Python 为止。沿途经过五个进程内
组件和一次语言边界（Python ↔ C++），本章给每一站一个可复核坐标，并说明每站交出的数据结构
长什么样。

这一章只给主干与接口。目的是：后面任何一章讲到某个细节时，你能立刻回答"它在整条链路的哪一段、
上游是谁、下游是谁"。跳过它，读第 7 章时容易把 `SchedulerOutputs` 当成调度器内部的账本，
读第 11 章时容易把 `InputMetadata` 当成另一个不相干的输入结构——前者其实是后者的唯一来源。

一个提前说明的边界：DeepInfer 是**离线推理**框架，`LLM.generate` 是同步阻塞的批处理接口，
没有在线服务的 HTTP/SSE 层。所以本章说的"流式"，指引擎内部**逐 token 产生
`RequestOutput`**，而不是"服务端逐 token 推给客户端"。这个区别在第 6 节展开。

## 本课定位

### 你将学会

- 画出 `LLM.generate` → `LLMEngine.add_request` → `LLMEngine.step` → `Scheduler.schedule`
  （C++）→ `Worker.execute_model_step` → `ModelRunner.execute_main_model` /
  `execute_sample` → `_process_model_outputs` → `RequestOutput` 的链路，并给出每站坐标。
- 指出这条链路上哪一步在 Python、哪一步在 C++，以及 `SchedulerOutputs` 与 `InputMetadata`
  两种数据形态的分工。
- 用给定规模（prompt 512 / 输出 64 / `max_num_seqs` / `max_num_batched_tokens`）算出一个
  `generate` 里有多少个调度步、多少 prefill/decode、多少次输出处理。
- 解释离线 `generate` 内部请求如何排队、`RequestOutput` 在哪一刻产生、为什么必须 `clone`。
- 走通 `abort_request`，并说明被 abort 的请求如何以一个 `finished=True` 的输出收尾。
- 区分"逻辑上的一步"与"ZOS 下实际发生的一步"，知道延迟释放推迟了什么、没推迟什么。

### 前置知识

[第 1 章](../01-project-map/README.md)的目录地图与 [第 2 章](../02-architecture-highlights/README.md)
的七条设计取舍。需要 KV cache 与 attention 的基本概念，不需要块管理细节。

### 本章不深入

`schedule` 内部的组批算法、chunked prefill、抢占留给第 7 章；`InputMetadata` 的字段级构造与
`prepare_tensor_input_v4.cpp` 的分工留给第 11 章；ZOS 的 GPU 侧重叠留给第 10 章；
`_check_stop` 背后的采样与停止条件留给第 8 章。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 请求 | request | Python 侧 `add_request` 造出的对象，C++ 侧实体是 `Sequence` | `csrc/engine/sequence.hpp:276` |
| 调度步 | step | 一次 `schedule()` 加一次执行，本章的计数单位 | `deepinfer/engine/llm_engine.py:889` |
| 预填充 | prefill（prompt run） | 把 prompt 的 token 一次（或分块）喂进模型 | `csrc/engine/scheduler.hpp:396` |
| 解码 | decode | 每步为每个序列再生成 token | `csrc/engine/scheduler.hpp:603` |
| 序列元数据 | SequenceMetadata | C++ 交给 Python 的单序列只读视图 | `csrc/engine/sequence.hpp:329` |
| 调度输出 | SchedulerOutputs | 一个调度步的结果清单：谁被调度、谁结束、多少 token | `csrc/engine/scheduler.hpp:44` |
| 输入元数据 | InputMetadata | 摊平后的张量集合，forward 的直接输入 | `deepinfer/model_executor/input_metadata/input_metadata.py:27` |
| 请求输出 | RequestOutput | 面向调用方的**单 token** 增量结果 | `csrc/engine/outputs.hpp:18` |
| 延迟释放 | deferred release | 本步产出的对象晚一步归还，保证调用方读完 | `deepinfer/engine/llm_engine.py:68` |
| 零开销调度 | ZOS | 把第 N 步的 post-process 挪到第 N+1 步，与 forward 重叠 | `deepinfer/environ.py:199` |
| 占位步 | placeholder step | 没有真实序列却被执行的一步（dummy metadata 顶替） | `deepinfer/worker/model_runner.py:397` |

## 一、模块总览：请求旅程的九站

一个 `LLM.generate` 调用会在五个组件之间往返。图 3-1 画的是**一个调度步**的数据流：请求本身
在更早的 `add_request` 阶段就进了 C++ 的等待队列，所以第 1 步只发生一次，第 2 步之后每步重复。

![图 3-1 一次 LLM.generate 的端到端数据流](img/fig-1-journey.svg)

图 3-1 的十二段箭头里只有两段跨语言：第 3 段（`LLMEngine` 调 C++ `Scheduler.schedule`）与
第 4 段（C++ 交回 `SchedulerOutputs`）。其余都是 Python 内部的方法调用。第 11 段在开启 ZOS
（默认开启）时不在本步执行，而是被 `Worker` 存进 `prev_step_state`，等下一步开头再回调——
这一点在第 8 节展开。

| 站 | 动作 | 坐标 |
|---|---|---|
| 1 | `LLM.generate` 校验参数、逐条 `_add_request` | `deepinfer/entrypoints/llm.py:90` |
| 2 | `_add_request` 分词、编号、调 `add_request` | `deepinfer/entrypoints/llm.py:146` |
| 3 | `LLMEngine.add_request` 造 `Sequence`、入队 | `deepinfer/engine/llm_engine.py:495` |
| 4 | `LLMEngine.step` 取一步 | `deepinfer/engine/llm_engine.py:889` |
| 5 | `Scheduler.schedule` 组批（C++） | `csrc/engine/scheduler.hpp:715` |
| 6 | `Worker.execute_model_step` | `deepinfer/worker/worker.py:90` |
| 7 | `ModelRunner.execute_main_model` / `execute_sample` | `deepinfer/worker/model_runner.py:318`、`deepinfer/worker/model_runner.py:347` |
| 8 | `LLMEngine._process_model_outputs` | `deepinfer/engine/llm_engine.py:716` |
| 9 | `LLM._run_engine` 收集 `RequestOutput` | `deepinfer/entrypoints/llm.py:170` |

`LLM` 这一层做的事少得可疑：把字符串变成 token id、把请求排成一批、把指针数组变成字符串；所有
调度与执行决策都在 `LLMEngine` 之下——这也是 [第 4 章](../04-llm-entry/README.md)只花一节讲它的原因。

## 二、关键数据结构

一次请求从入队到产出 token，会换四次"外壳"：请求 `Sequence` → 一步的调度输出 `SchedulerOutputs`
（每项是序列元数据 `SequenceMetadata`）→ 执行输入 `InputMetadata`（输入元数据）→ 增量结果
`RequestOutput`（请求输出）。

| 阶段 | 结构 | 谁生产 | 谁消费 | 形态 |
|---|---|---|---|---|
| 入队 | `Sequence`（C++） | `LLMEngine.add_request` | `Scheduler` 的 `waiting`/`running` | 可变状态机 + 块表 |
| 调度 | `SchedulerOutputs` + `SequenceMetadata` | `Scheduler.schedule` | `LLMEngine`、`Worker` | 指针清单 + 少量标量 |
| 执行 | `InputMetadata` | `ModelRunner._prepare_input` | 模型 forward | 摊平的 GPU 张量 |
| 输出 | `RequestOutput` | `build_request_outputs` | `LLM._run_engine` | 单 token 的 POD |

### `Sequence`：请求在 C++ 侧的真身

`Sequence` 是请求唯一的长期载体，Python 侧只拿 `shared_ptr` 包装。它按职责切成六个子结构
（`csrc/engine/sequence.hpp:276-311`）：`request`（id、到达时间）、`input`（token 序列，含压缩后的
engram 版本）、`generation`（采样参数、停止条件）、`cache`（KV 块表、已缓存 token 数）、
`mtp`（投机草稿与已接受 token）、`schedule`（状态机）。`is_finished()` 的判定很干脆（状态落在
`FINISHED_STOPPED` 及之后即为真，`csrc/engine/sequence.hpp:30-41`），整条链路都依赖它：调度器
据此把序列挪出 `running`，`build_request_outputs` 据此填 `finished`。

### `SchedulerOutputs`：一步的清单，不是一步的数据

```text
csrc/engine/scheduler.hpp:44-79
```

```cpp
struct SchedulerOutputs {
    SchedulerOutputs(std::vector<SequencePtr> &&scheduled_seqs, bool prompt_run, int num_batched_tokens,
        std::vector<SequencePtr> &&finished_seqs, std::vector<SequencePtr> &&ignored_seqs, std::vector<int> &&seqlens_q,
        int num_cached_tokens_gpu, const std::vector<int> &clone_states, const std::vector<int> &clone_blocks,
        const std::vector<int> &zero_states)
        : scheduled_seqs(std::move(scheduled_seqs)), prompt_run(prompt_run), num_batched_tokens(num_batched_tokens),
          finished_seqs(std::move(finished_seqs)), ignored_seqs(std::move(ignored_seqs)), seqlens_q(std::move(seqlens_q)),
          sum_seqlen_qxk(0), max_seqlen_k(0), min_seqlen_k(0), attn_tflops(0), total_tflops(0),
          num_cached_tokens_gpu(num_cached_tokens_gpu), clone_states(clone_states), clone_blocks(clone_blocks), zero_states(zero_states) {}

    bool is_empty() const { return scheduled_seqs.empty(); }
    bool has_clone_or_zero() const { return !clone_states.empty() || !clone_blocks.empty() || !zero_states.empty(); }

    std::vector<SequencePtr> scheduled_seqs;
    bool prompt_run;
    int num_batched_tokens;
    std::vector<SequencePtr> finished_seqs;
    std::vector<SequencePtr> ignored_seqs;
    // optimistic estimation in async-scheduling varlen case
    std::vector<int> seqlens_q;
    // …
};
```

三个不变量值得记牢：

1. `scheduled_seqs[i]` 与 `seqlens_q[i]` 一一对应，`seqlens_q[i]` 是**本步给第 i 个序列喂多少
   token**（prefill 是 prompt 块长，decode 是 1 加参与验证的草稿数）。
2. `num_batched_tokens` 被 `scheduler.hpp:723-725` 的 `TORCH_CHECK` 挡在 `max_num_batched_tokens`
   以内；prefill 步按 `cp_align` **向上对齐**累加（`scheduler.hpp:560`，decode 步直接累加），所以
   "它等于 `sum(seqlens_q)`"只在 CP 关闭（`cp_align == 1`）时成立。
3. `clone_states` / `clone_blocks` / `zero_states` 是**借用**调度器内部 vector 的零拷贝视图，
   下一次 `schedule()` 会清空复用（`csrc/engine/pybind_scheduler.cpp:40-58` 的注释："须在此之前
   消费完，禁止跨 step 持有"）。

### `InputMetadata`：摊平后的张量集合

`SchedulerOutputs` 是"给谁跑多少"，`InputMetadata` 是"张量长什么样"。两者之间隔着
`prepare_tensor_input_v4.cpp`：C++ 按块表把每个序列的 query/key 长度展开成 `cu_seqlens_q`、
`block_tables`、`slot_mapping`，Python 侧只做一次 dataclass 包装。

```text
deepinfer/model_executor/input_metadata/input_metadata.py:27-39
```

```python
@dataclass
class InputMetadata:
    """Fields and methods shared by all InputMetadata variants."""

    # Prefill / Decoding

    is_prompt: bool

    input_ids: torch.Tensor
    """Original varlen token ids for embedding; retains the full sequence layout in CP/YoCo views."""
    positions: torch.Tensor | None
    """Position ids in the uncompressed sequence.
    Shape: [total_q] ([cp_mirror_len] after CP-mirror)."""
```

注意 `positions` 的形状注释：`[total_q]`。CP 关闭时 `total_q` 就是 `sum(seqlens_q)`，与
`SchedulerOutputs.num_batched_tokens` 是同一个数字；CP 打开时后者是对齐后的**预算**、前者是真实
行数（`deepinfer/worker/worker.py:118` 对 prefill 显式用 `sum(seqlen_q)` 当 `total_q`）。两套数
一旦对不上，先怀疑 CP 对齐——这是排查 CP 形状问题的第一把钥匙。

### `RequestOutput`：一个 token 一张卡

`RequestOutput` 是纯 POD（`csrc/engine/outputs.hpp:18-41`）：`request_id`、`prompt_len`、
`token_id`、`finish_reason`、`finished`、`num_output_tokens`、`token_logprobs`、`top_logprobs`、
`top_token_ids`、`draft_tok`、`accept_tok`、`confidence_score`。它是**增量**的——一个 token 一条：
`finished=True` 只表示"这一个 token 让请求结束了"，`finish_reason` 取自 `get_finished_reason`
（`csrc/engine/sequence.hpp:48-66`）。

## 三、主流程逐步拆解

### 第 1 站：`LLM.generate` 拆请求

`generate`（`deepinfer/entrypoints/llm.py:90`）先做三件事：prompt 与 `prompt_token_ids` 至少给
一个且长度一致、`sampling_params` 缺省时用 `SamplingParams()`（默认 `max_tokens=16`）、单条
prompt 包成列表（`deepinfer/entrypoints/llm.py:119-129`）。然后在循环里逐条 `_add_request` 并
进入 `_run_engine`（`deepinfer/entrypoints/llm.py:131-144`）。**所有请求一次性全部加进引擎**，
离线场景没有"边生成边加请求"的入口——这是第 6 节排队行为的前提。

### 第 2 站：`_add_request` 分词与编号

```text
deepinfer/entrypoints/llm.py:146-168
```

```python
    def _add_request(
        self,
        prompt: str | None,
        sampling_params: SamplingParams,
        prompt_token_ids: list[int] | np.ndarray[np.int32] | None = None,
        multi_modal_data: dict | None = None,
    ) -> Sequence:
        sampling_params = copy.deepcopy(sampling_params)
        request_id = str(next(self.request_counter))
        if prompt_token_ids is None:
            if prompt is None:
                raise ValueError("prompt and prompt_token_ids cannot both be None")
            prompt_token_ids = self.llm_engine.tokenizer.encode(prompt)
        prompt_token_ids = np.asarray(prompt_token_ids, dtype=np.int32)
        if multi_modal_data is None and self.llm_engine.multi_modal_processor is not None:
            multi_modal_data = dict(image_bytes=[], image_sizes=[])
        return self.llm_engine.add_request(
            user_id="0",  # HACK 随便加一个 user_id
            request_id=request_id,
            sampling_params=sampling_params,
            prompt_token_ids=prompt_token_ids,
            multi_modal_data=multi_modal_data,
        )
```

三件事在这里定死：`request_id` 是 `Counter` 的十进制字符串（`0`、`1`、`2`…），所以
`_run_engine` 能用 `sorted(outputs, key=int)` 还原输入顺序；prompt 在这里就被 tokenize，
引擎内部只认 `np.int32` 数组；`multi_modal_processor` 存在时即使没有图片也塞一个空 `dict`，
让多模态路径的代码形状统一。

### 第 3 站：`LLMEngine.add_request` 造 `Sequence` 并入队

`add_request` 是本章最长的函数（`deepinfer/engine/llm_engine.py:495-657`，带
`@cpu_timer.record("add_request")`）。它做 token 合法性校验、构造 `Sequence`、决定是否入队
（`deepinfer/engine/llm_engine.py:604-625`、`deepinfer/engine/llm_engine.py:642-657`）。

```text
deepinfer/engine/llm_engine.py:642-657
```

```python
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

`Scheduler.add_sequence` 只做三件事（`csrc/engine/scheduler.hpp:146-154`）：盖到达时间戳、
为输出 token 预留容量、`waiting.push_back`。**请求真正开始跑，要等下一次 `schedule()`。**

token 校验有个容易忽略的静默路径（`deepinfer/engine/llm_engine.py:604-613`）：越界 token 不抛
异常，而是 `return None` 把请求丢掉，`generate` 里那条请求永远拿不到输出。这是第 9 节
"错误路径"的第一条。

### 第 4 站：`step()` 的一步

```text
deepinfer/engine/llm_engine.py:889-978
```

`step()` 的骨架是"调度 → 少数补丁 → 执行 → 返回"。核心只有四行：

```text
deepinfer/engine/llm_engine.py:910-916
```

```python
        with cpu_timer.record("schedule"):
            seq_metadata_list: list[SequenceMetadata]
            scheduler_outputs: SchedulerOutputs
            with cpu_timer.record("schedule:cpp"):
                seq_metadata_list, scheduler_outputs = self.scheduler.schedule(
                    self.sequence_metadata_pool
                )  # Will also free the finished sequence groups.
```

`schedule` 返回一个元组：`SequenceMetadata` 列表（Python 侧对象视图）与 `SchedulerOutputs`
（清单本体）。两者都来自 C++，前者从 `SequenceMetadataPool` 借出、用完必须归还
（`csrc/engine/pybind_scheduler.cpp:103-105`）。

中间还有三段容易忽略的补丁：`has_clone_or_zero()` 为真时先做 state/block 的克隆与清零
（`deepinfer/engine/llm_engine.py:917-929`）；`post_schedule` 是给 PD 分离子类留的钩子
（`:837`）；多模态请求在这一步取图、失败时 abort（`:958-964`）。最后落到执行并返回
`np.ndarray[np.uint64]`——**一堆指向 `RequestOutput` 的裸指针**，不是对象列表（`:970-978`）；
这些对象由 `RequestOutputPool` 管理、下一次 `step()` 就被释放（`:890-900`）。

### 第 5 站：C++ 调度器组批

跨过语言边界后，`schedule()` 先调 `_schedule()` 选序列，再把选中的序列摊成元数据：

```text
csrc/engine/scheduler.hpp:715-738
```

```cpp
    py::tuple schedule(SequenceMetadataPool *sequence_metadata_pool) {
        if (engine_type != EngineType::COMPLETION && !_prefill_inflight.empty()) {
            _schedule_zos_prologue();
        }

        auto p_scheduler_outputs = _schedule();
        auto &scheduler_outputs = *p_scheduler_outputs;

        TORCH_CHECK(scheduler_outputs.num_batched_tokens <= max_num_batched_tokens,
            "调度的请求 token 数量超过了 max_num_batched_tokens, 不应该", "max_num_batched_tokens: ", max_num_batched_tokens,
            " scheduler_outputs.num_batched_tokens: ", scheduler_outputs.num_batched_tokens);

        schedule_counter += 1;
        if (scheduler_outputs.prompt_run) {
            decode_step = 0;
        } else {
            running = scheduler_outputs.scheduled_seqs;
            decode_step += 1;
```

`decode_step` 的语义在这里暴露：它是"距上一次 prefill 过了多少个 decode 步"，被 NORMAL 引擎
用作何时再尝试 prefill 的计时器（`csrc/engine/scheduler.hpp:320-392` 的投票逻辑）。读链路只需
记住：**prompt 步清零，decode 步加一**。第二步是把每个序列展开成 `SequenceMetadata`
（`csrc/engine/scheduler.hpp:744-771`）：`seqlen_q` 来自 `SchedulerOutputs.seqlens_q[i]`，
`seqlen_k = 已缓存 + 在途 + 本步 query`。这个式子是整个引擎的长度账本，`seqlen_q × seqlen_k`
的累加和 `sum_seqlen_qxk` 被 `FlopsEstimator` 用来估耗时。元数据从对象池分配，最后与
`SchedulerOutputs` 一起打包返回（`csrc/engine/scheduler.hpp:781`）。

### 第 6 站：`Worker.execute_model_step`

```text
deepinfer/worker/worker.py:114-149
```

```python
        # 1. forward curr step
        total_q = None
        correction: _SeqlensCorrection | None = None
        if self.is_driver_worker and not is_placeholder:
            total_q = sum(seq.seqlen_q for seq in seq_metadata_list) if is_prompt else scheduler_outputs.num_batched_tokens
            if not is_prompt:
                correction = self._correct_seqlens_qk(seq_metadata_list, total_q)

        metadata_zos = correction.metadata_zos if correction is not None else None
        if not is_placeholder:
            main_model_output = self.model_runner.execute_main_model(
                seq_metadata_list, self.gpu_cache, metadata_zos=metadata_zos, total_q=total_q
            )
        else:
            seq_metadata_list = [self.model_runner._placeholder_seq_metadata(is_prompt)]
            main_model_output = self.model_runner.execute_main_model(seq_metadata_list, self.gpu_cache, metadata_zos=metadata_zos)

        graph_size = main_model_output.graph_size
        # …
        # 2. post process prev step
        request_outputs = self._post_process_step(self.prev_step_state)

        # 3. sample curr step（先用 kernel 写回的 seqlens_q 修正 CPU 侧元数据）
        if correction is not None:
```

`is_placeholder` 分支就是"占位步"的实现：没有真实序列时用一条 dummy `SequenceMetadata`
顶替（`deepinfer/worker/model_runner.py:397-414`），让 CUDA Graph 的形状与步型保持一致。
这段代码的顺序值得画重点：**先 forward 当前步，再 post-process 上一步**——这就是零开销调度
（ZOS）的全部秘密，其余都是这个顺序的配套。

### 第 7 站：`ModelRunner` 的 forward 与 sample

```text
deepinfer/worker/model_runner.py:317-345
```

```python
    @torch.inference_mode()
    def execute_main_model(
        self,
        seq_metadata_list: list[SequenceMetadata] | None,
        kv_caches: GPUCacheInterface,
        metadata_zos: MetadataZOS | None = None,
        total_q: int | None = None,
    ) -> MainModelOutput:
        """Run the main model forward pass (prepare input, launch forward).

        IMPORTANT: This function must NOT contain any cuda synchronize.
        """
        input_metadata, total_q, run_cuda_graph, cuda_graph_used, graph_size = self._prepare_input(seq_metadata_list, metadata_zos, total_q)

        with (
            cpu_timer.record("launch_forward", record_name=f"launch_forward_N{input_metadata.num_reqs}_B{total_q}"),
            cuda_timer.record("device_forward", scale=1),
            forbid_cuda_sync(),
        ):
            if run_cuda_graph:
                model_output = self.cuda_graph_runner.replay(cuda_graph_used)
            else:
                model_output = self.model(kv_caches=kv_caches, input_metadata=input_metadata)

        return MainModelOutput(
            model_output=model_output,
            input_metadata=input_metadata,
            graph_size=graph_size,
        )
```

`IMPORTANT: This function must NOT contain any cuda synchronize.` 不是客套话：
`forbid_cuda_sync()` 会在真的同步时抛错。这一层被设计成"下发任务就返回"，任何同步都会把 CPU
与 GPU 串行化，而 ZOS 的收益正来自"下发完立刻去干别的"。采样紧跟其后，同样只下发不同步
（`deepinfer/worker/model_runner.py:347-380`）：`prepare_sampler_inputs` 造采样输入，`self.model.sample(...)`
返回 `SamplerOutput`，全程在 `forbid_cuda_sync()` 里。

### 第 8 站：`_process_model_outputs` 把 token 写回

`_process_model_outputs`（`deepinfer/engine/llm_engine.py:716`）是整条链路上唯一允许碰 CPU 侧
序列状态的地方，顺序不能换：

```text
deepinfer/engine/llm_engine.py:746-761
```

```python
        with cpu_timer.record("process_MTPInfo"), torch.inference_mode():
            process_MTPInfo(
                scheduler_outputs,
                envs.DEEPINFER_USE_NEXTN_DECODE > 0,
                next_n_token_ids,
                next_n_token_confidence_rates,
            )

        # 更新 scheduler 里的 request 的状态
        with cpu_timer.record("scheduler_process_outputs"), torch.inference_mode():
            first_token_latencies, pushed_tokens_before_finish = self.scheduler.process_outputs(
                scheduler_outputs,
                accepted_token_ids,
                output_token_ids,
                output.so_status,
            )
```

`scheduler.process_outputs`（`csrc/engine/scheduler.hpp:958`）做四件事：推进 `cache.num_tokens`、
把 token 追加进 `Sequence`、调 `_check_stop` 判停、标结束状态。`pushed_tokens_before_finish` 是
"该序列结束前实际 push 了几个 token"——一条序列本步可能产出多个 token（投机通过多个草稿），
只有到停止点为止的那些该出现在 `RequestOutput` 里。
然后才构建对外输出：`_process_model_outputs` 在 `deepinfer/engine/llm_engine.py:772` 调
`build_request_outputs`（`csrc/engine/outputs.hpp:94`）分配 `RequestOutput` 并填字段，遍历两类
序列：`scheduled_seqs`（本步被调度，每个产出的 token 一条）与 `ignored_seqs`（被丢弃的，一条
`finished=True` 的收尾卡）；**不遍历** `finished_seqs`——它们不再产 token，只等着被释放。

### 第 9 站：`LLM._run_engine` 收尾

```text
deepinfer/entrypoints/llm.py:176-192
```

```python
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
        request_ids = sorted(outputs, key=int)
        results: list[list[RequestOutput] | str] = [outputs[i] for i in request_ids]
        if self.decode_sequence:
            results = [self.llm_engine.tokenizer.decode([x.token_id for x in output]) for output in results]
```

三行关键：`RequestOutput.clone` 必须做（池对象下一步就被回收，这正是延迟释放 `DeferredRelease`
的副作用）；
`if not unfinished: break` 让循环在"最后的输出已被 flush 出来"之后才退出；`decode_sequence`
为真时把 token 列表交给 tokenizer 解码成字符串。循环里那个三元表达式容易被忽略：当
`has_unfinished_requests()` 为假时不再 `step()`，而是 `flush_inflight_reqs()`——ZOS 下最后一步的
post-process 还挂在 `prev_step_state` 里，必须单独排干。

## 四、跨语言边界：谁在 Python，谁在 C++

![图 3-2 跨语言边界：谁在 Python，谁在 C++](img/fig-2-boundary.svg)

图 3-2 把边界画成两条水平带：上面是 offline 进程里的 Python 对象，下面是 `deepinfer._C.engine` 里的
C++ 结构，箭头就是跨语言调用（`process_MTPInfo` 的调用方是第 8 站的 `_process_model_outputs`）。
规则：**要"看全部请求"才能决定的事在 C++**（组批、块分配、输出构建），**要"看一个张量"的事在 Python**。

| 维度 | `SchedulerOutputs` | `InputMetadata` |
|---|---|---|
| 语言 | C++ `struct`（`csrc/engine/scheduler.hpp:44`） | Python `dataclass`（`deepinfer/model_executor/input_metadata/input_metadata.py:27`） |
| 内容 | 请求清单：`SequencePtr`、`seqlens_q`、`num_batched_tokens`、结束/忽略列表 | 张量集合：`input_ids`、`positions`、`cu_seqlens_q/k`、`block_tables`、`slot_mapping` |
| 粒度 | 每个请求一个元素 | 每个 query token 一个元素（`total_q`） |
| 生命周期 | 一个调度步；clone 视图禁止跨步持有 | 一次 forward；Graph 场景复用 `input_metadata_device` |
| 生产者 | `Scheduler.schedule` | `ModelRunner._prepare_input` → `prepare_tensor_input_v4.cpp` |
| 消费者 | `LLMEngine`、`Worker`、`build_request_outputs`、`process_outputs` | 模型 `forward`、`prepare_sampler_inputs` |
| 出错的表征 | `num_batched_tokens` 超限被 `TORCH_CHECK` 拦下 | 形状不匹配在 kernel 里炸（`total_q` 对不上） |

这张表解释了一个常见困惑：为什么 `SchedulerOutputs` 里能直接拿 `SequencePtr`，而 `InputMetadata`
里只有张量？前者是"决策结果"，要指回请求本体；后者是"执行输入"，必须与请求对象解耦，才能被
CUDA Graph 复用、被 CP 广播（`deepinfer/worker/model_runner.py:224-238` 的 `_prepare_input_follower`）。

## 五、一个具体规模算例：prompt 512 + 输出 64

把前面的规则变成算术。固定条件：

| 参数 | 取值 | 为什么 |
|---|---|---|
| prompt | 512 token | 便于心算 |
| `SamplingParams` | `temperature=0`、`max_tokens=64`、`ignore_eos=True` | 关掉随机性与 EOS，步数确定 |
| `max_model_len` | 2048 | 非 chunked prefill 时 `max_num_batched_tokens` 必须不小于它 |
| `max_num_batched_tokens` | 2048 | 一步最多喂 2048 个 query token |
| `max_num_seqs` | 4 | 同时最多 4 条序列在 `running` |
| `chunked_prefill` | `False` | 512 < 2048，本来也不会分块 |
| `DEEPINFER_USE_NEXTN_DECODE` | `0` | 关掉投机：一步一个 token，账最好算 |
| `DEEPINFER_ZERO_OVERHEAD_SCHEDULING` | `0` | 关掉 ZOS：本步输出本步处理，账本不跨步 |

三条规则：`prompt_limit` 取 `min(max_model_len, max_num_batched_tokens)`（`csrc/engine/scheduler.hpp:123`），
本例为 2048，512 的 prompt 不被拒也不被切；一个 prefill（预填充）步最多接纳
`max_num_seqs - running.size()` 个新 prompt（`csrc/engine/scheduler.hpp:486`），并为每条被调度序列
产出 **1 个** token（最后一个 prompt 位置）。

单请求账本：

| 步 | 类型 | `seqlens_q` | `num_batched_tokens` | 本步末尾累计 token |
|---|---|---|---|---|
| 1 | prefill | 512 | 512 | 1 |
| 2 | decode | 1 | 1 | 2 |
| … | decode | 1 | 1 | … |
| 64 | decode | 1 | 1 | 64 → `FINISHED_LENGTH_CAPPED` |

于是：**调度步 64 次**（1 prefill + 63 decode）；`_process_model_outputs` 调用 64 次（每步一次）；
`RequestOutput` 64 张（每步 1 张）；`_run_engine` 里 `outputs["0"]` 长 64；`decode_sequence=True`
时被拼成 1 个字符串返回。

6 个相同请求、4 个槽位（图 3-3）：

![图 3-3 6 个请求、4 个槽位：135 步的排队时间轴](img/fig-3-batches.svg)

| 步区间 | 内容 | 每步 token | `RequestOutput` |
|---|---|---|---|
| 1 | prefill `req#0..#3`，4×512 = 2048 | 4 | 4 |
| 2–64 | decode 4 条，63 步 | 4 | 4/步 → 252 |
| 65–71 | 占位步（`running` 空、`waiting` 有活、未到投票点） | 0 | 0 |
| 72 | prefill `req#4..#5`，2×512 = 1024 | 2 | 2 |
| 73–135 | decode 2 条，63 步 | 2 | 2/步 → 126 |

合计 135 步 = 2 prefill + 126 decode + 7 占位；`RequestOutput` = 4×64 + 2×64 = 384 张；
`_process_model_outputs` 135 次（占位步里 `output` 为 `None`，照样过一次）。

那 7 个占位步怎么来的？`running` 在第 64 步之后变空，但 `waiting` 还有两条，所以
`has_unfinished_requests()` 仍为真；而 NORMAL 引擎**不会每步都尝试 prefill**，只在投票点才试
（`csrc/engine/scheduler.hpp:353-357`）。投票读的是**当前** `decode_step`，而它在 `schedule()`
末尾才 `+1`（`csrc/engine/scheduler.hpp:728-732`），所以第 k 步投票看到的是 `k-2`：第 65 步投 63、
第 66 步投 64、…、第 71 步投 69，这 7 步都走 decode 分支组出空批；第 72 步投 70 命中 ALL 点，
`_has_prefill_waiting()` 为真，才重新 prefill。

（`decode_step=0` 也是 ALL 点：第 2 步就会投一次票，但 4 个槽位全满，`_schedule_prefill` 直接 `break` 返空。）

两个必须说清的口径：

- 账本按 **ZOS 关闭**计算。开 ZOS 时判停晚一步：第 64 步的 64 个 token 要到第 65 步才写回，那 4 条
  序列在第 65 步仍被排进一个 decode 步（白跑一次 forward），占位窗口后移成 66–71 共 6 步。总数仍是
  135 步，组成变成 2 prefill + 127 decode + 6 占位；收尾多一次 `flush_inflight_reqs()`
  （`deepinfer/entrypoints/llm.py:180`）。要逐字对上账本，请设 `DEEPINFER_ZERO_OVERHEAD_SCHEDULING=0`。
- 账本按 `nextn=0` 计算。默认 `DEEPINFER_USE_NEXTN_DECODE=5` 时一个 decode 步验证 1+5 个位置，
  实际接受几个取决于草稿命中率，decode 步数会明显少于 63。

## 六、流式、批处理与 `RequestOutput` 的产生时机

**排队怎么发生。** 所有请求在 `generate` 的循环里一次性入队，`Scheduler.add_sequence` 只做
`waiting.push_back`。谁能跑由 `_schedule_prefill` 的三个约束决定：队头 `schedule.schedulable`（`csrc/engine/scheduler.hpp:414-416`）、
`num_curr_seqs + 1 <= max_num_seqs`（`:486-495`）、剩余 token 预算（`:515-517`）。
所以是**严格 FIFO + 槽位/预算双闸门**：先到先跑，跑完腾槽位，后面的才能进来。

**`RequestOutput` 什么时候产生。** 只在 `build_request_outputs` 里产生，而它只被
`_process_model_outputs` 调用，后者每步一次。所以节奏是"一步一批，每批里每个产 token 的序列
一张卡"；**没有 token 产出的步不产生 `RequestOutput`**（占位步、chunked prefill 的非末块都算）。

**为什么说是"流式"。** 引擎内部逐 token 增量交付：第 1 个 token 在 prefill 步就出来了，
`first_token_latencies` 正是这么算的（`csrc/engine/scheduler.hpp:1098-1103`）。但
`LLM.generate` 调用方拿到的不是流式 API——`_run_engine` 循环到全部请求结束才 `return`。

**批处理的两层。** 第一层静态：`generate` 把所有 prompt 塞进同一个引擎，由调度器自己拼批；第二层
动态：连续批处理让"新请求进、旧请求出"发生在两次 `schedule()` 之间。第 7 章会讲三个队列的互换。

## 七、abort 路径

离线入口没有暴露 abort：`LLM` 上找不到 `abort` 方法。取消能力在 `LLMEngine`
（`deepinfer/engine/llm_engine.py:659`），仓库内部只有多模态失败时用它（`:961-964`）。

```text
deepinfer/engine/llm_engine.py:674-685
```

```python
        assert isinstance(request_id, (str, dict, set, list, tuple)), f"invalid request_id type: {type(request_id)}"
        request_id = [request_id] if isinstance(request_id, str) else list(request_id)

        if request_id and any(seq.request_id in request_id for seq in self.scheduler.prefill_inflight):
            # Finish local KV/state writes before aborting and returning image buffers.
            self.flush_inflight_reqs()
        seqs = self.scheduler.abort_sequence(request_id)
        if self.multi_modal_processor is not None:
            self.multi_modal_processor.abort(request_id)
            for seq in seqs:  # 真正取消的 seq 归还未消费完的共享池块
                free_multi_modal_pool_handles(seq.multi_modal_data)
        return len(seqs), sum(seq.get_len() for seq in seqs)
```

三步：先排干在途 prefill（ZOS 下 KV 写入可能还没落完，此时释放块会踩到正在写的 kernel），
再让 C++ 标状态，最后归还多模态共享池的块。C++ 侧不立刻释放任何东西，只改状态：

```text
csrc/engine/scheduler.hpp:156-179
```

```cpp
    std::vector<SequencePtr> abort_sequence(std::vector<std::string> &request_ids) {
        for (auto &seq : _prefill_inflight) {
            TORCH_CHECK(std::find(request_ids.begin(), request_ids.end(), seq->request.request_id) == request_ids.end(),
                "Flush in-flight prefill before aborting request ", seq->request.request_id);
        }
        std::vector<SequencePtr> abort_seqs;
        // 多模态处理失败的 seq 会带着 schedule.schedulable=false 滞留在 waiting，两个队列都要扫。
        auto abort_in_queue = [&](auto &queue, auto &request_id) {
            for (auto &seq : queue) {
                if (seq->request.request_id == request_id && !seq->is_finished()) {
                    // NOTE: We do NOT abort in PE, so we don't need to maintain
                    // store ids of aborted seqs to release in scheduler.
                    seq->schedule.status = SequenceStatus::FINISHED_ABORTED;
                    num_aborted += 1;
                    abort_seqs.push_back(seq);
                }
            }
        };
        for (auto &request_id : request_ids) {
            abort_in_queue(running, request_id);
            abort_in_queue(waiting, request_id);
        }
        return abort_seqs;
    }
```

被标死的序列在**下一次调度**里被捡出来：`waiting` 里的进 `ignored_seqs`
（`csrc/engine/scheduler.hpp:405-412`），`running` 里的进 `finished_seqs`
（`csrc/engine/scheduler.hpp:798-808`），当步仍在 scheduled 列表里的被 `process_outputs` 跳过
（`csrc/engine/scheduler.hpp:1003-1013`）。`ignored_seqs` 会在 `build_request_outputs` 末尾补一张
收尾卡（`csrc/engine/outputs.hpp:297-304`）：`finished=True`、`finish_reason="abort"`、logprob 是
哨兵值。**被 abort 的请求不是"没有输出"，而是"以异常收尾"**。真正的 KV 释放发生在
`pre_sampler_sync` → `finalize_seq` → `Scheduler.free_seq`（`deepinfer/engine/llm_engine.py:859-881`、
`csrc/engine/scheduler.hpp:793-796`）。

## 八、实现细节与设计取舍

**1. 为什么 `step()` 返回裸指针数组。** `RequestOutput` 一个 token 一张，512 输出 × 256 并发就是
十几万对象/秒，Python 对象分配会成为瓶颈。池化加指针数组把每步的分配降到零
（`csrc/engine/outputs.hpp:45-80`），代价是调用方必须 `clone` 才能持有。

**2. 为什么 clone 视图借用而非拷贝。** `clone_states`/`clone_blocks` 只在 fork 序列时非空，平时
是空数组；零拷贝 numpy 视图避免每步构造三个 Python list，代价是生命周期约束。

**3. 为什么先 forward 再 post-process。** post-process 要等采样 kernel 结束
（`deepinfer/worker/worker.py:281-283` 的 `sample_end_evt.synchronize()`），这段等待正好用来下发
下一步的 forward。顺序换过来，CPU 就在等 GPU。

**4. 为什么 `process_outputs` 必须在 `build_request_outputs` 之前。** 前者改 C++ 侧序列状态
（追加 token、判停），后者读这些状态填 `finished`、`num_output_tokens`。顺序反了，输出会少一个
token 或早一步报 `finished`。

**5. 为什么 `decode_step` 放在 C++。** 它是步型投票的输入，而投票要走 DP all-reduce
（`csrc/engine/scheduler.hpp:186-210`）。放在 C++ 里，计数与投票在同一调用栈内，不必每步跨语言
同步状态。

## 九、边界、并发与错误路径

- **token 非法**：`add_request` 返回 `None`，请求没进引擎（`deepinfer/engine/llm_engine.py:604-613`）。
  `generate` 不报错，那条请求在 `outputs` 里缺席——只对已有 key 排序，缺 id 不占位。
- **prompt 超长**：`_schedule_prefill` 里 `seqlen > prompt_limit` 直接标 `FINISHED_IGNORED`
  （`csrc/engine/scheduler.hpp:424-430`），`finish_reason` 为 `prompt_length_exceeded`；块不够时
  `AllocStatus::NEVER` 走同一路径，`LATER` 则 `break` 让整队等。
- **KV 水位到顶**：`_schedule_decode` 里 `can_allocate_single_nolock()` 失败会抢占。默认
  `stop_preempted_request=True`，被抢占的序列直接 `FINISHED_PREEMPTED`
  （`insufficient_system_resource`），不做重算；`SchedulerConfig._verify_args` 用断言把"关掉这个
  开关"堵死（`deepinfer/config.py:222-224`）。
- **占位步**：`running` 空而 `waiting` 非空时出现（第 5 节的 7 步），`execute_model_step` 走
  `is_placeholder` 分支，`_process_model_outputs` 收到 `output=None` 并用 `SamplerOutput()` 顶替
  （`deepinfer/engine/llm_engine.py:722`、`deepinfer/engine/llm_engine.py:1006`）。
- **ZOS 收尾**：`_run_engine` 用 `flush_inflight_reqs()` 排干最后一步
  （`deepinfer/engine/llm_engine.py:996-1001`），否则最后一个 token 会丢。
- **多 rank**：`has_unfinished_requests` 在 DP size > 1 时做一次 `all_reduce(MAX)`
  （`deepinfer/engine/llm_engine.py:694-708`），让所有 rank 同进同退；CP rank 不构造 `LLMEngine`，
  只跟 driver 广播的 `InputMetadata` 走。
- **错误冒泡**：C++ 一律 `TORCH_CHECK`，到 Python 变 `RuntimeError`；只有多模态失败与 SO 失败
  被转成序列状态而不是异常。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `deepinfer/entrypoints/llm.py` | 200 行 | `LLM`（23）、`generate`（90）、`_add_request`（146）、`_run_engine`（170） |
| `deepinfer/engine/llm_engine.py` | 1050 行 | `DeferredRelease`（68）、`LLMEngine`（131）、`add_request`（495）、`abort_request`（659）、`_process_model_outputs`（716）、`pre_sampler_sync`（859）、`step`（889）、`post_process`（1003） |
| `deepinfer/worker/worker.py` | 304 行 | `Worker`（52）、`execute_model_step`（90）、`_post_process_step`（267）、`flush_inflight_reqs`（295） |
| `deepinfer/worker/model_runner.py` | 690 行 | `ModelRunner`（55）、`_prepare_input`（156）、`execute_main_model`（318）、`execute_sample`（347）、`post_process`（381） |
| `csrc/engine/scheduler.hpp` | 1431 行 | `SchedulerOutputs`（44）、`Scheduler`（81）、`abort_sequence`（156）、`_schedule`（320）、`_schedule_prefill`（396）、`_schedule_decode`（603）、`schedule`（715）、`process_outputs`（958） |
| `csrc/engine/sequence.hpp` | 425 行 | `SequenceStatus`（30）、`Sequence`（276）、`SequenceMetadata`（329） |
| `csrc/engine/outputs.hpp` | 308 行 | `RequestOutput`（18）、`RequestOutputPool`（45）、`build_request_outputs`（94） |
| `deepinfer/model_executor/input_metadata/input_metadata.py` | 612 行 | `InputMetadata`（27）、`InputMetadataV4`（256） |

## 常见误读

**误读 1：`LLM.generate` 就是推理入口。** 实际是三层：`LLM`（分词/收集）、`LLMEngine`（调度与
输出处理）、`Worker`/`ModelRunner`（执行）；`generate` 里没有一行模型代码。

**误读 2：`step()` 返回 `list[RequestOutput]`。** 返回的是 `np.ndarray[np.uint64]` 指针数组，
对象在 `RequestOutputPool` 里，下一步就被回收。

**误读 3：`SchedulerOutputs` 里带着张量。** 它只有指针与标量；张量在 `InputMetadata` 里，由
`prepare_tensor_input_v4.cpp` 现摊。

**误读 4：prefill 步只做 forward、不采样。** prefill 步会采样并产出第 1 个 token，这正是
`first_token_latencies` 能算出来的原因。

**误读 5：请求一入队就开始跑。** `add_sequence` 只 `push_back` 到 `waiting`，要等下一次
`schedule()` 且满足槽位/预算双闸门。

## 自测

**1.** 一次 `step()` 里 `_process_model_outputs` 和 `build_request_outputs` 谁先执行？为什么？

<details><summary>答案</summary>

`process_outputs` 先（`llm_engine.py:756`），`build_request_outputs` 后（`llm_engine.py:772`）。
前者把 token 写回 C++ 的 `Sequence` 并判停，后者读序列状态填 `finished`/`num_output_tokens`；
顺序反了会读到旧状态。
</details>

**2.** prompt 512、输出 64、`chunked_prefill=False`、`max_num_batched_tokens=2048`、`nextn=0`、
ZOS 关闭，单请求要走几个 prefill 步、几个 decode 步、几张 `RequestOutput`？

<details><summary>答案</summary>

1 个 prefill（512 < 2048，不分块）+ 63 个 decode；prefill 步产第 1 个 token，之后 63 步各 1 个，
共 64 步、64 张 `RequestOutput`、64 次 `_process_model_outputs`。
</details>

**3.** 6 个同样的请求、`max_num_seqs=4`，为什么第 65–71 步什么都不产出、第 72 步才开始第二批？

<details><summary>答案</summary>

第一批 4 条在第 64 步结束、`running` 变空，但 `waiting` 还有 2 条，循环不结束。投票读的是**当前**
`decode_step`，它却在 `schedule()` 末尾才 +1：第 65 步投 63、…、第 71 步投 69（共 7 个占位步），
第 72 步投 70 才命中 ALL 点；未命中的步走 decode 分支组出空批，用 dummy metadata 空跑。
</details>

**4.** 为什么 `LLM._run_engine` 一定要 `RequestOutput.clone(raw_output)`？

<details><summary>答案</summary>

`step()` 返回池内对象的指针数组，`DeferredRelease` 在下一次 `pre_sampler_sync` 时调用
`request_output_pool.release` 回收（`llm_engine.py:93-109`）。不 clone 就会读到已释放内存。
</details>

**5.** 一个请求被 `abort_request` 之后，调用方最终看到什么？

<details><summary>答案</summary>

下一轮调度把它从 `waiting`/`running` 摘进 `ignored_seqs`/`finished_seqs`；
`build_request_outputs` 为 `ignored_seqs` 补一张 `finished=True`、`finish_reason="abort"` 的
`RequestOutput`，logprob 为哨兵值。KV 块由 `pre_sampler_sync → finalize_seq →
Scheduler.free_seq` 释放。
</details>

**6.** `SchedulerOutputs.num_batched_tokens` 与 `InputMetadata` 的哪个量相等？CP 打开时还相等吗？

<details><summary>答案</summary>

CP 关闭时等于 `sum(seqlens_q)`，也就是 `InputMetadata.total_q`（`input_metadata.py:47-49`）。CP
打开时 `num_batched_tokens` 是按 `cp_align` 对齐后的预算（`scheduler.hpp:560`），`total_q` 是真实
行数，两者不再相等。
</details>


## 延伸阅读

- `doc/inference_deployment_qa.md`：官方对"生产部署时链路如何拆"的问答，可与本章对照读。
- `deepinfer/_C/engine.pyi`：C++ 对 Python 的全部可见接口；对照 vLLM 的 `scheduler.py` 能看出
  哪些是为 C++ 调度器改写的（`schedule()` 返回元组、输出池化）。
- 全课程译名与释义统一见 [术语表](../../notes/glossary.md)（本章术语只收链路必需的 11 个）。
