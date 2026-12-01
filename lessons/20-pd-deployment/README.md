# 第 20 章：PD 分离与部署

第 19 章把多模态的 VE（Vision Encoder）走完了。这一章换一个视角：**同一个引擎，能不能只做
prefill，或者只做 decode**。生产系统把这两件事拆到不同实例上，因为它们的资源曲线几乎相反：
prefill 是 compute-bound 的大矩阵乘，一次吃几千个 token；decode 是 memory-bound 的逐 token
前向，每步只算一个 token 却要读全部权重与整条 KV cache。塞进同一个批里，两边的资源都没法
按需伸缩。

DeepInfer 的代码为这种拆法**留了位置**：`EngineType` 有三个值，`LLMEngine` 有一组名为
`*_pd_split`、`pe_*_save_kvcache` 的虚函数，C++ 调度器在 `engine_type` 上做了真实的语义分派。
但本仓库是**离线推理**发行版，README 第 38—42 行明确列出"一个完整推理服务需要、但本发行版
不包含"的三项：KV cache 系统、VE/Prefill/Decode 分离、跨 DP 副本的负载均衡。所以这一章要
同时回答两个问题：**仓库里到底实现了什么**，以及**生产系统的另外三块长什么样**。

不读这一章会卡在三处。第一，把 `pe_prepare_save_kvcache` 与 `pe_do_save_kvcache` 当成"保存
KV 的两半"，却不知道它们被调用的时刻中间隔着一个**采样同步点**，于是写子类时把会阻塞的操作
放错位置。第二，以为 `engine_type=COMPLETION` 只是个标签，实际上它改变了调度器的合法输入
（不能抢占重算）、模型层的 buffer 尺寸，甚至默认关掉了一部分环境变量。第三，照着
`doc/inference_deployment_qa.md` 去仓库里找"Prefill Load Balancer"，找不到就以为读漏了——
那份文档描述的是生产系统，不是这个仓库。

和前后章的分工：调度算法本身（选谁、切多大、怎么抢占）在第 7 章；KV 块的布局与显存计算在
第 9 章；ZOS 的在途语义在第 10 章；SWA 的 128 token 粒度与 bounded replay 在第 17 章；
EPLB 的专家重排在第 14 章。本章只用它们的**结论**，重点放在"角色分派"与"部署边界"上。
指标（TTFT、SPS、KV 使用率）怎么算、怎么排障，是第 21 章的事。

## 本课定位

### 你将学会

- 说出 `EngineType` 三个值在 Python 侧与 C++ 侧各自的落点，以及为什么两处必须手工保持一致。
- 按源码复述 `init_pd_split` 的调用位置与前置条件，并列出本仓库 8 个虚函数中哪些是纯空实现。
- 画出 prompt 步里 `pe_prepare_save_kvcache` 与 `pe_do_save_kvcache` 各自出现的时刻，并解释中间那个同步点为什么必须存在。
- 说明 completion 侧"接管一条已 prefill 的序列"在代码里唯一存在的机制（`prompted` 队列），以及缺失的是什么。
- 对着 `doc/inference_deployment_qa.md` 讲清 VE/P/D 三类实例、KV cache 三层存储、四个 LB 的分工，并准确指出本仓库缺哪三块。
- 解释 `deep_cluster/topology/` 的 NUMA 与绑核如何影响吞吐，以及绑定失败时的降级行为。
- 用 `examples/_launch.py` 的 DP 分发方式启动多 rank 实例，并说出至少 6 条上线前必须核对的项。

### 前置知识

[第 6 章 LLMEngine 与 step 循环](../06-llm-engine/README.md)（`step()` 的三段、回调
`post_process` 是 worker 打进来的）、[第 7 章 C++ 调度器](../07-cpp-scheduler/README.md)
（`waiting`/`running` 两个队列与 `prompt_run` 标志）、[第 9 章 KV 缓存引擎](../09-kv-cache/README.md)
（块、block table、state 槽）、[第 10 章 异步调度](../10-async-scheduling/README.md)
（ZOS 下结果晚一步到）。多模态可以只记结论：VE 在前向里编码图像，细节在
[第 19 章](../19-multimodal/README.md)。

### 本章不深入

- 调度算法（`_schedule_prefill` / `_schedule_decode` 的挑选顺序、抢占、chunked prefill）见第 7 章。
- KV 块的分配器、`bytes_per_block` 的推导见第 9 章；SWA 的截断与重放见第 17 章。
- EPLB 的冗余专家与 shuffle kernel 见第 14 章；本章只把它当成"仓库里唯一实现了的那个 LB"。
- 指标口径与日志字段见第 21 章。
- `DeepSeek Recipe`（Rust 编解码组件）不在本仓库，本章只引用文档描述，不解读实现。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 引擎类型 | `EngineType` | NORMAL / PROMPT / COMPLETION，决定这台引擎能排什么步 | `deepinfer/engine/engine_type.py:4` |
| PD 分离 | prefill-decode disaggregation | 把 prefill 与 decode 拆到不同实例，各自扩缩容 | `doc/inference_deployment_qa.md:31` |
| 钩子 | hook | 基类给空实现、子类覆盖的虚函数 | `deepinfer/engine/llm_engine.py:830` |
| 保存准备 | `pe_prepare_save_kvcache` | prompt 步里、采样已下发但未同步时调用 | `deepinfer/engine/llm_engine.py:847` |
| 保存落地 | `pe_do_save_kvcache` | prompt 步里、采样已同步后调用 | `deepinfer/engine/llm_engine.py:850` |
| 已预填充队列 | `prompted` | 已算完 prefill、等进 `running` 的序列 | `csrc/engine/scheduler.hpp:1219` |
| 状态快照 | `copy_state` | decode 步把 state 槽拷出的 device 缓冲 | `deepinfer/engine/llm_engine.py:285` |
| 三类实例 | VE / PE / CE | 视觉编码 / 预填充引擎 / 解码引擎 | `doc/inference_deployment_qa.md:43` |
| 分桶 | bucketing | prefill LB 按上下文长度分 4 档分配引擎 | `doc/inference_deployment_qa.md:137` |
| 绑核 / 绑内存 | CPU affinity / NUMA bind | 把进程绑到本卡所在 NUMA 的核与内存 | `deep_cluster/topology/bind.py:82` |

## 一、模块总览：它在系统里的位置

先破一个容易形成的错误印象：**本仓库没有三个引擎类**。只有一个 `LLMEngine`，它的
`engine_type` 字段（`deepinfer/engine/llm_engine.py:163`、`:198`）被三处消费：

1. 构造参数：`engine_type.value` 被写进 `scheduler_config.engine_type`（`:253`），C++ 调度器
   据此在 `_schedule()` 里分派（`csrc/engine/scheduler.hpp:333-340`）。
2. 模型构造：`Worker(...)` 的第一个参数就是 `engine_type`（`deepinfer/engine/llm_engine.py:422-436`），
   模型层用它选 buffer 尺寸（见 4.4）。
3. 运行时断言与后置动作：PROMPT 引擎在 `step()` 里断言本步必须是 prompt（`:966-968`），
   post-process 末尾调 `send_processed_prompts()`（`:1031-1032`）。

职责边界如下。**PE（Prompt Engine）负责**：接收请求、把 prompt 排成 prefill 批、跑前向与采样、
在正确时刻把 KV 与首个 token 交出去。它**不负责**：decode、KV 的搬运与编目、路由。**CE
（Decode Engine）负责**：接收一条已 prefill 的序列、把它的 KV 装进本地块表与 state 槽、
逐步 decode 直到结束。它**不负责**：prefill（连抢占重算都做不了，见 4.2）。**NORMAL** 是
离线场景的默认形态：两种步都能排，靠 DP 组内投票保证同一步全组同型
（`csrc/engine/scheduler.hpp:340-386`）。

![图 20-1 PD 分工：prompt 引擎保存 KV，completion 引擎加载后接着 decode](img/fig-1-pd-flow.svg)

图 20-1 的读法：上半段（PE 内部三次自调用）是仓库里**真实存在**的代码路径；中间那条指向
灰框"KV 传输 / 编目"的箭头是**空实现**——`pe_do_save_kvcache` 的基类函数体只有一个
docstring，没有任何传输逻辑。图里刻意把"未包含"画成灰底，是为了让读者在任何一个调用点上
都能分辨"这段是在读源码"还是"这段是在读设计文档"。

## 二、关键数据结构

### 2.1 `EngineType`：三个值，两处定义

`deepinfer/engine/engine_type.py:4-17`

```python
class EngineType(enum.Enum):
    """
    LLMEngine type

    请和 csrc/engine/scheduler.hpp 中的 enum class EngineType 保持一致
    """

    NORMAL = 0  # process prompts & completions
    PROMPT = enum.auto()  # only process prompts
    COMPLETION = enum.auto()  # only process completions

    @property
    def default_zero_overhead_scheduling(self) -> bool:
        return self in (EngineType.NORMAL, EngineType.COMPLETION)
```

三个值必须与 C++ 侧逐位对齐（`csrc/engine/scheduler.hpp:37-42`：`NORMAL = 0, PROMPT = 1,
COMPLETION = 2`）。对齐方式是**手工维护 + 一个整数传递**：Python 把 `engine_type.value`
写进 `scheduler_config`（`:253`），C++ 侧 `static_cast<EngineType>(...)` 读回来。任何一侧
插值都会让角色错位而**不报错**——`PROMPT` 被当成 `COMPLETION` 跑，表现只是"怎么一直在 decode"。

`default_zero_overhead_scheduling` 是本章最容易被忽略的一行：**PROMPT 引擎默认不开 ZOS**。
`EngineArgs.__post_init__` 用它设环境变量默认值：

`deepinfer/engine/arg_utils.py:48-60`

```python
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

两件事一起做：PROMPT 关 ZOS、COMPLETION 关多模态共享池。PE 的 post-process 要做"交出 KV"
这类跨步动作，晚一步到会打乱交接；CE 不需要像素数据，开池只是白占 host 内存。注意用的是
`setdefault`：**部署脚本里显式设了 `DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1` 就会盖掉它**。

### 2.2 `LLMEngine` 上为 PD 预留的字段

| 字段 | 写入点 | 谁读 | 说明 |
|---|---|---|---|
| `engine_type` | `:163`、`:198` | 调度器、worker、模型层 | 角色标识 |
| `copy_state` | 默认 `None`（`:285`）；子类在 `init_pd_split` 里分配 | `do_copy_state`（`:821-827`） | state 槽的 device 快照缓冲 |
| `copy_state_event` | 默认 `None`（`:286`） | `pre_sampler_sync`（`:864-865`） | 标记"上一步的 state 拷贝完成"，未建时跳过同步 |
| `finished_payload` | `:770` 追加 | `StatsLogger._finished_payload_stats`（`stats_logger.py:251-260`） | 每个结束 batch 的 `(时间, 计数, 步号)` |
| `num_finished_completion` | `:769` | 日志 `finished` 字段 | 注释写明"read by subclasses / external code"（`:278-279`） |

`copy_state` 与 `copy_state_event` 都是 `None` 开头的，这个细节很重要：**基类里所有和 PD
相关的可选路径都写成"没有就返回"**，所以一个没写子类的 NORMAL 引擎跑起来和没有这些钩子
完全一样。`do_copy_state` 的第一行就是 `if self.copy_state is None: return`（`:821-822`）。

### 2.3 调度器的四个队列

`csrc/engine/scheduler.hpp:1218-1222`

```cpp
    std::deque<SequencePtr> waiting;
    std::deque<std::tuple<SequencePtr, bool>> prompted;
    std::vector<SequencePtr> running;
    std::vector<SequencePtr> _prefill_inflight;
    int64_t _prefill_inflight_step_id{0};
```

`waiting` 等 prefill，`running` 在 decode，`prompted` 是"已 prefill、等进 decode"的中间态，
`_prefill_inflight` 是 ZOS 下已下发但结果未回的在途 prefill。`prompted` 的元素是
`(seq, forked)` 二元组：`forked=true` 表示这条序列是 fork 出来的，准入时要先克隆 state 与
最后一个可能写了一半的块（`:646-662`）。本仓库里 `prompted` 的**唯一写入方**是
`fork_seq`（`:1212` 的 `prompted.emplace_back(fork_seq, true)`），但它的语义恰好就是 CE 侧
需要的东西：**一条已经算完 prefill、KV 已就位、只等 decode 的序列**。第 3.5 节会展开这一点。

### 2.4 十个虚函数：仓库到底留了什么

这一整块被注释为"这里开始都是虚函数"（片段只含前 7 个；另三个在 `:853-857`、`:877-878`、
`:1048-1050`）：

`deepinfer/engine/llm_engine.py:829-851`

```python
    # 这里开始都是虚函数
    def init_pd_split(self) -> None:
        "虚函数，初始化 PD 分离需要的数据结构"

    def finalize_seq(self, seq: Sequence) -> None:
        "虚函数，处理结束的请求"
        self.scheduler.free_seq(seq)

    def post_schedule(self, scheduler_outputs: SchedulerOutputs) -> None:
        "虚函数，处理每个 step scheduler 的结果"

    def copy_decode_states(self, scheduler_outputs: SchedulerOutputs) -> bool:
        "虚函数，把本 decode step 需要保存的 seq state 拷到 copy_state（仅下发，不等待完成），返回是否有拷贝"
        return False

    def do_save_kvcache(self, scheduled: list[Sequence], finished: list[Sequence]) -> None:
        "虚函数，保存 kvcache, pre_sampler_sync 时调用"

    def pe_prepare_save_kvcache(self, scheduled: list[Sequence], finished: list[Sequence]) -> None:
        "虚函数，pe 准备保存 kvcache"

    def pe_do_save_kvcache(self, scheduled: list[Sequence], finished: list[Sequence]) -> None:
        "虚函数，pe 保存 kvcache"
```

严格核对每个函数的函数体（不是名字，是**实际执行的语句**）：

| 虚函数 | 函数体 | 调用点 | 不覆盖时的行为 |
|---|---|---|---|
| `init_pd_split` | 空 | `:477-478` | 不做任何初始化 |
| `finalize_seq` | `free_seq` | `:873-875` | 正常回收块 |
| `post_schedule` | 空 | `:931-932` | 无 |
| `copy_decode_states` | `return False` | `:955` | `copy_state_event` 不 record |
| `do_save_kvcache` | 空 | `:866` | decode 步什么都不保存 |
| `pe_prepare_save_kvcache` | 空 | `:868` | prompt 步什么都不准备 |
| `pe_do_save_kvcache` | 空 | `:1007-1008` | prompt 步什么都不落盘 |
| `process_output` | 空 | `:1000`（另有子类路径） | 输出不再二次加工 |
| `send_processed_prompts` | 空 | `:1031-1032` | prompt 处理完不交出去 |
| `build_extra_metrics_log` | `return None` | `stats_logger.py:481` | 不追加额外指标行 |

**注意 `finalize_seq` 不是 PD 专用**：它有默认实现（释放块），PD 子类通常覆盖它在释放前
通知对端。这张表的用途是：写子类时按需覆盖，别把"虚函数"当成"没实现"。

## 三、主流程逐步拆解

### 3.1 启动：`init_pd_split` 在什么之后

`deepinfer/engine/llm_engine.py:476-479`

```python
        self._run_workers("init_cache_engine")
        if self.engine_type != EngineType.NORMAL:
            self.init_pd_split()
        logger.info("init_cache_engine done.")
```

三件事按顺序发生，顺序不能换：

1. `profile_num_available_blocks` 探显存、`init_cache_engine` 按真实块数建 KV 缓存（`:460`、`:476`）。
   PD 子类需要的 `copy_state` 尺寸取决于 state 槽数与每槽字节数，必须等这一步之后才知道。
2. `init_pd_split()` 只对非 NORMAL 调用。NORMAL 引擎不建任何 PD 数据结构——这也是
   "离线跑一个 `LLM.generate` 完全碰不到 PD 代码"的原因。
3. `warm_up_model`（`:480`）在 PD 初始化之后。warm-up 会跑空批前向，如果 PD 子类的
   初始化依赖 warm-up 之后的状态（例如 CUDA Graph 已捕获），那它得自己再挂一个钩子。

`init_pd_split` 是**唯一一个"只在非 NORMAL 引擎上被调用"的钩子**，适合放"这台实例独有的
资源"：传输用的 pinned 缓冲、与对端的心跳、KV 目录客户端。仓库里它一个字都没写。

### 3.2 一个 prompt 步里，保存动作分两次

先给结论，再给代码。prompt 步的时间轴上，两个保存钩子被**采样点**隔开：

| 顺序 | 位置 | 代码坐标 | GPU 状态 | 适合做什么 |
|---|---|---|---|---|
| 1 | 调度 | `:910-916` | 空闲 | 决定批 |
| 2 | 前向下发 | `model_runner.py:333` | 计算中 | 不能碰 KV |
| 3 | 采样下发 | `worker.py:156-162` | 采样内核已入队 | — |
| 4 | **`pe_prepare_save_kvcache`** | `worker.py:165-167` → `:868` | **未同步** | 申请/复用 staging、pin host 内存、下发不依赖采样结果的拷贝 |
| 5 | 记录 `sample_end_evt` | `worker.py:170-171` | — | — |
| 6 | 同步（非 ZOS） | `worker.py:191` | 已同步 | — |
| 7 | **`pe_do_save_kvcache`** | `:1007-1008` | 已同步 | 补上最后一块（含采样位置）并真正落盘 |
| 8 | 处理输出、交棒 | `:1011`、`:1031-1032` | — | 把序列交给 CE |

第 3—5 步的原文：

紧接在 `execute_sample`（`:156-162`）之后、`sample_end_evt.record()` 之前：

`deepinfer/worker/worker.py:164-171`

```python
        sample_events = cuda_timer.latest_event_pair("device_sample") if record_runtime else None
        with cpu_timer.record("pre_sampler_sync"):
            if self.is_driver_worker:
                self.engine_callbacks.pre_sampler_sync_fn(scheduler_outputs)
            self.maybe_gc_collect()

        sample_end_evt = torch.cuda.Event(enable_timing=True)
        sample_end_evt.record()
```

`pre_sampler_sync_fn` 就是 `LLMEngine.pre_sampler_sync`（在 `:418-423` 挂上回调）。它在
`execute_sample` 之后、`sample_end_evt.record()` 之前被调用，所以此刻**采样还没跑完**。
这就是"准备"能白拿的那段重叠：任何不需要采样结果的工作都可以塞在这里。

### 3.3 两个钩子的分派逻辑

`deepinfer/engine/llm_engine.py:859-875`

```python
    def pre_sampler_sync(self, scheduler_outputs: SchedulerOutputs) -> None:
        self.deferred_release.release()

        # save kvcache
        if not scheduler_outputs.prompt_run:
            if self.copy_state_event is not None:
                self.copy_state_event.synchronize()
            self.do_save_kvcache(scheduler_outputs.scheduled_seqs, scheduler_outputs.finished_seqs)
        else:
            self.pe_prepare_save_kvcache(scheduler_outputs.scheduled_seqs, scheduler_outputs.finished_seqs)

        if self._so_matcher_builder is not None:
            self._so_matcher_builder.pump()

        if self.engine_type in [EngineType.COMPLETION, EngineType.NORMAL]:
            for seq in scheduler_outputs.finished_seqs:
                self.finalize_seq(seq)
```

四个要点：

- 第一行先 `deferred_release.release()`，把**上一轮**的元数据/输出/克隆 pin 放掉。PD 子类
  如果用到了这些对象，必须保证在 release 之前已经消费完。
- decode 步先 `copy_state_event.synchronize()` 再 `do_save_kvcache`：上一步下发的 state
  拷贝是异步的，不同步就读会拿到半成品。
- prompt 步走另一条分支，只调 prepare。
- 收尾只对 CE/NORMAL 调 `finalize_seq`。为什么排除 PROMPT？因为 PE 的序列在
  `send_processed_prompts` 里被移交给 CE，块的所有权也一起转走，不能在这里释放。

### 3.4 落地：`post_process` 里的第三次分派

`deepinfer/engine/llm_engine.py:1003-1012`

```python
    def post_process(self, step_state: WorkerStepState) -> np.ndarray[np.uint64]:
        seq_metadata_list = step_state.seq_metadata_list
        scheduler_outputs = step_state.scheduler_outputs
        output = step_state.sampler_output if not step_state.is_placeholder else None
        if scheduler_outputs.prompt_run:
            self.pe_do_save_kvcache(scheduler_outputs.scheduled_seqs, scheduler_outputs.finished_seqs)

        with cpu_timer.record("bubble"):
            request_outputs, log_stats_func = self._process_model_outputs(output, scheduler_outputs)
        self.post_process_model_outputs()
```

这里有三条隐含契约：

1. `post_process` 由 worker 回调进来（`worker.py:291-292`），不在 `step()` 的调用栈上。
   非 ZOS 时它在 `sample_end_evt.synchronize()` 之后（`worker.py:281-283`）；ZOS 时它处理的是
   **上一步**的 `prev_step_state`（`worker.py:146`、`:194-195`），所以 `pe_do_save_kvcache`
   会比 prompt 前向晚一整步——但**仍然在同步之后**。
2. `pe_do_save_kvcache` 排在 `_process_model_outputs` 之前。顺序有意义：`_process_model_outputs`
   会把序列状态推进到"已生成第一个 token"，并且可能触发 `finished_seqs`，一旦序列被回收，
   KV 就再也拿不到了。
3. `send_processed_prompts()` 在整个函数最后（`:1031-1032`），且只对 PROMPT 引擎调用。
   换句话说，**"交出 KV"这件事的最后一个动作，发生在日志都打完以后**。

### 3.5 completion 侧：唯一存在的"加载"机制

仓库里没有 `pe_load_kvcache` 这种函数。CE 侧与"接管已 prefill 序列"有关的代码只有两处，
且都不是传输：

**(a) 准入路径**。

`csrc/engine/scheduler.hpp:625-637`

```cpp
        // prompted 队列头部的 seq 依次转入 running（或已结束的转入 finished），
        // forked seq 需要先克隆 state 和最后一个（可能写了一半的）block。
        auto admit = [&](SequencePtr &&seq) {
            if (seq->schedule.status == SequenceStatus::WAITING) {
                seq->schedule.status = SequenceStatus::RUNNING;
                allocate_mtp_info_slot(*seq);
                running.push_back(std::move(seq));
            } else {
                TORCH_CHECK(seq->is_finished(), "prompted 队列中的 seq 状态为 ", int(seq->schedule.status), " ，不应该");
                finished_seqs.push_back(std::move(seq));
            }
            prompted.pop_front();
        };
```

它假设"序列进 `prompted` 时 block table 与 state 槽已就位"；`forked` 的还要先克隆
（`:646-662`）。所以 CE 侧缺的不是调度，而是**把远端 KV 写进本地 `block_table` 与 state
槽的那一步**，以及紧随其后的 `prompted.emplace_back(seq, false)`。

**(b) state 快照缓冲**。decode 步的 `copy_decode_states` 只负责把 state 拷到 device 缓冲，
真正的落盘由 `do_save_kvcache` 接手：

`deepinfer/engine/llm_engine.py:955-956`

```python
        if not scheduler_outputs.prompt_run and self.copy_state is not None and self.copy_decode_states(scheduler_outputs):
            self.copy_state_event.record()
```

`do_copy_state`（`:816-827`）只做两件事：`copy_state[state_id].copy_(...)` 与更新
`seq.last_copy_state_token_idx = seq.num_cached_tokens`。第二个赋值是给增量保存用的：
下次只存这个下标之后的部分。这一切都要求 `copy_state` 已被子类分配，否则
`copy_decode_states` 返回 `False`，`copy_state_event` 不 record，下一步的 `synchronize()`
也不执行——链路安静地什么都不做。

## 四、实现细节与设计取舍

### 4.1 为什么准备与落地必须拆成两次

因为**采样与 KV 写在设备上是两件会互相拖慢的事**，而它们的依赖关系是单向的：KV 写入不依赖
采样结果，但"保存到哪个位置"依赖采样后的序列长度。把钩子放在采样之前、同步之后各一个，
就得到最大重叠：准备阶段（申请 staging、pin、发起不含最后一 token 的拷贝）与采样并行；
落地阶段（补齐最后一块、提交 DMA/RDMA）在同步之后，此时设备空闲，正好用来做传输。

换成"只在 post_process 里做一次"的代价：所有准备工作都在同步之后串行执行，prompt 步的
CPU 时间直接加进 TTFT。换成"只在 pre_sampler_sync 里做"的代价：拿不到采样结果，最后一块
KV 只能下次补——要么多一次往返，要么接受"KV 比序列短一个 token"，后者会在 CE 侧表现为
off-by-one 的错位。

### 4.2 为什么 CE 必须 `stop_preempted_request=true`

这不是风格约束，是启动时的硬校验。

`csrc/engine/scheduler.hpp:102-106`

```cpp
        engine_type = static_cast<EngineType>(scheduler_config.attr("engine_type").cast<int>());
        // COMPLETION engine 没有 prefill 调度通道，无法重算被抢占的请求。启动时拦截，禁止该配置组合
        TORCH_CHECK(engine_type != EngineType::COMPLETION || stop_preempted_request,
            "COMPLETION engine cannot recompute preempted requests (no prefill channel); "
            "it must be deployed with stop_preempted_request=true (--stop-preempted-request)");
```

抢占的标准处置是"释放块、回 `waiting`、下次重新 prefill"（第 7 章）。CE 没有 prefill 通道
（`_schedule()` 只给它 `_schedule_decode`），一旦允许抢占，序列会掉进一个永远不会被调度的
队列。注意 `EngineArgs.stop_preempted_request` 的默认值就是 `True`（`arg_utils.py:40`），
`LLM` 也 `setdefault` 成 `True`（`deepinfer/entrypoints/llm.py:68`）——所以这条校验只在
人为改配置时才会响。

### 4.3 PROMPT 引擎的 `num_curr_seqs` 从 0 起算

`csrc/engine/scheduler.hpp:396-400`

```cpp
    std::unique_ptr<SchedulerOutputs> _schedule_prefill(BlockManagerMutexAcquire &acquire) {
        std::vector<SequencePtr> ignored_seqs;
        std::vector<SequencePtr> scheduled;
        std::vector<int> seqlens_q;
        int num_curr_seqs = engine_type == EngineType::PROMPT ? 0 : running.size();
```

PE 的 `running` 永远是空的（它从不 decode），所以这一行不是"优化"，而是把"当前并发序列数"
统一成同一个预算口径：NORMAL 引擎里 `max_num_seqs` 要同时装下 running 与本次新排的 prompt，
PE 里只装新 prompt。这直接决定了 PE 能一次排多少条——PE 的 `max_num_seqs` 可以设得比 CE 大
得多，因为它的批受 token 预算约束而不是并发数约束。

### 4.4 `engine_type` 会一路渗到模型层

同一个 checkpoint 在 PE 与 CE 上跑的 kernel 与 buffer 尺寸并不相同：

| 位置 | 分支 | 后果 |
|---|---|---|
| `models/v4_modules/mlp.py:178-181` | `max_num_tokens = max_num_decoding_tokens if COMPLETION else max_num_prefilling_tokens` | 两块 workspace 尺寸不同，显存占用不同 |
| `models/mtp/dflash.py:121` | `prefill_only = (engine_type == PROMPT)` | PE 不建 decode 侧的图 |
| `models/v4_modules/attn.py:93` | PROMPT 且非 batch-invariant 时走另一条路径 | 注意力后端选择随角色变 |
| `llm_engine.py:211` | `mm_enabled = ... and engine_type != COMPLETION` | CE 不构造多模态 processor |

这就是"同一份代码、两种角色"的真实代价：**PE 与 CE 的显存画像、可用 kernel、可捕获的图
都不一样**，所以容量规划不能只按"参数量 × 卡数"算，必须分别 profile（第 9 章的
`profile_num_available_blocks` 在每个角色上各跑一次）。

## 五、生产部署架构：文档说什么，仓库缺什么

![图 20-2 生产部署：VE / Prefill / Decode 三类实例，外面套 KV cache 与四层负载均衡](img/fig-2-deploy-arch.svg)

图 20-2 是本仓库与生产系统的一张对照图。灰底虚线框全部来自
`doc/inference_deployment_qa.md` 与 README 的"不包含"清单，彩色框是仓库里能读到代码的部分。
读法：**横向是请求流（Entrypoint → P → D）**，**纵向是四层 LB 与三层 KV 存储**；任何灰框
都不是"读漏了"，而是"不在这份代码里"。

### 5.1 三类实例与并行度

`doc/inference_deployment_qa.md:43-53` 给了完整的并行度配置：

| 实例 | 并行度 | 为什么 | 本仓库 |
|---|---|---|---|
| VE | 单卡即可，推荐便宜卡 | ViT 计算量远小于主干 | 有 `ve/` 与 `models/vision_encoder/`（第 19 章），无"按机器粒度路由" |
| Prefill | EP2–8 / DP2–8，"HBM 允许的最小值" | prefill 每专家 batch 已足够大，小 DP/EP 更均衡、NVLink 流量更小 | 有 EP/DP 配置（第 14 章），无分桶与配额 |
| Decode | EP64–128 / DP64–128（Wide-EP） | 摊薄每步读专家权重的显存流量，TPS 更高 | 有 Wide-EP 与 EPLB，无跨副本路由 |

文档明确说 **TP 与 CP 都不用**（`:53`），CP 的实测代价是"比 DP 端到端慢最多 5%"（`:67`）。
代码与之一致：`ParallelConfig` 没有 tensor parallel 字段，`model_parallel_size` 就等于
`context_parallel_size`（`deepinfer/config.py:181`），故 CP > 1 时要对 COMPLETION 断言。

最小部署单元值得记一下：`1P + 1D` 能跑，但"P:D 大约 1:1、decode 推荐 EP64 起"，所以
**最小高效单元是 64 卡 prefill + 64 卡 decode**（`:89-91`）。这个数字决定了机房间的带宽
预算：每 8 卡约 400 Gbps（`:97`）。

### 5.2 KV cache 的三层

| 内容 | 介质 | 复制 | 谁管 | 本仓库 |
|---|---|---|---|---|
| 在途块 KV + state KV | 推理卡显存 | — | P/D 实例 | 有（第 9 章） |
| SWA KV | 本机 host 内存 | 单副本，不进 3FS | P/D 实例，跨机命中走 400G VLAN | 有 state 槽，无目录与远端拉取 |
| 分页块 KV | 专用 3FS 集群 | 无应用层复制，靠 3FS 自身冗余 | `kvcache-store` | **无** |

三个关键数字，用来判断"要不要自己做一套"：

- **粒度 128 token**：SWA 只在 128 的整数倍位置落盘；chunked prefill 只在最后一个 chunk 落
  （`:219`）。这条约束直接决定了第 17 章的 bounded replay 为什么只重放 128 个 token。
- **每条序列 1,415,040 B**（20 层 × 134 token × 528 B，MXFP8）：`state_size_to_disk` 的
  算法在 `:223`。
- **TTL 3 天（agent）/ 7 天（chatbot）**，3 天对 chatbot 命中率损失 0.5%–1%（`:187`、`:211`）。

命中策略那条也值得单独记：**命中长度由块 KV 决定，最后一块要不要重算由 SWA KV 决定**；
SWA 缺失时回退一个块重算，所以输入长度 L 的最大命中长度是 `L − 134`（`:245`）。这解释了
为什么"有块 KV 就一定命中"是错的。

### 5.3 四个负载均衡器，仓库里只有一个

| LB | 位置 | 决策依据 | 本仓库 |
|---|---|---|---|
| Prefill LB | 跨 DP 组 + 组内 | 4 档上下文长度分桶；引擎按剩余 `compute_quota` 主动拉取；组内按配额最小挑 DP rank | **无** |
| Decode LB | 跨所有 decode 实例 | 同时平衡"请求数"与"KV 总长"两个维度，全局视角下发 | **无** |
| VE LB | 机器粒度 | 随机选一台，再选"当前处理 patch 数最少"的卡 | **无** |
| EPLB | 实例内（EP 组） | 最近 N 步专家负载 → 每 M 步重排 + 冗余专家 | **有**（`model_executor/eplb/`，第 14 章） |

注意 Prefill LB 与 Decode LB 的方向是**相反**的，文档特意解释过（`:157-161`）：PE 主动
"拉"，因为它要用当前 step 剩余的时间去准备下一批请求，重叠取数与计算；CE 被动"收"，
因为它的选择依赖全局的平均值。这条差异是理解"为什么请求不会粘在 PE 上"的关键——
**一条请求一旦被调度，就留在它的 decode 引擎上直到生成结束**。

`compute_quota_limit` 是 Prefill LB 里最难复刻的部分：每步给一个纳秒级时间预算，用拟合的
二次代价模型 `cost(q, c)` 预测耗时，再解出最大的 `q`（`:143`）。本仓库对应位置上只有静态
预算：`max_num_batched_tokens`、`DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K`
（`deepinfer/engine/llm_engine.py:318`，默认 `2 << 20`，即 200 万 token 的 K 长度上限）。

### 5.4 "未包含"的三块，各自对应仓库里的哪个空位

| 缺的东西 | 文档/README 出处 | 仓库里对应的空位 | 缺了会怎样 |
|---|---|---|---|
| KV cache 系统（存储、编目、swap-in、版本校验） | README:40；Q&A:21、`:163-231` | `pe_do_save_kvcache` / `do_save_kvcache` 空实现；`copy_state` 缓冲 | 跨请求前缀复用不存在，每次都要重算 prefill |
| VE/Prefill/Decode 分离编排 | README:41；Q&A:31 | `init_pd_split`、`send_processed_prompts` 空实现；`prompted` 队列 | 只能单实例跑全流程，TTFT 与 TPOT 无法独立调 |
| 跨 DP 副本 LB | README:42；Q&A:33、`:133-161` | 无（EPLB 只管实例内专家） | 副本间负载倾斜，长尾请求拖住整批 |

把这三块和 2.4 的虚函数表对上，会发现它们**恰好落在同一组空位上**：KV 系统对应两个
`*_save_kvcache`，分离编排对应 `init_pd_split` + `send_processed_prompts`，LB 对应
`post_schedule`（它拿到每步调度结果，是"上报本实例负载"的唯一入口）。这不是巧合：预留的
钩子就是照着这三块设计的。

## 六、NUMA、绑核与启动方式

### 6.1 绑定发生在 worker 初始化的两行里

`deepinfer/worker/base.py:181-187`

```python
        _bind_numa(self.local_rank)
        self.device = torch.device(f"cuda:{self.local_rank}")
        torch.cuda.set_device(self.device)
        configure_worker_kernels()

        # Bind CPU.
        bind_cpu(self.gpu_id)
```

`_bind_numa` 只绑**内存策略**（`MPOL_BIND`），不动 CPU 亲和；`bind_cpu` 只绑**CPU 亲和**，
不动内存。两者分开是有意的：内存策略要在模型加载之前生效（否则权重会落在错误的 NUMA 节点，
之后每次 H2D 都跨 socket），CPU 亲和可以在稍后设置。

`deepinfer/worker/base.py:374-389`

```python
def _bind_numa(local_rank: int) -> None:
    # Bind host allocations to the device's NUMA node; fall back to first-touch on failure.
    try:
        from deep_cluster.topology import bind_memory_numa, which_numa

        devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        if not 0 <= local_rank < len(devices):
            raise IndexError(f"local_rank={local_rank} out of visible devices {devices}")
        numa_node = which_numa(local_rank)
        if bind_memory_numa((numa_node,)) != 0:
            raise RuntimeError(f"failed to bind NUMA {numa_node} for local rank {local_rank}; visible devices: {devices}")
    except Exception:
        logger.warning(
            "NUMA 内存绑定失败，内存落位退化为 first-touch，可能导致 H2D 性能下降",
            exc_info=True,
        )
```

失败只 warning，不中断启动。这是个务实的取舍：绑定失败的机器仍能跑，只是 H2D 与 pinned
拷贝慢一些；如果这里 raise，一台 NUMA 元数据不全的机器就完全起不来。

### 6.2 分核算法：先把本节点的核分完，再借同 socket 的兄弟节点

`deep_cluster/topology/bind.py:82-108` 是 `bind_numa(node)` 的实现：取该 NUMA 节点的 cpumask →
`numa_sched_setaffinity` → 建 nodemask → `set_mempolicy(MPOL_BIND, ...)`。三件事一起做，
所以"绑 NUMA"既是 CPU 亲和也是内存策略。

而"每个 worker 分几个核"由 `deep_cluster/topology/cpu.py:27-70` 决定。它的规则可以压成三句：

1. `quota = 物理核数 / 卡数`，且断言能整除（`:40-41`）——不能整除直接 `AssertionError`，
   这是部署时的硬件约束，不是运行时能绕的。
2. 先在**本卡所在的 NUMA 节点内**按 peer 数量切分（`:62-67`）；不够 `quota` 再向
   **同 socket 的其他 NUMA 节点**借（`:65`）。
3. 每组的第一个线程是 `primary_cpus`，其余是 `sibling_cpus`（SMT 兄弟，`:72-75`）。

这两类核被分给不同用途：

`deepinfer/utils.py:158-164`

```python
def _device_cpus(physical_index: int, *, prefer_siblings: bool = False) -> tuple[int, ...]:
    partition = device_cpu_partition(physical_index, ALLOWED_CPUS)
    if prefer_siblings and partition.sibling_cpus:
        return partition.sibling_cpus
    if not partition.primary_cpus:
        raise RuntimeError(f"physical accelerator {physical_index} has no allowed primary CPUs")
    return partition.primary_cpus
```

- `bind_cpu(gpu_id)`（`:172-176`）→ 全部 **primary** 核：worker 的主线程、调度、post-process 都跑在这里。
- `get_multimodal_cpu_partition`（`:167-169`）→ 优先 **sibling** 核：图像预处理是纯 CPU 活，
  放在 SMT 兄弟线程上不抢主线程。
- `get_idle_cpus`（`:179-187`）→ 取前 `DEEPINFER_SO_BUILDER_CPUS`（默认 4）个 primary 核，
  给结构化输出的 matcher 线程池，并把这些核所在的 NUMA 节点也绑上
  （`deepinfer/structure_output/so_matcher_builder.py:43-44`）。

### 6.3 绑核为什么会影响吞吐

不是"绑了更快"，而是**不绑会慢在三个具体的地方**：

| 机制 | 不绑的后果 | 落在哪个指标上 |
|---|---|---|
| 权重/缓冲落在远端 NUMA | 每次 H2D、每次 pinned 拷贝跨 socket 走 UPI | `run_workers` 变长 → step 间隔变长 → SPS 降 |
| CPU 线程被调度到别卡的核心 | 与另一个 worker 抢核，调度延迟抖动 | `schedule`/`bubble` 的 max 时间变长 → TTFT 尾延迟 |
| SO matcher 线程池跨节点取内存 | grammar 自动机扩容时远程分配 | `prepare_so_masks` 抖动，表现为个别请求 TTFT 尖刺 |

代价是 `quota` 按物理核均分：8 卡机只有 8 份 CPU，某个角色（PE 的 KV 压缩、CE 的
detokenize）要更多 CPU，只能靠"少开一张卡"或"多机部署"来换。

### 6.4 启动：`_launch.py` 的 DP 分发

`examples/_launch.py:63-72`

```python
    node_rank = int(os.environ["RANK"])
    num_nodes = int(os.environ["WORLD_SIZE"])
    assert dp_size % num_nodes == 0

    if dp_size > 1:
        ctx = get_context("spawn")
        procs: dict[int, BaseProcess] = {}
        for dp_rank in range(dp_size):
            if dp_rank // (dp_size // num_nodes) == node_rank:
                procs[dp_rank] = ctx.Process(target=main_fn, args=(dp_size, dp_rank), daemon=False)
```

块的后半段是 `p.start()`、`process_watchdog` 与 `finally` 清理（`:73-86`）。四个部署相关的细节：

- **`RANK`/`WORLD_SIZE` 是节点级**，`dp_size` 是全局 rank 数。本节点负责
  `[node_rank*per, (node_rank+1)*per)` 这一段，`per = dp_size // num_nodes`。
- 每个 rank 一个**独立进程**（`spawn`，不是 fork）。这很重要：CUDA 上下文不能跨 fork 继承。
- `process_watchdog` 用 `selectors` 监听子进程 sentinel，任一进程非 0 退出时先睡 45 秒
  （`_PROCESS_FAILURE_WAIT_S`）再抛，让其他 rank 有机会打印自己的错误（`:18-31`）。
- `launch_dp`（`:47-55`）在 `dp_size is None` 时用 `WORLD_SIZE * get_actual_num_gpus()`，
  即"一个节点上的每张卡一个 rank"。

每个 rank 的可见卡由 `examples/_config.py:55-64` 的 `setup_cuda_visible_devices` 设置：
按 `engine_rank * cp_size` 起算、可用 `DEVICE_OFFSET` 平移，Ascend 上同步设
`ASCEND_RT_VISIBLE_DEVICES`。**必须在 `import torch` 之前调用**，这一点在
`create_llm`（`examples/_config.py:86`）的注释里写得很明确。

### 6.5 怎么起一个 PROMPT 或 COMPLETION 实例

仓库里**没有**公开入口。`LLM.__init__` 只把 `**kwargs` 透传给 `EngineArgs`，自己的签名里
没有 `engine_type`（`deepinfer/entrypoints/llm.py:67-81`），不显式透传就是 `NORMAL`。
要起 PE/CE，只能绕开 `LLM` 的离线循环：

1. 直接构造 `EngineArgs(..., engine_type=EngineType.PROMPT)`（字段在 `arg_utils.py:41`）。
   这一步会顺带把 ZOS 与多模态池的默认值设好（2.1 的 `setdefault`）。
2. `LLMEngine.from_engine_args(args)`（`deepinfer/engine/llm_engine.py:483-492`）。
3. 自己写 `add_request` / `step` 的循环，**不要**用 `LLM.generate`：`LLM` 会把
   `offline_inference=True` 并接管整个循环（`llm.py:79`、`:170-197`），而 PE 需要的是
   "跑完一步就交出"，CE 需要的是"从 `prompted` 收"。这两件事都得由子类实现
   （`send_processed_prompts` / `init_pd_split`）。

换句话说：**本仓库给的是可继承的骨架，不是一个可部署的 PD 服务**。

## 七、部署检查清单

上线前逐条打勾：前六条是"起不来"的硬故障，后三条是"起来了但慢/错"的软故障。

1. **可见卡与 rank 的乘法**。`CUDA_VISIBLE_DEVICES`（Ascend 是 `ASCEND_RT_VISIBLE_DEVICES`）
   必须与 `engine_rank × cp_size`、`DEVICE_OFFSET` 一致；`dp_size % num_nodes == 0`
   （`_launch.py:65` 会 assert）。错一位的表现是日志里两个 rank 打印同一个 `GPU id`。
2. **并行度组合合法**。`context_parallel_size > 1` 时不能是 COMPLETION
   （`llm_engine.py:249-251`）；COMPLETION 必须 `stop_preempted_request=true`
   （`scheduler.hpp:102-104`）；`ep_size` 要能整除专家总数（EPLB 会向上取整冗余数，见第 14 章）。
3. **端口**。profile HTTP 监听 `DEEPINFER_PROFILE_HTTP_PORT_BASE + driver_gpu_id`，默认基数
   6070（`deepinfer/environ.py:222`），一机 8 rank 就是 6070—6077；**同卡多进程必撞**。绑定
   失败只记日志（`profile_server.py:148-152`），"接口没了"不会中断服务，只在你需要时才发现。
4. **拓扑与绑核**。确认 `libnuma.so.1` 存在（缺了 `bind.py:26-31` 直接抛 `OSError`），
   `物理核数 % 卡数 == 0`（`topology/cpu.py:40-41` 会 assert）。启动日志里应有
   `bind_cpu physical_index: N, cpus: [...]`（`utils.py:175`），没有就是没绑上。
5. **显存**。`gpu_memory_utilization` 默认 0.90（`arg_utils.py:34`）；`num_gpu_blocks <= 0`
   抛 `ValueError`（`llm_engine.py:464-467`）。参与比较的是 **`runtime_max_model_len`**：
   要求 `≤ 0.8 × block_size × num_gpu_blocks`（`:468-474`），而它是
   `max_model_len + 2×nextn + (ZOS ? nextn+1 : 0)`（`deepinfer/config.py:11-16`；默认
   nextn=5、ZOS 开 → 比 `max_model_len` 多 16）。用 `max_model_len` 卡边界会"算着能过、
   启动仍抛"。PE 与 CE 要**分别** profile（4.4）。
6. **驱动与工具链**。Python 3.12、GCC ≥ 13；NVIDIA 侧 `torch==2.13.0+cu132`、
   `flash-attn-4[cu13]==4.0.0b39`（`requirements-nvidia.txt`）；Ascend 侧
   `torch-npu==2.13.0` + `triton==3.7.1`（`requirements-ascend.txt`）。C++ 扩展要先
   `DEEPINFER_ACCELERATOR=nvidia ./build.sh`（第 21 章讲构建）。
7. **量化格式与存储估算**。主 KV 是 per-16 e4m3（类 NVFP4 但无 global scale），indexer KV 与
   MoE 路由专家权重是 per-32 ue8m0（MXFP4），SWA KV 是 528 B/token 的 MXFP8
   （`doc/inference_deployment_qa.md:269-275`）。按这些数字算容量，别用 BF16 估。
8. **KV 复用兼容性**。判据是三元组 `(部署配置, 模型权重, 用户组)`；改权重、改块字节布局、
   换 tokenizer 都让旧 cache 失效（`:197-201`）。滚动升级会让命中率瞬间归零。
9. **单实例故障半径**。大 EP 下"所有卡是一个通信域，单卡故障即整个实例不可用"，重启时按健康
   卡数重定 EP（`:263-265`）。容量规划要按"少一个实例"算。

## 八、边界、并发与错误路径

- **PROMPT 引擎排到 decode 会断言失败**：`llm_engine.py:966-968` 在 `!is_empty() &&
  engine_type == PROMPT` 时要求 `prompt_run` 为真，并额外要求 `seqlen_q > 0`。这是
  "角色写错"最快的暴露方式——比在 CE 上发现 KV 不对要早得多。
- **CE 的 `prompted` 队列有状态校验**：`scheduler.hpp:632-634` 要求 `prompted` 里的序列
  要么是 `WAITING`，要么已 `finished`，否则 `TORCH_CHECK` 直接崩。PD 子类往 `prompted`
  里塞序列时，状态字段必须是 `WAITING`。
- **进 CE 之前被 abort 的序列**：`scheduler.hpp:641-645` 在准入时检查 `FINISHED_ABORTED`，
  直接弹进 `finished_seqs`，保证"prefill 完成后、decode 开始前取消"不泄漏块。
- **NORMAL 引擎的步型投票**：`scheduler.hpp:353-385` 有两轮 all-reduce。第一轮决定"这步做
  prompt 还是 decode"（ANY 点任一 rank 想做即做，ALL 点全员想做才做），第二轮确认"确实有
  rank 排出了 prefill"，否则退回 decode——否则会出现"running 满 + waiting 非空"的死循环
  （`:373-379` 的注释）。PE/CE 不走这条路（它们各自只有一个分支）。
- **ZOS 默认值随角色变**：PROMPT 默认关（2.1），PE 的 `post_process` 同步执行，
  `pe_do_save_kvcache` 与本步前向同轮；CE 默认开，处理的是上一步。两者时序不一样。
- **DP 通信组的选择**：ZOS 开时用 CPU（gloo）组，否则用 NCCL 组（`llm_engine.py:314`）。
  PE 与 CE 的进程组各自独立，跨角色通信要自己建组，不能复用 `PG`。profile 端口冲突见清单第 3 条。
- **`init_pd_split` 抛异常**：异常冒到 `LLMEngine.__init__`，整个引擎起不来；worker 已被
  拉起（`:233`），`close()` 会回收（`:351-361`），不留僵尸进程，也没有降级路径。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `deepinfer/engine/llm_engine.py` | 1,050 行 | `init_pd_split`、六个 `*_save_kvcache`/`*_state` 钩子、`pre_sampler_sync`、`post_process`、`step` |
| `csrc/engine/scheduler.hpp` | 1,431 行 | `EngineType` 分派、`prompted` 队列、COMPLETION 的 `TORCH_CHECK`、步型投票 |
| `deepinfer/worker/base.py` | 389 行 | `_bind_numa` 与 `bind_cpu` 的调用位置 |
| `deep_cluster/topology/bind.py` | 132 行 | `which_numa` / `bind_numa` / `bind_memory_numa` |
| `deep_cluster/topology/cpu.py` | 86 行 | 每卡分核算法（primary / sibling） |
| `examples/_launch.py` | 86 行 | `launch_dp` / `run_dp` 的 DP 进程分发 |
| `doc/inference_deployment_qa.md` | 374 行 | 生产架构问答：E/P/D、KV cache 三层、四个 LB、低精度格式 |

## 常见误读

- **"`pe_prepare_save_kvcache` 与 `pe_do_save_kvcache` 是一件事的两半，随便放哪个都行"**。
  实际是：前者在采样内核已下发但**未同步**时调用，后者在 `sample_end_evt.synchronize()`
  之后调用。放错的后果不是慢一点，而是读到没算完的 KV。
- **"`EngineType` 只是个枚举标签"**。它同时改变了：调度器能排什么步
  （`scheduler.hpp:333-340`）、能不能抢占（`:102-104`）、模型层 buffer 尺寸
  （`mlp.py:178-181`）、默认 ZOS 开关（`arg_utils.py:51-55`）、是否构造多模态 processor
  （`llm_engine.py:211`）。
- **"本仓库有 PD 分离，只是默认没开"**。实际只实现了**角色分派**；KV 搬运、编目、CE 侧加载、
  跨副本路由都没有。README 第 41 行的 "most ... is already implemented" 指引擎侧，不是服务侧。
- **"CE 侧加载 KV 的代码在 `prompted` 队列附近"**。`prompted` 是**准入**队列，它假设 KV
  已就位；把序列塞进去之前的搬运，代码里不存在。
- **"`init_pd_split` 在构造函数一开始就调用"**。它在 `_init_cache` 内部、`init_cache_engine`
  之后（`llm_engine.py:476-479`），PD 数据结构要按真实块数分配。
- **"`LLM` 可以传 `engine_type=...` 起一个 PE"**。字段确实能透传（`**kwargs`），但 `LLM`
  的循环是离线全流程（`llm.py:170-197`），PROMPT 引擎在里面会卡在"等 decode"上——
  严格说会先撞上 `step()` 的断言。起 PE/CE 必须自己写循环。

## 自测

**1.** `EngineType.PROMPT` 在 Python 侧的整数值是多少？如果有人在 `engine_type.py` 里把
`PROMPT` 与 `COMPLETION` 的顺序对调，第一个能观察到异常的地方在哪里？

<details>
<summary>答案</summary>

1。对调后 Python 传 1 给 C++，`static_cast<EngineType>(1)` 仍是 `PROMPT`（C++ 侧没动），
但 Python 侧对象已是 `COMPLETION`：`mm_enabled`、ZOS 默认值、`step` 的断言全按 CE 走，
调度器却按 PE 排步。第一次暴露通常在 `llm_engine.py:966-968` 的断言上。
</details>

**2.** 一个 prompt 步里，`pe_prepare_save_kvcache` 被调用时，`sample` 的 kernel 执行完了吗？
如果此时读 `sampler_output` 会怎样？

<details>
<summary>答案</summary>

没有执行完。调用点在 `worker.py:165-167`，紧接 `execute_sample`（`:156`）之后，而
`sample_end_evt.record()` 在 `:170-171`，非 ZOS 的同步在 `:191`。此刻读 `sampler_output`
（host 侧结构）可能拿到未写回的值；读 GPU 上的 KV 则可能读到最后一块还没落盘的中间态。
</details>

**3.** 为什么 `pre_sampler_sync` 里只对 `COMPLETION`/`NORMAL` 调 `finalize_seq`？

<details>
<summary>答案</summary>

PE 的序列在 `send_processed_prompts()`（`llm_engine.py:1031-1032`）里移交给 CE，块所有权
一起转走；若在 `pre_sampler_sync` 里 `free_seq`，CE 拿到的就是空表。
</details>

**4.** 部署文档说 decode 用 EP64–128，为什么不是 TP=8 或 CP=8？

<details>
<summary>答案</summary>

`doc/inference_deployment_qa.md:53`、`:65-69`：TP 通信开销高，装得下且延迟达标就不用；
CP 能降尾 TTFT，但实测比 DP 慢最多 5%，还会恶化专家并行均衡。Wide-EP 摊薄的是每步读
专家权重的显存流量，这才是 decode 的瓶颈。
</details>

**5.** 一台 8 卡机、`dp_size=8`，`topology/cpu.py` 的分核断言会不会过？如果这台机器是
2 路 16 核（共 32 物理核）呢？

<details>
<summary>答案</summary>

8 卡时 `quota = 物理核数 / 8`；32 核 → 每卡 4 核，32 % 8 == 0，通过。若机器是 30 核
（`30 % 8 != 0`），`:40-41` 的 `assert remainder == 0` 直接失败——这是部署前的硬件约束，
不是运行时能绕的。
</details>

**6.** 你在一台机器上起了 8 个 rank，profile 接口全都不通，日志里也没有报错。最可能的原因？
怎么确认？

<details>
<summary>答案</summary>

端口按 `6070 + driver_gpu_id` 分配（`environ.py:222`）；若多个 rank 的 `driver_gpu_id`
相同，后 7 个绑定失败，而失败只 `logger.error` 不抛（`profile_server.py:148-152`）。
确认：找启动日志里的 `profile http server up, try: curl ...`（`:159`）。
</details>

## 延伸阅读

- `doc/inference_deployment_qa.md`：本章第五节的一手材料，尤其"Data-parallel load balancing"
  与"KV cache storage"两节。
- README 的 "Required for a complete inference service (not included in this release)"
  （第 38—42 行）：本仓库边界的官方表述。
- [第 7 章 C++ 调度器](../07-cpp-scheduler/README.md)：`waiting`/`running`/`prompted` 三个队列
  的调度语义，以及抢占为什么需要 prefill 通道。
- [第 9 章 KV 缓存引擎](../09-kv-cache/README.md)：块、block table、state 槽与 `bytes_per_block`。
- [第 17 章 SWA bounded replay](../17-swa-replay/README.md)：128 token 粒度与 `L − 134` 上界。
- [第 21 章 性能、可观测与工程实践](../21-perf-engineering/README.md)：`bind_cpu`、profile 端口、
  TTFT 口径在那里变成可读的数字。
