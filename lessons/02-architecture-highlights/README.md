# 第 2 章：架构亮点——C++ 调度、异步执行与 DeepSeek 特化

第 1 章给了地图，这一章给"为什么地图这样画"。DeepInfer 的每个结构选择都可以追溯到
同一个目标：**在固定模型（V4.1-Flash）与固定硬件（SM100 / Ascend 950）上，把每一步的
CPU 开销压到接近零，并把 DeepSeek 模型的结构特性吃干榨净**。围绕这个目标，它做了七个
决定。

本章按"从执行架构到模型特性"的顺序讲，每个都给出动机、源码落点与后续章节。

## 本课定位

### 你将学会

- 解释为什么调度器是 C++ 的 `struct Scheduler`，以及 Python 只保留什么。
- 说清异步调度（ZOS）如何把 CPU 组批藏进 GPU 执行，以及为什么必须配合延迟释放。
- 用"草稿 → 置信度 → 验证预算 → 回滚"描述 DSpark，并指出它和普通投机解码的差别。
- 解释 SWA bounded replay：为什么只重放有界后缀是安全的，保留长度受什么约束。
- 区分 batch-invariant 与 deterministic sampling 两个开关各保证什么。
- 说清 EPLB 与 PD 分离在本仓库里"有什么、缺什么"。

### 前置知识

第 0、1 章；KV cache、投机解码、MoE 的基本概念。

### 本章不深入

每节的实现细节在后续章节：调度在第 7 章、异步在第 10 章、DSpark 在第 16 章、
SWA 在第 17 章、EPLB 在第 14 章。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 调度器 | Scheduler | C++ 结构，决定每步跑哪些序列、分多少 token | `csrc/engine/scheduler.hpp:81` |
| 序列元数据 | SequenceMetadata | 请求在 C++ 侧的状态与 block 表 | `csrc/engine/sequence.hpp:329` |
| 零开销调度 | ZOS | 让调度/输入准备不落在 GPU 关键路径上的那套机制 | `csrc/engine/zos.cpp` |
| 延迟释放 | deferred release | 结果晚一步到，所以 KV/状态不能立刻释放 | `deepinfer/engine/llm_engine.py:68` |
| DSpark | DSpark | 变长草稿 + 置信度调度验证的投机方案 | `csrc/engine/mtp_varlen.hpp` |
| 有界重放 | bounded replay | SWA 下 prefill 只重放末尾一段 | `DEEPINFER_YOCO_PREFILL_*` |
| 批不变 | batch-invariant | 不同 batch 组合下结果一致 | `DEEPINFER_BATCH_INVARIANT` |
| 确定性采样 | deterministic sampling | 同输入同参数必得同输出 | `SamplingParams.seq_seed` |
| 专家并行负载均衡 | EPLB | 按负载重排专家副本 | `deepinfer/model_executor/eplb/` |
| 分离式 | PD split | prefill/decode 分开跑，本仓库只有接口预留 | `init_pd_split` |

## 一、C++ 调度器：把每步的 CPU 开销压到零

一次 `step()` 里，Python 做的是"取请求、调调度、发执行、收结果"；真正决定**这一步
算谁、算多少、块从哪来**的逻辑在 `csrc/engine/scheduler.hpp` 的 `struct Scheduler` 里。

```text
Python: LLMEngine.step
  → _C: Scheduler.schedule
      → csrc/engine/scheduler.hpp: _schedule()
          选序列、分配块（BlockManager）、算 batch 预算、生成 SchedulerOutputs
  → Python: Worker.execute_model_step
```

三个理由：

1. **热路径**：调度每步都跑，Python 的对象创建与 GIL 开销会直接变成 GPU 空转；
2. **状态本地性**：`Sequence`、block 表、空闲块链表都在 C++ 里，调度不需要每步跨语言拷贝；
3. **和 ZOS 配合**：调度结果直接喂给 C++ 的输入准备（`prepare_tensor_input_v4.cpp`），
   Python 只拿最终的 `InputMetadata`。

代价是**可读性**：读调度要同时会 Python 调用点与 C++ 结构。第 7 章会逐段拆
`scheduler.hpp`，并给 Python↔C++ 的接口对照表。

## 二、异步调度与 ZOS：把 CPU 时间藏进 GPU 时间

![图 2-1 运行时分层](img/fig-1-runtime.svg)

朴素的一步是"组批 → 执行 → 收结果"，CPU 组批时 GPU 闲着。DeepInfer 默认开启异步调度：
CPU 发起第 N 步执行后，立刻去准备第 N+1 步；第 N-1 步的结果在"下一轮"才被处理。

![图 2-2 异步调度](img/fig-2-overlap.svg)

图 2-2 的动画就是这条流水线。它的安全前提是两件事：

- **延迟释放**：结果晚一步到，所以被"结束"的序列不能立刻释放 KV/状态；
  `DeferredRelease`（`llm_engine.py:68`）攒着这批引用，等结果真的消费完再放。
- **输入准备不阻塞**：`zos.cpp` / `prepare_tensor_input_v4.cpp` 在 C++ 侧把调度结果
  摊成张量，避免 Python 侧逐字段拼装。

第 10 章会把这条链路（`_execute_model_async_step`、`flush_inflight_reqs`、copy stream、
`shm_broadcast`）完整走一遍。

## 三、DSpark：变长草稿 + 置信度调度验证

普通投机解码是"固定 k 个草稿，全部验证"。DSpark 不一样：**草稿长度可变**，并且用
置信度估计来决定验证预算。

![图 2-3 DSpark](img/fig-3-dspark.svg)

三个开关：

| 环境变量 | 作用 |
|---|---|
| `DEEPINFER_ENABLE_MTP_VARLEN` | 打开变长草稿 |
| `DEEPINFER_USE_NEXTN_DECODE` | 最大草稿宽度（默认 5，0 表示关闭投机） |
| `DEEPINFER_MAX_BACKTRACKING_TOKENS` | 业务允许的回滚上限，影响 CP 尾部保留 |

README 的说法是 "accelerate decoding with draft tokens and use confidence estimates to
schedule verification"。落到代码：草稿由 MTP 产生（`models/mtp/`），变长调度在
`csrc/engine/mtp_varlen.hpp`，验证的图在 `worker/target_sampling_cuda_graph_runner.py`。
第 16 章展开。

## 四、SWA bounded replay：prefill 只重放有界后缀

DeepSeek-V4.1 的解码层用滑动窗口注意力（SWA）。对一段很长的历史，**窗口外的 token 对
当前 query 不可见**，所以 prefill 时没有必要把整段历史都重新算一遍——只重放"窗口 +
可能回滚的长度"这段后缀就够了。

两个参数：

```python
# deepinfer/environ.py:207-214
DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = EnvVar.choice(default="off", choices=("off", "mask", "compact"))
DEEPINFER_YOCO_PREFILL_KEEP_TOKENS = EnvVar.int()
# 必须满足 KEEP_TOKENS >= window_size + DEEPINFER_MAX_BACKTRACKING_TOKENS
```

`mask` 保留全部 query、只收窄 SWA 可见域；`compact` 真正移除截断区的 query，减少
consumer 层计算。默认 `off`，要开必须显式给 `KEEP_TOKENS`。

为什么下限是 `window_size + max_backtracking`：回滚可能把已生成的后缀退回重算，保留段
必须覆盖"窗口 + 最坏回滚"，否则重算时会缺 KV。第 17 章推导这个上界。

## 五、batch-invariant 与 deterministic sampling

两个开关经常被混为一谈，但保证的东西不同：

| 开关 | 保证 | 代价 |
|---|---|---|
| `DEEPINFER_BATCH_INVARIANT=1` | 同一请求在不同 batch 组合下**logits 一致**（kernel/归约顺序固定） | 部分融合 kernel 不可用，吞吐下降 |
| deterministic sampling（`seq_seed`） | 同输入 + 同参数 + 同 seed 下**输出 token 序列一致** | 依赖上一条；还要关掉投机（`NEXTN_DECODE=0`） |

README 给的组合是：`DEEPINFER_BATCH_INVARIANT=1 DEEPINFER_ENABLE_MTP_VARLEN=0`，并给
`SamplingParams` 传固定的 `seq_seed`。第 8 章讲实现。

## 六、EPLB 与 PD 分离：有什么、缺什么

- **EPLB**：MoE 的专家副本按负载重排。本仓库有策略（`model_executor/eplb/policy.py`）
  与重排 kernel（`shuffle.py`/`shuffle_ops.py`），Ascend 侧还有 UDMA 版本（`csrc/eplb/asc/`）。
- **PD 分离**：`LLMEngine.init_pd_split`（`llm_engine.py:830`）与 `pe_*` 接口预留了
  prefill/decode 分工的钩子，但**编排、KV 传输、跨副本 LB 不在本仓库**。

```text
有：init_pd_split / pe_prepare_save_kvcache / pe_do_save_kvcache / EngineType.PROMPT/COMPLETION
缺：KV cache 系统、分离式编排、跨 DP 副本负载均衡（README 明说）
```

第 14、20 章分别讲 EPLB 与部署边界。

## 七、这些设计的代价

| 设计 | 代价（谁还账） |
|---|---|
| C++ 调度器 | 可读性、调试（要 gdb）、Python↔C++ 接口维护 |
| 异步调度 | 延迟释放、边界条件多（abort、prefill 混排、copy 时序） |
| DSpark | 验证预算与回滚逻辑复杂，配置错会退化甚至变慢 |
| SWA bounded replay | 保留长度算错会读到缺失 KV，必须严格满足下界 |
| batch-invariant | 牺牲融合 kernel，吞吐下降 |
| 只支持一个模型族 | 通用性差，但每处都能特化 |

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `csrc/engine/scheduler.hpp` | 1,431 行 | `Scheduler`（81）、`SchedulerOutputs`（44） |
| `csrc/engine/zos.cpp` | 307 行 | 零开销输入准备 |
| `csrc/engine/mtp_varlen.hpp` | 343 行 | 变长草稿调度 |
| `deepinfer/engine/llm_engine.py` | 1,050 行 | `DeferredRelease`（68）、`step`（889）、异步（980） |
| `deepinfer/environ.py` | 246 行 | MTP/YoCo/batch-invariant 开关 |
| `deepinfer/config.py` | 244 行 | `SchedulerConfig`（195） |
| `deepinfer/model_executor/eplb/policy.py` | — | 专家重排策略 |

## 常见误读

**误读 1：异步调度只是"提前组批"。**
实际：它要求延迟释放与 copy 时序配合，否则会释放正在被 GPU 读的 KV。

**误读 2：DSpark 就是 EAGLE。**
实际：DSpark 的草稿长度可变，验证预算由置信度调度，不是固定 k。

**误读 3：SWA replay 可以任意截断老 token。**
实际：保留段必须 ≥ 窗口 + 最大回滚；小于下界会读到缺失 KV。

**误读 4：开了 batch-invariant 就"结果一定可复现"。**
实际：还要求确定性采样（固定 seed、关投机），否则采样本身的随机性仍在。

**误读 5：仓库里有完整的 PD 分离。**
实际：只有接口预留；编排、KV 传输、LB 未开源。

## 自测

**1.** 为什么调度器放在 C++？给出两条与性能直接相关的理由。

<details><summary>参考答案</summary>

调度是每步都跑的 CPU 热路径，Python 对象/GIL 开销会变成 GPU 空转；C++ 侧直接持有
sequence 与 block 表，避免每步跨语言拷贝，并能与 ZOS 的输入准备在同一侧完成。

</details>

**2.** 异步调度为什么需要 `DeferredRelease`？

<details><summary>参考答案</summary>

结果晚一步才处理，被判定结束的序列其 KV/状态可能仍被在飞的 batch 引用；延迟释放攒到
结果消费完再放，避免 use-after-free。

</details>

**3.** DSpark 的"置信度"作用在哪一步？

<details><summary>参考答案</summary>

在验证前：用草稿 token 的置信度估计决定验证预算（验证多少、是否值得继续），从而在
接受率低时少花验证算力。

</details>

**4.** SWA 截断的 `KEEP_TOKENS` 下界是什么？为什么？

<details><summary>参考答案</summary>

`window_size + DEEPINFER_MAX_BACKTRACKING_TOKENS`。窗口内的 token 对当前 query 可见，
必须保留；回滚可能把后缀退回重算，所以还要覆盖最坏回滚长度。

</details>

**5.** `DEEPINFER_BATCH_INVARIANT` 与 `seq_seed` 分别保证什么？

<details><summary>参考答案</summary>

前者保证同一请求在不同 batch 组合下 logits 一致；后者保证采样在固定 seed 下可复现。
两者都开（并关掉投机）才得到端到端的确定性输出。

</details>

**6.** 本仓库的 PD 分离能做到什么程度？

<details><summary>参考答案</summary>

只有接口预留：`init_pd_split`、`pe_*` 保存/加载 KV 的钩子、`EngineType.PROMPT/COMPLETION`；
编排、KV 传输与跨副本 LB 不在仓库里。

</details>

## 延伸阅读

- `doc/inference_deployment_qa.md`：生产部署架构（PD/VE/LB 的位置）。
- [第 7 章 C++ 调度器](../07-cpp-scheduler/README.md)、[第 10 章 异步调度](../10-async-scheduling/README.md)。
- [第 16 章 DSpark](../16-dspark/README.md)、[第 17 章 SWA replay](../17-swa-replay/README.md)。
