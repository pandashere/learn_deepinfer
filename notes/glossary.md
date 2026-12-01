# DeepInfer 源码解读 · 术语表

本表是全课程的统一术语层：同一个概念在各章正文里只允许一种写法，遇到陌生词就回到这里查。
分组顺序与课程阅读顺序一致；每条末尾给出主要展开它的章节。

## 怎么用这份表

- 每条给四样东西：**中英对照名**、一到两句**机制解释**（这个对象是什么、在哪一步被谁读写）、
  落点文件、**主讲章节**。
- 落点只写文件、不带行号。行号会随 commit 移动，逐个可复核的行号放在章节正文里，
  由 `python3 tools/check_refs.py` 校验；本表只保证"这个文件真的存在、这个术语真的在这里定义"。
- 术语在多个章节出现时，链接指向**主要展开**它的那一章；其余章节只引用、不重讲。
- 想按顺序学，读章节；想在读代码时定位某个名字，用本表。
- 表末的"符号与缩写"是可独立使用的速查卡，正文里的缩写都能在那里展开。

## 译名约定

- `KV cache` 不译，首次出现可注"键值缓存"。同理 `worker`、`model runner`、`TileLang`、`nextn` 不译。
- `block` 首次写作"块（block）"，之后写"块"；`block table` 固定写"块表"；`block pool` 写"块池"。
- `prefill` / `decode` 写"预填充 / 解码"；`chunked prefill` 写"分块预填充"。
- `preemption` 写"抢占"，`admission` 写"准入"，`placeholder step` 写"占位步"。
- `scheduler` 有两层含义：Python 侧模块与 `csrc` 里的 C++ 对象。正文写"Scheduler（C++ 调度器）"时指后者。
- 投机解码侧：`draft` 写"草稿"，`target model` 写"目标模型"，`draft model` 写"草稿模型"。
- 本仓库没有 `sequence group` 这个对象：只有 `Sequence` 与 `SequenceMetadata`。
  旧 vLLM 资料里的"序列组"出现时按历史概念标注，不参与本表。
- C++ 侧类型名（`Scheduler`、`SchedulerOutputs`、`SequenceMetadata`、`BlockManager`）保持原拼写，
  中文名只作注释，避免与 Python 侧同名对象混淆。

## 一、入口与配置

**离线入口（LLM）** — 示例脚本唯一的门面类：构造时把 `EngineArgs` 变成配置与引擎，`generate` 把 prompt 变成请求、再把流式结果拼回调用方格式；它自己不做调度也不做计算。  
`源码落点`：`deepinfer/entrypoints/llm.py`  
→ [第 4 章](../lessons/04-llm-entry/README.md)
**引擎参数（EngineArgs）** — 调用方能设置的字段全集，带默认值；`create_engine_config` 把它按职责切成模型/缓存/并行/调度四份配置，字段名与示例脚本一一对应。  
`源码落点`：`deepinfer/engine/arg_utils.py`  
→ [第 4 章](../lessons/04-llm-entry/README.md)
**模型配置（ModelConfig）** — 描述模型身份与长度预算：解析后的 HF 配置、tokenizer、`max_model_len`，并在构造时推导出运行时位置上界与每步 token 上限。  
`源码落点`：`deepinfer/config.py`  
→ [第 5 章](../lessons/05-config-system/README.md)
**缓存配置（CacheConfig）** — 决定 KV 块怎么切、显存能吃多少：块大小、显存占比，以及只有 profile run 跑完才能回填的物理块数。  
`源码落点`：`deepinfer/config.py`  
→ [第 5 章](../lessons/05-config-system/README.md)
**并行配置（ParallelConfig）** — 记录 DP / CP / EP / ENP 四个轴的大小、本进程的 rank 与 world size，并校验各轴相乘能否整除这类约束；模型层的通信组划分以它为依据。  
`源码落点`：`deepinfer/config.py`  
→ [第 5 章](../lessons/05-config-system/README.md)
**调度配置（SchedulerConfig）** — C++ 调度器要读的全部上限：每步 token 预算、并发序列数、chunked prefill 开关、prefill 尝试间隔；字段名与 `scheduler.hpp` 构造函数里 cast 的名字逐字对应。  
`源码落点`：`deepinfer/config.py`  
→ [第 5 章](../lessons/05-config-system/README.md)
**序列长度上限（max_model_len）** — 用户声明的 prompt 加输出总长上限；块表最大长度、位置编码可用范围、候选块容量校验都由它推出来。  
`源码落点`：`deepinfer/config.py`  
→ [第 5 章](../lessons/05-config-system/README.md)
**运行时位置上界（runtime_max_model_len）** — 在 `max_model_len` 之上再叠加投机草稿与 ZOS 一步的余量，是"任何会写进位置数组的下标"的开区间上界。  
`源码落点`：`deepinfer/config.py`  
→ [第 5 章](../lessons/05-config-system/README.md)
**每步 token 上限（max_num_batched_tokens）** — 一个调度步最多送进 forward 的 query token 数；未显式给时由序列长度上限与并发序列数推导。  
`源码落点`：`deepinfer/config.py`  
→ [第 5 章](../lessons/05-config-system/README.md)
**块大小（block_size）** — 一个 KV 块装多少 token；本版本由 `resolved_tokens_per_block` 固定为 128（压缩后的计数），块表长度、slot mapping 与物理块数都按它换算。  
`源码落点`：`deepinfer/model_executor/model_metadata_utils.py`  
→ [第 5 章](../lessons/05-config-system/README.md)
**环境变量描述符（EnvVar）** — 非数据描述符：第一次读属性时才去 `os.getenv` 并做类型转换，结果写回类属性；之后每次访问只是锁内取一次缓存值，不再读环境变量。  
`源码落点`：`deepinfer/environ.py`  
→ [第 5 章](../lessons/05-config-system/README.md)
**重新装载（rearm）** — 把描述符重新装回类上、清掉已缓存的值，让下一次访问重读环境变量；测试里改完 env 靠它生效。  
`源码落点`：`deepinfer/environ.py`  
→ [第 5 章](../lessons/05-config-system/README.md)
**平台开关（DEEPINFER_ACCELERATOR）** — 选 `nvidia` 还是 `ascend` 分支；量化 scale 的打包格式、可用 kernel 选择、设备枚举方式都随它变。  
`源码落点`：`deepinfer/environ.py`  
→ [第 5 章](../lessons/05-config-system/README.md)
**模型配置解析（model_config_loader）** — 把 HF 的 `config.json` 读成 `AttrDict`、校验特化字段（如 `dspark_block_size` 必须为正），再把结果交给 `ModelConfig`。  
`源码落点`：`deepinfer/model_config_loader.py`  
→ [第 5 章](../lessons/05-config-system/README.md)
**多进程启动脚本（_launch.py）** — 示例里唯一把"每节点起几个 rank、rank 之间怎么 bootstrap"写全的脚本：先设 `RANK`/`WORLD_SIZE`，再按全局 data-parallel rank 分发子进程。  
`源码落点`：`examples/_launch.py`  
→ [第 4 章](../lessons/04-llm-entry/README.md)
**数据并行 rank（dp_rank）** — 一个独立引擎实例的编号；每 rank 一个进程、各持一整份权重，彼此只同步"还有没有活"与 KV 预算。  
`源码落点`：`examples/_launch.py`  
→ [第 4 章](../lessons/04-llm-entry/README.md)
**世界大小（WORLD_SIZE）** — 本次运行的**节点数**，不是 rank 总数；`_launch.py` 用"节点数 × 本节点 GPU 数"算 dp_size，再用 `RANK` 决定本节点负责哪几段。  
`源码落点`：`examples/_launch.py`  
→ [第 4 章](../lessons/04-llm-entry/README.md)
**分词器适配（tokenizer）** — 把 HF tokenizer 包成框架内部接口，并按 `tokenizer_compatibility`（`release` / `native`）决定 BOS/PAD 等特殊 token 是否修补。  
`源码落点`：`deepinfer/hugging_face/tokenizer.py`  
→ [第 4 章](../lessons/04-llm-entry/README.md)
**权重装载（weights）** — 按 HF 命名把 safetensors 分片映射到模块参数：先在 meta 设备建空壳、再逐块填真值，避免两份权重同时驻留显存。  
`源码落点`：`deepinfer/hugging_face/weights.py`  
→ [第 4 章](../lessons/04-llm-entry/README.md)

## 二、引擎与调度

**引擎（LLMEngine）** — 持有 worker、cache、scheduler 三件套的 Python 门面；`add_request` 管准入，`step` 把"调度 → 执行 → 处理输出"串成一轮。  
`源码落点`：`deepinfer/engine/llm_engine.py`  
→ [第 6 章](../lessons/06-llm-engine/README.md)
**调度步（step）** — 一轮完整推进：`schedule()` 定批、`execute_model_step` 跑 GPU、再处理输出并回收资源；课程里所有"每步"计数都以它为单位。  
`源码落点`：`deepinfer/engine/llm_engine.py`  
→ [第 6 章](../lessons/06-llm-engine/README.md)
**输出处理（_process_model_outputs）** — 把 GPU 侧采样结果翻译成序列状态变更：追加 token、判 EOS 与长度、构造 `RequestOutput`、通知块管理器回收。  
`源码落点`：`deepinfer/engine/llm_engine.py`  
→ [第 6 章](../lessons/06-llm-engine/README.md)
**请求输出（RequestOutput）** — 面向调用方的单 token 增量视图：本步新 token、累积文本、结束原因；对象本身由 C++ 侧池子分配，Python 只读。  
`源码落点`：`csrc/engine/outputs.hpp`  
→ [第 3 章](../lessons/03-request-lifecycle/README.md)
**输出池（RequestOutputPool）** — 预分配固定数量 `RequestOutput` 的对象池；每步只改字段不新建，把 Python/C++ 边界上的分配抖动压掉。  
`源码落点`：`csrc/engine/outputs.hpp`  
→ [第 6 章](../lessons/06-llm-engine/README.md)
**延迟释放（DeferredRelease）** — 本步产出的元数据、输出与克隆句柄必须等调用方读完才能归还，于是攒到下一轮 `pre_sampler_sync` 再统一放。  
`源码落点`：`deepinfer/engine/llm_engine.py`  
→ [第 6 章](../lessons/06-llm-engine/README.md)
**准入（admission）** — 判断一个请求能否在本步被调度：长度放不放得下、块够不够、槽位有没有；任一不满足就退回等待队列。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 6 章](../lessons/06-llm-engine/README.md)
**C++ 调度器（Scheduler）** — 维护等待/运行两个队列，决定本步的批组成与 token 预算、做块分配与抢占，最后吐出一份 `SchedulerOutputs`。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 7 章](../lessons/07-cpp-scheduler/README.md)
**调度输出（SchedulerOutputs）** — 一个调度步的结果清单：被调度的序列及其 `seqlens_q`、本步完成或被忽略的序列、实际 token 总数。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 7 章](../lessons/07-cpp-scheduler/README.md)
**等待队列（waiting）** — 尚未开始、或分块预填充还没跑完的序列，按 FIFO 排；每步先从这里取新序列把预算填满。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 7 章](../lessons/07-cpp-scheduler/README.md)
**运行队列（running）** — 已经开始、下一步可做解码的序列；块不够需要抢占时，也从这里挑牺牲者。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 7 章](../lessons/07-cpp-scheduler/README.md)
**序列（Sequence）** — 请求在 C++ 侧的实体：token 数组、状态机、块表、构造时抓下的采样标量，以及 MTP 草稿信息。  
`源码落点`：`csrc/engine/sequence.hpp`  
→ [第 7 章](../lessons/07-cpp-scheduler/README.md)
**序列元数据（SequenceMetadata）** — 每步从池里取一份、只活一步的只读视图；Python 侧拿它摊张量，不直接持有 `Sequence` 本体。  
`源码落点`：`csrc/engine/sequence.hpp`  
→ [第 7 章](../lessons/07-cpp-scheduler/README.md)
**序列状态（status）** — 十个取值的枚举，归成等待 / 运行 / 已结束三态；分配与回收只在确定的状态转移上发生。  
`源码落点`：`csrc/engine/sequence.hpp`  
→ [第 8 章](../lessons/08-sequence-sampling/README.md)
**采样标量（SamplingScalars）** — 构造 `Sequence` 时从 `SamplingParams` 抓下来的标量快照（温度、top-k、种子等），C++ 侧采样只读这份副本。  
`源码落点`：`csrc/engine/sequence.hpp`  
→ [第 8 章](../lessons/08-sequence-sampling/README.md)
**块管理器（BlockManager）** — 块表的唯一所有者：按需给序列分配物理块、维护引用计数，计数归零才把块还回空闲链。  
`源码落点`：`csrc/engine/block_manager.hpp`  
→ [第 7 章](../lessons/07-cpp-scheduler/README.md)
**块表（block table）** — 序列上"逻辑块号 → 物理块 id"的数组；attention kernel 靠它把逻辑位置翻译成显存地址。  
`源码落点`：`csrc/engine/sequence.hpp`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**引用计数（ref count）** — 一个物理块被几个序列共享；分支或前缀共享会让计数大于 1，只有归零才真正回池。  
`源码落点`：`csrc/engine/block_manager.hpp`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**分块预填充（chunked prefill）** — 把长 prompt 拆到多个调度步：每步只吃预算内的 token，剩下的下次继续，于是 prefill 与 decode 能混在同一批里。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 7 章](../lessons/07-cpp-scheduler/README.md)
**批内 token 数（num_batched_tokens）** — 本步真正送进 forward 的 query token 总数；预算用尽就停止往批里加序列。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 7 章](../lessons/07-cpp-scheduler/README.md)
**抢占（preemption）** — 块不够时把某个运行中序列踢回等待队列并收走它的块；被抢占的序列下次要从已有 token 重新预填充。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 7 章](../lessons/07-cpp-scheduler/README.md)
**占位步（placeholder step）** — 调度器没排出任何真实序列、但流水线仍要推进的一步：用 dummy 元数据跑一次空 forward，保持 ZOS 的步序对齐。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 3 章](../lessons/03-request-lifecycle/README.md)
**预填充尝试间隔（prefill_attempt_interval）** — NORMAL 引擎里"全员都有 prefill 活才集体做 prefill"的间隔，单位是解码步（默认 70）；各 rank 在两次之间攒待处理 prompt。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 7 章](../lessons/07-cpp-scheduler/README.md)
**CP 对齐（cp_align）** — 调度器把 `seqlen_q` 向 `cp_size * 2` 取整的步长，使每条序列在各 CP rank 上的切块边界能对齐。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 7 章](../lessons/07-cpp-scheduler/README.md)
**零开销调度（ZOS）** — 把第 N 步的输出处理挪到第 N+1 步 forward 之后执行，用 remap 表把两步的行序对上，使 CPU 侧调度不暴露在 GPU 空闲期。  
`源码落点`：`csrc/engine/zos.cpp`  
→ [第 10 章](../lessons/10-async-scheduling/README.md)
**在途请求（inflight reqs）** — 已下发 GPU、结果还没回到 CPU 的请求集合；ZOS 下它们不能在结果到达前被释放。  
`源码落点`：`deepinfer/engine/llm_engine.py`  
→ [第 10 章](../lessons/10-async-scheduling/README.md)
**执行步状态（WorkerStepState）** — 一次执行的元数据、采样结果与完成事件三件套，是跨步传递的执行侧状态。  
`源码落点`：`deepinfer/worker/zos_status.py`  
→ [第 10 章](../lessons/10-async-scheduling/README.md)
**重映射表（remap）** — 把本步第 i 行映射回上一步第 j 行的索引数组，`-1` 表示这一行是上一步不存在的新行。  
`源码落点`：`csrc/engine/zos.cpp`  
→ [第 10 章](../lessons/10-async-scheduling/README.md)
**采样前同步点（pre_sampler_sync）** — 每次 sample 之前触发的回调；延迟释放、状态保存这类必须与 GPU 对齐的活都挂在这里。  
`源码落点`：`deepinfer/worker/worker.py`  
→ [第 10 章](../lessons/10-async-scheduling/README.md)
**采样输入准备（prepare_sample）** — 采样前把每行的采样参数、随机流坐标与需要抑制的 token 集合算成张量，采样 kernel 只做查表与归约。  
`源码落点`：`csrc/engine/prepare_sample.cpp`  
→ [第 8 章](../lessons/08-sequence-sampling/README.md)

## 三、缓存与内存

**KV 缓存引擎（CacheEngine）** — 负责 KV cache 的显存初始化与布局：按模型配置算出每 token 字节数、每块形状，再把一大块显存切成各层的视图。  
`源码落点`：`deepinfer/worker/cache_engine.py`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**KV cache（KV 缓存 / 键值缓存）** — 存历史 token 的 K/V 张量；解码时每步只追加一格，预填充时一次写满 prompt 段，是显存占用的主要部分。  
`源码落点`：`deepinfer/worker/cache_engine.py`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**缓存视图（KVCache）** — 一个 dataclass 描述 `ica`（索引）、`ca`（压缩 attention）、`swa`（滑动窗口）三类张量的形状与 dtype；三者的格子大小互不相同。  
`源码落点`：`deepinfer/worker/cache_engine.py`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**块池（gpu_blocks）** — 所有层共用的一整块 `uint8` 显存，按 `[num_gpu_blocks, block_bytes]` 排布；块 id 就是它的一维下标。  
`源码落点`：`deepinfer/worker/cache_engine.py`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**物理块数（num_gpu_blocks）** — 可分配的块总数，由 profile run 按剩余显存回填；它直接决定 `BlockManager` 池子的大小。  
`源码落点`：`deepinfer/config.py`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**显存占比（gpu_memory_utilization）** — KV cache 允许占用的显存比例；调大能装更多块，但留给临时激活的空间随之变小。  
`源码落点`：`deepinfer/config.py`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**显存试跑（profile run）** — 启动时用假请求跑一遍接近上限的批，量出峰值激活占用，再反推能给 KV cache 留多少块。  
`源码落点`：`deepinfer/worker/model_runner.py`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**状态缓存（state cache）** — 按序列（而不是按块）分配的常驻状态区：滑动窗口 ring、压缩与索引 state 都住这里，生命周期跟着序列走。  
`源码落点`：`deepinfer/worker/cache_engine.py`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**状态块（StateBlock）** — state cache 中一个序列的物理布局：前面是必须落盘的 stored region，后面是只在本机保留的 dropped region，两段长度各自可算。  
`源码落点`：`deepinfer/worker/cache_engine.py`  
→ [第 17 章](../lessons/17-swa-replay/README.md)
**状态环（state ring）** — 滑动窗口按 token 位置取模覆盖写的环形缓冲；因此它只能容纳"窗口 + 运行时回滚余量 `R`"那么多位置（示例：窗口 512、`R = 16` → 528 个 ring 位置），写满即覆盖最早的格子。  
`源码落点`：`deepinfer/worker/cache_engine.py`  
→ [第 17 章](../lessons/17-swa-replay/README.md)
**落盘粒度（KVSTORE_GRAIN）** — state 落盘的对齐单位（128）；只有位置能被它整除时，截出来的窗口才是完整的，因此要在 ring 里多维护一段尾部。  
`源码落点`：`deepinfer/worker/cache_engine.py`  
→ [第 17 章](../lessons/17-swa-replay/README.md)
**状态截取（select_state_slice_to_store）** — 按 `last_hit_position` 从 ring 里截出要落盘的那一段；开启 extra-state 时先把 ring 重排成推理窗口，再按区间拷贝。  
`源码落点`：`deepinfer/worker/cache_engine.py`  
→ [第 17 章](../lessons/17-swa-replay/README.md)
**截断模式（YOCO truncation mode）** — `off` / `mask` / `compact` 三档：`mask` 保留全部 query 只收窄 SWA 可见域，`compact` 真正删掉截断区的 query 行以减少下游计算。  
`源码落点`：`deepinfer/environ.py`  
→ [第 17 章](../lessons/17-swa-replay/README.md)
**预填充保留窗口（KEEP_TOKENS）** — consumer 层预填充时保留的末尾 query 数；下界是 `window + 业务回退 B`（`DEEPINFER_MAX_BACKTRACKING_TOKENS`），而**不是** `window + 3*nextn + 1`——后者只放大 ring 容量，不要求 prefill 多算历史。  
`源码落点`：`deepinfer/environ.py`  
→ [第 17 章](../lessons/17-swa-replay/README.md)
**有界重放（bounded replay）** — 滑动窗口下预填充只重放末尾有界的一段后缀：更早的历史只影响已落盘的 state，不必重新计算整段。  
`源码落点`：`deepinfer/model_executor/input_metadata/yoco.py`  
→ [第 17 章](../lessons/17-swa-replay/README.md)
**生产者/消费者层（producer / consumer layer）** — 按下标切两层：前 `n_prefill_layer` 层做全量预填充并落 state，其后的 consumer 层只吃截断后的尾部。  
`源码落点`：`deepinfer/model_executor/models/v4_modules/yoco.py`  
→ [第 17 章](../lessons/17-swa-replay/README.md)
**截断前缀（clip_prefix）** — 一个预填充 chunk 里落在保留矩形之前、被丢弃的 query 行数；`compact` 模式按它重排 `cu_seqlens`。  
`源码落点`：`csrc/engine/input_metadata/prepare_tensor_input_v4.cpp`  
→ [第 17 章](../lessons/17-swa-replay/README.md)
**可见域透视表（pivot）** — 每行 query 用 4 个 `int32` 描述它可见的 KV 区间（滑窗与保留矩形的交集），插入索引前再由 kernel 展开成逐 token 下标。  
`源码落点`：`deepinfer/model_executor/input_metadata/yoco.py`  
→ [第 17 章](../lessons/17-swa-replay/README.md)
**业务回退上限（business backtracking, B）** — `DEEPINFER_MAX_BACKTRACKING_TOKENS`：业务侧一次最多撤掉多少个已产出 token，没有默认值；它决定 `KEEP_TOKENS` 的下界（`window + B`），与投机宽度无关。  
`源码落点`：`deepinfer/environ.py`  
→ [第 17 章](../lessons/17-swa-replay/README.md)
**运行时回滚余量（runtime backtracking, R）** — `get_runtime_backtracking_tokens = max(B, 3*max_nextn+1)`：决定 SWA ring 容量（`window + R`）与 `state_size_to_disk`，**不**参与 `KEEP_TOKENS` 下界。  
`源码落点`：`deepinfer/environ.py`  
→ [第 17 章](../lessons/17-swa-replay/README.md)
**状态槽位比例（DEEPINFER_NUM_STATE_SLOTS_RATIO）** — state 槽位数取 `max_num_seqs * 比例 + 1`；大于 1 的那部分是给预填充阶段临时占位留的。  
`源码落点`：`deepinfer/environ.py`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**token 记录（token record）** — 一个 token 在块里的定长字节，布局是 `[data | scale]`；读写与量化都共用同一套偏移计算，所以长度必须能被对齐整除。  
`源码落点`：`deepinfer/model_executor/layers/tilelang_ops/cache_common.py`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**压缩率（compress ratio）** — 每 N 个 token 合成一个压缩 KV 的倍数（`kv_compress_ratio`）；块内可放的 token 数随之除以 N，索引与可见域都要按压缩后的格子算。  
`源码落点`：`deepinfer/worker/cache_engine.py`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**压缩 KV（compressed KV）** — 模型侧把主 KV 合成为更短的表示，缓存只留压缩结果；attention 时按压缩率把位置映射回去。  
`源码落点`：`deepinfer/model_executor/models/v4_modules/compress.py`  
→ [第 13 章](../lessons/13-model-deepseek/README.md)
**窗口缓存（swa_cache）** — 滑动窗口注意力的缓存区，按序列分配、容量为 `window + R` 个 ring 位置，每 token 528 B（512 B FP8 数据 + 16 B UE8M0 scale）；窗口外的 token 不再参与可见域计算。  
`源码落点`：`deepinfer/worker/cache_engine.py`  
→ [第 17 章](../lessons/17-swa-replay/README.md)
**写缓存下标（slot_mapping）** — 每个 query token 该写进哪个物理格子的一维下标；`-1` 表示这一行不落缓存（占位或被截断）。  
`源码落点`：`csrc/engine/input_metadata/prepare_tensor_input_v4.cpp`  
→ [第 9 章](../lessons/09-kv-cache/README.md)
**写 KV 内核（store_kv_cache）** — 把本步算出的 K/V 按 `slot_mapping` 写进块池；预填充与解码走同一个入口，只是行数与布局不同。  
`源码落点`：`deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py`  
→ [第 9 章](../lessons/09-kv-cache/README.md)

## 四、执行与图

**worker 进程（Worker）** — 一个 GPU 进程里的执行者：持有模型与 KV cache，对外只暴露"跑一步"这一个动作。  
`源码落点`：`deepinfer/worker/worker.py`  
→ [第 11 章](../lessons/11-worker-model-runner/README.md)
**worker 基类（WorkerBase）** — 把设备初始化、cache 初始化、profile run、模型装载按固定顺序排好，子类只填执行细节。  
`源码落点`：`deepinfer/worker/base.py`  
→ [第 11 章](../lessons/11-worker-model-runner/README.md)
**执行一步（execute_model_step）** — worker 的入口：收一份 `SchedulerOutputs`，返回本步 token 与统计；占位步也走它，只是元数据是 dummy。  
`源码落点`：`deepinfer/worker/worker.py`  
→ [第 11 章](../lessons/11-worker-model-runner/README.md)
**模型执行器（ModelRunner）** — worker 里"把元数据变成一次前向"的那层：`_prepare_input`、`execute_main_model`、`execute_sample`、`post_process` 四段。  
`源码落点`：`deepinfer/worker/model_runner.py`  
→ [第 11 章](../lessons/11-worker-model-runner/README.md)
**输入元数据（InputMetadata）** — 摊平后的前向输入：按 token 连续排布的张量集合，含 `positions`、`slot_mapping`、各段长度与索引。  
`源码落点`：`deepinfer/model_executor/input_metadata/input_metadata.py`  
→ [第 11 章](../lessons/11-worker-model-runner/README.md)
**张量输入准备（prepare_tensor_input_v4）** — C++ 侧把调度结果摊成上面那套张量：算每行的历史长度、可见域、写缓存下标，并按平台补齐对齐。  
`源码落点`：`csrc/engine/input_metadata/prepare_tensor_input_v4.cpp`  
→ [第 11 章](../lessons/11-worker-model-runner/README.md)
**变长摊平（varlen flatten）** — 把"每序列变长"改写成"按 token 连续排布 + 一个长度前缀和数组"，kernel 只按行号取数，不再需要 batch 维。  
`源码落点`：`csrc/engine/input_metadata/prepare_tensor_input_v4.cpp`  
→ [第 11 章](../lessons/11-worker-model-runner/README.md)
**拷贝流（copy stream）** — 专职做主机到设备拷贝的 CUDA 流，与计算流用 event 同步；这样上载与上一步的计算能重叠。  
`源码落点`：`csrc/copy_streams.cpp`  
→ [第 10 章](../lessons/10-async-scheduling/README.md)
**固定内存（pinned memory）** — 页锁定、可被 DMA 直接读的主机内存；拷贝流只从这种缓冲发起异步拷贝，否则会退化成同步。  
`源码落点`：`csrc/copy_streams.cpp`  
→ [第 10 章](../lessons/10-async-scheduling/README.md)
**采样输入（SamplingInputs）** — 采样需要的全部原生结构：位置、温度、种子、top-k 掩码、MTP 行号；Python 侧只读快照。  
`源码落点`：`deepinfer/model_executor/sampling_inputs.py`  
→ [第 11 章](../lessons/11-worker-model-runner/README.md)
**前向输出（CausalLMForwardOutput）** — 主干前向的返回值，只有 `hidden_states`；logits 要等采样阶段的 lm_head 才产生。  
`源码落点`：`deepinfer/model_executor/model_output.py`  
→ [第 11 章](../lessons/11-worker-model-runner/README.md)
**后处理（post_process）** — 把 GPU 采样结果写回序列状态、回收这一步借用的缓冲；在 ZOS 下它被推迟一步执行。  
`源码落点`：`deepinfer/worker/worker.py`  
→ [第 11 章](../lessons/11-worker-model-runner/README.md)
**图捕获（graph capture）** — 把一段固定的 kernel 启动序列录成 CUDA Graph：捕获时跑一遍并记录依赖，之后一次 API 调用即可整体提交。  
`源码落点`：`deepinfer/worker/cuda_graph_runner.py`  
→ [第 12 章](../lessons/12-cuda-graph/README.md)
**重放（replay）** — 用 `graph.replay()` 提交整张图；要求输入输出仍是捕获时那批地址，所以输入必须写到固定缓冲里。  
`源码落点`：`deepinfer/worker/cuda_graph_runner.py`  
→ [第 12 章](../lessons/12-cuda-graph/README.md)
**桶（bucket）** — 预先选定的一组批尺寸，每档一张图；运行时按实际批大小向上取最近的桶，用填充补齐。  
`源码落点`：`deepinfer/worker/cuda_graph_runner.py`  
→ [第 12 章](../lessons/12-cuda-graph/README.md)
**图显存池（graph memory pool）** — 捕获期间分配的中间缓冲池，同一池的多张图可复用；池子不能与即时执行的分配交叠。  
`源码落点`：`deepinfer/worker/cuda_graph_runner.py`  
→ [第 12 章](../lessons/12-cuda-graph/README.md)
**捕获流（capture stream）** — 专供 warmup 与捕获的 side stream；捕获必须在这条流上完成，且期间不能有可见的 host 同步。  
`源码落点`：`deepinfer/worker/cuda_graph_runner.py`  
→ [第 12 章](../lessons/12-cuda-graph/README.md)
**填充（padding）** — 用假序列把 `total_q` 补到桶大小；假行不写缓存、不参与采样，只在 attention 里被 mask 掉。  
`源码落点`：`deepinfer/worker/cuda_graph_runner.py`  
→ [第 12 章](../lessons/12-cuda-graph/README.md)
**目标采样图（target sampling graph）** — 把 lm_head、温度/top-p 变换与投机验证那一段单独捕成图，因为它与主干的前向形状不同、捕获条件也不同。  
`源码落点`：`deepinfer/worker/target_sampling_cuda_graph_runner.py`  
→ [第 12 章](../lessons/12-cuda-graph/README.md)
**DFlash 图（DFlash graph）** — 草稿头（一次预测 `nextn` 个 token）的专用图；它的行数与主干不同，因此单独维护一套桶。  
`源码落点`：`deepinfer/worker/dflash_cuda_graph_runner.py`  
→ [第 12 章](../lessons/12-cuda-graph/README.md)
**解码性能缓存（decode perf cache）** — 逐档重放 CUDA Graph、用 CUDA event 量耗时的修剪均值，再跨 rank 取平均，得到批大小到毫秒的曲线；按模型与并行配置哈希落盘，下次直接复用，并交给 C++ 调度器（`decode_perf_curve`）做批大小取舍。  
`源码落点`：`deepinfer/worker/decode_perf_cache.py`  
→ [第 12 章](../lessons/12-cuda-graph/README.md)
**同步守卫（sync guard）** — `forbid_cuda_sync` 上下文：作用域内一旦出现 torch 能看见的 host 同步就报错，用来守住"捕获/下发期间不许同步"这条约束。  
`源码落点`：`deepinfer/utils.py`  
→ [第 12 章](../lessons/12-cuda-graph/README.md)
**图计时器（graph timer）** — 用 CUDA event 包住图里的各段来测分段耗时；结果由统计日志合并进每步输出。  
`源码落点`：`csrc/graph_timer/graph_timer.hpp`  
→ [第 12 章](../lessons/12-cuda-graph/README.md)
**目标采样（target sampling）** — 采样阶段里"lm_head + 温度/top-p/top-k + 投机验证"这一段，与草稿头产出的候选 token 在同一步里对齐。  
`源码落点`：`deepinfer/model_executor/layers/target_sampling.py`  
→ [第 12 章](../lessons/12-cuda-graph/README.md)

## 五、并行与算子

**并行组（process group）** — `dist.new_group` 建出的一组 rank；DP、CP、EP、ENP 各有自己的组，集合通信只在自己那个组内发生。  
`源码落点`：`deepinfer/model_executor/parallel_utils/parallel_state.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**张量并行（TP）** — 把单层权重切到多卡、每层再 all-reduce 的常规做法；**本仓库不提供这个轴**：`model_parallel_size` 直接等于 `context_parallel_size`，没有独立的 TP 组。  
`源码落点`：`deepinfer/config.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**数据并行（DP）** — 同一份权重跑不同请求，各副本独立解码；只在"还有没有活"与 KV 预算这两件事上做集合通信。  
`源码落点`：`deepinfer/model_executor/parallel_utils/parallel_state.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**上下文并行（CP）** — 把一条序列的 token 切给多张卡，attention 之前再 all-gather 回 KV；长 prefill 用它压首 token 延迟。  
`源码落点`：`deepinfer/model_executor/parallel_utils/parallel_state.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**专家并行（EP）** — 路由专家按 rank 切分，token 通过 all-to-all 送到专家所在的卡，算完再送回来。  
`源码落点`：`deepinfer/model_executor/parallel_utils/parallel_state.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**记忆表并行（ENP）** — Engram 的 n-gram 表按 rank 分片，查表时跨卡拉取；组大小可独立于 DP/CP 配置。  
`源码落点`：`deepinfer/model_executor/parallel_utils/parallel_state.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**全规约（all-reduce）** — 组内所有 rank 各出一个标量并归约成一致结果；这里用在 DP 的"是否还有未完成请求"与 KV 预算协商上，不用来同步梯度或权重。  
`源码落点`：`deepinfer/model_executor/parallel_utils/parallel_state.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**全收集（all-gather）** — 每 rank 交出自己那段、回收全组的总和；CP 下 attention 前用它把各卡持有的 KV 段拼齐。  
`源码落点`：`deepinfer/model_executor/parallel_utils/cp.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**全交换（all-to-all）** — 每个 rank 给每个 rank 发不同数据；MoE 的 dispatch（送 token 去专家）与 combine（送回结果）各是一次。  
`源码落点`：`deepinfer/model_executor/models/v4_modules/mlp.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**镜像布局（mirror layout）** — CP 预填充时每 rank 拿"头一段 + 尾一段"的 zigzag 分块，使因果 attention 的负载在卡间均匀。  
`源码落点`：`deepinfer/model_executor/layers/tilelang_ops/prepare_cp_mirror.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**反向索引（reverse index）** — 把 mirror 打乱后的行序还原成原始 varlen 行序的索引表；采样与输出都按还原后的行取数。  
`源码落点`：`deepinfer/model_executor/input_metadata/input_metadata.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**通信会话（CP session）** — CP 通信缓冲的一次租用期：进会话时申请、退出即失效，避免跨步持有对端地址。  
`源码落点`：`deepinfer/model_executor/parallel_utils/cp.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**用户缓冲管理（userbuffer）** — 统一分配 EP / CP / Engram 用的对称缓冲，按用途分池，减少注册通信域的重复开销。  
`源码落点`：`deepinfer/model_executor/parallel_utils/userbuffer.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**专家并行负载均衡（EPLB）** — 统计各专家一段时间内的负载，按策略重算"哪个副本放哪张卡"，再把专家权重搬过去。  
`源码落点`：`deepinfer/model_executor/eplb/__init__.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**逻辑/物理专家（logical / physical expert）** — 门控选出的是逻辑专家编号，卡上实际驻留的是它的物理副本；重排改变的是副本位置，不改变门控输出。  
`源码落点`：`deepinfer/model_executor/eplb/policy.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**重排（rearrangement）** — 一次 EPLB 动作：算新布局 → 生成搬运计划 → 执行拷贝 → 更新映射表；间隔由 `DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL` 控制。  
`源码落点`：`deepinfer/model_executor/eplb/__init__.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**对称内存（symmetric memory）** — 每个 rank 同地址布局、可被对端按地址直接读写的显存；EPLB 的 shuffle 靠这一性质省掉中转缓冲。  
`源码落点`：`deepinfer/model_executor/eplb/shuffle_ops.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**描述符表（descriptor table）** — Ascend UDMA 的批量拷贝清单，按 SoA 排布 `dst / src / bytes / peer / offset`；一条记录对应一次远端写。  
`源码落点`：`csrc/eplb/asc/udma_copy.cpp`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**专家搬移内核（shuffle）** — 按重排计划在不同 rank 之间搬运专家权重分片的那组拷贝调用，NVIDIA 与 Ascend 各有一套实现。  
`源码落点`：`deepinfer/model_executor/eplb/shuffle.py`  
→ [第 14 章](../lessons/14-parallel-eplb/README.md)
**注意力后端（attention backend）** — 层与 kernel 之间的薄封装：把层里的张量摊成某个具体内核的入参，换内核不改层代码。  
`源码落点`：`deepinfer/model_executor/layers/attention_backend.py`  
→ [第 15 章](../lessons/15-kernels/README.md)
**稀疏 MLA（sparse MLA）** — 每个 query 只对 top-k 个 KV 位置做注意力；k 与候选块由索引分支给出，而不是整段因果掩码。  
`源码落点`：`deepinfer/model_executor/layers/attention_backend.py`  
→ [第 15 章](../lessons/15-kernels/README.md)
**算子描述语言（TileLang）** — 用 Python DSL 描述 tile 级计算、再编译成设备内核的工具链；`tilelang_ops/` 下每颗算子都按同一套 DSL 书写。  
`源码落点`：`deepinfer/model_executor/layers/tilelang_ops/ops.py`  
→ [第 15 章](../lessons/15-kernels/README.md)
**内核工厂（*_tl factory）** — 参数化返回 `prim_func` 的函数，首次以某组参数调用时才编译并缓存；换形状就换一份编译产物。  
`源码落点`：`deepinfer/model_executor/layers/tilelang_ops/ops.py`  
→ [第 15 章](../lessons/15-kernels/README.md)
**融合门（fusion gate）** — 构造期算好的布尔量：满足条件就把 norm、rope、attention、cast 合成一颗内核，否则退回逐算子调用。  
`源码落点`：`deepinfer/model_executor/models/v4_modules/attn.py`  
→ [第 15 章](../lessons/15-kernels/README.md)
**逐 token 量化（per-token cast）** — 每行（或每 32 元素）配一个 fp8 scale 的量化方式；权重与激活的粒度不同，反量化时各乘自己的 scale。  
`源码落点`：`deepinfer/model_executor/layers/linear.py`  
→ [第 15 章](../lessons/15-kernels/README.md)
**缩放因子（scale factor）** — 量化用的比例系数；GPU 上按 int32 打包、NPU 上按 int16 打包，所以 kernel 读它的方式随平台变。  
`源码落点`：`deepinfer/platform.py`  
→ [第 15 章](../lessons/15-kernels/README.md)
**vendor 内核四件套（FlashMLA / DeepGEMM / DeepEP / DeepSelect）** — 以 submodule 引入、单独编译成 wheel 的外部内核：分别负责 MLA attention、GEMM、专家 all-to-all 与稀疏选择；仓库里只有空占位与构建脚本。  
`源码落点`：`scripts/build_vendor.sh`  
→ [第 15 章](../lessons/15-kernels/README.md)

## 六、特性（投机、采样、结构化输出、多模态与模型特化）

**置信度验证投机（DSpark）** — 本框架对"变长草稿 + 置信度验证"这套投机方案的称呼；源码里没有同名类，落地为 `dflash_cfg.dspark_*` 这批配置键与 DFlash 草稿头。  
`源码落点`：`deepinfer/model_executor/models/mtp/dflash.py`  
→ [第 16 章](../lessons/16-dspark/README.md)
**多头预测（MTP）** — 主模型之外的一组投机层：一次前向产出 `nextn` 个候选 token，再由目标模型一次验证多个位置。  
`源码落点`：`deepinfer/model_executor/models/mtp/dflash.py`  
→ [第 16 章](../lessons/16-dspark/README.md)
**变长草稿调度（MTP varlen）** — 允许同批内每个请求带不同长度草稿的调度形态：验证预算按请求分配，不要求全批同宽。  
`源码落点`：`csrc/engine/mtp_varlen.hpp`  
→ [第 16 章](../lessons/16-dspark/README.md)
**草稿宽度（nextn）** — 一次解码顺带猜的草稿 token 数（`DEEPINFER_USE_NEXTN_DECODE`，默认 5）；它同时决定位置余量与回滚余量。  
`源码落点`：`deepinfer/environ.py`  
→ [第 16 章](../lessons/16-dspark/README.md)
**变长草稿开关（DEEPINFER_ENABLE_MTP_VARLEN）** — 打开后每请求的验证长度可以不同；关掉时全批按同一宽度推进，调度更简单但预算浪费更多。  
`源码落点`：`deepinfer/environ.py`  
→ [第 16 章](../lessons/16-dspark/README.md)
**置信度头（confidence head）** — 挂在草稿头旁的分类头，为每个草稿位置输出一个接受概率，调度器据此决定送多少行去验证。  
`源码落点`：`deepinfer/model_executor/models/mtp/dflash.py`  
→ [第 16 章](../lessons/16-dspark/README.md)
**置信度（confidence rate）** — 置信度头对单个草稿 token 的接受概率预测值；温度由 `DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE` 调整（可逐位给不同温度）。  
`源码落点`：`deepinfer/model_executor/models/mtp/dflash.py`  
→ [第 16 章](../lessons/16-dspark/README.md)
**累乘接受率（accept_rate）** — 把逐位置信度累乘，得到"第 i 位之前的草稿都会被接受"的概率；调度器据此截断每个请求的验证长度。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 16 章](../lessons/16-dspark/README.md)
**前缀接受（prefix acceptance）** — 第一个被拒位置之后的所有草稿一律作废：接受具有前缀性质，不能跳着收后面已经"猜对"的位置。  
`源码落点`：`deepinfer/model_executor/layers/tilelang_ops/sampler.py`  
→ [第 16 章](../lessons/16-dspark/README.md)
**验证预算（verification budget）** — 本轮全批允许送进目标模型的 query 总数上限；超了就按接受率排序砍掉尾部草稿位置。  
`源码落点`：`csrc/engine/mtp_varlen.hpp`  
→ [第 16 章](../lessons/16-dspark/README.md)
**乐观推进（optimistic advance）** — 先按 `seqlen_q` 把序列长度推上去，等验证结果回来再按实际接受数修正，省掉一次同步等待。  
`源码落点`：`csrc/engine/sequence.hpp`  
→ [第 16 章](../lessons/16-dspark/README.md)
**回滚（rollback）** — 验证后只把序列的 token 计数改回实际接受数：KV 已经按乐观位置写进槽位，所以"回滚"改的是逻辑计数，物理槽位要等下一轮在同一位置覆盖写。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 16 章](../lessons/16-dspark/README.md)
**采样参数（SamplingParams）** — 一次请求的采样配置：温度、top-p/top-k、停止条件、种子、结构化输出绑定；构造 `Sequence` 时被抓成标量快照。  
`源码落点`：`deepinfer/sampling_params.py`  
→ [第 8 章](../lessons/08-sequence-sampling/README.md)
**序列种子（seq_seed）** — 每个请求一个 `uint64`，决定它的抽样随机流；同种子加同位置必得同一 token，与同批还有谁无关。  
`源码落点`：`deepinfer/sampling_params.py`  
→ [第 8 章](../lessons/08-sequence-sampling/README.md)
**确定性采样（deterministic sampling）** — 同输入、同参数、同种子必得同输出：随机数按"种子 + 采样位置"派生，不依赖任何全局 RNG 状态。  
`源码落点`：`deepinfer/sampling_params.py`  
→ [第 8 章](../lessons/08-sequence-sampling/README.md)
**教师强制（golden token）** — 用给定 token 顶替采样结果，用来对齐参考实现或构造测试；命中时该位置直接采用给定 id，不经过采样 kernel。  
`源码落点`：`deepinfer/sampling_params.py`  
→ [第 8 章](../lessons/08-sequence-sampling/README.md)
**批不变（batch-invariant）** — 同一 token 的计算结果与 batch 里还有谁无关：换批组成不改变归约顺序；`DEEPINFER_BATCH_INVARIANT` 打开后它会关掉若干融合内核，保证的是**数值**一致，token 一致只是推论。  
`源码落点`：`deepinfer/worker/runtime_config.py`  
→ [第 8 章](../lessons/08-sequence-sampling/README.md)
**采样位置（sample_position）** — 随机流坐标的第二项：本步采样发生在哪个 token 位置；它把采样结果与绝对位置绑定，从而与批组成解耦。  
`源码落点`：`csrc/engine/prepare_sample.cpp`  
→ [第 8 章](../lessons/08-sequence-sampling/README.md)
**采样输出（SamplerOutput）** — 一步采样的容器：采到的 token、验证通过的草稿、top-k 与 logprob 等旁路信息，以及采样后要跑的收尾函数。  
`源码落点`：`deepinfer/sequence.py`  
→ [第 8 章](../lessons/08-sequence-sampling/README.md)
**结构化输出（structured output）** — 用语法约束每步可采样的 token 集合：不合语法的 token 在采样前被掩码，输出必然能被解析器接受。  
`源码落点`：`deepinfer/structure_output/compiler.py`  
→ [第 18 章](../lessons/18-structured-output/README.md)
**编译产物（CompiledGrammar）** — 由 xgrammar 编译出的不可变自动机，可被多个 matcher 共享；同一份 schema 只编译一次，结果可缓存到磁盘。  
`源码落点`：`deepinfer/structure_output/compiler.py`  
→ [第 18 章](../lessons/18-structured-output/README.md)
**匹配器（matcher）** — 持有自动机当前状态的对象：给出下一步的允许集合，并在 token 落定后推进状态；回滚时按历史恢复。  
`源码落点`：`deepinfer/structure_output/matcher.py`  
→ [第 18 章](../lessons/18-structured-output/README.md)
**位掩码（bitmask）** — 每个 token 一位的 `int32` 数组，1 表示允许；由 matcher 按当前状态刷新，采样时把 0 对应的 logits 压成不可选。  
`源码落点`：`deepinfer/structure_output/mask.py`  
→ [第 18 章](../lessons/18-structured-output/README.md)
**触发序列（trigger tokens）** — 出现这段 token 之后语法才开始生效，之前按普通采样走；matcher 只在命中触发序列后才接管状态。  
`源码落点`：`deepinfer/structure_output/matcher.py`  
→ [第 18 章](../lessons/18-structured-output/README.md)
**绑定 token（bound token）** — 绑定生效后由它强制逐 token 走完触发序列，再进入语法状态机；这期间模型不能自由选。  
`源码落点`：`deepinfer/structure_output/matcher.py`  
→ [第 18 章](../lessons/18-structured-output/README.md)
**状态账本（so_status）** — 序列上的结构化输出字段：0 未生效 / 1 待首步 / 2 生效 / -1 判死；调度器按它决定本步要不要传掩码。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 18 章](../lessons/18-structured-output/README.md)
**视觉编码器（VE）** — 把图像 patch 编成向量的 ViT；产物经对齐器投影后替换占位 token 的 embedding，图像本身不进语言模型词表。  
`源码落点`：`deepinfer/model_executor/models/vision_encoder/vit.py`  
→ [第 19 章](../lessons/19-multimodal/README.md)
**图像处理器（image processor）** — 规划 resize 几何、算出每图在 ViT 里的 patch 网格，并据此决定展开后要占多少个 token。  
`源码落点`：`deepinfer/ve/processor/image_processor.py`  
→ [第 19 章](../lessons/19-multimodal/README.md)
**占位展开（placeholder expansion）** — 把 prompt 里 1 个占位符换成 `1 + N` 个图像 token，N 由图像几何算出；序列总长在这一步定稿。  
`源码落点`：`deepinfer/ve/multimodal_processor.py`  
→ [第 19 章](../lessons/19-multimodal/README.md)
**图像 token（image token）** — 用 `vocab_size + ImageTokenOffset.IMAGE` 这类越界 id 当哨兵，标记"这个位置要放图像 embedding"。  
`源码落点`：`deepinfer/multimodal_tokens.py`  
→ [第 19 章](../lessons/19-multimodal/README.md)
**模态类型（mm_token_type）** — 每个 token 的模态与子类型，作为旁路张量随序列传递；模型据此决定哪些位置跳过文本路径。  
`源码落点`：`deepinfer/multimodal_tokens.py`  
→ [第 19 章](../lessons/19-multimodal/README.md)
**对齐器（aligner）** — 把 ViT 输出下采样并投影到语言模型 hidden 维度的层；下采样比决定一个 patch 网格最终折算成几个 token。  
`源码落点`：`deepinfer/model_executor/models/vision_encoder/vl_aligner.py`  
→ [第 19 章](../lessons/19-multimodal/README.md)
**图像区间掩码（images_seq_mask）** — 标记哪些位置属于图像类 token 的布尔掩码；scatter 图像 embedding 时按它定位，不必再扫一遍 id。  
`源码落点`：`deepinfer/model_executor/models/deepseek_vl.py`  
→ [第 19 章](../lessons/19-multimodal/README.md)
**多路残差（mHC）** — 把残差流扩成 `hc_mult` 路，每层用学出来的 pre/post mix 系数把多路合成回主干；比单路残差多一组可训练混合参数。  
`源码落点`：`deepinfer/model_executor/models/v4_modules/hc.py`  
→ [第 13 章](../lessons/13-model-deepseek/README.md)
**记忆痕迹（Engram）** — 按 n-gram 哈希查一张分片表，把查到的向量门控注入 residual；表按 rank 分片，因此总规模可以远超单卡放得下的量。  
`源码落点`：`deepinfer/model_executor/models/v4_modules/engram.py`  
→ [第 13 章](../lessons/13-model-deepseek/README.md)
**稀疏索引（indexer / topk）** — 为每个 query 只挑 topk 个压缩块参与 attention；索引由一条独立的稀疏打分路径给出，再交给注意力内核。  
`源码落点`：`deepinfer/model_executor/models/v4_modules/index_attn.py`  
→ [第 13 章](../lessons/13-model-deepseek/README.md)

## 七、部署与观测

**引擎类型（EngineType）** — `NORMAL` / `PROMPT` / `COMPLETION` 三个角色；它还决定默认是否开 ZOS（`NORMAL` 与 `COMPLETION` 开，`PROMPT` 关）。  
`源码落点`：`deepinfer/engine/engine_type.py`  
→ [第 20 章](../lessons/20-pd-deployment/README.md)
**预填充角色（PROMPT）** — 只做预填充的引擎：把 prompt 跑完、交出 KV 与 state，不承担逐 token 生成。  
`源码落点`：`deepinfer/engine/engine_type.py`  
→ [第 20 章](../lessons/20-pd-deployment/README.md)
**解码角色（COMPLETION）** — 只做解码的引擎：接收已有 KV，从某个位置继续逐 token 生成；PD 分离里它是后半段。  
`源码落点`：`deepinfer/engine/engine_type.py`  
→ [第 20 章](../lessons/20-pd-deployment/README.md)
**分离式部署（PD split）** — 把预填充与解码放到不同引擎、不同机器上跑，各自按自己的资源特征扩缩；本仓库只有钩子与部署文档，没有编排层。  
`源码落点`：`deepinfer/engine/llm_engine.py`  
→ [第 20 章](../lessons/20-pd-deployment/README.md)
**分离初始化（init_pd_split）** — 基类里的空实现虚函数，注释写明"初始化 PD 分离需要的数据结构"；子类覆盖它才真正接入分离链路。  
`源码落点`：`deepinfer/engine/llm_engine.py`  
→ [第 20 章](../lessons/20-pd-deployment/README.md)
**pe_ 前缀钩子（pe_prepare_save_kvcache / pe_do_save_kvcache）** — 把"保存 KV"拆成准备与执行两段，中间留给跨引擎传输；没有子类实现时两步都什么也不做。  
`源码落点`：`deepinfer/engine/llm_engine.py`  
→ [第 20 章](../lessons/20-pd-deployment/README.md)
**已预填充队列（prompted）** — 已算完预填充、等进运行队列的中间态，元素是 `(序列, 是否 fork)`；本仓库里唯一写入方是 `fork_seq`；调度器从队头把它们转进 `running`，已结束的转进 finished。  
`源码落点`：`csrc/engine/scheduler.hpp`  
→ [第 20 章](../lessons/20-pd-deployment/README.md)
**状态快照缓冲（copy_state）** — decode 步把 state 槽拷出的 device 缓冲，默认 `None`、由子类在 `init_pd_split` 里分配；`copy_decode_states` 只下发拷贝不等待，完成与否由 `copy_state_event` 标记，未建缓冲时整条路径直接跳过。  
`源码落点`：`deepinfer/engine/llm_engine.py`  
→ [第 20 章](../lessons/20-pd-deployment/README.md)
**校验角色（CHECK）** — 部署问答里的第三种入口角色：只拿元数据做前缀哈希链匹配、算出命中长度，不跑模型；本仓库 `EngineType` 只有 NORMAL/PROMPT/COMPLETION，没有这个枚举值。  
`源码落点`：`doc/inference_deployment_qa.md`  
→ [第 20 章](../lessons/20-pd-deployment/README.md)
**三类实例（VE / PE / CE）** — 线上把视觉编码、预填充、解码拆成三类独立实例分别扩缩，使 TTFT 与 TBT 各自可控；仓库只提供 PE/CE 的引擎类型枚举与 VE 的模型代码，实例编排不在仓库内。  
`源码落点`：`doc/inference_deployment_qa.md`  
→ [第 20 章](../lessons/20-pd-deployment/README.md)
**宽专家并行（Wide-EP）** — 解码侧把 EP/DP 拉到 64—128 的部署形态，用更大的专家并行摊薄每步读专家权重的显存流量；代价是专家负载更难均衡，因此必须配 EPLB。  
`源码落点`：`doc/inference_deployment_qa.md`  
→ [第 20 章](../lessons/20-pd-deployment/README.md)
**部署问答（inference_deployment_qa.md）** — 官方对生产部署的回答：为什么用分离式、CP 与 DP 的取舍、缓存分层与调度原则；仓库里唯一讲"线上怎么摆机器"的文档。  
`源码落点`：`doc/inference_deployment_qa.md`  
→ [第 20 章](../lessons/20-pd-deployment/README.md)
**NUMA 拓扑与绑核（deep_cluster.topology）** — 探测节点与 NUMA 关系，把进程和它的通信缓冲钉在同一个节点的 CPU 上，减少跨节点访存。  
`源码落点`：`deep_cluster/topology/bind.py`  
→ [第 20 章](../lessons/20-pd-deployment/README.md)
**算力估算器（FlopsEstimator）** — 按每序列的 `seqlen_q`/`seqlen_k` 与窗口、截断模式算 attention 与总 FLOPs；但只有 `log_stats=True` 时它才被挂到 `SchedulerOutputs` 上（`scheduler.hpp:742`，否则指针为空、FLOPs 恒 0），所以它**只喂 `attn_tflops`/`total_tflops` 与 MFU 统计，不参与批上限决策**；真正的上限是 `max_num_batched_tokens`、`max_num_seqs`、`DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K` 与 `decode_perf_curve`。  
`源码落点`：`csrc/engine/flops_estimator.hpp`  
→ [第 21 章](../lessons/21-perf-engineering/README.md)
**统计日志（StatsLogger）** — 每步把统计塞进队列、由后台线程格式化输出，日志线程不阻塞 `step`；输出间隔由 `DEEPINFER_LOGGING_INTERVAL_STEP` 控制。  
`源码落点`：`deepinfer/engine/stats_logger.py`  
→ [第 21 章](../lessons/21-perf-engineering/README.md)
**单步统计（StepStats）** — 一个 step 的原始量，dataclass 共 **14** 个字段：步型、序列数、批内 token 数、`sum_seqlen_qxk`、`max/min_seqlen_k`、attention 与总 TFLOPs、首 token 延迟、GPU 命中 token 数、生成量/验证量/预测接受率、MoE 负载。  
`源码落点`：`deepinfer/engine/stats_logger.py`  
→ [第 21 章](../lessons/21-perf-engineering/README.md)
**窗口聚合（Aggregates）** — 把最近若干步按时间窗口汇总出的指标：TPS、MFU、nextn 接受率、缓存占用、被抢占与中止计数。  
`源码落点`：`deepinfer/engine/stats_logger.py`  
→ [第 21 章](../lessons/21-perf-engineering/README.md)
**首 token 延迟（TTFT）** — 从请求入队（`arrival_time`）到第一个 token 写回的时间；每个**打日志的步**打印当步 `first_token_latencies` 的 max 与 mean（不是窗口聚合），它由排队时间加一次预填充构成。  
`源码落点`：`deepinfer/engine/stats_logger.py`  
→ [第 21 章](../lessons/21-perf-engineering/README.md)
**草稿命中率（nextn_rate）** — 窗口内实测的草稿接受率；与 `predicted_accept_rate` 对照，可以看出置信度头是否校准。  
`源码落点`：`deepinfer/engine/stats_logger.py`  
→ [第 21 章](../lessons/21-perf-engineering/README.md)
**算力利用率（MFU）** — 窗口内实测 TFLOPs/s ÷ 卡数（`model_parallel_size`）÷ 该平台写死的 BF16 峰值，衡量 GPU 有多少时间在做有效浮点运算而不是等数据。  
`源码落点`：`deepinfer/engine/stats_logger.py`  
→ [第 21 章](../lessons/21-perf-engineering/README.md)
**缓存占用（gpu_cache_usage）** — GPU 上 KV 块的占用比例，分母是 `num_gpu_blocks - 1`（留一块余量）；逼近 1 就意味着下一步要么抢占、要么让新请求继续排队。  
`源码落点`：`deepinfer/engine/stats_logger.py`  
→ [第 21 章](../lessons/21-perf-engineering/README.md)
**专家不均衡度（moe_load_balance_ratio / moe_lb）** — 各 rank 专家 token 数的**最大值与平均值之比**（`sum(max)/sum(avg)`；payload 是 `(avg, max)` 两个计数，不是"最忙/最闲"两端的直接相除），1 表示完全均衡。  
`源码落点`：`deepinfer/engine/stats_logger.py`  
→ [第 21 章](../lessons/21-perf-engineering/README.md)
**批填充率（batch_pct）** — 本步 token 数 ÷ 该步型的预算：decode 分母是 `max_num_seqs × (1+nextn)`，prefill 分母是 `max_num_batched_tokens`；decode 步天然很低，判断"批没排满"要结合 `running`/`pending` 而不是只看它。  
`源码落点`：`deepinfer/engine/stats_logger.py`  
→ [第 21 章](../lessons/21-perf-engineering/README.md)
**稳态窗口（steady window）** — benchmark 的测量区间：只统计 `flushed=False` 的相邻步，预热步与 EPLB 统计刷新的那一步都剔除；窗口内拿不到 clean 区间时直接返回空结果。  
`源码落点`：`examples/benchmark.py`  
→ [第 21 章](../lessons/21-perf-engineering/README.md)
**EPLB flush 相位（align_lb_stat_flush_phase）** — 把测量窗口与 EPLB 的统计刷新错开：开始测量前先空跑若干步，使接下来 `window_steps` 步内不发生 flush；窗口必须小于 `DEEPINFER_MOE_LB_STAT_INTERVAL`，否则直接断言失败。  
`源码落点`：`examples/benchmark.py`  
→ [第 21 章](../lessons/21-perf-engineering/README.md)
**profile 服务（profile server）** — 每个引擎进程一个 HTTP 服务：`POST /profile` 采 `num_steps` 个 step 并落盘，端口为 `PORT_BASE + driver_gpu_id`，默认关闭。  
`源码落点`：`deepinfer/engine/profile_server.py`  
→ [第 21 章](../lessons/21-perf-engineering/README.md)
**共享内存广播（shm_broadcast）** — 一个 writer、多个 reader 的环形共享内存，帧格式是 8 字节长度头加 pickle 载荷；本仓库用它做 CP 组内的对象广播（`cp_broadcast_object`），小对象走它比走 NCCL 便宜。  
`源码落点`：`deepinfer/distributed/shm_broadcast.py`  
→ [第 10 章](../lessons/10-async-scheduling/README.md)

## 维护约定

- 新增术语时先在本表登记，再在章节里使用；章节写作规范里的"术语统一表"优先于本表。
- 落点写文件不写行号：行号随 commit 变动（基线见 `docs/source-map.md`），章节里的 `路径:行` 由 `tools/check_refs.py` 逐条校验。
- 本表不收录本仓库确实不存在的东西：例如在线服务的 `prefix caching` 落盘层、跨副本负载均衡器、
  PD 分离的编排器都只有接口或文档，没有实现，因此不给"落点"。
- PD/部署类术语指向第 20 章，指标/工具类术语指向第 21 章；同一术语在别章只引用、不重讲。

## 符号与缩写

| 缩写 | 全称 | 说明 |
|---|---|---|
| TP | tensor parallel，张量并行 | 切权重、每层 all-reduce；**本仓库不提供这个轴**，`model_parallel_size` 等于 CP 大小。 |
| DP | data parallel，数据并行 | 一份权重跑不同请求，只同步有无活与 KV 预算。 |
| CP | context parallel，上下文并行 | 一条序列的 token 切给多卡，attention 前 all-gather。 |
| EP | expert parallel，专家并行 | 专家按 rank 切分，token 走 all-to-all。 |
| ENP | engram parallel | Engram n-gram 表的分片并行，组大小可独立配置。 |
| MTP | multi-token prediction | 一次前向出多个候选 token 的投机结构。 |
| DSpark | — | 本框架对"变长草稿 + 置信度验证"投机方案的名字，源码里体现为 `dflash_cfg.dspark_*`。 |
| ZOS | zero-overhead scheduling，零开销调度 | 把输出处理推迟一步，使 CPU 调度不占 GPU 空闲期。 |
| SWA | sliding window attention，滑动窗口注意力 | 每个 query 只看窗口内的 key。 |
| YoCo | You Only Cache Once | 分层重放策略：前段层全量预填充并落 state，后段层只吃有界尾部。 |
| VE | vision encoder，视觉编码器 | 把图像 patch 编成向量的 ViT；线上可单独成为一类实例。 |
| PD | prefill / decode，分离式部署 | 预填充与解码分引擎、分机器运行；部署问答里还有只算命中长度的 CHECK 角色，仓库未实现。 |
| KV | key / value | 注意力缓存的两类张量，合称 KV cache。 |
| KVSTORE | KV 存储 / 落盘层 | state 与 KV 的持久化视角，粒度对齐 128。 |
| MLA | multi-head latent attention | DeepSeek 系列的低秩注意力，KV 以 latent 形式缓存。 |
| MoE | mixture of experts | 稀疏激活的专家层，存在负载不均衡问题。 |
| EPLB | expert parallel load balancing | 按负载重排专家副本位置。 |
| PE / CE | prefill engine / completion engine | 预填充实例与解码实例，对应 `PROMPT` / `COMPLETION` 两个引擎类型。 |
| TTFT | time to first token | 首 token 延迟，按当步 max 与 mean 打印。 |
| TPOT | time per output token | 派生量：相邻 decode 步间隔 ÷ 每步 token 数；日志不单列该字段，部署文档用 TBT 表述同一指标。 |
| MFU | model FLOPs utilization | 有效算力占峰值的比例。 |
| TPS | tokens per second | 吞吐；日志里另有 SPS（每秒序列数）。 |
| TBT | time between tokens | 相邻 token 间隔，与 TPOT 同义，见部署文档。 |
| UDMA | unified DMA | Ascend 上的批量远端拷贝通道，按描述符表执行。 |
| DFlash | — | 草稿头的实现名，内含置信度头与 `nextn` 个投机层。 |
| GEMM | general matrix multiply | 通用矩阵乘，linear 类内核的统称。 |
| OOM | out of memory | 显存不足；KV 不足时调度器先抢占，激活峰值超出则只能调小批或显存占比。 |

