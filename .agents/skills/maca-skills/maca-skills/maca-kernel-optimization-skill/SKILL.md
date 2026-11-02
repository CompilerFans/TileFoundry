---
name: maca-kernel-optimization
description: "Use when profiling has already identified a specific MXMACA kernel hotspot and the task is code-level tuning inside that kernel, such as memory transactions, shared/register staging, synchronization, pipeline details, resource pressure, occupancy, or compiler-option experiments."
---

# MACA Kernel Optimization Guide (MXMACA)

版本：v1.8（2026-10-16）

本技能是 `maca-kernel-dev-and-opt` 工作流下的 **kernel 优化落地卫星**。端到端开发流程、是否先补 profiling、是否先做并行模式选型，以及跨 skill 调度由 `maca-kernel-dev-and-opt` 负责；本技能只在问题已经收敛到 kernel 内部改动时给出 MXMACA 约束下的优化方案。

## 1. 先判定是不是 kernel 问题

先分三类：

- **执行编排问题**：default stream、events、memcpy overlap、全局同步、host orchestration
  转到 `maca-runtime-optimization`
- **瓶颈还不清楚**：只知道“慢”，但不知道是 memory、compute、latency 还是 sync
  交回 `maca-kernel-dev-and-opt`，由主流程调用 `maca-kernel-profiling`
- **已知热点在 kernel 内，但不确定该套哪种结构**
  交回 `maca-kernel-dev-and-opt`，由主流程调用 `maca-parallel-patterns`

如果这一步没做，后面的 block size、unroll、寄存器参数大概率是在盲调。

## 2. 先测量，不先改代码

- **先用 `mx-smi` 观察目标 GPU 是否被其他进程或任务占用**。如果存在外部负载、利用率异常波动，或温度 / 频率状态明显不稳，先排除干扰再做性能结论；具体命令和字段解释转到 `maca-mx-smi`。
- **同时检查并优先开启 `persistence mode`**。最小命令可用 `mx-smi --show-persistence-mode -i <GPU-ID>`；若未开启，优先使用 `mx-smi --set-persistence-mode 1 -i <GPU-ID>`。该模式默认关闭，且重启后恢复默认值。做性能优化、回归对比和短 kernel 测量时，开启后通常更稳定、波动更小，也更不容易把设备从空闲态恢复的成本混进结果里。
- **kernel 优化优先比较 GPU kernel 时间**。默认优先用 GPU event；如果是 PyTorch 场景，优先用 `torch.profiler` 看 GPU kernel 时间。
- **必须先说明计时口径，再比较性能**。`event elapsed time`、host 侧 CPU 打点、`torch.profiler` 中的 GPU kernel 时间、其他 profiler 给出的 kernel/device 时间不能混用。
- **必须写清是否包含 launch / sync / memcpy / host 预处理**。尤其是 us 级小 kernel，CPU 侧打点很容易被 launch 和同步开销主导，不能把它直接当成纯 kernel 退化或提升。
- **如果目标是体现 kernel 优化收益，不要默认用 CPU 时间做主结论**。CPU 打点更适合端到端口径；kernel 优化本体应优先看 GPU event 或 `torch.profiler` 的 device/kernel 时间。
- 先固定输入规模、数据类型、layout、stream、编译选项，以及是否启用 graph / fusion / autotune。
- 先做足够 warm-up，让首次编译、缓存建立、页错误和升频等影响退出统计区间。
- 正式计时时必须说明迭代次数；样本过少时，不要解释微小差异。
- 必须同时报告波动，至少给出 `min/avg/max` 或 `avg + stddev`；如果差异落在波动范围内，不解释成收益。
- 先分离 kernel 时间与 copy / sync / launch gap。
- **如果上述信息不完整，先补测量条件，不要直接给优化结论。**

## 3. 先做瓶颈归因

优先把热点分成四类：

- **memory-bound**
- **compute-bound**
- **latency-bound**
- **sync-bound**

### 3.1 任务特征分析

在做瓶颈归因前，先明确任务的计算特征：

| 特征 | 判断依据 | 优化方向 |
|:-----|:---------|:---------|
| 纯 vector 计算 | 无 `T.gemm`，全是 elementwise/reduce | 带宽优先，向量化 load/store |
| 纯 tensor core 计算 | `T.gemm` 占主导，K 维大 | 算力优先，MMA 利用率 |
| 混合计算 | `T.gemm` + elementwise/reduce | 分别优化两条路径 |

### 3.2 Roofline 分析

可以借用 roofline 视角做第一层判断：如果算术强度低，先怀疑数据复用和访存；如果算术强度高但吞吐仍差，再看 math path、issue rate 和结构选择。

**C500 参考参数**（仅在已确认目标设备是 C500 或项目基线明确采用 C500 时使用）：
- 带宽：1.8 TB/s
- INT8 算力：480 TFLOPS
- BF16/FP16 算力：240 TFLOPS

**Ridge point**：
- FP16：240 TFLOPS / 1.8 TB/s ≈ 133 FLOPs/byte
- INT8：480 TFLOPS / 1.8 TB/s ≈ 267 FLOPs/byte

**分析方法**（先不考虑正确性，测算上限）：
1. **带宽瓶颈**：先只读数据，不加计算逻辑，测数据带宽是否达到峰值
2. **算力瓶颈**：先只跑 MMA 逻辑，不加访存，测算力是否达到峰值
3. **混合**：在带宽和算力分别接近峰值后，再组合测试

**参考**：`maca-kernel-profiling` 的 roofline 分析工具

### 3.1 公开 GPU / CUDA 优化资料的可迁移路线

外部 CUDA 文档和博客只作为方法论来源，不能直接替代 MXMACA 约束。落地时按下面顺序翻译：

1. **先 profile**：确认热点 kernel、计时口径、roofline 区域和主要 stall，不凭直觉改代码。
2. **先减字节**：减少 global memory 往返、中间写回和重复读。
3. **先修事务**：保证连续、对齐、coalesced，再考虑更宽 vector load/store。
4. **再加复用**：用 shared/register 保留会被多次使用的数据，但必须证明复用收益大于 staging 成本。
5. **清理片上冲突**：shared layout、padding、swizzle、transpose-on-load 都是 bank conflict 工具，先选最简单可验证方案。
6. **平衡资源**：寄存器、shared、waves、ILP 互相牵制；occupancy 不是目标，spill 和事务质量同样重要。
7. **最后做重叠**：只有 copy 和 compute 路径都清楚后，再加 double buffering / pipeline。
8. **单变量实验**：每次只改一种结构变量，并记录 shape、吞吐、波动、寄存器、shared footprint 和正确性。

## 4. 最高优先级：算法与数据流

这是第一优先级，因为它通常决定收益上限：

- 减少 global memory 往返和中间写回
- 尽可能 fusion 相邻步骤
- 提高线程 / wave / block 内的数据复用
- 通过 tile/blocking 让数据停留在 shared / register 中
- 把 irregular stride / gather-scatter 改写成更规则的数据布局

如果这一步没做好，后面的 launch 参数和编译器开关通常只是小修小补。

## 5. 最高优先级：访存路径

### 5.1 Global memory

- 先解决 coalescing，再谈其他优化。
- 优先保证 128B cacheline 粒度的连续访问，避免 partial cacheline read/write。
- **当读写连续性无法同时满足时，优先保证写路径连续**；读侧再通过数据重排、shared staging 或两阶段处理补偿。
- 能向量化时优先使用 128-bit（16-byte）对齐的 vectorized load/store。
- 大位宽合并访问的收益：减少 instruction transaction 数量，降低指令队列堵塞风险。
- 避免 repeated global load，可复用数据优先留在 shared 或 register。

### 5.1.1 随机读写分析

| 模式 | 问题 | 解法 |
|:-----|:-----|:-----|
| 随机写 | 写事务碎片化，带宽利用率低 | 通过 smem 中转：先连续写 smem，再连续写 global |
| 随机读 | 读延迟高，wave stall | 通过 smem 中转：先连续读 global 到 smem，再从 smem 随机读 |
| 跨度读写 | 部分随机，部分连续 | 拆分为连续部分（直接访问）+ 随序部分（smem 中转） |
| 大量随机 | 无法通过 smem 消除 | 启动大量 block（1 wave 多 block），分散随机读的长 latency 压力 |

**随机写优化示例**：
```python
# 差：直接随机写 global（partial write，带宽浪费）
for i in T.Parallel(block):
    output[indices[i]] = values[i]

# 好：smem 中转后连续写
for i in T.Parallel(block):
    smem[i] = values[i]          # 连续写 smem
T.sync_threads()
for i in T.Parallel(block):
    output[sorted_idx[i]] = smem[i]  # 连续写 global
```

**随机读优化示例**：
```python
# 差：直接随机读 global（长 latency，wave stall）
for i in T.Parallel(block):
    val = input[indices[i]]      # 随机读

# 好：连续读到 smem 后随机读
for i in T.Parallel(block):
    smem[i] = input[start + i]   # 连续读 global
T.sync_threads()
for i in T.Parallel(block):
    val = smem[local_idx[i]]     # 随机读 smem（低延迟）
```

### 5.1.2 地址对齐

- global load/store 的地址需对齐到访问宽度（128-bit load 需 16-byte 对齐）
- smem 地址需对齐到 4-byte（MACA 4-byte bank）
- 未对齐访问会导致硬件自动拆分为多次事务，降低带宽利用率

### 5.1.1 Wave64 视角下的事务粒度与向量化

- 对 `wave64` 机器，不要只看“单线程一次读多少字节”，要看一个完整 wave 的访问是否形成高效事务。
- bandwidth-bound kernel 应优先保证事务连续、对齐正确、partial transaction 尽量少，而不是盲目追求更宽的 vector width。
- 如果更宽的 vector load/store 带来更差的对齐、更多 partial transaction 或更高寄存器压力，宁可退回更窄但对齐更好的向量宽度。
- streaming / copy / format-convert / 简单 elementwise kernel，通常比 compute-heavy kernel 更应该优先考虑事务粒度与向量化的匹配。

### 5.2 Shared memory

- shared 是显式复用缓存，不是默认更快的替代品。
- 当前 Runtime API V03 文档暴露的 shared bank 配置是 `mcSharedMemBankSizeFourByte`；优化重点是布局、padding、访问模式，而不是假设别的 bank 模式可直接切换。
- shared footprint 过大时会压低并发 block 数，必须与 occupancy 一起看。

### 5.2.1 Bank 冲突机制（MACA 4-byte bank）

当前打包的 Runtime API 参考只支撑 `mcSharedMemBankSizeFourByte` 这一当前配置；bank 数量、冲突阶数和精确映射需以当前架构文档或 profiler 证据确认。下面是通用排查方向，不是 MACA 固定公式。

**常见风险模式**：
```
// 风险：多个线程访问同一列或高冲突 stride
float val = smem[threadIdx.x][0];  // 每行 4 bytes，所有行的 [0] 在同一 bank

// 倾向更健康：连续访问
float val = smem[threadIdx.x][col];  // 连续列，不同 bank

// 风险：固定 stride 访问
float val = smem[threadIdx.x][col * 8];  // 每 8 列重复一次 bank 映射
```

### 5.2.2 解冲突手段

**优先级**：layout/stride > padding > swizzle > 其他

1. **调整 layout/stride**（优先）
   - 让连续线程访问连续 bank
   - 避免让大量线程以同一高冲突 stride 访问 shared memory

2. **Padding**（简单有效）
   ```cpp
   // 原始：固定 stride/列访问风险
   __shared__ float smem[256][256];

   // Padding：消除 conflict
   __shared__ float smem[256][257];  // +1 列打破 bank 对齐
   ```
   - 代价：额外 shared memory
   - 适用：简单场景，快速修复

3. **Swizzle**（高级，需验证收益）
   ```cpp
   // CuTe Swizzle：编译期地址重映射
   auto layout = composition(Swizzle<2, 0, 3>{},
                             make_layout(make_shape(BM, BK), make_stride(BK, 1)));
   ```
   - 无额外 shared memory 开销
   - 需要选择正确的 `Swizzle<BBits, MBase, SShift>` 参数
   - 适用：GEMM、Attention 等需要高效 shared 访问的场景

4. **Transpose-on-load**
   ```cpp
   // 读方向 conflict 时，先转置再读
   // MACA: __builtin_mxc_load_shared_trans_4x16_i64
   ```
   - 适用：读方向固定且 conflict 严重

### 5.2.3 Swizzle 参数选择指导

`Swizzle<BBits, MBase, SShift>` 参数含义：
- `BBits`：XOR 的位数（决定 swizzle 周期）
- `MBase`：XOR 的起始位
- `SShift`：XOR 的偏移

**选择原则**：
- `BBits` 越大，swizzle 周期越长，适合更大的 tile
- `SShift >= BBits`（静态断言要求）
- 具体参数取决于 MMA 指令的 shared memory 访问模式

**常见配置**：
```cpp
// 4-byte bank，适合 16x16 MMA tile
Swizzle<2, 0, 3>  // 周期 4，适合 FP16/BF16

// 更大 tile
Swizzle<3, 0, 3>  // 周期 8
```

**验证方法**：
- 用 `maca-kernel-profiling` 的 shared conflict / replay 类指标检查
- 对比 swizzle 前后的 latency

### 5.2.4 Padding vs Swizzle 选择

| 维度 | Padding | Swizzle |
|:-----|:--------|:--------|
| 额外开销 | 增加 shared memory | 无 |
| 实现难度 | 简单 | 需要理解参数 |
| 效果 | 消除特定 conflict | 消除所有 pattern conflict |
| 适用场景 | 快速修复、简单 layout | GEMM/Attention 等高性能场景 |
| tile size 受限 | 是（shared memory 增加） | 否 |

**建议**：先用 padding 验证 bank conflict 确实是瓶颈，再用 swizzle 做最终优化。

### 5.2.5 其他注意事项

- 优先改 layout / stride / 线程映射，不先改 block size。
- transpose 或 tile staging 时，优先考虑 padding 一列或一小段，打破”所有线程踩同一 bank”的模式。
- 如果读写方向不对称，优先让更热点的一侧获得 conflict-free 访问，另一侧通过 staging 或重排补偿。
- 如果 shared 只是为了解除 global memory 不连续访问，评估能否改成”global 连续读 + shared 重排”，而不是直接在 shared 中复制原始坏布局。
- 双缓冲 / pipeline 场景下，除了看单次访问冲突，也要看 producer / consumer 是否在相同 bank 映射上反复打架。
- 如果 bank conflict 只是次要损失，而 global memory、spill 或 waves 才是真主因，不要在 shared 上过度微调。

### 5.3 `memcpy_async` 与流水

- `cooperative_groups::memcpy_async` 只有在 **global -> shared** 且满足 **16/8/4-byte 对齐**时才真正异步。（C++ Guide: doc page 243）
- 数据只能在 `wait` 之后读取。
- 真正收益来自 **N / N+1** 双缓冲，而不是只替换 API 名字。

## 6. 最高优先级：并行映射与协作模式

- 在当前 MXMACA 资料里，wave 级逻辑通常按 **64 线程**设计；在当前目标和文档仍是 64 的前提下，优先使用 `warpSize`、`tiled_partition<64>`、`coalesced_threads()`，并在新架构上重新核对文档。（C++ Guide: doc page 240-243）
- reduction / scan / shuffle / vote 问题优先考虑 wave 或 tile 内协作。
- 大规模问题优先用 grid-stride loop。
- 分支发散先从数据分组和线程映射上解决，不要先用激进 unroll 掩盖。
- 模式选型问题交回 `maca-kernel-dev-and-opt`，由主流程调用 `maca-parallel-patterns` 后再回到本 skill 做 MXMACA 落地。

## 7. 第二优先级：资源平衡

### 7.1 Block 粒度与 AP 利用率

- 这里的 `AP` 可类比 CUDA 的 `SM`，下文统一写作 `AP（对应 CUDA 的 SM）`。
- 切分时结合 AP（对应 CUDA 的 SM）数量评估 block 粒度，避免 block 数明显少于 AP 数而导致部分 AP 空闲。
- 当 block 数偏少时，优先考虑把工作进一步平铺为更多 block，提高 AP 覆盖率。
- **C500 有 104 个 AP**。block 数量应是 AP 数的整数倍（104、208、312...），或足够大（> 4×AP）使长尾可忽略。
- 当算法导致 block 数量较小时（如只用 28 个 AP），考虑 Split-K 或两阶段 kernel 策略。

### 7.1.1 向量化读写与计算平衡

在程序计算量充实的情况下，要让一个 wave 的读取数据量和计算量之间保持合理的比例：

- 使用大位宽向量化 load/store（如 float4 = 128-bit），减少 instruction transaction 数量
- 让一个 wave 或一个 block 在启动开销大代价下，保持足够的数据加载和计算量
- 不要让 wave 很快结束，产生很大的 wave/thread generation 开销和 block 启动开销
- 当 block 数仅略多于 AP 数时，不要只看“block 数 > AP 数”；还要估算波次与尾部空洞，判断实际 AP 利用率。
- 调节总 block 数时，`threads per block` 和 `items per thread` 都是有效杠杆；二者本质上都在改变单个 block 的工作粒度与整体切分数量，应联动考虑，而不是只扫 block size。

- `block size` 是资源分配参数，不是越大越好。
- `__launch_bounds__` 给编译器明确寄存器预算边界，但可能带来额外指令或私有内存（PrivateMemory）代价。（C++ Guide: doc page 234）
- `mcOccupancyMaxPotentialBlockSize*` / `mcOccupancyMaxActiveBlocksPerMultiprocessor*` 只给合理起点，不给最终答案。（Runtime API V03）
- 如果性能下降且私有内存（PrivateMemory）上升，优先怀疑寄存器 spill。

### 7.2 寄存器溢出与私有内存（PrivateMemory）

- 一旦变量落到私有内存（PrivateMemory），就按“代价接近全局内存”处理，不要把它当成便宜的线程私有缓存。
- 优先减小单线程工作集：缩小 per-thread tile、降低 item-per-thread、缩短临时变量生命周期。
- 大局部数组、复杂 struct、动态索引最容易把值赶出寄存器；能拆就拆，能静态化索引就静态化。
- aggressive unroll 虽然可能增加 ILP，但也会显著抬高寄存器压力；如果 `lmem` 上升，先回头减 unroll。
- 把一部分复用迁到 shared 之前，先评估这会不会引入新的 bank conflict 或 shared 限制。
- `__launch_bounds__` 和 `--maxrregcount` 只能作为最后一层边界控制，不是默认解法；很多时候它们只是把“寄存器不够”转成“spill 更多”。

### 7.3 寄存器 / shared memory / waves 的平衡

- 先接受一个事实：更高 occupancy 或更多 waves 不自动等于更高性能。
- `AP` 覆盖率不足和 occupancy 低不是一回事：前者是 block 没把 AP（对应 CUDA 的 SM）铺满，后者是单个 AP 上可驻留的并发不够。
- 如果 block 数本来就少，先改切分粒度、`threads per block`、`items per thread`，不要先压寄存器。
- 如果 occupancy 受 registers 限制，优先减小每线程工作量，再考虑寄存器上限。
- 如果 occupancy 受 shared memory 限制，优先减 tile、减 staging 深度、减双缓冲层数，再看 block 粒度。
- 如果 occupancy 不低但当前 profiler 报告的可发射/就绪 work 较少，问题更可能在 memory latency、依赖链或 ILP，而不是“waves 还不够多”。
- 在某些 kernel 上，接受略低 occupancy 换更少 spill、更高 ILP 或更好的 memory path，可能比硬追更多 waves 更快。

### 7.4 ILP、waves 与 latency hiding

- 先分三层：
  - block 是否把 AP（对应 CUDA 的 SM）铺满
  - 每个 AP 上是否有足够的 resident waves
  - 每个 wave 是否有足够的 ILP 与可发射工作
- 如果 resident waves 不多，但 spill 明显下降、math pipe 更饱和，低一点的 occupancy 也可能是更优解。
- 如果 waves 看起来不少但 issue 效率仍低，先怀疑依赖链、访存延迟或流水组织，而不是继续增加 block size。
- 对 compute-heavy kernel，可接受更高的 MTREG（向量寄存器）使用量来换取 ILP；对 bandwidth-bound kernel，优先保证事务质量和 wave 覆盖率。

## 8. 第二优先级：编译器协同

把编译器放在 kernel 结构之后考虑：

- 基线：`mxcc -x maca -O3 -lineinfo --default-stream per-thread`
- 诊断：`-opt-info`、`-device-debug`、`-g`
- 数值允许放宽时再试 `--use-fast-math`
- 只有确认寄存器压力是瓶颈时，才试 `--maxrregcount` / `--maxsregcount`

编译器开关只能放大合理的 kernel 结构，不能替代数据流和访存优化。

## 8.1 从 mcTlass 源码迁移方法

当目标 kernel 使用 CuTe、手写 C++ 或 MXMACA builtin 时，先读
`references/mctlass-derived-playbook.md`。这份参考只提炼 mcTlass 的数据流、线程映射、片上布局、流水和特化方法；它不是 mcTlass API 使用说明，也不要求目标项目链接该库。

- 把 `M/N/K` tile、wave 排布、fragment 所有权和物理 stride 写成目标 kernel 的显式契约，再选择实现层。
- 先判断目标 SDK 实际支持的 MMA、BSM、转置加载和等待语义；mcTlass 的某个 builtin 或架构分支不能直接复制。
- 将 global→shared、shared→register、MMA、epilogue 的 buffer 生命周期画出来。只有在生产、可见、消费、复用四个条件分别成立时才缩短 barrier 或增加 stage。
- 用完整算子时间评估 fused epilogue、split-K、grouped/MoE 调度；只测主循环或单个 tile 不能证明融合收益。
- 对卷积、attention、gather 等带索引的算子，额外画出坐标解码、边界 mask、数据复用和融合数学；不能只把它们抽象成 `M/N/K` 后忽略 stride、padding、dilation 或有效元素比例。
- 把 mcTlass 中的 tile、stage、wave 划分当作可解释的实验起点，而不是默认最优配置。

## 9. MXMACA 红线与回归清单

- `waveSize=64`，不要照搬 warp=32 假设
- `memcpy_async` 受对齐和 `wait` 约束
- occupancy 不是目标，只是约束检查工具
- shared bank 配置固定为 four-byte bank size
- 性能对比前先用 `mx-smi` 排除其他进程或平台侧干扰
- 性能对比前检查 `persistence mode` 是否已开启；优化与回归对比默认优先开启
- 若 `persistence mode` 未开启，需明确说明，并确认是否已用足够 warm-up 吸收首发与唤醒成本
- kernel 优化默认优先使用 GPU event；PyTorch 场景默认优先使用 `torch.profiler` 观察 GPU kernel 时间
- event / CPU / `torch.profiler` / profiler kernel 时间口径不能混用，必须说明是否包含 launch / copy / sync
- warm-up、迭代次数、波动范围必须写清
- 任何优化都要同时验证：正确性、稳定性、性能

## 10. 回答输出要求

按这个顺序输出：

1. 这是不是 kernel 问题
2. 基线与测量方式（含 `mx-smi` 占用检查、`persistence mode` 是否已开启、是否使用 GPU event / `torch.profiler` 测 GPU kernel 时间、计时口径、是否包含 launch / copy / sync、warm-up、迭代次数、波动）
3. 瓶颈分类
4. 1-3 个最高优先级优化假设
5. 具体 kernel 改动建议
6. 必要时补充 `mxcc` 选项
7. 风险与回归验证项

优先引用：

- `references/kernel-optimization-map.md`
- `references/mctlass-derived-playbook.md`
- `maca-kernel-dev-and-opt`
- `maca-mx-smi`
- `maca-kernel-profiling`
- `maca-parallel-patterns`
- `maca-cpp-programming`
- `maca-runtime-api`
- `maca-mxcc-compiler-guide`
