# GEMM 优化路线图

## 目标

这个文档用于回答“如何把 GEMM 往 mcBLAS 级性能推进”，而不是盲调 launch 参数。

目标顺序是：

1. 降低 global-memory traffic
2. 提高 shared / register 复用
3. 提升 transaction 质量
4. 让 copy 与 compute 重叠
5. 改善 tile 调度与设备覆盖率
6. 尽量匹配库实现所使用的 math path

## 核心心智模型

高性能 GEMM 是一个分层复用问题：

- global memory 供给 CTA tiles
- CTA tiles 暂存到 shared memory
- shared tiles 供给 wave/thread fragments
- register fragments 供给内层 outer-product 或当前 SDK 暴露的矩阵计算路径

缺任何一层，后面都很难补回来。

## 分析顺序

面对一个 GEMM kernel，先按下面顺序判断，不要直接扫参数：

1. **目标口径**：确认 dtype、accumulator、layout、batch、`alpha/beta`、epilogue、计时方式和 mcBLAS 对比条件。
2. **shape 分类**：区分大方阵、tall-skinny、wide-skinny、large-K、小 batch / grouped GEMM。
3. **tile 数量**：估算 `ceil(M/BM) * ceil(N/BN)`，判断是否足够覆盖 AP；不足时再考虑 split-K 或 persistent。
4. **数据路径**：逐段检查 global -> shared、shared -> register、accumulator、epilogue -> global。
5. **结构瓶颈**：先看是否缺 shared/register 复用，再看 transaction、bank conflict、pipeline、调度。
6. **CuTe 表达**：如果代码用了 CuTe，先核对 shape/stride/layout/partition 是否显式一致，再谈性能。
7. **单点实验**：一次只改一个结构变量，例如 `BM/BN/BK`、`TM/TN`、vector width、shared layout 或 pipeline depth。

一个可执行的优化记录至少包含：当前阶段、主要瓶颈假设、改动变量、验证 shape 集合、正确性误差、吞吐和波动。

## 外部 GPU / CUDA GEMM 方法论提炼

公开 GEMM worklog、库实现文档和优化博客的可迁移部分可以整理成下面路线。这里引用的是方法论，不表示对应 CUDA API 或硬件 primitive 在 MXMACA 上可直接使用。

1. **Naive baseline**：先有正确、可测、可对比的最小 kernel。
2. **Global coalescing**：先让 A/B/C 关键路径的 global 访问连续、对齐，尤其关注 C 写回。
3. **CTA tiling + shared staging**：让 A/B tile 被多个输出元素复用，降低 global load 次数。
4. **1D/2D register tiling**：每线程持有多个 accumulator，提高 shared 读取复用和 ILP。
5. **Vectorized copy**：只在对齐、边界和寄存器压力可控时扩大 load/store 宽度。
6. **Shared layout cleanup**：用 padding、swizzle、transpose-on-load 或 thread mapping 消除热点 bank conflict。
7. **K-loop unroll / ILP**：适度展开主循环，避免展开导致 spill。
8. **Double buffering / pipeline**：copy 和 compute 都稳定后，再让 stage `k+1` 的搬运与 stage `k` 的计算重叠。
9. **Epilogue planning**：把 `alpha/beta`、bias、activation、scale、cast 和 C 写回当作完整性能路径的一部分。
10. **Shape-specialized tuning**：大方阵、skinny、large-K、small batch / grouped GEMM 的瓶颈不同，不应共用一组 tile 参数。

经验判断：

- 如果没有 shared/register 复用，GEMM 很难接近库性能。
- 如果和 mcBLAS 的 math path 不同，剩余差距不能靠 block size 扫参补平。
- 如果边界 shape 或非单位 leading dimension 不测，很多 “快” 的 GEMM 只是测例过窄。
- 如果 epilogue 很重，mainloop 提升可能被写回、cast 或融合逻辑吃掉。

## 优化阶梯

### 1. CTA tiling 与 shared-memory staging

先让每个 CTA 负责较大的 `BM x BN` 输出 tile，并沿 `K` 维按 `BK` 循环。

收益：

- 提升算术强度
- 同一块 `A/B` 数据会被多次复用
- 这是 GEMM 从“访存型 baseline”迈向“真正 tiled compute”的第一步

常见风险：

- `BM/BN/BK` 太小，复用不够
- `BM/BN/BK` 太大，shared 或寄存器压力太高

### 2. Register micro-tiling

shared staging 稳定后，让每个线程在寄存器里负责一个较小的 `TM x TN` 输出 tile。

收益：

- 降低 shared-memory 往返
- 提高单线程对加载值的复用
- 增加 ILP

风险：

- micro-tile 过大导致 spill

### 3. Coalesced 与 vectorized copy

优先解决 global-memory transaction 质量。

基本原则：

- 先连续，再向量化
- 只有对齐有保证时才做宽向量 copy
- wave64 机器上，不只看单线程拷多少字节，还要看整个 wave 是否形成高效事务

风险：

- 为了更宽向量宽度，反而引入 partial transaction 或更高寄存器压力

### 4. Shared-memory layout 清理

global copy 路径健康之后，继续处理 shared-memory 冲突。

常见手段：

- padding
- swizzle
- transpose-on-load
- transpose-in-shared
- 调整 thread-to-element 映射

很多“已经 tiled 但还是慢”的 GEMM，主因就在这里。

### 5. Async-copy 与双缓冲流水

当 copy 和 compute 各自都已经够健康后，再去重叠它们。

目标结构：

- stage `k`
- compute stage `k`
- prefetch stage `k+1`
- 使用双缓冲或更深流水

关键不是 API 名字，而是 **N / N+1** 结构是否真正成立。

### 6. Split-K

当 `K` 很大，而 `M x N` tile 总数不足以暴露足够并行度时，考虑 split-K。

收益：

- 增加并行 CTA 数
- 改善 AP 覆盖率

代价：

- 需要 partial-result reduction
- 可能需要额外 workspace 或 reduction kernel

### 7. Persistent kernel

当 tile 数偏少、调度不均、或 grouped/irregular GEMM 让 host 端调度成本变得明显时，再考虑 persistent kernel。

收益：

- 更稳的设备端工作分发
- 对特定形态的任务更好地覆盖 AP

代价：

- 实现复杂度更高
- 更依赖队列、角色划分和设备端调度逻辑

### 8. 当前 SDK 暴露的矩阵计算路径

这是对标厂商库性能前必须核对的一个大台阶。

关键结论：

- 如果 mcBLAS 用了更快的矩阵计算路径，而你的 kernel 没走到同一类路径，性能差距往往不是小修小补能填平的。

在声称“接近库性能”前，先核对并给出同口径 benchmark：

- datatype
- accumulator type
- 可用的专用矩阵计算能力
- MXMACA / compiler / headers 是否暴露了对应能力

## 按 shape 的建议

### 大方阵

优先顺序通常是：

1. CTA tiling
2. register tiling
3. vectorized copy
4. bank cleanup
5. pipeline
6. 当前 SDK 暴露的矩阵计算路径

### Tall-skinny / Wide-skinny

重点检查：

- tile shape 是否匹配矩阵长宽比
- 是否 tile 数过少
- 是否 epilogue bandwidth 主导
- 是否需要 split-K

### Large-K

重点检查：

- `BK` 是否太小
- pipeline 深度是否合适
- split-K 是否能提高并行度

## 常见误区

- 还没解决 memory traffic 就开始扫 block size
- layout 还没稳定就急着加 double buffering
- register tile 一路变大直到 spill 把收益吃光
- 引入 MXMACA 当前未暴露或未验证的平台专属调度、异步拷贝或矩阵指令路径
- 用了 CuTe 名词，但底层 layout 设计仍然是 ad hoc 的
- 拿走专用矩阵计算路径的库 kernel 去比较一个没有同类路径的手写 kernel
- 在 CuTe 代码里同时保留两套坐标计算，导致边界 tile、shared layout 和写回位置互相漂移

## 资料索引

优先使用本仓库的 MXMACA、mcBLAS、kernel profiling、kernel optimization 与 parallel patterns 技能资料。外部 GEMM 文献只能作为通用 tiling、layout、pipeline、scheduling 术语参考；不要把其中的硬件专属能力写进 MACA 优化步骤。

- Siboehm CUDA matmul worklog：
  https://siboehm.com/articles/22/CUDA-MMM

- Lei Mao CUDA matrix multiplication optimization：
  https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/

- Lei Mao shared-memory swizzling：
  https://leimao.github.io/blog/CUDA-Shared-Memory-Swizzling/

- Zhihu GEMM 文章：
  https://zhuanlan.zhihu.com/p/1962625273636845008

- MatmulTutorial：
  https://github.com/KnowingNothing/MatmulTutorial
