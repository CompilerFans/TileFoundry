# GEMM 优化路线图

## 目标

这个文档用于回答"如何把 GEMM 往 mcBLAS/cuBLAS 级性能推进"，而不是盲调 launch 参数。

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
- register fragments 供给内层 outer-product 或 MMA 指令

缺任何一层，后面都很难补回来。

## 优化阶梯

### 1. CTA tiling 与 shared-memory staging

先让每个 CTA 负责较大的 `BM x BN` 输出 tile，并沿 `K` 维按 `BK` 循环。

收益：

- 提升算术强度
- 同一块 `A/B` 数据会被多次复用
- 这是 GEMM 从"访存型 baseline"迈向"真正 tiled compute"的第一步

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

很多"已经 tiled 但还是慢"的 GEMM，主因就在这里。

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

### 8. Tensor-core / 专用 MMA 路径

这是逼近厂商库性能的最后一个大台阶。

关键结论：

- 如果 mcBLAS/cuBLAS 用了更快的 MMA/tensor 指令，而你的 kernel 没走到同一类路径，性能差距往往不是小修小补能填平的。

在承诺"接近库性能"前，先核对：

- datatype
- accumulator type
- 可用的 MMA/tensor 指令
- MXMACA / compiler / headers 是否暴露了对应能力

## 按 shape 的建议

### 大方阵

优先顺序通常是：

1. CTA tiling
2. register tiling
3. vectorized copy
4. bank cleanup
5. pipeline
6. MMA 路径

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
- 直接照搬 H100/CUDA 的 warp-group 或 async engine 假设
- 用了 CuTe 名词，但底层 layout 设计仍然是 ad hoc 的
- 拿走 tensor 指令路径的库 kernel 去比较一个没有同类指令路径的手写 kernel

## 资料索引

- H100 手写 GEMM 文章摘要：
  https://www.jdon.com/90333-hand-rolling-gemm-on-h100-to-beat-cublas.html
  重点：persistent scheduling、高端 kernel 结构，以及"库级性能来自成体系的 tiling + scheduling"。

- NVIDIA CuTe 抽象文章：
  https://developer.nvidia.cn/blog/cutlass-principled-abstractions-for-handling-multidimensional-data-through-tensors-and-spatial-microkernels/
  重点：tensor/layout 词汇体系，以及用抽象表达 copy/compute 结构。

- 中文 CuTe 教程：
  https://github.com/66RING/tiny-flash-attention/blob/main/cutlass_cute_tutorial_zh.md

- Zhihu GEMM 文章：
  https://zhuanlan.zhihu.com/p/1962625273636845008

- MatmulTutorial：
  https://github.com/KnowingNothing/MatmulTutorial

- CUTLASS efficient GEMM：
  https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html

- CUTLASS CuTe GEMM 教程：
  https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0x_gemm_tutorial.html
