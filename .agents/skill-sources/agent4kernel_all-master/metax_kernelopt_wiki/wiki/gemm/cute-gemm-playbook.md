# CuTe GEMM 结构化指南

## 最小可用 CuTe 工作流

一个最小可用的 CuTe GEMM 流程通常是：

1. 用 `cute::Tensor` 包装 global memory
2. 定义 CTA tiler
3. 用 `local_tile` 提取 CTA-local 的 `A/B/C` tiles
4. 定义 shared-memory layouts
5. 用 `local_partition` 划分线程工作
6. 在 K-loop 中执行 `cute::copy`
7. 用 `cute::gemm` 或等价 outer-product 在寄存器片段上计算
8. 带 predication 地写回边界 micro-tile

这基本对应 CUTLASS/CuTe 教程中常说的 `sgemm_1` 路线。

## `sgemm_2` 往前推进了什么

下一阶段通常会引入：

- `TiledCopy`
- `TiledMMA`
- 更好的 shared-memory layout
- 用 padding 或 swizzle 避免 bank conflict

也就是说，`sgemm_2` 更像是从"教学版 register-tiled baseline"走向"更像库内核的结构化版本"。

## 什么时候引入 CuTe

适合引入 CuTe 的时机：

- 已经有正确的 CTA-tiled baseline
- copy/layout 逻辑开始变得难读难改
- 需要系统表达 CTA tile、thread tile、shared layout、register fragment
- 需要从手写主循环迁到 `TiledCopy` / `TiledMMA`

不适合把 CuTe 当作第一步的情况：

- naive kernel 还没完成基本分块
- shared/register 复用路径还没想清楚
- 当前主要问题还是正确性或边界处理

## CuTe 设计检查表

设计一个 CuTe GEMM 时，至少显式回答下面问题：

1. global tensors `A/B/C` 的 shape 和 stride 是什么
2. CTA tile `BM/BN/BK` 是多少
3. shared-memory 中 `A/B` 的 layout 是什么
4. thread 或 wave 如何分工
5. 每个线程持有的 register fragment 是什么
6. copy 用 `local_partition` 还是 `TiledCopy`
7. compute 用 outer-product、`cute::gemm` 还是 `TiledMMA`
8. 边界 tile 如何 predication

只要这些问题里有一项答不清，说明 CuTe 结构还没收敛。

## 什么时候继续手写 mainloop

继续手写 CuTe mainloop 的场景：

- 还在频繁改 tile 参数
- 还在修 copy / layout 问题
- 需要自定义 epilogue 或未来 fusion
- 需要透明地观察和调试性能

## 什么时候转向更高层 mctlass / CUTLASS 设备级 GEMM

更适合转向 device-level GEMM 的场景：

- 目标是快速集成，不是教学或研究 kernel
- 当前重点已经是 tensor/MMA 路径
- epilogue 很简单
- 你需要稳定组装好的 kernel，而不是持续演化的实验结构

## 推荐推进顺序

### 面向 CUDA-core / 标量 FMA baseline

1. block tiling + shared memory
2. register micro-tiling
3. vectorized global/shared copy
4. bank-conflict cleanup
5. double buffering
6. `TiledCopy` / `TiledMMA`

### 面向最终 MMA/tensor 路径

1. 稳定的 vectorized copy
2. 稳定的 shared-memory layout
3. 成形的 staged pipeline
4. fragment / instruction mapping
5. 决定是继续手写 MMA path，还是切到 device GEMM

## MetaX / MXMACA 注意点

- 线程映射复杂起来后，始终带着 `wave64` 假设去思考
- shared-memory layout 是一等设计变量，不要等到最后才处理
- 每次结构性修改都先验证正确性，再看大矩阵吞吐和 shape 稳定性
- 只有在 MXMACA 提供对应 primitive 时，才把 CUDA 里的 CuTe 结构原样迁过来
