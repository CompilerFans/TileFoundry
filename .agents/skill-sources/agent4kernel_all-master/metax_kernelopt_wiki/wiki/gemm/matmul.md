# Matmul 算子技能

## 使用时机

用于矩阵乘法或批量矩阵乘法：

```text
C[M, N] = A[M, K] @ B[K, N]
```

## 默认策略

- 如果任务要求自定义 MACA kernel，从简单的 shared-memory 分块矩阵乘开始。
- 每个 block 负责一个 output tile。
- 将 A 和 B 的 tiles 加载到 shared memory。
- 每次加载 tile 后进行同步。
- 对 fp16/bf16 inputs，除非明确禁止，否则使用 fp32 accumulation。
- 通过 boundary checks 处理任意 M、N、K。

## 必测项

- M, N, K = 1
- 奇数 dimensions
- tile size 附近的 dimensions，例如 15、16、17、31、32、33
- non-square matrices
- fp32
- 支持时测试 fp16
- large K
- small M 或 small N

## 常见正确性失败

- 行列索引映射错误。
- 忘记保护 tile loads。
- 忘记保护最终 stores。
- 因 row-major layout 混淆导致 B indexing 不正确。
- tile phases 之间缺少 `__syncthreads()`。
- 用 fp16 累加 fp16。

## 常见性能问题

- 没有 tiling。
- tile size 配置不合理。
- 内存加载未合并（non-coalesced）。
- 共享内存 bank 冲突。
- arithmetic intensity 低。
- register pressure 过高。

## 优化方向

- MACA/C500 目标上，tile size 必须结合 shared memory 32-bank conflict、寄存器压力和 occupancy 实测；必要时用 padding 避免 bank conflict。

- 使用 shared-memory tiling。
- 将相邻 threads 映射到相邻 output elements。
- 对 A 和 B tiles 使用 coalesced loads。
- 针对 target GPU 调优 tile sizes。
- 对严肃 GEMM 性能，除非任务明确需要 custom kernel，否则优先使用 CUTLASS/cuBLAS。

## 实用规则

对通用 matmul，手写简单 kernel 通常比 cuBLAS 慢。只有存在特殊约束（例如 fusion、小固定 shapes 或非标准 layout）时，才优化 custom matmul。

## 相关 wiki

| 触发条件 | 读取资料 | 用途 |
|---|---|---|
| 从朴素 matmul 过渡到分块实现 | `../../../../../metax_kernelopt_wiki/wiki/guide/kernel-sgemm.md` | 补充 SGEMM 性能建模、shared-memory tiling、coalesced load 和基础优化步骤 |
| 需要进一步调优 matmul 性能瓶颈 | `../../../../../metax_kernelopt_wiki/wiki/optimize/gemm-optimization.md` | 补充 GEMM tile size、bank conflict、double buffering 和 occupancy/寄存器权衡 |
| 引入平台相关 builtin 前 | `../../../../../metax_kernelopt_wiki/wiki/ref/maca-builtins.md` | 补充 MACA builtin 函数、warp-level primitive 和可用 intrinsic 的语义 |
| 实现 FP32 MMA 路径 | `../../../../../metax_kernelopt_wiki/wiki/ref/mma-fp32-in-fp32-out-16x16x4-layout.md` | 补充 FP32 输入/输出 MMA 16x16x4 tile layout、寄存器布局和数据映射 |
| 实现 fp16/bf16 matmul 加速路径 | `../../../../../metax_kernelopt_wiki/wiki/ref/mma-fp16-in-fp32-out-16x16x16-layout.md` | 补充 FP16 输入、FP32 累加 MMA 16x16x16 tile layout 和数据准备方式 |
| 处理 int8 matmul 或量化 GEMM | `../../../../../metax_kernelopt_wiki/wiki/ref/mma-int8-in-int32-out-16x16x16-layout.md` | 补充 INT8 输入、INT32 累加 MMA 16x16x16 tile layout 和量化数据映射 |
