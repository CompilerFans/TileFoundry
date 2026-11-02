# GEMM 索引

<!-- tl;dr: GEMM 优化全量入口 — 从 SGEMM 基础分块到 MMA/BF16/Split-K，含 MMA Layout 参考、Builtin 速查、Shape 经验和优化 Hints -->

C500 上 GEMM / SGEMM / MMA / BF16 矩阵乘优化资料。

## 核心优化文档

| 文件 | 摘要 |
|------|------|
| [kernel-sgemm.md](kernel-sgemm.md) | SGEMM 从朴素实现到 cuBLAS 级性能：Memory Coalescing → Block Tiling → 层次化分块 → Thread-Level Tiling，含 Roofline 建模和 Bank Conflict 解法 |
| [gemm-optimization.md](gemm-optimization.md) | 完整 GEMM 优化技术：MMA 指令（16×4×4×16 in 32 cycles）、GVM/BSM Buffer 限制、Swizzle、Split-K（AtomicAdd/Reduction）、McSim ISA 模拟器 |
| [gemm-shape-patterns.md](gemm-shape-patterns.md) | BF16 MMA GEMM 在 C500 上的 Shape 特征优化经验，提炼自实际 cuh 对比 |
| [BF16_GEMM_Arow_Bcol_Guide.md](BF16_GEMM_Arow_Bcol_Guide.md) | A 行主序、B 列主序 BF16 GEMM 实现指南（`C = A(MxK) * B(KxN)`） |

## MMA Layout 参考

| 文件 | 摘要 |
|------|------|
| [mma-fp32-in-fp32-out-16x16x4-layout.md](mma-fp32-in-fp32-out-16x16x4-layout.md) | FP32→FP32 16×16×4 MMA：A/B 各1 MTREG/线程，C 用4 FP32 MTREG/线程，tid0..63 元素映射图 |
| [mma-fp16-in-fp32-out-16x16x16-layout.md](mma-fp16-in-fp32-out-16x16x16-layout.md) | FP16→FP32 16×16×16 MMA：A/B 各2 MTREG/线程（4 FP16），C 用4 FP32 MTREG/线程 |
| [mma-int8-in-int32-out-16x16x16-layout.md](mma-int8-in-int32-out-16x16x16-layout.md) | INT8→INT32 16×16×16 MMA：A/B 各1 MTREG/线程（packed i8×4），C 用4 INT32 MTREG/线程 |

## Builtin 与工具

| 文件 | 摘要 |
|------|------|
| [GEMM_Builtin_Quick_Reference.md](GEMM_Builtin_Quick_Reference.md) | GEMM/WMMA/MMA 开发用 MACA Builtin 速查，来源：MACA_Builtin_Function_User_Guide |
| [gemm-builtin-index.md](gemm-builtin-index.md) | MetaX GEMM 参考资料总索引，含导览、阅读路径和各知识点速查入口 |
| [matmul.md](matmul.md) | Matmul 算子技能文件（含 BatchMatmul），优化决策流 |

## 专家参考（GEMM 优化路线 + CuTe + 评审 + MXMACA 约束）

| 文件 | 摘要 |
|------|------|
| [gemm-optimization-map.md](gemm-optimization-map.md) | GEMM 优化路线图：8 步阶梯（CTA tiling → register tiling → vectorized copy → shared layout → async-copy/double buffer → split-K → persistent kernel → MMA），含按 shape 建议和常见误区 |
| [gemm-review-checklist.md](gemm-review-checklist.md) | GEMM 代码评审检查清单：10 节（目标/对比口径、正确性/边界、global-memory、shared-memory、寄存器分块、主循环/流水、CuTe 结构、调度/并行度、MXMACA 特有风险、评审输出顺序） |
| [cute-gemm-playbook.md](cute-gemm-playbook.md) | CuTe GEMM 结构化指南：最小可用工作流（sgemm_1/2）、何时引入 CuTe、CuTe 设计检查表、手写 mainloop vs 高层 device GEMM 决策，含 MXMACA/wave64 注意点 |
| [mxmaca-gemm-constraints.md](mxmaca-gemm-constraints.md) | MXMACA GEMM 5 条硬约束：Wave64 是前提而非细节、memcpy_async 真异步条件（global→shared + 对齐）、SM bank 配置固定、H100/CUDA 文献是抽象来源而非配方、库性能对比要先对齐 math path |

## 优化辅助

| 文件 | 摘要 |
|------|------|
| [gemm-optimization-hints.md](gemm-optimization-hints.md) | 用户提供的行为指令和优化约束，skill 会话启动时读取 |
| [gemm-iterations-template.md](gemm-iterations-template.md) | 优化迭代记录模板 |

## 阅读顺序

入门：`kernel-sgemm.md` → `gemm-optimization.md`

BF16/MMA 开发：`gemm-builtin-index.md` → `GEMM_Builtin_Quick_Reference.md` → `BF16_GEMM_Arow_Bcol_Guide.md` → mma-layout 三件套

Shape 调优：`gemm-shape-patterns.md`

GEMM 优化路线（新手到专家）：`gemm-optimization-map.md` → `mxmaca-gemm-constraints.md`

CuTe 引入决策：`cute-gemm-playbook.md`

代码评审：`gemm-review-checklist.md`
