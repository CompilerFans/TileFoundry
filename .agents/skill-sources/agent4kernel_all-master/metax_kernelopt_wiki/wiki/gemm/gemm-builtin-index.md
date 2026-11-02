# MetaX GEMM Reference Index

面向 MetaX / MACA / C500 平台的 GEMM、SGEMM 与 MMA 优化资料索引。当前目录只保留这一个入口页，导览、阅读路径和速查都统一放在这里。

## 先看什么

第一次进入这个目录，建议按下面顺序阅读：

1. [../../../../metax_kernelopt_wiki/wiki/arch/c500-architecture.md](../hardware/c500-arch-overview.md)
   先建立对 C500 执行模型、存储层级和关键约束的基本认识。
2. [../../../../metax_kernelopt_wiki/wiki/guide/kernel-sgemm.md](kernel-sgemm.md)
   这是 SGEMM 优化主线，从朴素实现一直讲到层次化分块。
3. [../../../../metax_kernelopt_wiki/wiki/optimize/kernel-optimization.md](../cuda_ops/kernel-optimization.md)
   通用优化 checklist，适合拿现有 kernel 对照排查。
4. [../../../../metax_kernelopt_wiki/wiki/optimize/gemm-optimization.md](gemm-optimization.md)
   GEMM 专项进阶主题，包括 MMA、双缓冲、Split-K、L2 复用等。

## 按问题找资料

### 想理解平台和硬件限制

- [../../../../metax_kernelopt_wiki/wiki/arch/c500-architecture.md](../hardware/c500-arch-overview.md)
  C500 的 Grid / Block / Warp / AP / PEU 映射、带宽和延迟等基础参数。
- [../../../../metax_kernelopt_wiki/wiki/arch/hw-limitations.md](../hardware/c500-hw-limitations.md)
  Private Memory、Partial Write、Page Size 等典型限制与规避方式。
- [../../../../metax_kernelopt_wiki/wiki/arch/mxmaca-language-compiler.md](../hardware/mxmaca-language-compiler.md)
  MXMACA 语言扩展、编译器链路和 Shared Memory / Bank Conflict 规则。
- [../../../../metax_kernelopt_wiki/wiki/arch/mxmaca-programming-guide.md](../hardware/mxmaca-programming-guide.md)
  官方编程指南中的性能相关 API 和约束摘要。

### 想优化 GEMM / SGEMM

- [../../../../metax_kernelopt_wiki/wiki/guide/kernel-sgemm.md](kernel-sgemm.md)
  适合建立优化主线和理解 tiling 演进。
- [../../../../metax_kernelopt_wiki/wiki/optimize/kernel-optimization.md](../cuda_ops/kernel-optimization.md)
  适合做诊断和 checklist 式排查。
- [../../../../metax_kernelopt_wiki/wiki/optimize/gemm-optimization.md](gemm-optimization.md)
  适合处理 MMA、Split-K、流水线和缓存复用等进阶问题。
- [optimization/gemm-shape-patterns.md](optimization/gemm-shape-patterns.md)
  从一批原始/优化 kernel 对比中提炼按 shape 特征归类的特化经验。

### 想查 builtins、BF16 路线或 A100 迁移

- [../../../../metax_kernelopt_wiki/wiki/ref/maca-builtins.md](../../references/maca-builtins.md)
  MACA builtin 总索引，覆盖 MMA、GVM/BSM、同步、转换和调度接口。
- [../../../../metax_kernelopt_wiki/raw/GEMM_Builtin_Quick_Reference.md](GEMM_Builtin_Quick_Reference.md)
  只保留 GEMM/MMA 高频接口的速查表。
- [../../../../metax_kernelopt_wiki/raw/BF16_GEMM_Arow_Bcol_Guide.md](BF16_GEMM_Arow_Bcol_Guide.md)
  BF16 GEMM 的最小可用 builtin 白名单和常见坑位。
- [../../../../metax_kernelopt_wiki/raw/maca_vs_a100_mma.md](../hardware/c500-vs-nvidia-mma.md)
  从 NVIDIA A100 / Tensor Core 经验迁移到 MACA MMA builtin 的映射说明。
- [../../../../metax_kernelopt_wiki/wiki/ref/mma-fp32-in-fp32-out-16x16x4-layout.md](mma-fp32-in-fp32-out-16x16x4-layout.md)
  FP32 MMA operand/thread layout，对应 `__builtin_mxc_mma_16x16x4f32`。
- [../../../../metax_kernelopt_wiki/wiki/ref/mma-fp16-in-fp32-out-16x16x16-layout.md](mma-fp16-in-fp32-out-16x16x16-layout.md)
  FP16 输入、FP32 输出 MMA operand/thread layout。
- [../../../../metax_kernelopt_wiki/wiki/ref/mma-int8-in-int32-out-16x16x16-layout.md](mma-int8-in-int32-out-16x16x16-layout.md)
  INT8 输入、INT32 输出 MMA operand/thread layout。

## 快速速查

### C500 关键约束

| 项目 | 值 |
|------|----|
| Warp Size | 64 |
| Max Threads/Block | 1024 |
| Max Warps/AP | 32 |
| Shared Memory/AP | 64 KB |
| L2 Cache Line | 128 B |
| GVM Buffer | ≤12 条安全，13-16 拥堵，≥17 严重堵塞 |
| BSM Buffer | 16 条 |

实战上最常见的三个判断：

- Block 规模通常至少要覆盖 8 个 Warp，才更容易把 4 个 PEU 喂满。
- 先判断是算力受限还是带宽受限，再决定做 MMA/流水线还是先做访存重排。
- 如果汇编里出现 `ldp` / `stp` 或明显 `.local` 访问，先排查 Private Memory。

### 高频优化模式

| 模式 | 何时优先考虑 | 去哪里看 |
|------|--------------|----------|
| 向量化访存 | 数据连续且对齐 | [../../../../metax_kernelopt_wiki/wiki/optimize/kernel-optimization.md](../cuda_ops/kernel-optimization.md) |
| Block / SM Tiling | Block 内存在数据复用 | [../../../../metax_kernelopt_wiki/wiki/guide/kernel-sgemm.md](kernel-sgemm.md) |
| 线程粗化 | 单线程工作量过小 | [../../../../metax_kernelopt_wiki/wiki/optimize/kernel-optimization.md](../cuda_ops/kernel-optimization.md) |
| 双缓冲 | K-loop 可做稳定流水 | [../../../../metax_kernelopt_wiki/wiki/optimize/gemm-optimization.md](gemm-optimization.md) |
| Predicated Load | 边界 tile 不规整 | [../../../../metax_kernelopt_wiki/raw/GEMM_Builtin_Quick_Reference.md](GEMM_Builtin_Quick_Reference.md) |
| 调度约束 | 汇编 pipeline 有明显气泡 | [../../../../metax_kernelopt_wiki/wiki/ref/maca-builtins.md](../../references/maca-builtins.md) |

## 推荐阅读路径

### 路径 A：第一次接触 MetaX GEMM

1. [../../../../metax_kernelopt_wiki/wiki/arch/c500-architecture.md](../hardware/c500-arch-overview.md)
2. [../../../../metax_kernelopt_wiki/wiki/arch/mxmaca-programming-guide.md](../hardware/mxmaca-programming-guide.md)
3. [../../../../metax_kernelopt_wiki/wiki/guide/kernel-sgemm.md](kernel-sgemm.md)
4. [../../../../metax_kernelopt_wiki/wiki/optimize/kernel-optimization.md](../cuda_ops/kernel-optimization.md)

### 路径 B：手头已有慢 kernel，想尽快优化

1. [../../../../metax_kernelopt_wiki/wiki/optimize/kernel-optimization.md](../cuda_ops/kernel-optimization.md)
2. [../../../../metax_kernelopt_wiki/wiki/arch/hw-limitations.md](../hardware/c500-hw-limitations.md)
3. [../../../../metax_kernelopt_wiki/wiki/guide/kernel-sgemm.md](kernel-sgemm.md)
4. [../../../../metax_kernelopt_wiki/wiki/optimize/gemm-optimization.md](gemm-optimization.md)
5. [optimization/gemm-shape-patterns.md](optimization/gemm-shape-patterns.md)

### 路径 C：准备写 BF16 / MMA 版本

1. [../../../../metax_kernelopt_wiki/raw/GEMM_Builtin_Quick_Reference.md](GEMM_Builtin_Quick_Reference.md)
2. [../../../../metax_kernelopt_wiki/raw/BF16_GEMM_Arow_Bcol_Guide.md](BF16_GEMM_Arow_Bcol_Guide.md)
3. [../../../../metax_kernelopt_wiki/wiki/ref/maca-builtins.md](../../references/maca-builtins.md)
4. [../../../../metax_kernelopt_wiki/raw/maca_vs_a100_mma.md](../hardware/c500-vs-nvidia-mma.md)
5. [../../../../metax_kernelopt_wiki/wiki/ref/mma-fp32-in-fp32-out-16x16x4-layout.md](mma-fp32-in-fp32-out-16x16x4-layout.md)
6. [../../../../metax_kernelopt_wiki/wiki/ref/mma-fp16-in-fp32-out-16x16x16-layout.md](mma-fp16-in-fp32-out-16x16x16-layout.md)
7. [../../../../metax_kernelopt_wiki/wiki/ref/mma-int8-in-int32-out-16x16x16-layout.md](mma-int8-in-int32-out-16x16x16-layout.md)
8. [../../../../metax_kernelopt_wiki/wiki/optimize/gemm-optimization.md](gemm-optimization.md)

## 目录结构

```text
reference/
├── index.md
├── optimization/
│   └── gemm-shape-patterns.md
└── templates/
    ├── HINTS.md
    ├── ITERATIONS.md
    └── workspace.gitignore
```

## 外部资源

- [沐曦开发者网站](https://developer.metax-tech.com/)
- [传统 CUDA GEMM 不完全指北](https://zhuanlan.zhihu.com/p/441146275)
- [How to Optimize a CUDA Matmul Kernel](https://siboehm.com/articles/22/CUDA-MMM)

---

*Last updated: 2026-06-11*
