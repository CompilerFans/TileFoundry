# MXMACA Kernel 性能优化 Wiki

面向 MetaX 曦云 C500 GPU 的 Kernel 性能优化知识库。

入口分工:
- 快速查答案：先看 [Wiki 速查卡](wiki/SUMMARY.md)。
- 系统学习：按本页阅读路径推进。
- 查算子优化经验：看 [算子优化实战指南](wiki/cuda_ops/operator-optimization.md)。
- 查权威 Kernel 数量、文件路径和分类口径：看 [优化 Kernel 函数目录](references/kernel-catalog.md)。

## 阅读路径

### 新手入门
1. [环境搭建 & 第一个 Kernel](wiki/guide/getting-started.md) — CUDA/MXMACA 环境配置、vector_add、计时与错误处理
2. [曦云 C500 芯片架构](wiki/hardware/c500-arch-overview.md) — 硬件架构、存储子系统、Microbenchmark
3. [Kernel 编程入门: Reduction](wiki/guide/kernel-reduction.md) — 共享内存、Bank Conflict、Warp 原语、屋檐模型初探
4. [精度防护](wiki/guide/precision-guard.md) — 优化前后的正确性、精度、NaN 和边界 shape 检查

### 核心优化
5. [SGEMM 性能建模与优化](wiki/gemm/kernel-sgemm.md) — 内存聚合、分块策略、层次化屋檐模型、线程级分块
6. [Kernel 性能优化技巧](wiki/cuda_ops/kernel-optimization.md) — 优化 Checklist：Occupancy、线程粗化、向量化访存、Bank Conflict 等
7. [Roofline 优化方法论](wiki/cuda_ops/roofline-methodology.md) — Profile → Gap → Bottleneck → Optimize 的迭代流程
8. [Global→Shared 异步搬运经验](wiki/experience/memcpy-async-experience.md) — BSM/shared 搬运、layout、barrier 和验证方法
9. [性能分析工具](references/profiling-tools.md) — Compiler Explorer、Perf Counter、Cycle Trace、mcTracer

### 进阶主题
10. [MXMACA 语言与编译器](wiki/hardware/mxmaca-language-compiler.md) — 语言特性、编译器架构、PTX Rejuvenator
11. [GEMM 优化技术](wiki/gemm/gemm-optimization.md) — MMA 指令、内存优化、Split-K、McSim
12. [C500 软硬件限制](wiki/hardware/c500-hw-limitations.md) — Private Memory、Partial Write、Page Size 等

### 实践案例
- [算子优化实战指南](wiki/cuda_ops/operator-optimization.md) — 62 类 PPL + 29 类 Torch 算子优化案例，按算子拆分为独立页面；数量口径以 [Kernel 函数目录](references/kernel-catalog.md) 为准

### 参考资料
- [MXMACA C++ 编程指南要点](wiki/hardware/mxmaca-programming-guide.md) — 官方编程指南性能相关要点摘录
- [优化 Kernel 函数目录](references/kernel-catalog.md) — PPL 与 Torch 优化 Kernel 的权威数量、文件和分类索引
- MMA Layout 参考 — [FP32->FP32 16x16x4](wiki/gemm/mma-fp32-in-fp32-out-16x16x4-layout.md)、[FP16->FP32 16x16x16](wiki/gemm/mma-fp16-in-fp32-out-16x16x16-layout.md)、[INT8->INT32 16x16x16](wiki/gemm/mma-int8-in-int32-out-16x16x16-layout.md)
- [性能指标解释](references/performance-metric-interpretation.md) — Roofline、stall、shared memory、occupancy 指标解释
- [优化踩坑库](references/optimization-pitfalls.md) — 常见性能和正确性反例
- [词汇表](references/glossary.md) — 常用术语速查

## 代码示例

所有代码位于 `code/` 目录下，涵盖：
- **Vector Add**: 从 CPU 基线到 GPU 多线程优化
- **Reduction**: 从 Global Memory 到 Warp Shuffle 的渐进优化 (含 Roofline 测试)
- **SGEMM**: 从三重循环到层次化分块的完整优化链路 (8 个渐进版本)
- **Microbenchmark**: 测试显存带宽、计算峰值、Shared Memory 延迟等 (13 个测试程序)

## 外部资源

- [沐曦开发者网站](https://developer.metax-tech.com/)
- [CUDA Reduction 优化 (Nvidia)](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)
- [传统 CUDA GEMM 不完全指北](https://zhuanlan.zhihu.com/p/441146275)
- [How to Optimize a CUDA Matmul Kernel](https://siboehm.com/articles/22/CUDA-MMM)

## 参与贡献

欢迎提 Issue 和 Pull Request。小错误可直接联系李兆石。

---

*Last updated: 2026-05-13*
