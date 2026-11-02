# Hardware 索引

<!-- tl;dr: C500 硬件知识入口 — 架构总览/内存层级/硬件限制/与NVIDIA差异/语言编译器/编程指南 -->

曦云 C500 GPU 硬件与编程环境文档。

## 文件一览

| 文件 | 摘要 |
|------|------|
| [c500-arch-overview.md](c500-arch-overview.md) | C500 整体架构：104 AP × 4 PEU、Warp=64、5指令发射、存储层级（Register→SM→L2→DRAM）、与 A100 对比、microbenchmark 参考值 |
| [c500-detailed-specs.md](c500-detailed-specs.md) | C500 硬件常量速查：算力单元、缓存大小、带宽数据，优化任务默认硬件上下文 |
| [c500-hw-limitations.md](c500-hw-limitations.md) | C500 软硬件限制：Private Memory 消除（5种方法）、Partial Write (RMW on 128B cacheline)、Page Size、`ldp`/`stp` 汇编检测 |
| [c500-vs-nvidia-mma.md](c500-vs-nvidia-mma.md) | MACA builtin 与 NVIDIA A100 Tensor Core MMA 指令对应关系 |
| [mxmaca-language-compiler.md](mxmaca-language-compiler.md) | MXMACA 语言特性、编译器架构（mxcc frontend→IR→C500 ISA）、PTX Rejuvenator、SM Bank Conflict 规则 |
| [mxmaca-programming-guide.md](mxmaca-programming-guide.md) | 官方编程指南性能相关摘录：launch_bounds、unroll、Warp Shuffle/Vote/Match、wmma、memcpy_async、C500 Warp=64 注意事项 |

## 阅读顺序

新手：`c500-arch-overview.md` → `c500-hw-limitations.md` → `mxmaca-programming-guide.md`

优化调试：`c500-hw-limitations.md`（Private Memory / Partial Write）→ `mxmaca-language-compiler.md`（Bank Conflict 规则）

CUDA 迁移：`c500-vs-nvidia-mma.md`（MMA 差异）→ `c500-arch-overview.md`（Warp=64 vs 32）
