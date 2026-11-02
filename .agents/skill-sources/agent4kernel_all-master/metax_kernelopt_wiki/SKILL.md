---
name: metax-kernelopt-wiki
description: MetaX C500 GPU kernel 优化知识库。描述当前场景（GEMM优化 / 通用算子优化 / 硬件架构 / Profiling / 实战经验），本 skill 给出最小阅读路径。
---

# MetaX C500 优化知识库

调用时描述**场景**，本 skill 给出对应场景的最小阅读路径，不要全部加载。

---

## 场景 A：GEMM / 矩阵乘优化

**第一步必读（shape 归类）**
- `wiki/gemm/gemm-shape-patterns.md` — 先判断是极小矩阵 / 窄N深K / 宽N / 浅K / Bank Conflict 哪种，决定后续方向

**按症状扩展（读 1-2 个）**

| 症状 | 读取 |
|------|------|
| MMA / wmma / builtin 接口问题，需要速查 | `wiki/gemm/GEMM_Builtin_Quick_Reference.md` |
| SGEMM 分块、访存聚合、Roofline、线程级 tiling | `wiki/gemm/kernel-sgemm.md` |
| MMA 指令、GVM/BSM buffer、Split-K、Swizzle | `wiki/gemm/gemm-optimization.md` |
| BF16 GEMM 实现（A row-major, B col-major） | `wiki/gemm/BF16_GEMM_Arow_Bcol_Guide.md` |
| 从 NVIDIA/A100 MMA 迁移到 MACA builtin | `wiki/hardware/c500-vs-nvidia-mma.md` |
| MACA builtin 完整 API（ldg_bsm/同步/转换） | `references/maca-builtins.md` |
| 整体优化路线（8步阶梯）和按 shape 建议 | `wiki/gemm/gemm-optimization-map.md` |
| MXMACA 硬约束（Wave64/memcpy_async/bank/H100迁移/math path对齐） | `wiki/gemm/mxmaca-gemm-constraints.md` |
| 何时引入 CuTe / CuTe 设计检查表 | `wiki/gemm/cute-gemm-playbook.md` |
| GEMM 代码评审清单（结构风险/正确性/访存/MXMACA特有风险） | `wiki/gemm/gemm-review-checklist.md` |
| 全量文件索引和阅读路径 | `wiki/gemm/index.md` |

---

## 场景 B：通用算子优化（Elementwise / Reduction / Norm / Softmax / 等）

**第一步必读（算子类型匹配）**
- `wiki/cuda_ops/operator-optimization.md` — 算子分类导航，确认当前算子属于哪个优化族

**按症状扩展（读 1-2 个）**

| 症状 | 读取 |
|------|------|
| 内存带宽打不满，需要分析是否 memory-bound | `wiki/cuda_ops/roofline-methodology.md` |
| 需要系统性优化 checklist（Occupancy / DivModFast / 向量化） | `wiki/cuda_ops/kernel-optimization.md` |
| 具体算子优化细节（Reduction / Norm / Softmax / Concat / 等） | `wiki/cuda_ops/index.md` → 按算子名找对应 `operator-*.md` |
| 全量文件索引和阅读路径 | `wiki/cuda_ops/index.md` |

---

## 场景 C：硬件架构 / 编译器问题

**按症状直接读（通常只读 1 个）**

| 症状 | 读取 |
|------|------|
| 需要 C500 关键参数速查（Warp/带宽/存储/指令发射） | `wiki/SUMMARY.md` → "C500 关键硬件参数" 节 |
| Private Memory / Partial Write / ldp/stp 汇编风险 | `wiki/hardware/c500-hw-limitations.md` |
| Shared Memory Bank 规则 / 编译器行为 / PTX rejuvenator | `wiki/hardware/mxmaca-language-compiler.md` |
| launch_bounds / unroll / warp shuffle / memcpy_async / inline asm | `wiki/hardware/mxmaca-programming-guide.md` |
| 需要 C500 并行层次、存储子系统、microbenchmark 参考值 | `wiki/hardware/c500-arch-overview.md` |
| 全量文件索引 | `wiki/hardware/index.md` |

---

## 场景 D：Profiling / 性能指标

**按症状直接读（通常只读 1 个）**

| 症状 | 读取 |
|------|------|
| 候选优化反而变差，需要排查常见反例 | `references/optimization-pitfalls.md` |

---

## 场景 E：实战经验 / 排查错误

**先看索引确认类型（1 次读取）**
- `wiki/experience/index.md` — 按症状匹配对应文件（内存瓶颈 / 并行度 / Reduction / 精度 / 编译 / 运行时 / 边界 / 基准测试）

---

## 兜底

以上场景都不匹配时，读 `wiki/SUMMARY.md`（覆盖 80% 高频查询），不足再读 `index.md`（根目录，完整阅读路径）。
