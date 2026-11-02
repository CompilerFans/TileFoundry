---
name: maca-mcblas-api
description: "Use when answering questions about mcBLAS APIs on MetaX GPUs, especially API signatures, parameters, supported BLAS routines, library-call feasibility, or page-cited lookup from the official mcBLAS API reference."
---

# mcBLAS API Reference (CN V04)

本技能只做 mcBLAS API、语义、支持性查证和页码引用；GEMM 性能调优、benchmark 归因和实现路径选择分别转到 `maca-gemm-optimization` 或 `maca-kernel-dev-and-opt`。

## Primary reference

- `references/maca_mcblas_api_reference_cn_v04.txt`
  - 来源 PDF：`references/maca-mcblas-api-reference-cn-v04.pdf`
  - 提取文本包含页码 marker：`===== Page N =====`

## Workflow

1. 提取关键词（函数名、句柄、枚举、数据类型、章节标题）。
2. 使用 `rg` 检索：
   - `rg -n "关键词" references/maca_mcblas_api_reference_cn_v04.txt`
3. 阅读命中上下文，记录最近的 `===== Page N =====` 作为引用页码。
4. 回答时默认中文输出，给出：
   - API 作用
   - 参数 / 约束
   - 返回值或错误处理要点
   - 页码引用

## Do not

- 不要编造不存在的函数、枚举或约束
- 不要把 cuBLAS 经验直接当成 mcBLAS 事实
- 不要在缺少文档证据时推断跨版本兼容性

## 相关技能

- GEMM 优化方法论与性能调优 → `maca-gemm-optimization`
- DSL 实现 GEMM（tilelang） → `maca-tilelang`
