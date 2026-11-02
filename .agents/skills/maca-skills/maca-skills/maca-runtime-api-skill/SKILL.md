---
name: maca-runtime-api
description: "Use when looking up MXMACA Runtime API signatures, parameters, return/error codes, documented semantics, or programming-guide rules for streams, events, memory, devices, graphs, and errors with local PDF citations."
---

# MXMACA Runtime API

本技能用于查询 **MXMACA 运行时 API** 与 **运行时 API 编程指南**（本地 PDF 提取文本，可 `rg` 检索并按页码引用）。
若问题是在优化并行提交、同步消除、copy/compute overlap 或 graph capture 性能路径，转到 `maca-runtime-optimization`；本技能只做 API 语义和文档页码查询。

## Primary references

- `references/mxmaca_runtime_api_reference_cn_v03.txt`
  - 来源 PDF：`references/mxmaca-runtime-api-reference-cn-v03.pdf`
  - 对应仓库总参考：`reference/metax-docs/曦云系列_通用GPU_MXMACA运行时API参考_CN_V03.pdf`
  - 提取文本包含页码 marker：`===== Page N =====`
- `references/mxmaca_runtime_api_programming_guide_cn_v13.txt`
  - 来源 PDF：`references/runtime-api-programming-guide-cn-v13.pdf`
  - 对应仓库总参考：`reference/metax-docs/曦云系列_通用GPU_运行时API编程指南_CN_V13.pdf`
  - 提取文本包含页码 marker：`===== Page N =====`

## Workflow

1. 抽取用户问题中的关键词（API 名称、错误码、概念名、章节标题）。
2. 使用 `rg` 在参考文本中定位：
   - `rg -n "关键词" references/mxmaca_runtime_api_reference_cn_v03.txt`
   - `rg -n "关键词" references/mxmaca_runtime_api_programming_guide_cn_v13.txt`
3. 阅读命中附近内容，记录最近的 `===== Page N =====` 作为引用页码。
4. 回答时：
   - 默认中文输出；
   - 给出结论 + 约束/注意事项；
   - 标注页码（例如：`（V03 参考：Page 12）`）。

## Extraction limitations

- 提取文本可能丢失表格结构/格式；若选项列表或表格不清晰，提示用户并建议回查 PDF 对应页。

## Do not

- 不要编造 API/语义/约束；
- 不要在缺乏证据时推断跨版本兼容性。

## 相关技能

- 运行时性能优化（stream/同步/异步） → `maca-runtime-optimization`
- MXMACA C++ Kernel 编程 → `maca-cpp-programming`
