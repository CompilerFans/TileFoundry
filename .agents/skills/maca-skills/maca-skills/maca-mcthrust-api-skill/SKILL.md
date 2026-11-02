---
name: maca-mcthrust-api
description: "Use when answering questions about mcThrust APIs on MuXi/MetaX GPUs, especially API signatures, STL-style parallel algorithms, library-call feasibility, or page-cited lookup from the official mcThrust API reference."
---

# mcThrust API Reference (CN V03)

本技能是 `maca-kernel-dev-and-opt` 工作流下的 mcThrust API 查询卫星；当主流程已经判断问题需要调库时，再用本技能做 API 检索和页码引用。

## Primary reference

- `references/mcthrust_api_reference_cn_v03.txt`
  - 来源 PDF：`references/mcthrust-api-reference-cn-v03.pdf`
  - 对应仓库总参考：`reference/metax-docs/曦云系列_通用GPU_mcThrust API参考_CN_V03.pdf`
  - 提取文本包含页码 marker：`===== Page N =====`

## Workflow

1. 提取关键词（算法名/头文件名/iterator/执行策略/章节标题）。
2. `rg -n "关键词" references/mcthrust_api_reference_cn_v03.txt`
3. 结合上下文确认语义，记录页码 marker。
4. 用中文回答，标注页码，并在不确定时明确说明。

## Extraction limitations

- 表格/代码块在提取后可能扁平化；必要时建议回查 PDF 原文页。

## Do not

- 不要编造 API、复杂度或兼容性结论。
- 不要在没有目标 shape、数据分布、设备、计时口径和 benchmark 证据时输出“最快/最佳算法”或性能结论；需要调优时回到 `maca-kernel-dev-and-opt`。

## 相关技能

- 并行模式 → `maca-parallel-patterns`
- mcPyTorch 集成 → `maca-mcpytorch`
