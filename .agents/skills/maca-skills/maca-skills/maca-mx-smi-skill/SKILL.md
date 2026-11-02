---
name: maca-mx-smi
description: "Use when mx-smi queries or device checks are needed, especially for device discovery, status inspection, health checks, topology or utilization queries, and command-line operational guidance."
---

# mx-smi Guide (CN V13)

本技能面向 **mx-smi 设备查询与运维命令**。在 `maca-kernel-dev-and-opt` 工作流里，它是设备状态和环境健康检查的支撑节点；算子开发、profiling 和优化判断仍交回主流程。它负责回答“怎么看卡状态、怎么看设备信息、怎么查利用率 / 健康 / 基本运维信息”，不替代平台安装总览或 API 语义说明。

## Primary reference

- `references/maca_mx_smi_guide_cn_v13.txt`
  - 来源 PDF：`references/maca-mx-smi-guide-cn-v13.pdf`

## 适用问题

- `mx-smi` 命令用法
- 设备信息、利用率、温度、状态、健康检查
- 平台侧设备观测入口
- “这个问题应该先查 `mx-smi` 还是继续深入 runtime / profiler” 这类分流问题

## 快速分流

- 平台安装、环境准备、快速上手路线
  转到 `maca-platform-guide`
- Runtime API / C++ Kernel / 编译器问题
  转到对应 API / 编译技能
- 性能热点归因
  转到 `maca-kernel-profiling` 或 `maca-profiling-tools`

## Workflow

1. 提取命令或指标关键词
2. 使用 `rg` 搜索：
   - `rg -n "关键词" references/maca_mx_smi_guide_cn_v13.txt`
3. 阅读命中附近内容，记录最近的 `===== Page N =====`
4. 回答时优先给：
   - 最小命令
   - 参数说明
   - 输出字段解释
   - 页码引用

## Do not

- 不要编造 `mx-smi` 子命令或参数
- 不要把设备观测结果直接解释成性能瓶颈结论
- 不要在缺少文档证据时推断硬件支持矩阵
