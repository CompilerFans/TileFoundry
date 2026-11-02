---
name: maca-platform-guide
description: "Use when MetaX/MXMACA platform onboarding, installation prerequisites, quick-start validation, SDK/environment readiness, or platform-guide terminology is needed."
---

# MACA Platform Guide

本技能面向 **MetaX GPU / MXMACA 平台使用与运维入口**。在端到端 kernel / operator 工作流里，它是前置支撑节点；真正的算子开发、测量和优化仍回到 `maca-kernel-dev-and-opt` 主流程。它只负责平台级入口、环境准备和路线选择；具体 `mx-smi` 子命令/字段、Runtime API 语义、mxcc 选项含义或 kernel 性能问题分别转到对应专项技能。

它不替代：

- `maca-cpp-programming` 的 C++ 语义与内建函数说明
- `maca-runtime-api` 的 Runtime API 语义查询
- `maca-mxcc-compiler-guide` 的编译器选项与设备链接问题

## Primary references

- `references/maca_quick_start_guide_cn_v13.txt`
  - 来源 PDF：`references/maca-quick-start-guide-cn-v13.pdf`
- `references/maca_user_guide_cn_v23.txt`
  - 来源 PDF：`references/maca-user-guide-cn-v23.pdf`
- `references/maca_mx_smi_guide_cn_v13.txt`
  - 来源 PDF：`references/maca-mx-smi-guide-cn-v13.pdf`
  - 仅作为平台入口和分流参考；具体命令、参数、字段解释转 `maca-mx-smi`

## 适用问题

- 平台安装前置条件、基础环境准备、快速上手步骤
- 设备状态检查入口、卡信息查看入口、平台级运维路线选择
- `mx-smi` 的平台入口判断；具体命令、参数与字段查询转到 `maca-mx-smi`
- 平台级术语、硬件/软件环境约束、用户指南中的一般性说明

## 快速分流

- C++ Kernel 语义 / 内建函数 / cooperative groups
  转到 `maca-cpp-programming`
- Runtime API 行为、stream / event / memcpy 语义
  转到 `maca-runtime-api`
- `mx-smi` 具体命令、字段与设备状态查询
  转到 `maca-mx-smi`
- `mxcc` 选项、编译阶段、设备链接、构建错误
  转到 `maca-mxcc-compiler-guide`
- Kernel Profiling、Kernel 优化、并行模式
  转到 `maca-kernel-profiling` / `maca-kernel-optimization` / `maca-parallel-patterns`

## Workflow

1. 先判断问题属于：
   - 平台安装 / 环境准备
   - 设备状态 / `mx-smi`
   - 平台总览 / 用户指南
2. 抽取关键词后用 `rg` 搜索：
   - `rg -n "关键词" references/maca_quick_start_guide_cn_v13.txt`
   - `rg -n "关键词" references/maca_user_guide_cn_v23.txt`
   - 对 `mx-smi` 具体命令/字段问题，直接转 `maca-mx-smi`；本技能只核对平台入口语境
3. 读取命中附近内容，并记录最近的 `===== Page N =====` 作为页码引用。
4. 回答时优先给：
   - 结论
   - 最小步骤 / 命令
   - 必要限制
   - 引用页码

## 高价值主题

- 安装前准备与平台依赖
- 平台组件检查
- 设备识别与状态确认
- `mx-smi` 查询入口与分流
- 用户指南中的平台级能力与限制

## Do not

- 不要编造平台命令、设备属性或安装步骤
- 不要把平台级问题扩写成 API 语义说明
- 不要在本技能内回答具体 `mx-smi` 子命令、字段或设置含义；转 `maca-mx-smi`
- 不要对未在指南中出现的版本兼容性做无依据承诺
