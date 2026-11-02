---
name: maca-kernel-doctor
description: "Use when running or interpreting MACA Kernel Doctor/maca-kt static resource diagnostics for .maca, .cu, .o, or executable inputs, including register pressure, private-memory spill, shared-memory footprint, occupancy, block-size, launch-bounds, or resource-risk reports."
---

# MACA Kernel Doctor 静态诊断指南

版本：v1.1（2026-06-29）

MACA Kernel Doctor 是外部静态资源诊断工具；本仓库只保留使用边界和报告解读方法，不打包工具本体。本技能是 `maca-kernel-dev-and-opt` 工作流下的静态诊断卫星；报告结论应交回主流程，再与 `maca-kernel-profiling`（计时）和 `maca-kernel-optimization`（优化落地）配合使用。

## 本技能覆盖范围

- 当前环境中的工具定位与 `--help` 核对
- 已实际运行报告的解读方法
- 静态资源风险到优化 skill 的分流
- 与其他 skill 的衔接

## 本技能不覆盖

- 运行时 profiling（计时、带宽测量）→ 交回 `maca-kernel-dev-and-opt` 调用 `maca-kernel-profiling`
- 优化决策与代码修改 → 交回 `maca-kernel-dev-and-opt` 调用 `maca-kernel-optimization`
- GEMM 专项优化 → `maca-gemm-optimization`
- mxcc 编译器选项 → `maca-mxcc-compiler-guide`

---

## 1. 适用场景

- 在当前机器已安装 Kernel Doctor 时，检查 `.maca` / `.cu` / `.o` / `.out` 中的 kernel 资源风险
- 判断寄存器压力、stack frame、private memory、shared memory 是否限制 occupancy
- 检查 block size 是否适配 wave64
- CI 集成中的 kernel 资源检查（仅当项目 CI 已安装并固定该工具版本）

**如果用户只知道"慢"但没有热点 kernel**，先交回 `maca-kernel-dev-and-opt`，由主流程调用 `maca-kernel-profiling` 建立基线。

---

## 2. 工具入口

先确认工具在当前机器上的位置；如果找不到工具，不要给出规则编号、退出码或示例输出结论。

```bash
which maca-kt || true
which maca_kernel_doctor.py || true
<detected-kernel-doctor-command> --help
```

### 使用流程

1. 用 `which` 或项目文档确认命令路径。
2. 运行 `--help`，记录工具版本、支持的输入类型、flags 和退出码语义。
3. 只使用 `--help` 明确列出的 flags；不要套用其他环境的命令。
4. 保存原始报告，再把资源风险交回 `maca-kernel-dev-and-opt`，由主流程调用 `maca-kernel-optimization` / `maca-gemm-optimization` 处理。

### 输入类型

| 输入 | 适用场景 | 注意 |
|:-----|:---------|:-----|
| 源文件 | 开发阶段 | 需当前工具 `--help` 明确支持 |
| 对象文件 | 稳定诊断 | 需确认编译产物包含可解析资源信息 |
| 可执行文件 | 内嵌 kernel 元数据 | 需确认工具支持二进制解析 |
| 编译命令 | 保留编译上下文 | 只使用当前工具支持的 compile wrapper |

---

## 3. 报告解读范围

不同 Kernel Doctor 版本可能使用不同规则编号、阈值和退出码。本技能不维护固定 R001-R014 规则表；拿到报告后按实际字段归类：

| 报告现象 | 解读方向 | 后续 skill |
|:---------|:---------|:-----------|
| 寄存器压力、stack frame、spill、private memory | 先确认是否影响运行时，再减少活跃变量或调整结构 | `maca-kernel-optimization` |
| shared memory footprint 或 occupancy 限制 | 判断复用收益是否抵消并发下降 | `maca-kernel-optimization` |
| block/thread 配置提示 | 结合 wave64、设备限制和实测 occupancy 重新评估 launch 配置 | `maca-parallel-patterns` |
| launch bounds 提示 | 只作为编译器约束实验，不机械套用 | `maca-mxcc-options` |
| 小 kernel / launch 风险 | 用 timeline 或 event 区分 launch 开销与 kernel 本体 | `maca-runtime-optimization` |

---

## 4. 报告解读方法

### 4.1 报告结构

```
Kernel: my_kernel
  <rule-or-field>: <tool-specific message>
  <resource>: <value> (<tool-specific threshold or severity, if present>)
```

### 4.2 解读顺序

```
1. 记录工具版本、命令、输入文件和完整原始报告
2. 把字段分为 register/private/shared/block/launch/timeline 风险
3. 用实际计时或 profiler 验证该风险是否影响性能
4. 一次只改一个结构变量，重新编译、重新诊断、重新测量
```

---

## 5. 与其他 Skill 的衔接

```
maca-kernel-dev-and-opt（主流程）
    → maca-kernel-doctor（静态诊断）
    → 发现资源风险
    → 主流程调用 maca-kernel-profiling（运行时测量）验证影响
    → 主流程调用 maca-kernel-optimization（优化落地）修改代码
    → 必要时再次调用 maca-kernel-doctor 复查
```

---

## 相关技能分流

| 场景 | 转到 |
|:-----|:-----|
| 热点 kernel 未知 | `maca-kernel-dev-and-opt` 编排 `maca-kernel-profiling` |
| 优化决策与代码修改 | `maca-kernel-dev-and-opt` 编排 `maca-kernel-optimization` |
| GEMM 专项优化 | `maca-gemm-optimization` |
| mxcc 编译选项 | `maca-mxcc-compiler-guide` |
| 设备状态检查 | `maca-mx-smi` |
