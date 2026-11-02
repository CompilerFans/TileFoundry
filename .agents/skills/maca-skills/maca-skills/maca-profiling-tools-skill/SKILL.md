---
name: maca-profiling-tools
description: "Use when mcProfiler or mcTracer data collection/reading is needed, including profiling job setup, metric selection, report files, trace capture, timeline views, or tool-specific event interpretation."
---

# MACA Profiling Tools 使用指南

版本：v1.1（2026-06-29）

本技能面向 **mcProfiler / mcTracer 工具使用**，是 `maca-kernel-dev-and-opt` 工作流下的工具采集卫星。它负责"工具怎么用、怎么采集、怎么解读报告"；性能归因、优化排序和跨 skill 分流交回 `maca-kernel-dev-and-opt`，由主流程决定是否调用 `maca-kernel-profiling` 和 `maca-kernel-optimization`。

## Primary references

- `references/maca_mcprofiler_guide_cn_v05.txt`（`rg` + `===== Page N =====`）
- `references/maca_mctracer_guide_cn_v07.txt`（`rg` + `===== Page N =====`）

## 本技能覆盖范围

- mcProfiler：UI 驱动的采样任务创建、指标类别选择、报告解读
- mcTracer：trace 采集命令、输出格式、时间线查看、事件类型
- 工具选择决策：什么时候用 mcProfiler vs mcTracer
- 从工具输出到性能分析的衔接

## 本技能不覆盖

- 性能归因方法论（roofline、瓶颈分类）→ 交回 `maca-kernel-dev-and-opt` 调用 `maca-kernel-profiling`
- Kernel 优化决策 → 交回 `maca-kernel-dev-and-opt` 调用 `maca-kernel-optimization`
- GEMM 专项优化 → `maca-gemm-optimization`
- GPU event / torch.profiler 计时 → `maca-kernel-profiling`

---

## 1. 工具选择

| 场景 | 推荐工具 | 原因 |
|:-----|:---------|:-----|
| 需要 GPU 级 metric 类别（Memory / Computing / Scheduling） | mcProfiler | 按类别聚合的性能指标 |
| 需要 kernel 级时间线（launch、执行、同步） | mcTracer | 按时间序列展示活动事件 |
| 首次 profiling，不知道慢在哪里 | mcTracer | 先拆出 kernel、copy、sync、launch gap 和热点 kernel |
| 已知热点 kernel，需要指标细分 | mcProfiler | 对热点 kernel 看 Memory / Computing / Scheduling 等指标类别 |
| CI 集成 / 自动化检查 | mcTracer 或项目自带脚本 | 仅使用当前工具文档明确支持的命令行能力 |

---

## 2. mcProfiler 使用流程

### 2.1 基本流程

```
编译目标程序（加 -lmcToolsExt）
    → 创建采样任务（选择指标 + 设置命令）
    → 执行采样（多轮测量）
    → 查看报告（按类别分析）
    → 保存报告与采样配置
```

### 2.2 编译准备

```bash
# 编译时链接 mcToolsExt 库
mxcc -O3 kernel.maca -o kernel.out -lmcToolsExt
```

### 2.3 采样任务创建

mcProfiler 采用 **Windows 可视化 + Linux 采样** 的方式：
- Windows 端：可视化 UI，创建任务、选择指标、查看报告
- Linux 端：实际采样执行

**指标选择**（多选，指标越多采样轮次越多）：

| 类别 | 包含指标 | 分析方向 |
|:-----|:---------|:---------|
| **Memory** | 以当前报告实际字段为准 | 访存瓶颈 |
| **Computing** | 以当前报告实际字段为准 | 计算瓶颈 |
| **Scheduling** | 以当前报告实际字段为准 | 调度瓶颈 |

### 2.4 报告解读

采样完成后，报告按类别组织：

**Memory 类指标关注点**：
- 报告中与带宽、缓存、访存请求相关的字段
- 字段名和含义以当前 mcProfiler 报告和官方文档为准

**Computing 类指标关注点**：
- 报告中与计算单元利用、指令类别相关的字段
- 不要把外部 profiler 的字段名直接当成 mcProfiler 字段

**Scheduling 类指标关注点**：
- 报告中与调度、发射、等待相关的字段
- 需要结合 mcTracer timeline 或 kernel 计时确认影响

### 2.5 数据留存

当前打包的 mcProfiler 文档未证明 CSV/JSON 命令行导出能力。需要自动化回归时，先确认当前工具版本是否支持导出；否则保存报告截图、原始任务配置和项目侧计时 CSV。

---

## 3. mcTracer 使用流程

### 3.1 基本命令

```bash
# 基本 trace 采集
mcTracer ./kernel.out

# 自定义输出目录和文件名
mcTracer --odname ./trace_output --name my_trace ./kernel.out

# 调试模式
mcTracer --debug ./kernel.out
```

### 3.2 输出文件

```
tracer_out_${timestamp}/
└── tracer_out-${pid}.json    # mcTracer JSON 数据文件，用于 mcTracer-Viewer
```

**查看方式**：
- mcTracer UI：直接打开 JSON 文件
- 以当前工具版本支持的可视化查看器为准

### 3.3 时间线解读

mcTracer 时间线展示的事件类型：

| 事件类型 | 说明 | 关注点 |
|:---------|:-----|:-------|
| Kernel launch | kernel 启动 | launch gap、host 侧空隙 |
| Kernel execution | kernel 执行时间 | 热点 kernel 识别 |
| Memory copy | H2D / D2H 传输 | 传输时间占比 |
| Synchronization | 同步事件 | 不必要的同步 |
| 同步 / barrier 类事件 | 若当前工具显示该类事件 | 同步开销 |

### 3.4 常见分析模式

**识别热点 kernel**：
```
时间线中执行时间最长的 kernel → 交回 maca-kernel-dev-and-opt 调用 maca-kernel-profiling 深入分析
```

**识别 launch gap**：
```
相邻 kernel 之间的空隙 → 检查是否有不必要的同步或 host 计算
```

**识别同步开销**：
```
Host/runtime Synchronization 事件占比高 → 交回 maca-kernel-dev-and-opt 判断是否调用 maca-runtime-optimization 优化 stream/event 同步策略
```

**识别传输瓶颈**：
```
Memory copy 事件占比高 → 检查是否可用 pinned memory、async copy、或减少传输量
```

---

## 4. mcProfiler vs mcTracer 对比

| 维度 | mcProfiler | mcTracer |
|:-----|:-----------|:---------|
| **输出** | 按类别聚合的 metric 报告 | 按时间序列的事件流 |
| **粒度** | kernel 级 / 类别级 | 事件级 / 时间点级 |
| **分析方向** | "为什么慢"（带宽/计算/调度） | "哪里慢"（哪个 kernel / 哪段时间） |
| **查看方式** | Windows UI | mcTracer UI 或当前版本支持的查看器 |
| **导出** | 以当前工具版本为准 | JSON（mcTracer-Viewer 可打开的数据文件） |
| **适用阶段** | 已知热点 kernel，深入分析 | 全局概览，识别热点 |

**推荐组合使用**：
1. 先用 mcTracer 做全局时间线，识别热点 kernel
2. 再用 mcProfiler 对热点 kernel 做指标分析
3. 将结果交回 `maca-kernel-dev-and-opt`，由主流程调用 `maca-kernel-profiling` 做归因并决定后续优化路径

---

## 5. 从工具输出到性能分析

```
mcTracer 时间线
    → 识别热点 kernel
    → mcProfiler 指标分析
    → Memory / Computing / Scheduling 分类
    → 交回 maca-kernel-dev-and-opt
    → 主流程调用 maca-kernel-profiling 做 roofline / 瓶颈归因
    → 主流程调用 maca-kernel-optimization 做优化落地
```

---

## 6. 参考文档检索

`rg -n "关键词" references/maca_mcprofiler_guide_cn_v05.txt`
`rg -n "关键词" references/maca_mctracer_guide_cn_v07.txt`

页码 marker：`===== Page N =====`

---

## 相关技能分流

| 场景 | 转到 |
|:-----|:-----|
| 性能归因方法论（roofline、瓶颈分类） | `maca-kernel-dev-and-opt` 编排 `maca-kernel-profiling` |
| Kernel 优化决策 | `maca-kernel-dev-and-opt` 编排 `maca-kernel-optimization` |
| GEMM 专项优化 | `maca-gemm-optimization` |
| Runtime / stream 优化 | `maca-runtime-optimization` |
| 设备状态检查 | `maca-mx-smi` |
