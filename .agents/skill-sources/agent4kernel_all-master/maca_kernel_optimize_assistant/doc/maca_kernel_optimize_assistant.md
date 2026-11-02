# MACA 算子优化助手

用于 MACA 算子的优化、profiling 决策与经验沉淀，覆盖算子分析、优化验证、瓶颈判断、规则维护等环节，并提供支持多轮迭代与结果追踪的工作流能力。

## 重点能力

- 支持基于已有算子目录的 MACA 算子优化
- 支持从算子规格描述（YAML spec / Torch 实现 / 文字描述）自动生成算子单测目录
- 支持 profiling 决策与瓶颈类型识别
- 支持基于已有记录更新优化规则与经验库
- 支持输出统一的优化结果、profiling 结论与规则维护诊断

## 适用场景

### 已有 MACA 单测目录的算子优化（模式 A）
用户提供待优化算子单测目录，Agent 自动完成语义理解、基线确认、多轮候选优化、验证比较与最终版本保留。

### 从算子规格创建并优化（模式 B）
用户提供算子的规范化规格描述（YAML spec）、PyTorch 代码片段或自然语言描述，Agent 自动生成可编译运行的单测目录，然后接入优化流程。

## 支持范围

### 算子类型
支持 elementwise、layernorm、matmul、reduction、softmax 等典型算子类型的优化与分析。

### 工作流类型
支持算子优化流程、profiling 决策流程、经验沉淀流程，以及面向算子优化全生命周期的组合工作流。

### 结果类型
支持输出优化结果、profiling 分析结果、规则维护结果及统一的过程记录。

## 典型输入

### 模式 A：已有算子目录

```
算子目录: <待优化算子路径>
```

使用示例：
> 优化 /path/to/relu_run


### 模式 B：算子规格描述

```yaml
operator:
  name: layernorm_forward
  family: layernorm
  semantics: "Y = (X - mean) / sqrt(var + eps) * gamma + beta"
  inputs:
    X: {shape: [B, N], dtype: fp32, layout: contiguous}
    gamma: {shape: [N], dtype: fp32, layout: contiguous}
    beta: {shape: [N], dtype: fp32, layout: contiguous}
  outputs:
    Y: {shape: [B, N], dtype: fp32}
  params:
    eps: {value: 1e-5, dtype: fp32}
  dimensions: {B: 512, N: 1024}
  tolerance: {atol: 0.1, rtol: 0.001}
  target:
    backend: maca_extension
```

使用示例：
> 根据以下算子规格，生成单测目录并优化：（附上 YAML spec）

也支持 Torch 代码片段：
> 优化以下 torch 算子的 MACA kernel 实现：
> `y = torch.nn.functional.gelu(x)`，x shape 为 (1024, 16384)，dtype=float32


### 产物

产物输出到 `<工作区>/profile-artifacts/<kernel>_v<N>_<tag>/`：

| 产物 | 内容 |
|---|---|
| `REPORT_<tag>.md` | 诊断报告 — bound classification + 所有指标 + 诊断结论 |
| `analysis/digest_<tag>.md` | 摘要分析 — 关键指标汇总表 + 诊断优先级 |
| `analysis/metrics_all_<tag>.json` | 全量结构化指标（~50 个维度） |
| `analysis/metrics_key_<tag>.json` | 关键指标子集 |
| `artifacts/` | 原始采集产物（mcTracer/CycleTrace/mcProfiler JSON + PNG 图表） |

诊断维度、Pattern → Fix 映射等参考材料由 trace-report skill 自身提供。

## 预期输出

- 优化后的 `inc/tmp_use.cuh`
- 优化迭代记录 `ITERATIONS.md`
- 最终版本优化算子的性能结论：`time_before_opt`、`time_after_opt`、`runtime_ratio`、`precision`
- profiling 报告（如触发 trace-report）：`REPORT_<tag>.md`、`digest_<tag>.md`、metrics JSON
- 经验沉淀记录，写入历史经验库
