# MACA 算子优化助手使用示例

## 模式 A：已有算子目录

提供待优化算子目录即可，Agent 自动编排算子分析、优化验证、瓶颈判断、规则维护等环节，进行 MACA 算子的端到端优化。

### 推荐提问

直接给出算子目录：

```text
优化 服务器上该路径算子：/mnt/data_hdd2/user/hongye/maca_opt_assistant/relu_run，服务器 opttest@10.0.180.12，密码Metaxpdeai@12test，使用容器 jxie_test
```
Agent 将自动完成语义理解、baseline确认、9 轮迭代优化、正确性/性能验证、最终稳定性复测和经验沉淀。

### 参数说明

只需提供算子目录：

```text
算子目录: <待优化算子单测路径>
```

算子目录通常包含：

```text
<op>/
├── run.sh
├── Makefile
├── config/
│   └── trace_report_env.yaml  (trace profiling 配置)
├── inc/
│   ├── common.h
│   ├── tmp_ori.cuh    (baseline，规范名)
│   ├── tmp_check.cuh  (baseline 副本，向后兼容)
│   └── tmp_use.cuh    (优化路径)
└── src/
    └── tmp_test.cu  （测试入口，支持 exec_mode 参数）
```

## 模式 B：从算子规格创建

提供算子的规范化规格描述，Agent 自动生成单测目录并接入优化流程。

### 使用 YAML 规格描述

```text
服务器 opttest@10.0.180.12，密码Metaxpdeai@12test，使用容器 jxie_test，根据以下算子规格，生成单测目录并优化：

> ```yaml
> operator:
>   name: gelu
>   family: elementwise
>   semantics: "Y = 0.5 * X * (1 + tanh(sqrt(2/pi) * (X + 0.044715 * X^3)))"
>   inputs:
>     X: {shape: [B, N], dtype: fp32, layout: contiguous}
>   outputs:
>     Y: {shape: [B, N], dtype: fp32}
>   dimensions: {B: 1024, N: 16384}
>   tolerance: {atol: 0.1, rtol: 0.001}
>   target:
>     backend: maca_extension
> ```
```
Agent 将：
1. 调用 maca-ut-builder 解析 YAML spec
2. 生成朴素 CUDA kernel 和完整单测目录
3. 在容器中编译验证通过
4. 接入 maca_operator_skill 进行 9 轮迭代优化
5. 调用 maca_skill_evolver 进行经验沉淀

### 使用 Torch/CUDA 代码片段
```text
服务器 opttest@10.0.180.12，密码Metaxpdeai@12test，使用容器 jxie_test，优化以下 torch 算子：

import torch
x = torch.randn(1024, 16384, dtype=torch.float32, device='cuda')
y = torch.nn.functional.relu(x)

```
Agent 将自动分析 torch 代码，提取算子语义、shape 和 dtype，生成 YAML spec，再走完整流程。

### 使用文字描述

```text
服务器 opttest@10.0.180.12，密码Metaxpdeai@12test，使用容器 jxie_test，帮我优化一个 softmax 算子，输入 shape 为 (512, 1024)，float32 类型，按最后一维做 softmax
```
Agent 将从文字描述中提取算子规格，生成 YAML spec，再走完整流程。

## 预期输出

- 优化后的 `inc/tmp_use.cuh`
- 优化迭代记录 `ITERATIONS.md`
- 性能结论：`time_before_opt`、`time_after_opt`、`runtime_ratio`、`precision`
- 经验沉淀记录，写入历史经验库


## 使用要点

- 模式 A：提供算子目录即可
- 模式 B：提供 YAML spec / Torch 代码 / 文字描述，Agent 自动生成目录并优化
- profiling 由 trace-report在优化阶段按需自动触发，采集 mcTracer / CycleTrace / mcProfiler 三工具数据并输出诊断报告
- 经验沉淀由工作流在优化结束后自动触发
- 最终保留的 `inc/tmp_use.cuh` 是历史最佳正确版本
