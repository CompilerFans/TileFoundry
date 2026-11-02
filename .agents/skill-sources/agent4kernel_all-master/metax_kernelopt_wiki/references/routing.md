# 路由策略

本包使用精简的双键路由策略。C500 硬件上下文始终有效。

```text
执行前：以算子类型为主键。
执行后：以失败类型或瓶颈类型为主键。
```

## 执行前

固定加载 C500 硬件指导与验证流程：

```text
MACA/C500 -> hardware/c500.md
真实验证 -> verification.md
```

再将算子家族作为主要先验。

示例：

```text
layernorm task -> operator_families/layernorm.md
softmax task   -> operator_families/softmax.md
matmul task    -> operator_families/matmul.md
```

然后只加载可预见的高风险问题文件：

```text
fp16/bf16 + reduction -> issues/precision_error.md
非 2 的幂 shape -> issues/boundary_error.md
归约密集算子 -> issues/reduction_bottleneck.md
自定义基准测试框架 -> issues/benchmark_bug.md
```

## 执行后

使用观测到的问题标签作为主键。

示例：

```text
compile_error -> issues/compile_error.md
runtime_memory_error -> issues/runtime_memory_error.md
boundary_error -> issues/boundary_error.md
precision_error -> issues/precision_error.md
memory_bottleneck -> issues/memory_bottleneck.md
parallelism_bottleneck -> issues/parallelism_bottleneck.md
reduction_bottleneck -> issues/reduction_bottleneck.md
benchmark_bug -> issues/benchmark_bug.md
```

始终保留 `references/hardware/c500.md` 和算子家族文件作为上下文，但不要加载无关的问题文件。

## 按需加载

不要一次性加载所有问题文件。

- 实现阶段：加载 `references/hardware/c500.md`、`references/verification.md`、一个算子家族文件，以及只加载可预见的问题文件。
- 正确性调试阶段：只加载匹配失败标签的问题文件。
- 性能优化阶段：只加载与实测瓶颈匹配的问题文件。

这可避免上下文污染，并防止无关优化规则过早应用。

## Wiki 深入资料映射

### 硬件与平台

| 触发条件 | 读取资料 | 用途 |
|---|---|---|
| 需要解释 C500 并行层次、存储层次或硬件假设 | `../../../../metax_kernelopt_wiki/wiki/arch/c500-architecture.md` | 补充 C500 并行层次、存储子系统、数据局部性和 microbenchmark 参考值 |
| 遇到编译限制、异常性能退化或边界行为 | `../../../../metax_kernelopt_wiki/wiki/arch/hw-limitations.md` | 补充 private memory、partial write、page size 等软硬件限制 |
| 涉及平台语法、编译报错或 CUDA 迁移差异 | `../../../../metax_kernelopt_wiki/wiki/arch/mxmaca-language-compiler.md` | 补充 MXMACA 语言特性、编译器行为、PTX rejuvenator 和 wave=64 差异 |
| 引入平台相关 intrinsic 或编译提示前 | `../../../../metax_kernelopt_wiki/wiki/arch/mxmaca-programming-guide.md` | 补充 launch bounds、unroll、warp shuffle、MMA、cooperative groups、memcpy_async 和内联汇编用法 |

### 验证与性能分析

| 触发条件 | 读取资料 | 用途 |
|---|---|---|
| 正确性失败或精度结论不稳定 | `../../../../metax_kernelopt_wiki/wiki/guide/precision-guard.md` | 补充精度验证边界、误差判断、fp32 accumulation 和 tolerance 使用规则 |
| 需要采集或解释 profiling 证据 | `../../../../metax_kernelopt_wiki/wiki/ref/profiling-tools.md` | 补充 mcTracer、CycleTrace、mcProfiler 等工具的适用边界和产物含义 |
| 需要从 profiling 指标判断瓶颈类型 | `../../../../metax_kernelopt_wiki/wiki/ref/performance-metric-interpretation.md` | 补充 roofline、stall、bank conflict、occupancy 等指标含义 |
| 需要判断 memory-bound 或 compute-bound 并排序优化方向 | `../../../../metax_kernelopt_wiki/wiki/optimize/roofline-methodology.md` | 补充算术强度、带宽/算力上限和优化分流策略 |
| 候选优化变差、结果异常或需要避免重复试错 | `../../../../metax_kernelopt_wiki/wiki/ref/optimization-pitfalls.md` | 补充常见性能反例和正确性反例 |

## 编辑目标选择

以下情况优先选择 `references/operator_families/`：

- 问题只出现在一个算子家族中，
- 证据基于一两个任务，
- 修复依赖算子语义。

以下情况优先选择 `references/issues/`：

- 同类问题出现在多个算子家族中，
- 修复显然通用，
- 问题与算子语义无关。

不确定时，先更新算子家族文件。局部编辑比全局规则更安全。
