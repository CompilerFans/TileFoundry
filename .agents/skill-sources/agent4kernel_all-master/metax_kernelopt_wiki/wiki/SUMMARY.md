# Wiki 速查卡

Agent 优先读取此页，覆盖 80% 常见查询。本页只放高频参数、关键公式、常见问题入口和实战流程；完整阅读路径见 [index](../index.md)，算子专题导航见 [operator-optimization](cuda_ops/operator-optimization.md)，权威 Kernel 数量和文件索引见 [kernel-catalog](../references/kernel-catalog.md)。

---

## C500 关键硬件参数

| 参数 | 值 | 对比 A100 |
|------|----|-----------|
| AP (≈SM) | 104 | 108 |
| PEU/AP | 4 | 4 (CUDA Core/SM) |
| Warp Size | **64** | 32 |
| Max Threads/Block | 1024 | 1024 |
| Max Warps/AP | 32 (2048 threads) | 64 |
| Shared Memory/AP | 64 KB | 160 KB |
| SM Banks | 32 (4B/bank, 512×32 2-port RAM) | 32 |
| L2 Cache | 8 MB | - |
| L2 Cache Line | 128 B | 128 B |
| MTREG/AP | 2048 (每PEU 512)×64×32-bit | 2048×32×32-bit |
| STREG/AP | 3200 (每PEU 800)×32-bit | - |
| Max mtreg/Wave | 256 | 256 |
| Max streg/Wave | 104 | - |
| AP 指令发射 | 5 指令/cycle (Scalar/MMA/VectorMem/SM/MISC) | - |
| DRAM Bandwidth | ~1843 B/cycle | ~1950 B/cycle |
| SM Latency | ~64 cycle | ~28 cycle |

关键约束:
- **GVM Buffer**: ≤12 条正常, 13-16 拥堵, ≥17 严重堵塞
- **BSM Buffer**: 16 条, PEU0/1 和 PEU2/3 各一个通道
- **Block Size**: 建议 ≥512 (C500 Warp=64, 需 8+ Warps 填满 4 PEU)
- **Occupancy**: 至少 8 Active Warps/AP (25%)

---

## 高频优化模式速查

完整策略和细节见 [kernel-optimization](cuda_ops/kernel-optimization.md)。

| 模式 | 一句话 | 触发条件 | 详情页 |
|------|--------|----------|--------|
| **Memory Coalescing** | Warp 内连续地址合并为更少 transaction | 带宽低、stride/scatter、cacheline 未填满 | [kernel-optimization](cuda_ops/kernel-optimization.md#global-memory-合并访问) |
| **向量化访存** | `T* → float4*/uint64_t*` 一次读更多 | 数据连续对齐 | [kernel-optimization](cuda_ops/kernel-optimization.md) |
| **DivModFast** | Host 预计算乘数, Device 3 指令替代 ~20 条除法 | 循环内 `/` 或 `%` | [kernel-optimization](cuda_ops/kernel-optimization.md) |
| **线程粗化** | 每线程处理 N 元素，减少调度压力 | 每线程工作量小 | [kernel-optimization](cuda_ops/kernel-optimization.md) |
| **SM Tiling** | Block 内数据先搬到 Shared Memory | 数据有 Block 内复用 | [kernel-sgemm](gemm/kernel-sgemm.md) |
| **Warp Shuffle** | `__shfl_down_sync` 替代 SM 归约 | Reduce/Softmax 跨线程操作 | [kernel-reduction](guide/kernel-reduction.md) |
| **消除条件 Load** | 无条件 load + 恒等变换（Max 用中心值填充） | Max/Min Pooling 边缘分支 | [operator-pooling](cuda_ops/operator-pooling.md) |
| **Scale 预计算** | Host 算好 `s = in_scale/out_scale`，消除 Kernel 除法 | Scale 为常量 | [operator-arithmetic](cuda_ops/operator-arithmetic.md) |
| **模板特化** | `template<int KS> kernel<3>(...)` 编译期展开 | 参数取值有限 (kernel_size/stride) | [operator-pooling](cuda_ops/operator-pooling.md) |

---

## 关键公式

```
Occupancy = min(floor(2048/mtreg), floor(800/streg))
带宽利用率 = (输入+输出数据量 GB) / 耗时(s)
峰值算力 = fmma_flops × 104 AP × 4 PEU / (32 cycles / 1125 MHz)
AI = FLOPs / Bytes
Bandwidth Utilization = Achieved Bandwidth / Peak Bandwidth
Compute Gap = 1 - Measured FLOPS / Peak FLOPS
Bandwidth Gap = 1 - Achieved Bandwidth / Peak Bandwidth
Roofline Ceiling = min(Peak FLOPS, AI × Peak Bandwidth)
Roofline Gap = 1 - Measured FLOPS / Roofline Ceiling
```

公式含义和指标解释见 [performance-metric-interpretation](../references/performance-metric-interpretation.md)，用 Roofline 指导优化迭代见 [roofline-methodology](cuda_ops/roofline-methodology.md)。

---

## 关键 Builtin / 工具链

| 名称 | 用途 | 替代 |
|------|------|------|
| `__builtin_mxc_rcpf(x)` | 单精度倒数 (1 指令) | `/` 运算符 |
| `__builtin_expf(x)` | 硬件加速 exp (1 指令) | `expf()` |
| `__builtin_mxc_get_time()` | AP 时钟计数器插桩 | - |
| `__umulhi(m, idx)` | 取 32-bit 乘的高 32 位 (DivModFast 核心) | - |
| `__shfl_down_sync(mask, var, delta)` | Warp 内数据下移 | SM 归约 |
| `__launch_bounds__(maxT, minB)` | 告知编译器线程数, 约束寄存器分配 | - |
| `__builtin_assume_aligned(ptr, n)` | 告知编译器对齐信息 | - |
| `#pragma unroll N` | 循环展开 | - |

**工具**: `cucc`/`mxcc` 编译 → `mcTracer` (端到端) → `mcProfiler` (Kernel 级指标) → `Cycle Trace` (指令级) → Compiler Explorer (汇编)

---

## 常见问题 → 页面速查

| 问题 / 目标 | 入口 | 备注 |
|-------------|------|------|
| 不知道该用哪个 profiling 工具 | [profiling-tools](../references/profiling-tools.md) | 工具选择和使用流程 |
| 看懂 mcProfiler / Cycle Trace 指标 | [performance-metric-interpretation](../references/performance-metric-interpretation.md) | Roofline、stall、shared memory、occupancy 信号 |
| 用 Roofline 指导优化迭代 | [roofline-methodology](cuda_ops/roofline-methodology.md) | Profile → Gap → Bottleneck → Optimize |
| 优化 Global→Shared 搬运 | [memcpy-async-experience](experience/memcpy-async-experience.md) | BSM/shared 搬运、layout、barrier |
| 优化后出现 NaN / 精度差异 | [precision-guard](guide/precision-guard.md) | 正确性、精度、边界 shape |
| 查询已知反例和踩坑 | [optimization-pitfalls](../references/optimization-pitfalls.md) | 性能和正确性反例 |
| 汇编有 `ldp`/`stp` 指令 | [hw-limitations](hardware/c500-hw-limitations.md) | Private Memory 消除 |
| 想优化内存操作 | [operator-concat](cuda_ops/operator-concat.md) / [operator-transpose](cuda_ops/operator-transpose.md) / [operator-pad](cuda_ops/operator-pad.md) / [operator-slice](cuda_ops/operator-slice.md) | Concat / Transpose / Pad / Slice |
| 想优化激活函数 | [operator-activations](cuda_ops/operator-activations.md) | Swish / ReLU / GELU |
| 想优化池化 / 归一化 / Resize | [operator-pooling](cuda_ops/operator-pooling.md) / [operator-normalization](cuda_ops/operator-normalization.md) / [operator-resize](cuda_ops/operator-resize.md) | NN 常见算子 |
| 想优化 Reduce / Softmax | [operator-reduce](cuda_ops/operator-reduce.md) / [operator-softmax](cuda_ops/operator-softmax.md) | 归约、三步法 Softmax |
| 想优化 GEMM | [kernel-sgemm](gemm/kernel-sgemm.md) → [gemm-optimization](gemm/gemm-optimization.md) | 基础到进阶 |
| 想用 MMA 指令或 Split-K | [gemm-optimization](gemm/gemm-optimization.md) | MMA 指令、内存优化、Split-K |
| 想确认 MMA 线程 / MTREG layout | [FP32 16x16x4](gemm/mma-fp32-in-fp32-out-16x16x4-layout.md) / [FP16 16x16x16](gemm/mma-fp16-in-fp32-out-16x16x16-layout.md) / [INT8 16x16x16](gemm/mma-int8-in-int32-out-16x16x16-layout.md) | Layout 参考 |
| Torch 算子 | [torch-cudaloops](torch/torch-cudaloops.md) / [torch-index-scatter](torch/torch-index-scatter.md) / [torch-normalization-softmax](torch/torch-normalization-softmax.md) / [torch-other](torch/torch-other.md) | CUDA Loops、Index/Scatter、Normalization/Softmax、其他 |
| Warp Shuffle / Vote / Match API | [mxmaca-programming-guide](hardware/mxmaca-programming-guide.md) | 编程指南要点 |
| Kernel 优化完整 Checklist | [kernel-optimization](cuda_ops/kernel-optimization.md) | 通用优化策略权威页 |
| C500 vs A100 差异 | [c500-architecture](hardware/c500-arch-overview.md) | 架构与存储子系统 |
| C500 硬件限制 | [hw-limitations](hardware/c500-hw-limitations.md) | Private Memory、Partial Write、Page Size |
| 术语不清楚 | [glossary](../references/glossary.md) | 术语速查 |
| 完整 Kernel 函数索引 | [kernel-catalog](../references/kernel-catalog.md) | 权威数量、文件和分类口径 |
| 所有算子的通用索引 | [operator-optimization](cuda_ops/operator-optimization.md) | 算子专题导航 |

---

## 实战优化工作流

1. **采集指标**: 用 mcProfiler / Cycle Trace 查看 Roofline、带宽、stall、shared memory、occupancy
2. **解释瓶颈**: 对照 [性能指标解释](../references/performance-metric-interpretation.md) 判断 compute / memory / under-roof / shared memory / occupancy 信号
3. **选择修改**: 按 [Roofline 方法论](cuda_ops/roofline-methodology.md) 选择一个最小可验证优化
4. **汇编检查**: Compiler Explorer 搜索 `ldp` (PM), 确认访存位宽 (b32/b64/b128)
5. **效果验证**: 同 shape 对比性能，并按 [精度防护](guide/precision-guard.md) 验证正确性

---

## Wiki 页面组织

```
../index.md                 ← 完整阅读路径（根目录）
SUMMARY.md                  ← 你在这里
guide/                      ← 入门教程 (getting-started, kernel-reduction)
hardware/                   ← 硬件与编程环境 (c500-arch-overview, hw-limitations, mxmaca-*)
gemm/                       ← GEMM/MMA/BF16 矩阵乘 (kernel-sgemm, gemm-optimization, mma-*layout)
cuda_ops/                   ← 通用算子优化 (kernel-optimization, roofline, 15个PPL算子)
experience/                 ← 实战经验 (performance bottlenecks, correctness errors)
torch/                      ← 4 个 Torch 适配算子优化
code/                       ← 82 个完整源码示例
../references/              ← 参考 (maca-builtins, kernel-catalog, profiling-tools, glossary)
```
