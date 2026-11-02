# 算子优化实战指南

<!-- tl;dr: Operator topic index — links to 19 operator-specific pages (PPL: memory ops, arithmetic, activations, NN ops, reformat; Torch: CUDA Loops, index/scatter, normalization/softmax, misc), with host-side checklist; authoritative kernel counts and file paths live in ref/kernel-catalog.md, universal optimization patterns live in optimize/kernel-optimization.md. -->

从优化 Kernel 中提炼的算子专题导航，按算子拆分为独立页面方便检索。本页负责“去哪看某类算子”；权威 Kernel 数量、文件路径和统计口径见 [优化 Kernel 函数目录](../../references/kernel-catalog.md)，通用优化策略见 [Kernel 性能优化技巧](kernel-optimization.md)。

---

## PPL 算子（62 类, 426 Kernels）

### 内存操作

| 算子 | Kernels | 说明 |
|------|---------|------|
| [Concat](operator-concat.md) | 20 | 张量拼接, opt_1/8/16 + NHWC int8 + SM 多输入 |
| [Transpose](operator-transpose.md) | 19 | 张量转置, SM Tiling + Bank Conflict Free |
| [Pad](operator-pad.md) | 6 | 特征图填充, 双 SM buffer + Warp 行处理 |
| [Slice](operator-slice.md) | 10 | 张量切片, float2 + 3D Grid + stride 特化 |
| [Gather 系列](operator-gather.md) | 11 | Gather / GatherElements / GatherND / GatherReshapeAdd |
| [Split / Expand](operator-split-expand.md) | 12 | Split / FusedSplit / Expand |

### 算术运算

| 算子 | Kernels | 说明 |
|------|---------|------|
| [Arithmetic 系列](operator-arithmetic.md) | 45 | Add/Sub/Mul/Div + Fused + Bitwise + Einsum |

### 激活函数

| 算子 | Kernels | 说明 |
|------|---------|------|
| [一元激活函数](operator-activations.md) | 48 | Swish / ReLU / LeakyReLU / GELU / QuickGELU / HardSigmoid / CELU / ELU / SELU / Shrink / ThresholdedReLU / Cast / IsInf / IsNan / UnaryZero |

### NN 算子

| 算子 | Kernels | 说明 |
|------|---------|------|
| [Pooling](operator-pooling.md) | 43 | Max / Average / Global Average Pooling |
| [Resize](operator-resize.md) | 39 | Bilinear / Nearest 插值, SM Tiling |
| [Normalization](operator-normalization.md) | 30 | LayerNorm / GroupNorm / InstanceNorm / FusedAddLayerNorm |
| [Reduce](operator-reduce.md) | 16 | Reduce (Sum/Mean/Max/Min) + ArgMax |
| [Softmax](operator-softmax.md) | 7 | Softmax / LogSoftmax, 三步法 + VPT |
| [Reformat](operator-reformat.md) | 97 | CvtType / CvtFormatType / CvtTypeTensor / Reformat |
| [其他 NN 算子](operator-other.md) | 28 | TopK / TriLu / CumSum / SplitActivation / Random / OneHot / EyeLike / RoIAlign / NMS / DeformConv / BGEMM / GemmInt8 / Conv / Where / Reshape / Subpixel |

---

## Torch 算子（29 类, 232 原始记录 / 236 专题条目）

| 算子 | Kernels | 说明 |
|------|---------|------|
| [CUDA Loops](../torch/torch-cudaloops.md) | 146 | CUDALoopsCopy / Arity0~5 / Multiout / Highdim |
| [索引与 Scatter/Gather](../torch/torch-index-scatter.md) | 25 | IndexKernel / indexing_opt / ScatterGather / Indexing |
| [归一化与 Softmax](../torch/torch-normalization-softmax.md) | 38 | LayerNorm / GroupNorm / BatchNorm / Softmax |
| [其他 Torch 算子](../torch/torch-other.md) | 27 | Dropout / UpSample / DilatedMaxPool / TensorTopK / Shape / Reduce |

---

## Host 端优化 Checklist

1. **Scale 预计算**: `s = in_scale / out_scale` 在 Host 端计算, 作为 Kernel 参数
2. **DivModFast 预计算**: Host 端初始化 `DivModFast(divisor)`, 作为 Kernel 参数
3. **标量预加载**: one_scalar 模式下 Host 端 `cudaMemcpy` 取出 `input[0]`
4. **多版本选择**: 根据对齐/大小/数据类型在 Host 端选择最优 Kernel 变体
5. **Grid/Block 维度设计**: Block Size ≥ 512 (C500 Warp=64, 需 8+ Warps 填满 4 PEU)

---

## 相关页面

- [Kernel 优化技巧](kernel-optimization.md) — 优化 Checklist & 最佳实践
- [优化 Kernel 函数目录](../../references/kernel-catalog.md) — Kernel 索引与统计
- [C500 软硬件限制](../hardware/c500-hw-limitations.md) — PEU 利用率、Private Memory 等
- [词汇表](../../references/glossary.md) — 术语速查
