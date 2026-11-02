# 优化 Kernel 函数目录

<!-- tl;dr: Authoritative kernel catalog — raw source records are 426 PPL kernels + 232 Torch kernels; visible topic tables group them into 426 PPL entries + 236 Torch topic entries, with file paths, kernel counts, core optimization techniques, and links to detailed operator pages. -->

从 `raw/` 目录的 xlsx 表格中提取的 MXMACA 优化 Kernel 函数索引。本页是 Kernel 数量、文件路径和分类口径的权威入口；优化细节见各算子专题页。

统计口径:
- `原始记录` 指 xlsx 中的 kernel 记录数。
- `专题条目` 指下方分类表中的可见归类条目；同一原始记录若跨专题引用，专题条目数可能高于原始记录数。
- PPL 当前原始记录与专题条目均为 426；Torch 原始记录为 232，当前专题条目合计为 236。

## 概览

| 来源 | 原始记录 | 专题条目 | 文件/类数 | 主要领域 |
|------|----------|----------|-----------|----------|
| `ppl_opt_kernel_func.xlsx` | 426 | 426 | 63 文件 / 62 类算子 | PPL Kernel 库：内存操作、张量变换、NN 算子 |
| `torch_opt_kernel_func.xlsx` | 232 | 236 | 29 类算子 | PyTorch 适配层：CUDA Loops、Layer Norm、Softmax |

## PPL Kernel 库 (426 Kernels, 62 类算子)

### 内存操作 (Memory) — 97 Kernels

| 算子 | 文件 | Kernels | 核心优化 |
|------|------|---------|----------|
| [Concat](../wiki/cuda_ops/operator-concat.md) | `memory/concat.cu` | 20 | float4/uint64 向量化, DivModFast, 线程粗化, Shared Memory |
| [Transpose](../wiki/cuda_ops/operator-transpose.md) | `memory/transpose.cu` | 19 | Shared Memory Tiling, float4, DivModFast, Bank Conflict Free |
| [Slice](../wiki/cuda_ops/operator-slice.md) | `memory/slice.cu` | 10 | float2/float4 向量化, DivModFast, stride 特化 |
| [Gather](../wiki/cuda_ops/operator-gather.md) | `memory/gather.cu` | 7 | DivModFast, Shared Memory + float4 索引 |
| [Pad](../wiki/cuda_ops/operator-pad.md) | `memory/pad.cu` | 6 | Shared Memory Tiling, 宽读写, 双 buffer |
| [Expand](../wiki/cuda_ops/operator-split-expand.md) | `memory/expand.cu` | 6 | DivModFast, Shared Memory, float4 |
| [Split](../wiki/cuda_ops/operator-split-expand.md) | `memory/split.cu` | 3 | Shared Memory + float4, launch_bounds(512) |
| [FusedSplit](../wiki/cuda_ops/operator-split-expand.md) | `memory/fused_split.cu` | 3 | DivModFast + 循环展开 |
| [GatherND](../wiki/cuda_ops/operator-gather.md) | `memory/gather_nd.cu` | 2 | DivModFast + Shared Memory |
| [GatherElements](../wiki/cuda_ops/operator-gather.md) | `memory/gather_elements.cu` | 1 | DivModFast 快速除模 |
| [GatherReshapeAdd](../wiki/cuda_ops/operator-gather.md) | `memory/gather_reshape_add.cu` | 1 | DivModFast |
| [Where](../wiki/cuda_ops/operator-other.md) | `memory/where.cu` | 1 | DivModFast |
| [Reshape](../wiki/cuda_ops/operator-other.md) | `memory/reshape.cu` | 1 | 基础索引优化 |
| [Subpixel](../wiki/cuda_ops/operator-other.md) | `memory/subpixel.cu` | 1 | DivModFast |

### 数据格式转换 (Reformat) — 97 Kernels

| 算子 | 文件 | Kernels | 核心优化 |
|------|------|---------|----------|
| CvtTypeTensor | `reformat/cvt_type_tensor.cu` | 30 | float4/uint64 向量化, 循环展开 |
| CvtFormatType | `reformat/cvt_format_type.cu` | 26 | DivModFast, Shared Memory, float4/uint64 |
| Reformat | `reformat/reformat.cu` | 21 | DivModFast, Shared Memory Tiling, float4 |
| CvtType | `reformat/cvt_type.cu` | 20 | float4/uint64 向量化, DivModFast |

### 算术运算 (Arithmetic) — 45 Kernels

| 算子 | 文件 | Kernels | 核心优化 |
|------|------|---------|----------|
| [Arithmetic](../wiki/cuda_ops/operator-arithmetic.md) | `arithmetic/arithmetic.cu` | 29 | float4 向量化, Scale 预计算, 标量预加载 |
| [FusedArithmetic](../wiki/cuda_ops/operator-arithmetic.md) | `arithmetic/fused_arithmetic.cu` | 9 | DivModFast, Shared Memory, uint64 |
| [Bitwise](../wiki/cuda_ops/operator-arithmetic.md) | `arithmetic/bitwise.cu` | 6 | uint64 向量化 |
| [Einsum](../wiki/cuda_ops/operator-arithmetic.md) | `arithmetic/einsum.cu` | 1 | uint64 向量化 |

### 一元激活 (Unary) — 48 Kernels

| 算子 | 文件 | Kernels | 核心优化 |
|------|------|---------|----------|
| [ReLU/Unary](../wiki/cuda_ops/operator-activations.md) | `unary/unary.cu` | 7 | uint64 (8×int8), float4, int8→float 转换 |
| [Swish](../wiki/cuda_ops/operator-activations.md) | `unary/swish.cu` | 6 | __builtin_expf, __builtin_mxc_rcpf, uint64 |
| [HardSigmoid](../wiki/cuda_ops/operator-activations.md) | `unary/hardsigmoid.cu` | 5 | float4/uint64 向量化, 循环展开 |
| [UnaryZero](../wiki/cuda_ops/operator-activations.md) | `unary/unary_zero.cu` | 4 | float4/uint64, DivModFast |
| [LeakyReLU](../wiki/cuda_ops/operator-activations.md) | `unary/leakyrelu.cu` | 3 | float4 向量化, FP16 版本 |
| [CELU](../wiki/cuda_ops/operator-activations.md) | `unary/celu.cu` | 2 | uint64 (8×int8) |
| [ELU](../wiki/cuda_ops/operator-activations.md) | `unary/elu.cu` | 2 | uint64 (8×int8) |
| [SELU](../wiki/cuda_ops/operator-activations.md) | `unary/selu.cu` | 2 | uint64 (8×int8) |
| [Shrink](../wiki/cuda_ops/operator-activations.md) | `unary/shrink.cu` | 2 | uint64 (8×int8) |
| [ThresholdedReLU](../wiki/cuda_ops/operator-activations.md) | `unary/thresholdedrelu.cu` | 2 | uint64 (8×int8) |
| [Cast](../wiki/cuda_ops/operator-activations.md) | `unary/cast.cu` | 1 | uint64 向量化, 循环展开 |
| [IsInf](../wiki/cuda_ops/operator-activations.md) | `unary/isinf.cu` | 1 | uint64 向量化 |
| [IsNan](../wiki/cuda_ops/operator-activations.md) | `unary/isnan.cu` | 1 | uint64 向量化 |

### NN 算子 — 123 Kernels

| 算子 | 文件 | Kernels | 核心优化 |
|------|------|---------|----------|
| [Resize](../wiki/cuda_ops/operator-resize.md) | `nn/resize.cu` | 39 | DivModFast, Shared Memory Tiling, float4 |
| [Pooling Max](../wiki/cuda_ops/operator-pooling.md) | `nn/pooling_max.cu` | 19 | 消除条件 Load, DivModFast, float4, 模板特化 |
| [Global Avg Pooling](../wiki/cuda_ops/operator-pooling.md) | `nn/global_pooling_ave.cu` | 17 | Warp Shuffle, float4/uint64, Shared Memory |
| [Fused Add LayerNorm](../wiki/cuda_ops/operator-normalization.md) | `nn/fused_add_layernorm.cu` | 15 | Shared Memory + VPT, Block 内规约 |
| [Group Normalization](../wiki/cuda_ops/operator-normalization.md) | `nn/group_normalization.cu` | 10 | Shared Memory, uint64, DivModFast |
| [Pooling Ave](../wiki/cuda_ops/operator-pooling.md) | `nn/pooling_ave.cu` | 7 | DivModFast, Shared Memory, float4/uint64 |
| [Softmax](../wiki/cuda_ops/operator-softmax.md) | `nn/softmax.cu` | 7 | Warp Shuffle, VPT 线程粗化, 三步法 |
| [LayerNorm](../wiki/cuda_ops/operator-normalization.md) | `nn/layernorm.cu` | 5 | Shared Memory + VPT |
| [GELU](../wiki/cuda_ops/operator-activations.md) | `nn/gelu.cu` | 2 | float4 向量化, int8 量化 + FP16 |
| [TriLu](../wiki/cuda_ops/operator-other.md) | `nn/trilu.cu` | 2 | float4/uint64, DivModFast |
| [CumSum](../wiki/cuda_ops/operator-other.md) | `nn/cumsum.cu` | 2 | Shared Memory |
| [BGEMM](../wiki/cuda_ops/operator-other.md) | `nn/maca/bgemm.cu` | 2 | 循环展开 (矩阵转置) |
| [SplitActivation](../wiki/cuda_ops/operator-other.md) | `nn/split_activation.cu` | 4 | DivModFast, 循环展开 |
| [QuickGELU](../wiki/cuda_ops/operator-activations.md) | `nn/quickgelu.cu` | 4 | uint64 向量化 |
| [Random](../wiki/cuda_ops/operator-other.md) | `nn/random.cu` | 3 | 基础标量优化 |
| [Gemm Int8](../wiki/cuda_ops/operator-other.md) | `nn/maca/gemm_int8.cu` | 1 | Shared Memory (int8 矩阵转置) |
| [EyeLike](../wiki/cuda_ops/operator-other.md) | `nn/eyelike.cu` | 1 | 基础标量优化 |
| [OneHot](../wiki/cuda_ops/operator-other.md) | `nn/one_hot.cu` | 1 | uint64 向量化 |
| [TopK](../wiki/cuda_ops/operator-other.md) | `nn/topk.cu` | 1 | Shared Memory + uint64 |
| [RoIAlign](../wiki/cuda_ops/operator-other.md) | `nn/roialign.cu` | 1 | 基础标量优化 |
| [NMS](../wiki/cuda_ops/operator-other.md) | `nn/nms.cu` | 1 | 基础标量优化 |
| [MMCV NMS](../wiki/cuda_ops/operator-other.md) | `nn/mmcv_nms.cu` | 1 | 基础标量优化 |
| [DeformConv](../wiki/cuda_ops/operator-other.md) | `nn/deform_conv.cu` | 1 | 基础标量优化 |

### 规约操作 (Reduce) — 16 Kernels

| 算子 | 文件 | Kernels | 核心优化 |
|------|------|---------|----------|
| [Reduce](../wiki/cuda_ops/operator-reduce.md) | `reduce/reduce.cu` | 14 | Warp Shuffle, Shared Memory, float4/uint64 |
| [ArgMax](../wiki/cuda_ops/operator-reduce.md) | `reduce/argmax.cu` | 2 | 基础标量优化 |

### 卷积 (Conv) — 4 Kernels

| 算子 | 文件 | Kernels | 核心优化 |
|------|------|---------|----------|
| [Conv FP16 (SPK)](../wiki/cuda_ops/operator-other.md) | `maca/conv/2spk/fp16/main_body1688.h` | 2 | Shared Memory + Warp Shuffle |
| [Conv FP16 (IDXN)](../wiki/cuda_ops/operator-other.md) | `maca/conv/idxn/fp16/main_body.h` | 1 | Shared Memory + Warp Shuffle |
| [Conv FP16 (SWZL)](../wiki/cuda_ops/operator-other.md) | `maca/conv/swzl/fp16/main_body1688.h` | 1 | Shared Memory + Warp Shuffle |

## Torch 适配层 (232 原始记录, 236 专题条目, 29 类算子)

### CUDA Loops (元素级操作框架) — 146 Kernels

| 算子 | 文件 | Kernels | 核心优化 |
|------|------|---------|----------|
| [CUDALoopsCopy](../wiki/torch/torch-cudaloops.md) | `CUDALoopsCopy.cuh` | 64 | float4 向量化, Shared Memory, 循环展开, 多维度特化 |
| [CUDALoopsArity2](../wiki/torch/torch-cudaloops.md) | `CUDALoopsArity2.cuh` | 46 | float4 向量化, Shared Memory, broadcast 优化 |
| [CUDALoopsArity1](../wiki/torch/torch-cudaloops.md) | `CUDALoopsArity1.cuh` | 9 | float4 向量化, Shared Memory |
| [CUDALoops_out2_arity4](../wiki/torch/torch-cudaloops.md) | `CUDALoops_out2_arity4.cuh` | 6 | 循环展开 |
| [CUDALoopsArity3](../wiki/torch/torch-cudaloops.md) | `CUDALoopsArity3.cuh` | 5 | 循环展开 |
| [CUDALoops_out2_arity1](../wiki/torch/torch-cudaloops.md) | `CUDALoops_out2_arity1.cuh` | 4 | 循环展开 |
| [CUDALoopsArity5](../wiki/torch/torch-cudaloops.md) | `CUDALoopsArity5.cuh` | 3 | 循环展开 |
| [CUDALoopsHighdim](../wiki/torch/torch-cudaloops.md) | `CUDALoopsHighdim.cuh` | 2 | 基础标量优化 |
| [CUDALoopsMultiout](../wiki/torch/torch-cudaloops.md) | `CUDALoopsMultiout.cuh` | 2 | 循环展开 |
| [CUDALoopsArity0](../wiki/torch/torch-cudaloops.md) | `CUDALoopsArity0.cuh` | 1 | 循环展开 |

### Normalization — 23 Kernels

| 算子 | 文件 | Kernels | 核心优化 |
|------|------|---------|----------|
| [Layer Norm](../wiki/torch/torch-normalization-softmax.md) | `layer_norm_kernel_opt.cuh` | 12 | Shared Memory + 循环展开, Wave1/pass1/discard 多版本 |
| [BatchNorm Backward](../wiki/torch/torch-normalization-softmax.md) | `Normalization_opt.cuh` | 6 | Shared Memory + float4 向量化 |
| [Group Norm](../wiki/torch/torch-normalization-softmax.md) | `group_norm_kernel_opt.cuh` | 5 | Shared Memory + 循环展开 |

### Softmax & Index — 40 Kernels

| 算子 | 文件 | Kernels | 核心优化 |
|------|------|---------|----------|
| [PersistentSoftmax](../wiki/torch/torch-normalization-softmax.md) | `PersistentSoftmax_maca.cuh` | 9 | 循环展开, 多维度特化 |
| [Softmax](../wiki/torch/torch-normalization-softmax.md) | `SoftMax.cu` + `SoftMax.cuh` | 6 | Shared Memory + uint64 向量化 |
| [IndexKernel](../wiki/torch/torch-index-scatter.md) | `IndexKernelMaca.cuh` | 12 | 循环展开 |
| [Indexing Opt](../wiki/torch/torch-index-scatter.md) | `indexing_opt.cuh` | 7 | 循环展开 |
| [ScatterGather](../wiki/torch/torch-index-scatter.md) | `ScatterGatherKernel_maca.cuh` | 4 | Shared Memory + 循环展开 |
| [Indexing Backward](../wiki/torch/torch-index-scatter.md) | `Indexing_maca.cuh` | 2 | 循环展开 |

### 其他 — 27 Kernels

| 算子 | 文件 | Kernels | 核心优化 |
|------|------|---------|----------|
| [Shape (Concat)](../wiki/torch/torch-other.md) | `Shape.cu` | 16 | 循环展开 (自适应 grid) |
| [Reduce](../wiki/torch/torch-other.md) | `reduce_continuous_kernels.cuh` + `reduce_no_struct.cuh` | 3 | Shared Memory + Warp Shuffle + uint64 |
| [UpSample](../wiki/torch/torch-other.md) | `UpSampleBicubic2d_opt.cuh` + `UpSampleTrilinear3d_opt.cuh` | 3 | 循环展开, 向量化访存 |
| [DilatedMaxPool2d](../wiki/torch/torch-other.md) | `DilatedMaxPool2d.cuh` | 2 | 循环展开 |
| [Dropout](../wiki/torch/torch-other.md) | `Droupout.cuh` | 2 | float4 向量化 + 循环展开 |
| [TensorTopK](../wiki/torch/torch-other.md) | `TensorTopK.cuh` | 1 | Shared Memory |

## 原始文件位置

- `raw/ppl_opt_kernel_func.xlsx` — 426 个 PPL Kernel 原始记录，含完整代码和功能描述
- `raw/torch_opt_kernel_func.xlsx` — 232 个 Torch 适配 Kernel 原始记录，含完整代码和功能描述

每个记录包含 4 列：`kernel_name` | `file_path` | `kernel_func` | `functionality`

## 相关页面

- [算子优化实战指南](../wiki/cuda_ops/operator-optimization.md) — 全部算子的优化前后对比与使用条件
- [Kernel 优化技巧](../wiki/cuda_ops/kernel-optimization.md) — 优化 Checklist & 最佳实践
- [GEMM 优化技术](../wiki/gemm/gemm-optimization.md) — MMA 指令、内存优化、Split-K
