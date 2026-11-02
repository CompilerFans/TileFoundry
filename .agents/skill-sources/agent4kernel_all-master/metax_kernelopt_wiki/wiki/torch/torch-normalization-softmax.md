# Torch 归一化与 Softmax 优化

<!-- tl;dr: 38 Torch normalization+softmax kernels — LayerNorm multi-version strategy (wave1 for N<1024 single-CTA, discard skips mean/rstd store, pass1 for 2-pass algorithm, fp_256 for N≤256), GroupNorm row-wise moments with block40960/512 variants, BatchNorm Backward channels_last + Half precision with float accumulation, Persistent Softmax dim-specialized (32/49/64/128) with per-warp per-instance computation, uint64 vectorized spatial softmax -->

从 23 个 Torch 归一化 + 15 个 Torch Softmax 优化 Kernel 中提炼的经验。

---

## LayerNorm — 12 Kernels

### 功能

向量化层归一化 (Forward + Backward)。

**优化技术**: Shared Memory + 循环展开 + 多版本战略

### 多版本选择

```cpp
// Host 端选择逻辑
if (N <= 256)
    kernel = vectorized_layer_norm_kernel_opt_fp_256;
else if (不需要 mean/rstd)
    kernel = vectorized_layer_norm_kernel_opt_discard;
else if (N < 1024)
    kernel = vectorized_layer_norm_kernel_opt_wave1;
else
    kernel = vectorized_layer_norm_kernel_opt;
```

| Kernel | 条件 | 说明 |
|--------|------|------|
| `vectorized_layer_norm_kernel_opt` | N ≥ 1024 | 多 Wave 完成, 通用最优 |
| `vectorized_layer_norm_kernel_opt_wave1` | N < 1024 | 单 Wave, 无 Grid 同步开销 |
| `vectorized_layer_norm_kernel_opt_pass1` | 2-pass 算法 | 第一遍计算 mean/variance |
| `vectorized_layer_norm_kernel_opt_discard` | 不需要 mean/rstd | 省略统计量输出 |
| `vectorized_layer_norm_grad_input_kernel` | 反向传播 | 计算 dX |
| `vectorized_layer_norm_grad_input_kernel_fp_256` | N ≤ 256, 反向 | 小 N 专用反向 |

### Wave1 优化的意义

当 `N < 1024` 时，一个 CTA (Cooperative Thread Array) 就能覆盖所有元素。使用 `wave1` 版本：
- 无需多 Block 间同步
- 免去 Global Memory 写中间结果
- 寄存器内完成所有归约

---

## GroupNorm — 5 Kernels

### 功能

融合分组归一化 (Forward + Backward)。

**优化技术**: Shared Memory + 循环展开

### 变体

| 变体 | 说明 |
|------|------|
| `block40960VectorizedRowwiseMomentsCUDAKernel` | 大 block (40960), 行级统计量 |
| `block512VectorizedRowwiseMomentsCUDAKernel` | 小 block (512) |
| `group_norm_backward_*` | 反向传播 |

---

## BatchNorm Backward — 6 Kernels

### 功能

BatchNorm 反向传播梯度计算 (channels_last 内存格式)。

**优化技术**: Shared Memory + float4 向量化 + 循环展开

### 关键优化

```cpp
__global__ void batch_norm_backward_kernel_opt0(
    const scalar_t* input, const scalar_t* grad_output,
    scalar_t* grad_input, scalar_t* grad_weight,
    scalar_t* grad_bias, ...);

__global__ void batch_norm_backward_reduce_channels_last_kernel_opt<
    ELEMENTS_PER_ITER, at::Half, float, float>(
    // channels_last 格式 + Half 精度特化
    // 使用 float 累加避免精度损失
    ...);
```

---

## Softmax Forward / Backward — 15 Kernels

### Persistent Softmax (9 Kernels)

**功能**: 使用 persistent thread block 策略实现高效 Softmax。

**优化技术**: 循环展开 + 多维度特化 (dim=32/49/64/128)

```cpp
__global__ void softmax_warp_forward_dim_32_float32(
    output_t *dst, input_t *src, int batch_size, int stride);

__global__ void softmax_warp_forward_dim_49_half_bhalf(
    output_t *dst, input_t *src, int batch_size, int stride);

__global__ void softmax_warp_forward_double(
    output_t *dst, const input_t *src, int batch_size,
    int stride, int element_count, const bool *mask = nullptr);
```

每个维度有专门的负载分配策略，使得每个 Warp (64 threads) 能够高效处理该维度的 Softmax。

### SoftMax.cu / SoftMax.cuh (6 Kernels)

**功能**: 空间 Softmax 前向+反向。

**优化技术**: Shared Memory + uint64 向量化

| 变体 | 功能 |
|------|------|
| `cunn_SpatialSoftMaxForward` | 空间 Softmax 前向 |
| `cunn_SpatialSoftMaxBackward` | 空间 Softmax 反向 |
| `host_softmax_backward` | Host 端辅助函数 |

---

## 相关页面

- [Normalization 优化](../cuda_ops/operator-normalization.md) — PPL 版本的 LayerNorm/GroupNorm
- [Softmax 优化](../cuda_ops/operator-softmax.md) — PPL 版本 Softmax
- [Torch CUDA Loops](torch-cudaloops.md)
