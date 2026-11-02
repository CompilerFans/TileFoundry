# Normalization（归一化）优化

<!-- tl;dr: 30 PPL + 23 Torch normalization kernels — LayerNorm VPT (Vector Per Thread) loop unrolling with Block-level reduction, FusedAddLayerNorm avoids intermediate global memory write by fusing Add+LayerNorm, GroupNorm/InstanceNorm with activation fusion (ReLU/Swish), Torch multi-version strategy (wave1 for N<1024, discard for no-mean/rstd, pass1 for 2-pass), BatchNorm Backward with float4, common pattern: VPT+BlockReduce -->

从 30 个 PPL + 23 个 Torch 优化 Kernel 中提炼的归一化优化经验，覆盖 LayerNorm、GroupNorm、InstanceNorm、FusedAddLayerNorm、BatchNorm。

---

## LayerNorm — 5 Kernels (PPL)

### 功能

层归一化 Forward: `y = (x - mean) / std * gamma + beta`。

**优化技术**: Shared Memory + VPT (Vector Per Thread) 循环展开

### 优化后（FP16）

```cpp
__global__ void LayernormForward_fp16_Mutiples_VPT(
    const half* input, const half* weight,
    const half* bias, const float eps,
    const int32_t normalize_shape, half* output)
{
    const int32_t idx = normalize_shape * blockIdx.x + threadIdx.x * VPT;
    half inputLocal[VPT];

    copy<sizeof(half) * VPT>(&input[idx], inputLocal);

    // 一次计算 VPT 个元素的 mean 和 variance
    float2 loc = make_float2(0.f, 0.f);
    float r_normalize_shape = 1.f / (float)(normalize_shape);

    #pragma unroll
    for (int32_t it = 0; it < VPT; it++) {
        float v = __half2float(inputLocal[it]);
        loc.x += v;       // sum(x)
        loc.y += v * v;   // sum(x²)
    }

    // Block 内规约 mean/variance
    BlockDoubleReduceSum<float>(loc.x, loc.y);

    float mu = loc.x * r_normalize_shape;
    float rsigma = rsqrt(loc.y * r_normalize_shape - mu * mu + eps);

    // 应用 gamma/beta + 写入
    #pragma unroll
    for (int it = 0; it < VPT; it++) {
        output[idx + it] = (inputLocal[it] - mu) * rsigma * weight[...] + bias[...];
    }
}
```

### 使用条件

| 变体 | 条件 |
|------|------|
| `LayernormForward_fp16_Mutiples_VPT` | FP16 数据, VPT 向量化 |
| `LayernormForward_int8` | int8 量化推理 |

---

## Fused Add LayerNorm — 15 Kernels

### 功能

融合 Add + LayerNorm, 双输出 (normalized + residual)。

**优化技术**: Shared Memory + VPT 循环展开 + Block 内双规约

```cpp
__global__ void ppl_cukernel_fused_add_layernorm_fp16_double_output_multiple_VPT(
    const half* input_0, const half* input_1,
    const half* weight, const half* bias,
    const float eps, const int32_t normalize_shape,
    half* output, half* residual)
{
    // 1. Add: sum = input_0 + input_1
    // 2. 计算 mean/variance (Block Reduce)
    // 3. Normalize + gamma/beta → output
    // 4. residual = sum (双输出)
}
```

### 使用条件

| 变体 | 条件 |
|------|------|
| `double_output_multiple_VPT` | FP16, 需要 residual 输出 |
| `double_output_broadcast_multiple_VPT` | FP16, 带 broadcast |
| `*_fp16` 系列 | 多种 VPT/Broadcast 组合 |

**关键优化**: Add 和 LayerNorm 融合避免了 `input_0 + input_1` 中间结果写回全局内存, 直接在寄存器中完成。

---

## GroupNorm / InstanceNorm — 10 Kernels (PPL)

### 功能

组归一化和实例归一化，支持融合激活 (ReLU/Swish)。

**优化技术**: Shared Memory、uint64 向量化、DivModFast

| 变体 | 条件 |
|------|------|
| `instancenorm_fusion` | 通用 InstanceNorm + ReLU/Swish 融合 |
| `instancenorm_cache_fusion_nhwc16_opt_align` | NHWC 16 channel 对齐 |

### 融合激活

```cpp
// InstanceNorm + ReLU/Swish 融合:
// 1. 计算 mean/variance
// 2. normalize
// 3. 直接应用激活函数 (寄存器内完成, 不需要额外写回)
```

---

## Torch LayerNorm — 12 Kernels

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
| `vectorized_layer_norm_kernel_opt` | N ≥ 1024 | 通用优化, 多 Wave |
| `vectorized_layer_norm_kernel_opt_wave1` | N < 1024 | 单 Wave 完成, 减少同步开销 |
| `vectorized_layer_norm_kernel_opt_pass1` | 2-pass 算法 | 第一遍计算 mean/variance |
| `vectorized_layer_norm_kernel_opt_discard` | 不需要 mean/rstd | 省略统计量的存储 |
| `vectorized_layer_norm_grad_input_kernel` | 反向传播 | 计算 dX |
| `vectorized_layer_norm_grad_input_kernel_fp_256` | N ≤ 256, 反向 | 小 N 专用 |

---

## BatchNorm Backward (Torch) — 6 Kernels

### 功能

BatchNorm 反向传播梯度计算。

**优化技术**: Shared Memory + float4 向量化 + 循环展开

---

## 归一化优化共性模式

1. **VPT 循环展开**: 每线程处理 VPT 个元素，减少线程数提升 Occupancy
2. **Block 内规约**: mean/variance 通过 Shared Memory 在 Block 内完成，无需全局同步
3. **融合操作**: Add+LayerNorm, InstanceNorm+ReLU 合并为单 Kernel
4. **Discard 优化**: 不需要中间统计量时跳过存储
5. **小 N 特化**: 单 Wave 完成避免多 Block 同步开销

---

## 相关页面

- [Reduce 优化](operator-reduce.md)
- [Softmax 优化](operator-softmax.md)
- [Torch 归一化与 Softmax](../torch/torch-normalization-softmax.md)
