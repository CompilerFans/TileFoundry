# Softmax 优化

<!-- tl;dr: 7 PPL + 15 Torch Softmax kernels — 3-step method (max reduction→exp(x-max)+sum reduction→normalize), VPT thread coarsening, Warp Shuffle for in-warp max/sum reduction, uneven load distribution for non-divisible dimensions (e.g., 49 elements = 17 threads×2 + 15 threads×1), Torch Persistent Softmax with dim specialization (32/49/64/128), warp-level per-instance Softmax, C500 WarpSize=64 determines thread allocation math -->

从 7 个 PPL + 15 个 Torch 优化 Kernel 中提炼的 Softmax 优化经验。

---

## PPL Softmax — 7 Kernels

### 功能

Softmax / LogSoftmax 前向计算。

**优化技术**: Shared Memory + Warp Shuffle + VPT 线程粗化 + 三步法

### 优化后（三步法 + VPT）

```cpp
__global__ void SoftmaxThreadImpl_opt(
    const float2* input, float2* output,
    unsigned int outer_stride, unsigned int num_per_batch)
{
    unsigned int tid = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned int outer_line = tid % outer_stride;
    unsigned int outer_batch = tid / outer_stride;
    unsigned int start_index = outer_batch * num_per_batch + outer_line;
    compute_t val[VPT * reduce_size];
    compute_t max_val_t[VPT];
    compute_t sum_val_t[VPT];

    // 第一步: 找 max (Vectorized per thread)
    #pragma unroll VPT
    for (int j = 0; j < VPT; ++j) {
        max_val_t[j] = get_min<compute_t>();
    }
    for (int i = 0; i < reduce_size; ++i) {
        unsigned int index = start_index + i * outer_stride;
        for (int j = 0; j < VPT; ++j) {
            copy_convert<VPT, T, compute_t>(&input[index], &val[i * VPT]);
            max_val_t[j] = max(max_val_t[j], val[i * VPT + j]);
        }
    }

    // 第二步: exp(x - max) + sum
    for (int i = 0; i < reduce_size; ++i) {
        for (int j = 0; j < VPT; ++j) {
            val[i * VPT + j] = ppl_scalar_exp<compute_t>(
                val[i * VPT + j] - max_val_t[j]);
            sum_val_t[j] += val[i * VPT + j];
        }
    }

    // 第三步: 归一化写入
    for (int i = 0; i < reduce_size; ++i) {
        unsigned int index = start_index + i * outer_stride;
        T output_t[VPT];
        for (int j = 0; j < VPT; ++j) {
            output_t[j] = val[i * VPT + j] / sum_val_t[j];
        }
        // float2 向量化写入
    }
}
```

### 使用条件

| 变体 | 条件 |
|------|------|
| `SoftmaxThreadImpl_opt` | float2 对齐, VPT 线程粗化 |
| `SoftmaxThreadImpl` | 通用类型, 标量版本 |

---

## Torch Softmax — 15 Kernels

### Warp Softmax 系列

每个 Warp 独立计算一个 Softmax 实例，通过精心分配每个线程的负载来处理不同维度大小。

```cpp
__global__ void softmax_warp_forward_dim_49_half_bhalf(
    output_t *dst, input_t *src, int batch_size, int stride)
{
    constexpr int WARP_SIZE = 64;
    constexpr int WARP_ITERATIONS = 2;
    constexpr int WARP_BATCH = 2;

    // x + y = 32 && x * 2 + y * 1 = 49
    // x = 17, y = 15
    // threads [0, 16]: load 2 elements each
    // threads [17, 31]: load 1 element each
    // threads [32, 46]: load 1 element each
    // threads [47, 63]: load 2 elements each
    int local_idx = threadIdx.x;
    if (local_idx <= 16)
        idx_offset = first_batch * stride + local_idx * 2;
    else if (local_idx <= 31)
        idx_offset = first_batch * stride + 17*2 + (local_idx - 17) * 1;
    // ... 不均匀分配保证 49 元素正好被 64 线程处理
}
```

### 维度特化

| Kernel | 维度 | 精度 |
|--------|------|------|
| `softmax_warp_forward_dim_32_float32` | dim=32 | float32 |
| `softmax_warp_forward_dim_49_half_bhalf` | dim=49 | half / bfloat16 |
| `softmax_warp_forward_dim_64_half` | dim=64 | half |
| `softmax_warp_forward_dim_128_float32` | dim=128 | float32 |
| `softmax_warp_forward_double` | 任意维度 | double |

### Persistent Softmax 系列

使用 persistent thread block 策略，多个 block 协作处理大 batch。

### 反向传播

| Kernel | 功能 |
|--------|------|
| `cunn_SpatialSoftMaxBackward` | 空间 Softmax 反向 |
| `softmax_backward_*` | 通用 Softmax 反向 |

---

## Softmax 优化共性模式

1. **三步法**: max reduction → exp(x-max) + sum reduction → normalize
2. **VPT 线程粗化**: 每线程处理 VPT 个元素，减少线程数
3. **Warp Shuffle 归约**: max 和 sum 在 Warp 内完成，避免 Shared Memory
4. **不均匀负载分配**: 当 dim 不能整除 WARP_SIZE 时，不同线程分配不同元素数 (如 49 = 17×2 + 15×1)
5. **Persistent Block**: 大 batch 时多个 block 持续循环处理

---

## 相关页面

- [Reduce 优化](operator-reduce.md) — 归约优化，与 Softmax 三步法的 max/sum 归约共享 Warp Shuffle 技术
- [Normalization 优化](operator-normalization.md)
- [Torch 归一化与 Softmax](../torch/torch-normalization-softmax.md)
