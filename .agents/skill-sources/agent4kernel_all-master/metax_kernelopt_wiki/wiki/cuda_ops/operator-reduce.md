# Reduce（规约）优化

<!-- tl;dr: 14 PPL + 3 Torch Reduce kernels — optimization path: Global Memory→Shared Memory→No Divergence→No Bank Conflict→Thread Coarsening→Warp Shuffle, C500 WarpSize=64 (use __shfl_down_sync with 0xFFFFFFFFFFFFFFFF mask), 2 elements/thread vectorized load, multi-dimension NHWC specialization, ArgMax (first/last selection), Torch continuous reduce with Block y-reduce grouping, C500 shuffle latency is high — prefer builtin __warp_reduce_sum() -->

从 14 个 PPL + 3 个 Torch 优化 Kernel 中提炼的 Reduce 优化经验。

---

## 优化概述

沿指定维度对张量进行求和/求平均/求最大/求最小等规约操作。

**优化技术**: Shared Memory、Warp Shuffle、向量化访存、线程粗化、Bank Conflict Free

---

## 优化演进

```
Global Memory → Shared Memory → No Divergence → No Bank Conflict
→ Thread Coarsening → Warp Shuffle
```

---

## 优化前（Global Memory + Divergence）

```cpp
__global__ void reduce_naive(float *x, float *z) {
    int tid = threadIdx.x, bid = blockIdx.x;
    int idx = bid * blockDim.x + tid;
    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid % (2*s) == 0)  // Divergence: 同一 Warp 内两个分支!
            x[idx] = x[idx] + x[idx + s];
        __syncthreads();
    }
}
```

**问题**:
- 直接操作 Global Memory (延迟高)
- `tid % (2*s) == 0` 导致 Warp Divergence
- 多次 `__syncthreads()` 同步开销

---

## 优化后（Shared Memory + Warp Shuffle）

```cpp
__global__ void ppl_cukernel_reduce_m3_nhwc(
    const T* input, T* output,
    int channels, int pad_channels,
    int HW, int i_stride, int o_stride,
    ReduceParam param)
{
    int c = (blockIdx.y * blockDim.y + threadIdx.y);
    int bc = (blockIdx.z * pad_channels + c);
    if (c >= pad_channels) return;
    if (c >= channels) {
        output[blockIdx.z * o_stride + c] = (T)0;
        return;
    }

    float res = 0.f;
    // 向量化加载: 每线程处理 2 元素
    for (int i = 0; i < HW; i += 64) {
        bool pred0 = i + threadIdx.x * 2 + 0 < HW;
        bool pred1 = i + threadIdx.x * 2 + 1 < HW;
        T ival0 = pred0 ? input[bc * i_stride + 2*threadIdx.x + i + 0] : T(0);
        T ival1 = pred1 ? input[bc * i_stride + 2*threadIdx.x + i + 1] : T(0);
        float val = (float)ival0 + (float)ival1;
        res += val;
    }

    // Warp Shuffle 归约 (C500 WarpSize=64)
    for (int offset = 16; offset > 0; offset /= 2) {
#if __CUDACC_VER_MAJOR__ >= 9
        float val = __shfl_down_sync(0xffffffff, res, offset);
#else
        float val = __shfl_down(res, offset);
#endif
        res += val;
    }
    // 仅 thread 0 写入最终结果
    if (threadIdx.x == 0) output[blockIdx.z * o_stride + c] = res;
}
```

---

## 使用条件

| 条件 | 策略 | 说明 |
|------|------|------|
| 数据量大 (≥32M) | `ELEMENT_PER_THREAD = 16` | 线程粗化减少线程数 |
| C500 Warp=64 | `__shfl_down_sync(0xffffffffffffffff, ...)` | 注意 Nvidia 是 32 |
| C500 shuffle 延迟大 | 推荐使用内置 `__warp_reduce_sum()` | 硬件优化 |
| 多维 Reduce | `reduce_m3_nhwc` | NHWC 格式 + grid 多维展开 |

---

## PPL 变体

| 变体 | 功能 | 优化 |
|------|------|------|
| `reduce_m3_nhwc` | NHWC 格式 3D 归约 | Warp Shuffle + 2 元素/线程 |
| `reduceSum_nhwc` | NHWC 求和 | 向量化 + Warp Shuffle |
| `reduce_m3_nhwc_int8` | int8 量化 Reduce | 量化+反量化融合 |

---

## Torch Reduce — 3 Kernels

| Kernel | 功能 | 优化 |
|--------|------|------|
| `InputPerOutputContinuousReduceKernelMultiReducDims` | 多维连续 Reduce | 向量化 + Block y-reduce 分组 |
| `InputPerOutputContinuousReduceKernelTranspose` | 转置后 Reduce | Shared Memory 中转 |
| `reduce_kernel_maca` | 通用 Reduce (无 struct) | uint64 向量化 + Shared Memory |

### Torch 连续 Reduce

```cpp
__global__ void InputPerOutputContinuousReduceKernelMultiReducDims(
    const scalar_t* input_data, ops_t ops, arg_t ident,
    int input_size, int output_size, int fastest_stride_len,
    int noutputs, const bool should_block_y_reduce, ...)
{
    using vec_t = aligned_vector<scalar_t, input_vec_size>;
    const size_t row_idx = should_block_y_reduce ? blockIdx.x
                         : (blockIdx.x * blockDim.y + threadIdx.y);
    if (row_idx >= output_size) return;

    arg_t thread_val = ident;
    // 向量化读取 → 循环累加 → Block 规约 → 写入
}
```

### 使用条件

| 变体 | 条件 |
|------|------|
| `MultiReducDims` | 连续维度 Reduce, 数据对齐 |
| `Transpose` | 需要先转置再 Reduce |
| `reduce_kernel_maca` | 通用 fallback |

---

## ArgMax — 2 Kernels

### 功能

沿指定维度找最大值索引，支持 first/last 选择策略。

```cpp
__global__ void ppl_argmax_select_first(...);  // 多个最大值选第一个
__global__ void ppl_argmax_select_last(...);   // 多个最大值选最后一个
```

---

## 相关页面

- [Pooling 优化](operator-pooling.md) — Global Avg Pooling 也用了 Warp Shuffle
- [Softmax 优化](operator-softmax.md) — Softmax 归约同样使用 Warp Shuffle
- [Kernel 优化技巧](kernel-optimization.md)
