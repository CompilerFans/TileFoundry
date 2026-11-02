# Concat（张量拼接）优化

<!-- tl;dr: 20 Concat kernels — thread_capacity variants (opt_1/8/16 = {1,8,16}/sizeof(T) bytes/thread), float4/uint64 vectorized load/store, DivModFast for coordinate calculation (~5 vs ~20 instructions), NHWC int8 dedicated path with no-padding, Shared Memory multi-input padding fallback, Host-side alignment check selects optimal variant -->

从 20 个优化 Kernel 中提炼的 Concat 优化经验。

---

## 优化概述

将多个输入张量沿指定轴拼接为输出张量。

**优化技术**: 向量化访存 (float4/uint64)、DivModFast、线程粗化 (thread_capacity)、Shared Memory Tiling

---

## 优化前（Naive）

```cpp
// 每个线程处理 1 个元素，直接全局内存读写
__global__ void concat_naive(int64_t n, const T* inputs, T* output,
                             int64_t axis_offset, int64_t concat_size) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    // 每次读写 1 个 T，大量 ldg/stg 指令
    output[/* 复杂索引计算 */] = inputs[idx];
}
```

## 优化后（opt_16，最佳路径）

```cpp
__global__ void ppl_cukernel_concat_opt_16(
    int64_t num_elems, const T* inputs, int64_t concat_size,
    int64_t top_axis_width, DivModFast num_elems_inner_fast,
    int axis_offset, T* output)
{
    const uint64_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t thread_capacity = 16 / sizeof(T); // 每线程处理 16 bytes
    const uint64_t gstart = gid * thread_capacity;
    T tmp[16];
    if (gstart < num_elems) {
        int outer_idx, inner_idx;
        // DivModFast 替代除法和取模：~5条指令 vs ~20条
        num_elems_inner_fast.divmod(gstart, outer_idx, inner_idx);
        int64_t top_idx = inner_idx + (outer_idx * top_axis_width + axis_offset) * concat_size;
        T* i_addr = (T*)(inputs + gstart);
        T* o_addr = (T*)(output + top_idx);
        #pragma unroll
        for (size_t i = 0; i < thread_capacity; i++)
            tmp[i] = i_addr[i];
        #pragma unroll
        for (size_t i = 0; i < thread_capacity; i++)
            o_addr[i] = tmp[i];
    }
}
```

---

## 使用条件

| 变体 | `sizeof(T)` | 对齐要求 | top_idx 对齐 | 适用场景 |
|------|-------------|----------|-------------|----------|
| `opt_1` | 任意 | 无 | 不要求 | 通用 fallback |
| `opt_8` | ≤ 8 | 8 字节对齐 | 4X 对齐 | 大部分情况 |
| `opt_16` | ≤ 16 | 16 字节对齐 | 4X 对齐 | **最佳路径** |
| `nhwc16_nopadding_*_int8_opt` | int8 | NHWC 16ch 对齐 | 无 padding | int8 量化推理 |
| `sm_multi_input_padding_opt` | 任意 | 不对齐 | 多输入+padding | Shared Memory 中转 |

> 调用前需在 Host 端判断对齐条件，选择对应 `opt` 版本，否则可能负优化。

---

## 变体详解

### opt_1 / opt_8 / opt_16 系列

通过 `thread_capacity = {1, 8, 16} / sizeof(T)` 控制每线程处理字节数：
- `sizeof(T) = 1` (int8): opt_16 每线程处理 16 元素
- `sizeof(T) = 2` (half): opt_16 每线程处理 8 元素
- `sizeof(T) = 4` (float): opt_16 每线程处理 4 元素

### NHWC int8 专用

```cpp
__global__ void ppl_cukernel_concat_nhwc16_nopadding_four_input_int8_opt(
    // NHWC 格式, 16 channel 对齐, 4 输入, 无 padding
    // 直接 uint64 向量化读写，跳过 Shared Memory
);
```

### Shared Memory 多输入 Padding

当数据不对齐或存在 padding 时，使用 Shared Memory 中转处理索引计算和 padding 填充。

---

## 相关页面

- [Transpose 优化](operator-transpose.md)
- [Pad 优化](operator-pad.md)
- [Slice 优化](operator-slice.md)
- [Kernel 优化技巧](kernel-optimization.md)
