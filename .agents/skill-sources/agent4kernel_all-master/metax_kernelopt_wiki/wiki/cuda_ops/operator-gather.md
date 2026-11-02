# Gather / GatherElements / GatherND / GatherReshapeAdd 优化

<!-- tl;dr: 11 Gather kernels — Shared Memory loads indices+input in bulk then gathers, float4 vectorized indexing, DivModFast for coordinate transforms, GatherReshapeAdd fuses 3 ops into 1 kernel, NHWC int8 (16ch/8ch aligned) + unaligned byte-copy fallback, offset pre-computation pattern (GatherND) -->

从 11 个优化 Kernel 中提炼的 Gather 系列优化经验。

---

## Gather（数据收集）— 7 Kernels

### 功能

根据索引张量从输入中收集数据，填充到输出张量。支持 NHWC int8 格式和未对齐数据。

**优化技术**: DivModFast、Shared Memory、float4 向量化、循环展开

### 优化后（Shared Memory + float4）

```cpp
__global__ void ppl_cukernel_gather_nhwc16_sm_opt(
    const T1* input, const T2* indices, T3* output,
    int input_num_elems, int input_axis_elem_exclude_padding,
    int input_axis_size_include_padding, int indices_elems,
    int output_axis_elem_include_padding, int elems_per_block,
    DivModFast input_axis_size_include_padding_fast,
    DivModFast channels_per_block_fast)
{
    __shared__ float4 sm_input[256];
    __shared__ int sm_indices[1024];

    // 1. 合并加载 input → Shared Memory
    if (index < input_num_elems)
        sm_input[threadIdx.x] = input[index];

    // 2. 合并加载 indices → Shared Memory (4 indices/thread)
    #pragma unroll 4
    for (int i = 0; i < 4; i++) {
        int index_offset = (threadIdx.x << 2) + i;
        if (index_offset < indices_elems)
            sm_indices[index_offset] = (int)indices[index_offset];
    }
    __syncthreads();

    // 3. 根据索引从 Shared Memory 收集数据
    // 使用 DivModFast 快速计算输出位置
}
```

### 未对齐拷贝

```cpp
__global__ void kernel_copy_unalign(
    uint8_t *out, const T *indices_val, const uint8_t *input,
    int64_t num_elems, int64_t inner_size, ...);
```

### 使用条件

| 变体 | 条件 |
|------|------|
| `gather_nhwc16_sm_opt` | NHWC int8, 16 channel 对齐 |
| `gather_nhwc8_sm_opt` | NHWC int8, 8 channel 对齐 |
| `kernel_copy_unalign` | 未对齐数据, 逐字节拷贝 |

---

## GatherElements — 1 Kernel

### 功能

类似 `torch.gather`，根据索引从输入收集元素到输出指定位置。

**优化技术**: DivModFast 快速除模

```cpp
__global__ void ppl_cukernel_gather_elements(
    const T* input, const int64_t* indices, T* output,
    int64_t num_elems, DivModFast inner_fast, ...);
```

---

## GatherND — 2 Kernels

### 功能

多维索引收集：根据 N 维索引从输入收集数据。

**优化技术**: DivModFast + Shared Memory

```cpp
// offset 预计算: 先用 index 计算 piece_offsets
__global__ void ppl_cukernel_gather_nd_offset_opt(...);

// 实际 gather: 根据预计算的 offset 收集数据
__global__ void ppl_cukernel_gather_nd_opt(...);
```

---

## GatherReshapeAdd — 1 Kernel

### 功能

Gather + Reshape + Add 三合一融合操作。

**优化技术**: DivModFast + 快速除模

```cpp
__global__ void ppl_cukernel_GatherAdd_opt(...);
```

---

## 通用优化模式

1. **索引预加载**: 将 indices 从 Global Memory 批量加载到 Shared Memory，Block 内复用
2. **DivModFast**: 输入/输出坐标转换使用快速除模
3. **向量化**: 数据对齐时使用 float4 一次加载 4 元素
4. **融合**: GatherReshapeAdd 将三步融合为一步, 减少内存往返

---

## 相关页面

- [Slice 优化](operator-slice.md)
- [Concat 优化](operator-concat.md)
- [Torch 索引与 Scatter/Gather](../torch/torch-index-scatter.md)
