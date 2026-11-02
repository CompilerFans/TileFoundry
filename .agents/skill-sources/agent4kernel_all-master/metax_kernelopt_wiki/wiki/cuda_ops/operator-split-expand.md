# Split / FusedSplit / Expand 优化

<!-- tl;dr: 12 Split/FusedSplit/Expand kernels — Split: Shared Memory intermediate buffer + float4 + launch_bounds(512), FusedSplit: Split+Sigmoid+Mul 3-op fusion avoids intermediate writes, Expand: Shared Memory caches one inner_dim then broadcasts to expand_size outputs, DivModFast for split coordinate calculation, opt_1/8/16 variants by sizeof(T) -->

从 12 个优化 Kernel 中提炼的 Split 系列优化经验。

---

## Split（张量分割）— 3 Kernels

### 功能

沿指定轴将张量分割并重排到输出数组。

**优化技术**: DivModFast、Shared Memory、float4 向量化

### 优化后

```cpp
__global__ void __launch_bounds__(512)
ppl_cukernel_split_nhwc_two_inputs_opt(
    const T* input, T* output0, T* output1,
    int num_elems, int split_axis_size,
    DivModFast inner_fast, ...)
{
    // Shared Memory 中转: 先合并读入 SM
    __shared__ T sm_buffer[512 * VPT];
    // float4 向量化写入两个输出
    // DivModFast 计算分割坐标
}
```

### 使用条件

| 变体 | 条件 | 说明 |
|------|------|------|
| `split_nhwc_two_inputs_opt` | NHWC 格式双输出 | Shared Memory + float4, launch_bounds(512) |
| `split_ndarray_opt` | NDARRAY 格式 | Shared Memory + DivModFast |

---

## FusedSplit（融合分割+激活）— 3 Kernels

### 功能

对数据分段 → Sigmoid 激活 → 两部分逐元素相乘。

### 优化后

```cpp
// 对齐版本
__global__ void fused_split_sigmod_mul_opt(
    const void* input, void* out,
    int num_elems, int inner_dims, int pad_inner_dims,
    int axis_width, int pad_axis_width, ...);

// 未对齐版本
__global__ void fused_split_sigmod_mul_opt_unalign(
    const void* input, void* out, ...);
```

### 使用条件

| 变体 | 条件 |
|------|------|
| `fused_split_sigmod_mul_opt` | 数据对齐, 可用 opt_1/8/16 向量化 |
| `fused_split_sigmod_mul_opt_unalign` | 数据未对齐, 逐元素处理 |

---

## Expand（维度扩展）— 6 Kernels

### 功能

将输入数据最后一维扩展复制到输出。

**优化技术**: DivModFast、Shared Memory、float4 向量化、循环展开

### 优化后

```cpp
__global__ void ppl_cukernel_expand_opt_large(
    const T* input, T* output, int64_t num_elems,
    int64_t inner_dim, int64_t expand_size,
    DivModFast inner_fast, ...)
{
    // Shared Memory 缓存一个 inner_dim 的数据
    __shared__ T sm_cache[MAX_INNER_DIM];
    // Block 内广播复制到 expand_size 个输出位置
    // opt_1/8/16 根据 sizeof(T) 选择
}

__global__ void ppl_cukernel_expand_last_dim_optN(
    // N = thread_capacity, 控制每线程处理元素数
    ...);
```

### 使用条件

| 变体 | 条件 |
|------|------|
| `expand_opt_large` | 大数据量, Shared Memory 缓存 |
| `expand_last_dim_optN` | 最后一维扩展, N 由 sizeof(T) 决定 |

---

## 通用优化模式

1. **Shared Memory 中转**: Split 需要重组数据布局, SM 作为中间缓冲
2. **launch_bounds**: Split 使用 `__launch_bounds__(512)` 控制寄存器用量提升 Occupancy
3. **融合操作**: FusedSplit 将 Split + Sigmoid + Mul 三步融合, 避免中间结果写回
4. **广播复制**: Expand 在 SM 中缓存一份数据, Block 内线程共享读取

---

## 相关页面

- [Concat 优化](operator-concat.md)
- [Gather 优化](operator-gather.md)
