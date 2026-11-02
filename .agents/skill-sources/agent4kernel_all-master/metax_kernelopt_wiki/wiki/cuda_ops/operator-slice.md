# Slice（张量切片）优化

<!-- tl;dr: 10 Slice kernels — float2/float4 vectorized read/write (2-4 elements per access), 3D Grid (blockIdx.z = batch) eliminates batch loop overhead, stride specialization (stride=2 uses simplified index: src_wdt = dst_wdt*2 + start_w), opt_1/8/16 variants chosen by sizeof(T) and alignment -->

从 10 个优化 Kernel 中提炼的 Slice 优化经验。

---

## 优化概述

从输入张量中提取指定区域 (ROI, Region of Interest) 数据，支持 stride 下采样。

**优化技术**: float2/float4 向量化、DivModFast、循环展开、3D Grid 并行

---

## 优化前（Naive）

```cpp
__global__ void slice_naive(const T* input, int src_h, int src_w,
    T* output, int dst_h, int dst_w, int start_h, int start_w) {
    int dst_hgt = blockIdx.y * blockDim.y + threadIdx.y;
    int dst_wdt = blockIdx.x * blockDim.x + threadIdx.x;
    if (dst_hgt >= dst_h || dst_wdt >= dst_w) return;
    int src_hgt = dst_hgt + start_h;
    int src_wdt = dst_wdt + start_w;
    output[dst_idx] = input[src_idx];  // 单元素读写
}
```

---

## 优化后

```cpp
__global__ void ppl_cukernel_slice_opt_float2(
    const float2* input, int src_height, int src_width,
    float2* output, int dst_height, int dst_width, int start_w)
{
    int dst_hgt = blockIdx.y * blockDim.y + threadIdx.y;
    int dst_wdt = blockIdx.x * blockDim.x + threadIdx.x;
    if (dst_hgt >= dst_height || dst_wdt >= dst_width) return;
    int b_idx = blockIdx.z;  // 3D grid: batch 维度
    int dst_idx = b_idx * dst_height * dst_width
                + dst_hgt * dst_width + dst_wdt;
    int src_idx = b_idx * src_height * src_width
                + dst_hgt * src_width + dst_wdt + start_w;
    output[dst_idx].x = input[src_idx].x;  // float2 向量化
    output[dst_idx].y = input[src_idx].y;
}
```

---

## 使用条件

| 变体 | 条件 | 说明 |
|------|------|------|
| `slice_opt` | 通用切片, stride=1 | float2 向量化 + 3D grid (batch 并行) |
| `slice_opt_float2` | float2 对齐数据 | 直接用 `.x` `.y` 赋值 |
| `slice_s2_opt` | stride=2 下采样 | 特化 stride=2, 跳步索引 |
| `slice_*_optN` | 不同 sizeof(T) | 根据数据类型选择 opt_1/8/16 |

---

## 核心优化技巧

### 1. 3D Grid 并行

```cpp
// gridDim.z = batch_size, blockIdx.z 直接索引 batch
int b_idx = blockIdx.z;
// 避免 batch 维度的循环开销
```

### 2. 向量化读写

- `float2`: 一次读写 2 个 float (8 bytes)
- `float4`: 一次读写 4 个 float (16 bytes)
- 根据 `start_w` 对齐情况选择合适版本

### 3. Stride 特化

当 `stride=2` 时，索引计算简化为 `src_wdt = dst_wdt * 2 + start_w`，特化版本省去 stride 参数和乘法。

---

## 相关页面

- [Concat 优化](operator-concat.md)
- [Gather 优化](operator-gather.md)
- [Kernel 优化技巧](kernel-optimization.md)
