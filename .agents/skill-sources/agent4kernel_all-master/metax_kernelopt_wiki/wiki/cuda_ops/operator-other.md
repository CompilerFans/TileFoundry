# 其他 PPL 算子优化

<!-- tl;dr: 28 misc PPL kernels — TopK (Shared Memory + uint64), TriLu (float4/uint64 + DivModFast), CumSum (Shared Memory element shift), SplitActivation (Bias→Split→GeLU fusion + DivModFast), Random (Box-Muller + seed), OneHot (uint64), EyeLike, RoIAlign, NMS/MMCV NMS, DeformConv, BGEMM (matrix transpose), GemmInt8 (SM int8 transpose), Conv FP16 (2spk/idxn/swzl, SM+WarpShuffle), Where (DivModFast complex broadcast), Reshape (NHWC→NWC), Subpixel (DivModFast) -->

从 28 个优化 Kernel 中提炼的其他 PPL 算子优化经验，涵盖 TopK、TriLu、CumSum、SplitActivation、Random 等。

---

## TopK — 1 Kernel

### 功能

从输入张量中选取每个 slice 的 Top-K 元素及其索引。

**优化技术**: Shared Memory + uint64 向量化

```cpp
__global__ void selectTopK(
    const T* input, int64_t* indices, T* output,
    int k, int slice_size, ...);
```

---

## TriLu（三角矩阵掩码）— 2 Kernels

### 功能

上三角 (triu) / 下三角 (tril) 掩码操作，通过参数 `k` 控制对角线偏移。

**优化技术**: float4/uint64 向量化 + DivModFast

### 优化后

```cpp
__global__ void ppl_cukernel_trilu_opt(
    const T* input, T* output,
    int64_t rows, int64_t cols, int64_t k,
    bool upper, DivModFast col_fast)
{
    // 直接计算三角边界, 向量化写入
    // upper=true: output[i,j] = (j >= i + k) ? input[i,j] : 0
    // upper=false: output[i,j] = (j <= i + k) ? input[i,j] : 0
}
```

### 使用条件

| 变体 | 条件 |
|------|------|
| `trilu` | 通用版本 |
| `trilu_opt` | float4/uint64 对齐数据 |

---

## CumSum / 元素移位 — 2 Kernels

### 功能

数组元素反转 / 左移，Shared Memory 实现。

```cpp
__global__ void ReverseData(const T* input, T* output, int n);
__global__ void shlData(T* input, T* output, int n);
```

---

## SplitActivation（Bias Split GeLU）— 4 Kernels

### 功能

Bias → Split → GeLU 激活的融合操作。

**优化技术**: DivModFast + 循环展开

```cpp
// 优化前
__global__ void biasSplitGeluKernel(
    T const* input, T const* bias, T* output);

// 优化后: DivModFast 替代除模
__global__ void biasSplitGeluKernel_opt(
    T const* input, T* output,
    int num_elems, DivModFast hws_fast, int32_t HHS);
```

---

## Random（随机数生成）— 3 Kernels

### 功能

GPU 并行随机数生成 (均匀分布 / 正态分布)。

```cpp
__global__ void random_uniform(
    unsigned long long seed, float low, float scale,
    int num_elems, T* output);

__global__ void random_normal(
    unsigned long long seed, float mean, float scale,
    int num_elems, T* output);
```

### 使用条件

- 需要设置 seed 保证可复现性
- 正态分布使用 Box-Muller 变换

---

## OneHot — 1 Kernel

### 功能

One-Hot 编码: `output[i, j] = (indices[i] == j) ? on_value : off_value`。

**优化技术**: uint64 向量化

```cpp
__global__ void ppl_cukernel_one_hot(
    const int64_t* indices, T* values, T* output,
    int64_t outer, int64_t depth, int64_t inner);
```

---

## EyeLike — 1 Kernel

### 功能

生成类似单位矩阵的二维数组: `output[i, j] = (j == i + k) ? 1 : 0`。

```cpp
__global__ void EyeLikeKernel(
    int k, int row, int col, T* output);
```

---

## RoIAlign — 1 Kernel

### 功能

RoI Align (Region of Interest Align) 前向计算，用于目标检测。

```cpp
__global__ void roi_align_forward_cuda_kernel(
    const T* input, const T* rois, T* output,
    int pooled_height, int pooled_width,
    float spatial_scale, int sampling_ratio, ...);
```

---

## NMS / MMCV NMS — 2 Kernels

### 功能

非极大值抑制 (NMS) 中的辅助操作：根据排序索引重排框数据。

```cpp
__global__ void indexSelectBoxes(
    const T* boxes, const int64_t* sorted_indices,
    T* sorted_boxes, int num_boxes, ...);

__global__ void mmcv_indexSelectBoxes(...);  // MMCV 版本
```

---

## DeformConv — 1 Kernel

### 功能

可变形卷积的 bias 填充操作。

```cpp
__global__ void pad_bias(
    const T* bias, T* output,
    int channels, int height, int width, ...);
```

---

## BGEMM — 2 Kernels

### 功能

矩阵转置（Batch GEMM 辅助操作）。

```cpp
__global__ void matrix_transpose_opt1(...);
__global__ void matrix_transpose_opt2(...);
```

---

## GemmInt8 — 1 Kernel

### 功能

int8 矩阵转置。

**优化技术**: Shared Memory

```cpp
__global__ void int8_matrix_transpose(...);
```

---

## Conv 卷积 — 4 Kernels

### 功能

高性能 FP16 卷积实现，支持多种融合操作 (Bias/ReLU/Clip/ElementWise)。

**优化技术**: Shared Memory + Warp Shuffle + 循环展开

| 文件 | 说明 |
|------|------|
| `2spk/fp16/main_body1688.h` | 2SPK 格式 FP16 卷积 |
| `idxn/fp16/main_body.h` | IDXN 格式 FP16 卷积 |
| `swzl/fp16/main_body1688.h` | SWZL 格式 FP16 卷积 |

---

## Where — 1 Kernel

### 功能

条件选择: `output = condition ? input_x : input_y`，支持复杂 broadcast 和不同数据类型。

**优化技术**: DivModFast

```cpp
__global__ void ppl_cukernel_where_complex_broadcast_diff(
    const bool* condition, const T* input_x, const T* input_y,
    T* output, ...);
```

---

## Reshape — 1 Kernel

### 功能

NHWC → NWC 布局变换 (带 channel padding)。

```cpp
__global__ void reshape_nhwc(
    const void* input, void* output,
    int input_channel, int input_pad_channel,
    int output_channel, int output_pad_channel, ...);
```

---

## Subpixel — 1 Kernel

### 功能

子像素上采样 (Pixel Shuffle): `(C*r², H, W) → (C, H*r, W*r)`。

**优化技术**: DivModFast

```cpp
__global__ void ppl_cukernel_subpixel_up(
    const T* input, T* output,
    int channels, int height, int width,
    int upscale_factor, ...);
```

---

## 相关页面

- [Arithmetic 优化](operator-arithmetic.md)
- [激活函数优化](operator-activations.md)
- [Kernel 优化技巧](kernel-optimization.md)
