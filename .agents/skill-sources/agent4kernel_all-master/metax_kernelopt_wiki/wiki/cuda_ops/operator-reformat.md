# Reformat（数据格式转换）优化

<!-- tl;dr: 97 Reformat kernels (CvtType 20 + CvtTypeTensor 30 + CvtFormatType 26 + Reformat 21) — uint64 vectorized type conversion (unpack 8×int8→convert→repack), Shared Memory Tiling for layout changes (NHWC↔NCHW), DivModFast for multi-dim coordinate calc, small channel (<16) specialization bypasses float4 alignment, format+type combined conversion (e.g., NCHW_fp32→NHWC_fp16 in single pass), unaligned fallback paths -->

从 97 个优化 Kernel 中提炼的数据格式转换优化经验，覆盖类型转换、格式转换、张量级转换和通用重排。

---

## CvtType（类型转换）— 20 Kernels

### 功能

数据类型转换，如 INT4B→FLOAT32、INT8→FLOAT16、INT64→INT32 等。

**优化技术**: float4/uint64 向量化 + DivModFast + 循环展开

```cpp
__global__ void cuda_kernel_cvt<INT4B_FLOAT32>(
    const void* input, void* output, size_t num_elems,
    int channels, int stride, ReFormatParam param);

__global__ void cuda_kernel_cvt<INT32_INT64>(
    const void* input, void* output, size_t num_elems, ...);
```

### 使用条件

| 转换对 | 优化 |
|--------|------|
| `INT4B → FLOAT32` | uint64 向量化解包 4-bit 数据 |
| `INT8 → FLOAT16` | uint64 (8×int8) → float4 (4×half) |
| `FLOAT32 → FLOAT16` | float4 → half4 向量化 |
| `INT64 → INT32` | uint64 向量化 + 截断 |

---

## CvtTypeTensor（张量类型转换）— 30 Kernels

### 功能

张量级数据类型转换，输入/输出都是完整的张量。

**优化技术**: float4/uint64 向量化 + 循环展开

```cpp
__global__ void cuda_kernel_cvt<FLOAT32_FLOAT16>(
    const void* input, void* output, size_t num_elems,
    ReFormatParam param);

__global__ void cuda_kernel_cvt<FLOAT16_INT8>(
    const void* input, void* output, size_t num_elems, ...);
```

### 常见转换对

- `FLOAT32 → FLOAT16` (降精度)
- `FLOAT16 → FLOAT32` (升精度)
- `FLOAT16 → INT8` (量化)
- `INT8 → FLOAT16` (反量化)
- `FLOAT32 → INT4B` (4-bit 量化)
- `INT32 → INT64` (位宽扩展)

---

## CvtFormatType（格式+类型转换）— 26 Kernels

### 功能

同时转换数据内存布局和数据类型，如 NCHW_fp32 → NHWC_fp16。

**优化技术**: DivModFast、Shared Memory、float4/uint64 向量化

```cpp
__global__ void cuda_kernel_cvtformat_type<
    type_mode, NDARRAY_NC1HWC0>(
    const void* input, void* output, ...);

__global__ void cuda_kernel_cvtformat_type_opt_nhwc_ndarray(
    const void* input, void* output, ...);
```

### 使用条件

| 变体 | 条件 |
|------|------|
| `opt_nhwc_ndarray` | NHWC → NDARRAY |
| `small_channel_cvtformat` | 小 channel (< 16) |
| `unalign_sc` | 不对齐 + 小 channel |

---

## Reformat（通用格式转换）— 21 Kernels

### 功能

通用内存布局转换，含 padding 处理和数据重排。

**优化技术**: DivModFast、Shared Memory Tiling、float4 向量化

```cpp
__global__ void cuda_kernel_cvtformat_opt_nhwc_ndarray_unalign_sc(
    // NHWC → NDARRAY: 不对齐 + 小 channel 场景
    ...);

__global__ void cuda_kernel_small_channel_cvtformat<
    type, NDARRAY_NHWC>(
    // 小 channel 格式转换: NDARRAY → NHWC
    ...);
```

### 使用条件

| 源格式 | 目标格式 | 优化版本 |
|--------|----------|----------|
| NHWC | NDARRAY | `opt_nhwc_ndarray` / `unalign_sc` |
| NDARRAY | NHWC | `small_channel_cvtformat` |
| NC1HWC0 | NHWC | `cvtformat_type` |
| 任意 | 任意 + padding | 带 padding 填充逻辑 |

---

## 通用优化模式

### 1. 向量化读写

```cpp
// 类型转换: 一次读 8 个 int8, 一个循环处理
uint64_t in_val = ((uint64_t*)input)[index];
// 解包 → 转换 → 打包
uint64_t out_val = 0;
for (int i = 0; i < 8; i++) {
    int8_t in = (int8_t)(in_val & 0xFF);
    // ... 类型转换逻辑
    out_val |= (...) << (i * 8);
    in_val >>= 8;
}
((uint64_t*)output)[index] = out_val;
```

### 2. Shared Memory Tiling

对于需要改变内存布局的转换 (如 NHWC→NCHW)，先在 Shared Memory 中重组数据再写回，利用 SM 的低延迟和宽带宽。

### 3. DivModFast

格式转换中频繁涉及多维坐标计算，DivModFast 替代除法/取模大幅减少指令数。

### 4. Small Channel 特化

当 channel < 16 时，无法对齐到 float4 (16 bytes)，需要专门的处理路径。

---

## 相关页面

- [Concat 优化](operator-concat.md)
- [Transpose 优化](operator-transpose.md)
- [Resize 优化](operator-resize.md)
