# Torch CUDA Loops（元素级操作框架）优化

<!-- tl;dr: 146 Torch CUDA Loops kernels (Copy 64 + Arity2 46 + Arity1 9 + Arity3 5 + out2_arity4 6 + out2_arity1 4 + Arity5 3 + Highdim 2 + Multiout 2 + Arity0 1) — PyTorch element-wise kernel framework, float4 aligned_vector<T,VEC> load/store, broadcast specialization (contiguous/uncontiguous/dim1/dim2), template dimension handling with compile-time stride unrolling, small-size fast path (size0 < blockDim.x), remainder/tail handling for non-divisible counts -->

从 146 个优化 Kernel 中提炼的 PyTorch CUDA Loops 优化经验。

---

## 概述

CUDA Loops 是 PyTorch 元素级操作的核心框架，通过统一模板支持任意维度的逐元素操作。包含 Copy、Arity1~5、Multiout、Highdim 等变体。

---

## CUDALoopsCopy — 64 Kernels

### 功能

元素级拷贝/类型转换 (1 input → 1 output)，支持 broadcast。

**优化技术**: float4 向量化、Shared Memory、循环展开、多维度特化

### 维度特化

| 维度 | Kernel 示例 | 说明 |
|------|------------|------|
| 1D→1D | `kernel_1_1` | 简单拷贝 |
| 2D→1D | `kernel_2_1` | broadcast |
| 3D→1D | `kernel_3_1` | 高维 broadcast |
| 4D | `kernel_4_half_to_float_no_align` | Half→Float 未对齐 |

### 典型代码

```cpp
// 4D Half → Float 拷贝 (未对齐)
__global__ void unrolled_elementwise_kernel_4_half_to_float_no_align(
    int64_t N, func_t f, char* data0, char* data1)
{
    // 每线程处理多个元素 (unrolled)
    // 使用 vectorized load/store
    // 自动处理不对齐尾部
}
```

---

## CUDALoopsArity2 — 46 Kernels

### 功能

二元逐元素操作 (Add, Mul, Sub 等), 支持复杂的 broadcast 模式。

**优化技术**: float4 向量化、Shared Memory、broadcast 特化、循环展开

### 关键优化：Broadcast 处理

```cpp
__global__ void elementwise_kernel_3_2_broadcast_dim1_contiguous(
    int64_t N,
    char* data0, char* data1, char* data2,
    index_t size0, index_t size1, index_t size2,
    stride_t stride00, stride_t stride01, stride_t stride02,
    stride_t stride10, stride_t stride11, stride_t stride12,
    stride_t stride20, stride_t stride21, stride_t stride22,
    func_t f, int y_t, int y_remain)
{
    int tid = threadIdx.x;
    constexpr int NARGS = 3;
    constexpr int MAX_DIMS = 2;

    // 处理 size0 < blockDim.x 的小数据:
    if (size0 >= blockDim.x) {
        x_remain = size0 % (blockDim.x * v_x);  // 正常路径
        tail = size0 % v_x;
    } else {
        x_remain = 0;   // 小数据路径
        tail = 0;
    }

    // 对齐向量化加载
    using LoadT1 = at::native::memory::aligned_vector<arg0_t, v_x>;
    using LoadT2 = at::native::memory::aligned_vector<arg1_t, v_x>;
    using StoreT = at::native::memory::aligned_vector<res_t, v_x>;
}
```

### Broadcast 变体

| 变体 | broadcast 维度 |
|------|---------------|
| `broadcast_dim1_contiguous` | 沿 dim1 连续 broadcast |
| `broadcast_dim2_uncontiguous` | 沿 dim2 非连续 broadcast |
| `broadcast_dim1_dim2` | 沿 dim1 和 dim2 双 broadcast |

---

## CUDALoopsArity1 — 9 Kernels

### 功能

一元逐元素操作 (ReLU, Sigmoid, Neg 等)。

**优化技术**: float4 向量化, Shared Memory, transpose 特化

| 变体 | 说明 |
|------|------|
| `elementwise_kernel_1_1_cast` | 类型转换 |
| `elementwise_kernel_transpose_half` | Half 精度 + 转置 |

---

## CUDALoopsArity3 / Arity5 — 8 Kernels

### 功能

三元/五元逐元素操作 (融合操作)。

| 类型 | Kernels | 典型操作 |
|------|---------|----------|
| `Arity3` | 5 | 三元融合 (如 `a * b + c`) |
| `Arity5` | 3 | 五元融合 (复杂表达式) |

---

## CUDALoopsMultiout / out2_arity — 12 Kernels

### 功能

多输出逐元素操作 (1 input → 2 outputs, 或 4 inputs → 2 outputs 等)。

| 变体 | Kernels | 说明 |
|------|---------|------|
| `Multiout` | 2 | 通用多输出 |
| `out2_arity1` | 4 | 1 输入 → 2 输出 |
| `out2_arity4` | 6 | 4 输入 → 2 输出 |

---

## CUDALoopsHighdim — 2 Kernels

### 功能

高维非连续内存的元素级操作。

```cpp
__global__ void elementwise_kernel_copy_highDim_contiguous(...);
__global__ void elementwise_kernel_copy_highDim_uncontiguous(...);
```

---

## CUDALoopsArity0 — 1 Kernel

### 功能

无输入操作 (如 fill/scalar 赋值)。

```cpp
__global__ void vectorized_elementwise_kernel_nullary_opt(
    int N, func_t f, char* data0);
```

---

## 核心优化模式

1. **模板化维度处理**: 不同维度 (1D~4D) 有特化 kernel，编译期展开 stride 计算
2. **对齐向量化**: `aligned_vector<T, v_x>` 保证对齐的向量化加载/存储
3. **Broadcast 特化**: contiguous / uncontiguous / dim1 / dim2 等 broadcast 模式各有优化路径
4. **小数据路径**: 当 `size0 < blockDim.x` 时走简化逻辑，避免冗余边界检查
5. **尾数处理**: 用 `x_remain` 和 `tail` 精确处理不能整除的元素

---

## 相关页面

- [Arithmetic 优化](../cuda_ops/operator-arithmetic.md) — PPL 算术运算，与 Arity2 对应
- [激活函数优化](../cuda_ops/operator-activations.md) — PPL 一元激活，与 Arity1 对应
- [Torch 索引与 Scatter/Gather](torch-index-scatter.md)
