# Transpose（张量转置）优化

<!-- tl;dr: 19 Transpose kernels — Shared Memory Tiling: write rows→read columns from SM, DIM+1 padding eliminates Bank Conflict, float4 vectorized I/O, middle_trans_opt uses thread coarsening + dual DivModFast for multi-dim coordinate calc, FastTransposeParam pre-computed on Host, shift_rows/shift_cols variants for offset transposes, DIM=8/16/32 tile sizes selected by data scale -->

从 19 个优化 Kernel 中提炼的 Transpose 优化经验。

---

## 优化概述

对多维张量进行维度转置，包括 2D/3D 转置、中间维度转置和快速转置。

**优化技术**: Shared Memory Tiling、float4 向量化、DivModFast、Bank Conflict Free

---

## 优化前（Naive）

```cpp
__global__ void transpose_naive(const T* input, T* output, int h, int w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int row = idx / w;  // 整数除法，~20条指令
    int col = idx % w;  // 整数取模，~20条指令
    output[col * h + row] = input[idx]; // 单元素读写
}
```

## 优化后（fast_trans_opt）

```cpp
__global__ void cuda_kernel_fast_trans_opt(
    const T *input, FastTransposeParam param, T *output)
{
    __shared__ T share_val[DIM][DIM + 1];  // +1 避免 Bank Conflict
    int64_t num = blockIdx.z;
    int t = blockIdx.y;
    for (int n = num; n < param.n_outer; n += gridDim.z) {
        int64_t idx_w = blockIdx.x * blockDim.x + threadIdx.x;
        int64_t idx_h = t * blockDim.y + threadIdx.y;

        if (idx_w < param.n_width && idx_h < param.n_height) {
            int64_t offset = n * param.n_height * param.n_width
                           + idx_h * param.n_width + idx_w;
            share_val[threadIdx.y][threadIdx.x] = input[offset];
        } else {
            share_val[threadIdx.y][threadIdx.x] = (T)0;
        }
        __syncthreads();
        idx_w = t * blockDim.y + threadIdx.x;
        idx_h = blockIdx.x * blockDim.x + threadIdx.y;
        if (idx_w < param.n_height && idx_h < param.n_width) {
            int64_t offset = n * param.n_height * param.n_width
                           + idx_h * param.n_height + idx_w;
            output[offset] = share_val[threadIdx.x][threadIdx.y];
        }
    }
}
```

---

## 使用条件

| 变体 | 条件 | 说明 |
|------|------|------|
| `fast_trans_opt` | 通用 2D 转置 | Shared Memory + float4, 避免 Bank Conflict |
| `fast_trans_shift_rows` | 需要行偏移的特殊转置 | 分步转置: 先行偏移再列偏移 |
| `fast_trans_shift_cols` | 需要列偏移的特殊转置 | 分步转置: 先列偏移再行偏移 |
| `middle_trans_opt` | 中间维度转置 | 线程粗化 + DivModFast 双除模 |
| `*_optN` 系列 | 不同 tile 大小 (DIM=8/16/32) | 根据数据规模选择 tile 尺寸 |

---

## 核心优化技巧

### 1. Shared Memory + Bank Conflict Free

```cpp
__shared__ T share_val[DIM][DIM + 1];  // +1 使每行错开一个 bank
// 写入: share_val[threadIdx.y][threadIdx.x] = input[...]
// 读取: share_val[threadIdx.x][threadIdx.y]  ← 转置访问
// Bank Conflict Free: DIM+1 不能被 32 整除
```

### 2. 中间维度转置 (middle_trans_opt)

```cpp
// 线程粗化: 每线程处理 n 个元素
int64_t tid = (blockIdx.x * blockDim.x + threadIdx.x) * n;
// 双重 DivModFast 计算转置坐标
stride0_fast.divmod(index, temp0, out_inner_idx);
stride1_fast.divmod(temp0, out_height_idx, out_width_idx);
// float4 向量化读写
VT src = *(VT*)(ptr_input);
*(VT*)(ptr_output) = src;
```

### 3. Host 端预计算

`DivModFast` 和 `FastTransposeParam` 在 Host 端初始化，作为 Kernel 参数传入。

---

## 相关页面

- [Concat 优化](operator-concat.md)
- [Pad 优化](operator-pad.md)
- [Kernel 优化技巧](kernel-optimization.md)
