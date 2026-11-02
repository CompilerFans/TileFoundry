# Torch 其他算子优化

<!-- tl;dr: 27 misc Torch topic entries — DilatedMaxPool2d: dilation-strided window loop + top_mask for backward, Dropout: fused mask+scale+write with curand Philox + float4 VEC≤4, UpSample Bicubic2D/Trilinear3D: equal-size fast path + bicubic coeff calc + NHWC/NCHW variants, TensorTopK: Shared Memory per-warp TopK (C500 Warp=64 SM, Nvidia=32), Shape: CatArrayBatchedCopy with adaptive grid + noncontig support, Torch Reduce: continuous multi-dim + transpose + generic -->

从 27 个专题条目中提炼的 Dropout、UpSample、DilatedMaxPool、TensorTopK、Shape、Reduce 优化经验。原始记录数与专题条目的统计口径见 [优化 Kernel 函数目录](../../references/kernel-catalog.md)。

---

## DilatedMaxPool2d — 2 Kernels

### 功能

带空洞的最大池化 (Forward + Backward)。

**优化技术**: 循环展开, dilation 步长跳跃访问

### 优化后（Forward）

```cpp
__global__ void max_pool_forward_nhwc_opt(
    const scalar_t* bottom_data, const int nbatch,
    const int64_t channels, const int64_t height,
    const int64_t width, const int pooled_height,
    const int pooled_width,
    const int kernel_h, const int kernel_w,
    const int stride_h, const int stride_w,
    const int pad_h, const int pad_w,
    const int dilation_h, const int dilation_w,
    const int in_stride_n, const int in_stride_c,
    const int in_stride_h, const int in_stride_w,
    const int kernel_stride_C, const int kernel_size_C,
    scalar_t* top_data, int64_t* top_mask)
{
    int c = threadIdx.x;
    int n = blockIdx.z;
    int pw = blockIdx.x;
    int ph = blockIdx.y;
    // 直接计算池化窗口起始/结束
    int hstart = ph * stride_h - pad_h;
    int wstart = pw * stride_w - pad_w;
    int hend = min(hstart + (kernel_h - 1) * dilation_h + 1, height);
    int wend = min(wstart + (kernel_w - 1) * dilation_w + 1, width);
    // dilation 步长跳跃
    while (hstart < 0) hstart += dilation_h;
    while (wstart < 0) wstart += dilation_w;

    accscalar_t maxval = at::numeric_limits<accscalar_t>::lower_bound();
    int maxidx = hstart * width + wstart;
    const scalar_t* btm_data = bottom_data + n * channels * height * width + c;
    for (int h = hstart; h < hend; h += dilation_h) {
        for (int w = wstart; w < wend; w += dilation_w) {
            accscalar_t val = btm_data[h * width * channels + w * channels];
            if (val > maxval) {
                maxval = val;
                maxidx = h * width + w;
            }
        }
    }
    top_data[index] = maxval;
    top_mask[index] = maxidx;  // 保存最大值位置(反向传播需要)
}
```

### Backward

```cpp
__global__ void max_pool_backward_nhwc_opt(
    const scalar_t* top_diff,
    const int64_t* top_mask,  // Forward 中保存的 max 位置
    scalar_t* bottom_diff, ...);
```

### 使用条件

- 支持任意 dilation 参数
- Forward 保存 `top_mask` (max 位置) 供 Backward 使用
- C 维度 (channel) 放在 threadIdx.x 上减少 Bank Conflict

---

## Dropout — 2 Kernels

### 功能

融合 Dropout (mask 生成 + scale + 写入)，支持 in-place。

**优化技术**: float4 向量化 + 循环展开 + curand 随机数

### 优化后

```cpp
__global__ void fused_dropout_kernel_vec_maca(
    at::cuda::detail::TensorInfo<const scalar_t, IndexType> a,
    at::cuda::detail::TensorInfo<scalar_t, IndexType> b,
    at::cuda::detail::TensorInfo<mask_t, IndexType> c,
    IndexType totalElements, accscalar_t p,
    PhiloxCudaState philox_args,
    int gridx, int blockx)
{
    static_assert(VEC <= 4, "Value of VEC must be in [2, 4]");

    using LoadT = memory::aligned_vector<scalar_t, VEC>;
    using MaskLoadT = memory::aligned_vector<mask_t, VEC>;

    auto seeds = at::cuda::philox::unpack(philox_args);
    IndexType idx = blockIdx.x * blockx + threadIdx.x;

    curandStatePhilox4_32_10_t state;
    curand_init(std::get<0>(seeds), idx, std::get<1>(seeds), &state);

    float4 rand;
    accscalar_t scale = 1.0 / p;  // Host 端预计算

    // VEC 个元素同时处理:
    // 1. 生成 VEC 个随机数 (curand_uniform4)
    // 2. 比较 p 生成 mask
    // 3. 应用 scale 和 mask 写入输出
}
```

### 使用条件

| 参数 | 说明 |
|------|------|
| `VEC` | ≤ 4, 控制向量化宽度 |
| `p` | Dropout 保留概率, `scale = 1/p` |
| `PhiloxCudaState` | 随机数状态, 保证并行可复现 |

---

## UpSample — 3 Kernels

### UpSample Bicubic 2D — 2 Kernels

**功能**: 二维双三次插值上采样。

**优化技术**: 循环展开 + 等尺寸检测

```cpp
__global__ void upsample_bicubic2d_out_frame_opt_nhwc(
    const int num_elements,
    const accscalar_t height_scale, const accscalar_t width_scale,
    const bool align_corners,
    const scalar_t* const idata, scalar_t* const odata,
    const int batchsize, const int channels,
    const int input_height, const int input_width,
    const int output_height, const int output_width)
{
    int index = (threadIdx.x + blockIdx.x * blockDim.x) * vt;

    // 等尺寸快速路径: 直接拷贝
    if (input_height == output_height && input_width == output_width) {
        VecT tmp = *reinterpret_cast<const VecT*>(idata + offsets_out + ...);
        *reinterpret_cast<VecT*>(odata + offsets_out + ...) = tmp;
        return;
    }

    // 双三次插值: 4×4 采样核
    // calc_bicubic_coeff(x) → [w0, w1, w2, w3]
    // output = sum_i(sum_j(input[pixel_y+i][pixel_x+j] * w_y[i] * w_x[j]))
}
```

### UpSample Trilinear 3D — 1 Kernel

**功能**: 三维三线性上采样。

```cpp
__global__ void upsample_trilinear3d_out_frame_opt_NDHWC(
    // D × H × W 三线性插值
    ...);
```

### 使用条件

| 变体 | 插值方式 | 数据格式 |
|------|----------|----------|
| `upsample_bicubic2d_out_frame_opt` | 2D 双三次 | NCHW |
| `upsample_bicubic2d_out_frame_opt_nhwc` | 2D 双三次 | NHWC |
| `upsample_trilinear3d_out_frame_opt_NDHWC` | 3D 三线性 | NDHWC |

---

## TensorTopK — 1 Kernel

### 功能

从输入张量每个 slice 选取 Top-K 元素及索引。

**优化技术**: Shared Memory

```cpp
__global__ void gatherTopK_opt(
    at::cuda::detail::TensorInfo<const T, IndexType> input,
    IndexType inputSliceSize,
    IndexType outputSliceSize, // k
    IndexType numInputSlices,
    IndexType inputWithinSliceStride,
    at::cuda::detail::TensorInfo<T, IndexType> topK,
    IndexType topKWithinSliceStride,
    at::cuda::detail::TensorInfo<int64_t, IndexType> indices,
    IndexType indicesWithinSliceStride,
    T* kthValues)
{
#if defined(USE_ROCM) || defined(USE_MACA)
    __shared__ int smem[64];  // C500 Warp=64
#else
    __shared__ int smem[32];  // Nvidia Warp=32
#endif
    IndexType slice = getLinearBlockId<IndexType>();
    // 使用 Shared Memory 做 Warp 级别的 Top-K 选择
}
```

### 使用条件

- 每个 slice 独立计算 TopK
- C500 使用 64-wide Shared Memory, Nvidia 使用 32-wide

---

## Shape (CatArrayBatchedCopy) — 16 Kernels

### 功能

张量拼接 (Concat) 的 PyTorch 实现。

**优化技术**: 循环展开 + 自适应 grid

| 变体 | 说明 |
|------|------|
| `MACA_CatArrayBatchedCopyAdaptGrid` | 自适应 grid 大小 |
| `MACA_CatArrayBatchedCopy_noncontig` | 非连续内存拼接 |

### 使用条件

- 自适应 grid: 根据数据量动态调整 grid 大小
- 非连续: 处理 stride 非 1 的输入张量

---

## Torch Reduce — 3 Kernels

### 功能

Torch 中的 Reduce 操作。

| Kernel | 功能 | 优化 |
|--------|------|------|
| `InputPerOutputContinuousReduceKernelMultiReducDims` | 多维连续 Reduce | 向量化 + Block y-reduce 分组 |
| `InputPerOutputContinuousReduceKernelTranspose` | 转置后 Reduce | Shared Memory |
| `reduce_kernel_maca` | 通用 Reduce | uint64 向量化 + Shared Memory |

---

## 相关页面

- [Pooling 优化](../cuda_ops/operator-pooling.md) — PPL Max Pooling
- [Resize 优化](../cuda_ops/operator-resize.md) — PPL Resize, 与 UpSample 对应
- [Reduce 优化](../cuda_ops/operator-reduce.md) — PPL Reduce
- [Torch CUDA Loops](torch-cudaloops.md)
