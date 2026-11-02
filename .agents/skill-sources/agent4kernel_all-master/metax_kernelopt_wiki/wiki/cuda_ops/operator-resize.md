# Resize（图像缩放）优化

<!-- tl;dr: 39 Resize kernels (Bilinear/Nearest, NHWC/NCHW, int8/float) — Shared Memory Tiling caches input tile (4 neighbors for bilinear, 1 for nearest), channel-dimension thread coarsening (<<4 = 16 ch/thread reduces thread count 16×), scale factors pre-computed on Host, DivModFast for block coordinate, SM Tiling requires iTileH*iTileW*ch*sizeof(T) < 16KB, fallback to direct global memory for large images -->

从 39 个优化 Kernel 中提炼的 Resize 优化经验。

---

## 功能

图像缩放的两种插值方式：**双线性插值 (Bilinear)** 和 **最近邻插值 (Nearest Neighbor)**，支持 int8 量化推理。

**优化技术**: DivModFast、Shared Memory Tiling、float4 向量化、循环展开

---

## 优化前（Naive）

```cpp
__global__ void resize_naive(...) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int h2 = idx / out_width;  // 整数除法
    int w2 = idx % out_width;  // 整数取模
    // 双线性插值，标量读写，每线程 1 像素
}
```

---

## 优化后（Bilinear NHWC int8 SM Tiling）

```cpp
__global__ void ppl_cukernel_resize_bilinear_nhwc_int8_sm_opt(
    float h_scale, float w_scale,
    int pad_channels,
    const int8_t* input, int in_height, int in_width,
    int8_t* output, int out_height, int out_width,
    int iTileHeight, int iTileWidth,
    float scale, int transform_mode,
    DivModFast blocky_fast)
{
    int blockChannel = blockDim.x << 4;  // 16 channels/thread
    int blockWidth = blockDim.y;
    int blockHeight = blockDim.z;
    int blockWC = blockChannel * blockWidth;

    int cid = (threadIdx.x + blockIdx.x * blockDim.x) << 4;
    int by, n;
    int idx = threadIdx.y + blockIdx.y * blockDim.y;
    blocky_fast.divmod(blockIdx.z, n, by);
    int start_y = by * blockHeight;
    int idy = start_y + threadIdx.z;

    if (idx >= out_width || idy >= out_height || cid >= pad_channels) return;

    // Shared Memory 缓存输入 Tile
    __shared__ float sm_buffer[4096];

    // 双线性插值权重
    float h1r = cudaComputeSourceIndex(h_scale, start_y, transform_mode);
    int h1_s = h1r;
    float w1r = cudaComputeSourceIndex(w_scale, idx, transform_mode);
    int w1 = w1r;
    int w1p = (w1 < in_width - 1) ? 1 : 0;
    float w1lambda = w1r - w1;
    float w0lambda = 1.f - w1lambda;

    // 双线性插值: W00*(1-hλ)*(1-wλ) + W01*(1-hλ)*wλ + W10*hλ*(1-wλ) + W11*hλ*wλ
    // 16 通道并行处理 (blockChannel)
}
```

---

## 变体矩阵

| 插值方式 | 数据格式 | 优化版本 | 线程粗化 |
|----------|----------|----------|----------|
| `bilinear` | NHWC int8 | `sm_opt` (SM Tiling) | 16 channels/thread |
| `bilinear` | NCHW float | `opt` | float4 向量化 |
| `bilinear` | NHWC float | `sm_opt` (SM Tiling) | float4 向量化 |
| `nearest` | NHWC int8 | `opt_8x` | 8 元素/线程 |
| `nearest` | NCHW float | `opt` | float4 向量化 |
| `bilinear` | NCHW int8 | `opt_4x` | 4 元素/线程 |

---

## 使用条件

| 参数 | 选择 | 说明 |
|------|------|------|
| `channels_per_piece` | 控制线程粗化 | 与 Occupancy 权衡, channel 越多粗化越多 |
| `DivModFast` | Host 端预计算 `out_width` | `blocky_fast.divmod(...)` 替代 `%` |
| `transform_mode` | `half_pixel` / `align_corners` 等 | 坐标映射策略 |
| `iTileHeight/Width` | 输入 Tile 大小 | 由 Shared Memory 容量决定 |
| SM Tiling | 当 `iTileHeight * iTileWidth * channels * sizeof(T) < 16KB` | 大图无法用 SM Tiling, fallback 到直接全局内存 |

---

## 核心优化技巧

### 1. Shared Memory Tiling

将输入图像按 Tile 分块加载到 Shared Memory，Block 内线程从 SM 读取插值所需的周围像素，减少全局内存重复读取。

```
输出位置 → 映射到输入坐标 → 需要周围 4 (bilinear) 或 1 (nearest) 个输入点
SM Tiling: 将输入的区域块缓存到 SM, 多个输出位置共享
```

### 2. Channel 维线程粗化

```
blockDim.x 控制 channel 维度的粗化倍数 (<< 4 = 16 channels)
每个线程处理 16 个 channel → 减少 16× 的线程启动量
```

### 3. 缩放因子预计算

```cpp
float h_scale = (float)in_height / out_height;   // Host 端
float w_scale = (float)in_width / out_width;      // Host 端
// 常量传入 Kernel, 避免重复计算
```

---

## 相关页面

- [Pooling 优化](operator-pooling.md)
- [Reformat 优化](operator-reformat.md)
- [Kernel 优化技巧](kernel-optimization.md)
