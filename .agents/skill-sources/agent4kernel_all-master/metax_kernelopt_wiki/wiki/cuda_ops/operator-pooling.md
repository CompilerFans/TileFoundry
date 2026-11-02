# Pooling（池化）优化

<!-- tl;dr: 43 Pooling kernels — key optimization: eliminating conditional loads (unconditional load + max with center-value padding allows compiler to interleave lds/max/arrive), template specialization on kernel_size/stride/padding for compile-time unrolling, DivModFast triple-coordinate calculation, TI (Tiny Image) vs TL (Tiny Line) strategy selection on Host, Global Avg Pooling uses Warp Shuffle reduction, Max favors Shared Memory while Avg favors maximizing thread efficiency, 3×3+stride=1 special case with *inv_9 replacing division -->

从 43 个优化 Kernel 中提炼的 Max/Average/Global Average Pooling 优化经验。

---

## Max Pooling — 19 Kernels

### 功能

最大池化前向计算，支持 2D/3D、NHWC/NCHW、float/int8 量化。

**优化技术**: 消除条件 Load、DivModFast、Shared Memory、float4/uint64 向量化、模板特化

### 关键优化：消除条件 Load

这是 Max Pooling 最重要、效果最显著的优化。

**优化前**: 条件 Load → 编译器无法重排指令

```cpp
for (int fy = 0; fy < kernel_h; fy++)
    for (int fx = 0; fx < kernel_w; fx++) {
        int xx = in_w + fx;
        int yy = in_h + fy;
        bool pred = (xx >= 0 && xx < in_w && yy >= 0 && yy < in_h);
        T val = pred ? s1[idx] : min_val; // 条件 load!
        res = max(res, val);
    }
```

**优化后**: 无条件 Load + Max → 编译器可交错 lds/max/arrive

```cpp
// 利用 Max 特性: 边缘外的点用中心点数据替代，不影响结果
T center_val = s1[center_idx]; // 中心点始终有效
for (int fy = 0; fy < kernel_h; fy++)
    for (int fx = 0; fx < kernel_w; fx++) {
        T val = s1[idx];  // 无条件 Load!
        res = max(res, val);
    }
```

**汇编效果**: 编译器将 `lds` + `max` + `arrive` 交替发射，掩盖 BSM load 延迟。

### 优化后（float4 NHWC flatten）

```cpp
__global__ void ppl_cukernel_pooling_max_common_float4_NHWC_flatten_opt(
    const T* input, T* output,
    int pad_channels, int in_height, int in_width,
    int kernel_height, int kernel_width,
    int stride_height, int stride_width,
    int padding_height, int padding_width,
    int total,
    DivModFast channels_mod,
    DivModFast outwidth_mod,
    DivModFast outheight_mod)
{
    int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t_idx >= total) return;
    int bhw_idx, bh_idx, c_idx, h_idx, w_idx, b_idx;

    // 三重 DivModFast 坐标计算
    channels_mod.divmod(t_idx, bhw_idx, c_idx);
    outwidth_mod.divmod(bhw_idx, bh_idx, w_idx);
    outheight_mod.divmod(bh_idx, b_idx, h_idx);

    int in_h = (h_idx * stride_height) - padding_height;
    int in_w = (w_idx * stride_width) - padding_width;
    int in_batch_size = b_idx * in_height * in_width * pad_channels + c_idx;
    int in_off = in_batch_size + in_h * in_width * pad_channels + in_w * pad_channels;

    float4 out_val;
    half* out_val_ptr = (half*)&out_val;
    #pragma unroll N
    for (int i = 0; i < N; i++) out_val_ptr[i] = HALF_MIN;

    // 无条件 Load: 中心点数据用于边缘填充
    int center_h = min(in_h + 1, in_height - 1);
    center_h = max(center_h, 0);
    int center_w = min(in_w + 1, in_width - 1);
    center_w = max(center_w, 0);
    // ... kernel_size 循环内无条件 load + max
}
```

### 模板特化

```cpp
// 对于常见参数特化为编译期常量
// kernel_size = 2/3, stride = 1/2, padding = 0/1
template<int KERNEL_H, int KERNEL_W, int STRIDE_H, int STRIDE_W, int PAD_H, int PAD_W>
__global__ void pooling_opt(...) { ... }

// 显式实例化常见组合
template __global__ void pooling_opt<3,3,1,1,1,1>(...);
template __global__ void pooling_opt<3,3,2,2,0,0>(...);
template __global__ void pooling_opt<2,2,2,2,0,0>(...);
```

特化后 loop 可完全展开，消除大量 if-else 分支。

### 使用条件

| 变体 | 条件 | 说明 |
|------|------|------|
| `common_float4_NHWC_flatten_opt` | NHWC + float4 对齐 | DivModFast 三维坐标 |
| `common_NCHW16` | NCHW 16 channel 对齐 | int8 packed 格式 |
| `common_NHWC_opt_5D` | 5D 张量 (3D Max Pooling) | Depth + Height + Width |
| `restricted = true` | 核中心一定在采样范围内 | 可使用无条件 Load |
| TI 模式 | 图片较小 | 每线程处理一个 Tile |
| TL 模式 | 图片较大 | 每线程处理一行 |

### 特殊条件下消除边缘判断

当 `kernel_size=2 && stride=2 && output_size*2 == input_size && padding == 0`：
- 不存在边缘处理 → 消除所有 if-else 边界判断
- 可直接用向量化读写处理整行数据

---

## Average Pooling — 7 Kernels

### 功能

平均池化，含 3×3 kernel + stride=1 特化。

**优化技术**: DivModFast、Shared Memory、float4/uint64 向量化、快速除模

### 原始实现分析

原始实现分三种: `common`, `f3s1`, `f3s2`。每个线程以 1×4 为 Tile 处理最多 4 次 Pooling，每张图片使用 32×N 个线程:

```cpp
// 原始实现模式: block_size = dim3(32, 4, 1), grid_size = dim3(5, channels/4, batch)
// 每线程处理 1×4 像素 Tile
```

**优化空间**:
- 当 `kernel_size=2 && stride=2 && output_size*2==input_size && padding=0` → 无边缘处理，消除所有 if-else
- 小图片场景原始实现浪费线程，可用更灵活的线程布局加速
- 求取图像 x,y 坐标的整型除法 → 替换为 DivModFast
- 常见 Kernel 参数用模板特化，编译期循环展开

### 使用条件

| 变体 | 条件 |
|------|------|
| `common_NHWC_int8_opt` | int8 NHWC, 通用 kernel_size |
| `common_int8_opt` | int8, 3×3 kernel, stride=1 特化 (最常见) |

**3×3 + stride=1 特化**: 将 3×3 窗口的 9 元素求和 + 乘法逆替换除法 (`*inv_9`)。

---

## Global Average Pooling — 17 Kernels

### 功能

全局平均池化 + int8 量化输出。

**优化技术**: Shared Memory + Warp Shuffle + 向量化访存

### 使用条件

| 变体 | 条件 | 说明 |
|------|------|------|
| `global_shuffle_int8_NHWC_Opt_line` | int8 NHWC, 小图 | Warp Shuffle 归约, 行级处理 |
| `global_shuffle` | 通用 float/half | 标准两层 Warp Shuffle 归约 |

### 优化思路

```
Global Memory → Shared Memory → Warp Shuffle
1. 向量化加载到寄存器 (每线程 N 元素)
2. Block 内 Shared Memory 归约 (Bank Conflict Free)
3. Warp Shuffle 完成最终归约 (避免 Shared Memory)
```

---

## Pooling 优化共性模式

1. **消除条件 Load**: Max Pooling 用中心点数据填充边缘，无条件 load + max
2. **模板特化**: kernel_size/stride/padding 作为模板参数，编译期循环展开
3. **DivModFast**: 替代多维索引中的除法和取模
4. **Shared Memory Tiling**: 缓存输入 tile 减少重复读
5. **Warp Shuffle**: Global Pooling 的跨线程归约

### TI (Tiny Image) vs TL (Tiny Line) 策略

| 模式 | 适用场景 | 策略 |
|------|----------|------|
| **TI** | 图片尺寸小 | 每线程处理一个 Tile，充分利用 Shared Memory |
| **TL** | 图片尺寸大 | 每线程处理一行，减少线程数提高每线程吞吐量 |

**条件判断**: Host 端计算 `quad` (kernel width/height 是否相同，便于特化)、`no_edge` (Pooling 核滑动是否会出现边缘采样)、`restricted` (Pooling 核中心是否一定在采样范围内) 来选择最优 Kernel。

### Max Pooling vs Average Pooling 优化思路差异

- **Max Pooling**: 倾向使用 Shared Memory 来减小相邻像素点在 Kernel 采样过程中的重复 Load 数据延迟
- **Average Pooling**: 倾向极致提升线程使用效率 (没有线程被浪费)，不依赖 Shared Memory
- 两种方法的优劣未做系统对比实验，选择时需根据具体图片尺寸和参数决定

---

## 相关页面

- [Resize 优化](operator-resize.md)
- [Reduce 优化](operator-reduce.md)
- [激活函数优化](operator-activations.md)
