# Pad（特征图填充）优化

<!-- tl;dr: 6 Pad kernels — fast_pad_opt: dual Shared Memory ping-pong buffer + Warp row processing (Warp handles 4-16 lines), Bank Conflict Free copy via uint32/uint64 wide access, RIGHT_PAD only constraint (input rows == output rows), int8 quantized variant with dual SM buffer, fallback to fast_pad2 for large images exceeding SM capacity -->

从 6 个优化 Kernel 中提炼的 Pad 优化经验。

---

## 优化概述

对输入张量进行填充 (padding) 操作，常见于卷积网络中的特征图边界处理。

**优化技术**: Shared Memory Tiling、宽读写指令 (uint32/uint64)、向量化访存、Warp 行处理

---

## 优化前（fast 版本）

每个线程处理 1 个像素，C500 线程吞吐量不足。Cycle Trace 显示 LDU/GLOBAL 充满执行过程。

```cpp
__global__ void pad_fast_naive(const T* input, int src_h, int src_w,
    T* output, int dst_h, int dst_w, T const_val) {
    int dst_hgt = blockIdx.y * blockDim.y + threadIdx.y;
    int dst_wdt = blockIdx.x * blockDim.x + threadIdx.x;
    if (dst_hgt >= dst_h || dst_wdt >= dst_w) return;
    if (dst_hgt >= src_h || dst_wdt >= src_w)
        output[dst_idx] = const_val;  // 填充值
    else
        output[dst_idx] = input[src_idx]; // 拷贝原数据
}
```

**问题**: 每线程仅处理 1 像素，指令发射效率低。

---

## 优化后（fast_pad_opt）

```cpp
__global__ void ppl_cukernel_pad_fast_opt(
    int num_lines, const T* input, int src_height, int src_width,
    T* output, int dst_height, int dst_width)
{
    __shared__ T s1[8*1024/sizeof(T)];  // 双 Shared Memory
    __shared__ T s2[8*1024/sizeof(T)];

    const int WARPS_PER_BLOCK = blockDim.z;
    const int LINES_PER_WARP = 4;  // 或 16
    const int LINE_SIZE = (dst_width + 127) / 128 * 128;

    int warp_id = blockIdx.x * WARPS_PER_BLOCK + threadIdx.z;
    int warp_line_start = warp_id * LINES_PER_WARP;
    int tiny_warp_tid = threadIdx.x;

    // 1. 合并拷贝到 s1
    const T* input_src = input + warp_line_start * src_width;
    fast_copy_to<T, LINES_PER_WARP>(s1, input_src, ...);

    __syncthreads();

    // 2. Bank Conflict Free 重排: s1 → s2, 右侧填 0
    int8_t *copy_from = (int8_t*)(s1 + src_width * tiny_warp_idx + ...);
    int8_t *copy_to   = (int8_t*)(s2 + dst_width * tiny_warp_idx + ...);
    for (int i = tiny_warp_tid; i < src_width; i += tiny_warp_thread_count)
        copy_to[i] = copy_from[i];
    for (int i = src_width + tiny_warp_tid; i < dst_width; i += tiny_warp_thread_count)
        copy_to[i] = 0;  // 填充值

    __syncthreads();

    // 3. 合并写回
    T *dp = output + warp_line_start * dst_width;
    fast_copy_to<T, LINES_PER_WARP>(dp, s2, ...);
}
```

---

## 使用条件

| 变体 | 填充方向 | 图像大小限制 | 说明 |
|------|----------|-------------|------|
| `pad_fast` | 任意方向 | 无限制 | 原版实现, 每线程 1 像素 |
| `pad_fast_opt` | 仅右侧 (RIGHT_PAD > 0) | `out_w * out_h * 4 < 16KB` | Shared Memory + Warp 行处理, **最佳路径** |
| `pad_fast2` | 任意 | 大图 | fallback, 当图像超过 Shared Memory 容量 |
| `pad_fast2_int8_opt` | 仅右侧 | `out_w * out_h < 16KB` | int8 量化专用, 双 SM buffer |

---

## 核心优化思路

1. **输入行数 = 输出行数**（仅填充右侧）→ 数据连续，适合合并访存
2. **4X 或 16X 行连续数据** → 一个 Warp 处理多行，减少 grid 启动开销
3. **双 Shared Memory 乒乓** → s1 存原始输入, s2 存重排后结果
4. **Bank Conflict Free** → 8 线程处理一行, 使用 uint32_t/uint64_t 宽读写

---

## 相关页面

- [Concat 优化](operator-concat.md)
- [Transpose 优化](operator-transpose.md)
- [Kernel 优化技巧](kernel-optimization.md)
