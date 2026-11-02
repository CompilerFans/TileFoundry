# Kernel 编程入门: Reduction

<!-- tl;dr: Reduction optimization path: Global Memory → Shared Memory → No Divergence → No Bank Conflict → Thread Coarsening → Warp Shuffle, C500 Warp=64 (use __shfl_down_sync with 64-bit mask), Roofline model (AI=0.25 FLOP/Byte = memory-bound), C500 shuffle latency is high — prefer builtin __warp_reduce_sum() -->

以 Reduction 为例，介绍 GPU Kernel 编程基本技巧和访存密集型应用的性能上限。

## Reduce 算法

计算 $a = a_0 \oplus a_1 \oplus \cdots \oplus a_n$，核心是"分而治之"：

1. **数据分割**: 将输入分为多个块，每个 Block 处理一块
2. **局部 Reduce**: 每个 Block 内执行局部归约
3. **全局 Reduce**: 使用同步机制合并局部结果

两阶段 Kernel 调用：
```cpp
reduce<<<grid_dim, block_dim>>>(x_gpu, z_gpu);  // 第一阶段
cudaDeviceSynchronize();
reduce<<<1, block_dim>>>(z_gpu, z_gpu);           // 第二阶段
```

## 渐进式优化路径

优化从 [Naive] → [Shared Memory] → [No Divergence] → [No Bank Conflict] → [Coarsening] → [Warp Primitive]

### 版本 0: Global Memory (基线)

直接在对 Global Memory 的 `x[idx]` 上做归约：
```cpp
for (int s = 1; s < THREAD_PER_BLOCK; s *= 2) {
    if (tid % (2*s) == 0 && (tid + s) < THREAD_PER_BLOCK)
        x[idx] = x[idx] + x[idx+s];
    __syncthreads();
}
```
**问题**: Global Memory 频繁访问，且 `tid % (2*s) == 0` 导致大量 Warp Divergence。

### 版本 1: Shared Memory

将数据先搬到 Shared Memory（`__shared__`），在片上完成归约：
```cpp
__shared__ float sdata[THREAD_PER_BLOCK];
sdata[tid] = x[i];
__syncthreads();
// 归约在 sdata[] 上进行
```
**收益**: 利用 Shared Memory 的高带宽低延迟，避免反复访问 Global Memory。

### 版本 2: 消除 Warp Divergence

将条件 `tid % (2*s) == 0` 改为 `2 * s * tid < blockDim.x`：
```cpp
int index = 2 * s * tid;
if (index < blockDim.x)
    sdata[index] += sdata[index + s];
```
**原理**: 让前几个 Warp 全部进入计算分支，后几个 Warp 全部跳过。相同 Warp 内线程执行相同路径。

### 版本 3: 消除 Bank Conflict

将 Stride 从递增改为递减（从 blockDim/2 到 1）：
```cpp
for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s)
        sdata[tid] += sdata[tid + s];
    __syncthreads();
}
```
**原理**: 递减 Stride 时，相邻线程访问相邻地址，不会产生 Bank Conflict。

## Bank Conflict 详解

C500 Shared Memory 中，连续 4-byte 映射到 32 个 Bank（循环模式）。

- **无冲突**: 同一阶段 32 个线程访问 32 个不同 Bank
- **2-way 冲突**: 两个线程访问同一 Bank 的不同地址，分两批处理，带宽减半
- **广播**: 多线程访问同一地址时不产生冲突，硬件自动广播

一个 Warp 64 线程对 32-bit 数据访问分为两个阶段（每阶段 32 线程），需确保每阶段内无 Bank 冲突。

## Warp 编程原语

### C500 上 Warp Reduce

```cpp
template <unsigned int blockSize>
__device__ __forceinline__ float warpReduceSum(float sum) {
    if (blockSize >= 64) sum += __shfl_down_sync(0xffffffffffffffff, sum, 32);
    if (blockSize >= 32) sum += __shfl_down_sync(0xffffffffffffffff, sum, 16);
    if (blockSize >= 16) sum += __shfl_down_sync(0xffffffffffffffff, sum, 8);
    if (blockSize >=  8) sum += __shfl_down_sync(0xffffffffffffffff, sum, 4);
    if (blockSize >=  4) sum += __shfl_down_sync(0xffffffffffffffff, sum, 2);
    if (blockSize >=  2) sum += __shfl_down_sync(0xffffffffffffffff, sum, 1);
    return sum;
}
```

> C500 上 `__shfl_*` 延迟较大，推荐使用内置 `__warp_reduce_sum()`。

### 线程粗化

让每个线程处理更多数据（如 16 个元素），减少线程创建开销和提高数据复用：
```cpp
for (unsigned int s = 0; s < ELEMENT_PER_THREAD; s++)
    sdata[tid] += x[i + s * blockDim.x];
```

## 屋檐模型 (Roofline Model)

应用程序性能受限于两个上界：
1. **算力上限** (水平线): GPU 峰值计算能力
2. **带宽上限** (斜线): GPU-DRAM 带宽 × 计算访存比

![屋檐模型](figure/ch3/roofline.png)

### 计算访存比 (Arithmetic Intensity)

$$\text{AI} = \frac{\text{计算量 (FLOP)}}{\text{访存量 (Byte)}}$$

- **AI > 算力带宽比** → **算力受限** (Compute-Bound)
- **AI < 算力带宽比** → **带宽受限** (Memory-Bound)

Reduction 的 AI = 0.25 FLOP/Byte，远小于 C500 的算力带宽比 8.53 FLOP/Byte → **带宽受限**。

## 相关页面

- [C500 芯片架构](../hardware/c500-arch-overview.md)
- [SGEMM 性能建模与优化](../gemm/kernel-sgemm.md)
- [Kernel 优化技巧](../cuda_ops/kernel-optimization.md)
