---
name: maca-cub
description: "Use when MXMACA work has narrowed to mcCUB, CUB-style reduction or scan primitives, wave-level shuffle reductions, BlockReduce, BlockScan, DeviceReduce, or __shfl_*_sync API lookup."
---

# MXMACA 归约与前缀和原语指南

版本：v1.2（2026-06-29）

本技能覆盖算子开发中最常用的归约与前缀和原语：
- **Warp 级**：`__shfl_xor_sync` 实现的 warp reduce/scan（最低开销）
- **Block 级**：CUB BlockReduce、BlockScan
- **Device 级**：CUB DeviceReduce

本技能是 `maca-kernel-dev-and-opt` 工作流下的原语查询卫星。端到端 kernel 开发、瓶颈归因、结构选型和优化闭环先由 `maca-kernel-dev-and-opt` 编排；只有问题已经收敛到 reduce/scan 或 mcCUB API 时才进入本技能。

## Primary reference

- `references/mccub_api_reference_cn_v05.txt`（mcCUB API，`rg` + `===== Page N =====` 页码标记）

## 本技能覆盖范围

- Warp reduce/scan（`__shfl_xor_sync` / `__shfl_up_sync`，wave=64）
- Block reduce/scan（CUB BlockReduce / BlockScan）
- 典型场景：Attention softmax、GEMM epilogue、stream compaction

## 本技能不覆盖

- CuTe 布局 / TiledMMA / TiledCopy → `maca-cute`
- DSL 级 kernel 编写 → `maca-tilelang` / `maca-triton`
- mcBLAS 库调用 → `maca-mcblas-api`
- 并行模式选择 → 由 `maca-kernel-dev-and-opt` 编排，必要时调用 `maca-parallel-patterns`

---

## 1. Warp 级归约与前缀和

Warp 级操作是最低开销的并行原语，使用 `__shfl_*_sync` 在 warp 内交换数据。MXMACA warp size = 64，mask 使用 `uint64_t`。下面的 full-mask 示例只适用于完整 wave=64 且 mask 中所有 lane 都 active 并执行同一条 intrinsic 的场景；partial wave、边界线程或逻辑 warp 必须构造正确 active mask，或优先使用 mcCUB 原语。

### 1.1 Warp Reduce

```cpp
// Full-wave 版本：要求 64 个 lane 都 active。
__device__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFFFFFFFFF, val, offset);
    }
    return val;
}

// Full-wave 版本：要求 64 个 lane 都 active。
__device__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFFFFFFFFF, val, offset));
    }
    return val;
}

// Full-wave 版本：要求 64 个 lane 都 active。
__device__ float warp_reduce_min(float val) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xFFFFFFFFFFFFFFFF, val, offset));
    }
    return val;
}
```

**MXMACA vs CUDA**：
- MXMACA：warp=64，完整 wave 才使用 mask=`0xFFFFFFFFFFFFFFFF`，循环从 offset=32 开始
- CUDA：warp=32，mask=`0xFFFFFFFF`，循环从 offset=16 开始

### 1.2 Warp Scan（前缀和）

```cpp
__device__ float warp_scan_inclusive(float val) {
    #pragma unroll
    for (int offset = 1; offset < 64; offset <<= 1) {
        float n = __shfl_up_sync(0xFFFFFFFFFFFFFFFF, val, offset);
        if (threadIdx.x % 64 >= offset) val += n;
    }
    return val;
}
```

同样要求完整 wave=64 active；边界不满 64 lane 时不要直接套用 full-mask scan。

### 1.3 Block 级归约（基于 Warp Reduce）

```cpp
__device__ float block_reduce_sum(float val) {
    __shared__ float shared[64];  // 每 warp 一个值
    int warp_id = threadIdx.x / 64;
    int lane_id = threadIdx.x % 64;

    // Full-wave 版本：要求 blockDim.x 是 64 的倍数，且所有 lane active。
    val = warp_reduce_sum(val);           // warp 内归约
    if (lane_id == 0) shared[warp_id] = val;
    __syncthreads();

    val = (threadIdx.x < blockDim.x / 64) ? shared[threadIdx.x] : 0;
    if (warp_id == 0) val = warp_reduce_sum(val);  // warp 间归约
    return val;
}
```

### 1.4 Warp Shuffle 函数

| 函数 | 用途 | MXMACA mask |
|:-----|:-----|:------------|
| `__shfl_xor_sync(mask, val, offset)` | XOR 交换（归约） | full-wave 时才用 `0xFFFFFFFFFFFFFFFF` |
| `__shfl_up_sync(mask, val, offset)` | 上移（前缀和） | full-wave 时才用 `0xFFFFFFFFFFFFFFFF` |
| `__shfl_down_sync(mask, val, offset)` | 下移 | full-wave 时才用 `0xFFFFFFFFFFFFFFFF` |
| `__shfl_sync(mask, val, src_lane)` | 直接读取 | full-wave 时才用 `0xFFFFFFFFFFFFFFFF` |

---

## 2. Block 级原语（CUB）

### BlockReduce

```cpp
#include <mcub/mcub.cuh>

typedef cub::BlockReduce<float, 256> BlockReduce;
__shared__ typename BlockReduce::TempStorage temp_storage;

float sum = BlockReduce(temp_storage).Sum(thread_data);
float max_val = BlockReduce(temp_storage).Reduce(thread_data, cub::Max());
```

### BlockScan

```cpp
typedef cub::BlockScan<float, 256> BlockScan;
__shared__ typename BlockScan::TempStorage temp_storage;

float prefix;
BlockScan(temp_storage).ExclusiveSum(thread_data, prefix);
BlockScan(temp_storage).InclusiveSum(thread_data, inclusive);
```

---

## 3. 典型使用场景

### Attention Softmax（Warp Reduce）

```cpp
float local_max = -INFINITY;
for (int j = ...; ...) local_max = fmaxf(local_max, score[j]);
float row_max = warp_reduce_max(local_max);

float local_sum = 0;
for (int j = ...; ...) {
    score[j] = expf(score[j] - row_max);
    local_sum += score[j];
}
float row_sum = warp_reduce_sum(local_sum);

for (int j = ...; ...) score[j] /= row_sum;
```

### GEMM + Bias + ReLU Epilogue（非 CUB 原语）

下面只是 epilogue 融合形态示意，不属于 mcCUB API。GEMM 主体或 epilogue 性能策略转 `maca-gemm-optimization`。

```cpp
for (int i = threadIdx.x; i < BM * BN; i += blockDim.x) {
    float val = smem_C[i] + bias[i % BN];
    val = fmaxf(val, 0.0f);
    out[i] = val;
}
```

### Stream Compaction（BlockScan）

```cpp
int flag = (predicate(item)) ? 1 : 0;
int offset;
BlockScan(temp_storage).ExclusiveSum(flag, offset);
if (flag) output[offset] = item;
```

---

## 4. mcCUB API 查询

`rg -n "关键词" references/mccub_api_reference_cn_v05.txt`（页码标记 `===== Page N =====`）

更多 mcCUB 原语（BlockRadixSort、BlockHistogram、DeviceRadixSort、DeviceSelect 等）→ 查 PDF 原文。

---

## 相关技能

| 场景 | 转到 |
|:-----|:-----|
| CuTe 布局/TiledMMA | `maca-cute` |
| DSL 级实现 | `maca-tilelang` / `maca-triton` |
| GEMM 专项优化 | `maca-gemm-optimization` |
| 并行模式选择 / 跨 skill 优化工作流 | `maca-kernel-dev-and-opt` |
