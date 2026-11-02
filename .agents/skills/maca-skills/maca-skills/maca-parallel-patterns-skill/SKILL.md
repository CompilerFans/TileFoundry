---
name: maca-parallel-patterns
description: "Use when choosing an MXMACA kernel structure or parallel pattern, including reduction, scan, tiled compute, stencil reuse, gather-scatter, async-copy pipeline, persistent kernel, or wave specialization."
---

# MXMACA 并行模式指南

版本：v1.2（2026-06-29）

本技能是 `maca-kernel-dev-and-opt` 工作流下的结构选型卫星，只回答"这类问题该套什么并行结构"。不知道瓶颈在哪时交回主流程调用 `maca-kernel-profiling`；知道模式但要落地调优时交回主流程调用 `maca-kernel-optimization`。

## 本技能覆盖范围

- 模式选型决策树
- 每种模式的实现要点和伪代码骨架
- MXMACA 特定约束（wave=64、bank size、对齐）

## 本技能不覆盖

- Profiling / 瓶颈分析 → `maca-kernel-dev-and-opt` 编排 `maca-kernel-profiling`
- 通用 kernel 优化 → `maca-kernel-dev-and-opt` 编排 `maca-kernel-optimization`
- GEMM 专项优化 → `maca-gemm-optimization`
- CuTe tiled compute → `maca-cute`
- CUB reduce/scan 原语 → `maca-cub`

---

## 1. 模式选型决策树

```
问题特征
├── 每个元素独立 → Elementwise / Map
├── 多个元素聚合为一个值 → Reduction
├── 每个元素依赖前面元素的结果 → Prefix Scan
├── 数据分块 + 高复用 → Tiled Compute / GEMM
├── 邻域访问（卷积、stencil） → Stencil / Neighborhood
├── 不规则索引（稀疏、图） → Gather-Scatter
├── 搬运和计算可重叠 → Async-Copy Pipeline
├── 任务不均 / launch 成本高 → Persistent Kernel
└── 不同 wave 做不同任务 → Wave Specialization
```

---

## 2. Elementwise / Map

**特征**：每个输出元素独立计算，无数据依赖。

**实现要点**：
- 优先保证 coalesced 访存（连续线程访问连续地址）
- 在对齐和访问模式允许时，优先考虑 128/256-bit 向量化 load/store
- 融合相邻轻量操作（加、乘、激活函数）

**伪代码骨架**（需按 tilelang / C++ 当前版本编译验证）：
```cpp
// tilelang
with T.Kernel(T.ceildiv(N, block), threads=block) as bx:
    for i in T.Parallel(block):
        gi = bx * block + i
        if gi < N:
            C[gi] = op(A[gi], B[gi])

// C++ (MXMACA)
__global__ void elementwise(float* C, const float* A, const float* B, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}
```

**MXMACA 注意**：
- 向量化宽度：在当前资料和对齐条件允许时，优先从 128-bit 起步
- 对齐：确保数据地址对齐到向量宽度

---

## 3. Reduction

**特征**：多个元素聚合为一个值（sum、max、min）。

**实现要点**：
- 多级树形聚合：wave 内 → block 内 → 全局
- 不要直接全局 atomic
- wave 内用 `__shfl_xor_sync`（`maca-cub`）
- block 内用 shared memory 中间结果

**模式骨架**（block 级 reduction；具体 API 转到 `maca-cub` 验证）：
```cpp
// C++ (MXMACA, wave=64)
__device__ float warp_reduce_sum(float val) {
    for (int offset = 32; offset > 0; offset >>= 1)
        val += __shfl_xor_sync(0xFFFFFFFFFFFFFFFF, val, offset);
    return val;
}

__device__ float block_reduce_sum(float val) {
    __shared__ float shared[64];
    int warp_id = threadIdx.x / 64;
    int lane_id = threadIdx.x % 64;
    val = warp_reduce_sum(val);
    if (lane_id == 0) shared[warp_id] = val;
    __syncthreads();
    val = (threadIdx.x < blockDim.x / 64) ? shared[threadIdx.x] : 0;
    if (warp_id == 0) val = warp_reduce_sum(val);
    return val;
}
```

**tilelang 模式**：
```python
T.reduce_sum(src, dst, dim=-1, clear=True)
T.reduce_max(src, dst, dim=-1, clear=True)
```

**MXMACA 注意**：
- 当前资料里的 wave size 为 64，mask 使用 `uint64_t`；新架构需重新核对
- 详细 warp/block reduce 见 `maca-cub`

---

## 4. Prefix Scan

**特征**：每个输出依赖前面所有元素的聚合。

**实现要点**：
- 分层 scan：local scan → block aggregate → block offset
- wave 内用 `__shfl_up_sync`
- block 内用 shared memory

**代码骨架**（exclusive scan）：
```cpp
// C++ (MXMACA)
__device__ float warp_scan_exclusive(float val) {
    for (int offset = 1; offset < 64; offset <<= 1) {
        float n = __shfl_up_sync(0xFFFFFFFFFFFFFFFF, val, offset);
        if (threadIdx.x % 64 >= offset) val += n;
    }
    return val;
}
```

**tilelang 模式**：
```python
T.cumsum(input, output)
```

---

## 5. Tiled Compute / GEMM-like

**特征**：数据分块 + 高复用（矩阵乘、卷积）。

**实现要点**：
- 先定 tile 形状和复用路径，再看 block size
- shared memory staging + register tiling
- pipeline 双缓冲（`maca-kernel-optimization`）
- 警惕 bank conflict（padding / swizzle）

**代码骨架**（tilelang GEMM）：
```python
with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=256) as (bx, by):
    A_shared = T.alloc_shared((block_M, block_K), dtype)
    B_shared = T.alloc_shared((block_K, block_N), dtype)
    C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
    T.clear(C_local)
    for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
        T.copy(A[by*block_M, k*block_K], A_shared)
        T.copy(B[k*block_K, bx*block_N], B_shared)
        T.gemm(A_shared, B_shared, C_local)
    T.copy(C_local, C[by*block_M, bx*block_N])
```

**MXMACA 注意**：
- 当前资料里的 MMA 形状示例为 16x16x16
- 当前资料里的 warp size 为 64
- 详细 GEMM 优化见 `maca-gemm-optimization`

---

## 6. Stencil / Neighborhood Reuse

**特征**：每个输出依赖邻域元素（卷积、热扩散、图像处理）。

**实现要点**：
- shared memory 存储 halo + interior
- 边界分支多时，分离 interior / boundary
- 复用 shared 中的邻域数据

**代码骨架**（2D stencil）：
```cpp
// Shared memory 包含 halo
__shared__ float smem[BLOCK_Y + 2*RADIUS][BLOCK_X + 2*RADIUS];

// 加载 interior + halo
int tx = threadIdx.x, ty = threadIdx.y;
int gx = blockIdx.x * BLOCK_X + tx;
int gy = blockIdx.y * BLOCK_Y + ty;
smem[ty + RADIUS][tx + RADIUS] = input[gy * W + gx];
// 加载 halo（边界处理省略）...

__syncthreads();

// 计算 stencil
float sum = 0;
for (int dy = -RADIUS; dy <= RADIUS; dy++)
    for (int dx = -RADIUS; dx <= RADIUS; dx++)
        sum += smem[ty + RADIUS + dy][tx + RADIUS + dx] * kernel[dy+RADIUS][dx+RADIUS];
output[gy * W + gx] = sum;
```

**MXMACA 注意**：
- 当前资料暴露的是 4-byte bank 配置；以运行时查询和当前架构文档为准
- halo 加载需考虑边界 predication

---

## 7. Gather-Scatter / Irregular Access

**特征**：不规则索引（稀疏矩阵、图算法、embedding lookup）。

**实现要点**：
- 先判断能否重排为更规则布局
- 不能重排时：分桶、压缩、two-phase kernel
- 这类模式通常 memory-bound，不要先假设算力不足

**代码骨架**（gather）：
```cpp
// Phase 1: 重排/分桶
// Phase 2: 规则访问
int idx = gather_indices[threadIdx.x];
float val = input[idx];  // 不规则访问
```

---

## 8. Async-Copy Pipeline

**特征**：搬运和计算可重叠（GEMM mainloop、多阶段处理）。

**实现要点**：
- 双缓冲：当前 stage 计算时，next stage 搬运
- tilelang/C++ 具体 async-copy API 需转到 `maca-tilelang`、`maca-cpp-programming` 或当前 SDK 头文件验证
- 双缓冲提高 shared footprint，需和 occupancy 一起看

**伪代码骨架**（tilelang；具体 API 按当前版本验证）：
```python
bar = T.alloc_maca_barrier()
for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
    T.maca_async_copy(A[...], A_shared, barrier=bar)
    T.maca_async_copy(B[...], B_shared, barrier=bar)
    T.gemm(A_shared, B_shared, C_local, mbar=bar)
```

**MXMACA 注意**：
- async-copy fallback 和 barrier 语义以当前 backend/SDK 文档为准
- 详细 pipeline 优化见 `maca-kernel-optimization`

---

## 9. Persistent Kernel / Wave Specialization

**特征**：任务不均、launch 成本敏感、或需要稳定 SM 利用。

**Persistent Kernel**：
- kernel 不退出，循环处理多个 work item
- 减少 launch 开销
- 适合小任务 + 高 launch 频率场景

**Wave Specialization**：
- 不同 wave 做不同任务（producer / consumer）
- 用角色划分隐藏延迟

**伪代码骨架**（persistent；具体 API 需按当前 DSL/C++ 实现验证）：
```cpp
// tilelang
for work_id in persistent_work_loop(...):
    # 处理 work_id 对应的数据
    ...
```

**MXMACA 注意**：
- wave size = 64
- 先确认问题真的受 launch / scheduling 影响
- 详细 persistent kernel 见 `maca-parallel-patterns` reference

---

## 10. 公开 GPU 优化资料中的常见算子套路

| 算子类型 | 主要模式 | 关键点 |
|:---------|:---------|:-------|
| Elementwise / activation | Map | coalescing、向量化、融合 |
| Reduction | 多级 tree reduction | wave 内 → block 内 → 全局 |
| Prefix scan | 分层 scan | local → aggregate → offset |
| Transpose | Shared staging | 至少一侧连续、bank conflict |
| Stencil / conv | Shared + halo | halo 复用、边界分离 |
| Gather / scatter | 重排/分桶 | two-phase、局部化随机性 |
| Small-batch GEMM | Split-K / persistent | AP 覆盖率、launch 开销 |
| Epilogue-heavy GEMM | 融合 | bias/activation/scale 带宽主导 |

---

## 11. 输出模板

1. 问题形态
2. 推荐模式
3. 为什么是这个模式
4. 关键实现注意项
5. MXMACA 特定约束
6. 下一步回到哪个 skill 落地

---

## 相关技能分流

| 场景 | 转到 |
|:-----|:-----|
| Warp/block 级 reduce/scan 实现 | `maca-cub` |
| CuTe tiled compute | `maca-cute` |
| GEMM 专项优化 | `maca-gemm-optimization` |
| Pipeline / 同步优化 | `maca-kernel-dev-and-opt` 编排 `maca-kernel-optimization` |
| Profiling / 瓶颈分析 | `maca-kernel-dev-and-opt` 编排 `maca-kernel-profiling` |
| 跨 skill 优化工作流 | `maca-kernel-dev-and-opt` |
