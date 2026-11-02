---
name: maca-gemm-optimization
description: "Use when MXMACA matrix multiply (GEMM, matmul, bmm, batched GEMM, or GEMM-like attention/conv inner loop) is the chosen hotspot and needs performance strategy, mcBLAS comparison, tiling/blocking, epilogue, split-K, persistent-kernel, pipeline, or math-path decisions."
---

# MACA GEMM Optimization

版本：v1.2（2026-06-25）

本技能是 `maca-kernel-dev-and-opt` 工作流下的 **GEMM 专项卫星**。主流程先完成问题分类和测量；当问题被判定为 GEMM/batched GEMM 时，再进入本技能做结构设计、评审和调优。

它适合回答这几类问题：

- 这个 GEMM 现在处在什么阶段，下一步最该优化什么
- 如何把手写 tiled GEMM 迁到 CuTe 风格结构
- 为什么离 mcBLAS 还差很多，是数据流、流水、调度，还是 math path 不同
- 做 GEMM 代码 review 时应该先检查什么

它不替代：

- `maca-kernel-profiling`：当瓶颈位置还不清楚时，先做 profiling
- `maca-kernel-optimization`：当问题已知在一般 kernel 内，但不是 GEMM 专项时
- `maca-parallel-patterns`：当还在判断是不是 tiled compute / split-K / persistent 等模式问题时
- `maca-cpp-programming`：当需要严格按 MXMACA 文档核对 API、语义或页码时
- `maca-mx-smi`：当需要确认设备是否被其他任务占用，避免 benchmark 被环境干扰时
- `maca-cute`：当需要 CuTe 原语（TiledCopy/TiledMMA/Layout 代数）时
- `maca-cub`：当需要 CUB 原语（BlockReduce/BlockScan）时

## 1. 先判断当前 GEMM 阶段

优先把 kernel 分到下面之一：

- naive global-memory GEMM
- 只有 CTA tiling + shared memory
- 已有 register tiling
- 已经向量化，shared layout 基本健康
- 已有流水线 / double buffering
- 已做 split-K 或 persistent kernel
- 已走当前 SDK 暴露的矩阵计算路径（需用 headers、编译产物和 benchmark 证明）
- 已经用 CuTe 组织 copy / compute，但结构还不稳定

如果这一步说不清，后面的 block size、unroll、寄存器参数大概率是在盲调。

## 2. 先读哪份参考

- **总路线与分阶段目标**：读 `references/gemm-optimization-map.md`
- **CuTe 结构设计与迁移**：读 `references/cute-gemm-playbook.md`
- **MXMACA 平台红线**：读 `references/mxmaca-gemm-constraints.md`
- **做代码评审**：读 `references/gemm-review-checklist.md`

## 3. 先锁定 benchmark 口径，不先下结论

- **先用 `mx-smi` 观察目标 GPU 是否有其他进程、外部利用率或明显波动**；有干扰时先隔离环境，再谈谁更快。
- **必须明确计时口径**：host 侧 CPU 打点、`event elapsed time`、profiler 的 kernel/device 时间不能混用。
- **必须写清是否包含 launch、sync、memcpy、layout transform、epilogue/fusion 和 host 侧框架调度**。
- 对 us 级小 GEMM，CPU 侧 launch / 同步时间占比可能很高；这类场景默认优先用 event 或 profiler 的 device/kernel 时间分析 kernel 本体，再单独报告端到端 CPU 时间。
- 对比前固定 `M/N/K`、batch、dtype、accumulator 类型、layout、`transA/transB`、`alpha/beta`、stream，以及是否启用 autotune / graph / fusion。
- 库对比（默认 `mcBLAS`）或不同 kernel 对比前，先做足够 warm-up，避开首次初始化、启发式选择、autotune 和缓存建立成本。
- 必须说明迭代次数，并报告波动，至少给出 `min/avg/max` 或 `avg + stddev`；如果差异没有稳定超过波动范围，不宣称谁更快。
- **如果 benchmark 口径没交代清楚，本技能默认先补测量条件，再给优化建议。**

## 4. 先做瓶颈归因，不先扫参数

优先把问题分成下面几类：

- **global-memory traffic 问题**
- **shared-memory layout / bank conflict 问题**
- **register-pressure / spill 问题**
- **pipeline / latency-hiding 问题**
- **tile-count / scheduling 问题**
- **math path 不匹配问题**

对于“目标是对标 mcBLAS”的场景，最后一类特别重要：如果库实现走了更快的矩阵计算路径，而你的 kernel 仍是标量 FMA 路径，剩余差距往往不是小调参能补平的。是否接近库性能必须由同口径 benchmark 证明。

## 5. 优先级顺序

优先按这个顺序推进：

1. CTA tiling + shared-memory staging
2. register micro-tiling
3. global/shared copy 的 coalescing 与 vectorization
4. shared-memory layout 清理
5. async-copy + double buffering 流水线
6. split-K 或 persistent kernel
7. 当前 SDK 暴露的矩阵计算路径
8. 最后才看编译器参数或微调

如果顺序反了，通常会在局部细节上投入很多时间，但上限并没有变。

## 6. GEMM 结构分解：Prologue / Main Loop / Epilogue

一个完整的 GEMM kernel 分为三段，每段有不同的优化重点：

```
┌─────────────────────────────────────────────┐
│ Prologue（前处理）                            │
│ - 计算 CTA 坐标和边界                         │
│ - 加载第一批 K tile 到 shared memory          │
│ - 初始化 accumulator 为 0                     │
├─────────────────────────────────────────────┤
│ Main Loop（主循环）                           │
│ for k in K_tiles:                            │
│   - Global → Shared (copy A, B tile)         │
│   - Shared → Register (load fragment)        │
│   - MMA (gemm/mma 指令)                       │
│   - 累加到 accumulator                        │
├─────────────────────────────────────────────┤
│ Epilogue（后处理）                            │
│ - Accumulator 类型转换（FP32→FP16）            │
│ - 融合操作（bias/add/activation/scale）       │
│ - Register → Global (写回 C)                  │
└─────────────────────────────────────────────┘
```

### 6.1 Prologue 优化

**核心目标**：快速启动，不浪费时间在边界计算上。

```
优化方向：
- 将 M/N/K 边界计算提前到 kernel 外部（host 端预计算）
- 第一批 K tile 的加载与后续计算重叠（prefetch）
- accumulator 初始化用 T.clear()（编译器优化为向量零）

典型代码（tilelang）：
T.clear(C_local)  # 编译器优化为高效零初始化
```

### 6.2 Main Loop 优化

**核心目标**：最大化 MMA 利用率，隐藏 memory latency。

```
优化手段（按优先级）：
1. BK 大小：增大 BK 减少循环次数，但增加 shared memory
2. 流水线深度：num_stages 控制 global→shared 的重叠程度
3. 交错 LDS+MMA：当前 tile MMA 时，下一批数据已开始加载
4. barrier 优化：减少不必要的同步
5. 循环展开：编译器自动展开或手动 T.unroll

tilelang main loop 模式：
for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
    T.copy(A[...], A_shared)
    T.copy(B[...], B_shared)
    T.gemm(A_shared, B_shared, C_local)

MACA 异步 copy 模式（更高效）：
bar = T.alloc_maca_barrier()
for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
    T.maca_async_copy(A[...], A_shared, barrier=bar)
    T.maca_async_copy(B[...], B_shared, barrier=bar)
    T.gemm(A_shared, B_shared, C_local, mbar=bar)
```

### 6.3 Epilogue 优化

**核心目标**：高效写回，融合额外操作减少 kernel launch。

```
优化手段：
1. 类型转换与写回融合：FP32 accumulator → FP16 output 与 C store 合并
2. Bias 融合：C[i] = acc + bias[i] 写回时一步完成
3. Activation 融合：ReLU/GELU/SiLU 在写回时完成
4. Residual 融合：C[i] = acc + residual[i]
5. 向量化 store：128/256-bit 写回

tilelang epilogue 示例：
# bias + ReLU 融合写回
for i in T.serial(BM):
    for j in T.serial(BN):
        val = C_local[i, j] + bias[by * BM + i]
        C[by * BM + i, bx * BN + j] = T.if_then_else(val > 0, val, T.float16(0))
```

**Epilogue 性能陷阱**：
- epilogue 不是"最后才做"，它可能成为瓶颈
- 如果 epilogue 是 memory-bound，优化方向是减少写回量而非优化计算
- 融合越多操作，寄存器压力越大，需要平衡

### 6.4 各阶段优化检查清单

| 阶段 | 检查项 | 参考 skill |
|:-----|:-------|:-----------|
| Prologue | 边界计算是否在 host 预计算 | `maca-kernel-optimization` |
| Prologue | accumulator 初始化方式 | `maca-tilelang` |
| Main Loop | BK 大小是否匹配 MMA K 维 | `maca-gemm-optimization` |
| Main Loop | 流水线深度是否合适 | `maca-kernel-optimization` |
| Main Loop | 异步 copy 是否生效 | `maca-tilelang` (section 4) |
| Main Loop | kernel 内 barrier 同步是否必要 | `maca-kernel-optimization` / `maca-parallel-patterns` |
| Epilogue | 类型转换是否融合 | `maca-gemm-optimization` |
| Epilogue | bias/activation 是否融合 | `maca-gemm-optimization` |
| Epilogue | 写回是否向量化 | `maca-kernel-optimization` |

## 7. GEMM Layout 模式与内存布局

### 7.1 四种标准 GEMM 布局

GEMM `C = op(A) × op(B)` 中 `op()` 可以是原样（N）或转置（T），形成四种组合：

| 模式 | 含义 | 数学表达 | A 的访问模式 | B 的访问模式 |
|:-----|:-----|:---------|:------------|:------------|
| **NN** | A 不转置, B 不转置 | `C = A × B` | 取决于物理 layout、leading dimension 和线程映射 | 同左 |
| **NT** | A 不转置, B 转置 | `C = A × B^T` | 同左 | 同左 |
| **TN** | A 转置, B 不转置 | `C = A^T × B` | 同左 | 同左 |
| **TT** | A 转置, B 转置 | `C = A^T × B^T` | 同左 | 同左 |

**tilelang 中的表达**：
```python
# NN: C = A @ B
T.gemm(A, B, C)

# NT: C = A @ B^T（最常见，用于 Attention QK^T）
T.gemm(A, B, C, transpose_B=True)

# TN: C = A^T @ B
T.gemm(A, B, C, transpose_A=True)

# TT: C = A^T @ B^T
T.gemm(A, B, C, transpose_A=True, transpose_B=True)
```

### 7.2 内存布局与 Leading Dimension

```
Row-major: A[M, K], lda = K（行连续）
  A[m][k] → ptr + m * lda + k

Col-major: A[K, M], lda = K（列连续）
  A[k][m] → ptr + m * lda + k
```

**leading dimension (lda/ldb/ldc)** 是实际内存中相邻行/列之间的 stride，可能大于逻辑维度：
```python
# 实际分配比逻辑维度大（padding 对齐）
lda = K + padding  # leading dimension > K
```

**tilelang 中**：tilelang 默认 row-major，stride 由 `T.Tensor` 的 shape 和 dtype 自动推导。

### 7.3 Layout 对性能的影响

| 访问模式 | 对性能的影响 | 优化方向 |
|:---------|:------------|:---------|
| 线程映射下连续、对齐且合并的读写 | 全局事务质量好 | 优先保留 |
| 某一侧跨 stride 或列向访问导致事务碎片化 | 带宽利用低、load 指令/事务增多 | global→shared 阶段做重排、transpose 或 swizzle |
| 两侧都需要重排 | copy/staging 成本高 | 重新评估输入物理 layout、预转置或库调用 |

不要把 NN/NT/TN/TT 直接等同于固定的快慢排序；真正决定 coalescing 的是物理 layout、leading dimension、线程映射和 global→shared copy 方式。

### 7.4 Shared Memory 中的 Layout

无论 global layout 如何，shared memory 中应统一为 MMA 友好的 layout：

```python
# tilelang: A 在 shared 中 row-major
A_shared = T.alloc_shared((block_M, block_K), dtype)

# B 在 shared 中 row-major（即使 global 中是 col-major）
B_shared = T.alloc_shared((block_K, block_N), dtype)
```

**关键**：global→shared 的 copy 阶段处理 layout 转换，main loop 中只访问 shared memory。

---

## 8. CTA 利用率与 Split-K

### 8.1 CTA 覆盖率分析

```python
# 计算 CTA 总数
cta_m = ceildiv(M, BM)
cta_n = ceildiv(N, BN)
total_ctas = cta_m * cta_n

# 获取 AP 数量
num_aps = query_num_aps()

# AP 覆盖率
ap_coverage = total_ctas / num_aps
```

| 覆盖率 | 状态 | 影响 |
|:-------|:-----|:-----|
| < 1 | 严重不足 | 大量 AP 空闲，并行度极低 |
| 1-2 | 不足 | 有长尾效应，最后一个 wave 等待时间长 |
| 2-4 | 一般 | 可接受，但仍有优化空间 |
| > 4 | 良好 | AP 充分利用 |

### 8.2 何时使用 Split-K

当 `K` 很大而 `M×N` tile 总数不足时，沿 K 维拆分：

```
原始：1 个 CTA 处理完整的 K
Split-K=4：4 个 CTA 各处理 K/4，最后 atomic_add 归约
```

**适用条件**：
- `total_ctas < num_aps * 2`（CTA 不够覆盖 AP）
- `K` 很大（如 K=8192，M=N=1024）
- 瘦高矩阵（tall-skinny）或宽矮矩阵（wide-skinny）

**代价**：
- 需要 partial-result reduction（atomic_add 或第二遍 kernel）
- 可能需要额外 workspace

**tilelang split-K 示例**：
```python
with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), split_k) as (bx, by, sk):
    # 每个 CTA 处理 K/split_k 的一部分
    k_start = sk * (K // split_k)
    k_end = (sk + 1) * (K // split_k)
    for k in range(k_start, k_end, block_K):
        ...
    # atomic_add 写回（多个 CTA 贡献同一输出 tile）
```

### 8.3 Persistent Kernel

当 tile 数偏少、调度不均、或 grouped/irregular GEMM 让 host 端调度成本明显时：

```python
# tilelang persistent kernel
for work_id in persistent_work_loop(...):
    # 每个 CTA 循环处理多个 tile
    m_block = work_id % cta_m
    n_block = work_id // cta_m
    ...
```

**适用条件**：
- 小 batch / grouped GEMM（每个问题的 CTA 数很少）
- 需要减少 launch 开销
- 需要更均匀的 AP 负载

## 7. 按 shape 的优化方向

### 大方阵（M=N=K=4096+）

```
优先级：
1. CTA tiling（128×128×128 或更大）
2. register micro-tiling
3. vectorized copy（128-bit load）
4. bank conflict 清理（swizzle）
5. pipeline（2-4 stage）
6. 当前 SDK 暴露的矩阵计算路径（如 mctlass/CuTe MMA，需编译产物证明）
```

预期：CTA 数充足，主要优化 compute 利用率。

### 瘦高矩阵（M >> N，如 M=8192, N=128）

```
问题：CTA 沿 M 维很多，但沿 N 维只有 1 个
优先级：
1. 调整 tile shape（减小 BM，增大 BN）
2. 考虑 split-K（增加 N 维并行度）
3. 检查 epilogue bandwidth 是否主导
4. persistent kernel（减少 launch 开销）
```

### 宽矮矩阵（M << N，如 M=128, N=8192）

```
问题：与瘦高矩阵对称
优先级：
1. 调整 tile shape（增大 BM，减小 BN）
2. 考虑 split-K
3. 检查 C 写回是否 coalesced
```

### 大 K 矩阵（M=N=1024, K=65536）

```
问题：K 循环次数多，单 CTA 计算时间长
优先级：
1. 增大 BK（128 或更大）
2. pipeline 深度（3-4 stage）
3. split-K（增加 M×N 维并行度）
4. prefetch 优化
```

### 小矩阵（M=N=K=256）

```
问题：CTA 数少（4 个），AP 覆盖率低
优先级：
1. 减小 tile size（64×64）增加 CTA 数
2. persistent kernel（减少 launch 开销）
3. 考虑 batched GEMM 合并多个小 GEMM
```

### Grouped GEMM（MOE 等）

```
问题：每个 group 的 M 不同，负载不均
优先级：
1. persistent kernel（统一调度）
2. 按 group 大小排序（大 group 先执行）
3. 考虑 contiguous group（合并小 group）
```

## 9. CuTe 使用规则

把 CuTe 当作 **结构表达语言**，不要当作自动提速器。

用 CuTe 时，强制把设计拆成显式层次：

1. global tensors `A`、`B`、`C`
2. CTA tile shape `BM, BN, BK`
3. staging 后 `A/B` 的 shared-memory layout
4. thread 或 wave 的 partition
5. register fragment shape
6. mainloop copy primitive
7. compute primitive
8. 边界 tile 的 predication

如果这些层次里有任何一层还是隐式的，说明这个 CuTe 设计还没有收敛。

当用户要求补充 CuTe 写法或评审 CuTe GEMM 时，优先输出：

- shape / stride / layout 表，而不是只描述“用了 tile”
- `local_tile` 如何切出 CTA 视图
- `local_partition` 或 `TiledCopy` 如何分配线程工作
- A/B shared layout 为什么能支撑后续读取模式
- boundary predication 放在 global 读、shared 写、C 写回的哪一层
- 是否已经确认 `TiledMMA` 或专用矩阵路径在当前 MXMACA 环境可用

## 10. MXMACA 红线

- wave 级逻辑按 **64 线程**理解，优先用 `warpSize` 和 `tiled_partition<64>`
- `cooperative_groups::memcpy_async` 只有在 **global -> shared** 且满足 **16/8/4-byte 对齐**时才是真异步
- 当前 shared bank 配置只有 `mcSharedMemBankSizeFourByte`
- 不要引入 MXMACA 当前未暴露或未验证的平台专属调度、异步拷贝或矩阵指令路径
- 做任何性能对比前，先用 `mx-smi` 排除其他进程或环境负载干扰
- event / CPU / profiler kernel 时间不能混用，必须说明是否包含 launch / sync / memcpy / epilogue
- warm-up、迭代次数、波动范围不完整时，不要下“逼近库性能”或“优化有效”的结论

这些限制会直接影响 shared layout、向量化方式、流水深度和 wave 协作设计。

## 11. 代码评审优先级

做 GEMM code review 时，优先按下面顺序看：

1. 正确性与边界
2. 会卡住性能上限的结构问题
3. global/shared memory 访问问题
4. register / spill / pipeline 问题
5. 调度与 tile-count 问题
6. 最后才看 launch 参数、编译器开关和微调

## 12. Attention 类 GEMM 的维度映射

Attention 中的矩阵乘可分解为标准 GEMM：

### 11.1 标准 MHA

| 步骤 | GEMM M | GEMM N | GEMM K | 特点 |
|:-----|:-------|:-------|:-------|:-----|
| QK^T | seq_q | seq_kv | dim | 通常 seq >> dim，compute-bound |
| P@V | seq_q | dim | seq_kv | dim 较小（64-256），可能 memory-bound |

```
Q: (batch, heads, seq_q, dim)
K: (batch, heads, seq_kv, dim)
V: (batch, heads, seq_kv, dim)
QK^T: (seq_q, dim) @ (dim, seq_kv) → M=seq_q, N=seq_kv, K=dim
P@V:  (seq_q, seq_kv) @ (seq_kv, dim) → M=seq_q, N=dim, K=seq_kv
```

### 11.2 GQA（Grouped Query Attention）

```
Q: (batch, heads_q, seq_q, dim)   heads_q > heads_kv
K: (batch, heads_kv, seq_kv, dim)
每 heads_q/heads_kv 个 Q head 共享同一组 KV
```

优化：KV 加载到 shared memory 后被多个 Q head 复用。

### 11.3 MLA（DeepSeek Multi-head Latent Attention）

| 步骤 | GEMM M | GEMM N | GEMM K | 特点 |
|:-----|:-------|:-------|:-------|:-----|
| QK^T (nope) | seq_q | seq_kv | dim | 主 GEMM |
| QK^T (pe) | seq_q | seq_kv | pe_dim | pe_dim=64，小 K |
| P@V | seq_q | dim | seq_kv | dim=512 |

MLA 的 KV cache 已压缩（低秩分解），需解压后再做 GEMM。`heads` 是 batch 维度，不是 GEMM M 维度。

### 11.4 Flash Decoding

将 KV 拆分为 `num_split` 个 chunk 并行处理，最后归约。

### 11.5 优化方向

| 场景 | 瓶颈 | 优化方向 |
|:-----|:-----|:---------|
| 长序列 QK^T | compute-bound | 增大 tile、tensor core、pipeline |
| 短序列 QK^T | memory-bound | 减小 tile、优化 coalescing |
| P@V | memory-bound | dim 小，重点优化带宽 |
| GQA KV 复用 | shared memory | KV 一次加载多 head 消费 |
| MLA 双 GEMM | 两次独立 GEMM | 融合 nope + pe 部分 |
| Flash Decoding | split 归约 | atomic_add 或第二遍 kernel |

---

## 13. 输出要求

回答 GEMM 优化或评审问题时，按这个顺序输出：

1. benchmark 口径与环境健康度（含 `mx-smi` 占用检查、计时口径、是否包含 launch / sync / memcpy / epilogue、warm-up、迭代次数、波动）
2. 当前 kernel 阶段
3. 主要瓶颈假设
4. 最值得做的下一步优化
5. 需要改动的代码结构
6. CuTe 或非 CuTe 的实现建议
7. 按 shape 划分的验证矩阵
8. 仍可能落后于 mcBLAS 的原因

## 14. 优先引用

- `references/gemm-optimization-map.md`
- `references/cute-gemm-playbook.md`
- `references/mxmaca-gemm-constraints.md`
- `references/gemm-review-checklist.md`
- `maca-mx-smi`
- `maca-kernel-profiling`
- `maca-kernel-optimization`
- `maca-parallel-patterns`
- `maca-cpp-programming`
- `maca-cute`
- `maca-cub`
- `maca-mcblas-api`
- `maca-runtime-api`
