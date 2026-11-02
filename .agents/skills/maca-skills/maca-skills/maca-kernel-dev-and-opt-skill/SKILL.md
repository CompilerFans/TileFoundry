---
name: maca-kernel-dev-and-opt
description: "Use when starting or coordinating an MXMACA kernel/operator task whose implementation path, performance target, bottleneck, or stop/ship gate is not settled, especially when choosing between mcPyTorch/library, TileLang, mcTriton, CuTe/C++, mcCUB, profiling, or static diagnosis."
---

# MXMACA Kernel 开发与优化工作流

版本：v1.3（2026-07-06）

本技能是 MXMACA kernel/operator 开发与优化的第一入口和总路由。它负责把需求分析、算法分类、实现路径选择、profiling、静态诊断和验证计划串成一个可迭代工作流，并在合适的阶段把任务分发给对应的专项 skill。它只做主线编排和目标门控；当用户已明确要求 TileLang、mcTriton、CuTe、mcCUB、API 查询或 Kernel Doctor 的具体用法时，先进入对应专项 skill。它不替代具体优化 skill；最终能否部署或达成性能目标，必须由项目自己的正确性测试、benchmark 和 profiling 证据证明。

## 核心原则

- **先正确，再快速**：功能正确性永远优先于性能
- **先测量，再优化**：没有 profiling 数据不做优化决策
- **按目标停止**：每一层实现只要满足正确性、性能目标和集成约束，就进入交付评估；不要为了“更底层”而继续重写
- **先合适路径，再源码细节**：优先选择最短可验证路径；DSL 能解决时不手写源码，必须手写时才进入 C++/CuTe/内建指令
- **先大头，再细节**：先解决占比最大的瓶颈

---

## 参考流程

```
需求分析 → 算法设计 → 参考实现 → 选择最短候选路径（torch/调库 → DSL → MACA C/C++）
    → smoke 正确性验证 → 基线测量 → 目标门禁
    ├── 已达目标 → 多 shape 测试 → 回归测试 → 按当前实现层交付
    └── 未达目标 → 高层优化或升级到下一实现层 → 重新验证与测量
```

关键：这不是线性流程，而是**目标驱动的迭代循环**。候选实现进入调优前先做小尺寸正确性验证；每轮结构性优化后重新验证与测量。只要当前层实现满足目标，就停在当前层；只有目标未达成、集成约束不满足或路径证据表明结构错误时，才升级到更底层实现。

---

## Phase 0: 需求分析

**目标**：明确算子的数学定义、性能目标和约束条件。

### 0.1 明确算子定义

- 数学公式：`C = A @ B^T`、`O = softmax(Q @ K^T / sqrt(d)) @ V` 等
- 输入输出 shape：`(M, K) @ (K, N) -> (M, N)`
- 数据类型：FP16、BF16、INT8、FP32；若需求包含 FP8，先把它记录为待验证约束，不默认假设当前 backend 支持 FP8 MMA
- 是否有 scale/bias/mask 等附加参数
- 是否有特殊约束（causal mask、paged KV cache 等）

### 0.2 设定性能目标

- **对标对象**：mcBLAS、cuBLAS、现有实现、论文数据
- **目标指标**：TFLOPS（compute-bound）或 GB/s（memory-bound）
- **目标 shape 范围**：小（256）、中（4096）、大（16384+）
- **目标加速比**：相对 reference 的 speedup
- **停止门槛**：达标阈值、允许误差、必须覆盖的 shape、最大可接受回归
- **交付层级偏好**：优先停在 torch/mcPyTorch、DSL（tilelang/mcTriton）还是 MACA C/C++/CuTe 源码；若用户没指定，默认选择满足目标的最高层、最易维护实现

### 0.3 获取参考实现

```python
# PyTorch reference
def ref_program(A, B):
    return A @ B.T

# 或更复杂的算子
def ref_attention(Q, K, V, mask=None):
    attn = Q @ K.transpose(-2, -1) / math.sqrt(d)
    if mask is not None:
        attn = attn.masked_fill(mask == 0, float("-inf"))
    return torch.softmax(attn, dim=-1) @ V
```

### 0.4 输出

- 算子数学定义
- 性能目标（TFLOPS / GB/s / 加速比）
- 停止门槛和目标交付层级
- 参考实现代码
- 测试 shape 列表

---

## Phase 1: 算法本质分析

**目标**：判断算法的计算特征，选择最优实现路径。

### 1.1 算法分类

| 类型 | 特征 | 适合的实现方式 | 典型算子 |
|:-----|:-----|:--------------|:---------|
| **Tensor Core 密集型** | 大规模矩阵乘/卷积，FLOPS 极高 | `T.gemm` / `tl.dot` / CuTe TiledMMA | GEMM、Attention QK^T、Conv |
| **访存密集型** | 带宽受限，算术强度低 | 向量化 load/store + CUB BlockReduce | Elementwise、Reduce、Softmax |
| **混合型** | 部分 tensor core + 部分访存 | CuTe GEMM + CUB epilogue | FlashAttention、LayerNorm+GEMM |
| **不规则计算** | 条件分支多、数据依赖复杂 | scalar 操作为主 | TopK、Sort、Sparse |

**任务特征分析**：在选择实现路径前，先明确任务的计算特征：

| 特征 | 判断依据 | 优化重点 |
|:-----|:---------|:---------|
| 纯 vector 计算 | 无矩阵乘，全是 elementwise/reduce | 带宽优先，向量化 load/store，大位宽合并 |
| 纯 tensor core 计算 | `T.gemm`/`tl.dot` 占主导，K 维大 | 算力优先，MMA 利用率，tile shape |
| 混合计算 | 矩阵乘 + elementwise/reduce | 分别优化两条路径，关注中间结果写回 |

**实现路径选择**：
- **现有 PyTorch / mcPyTorch / torch.compile / 组合算子可覆盖** → torch/mcPyTorch 路径 (`maca-mcpytorch`)
- **标准库调用可覆盖** → mcBLAS / mcThrust / mcPyTorch (`maca-mcblas-api` / `maca-mcthrust-api` / `maca-mcpytorch`)
- **快速原型 / autotune / 可 dump 源码** → tilelang (`maca-tilelang`)
- **已有 Triton kernel 迁移或 mcTriton 路径** → mcTriton (`maca-triton`)
- **C++ 手写 / 需要手动控制布局与指令选择** → CuTe 原语或 MXMACA C++ (`maca-cute` / `maca-cpp-programming`)
- **归约/scan/排序** → CUB 原语 (`maca-cub`)

### 1.2 目标驱动实现阶梯

按可维护性从高到低推进，每层都要经过 correctness、目标 shape benchmark 和停止门禁：

| 层级 | 候选实现 | 进入条件 | 停止条件 | 继续向下的条件 |
|:-----|:---------|:---------|:---------|:---------------|
| **torch / 调库层** | PyTorch/mcPyTorch、mcBLAS、mcThrust、现有项目实现 | 现有 op 或库语义能覆盖需求 | 达到 Phase 0 性能目标和集成约束 | 缺少语义、layout/copy 开销过大、目标 shape 未达标 |
| **DSL 层** | tilelang、mcTriton | 需要自定义 kernel，但 DSL 能表达核心数据流 | 达到目标，源码/IR 检查确认 math path 和访存路径正确 | DSL 后端缺关键路径、autotune 后仍未达标、需要源码级控制 |
| **MACA C/C++ 层** | MXMACA C++、CuTe、mxcc builtin、dump 后源码维护 | 目标明确要求源码控制，或 DSL/调库证据证明达不到目标 | 达到目标并通过多 shape / 回归 / 资源检查 | 回到 Phase 1 换算法或拆分结构 |

不要跳过上层路径，除非 Phase 0 明确要求源码交付，或已有证据证明上层路径无法满足语义/性能/集成约束。

### 1.3 判断是否需要 Tensor Core

**需要 Tensor Core 的信号**：
- 算子核心是矩阵乘（`C = A @ B`）
- 数据类型是 FP16/BF16/INT8，或当前 backend 已用生成源码/编译产物证明支持的其他低精度矩阵类型
- 问题规模和算术强度足以摊薄搬运、launch 与同步开销（用目标 shape 测量确认）

**不需要 Tensor Core 的信号**：
- 主要是逐元素操作（加、乘、激活函数）
- 主要是归约操作（sum、max、softmax）
- 数据类型是 FP32 且不需要矩阵乘
- 问题规模小或不规则

### 1.4 MACA Tensor Core 约束

- MMA 主要形状：**16x16x16**，另有 16x16x32 变体
- Warp size = **64**（不是 32）
- 已验证常见 MMA 数据类型：FP16→FP32、BF16→FP32；其他类型必须以当前 backend、MMA atom、生成源码和正确性测试为准
- GEMM tile 的 M/N/K 相关维度通常按 16 的倍数起步；具体约束以当前 backend、MMA atom 和生成源码为准

### 1.5 Roofline 与并发预判

```python
# 算术强度 = FLOPS / Bytes
flops = 2 * M * N * K  # GEMM
bytes = (M * K + K * N + M * N) * dtype_bytes
arithmetic_intensity = flops / bytes

# 查询设备峰值（从设备规格、项目基线或当前版本可用的 tilelang carver 获取）
# mx-smi 用于确认设备型号、状态和干扰，不把瞬时利用率当理论峰值。
peak_tflops = get_peak_tflops()
peak_bw = get_peak_bandwidth()
ridge_point = peak_tflops * 1e3 / peak_bw  # FLOPS/Byte

if arithmetic_intensity < ridge_point:
    roofline_bottleneck = "memory-bound"  # 优化带宽
else:
    roofline_bottleneck = "compute-bound"  # 优化 Tensor Core 利用率

# 并发信号来自 grid 估算、设备 AP 数、timeline 或 profiler。
secondary_bottleneck = None
if total_blocks < num_aps or tail_wave_utilization_low or launch_gap_dominates:
    secondary_bottleneck = "latency-bound"
```

Roofline 只能做 memory-bound / compute-bound 的第一层预判；latency-bound 是并发、尾波、launch gap 或等待类信号的补充标记，不覆盖第一层 roofline 结论。后续在 Phase 3 用 AP 覆盖率、occupancy、timeline 和 profiler 证据确认主导瓶颈。

**C500 参考参数**：
- 带宽：1.8 TB/s
- INT8 算力：480 TFLOPS
- BF16/FP16 算力：240 TFLOPS
- Ridge point（FP16）：240 TFLOPS / 1.8 TB/s ≈ 133 FLOPs/byte
- Ridge point（INT8）：480 TFLOPS / 1.8 TB/s ≈ 267 FLOPs/byte

**先测上限，再优化**：
1. **带宽瓶颈**：先只读数据（不加计算逻辑），测数据带宽是否达到峰值
2. **算力瓶颈**：先只跑 MMA 逻辑（不加访存），测算力是否达到峰值
3. **混合**：在带宽和算力分别接近峰值后，再组合测试
4. 这些 microbench 是候选 kernel 之外的上限实验；候选实现进入性能调优前必须先通过 smoke correctness

### 1.6 输出

- 算法分类结论
- 瓶颈预判（memory-bound / compute-bound / latency-bound）
- 实现路径建议
- 当前候选层级与停止门槛（torch/调库、DSL、MACA C/C++）
- Kernel 结构建议（GEMM / Attention / Elementwise / 混合）

---

## Phase 2: 首版实现路径落地

**目标**：按 Phase 1 选定路径实现一个可验证 baseline。路径可以是 DSL、C++/CuTe、CUB 原语、库调用或框架集成，不强制都先写 DSL。

### 2.1 选择首版实现路径

| 场景 | 推荐路径 | 后续 skill |
|:-----|:---------|:-----|
| 现有 PyTorch/mcPyTorch 组合已覆盖语义 | torch / mcPyTorch | `maca-mcpytorch` |
| 标准 BLAS / STL 并行算法可覆盖 | 调库 | `maca-mcblas-api` / `maca-mcthrust-api` |
| GEMM / Attention / 已有 tilelang 模式 | tilelang | `maca-tilelang` |
| 已有 Triton kernel 迁移 | mcTriton | `maca-triton` |
| reduce / scan / prefix / block primitive | mcCUB | `maca-cub` |
| C++ 手写 / CuTe 结构落地 | CuTe / MXMACA C++ | `maca-cute` / `maca-cpp-programming` |

### 2.2 实现步骤

1. 进入对应 satellite skill，按当前路径实现最小 baseline。
2. 先用小尺寸或项目指定 smoke shape 验证正确性。
3. 对比 Phase 0 的参考实现；tilelang 场景可用 `profiler.assert_allclose(ref_program)`。
4. 记录 baseline latency，并写清计时口径、shape、dtype、layout、是否包含 memcpy/launch/sync。
5. 立刻执行目标门禁：若当前层满足 Phase 0 停止门槛，跳到 Phase 6，不继续下钻。

### 2.3 每层停止门禁

| 当前层 | 必须验证 | 达标后停止为 | 不达标时下一步 |
|:-------|:---------|:-------------|:---------------|
| torch / mcPyTorch / 调库 | correctness、目标 shape latency、copy/layout/host 开销 | torch/调库交付版本 | 调整调用方式；仍不达标再进 DSL |
| DSL（tilelang/mcTriton） | correctness、目标 shape latency、源码/IR 中 math path 和访存路径 | DSL 交付版本 | autotune/结构优化；仍不达标或路径缺失再进 MACA C/C++ |
| MACA C/C++/CuTe | correctness、目标 shape latency、mxcc 资源、doctor/profiling 证据 | MACA C/C++ 交付版本 | 回 Phase 1 换算法/拆分 kernel |

### 2.4 DSL 常见实现模式

以下只适用于 tilelang 路径；CuTe/CUB/调库路径进入对应 satellite。

**GEMM 模式**：
```python
@tilelang.jit(out_idx=[-1])
def matmul(M, N, K, block_M=128, block_N=128, block_K=128, ...):
    @T.prim_func
    def kernel(A, B, C):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=256) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])
    return kernel
```

**Attention 模式**：
```python
# QK^T + softmax + P@V
# 使用 T.gemm(transpose_B=True) 计算 QK^T
# 使用 T.reduce_max + T.reduce_sum 实现 online softmax
# 使用 T.gemm 计算 P@V
```

### 2.5 输出

- 功能正确的 baseline 实现（kernel 代码、库调用封装或框架集成代码）
- 小尺寸正确性验证通过
- Baseline latency 数据
- 当前实现层级和停止门禁判定（继续 / 停止于 torch / 停止于 DSL / 停止于 MACA C/C++）

---

## Phase 3: 基线测量与瓶颈分析

**目标**：量化当前性能，确定瓶颈类型和优化方向。

### 3.1 性能指标计算公式

#### TFLOPS 计算（按算子类型）

**GEMM**：
```python
# C = A @ B, A: (M, K), B: (K, N), C: (M, N)
flops = 2 * M * N * K          # 乘加各一次
tflops = flops / latency_ms / 1e9
```

**Batched GEMM**：
```python
flops = 2 * batch * M * N * K
tflops = flops / latency_ms / 1e9
```

**Attention（QK^T + P@V）**：
```python
# Q: (batch, heads, seq_q, dim), K: (batch, heads, seq_kv, dim), V: (batch, heads, seq_kv, dim)
flops_qk = 2 * batch * heads * seq_q * seq_kv * dim    # QK^T
flops_pv = 2 * batch * heads * seq_q * dim * seq_kv    # P@V
flops_softmax = 3 * batch * heads * seq_q * seq_kv      # exp + sum + div（近似）
flops = flops_qk + flops_pv + flops_softmax
tflops = flops / latency_ms / 1e9
```

**Convolution（im2col 后 GEMM）**：
```python
# 输出 shape: (N, C_out, H_out, W_out), kernel: (C_out, C_in, KH, KW)
flops = 2 * N * C_out * H_out * W_out * C_in * KH * KW
tflops = flops / latency_ms / 1e9
```

**Elementwise**：
```python
# 不用 TFLOPS，用带宽
bytes = (input_elements + output_elements) * dtype_bytes
bandwidth_gb_s = bytes / latency_ms / 1e6
```

**Reduce**：
```python
# 归约操作主要是访存
bytes = input_elements * dtype_bytes + output_elements * dtype_bytes
bandwidth_gb_s = bytes / latency_ms / 1e6
```

#### 带宽计算

```python
# 总读写字节数
bytes_read = input_elements * dtype_bytes
bytes_write = output_elements * dtype_bytes
bytes_total = bytes_read + bytes_write

# 带宽（latency 单位 ms）
bandwidth_gb_s = bytes_total / latency_ms / 1e6

# dtype_bytes 参考
# FP16/BF16: 2, FP32: 4, FP8: 1, INT8: 1, INT4: 0.5
```

### 3.2 瓶颈分类方法

#### Roofline + 并发模型

```python
# 1. 计算算术强度
arithmetic_intensity = flops / bytes_total  # FLOPS/Byte

# 2. 获取硬件峰值（设备规格、项目基线或当前版本可用的 tilelang carver；不同设备不同）
peak_tflops = query_device_peak_tflops()
peak_bw = query_device_peak_bandwidth()

# 3. 计算拐点
ridge_point = peak_tflops * 1e3 / peak_bw  # FLOPS/Byte

# 4. 第一层判断：Roofline 区分 memory / compute
if arithmetic_intensity < ridge_point:
    roofline_bottleneck = "memory-bound"
    # 实际带宽 = bytes_total / latency_ms / 1e6
    # 带宽利用率 = 实际带宽 / peak_bw
else:
    roofline_bottleneck = "compute-bound"
    # 实际 TFLOPS = flops / latency_ms / 1e9
    # 计算利用率 = 实际 TFLOPS / peak_tflops

# 5. 第二层判断：并发、尾波、launch gap 是补充标记
secondary_bottleneck = None
if total_blocks < num_aps or tail_wave_utilization_low or launch_gap_dominates:
    secondary_bottleneck = "latency-bound"
```

#### 瓶颈类型详解

| 瓶颈类型 | 信号 | 量化指标 | 优化方向 | 参考 skill |
|:---------|:-----|:---------|:---------|:-----------|
| **Memory-bound** | 带宽利用率低、算术强度低 | 与设备峰值/项目基线对比 | swizzle、async copy、向量化 load | `maca-kernel-optimization` |
| **Compute-bound** | TFLOPS 低、MMA 利用率低 | 与设备峰值/项目基线对比 | tile shape、warp policy、流水线 | `maca-gemm-optimization` |
| **Latency-bound** | 并发不足、stall 多 | SM/AP 占用率低 | 更多 block、减少 kernel 内同步、persistent kernel | `maca-parallel-patterns` |
| **Kernel sync-bound** | kernel 内 barrier 开销大 | barrier 时间占比高 | 减少 `__syncthreads` / block 内 barrier、调整 pipeline | `maca-kernel-optimization` / `maca-parallel-patterns` |
| **Runtime sync-bound** | host 侧串行化、stream 等待、全局同步 | timeline 中 kernel 间 gap 或 memcpy/sync 占比高 | stream/event 编排、减少 `mcDeviceSynchronize` | `maca-runtime-optimization` |

### 3.3 AP 占用与长尾分析

#### AP（对应 CUDA 的 SM）覆盖率与长尾效应

**C500 有 104 个 AP**。block 数量选择需考虑 AP 利用率：

```python
# 计算 block 总数
grid_x = ceildiv(N, block_N)
grid_y = ceildiv(M, block_M)
total_blocks = grid_x * grid_y

# 获取 AP 数量
num_aps = 104  # C500

# AP 覆盖率
ap_coverage = total_blocks / num_aps
```

**Block 数量选择原则**：

| total_blocks | 最后一波 AP 利用率 | 建议 |
|:-------------|:------------------|:-----|
| 104 | 100%（刚好 1 波） | OK，但无 latency hiding |
| 128 | 24/104 = 23% AP 工作，77% AP 空闲 | 差：尾波浪费 80 个 AP |
| 208 | 100%（2 波） | 好 |
| 256 | 尾波 48/104 = 46% AP 工作，54% AP 空闲 | 可接受 |
| 512 | 100%（约 5 波） | 好 |

**关键原则**：block 数量应是 AP 数的整数倍（104、208、312、416...），或足够大（> 4×AP）使长尾可忽略。

**长尾效应**：
```
AP0:  ████████████████████  (block 0-3)
AP1:  ████████████████████  (block 4-7)
...
AP103: ████████████████████████████████  (最后一批 block 较慢)
       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
       这段时间所有 AP 都在等最后一批完成
```

**长尾原因**：
- 最后一批 block 的 tile 不满（需要 padding 或 boundary check）
- 不同 block 的 K 维迭代次数不同
- 不同 block 的 shared memory 分配不同

**缓解方法**：
- 选择 block 数为 AP 数的整数倍
- 增加 block 总数（减小 tile size）
- 使用 persistent kernel（`T.Persistent`）
- 确保 tile 对齐，减少 boundary check

#### 向量化读写与计算平衡

在程序计算量充实的情况下，要让一个 wave 的读取数据量和计算量之间保持合理的比例：

**原则**：
- 使用大位宽向量化 load/store（如 float4 = 128-bit），减少 instruction transaction 数量
- 让一个 wave 或一个 block 在启动开销大代价下，保持足够的数据加载和计算量
- 不要让 wave 很快结束，产生很大的 wave/thread generation 开销和 block 启动开销

**示例**：
```python
# 差：每个线程只处理 1 个 float，wave 很快结束
for i in T.Parallel(threads):
    C[i] = A[i] + B[i]

# 好：每个线程处理 4 个 float（float4 向量化），wave 工作量更饱满
for i, j in T.Parallel(threads, 4):
    offsets = bx * threads * 4 + i * 4
    C[offsets + j] = A[offsets + j] + B[offsets + j]
```

#### AP 利用率不足时的 Split 策略

当算法导致 block 数量较小时（如只用 28 个 AP），AP/CTA 利用率不足，需要考虑 split 任务：

```python
# 场景：M=256, N=256, block_M=128, block_N=128 → 只有 4 个 block，远少于 104 个 AP

# 方案 1：Split-K（拆分 K 维，增加 block 数）
# 将 K 维拆分到 split_k 个 block，用 atomic_add 归约
with T.Kernel(ceildiv(N, BN), ceildiv(M, BM), split_k, threads=128) as (bx, by, bz):
    # 每个 block 处理 K/split_k 的一部分
    for k in T.Pipelined(...):
        T.gemm(A_shared, B_shared, C_local)
    for i, j in T.Parallel(BM, BN):
        T.atomic_add(C[...], C_local[i, j])

# 方案 2：两阶段 kernel（split + combine）
# Phase 1：多个 block 各计算部分结果，写到 global
# Phase 2：一个 kernel 归约所有部分结果
```

**选择依据**：
- Split-K：简单，但 atomic_add 有竞争开销
- 两阶段 kernel：无 atomic 竞争，但多一次 kernel 启动和 global 读写

#### Occupancy 分析

```python
# 理论 occupancy = 同时驻留 block 数 / 最大 block 数
# 受以下因素限制：
# 1. Shared memory per block vs total shared memory per AP
# 2. Registers per thread vs total registers per AP
# 3. Threads per block vs max threads per AP

# Shared memory 限制
shared_per_block = block_M * block_K * dtype_bytes + block_K * block_N * dtype_bytes
max_shared_per_ap = query_shared_memory_per_ap()
blocks_by_shared = max_shared_per_ap // shared_per_block

# 寄存器限制（粗略估计）
regs_per_thread = query_regs_per_thread_from_compiler_output()
max_regs_per_ap = query_registers_per_ap()
threads_per_block = 256
blocks_by_regs = max_regs_per_ap // (regs_per_thread * threads_per_block)

# 实际 occupancy 还受硬件 block 上限等因素影响；用设备查询或工具输出填入
max_blocks_per_ap = min(blocks_by_shared, blocks_by_regs, query_max_blocks_per_ap())
occupancy = max_blocks_per_ap / query_max_blocks_per_ap()
```

**Occupancy 不是越高越好**：
- 高 occupancy = 更多 block 隐藏 latency，但每个 block 的寄存器/shared memory 更少
- 低 occupancy = 每个 block 资源更多，可能单 block 更快
- 最优 occupancy 取决于瓶颈类型：
  - Memory-bound：高 occupancy 有助于隐藏 memory latency
  - Compute-bound：低 occupancy + 更多寄存器可能更好

### 3.4 源码检查

```python
src = kernel.get_kernel_source()
checks = {
    "MMA 指令": "MACA_16x16x16" in src,
    "Async copy": "memcpy_async" in src,
    "向量 load": any(f"ld.global.v{i}" in src for i in [4, 8]),
    "Shared memory": "extern __shared__" in src,
    "Swizzle": "swizzle" in src,
    "Barrier": "barrier" in src,
}
for name, ok in checks.items():
    print(f"  {name}: {'OK' if ok else 'MISSING'}")
```

### 3.5 综合分析报告模板

按以下结构输出分析报告，用实际测量值填充：

```
=== 性能分析报告 ===
算子: <算子类型> (M=<M>, N=<N>, K=<K>, <dtype>)
目标: <目标 TFLOPS 或 GB/s>

[计时结果]
  Latency: <X.XXX> ms
  TFLOPS: <X.X>（compute-bound 算子）或 带宽: <X.X> GB/s（memory-bound 算子）

[Roofline / 并发分析]
  FLOPS: <X.X>G
  Bytes: <X.X>M
  算术强度: <X.X> FLOPS/Byte
  拐点: <X.X> FLOPS/Byte（= peak_tflops * 1e3 / peak_bw）
  Roofline 结论: <memory-bound / compute-bound>
  补充标记: <none / latency-bound>
  利用率: <X.X>%

[AP 分析]
  Block 数: <N> (<grid_x> x <grid_y>)
  AP 数: <num_aps>
  AP 覆盖率: <X.X>x（< 1 = 不足, 1-2 = 低, > 2 = OK）

[Occupancy 分析]
  Shared memory/block: <X> KB
  限制因素: <shared memory / registers / threads>
  理论 occupancy: <XX>%

[源码检查]
  MMA 指令: <OK / MISSING>
  Async copy: <OK / MISSING>
  向量 load: <OK / MISSING>
  Swizzle: <OK / MISSING>

[下一步]
  1. <最高优先级修复项>
  2. <次优先级优化项>
  3. 目标: 从 <当前> → <目标>
```

### 3.6 决策点

```
基线测量结果
├── torch/调库层已达目标 → Phase 6（以 torch/调库版本交付评估）
├── DSL 层已达目标 → Phase 6（以 tilelang/mcTriton 版本交付评估）
├── MACA C/C++ 层已达目标 → Phase 6（以源码版本交付评估）
├── 差距小且结构正确 → Phase 4（高层参数 / autotune / 调用方式优化）
├── 差距明显且源码检查有问题 → Phase 4 + Phase 5（高层结构 + 源码优化）
├── 差距极大或 math path 不匹配 → 回到 Phase 1（换算法或 kernel 结构）
├── 源码检查有 MISSING → 先修复 DSL 代码，重新生成
├── AP 覆盖率低于项目基线 → 增加 block 数或减小 tile size
├── Occupancy 被 shared/register 明确限制 → 减少 shared memory 或寄存器用量
└── 长尾明显 → 考虑 persistent kernel 或调整 tile 对齐
```

### 3.7 输出

- Latency、TFLOPS、带宽数据
- Roofline 结论（memory-bound / compute-bound）和并发补充标记（none / latency-bound）
- AP 覆盖率和长尾分析
- Occupancy 分析
- 源码检查报告
- 综合分析报告
- 下一步决策

---

## Phase 4: 高层/DSL 级优化

**目标**：优先在当前实现路径的高层接口调整参数和结构。DSL 路径做 tilelang/triton autotune；CuTe/CUB/调库路径分别调整模板参数、primitive 组合或库调用口径。

### 4.1 优化优先级

按优先级从高到低：

1. **Tile size 调参**（通常效果最大）
   - 用 autotune 搜索最优 block_M/N/K
   - MACA 默认起点：`block_M=128, block_N=128, block_K=128, threads=256`

2. **流水线深度**
   - MACA 上尝试 `num_stages=0/1/2`
   - `num_stages=0` + `maca_async_copy` 可能优于 `T.Pipelined`

3. **Swizzle**
   - `T.use_swizzle(panel_size=10, enable=True)`
   - 改善 L2 cache locality

4. **Warp policy**
   - tilelang 用 `T.GemmWarpPolicy.FullRow` / `FullCol` / `Square`
   - 根据 tile shape 选择

5. **线程数**
   - 128 vs 256
   - 256 = 4 warps × 64 threads（MACA 推荐）

### 4.2 Autotune

```python
# autotune 流程见 maca-tilelang Part B / B2；先用手动配置空间完成 correctness + latency 验证
result = run_autotune(M, N, K, configs=manual_configs)
print(f"Best config: {result.config}")
```

### 4.3 迭代策略

```
高层优化循环：
1. 搜索路径参数或 autotune → 得到最优配置
2. 测量 latency → 对比目标
3. 源码/调用路径检查 → 确认 math path、gemm/MMA/intrin 路径或库调用符合预期
4. 已达目标 → 停在当前实现层，进入 Phase 6
5. 未达目标但结构正确 → 继续高层参数/结构搜索
6. 未达目标且证据表明需要源码级控制 → 进入 Phase 5
```

### 4.4 输出

- 优化后的高层实现代码或配置
- Autotune 最优配置
- 优化前后 latency 对比

---

## Phase 5: 源码级优化

**目标**：对生成的 MACA 源码进行深度优化。

### 5.1 maca-kernel-doctor 静态诊断

使用 `maca-kernel-doctor` 检查：
- 寄存器压力
- Shared memory 使用量
- Occupancy 预测
- Block size 风险
- Launch bounds 问题

### 5.2 源码修改策略

1. **Dump 源码**：`debug_root_path` 或 `get_kernel_source()`
2. **分析热点**：用 `maca-kernel-profiling` 定位
3. **访存模式分析**（详见 `maca-kernel-optimization` Section 5.1）：
   - **向量化合并**：确保 128B cacheline 不 partial read/write，优先使用 128-bit load/store
   - **读写连续性**：当读写无法同时连续时，**优先保证写连续**，读侧通过 smem staging 补偿
   - **大位宽合并**：减少 instruction transaction 数量，降低指令队列堵塞风险
   - **随机读写分析**：
     - 随机写 → smem 中转后连续写 global
     - 随机读 → 连续读 global 到 smem，再从 smem 随机读
     - 大量随机 → 启动大量 block（1 wave 多 block），分散长 latency 压力
   - **地址对齐**：global load/store 对齐到访问宽度，smem 对齐到 4-byte
4. **修改源码**：
   - 调整 shared memory 布局（bank conflict 消除）
   - 修改向量化 load/store 宽度
   - 手动优化 barrier 位置
   - 尝试 BSM 直传 (`__builtin_mxc_ldg_b128_bsm_predicator`)
   - 调整寄存器分配
5. **重新编译**：`mxcc -c modified.c -o modified.o <current-arch-options>`，架构/目标选项先用当前 SDK 的 `mxcc --help` 核对

### 5.3 源码注入回 tilelang

```python
with open("optimized_kernel.c") as f:
    optimized_src = f.read()

@tilelang.jit(out_idx=[-1])
def my_kernel(...):
    @T.prim_func
    def kernel(...):
        with T.Kernel(...) as (bx, by):
            T.import_source(optimized_src)
            ...
```

### 5.4 迭代策略

```
源码优化循环：
1. maca-kernel-doctor 诊断 → 得到问题列表
2. 按严重程度排序 → 先解决影响最大的问题
3. 修改源码 → 重新编译
4. 测量 latency → 对比目标
5. 已达目标 → 停在 MACA C/C++/源码版本，进入 Phase 6
6. 仍有差距 → 继续诊断；若差距来自算法结构，回 Phase 1
```

### 5.5 输出

- 优化后的 MACA 源码
- maca-kernel-doctor 诊断报告
- 源码级优化前后对比

---

## Phase 6: 验证与交付评估

### 6.1 正确性验证

```python
profiler.assert_allclose(ref_program, atol=1e-2, rtol=1e-2)
```

### 6.2 多 shape 性能测试

```python
shapes = [(256, 256, 256), (1024, 1024, 1024), (4096, 4096, 4096), (8192, 8192, 8192)]
for M, N, K in shapes:
    kernel = matmul(M, N, K, **config)
    profiler = kernel.get_profiler()
    latency = profiler.do_bench(backend="event")
    tflops = 2 * M * N * K / latency / 1e9
    print(f"M={M}: {latency:.3f} ms, {tflops:.1f} TFLOPS")
```

### 6.3 回归测试

- 保存 baseline 性能数据
- 后续修改后对比，确保不退化
- CSV 输出 + 项目本地对比脚本或人工检查

### 6.4 集成选项

| 选项 | 适用场景 | 优点 | 缺点 |
|:-----|:---------|:-----|:-----|
| 保留 torch / mcPyTorch / 调库实现 | 已达到目标，且框架集成/维护优先 | 最易维护，测试和部署成本低 | 可控性有限 |
| 直接使用 tilelang 编译的 kernel | DSL 层面已足够优化 | 简单，自动管理 | 无法做源码级修改 |
| 直接使用 mcTriton kernel | 已有 Triton 路径达标或便于迁移 | Python 侧集成直接，autotune 成熟 | 受当前 mcTriton backend 支持范围限制 |
| 使用 dump 的 MACA 源码独立编译 | 需要源码级修改 | 完全控制 | 需要维护编译脚本 |
| 注入优化源码回 tilelang | 保持 DSL 接口 | 兼顾灵活性和控制力 | 注入点有限 |
| 集成到外部 GEMM 框架 | 作为兼容 API | 复用目标项目测试 | 以目标项目文档和 CI 为准 |

### 6.5 交付停止声明

交付记录必须明确当前停在哪一层，以及为什么不继续下钻：

```text
交付层级: <torch/调库 | DSL | MACA C/C++>
停止理由: <已达到 Phase 0 性能目标 / 用户要求该层交付 / 更底层收益不足>
正确性: <shape 列表 + atol/rtol>
性能: <目标 shape latency/TFLOPS/GB/s + 对标>
后续风险: <未覆盖 shape / dtype / layout / backend 限制>
```

---

## 典型优化场景示例

以下示例展示优化流程的记录方式。百分比必须来自项目自己的 benchmark，不能沿用模板值。

### 停止层级示例

| 目标达成位置 | 停止动作 | 交付版本 |
|:-------------|:---------|:---------|
| torch / mcPyTorch / 调库层达标 | 不进入 DSL；做多 shape 与回归验证 | torch/调库封装 |
| tilelang / mcTriton 层达标 | 不 dump 源码长期维护；做 DSL kernel 集成验证 | DSL kernel |
| MACA C/C++ / CuTe 层达标 | 保留源码、编译脚本、资源报告和回归基线 | MACA C/C++ 源码 |

### 场景 1: GEMM 优化（从 baseline 到对标 mcBLAS）

```
Phase 0: 需求 → FP16 GEMM, M=N=K=4096, 目标是对标 mcBLAS；是否接近需由同口径 benchmark 证明
Phase 1: 算法 → Tensor Core 密集型, compute-bound
Phase 2: 实现 → tilelang GEMM, threads=128, block=64x64x32
Phase 3: 基线 → 记录 baseline TFLOPS, 源码检查: gemm/MMA/intrin 路径 OK, async copy MISSING
Phase 4: 优化 →
  - 改用 maca_async_copy + barrier → 记录实测 delta
  - Autotune: block/threads/num_stages 搜索 → 记录实测 delta
  - 启用 swizzle → 记录实测 delta
Phase 5: 源码 →
  - maca-kernel-doctor: shared memory 使用量 OK, 寄存器压力中等
  - 手动调整 barrier 位置 → 记录实测 delta
Phase 6: 验证 → 多 shape 测试: 分 shape 报告 min/avg/max 和误差 → 交付评估
```

**关键经验**：
- 优先处理源码检查中缺失的关键路径，再做参数搜索
- 每个结构改动单独测量，避免把多个改动混成一个结论
- 多 shape 结果分开报告，不把单一 shape 的收益推广到全部场景
- 源码级优化是否有收益，以重新测量为准

### 场景 2: FlashAttention 优化

```
Phase 0: 需求 → FP16 Attention, batch=8, heads=32, seq=4096, dim=128
Phase 1: 算法 → 混合型 (QK^T tensor core + softmax 访存)
Phase 2: 实现 → tilelang FlashAttention, online softmax
Phase 3: 基线 → 记录 baseline TFLOPS, 源码检查: gemm/MMA/intrin 路径 OK, reduce OK
Phase 4: 优化 →
  - Autotune tile size → 记录实测 delta
  - 调整 warp policy: FullRow → 记录实测 delta
Phase 5: 源码 → maca-kernel-doctor 无显著问题 → 跳过
Phase 6: 验证 → 达标 → 交付评估
```

---

## 相关技能分流

| 阶段 | 主要 skill | 辅助 skill |
|:-----|:-----------|:-----------|
| 需求分析 | - | `maca-mcblas-api`（对标） |
| 算法分析 | `maca-parallel-patterns` | - |
| 首版实现 | `maca-tilelang` / `maca-triton` / `maca-cute` / `maca-cub` / 调库 skill | `maca-cpp-programming` |
| C++ 手写 / CuTe | `maca-cute` | `maca-gemm-optimization` |
| 向量计算 (CUB) | `maca-cub` | `maca-cute`（混合 epilogue） |
| 源码生成 | `maca-tilelang` Part B / B4-B5 | `maca-mxcc-compiler-guide` |
| 性能分析 | `maca-kernel-profiling` | `maca-profiling-tools` |
| 高层/DSL 优化 | `maca-tilelang` Part B / B1-B2 / `maca-triton` / 调库 skill | `maca-kernel-optimization` |
| 源码优化 | `maca-kernel-doctor` | `maca-kernel-optimization` |
| GEMM 专项 | `maca-gemm-optimization` | `maca-mcblas-api` |
| 运行时优化 | `maca-runtime-optimization` | - |
| 设备状态 | `maca-mx-smi` | `maca-platform-guide` |

---

## 参考资源

- `maca-tilelang`：tilelang DSL 指南（语法、MACA 差异、典型模式、autotune、源码 dump/注入）
- `maca-triton`：mcTriton 使用指南（autotune、pipeline/scenario、IR 获取）
- `maca-kernel-profiling`：性能分析方法论（torch.profiler、do_bench、TFLOPS/带宽计算）
- `maca-kernel-doctor`：静态诊断（寄存器、shared memory、occupancy）
- `maca-kernel-optimization`：优化方法论（内存、计算、流水线）
- `maca-parallel-patterns`：并行模式选择
- `maca-gemm-optimization`：GEMM 专项优化
