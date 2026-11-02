# TileLang 典型 Kernel 模式

## T.gemm 参数参考

| 参数 | 类型 | 默认值 | 说明 |
|:-----|:-----|:-------|:-----|
| `A` | Buffer | - | 输入 A（shared memory） |
| `B` | Buffer | - | 输入 B（shared memory） |
| `C` | Buffer | - | 累加器（fragment/register） |
| `transpose_A` | bool | False | A 矩阵转置 |
| `transpose_B` | bool | False | B 矩阵转置 |
| `policy` | GemmWarpPolicy | Square | warp 分配策略 |
| `clear_accum` | bool | False | GEMM 前清零累加器 |
| `k_pack` | int | 1 | K 维打包因子 |
| `mbar` | Barrier | None | barrier（MACA） |

**GemmWarpPolicy**：
- `Square`（0）：warp 均匀分配到 M×N 网格（通用 GEMM）
- `FullRow`（1）：所有 warp 分配到行方向（FlashAttention）
- `FullCol`（2）：所有 warp 分配到列方向（MLA decode）

## 1. GEMM（矩阵乘法）

### 标准 GEMM

```python
@tilelang.jit(out_idx=[-1])
def matmul(M, N, K, block_M=128, block_N=128, block_K=128, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def gemm(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=256) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])
    return gemm
```

### MACA Async GEMM（候选）

```python
bar = T.alloc_maca_barrier()
for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
    T.maca_async_copy(A[by * block_M, k * block_K], A_shared, barrier=bar)
    T.maca_async_copy(B[k * block_K, bx * block_N], B_shared, barrier=bar)
    T.gemm(A_shared, B_shared, C_local, mbar=bar)
```

也可能需要使用显式 `T.maca_barrier_arrive_and_wait(bar)` 写法；以当前 TileLang/MACA 版本示例、生成源码和 correctness check 为准。

### Transposed GEMM（A@B^T）

```python
T.gemm(A_shared, B_shared, C_local, transpose_B=True)
```

### Split-K GEMM

将 K 维拆分到多个 CTAs，最后 atomic_add 归约：

```python
with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), split_k, threads=256) as (bx, by, sk):
    # 每个 CTA 处理 K/split_k 的一部分
    for k in T.Pipelined(T.ceildiv(K, block_K * split_k), num_stages=2):
        ...
    # atomic_add 写回
    for i, j in T.Parallel(block_M, block_N):
        T.atomic_add(C[by * block_M + i, bx * block_N + j], C_local[i, j])
```

### StreamK GEMM

更均匀的 K 维分配，减少 load imbalance。

## 2. FlashAttention

### 基本结构（with FullRow policy）

```python
@tilelang.jit(out_idx=[3], pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def flashattn(batch, heads, seq_len, dim, block_M=64, block_N=64, num_stages=1, threads=128):
    @T.prim_func
    def kernel(Q, K, V, Output):
        with T.Kernel(batch * heads, T.ceildiv(seq_len, block_M), threads=threads) as (bx, by):
            bx_idx = bx // heads
            Q_shared = T.alloc_shared((block_M, dim), dtype)
            K_shared = T.alloc_shared((block_N, dim), dtype)
            V_shared = T.alloc_shared((block_N, dim), dtype)
            acc_s = T.alloc_fragment((block_M, block_N), accum_dtype)
            acc_o = T.alloc_fragment((block_M, dim), accum_dtype)
            scores_max = T.alloc_fragment((block_M,), accum_dtype)
            scores_sum = T.alloc_fragment((block_M,), accum_dtype)

            T.clear(acc_o)
            T.fill(scores_max, -T.infinity(accum_dtype))
            T.fill(scores_sum, 0.0)

            for ko in T.Pipelined(T.ceildiv(seq_len, block_N), num_stages=num_stages):
                T.copy(K[bx_idx, ko * block_N, 0], K_shared)
                T.copy(V[bx_idx, ko * block_N, 0], V_shared)

                # QK^T（FullRow policy）
                T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

                # Online softmax
                scores_max_prev = T.alloc_fragment((block_M,), accum_dtype)
                T.copy(scores_max, scores_max_prev)
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                # ... rescale acc_o, update scores_sum ...

                # P @ V（FullRow policy）
                T.gemm(acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

            T.copy(acc_o, Output[bx_idx, by * block_M, 0])
```

**关键点**：
- `T.GemmWarpPolicy.FullRow`：attention score 和 PV GEMM 都用行主序
- `transpose_B=True`：QK^T 中 K 需要转置
- `T.reduce_max(..., clear=False)`：保留已有 max，用于 online softmax
- `pass_configs={TL_ENABLE_FAST_MATH: True}`：fast softmax

### Causal Attention

在 `acc_s` 上加 `T.if_then_else` mask：
```python
for i, j in T.Parallel(block_M, block_N):
    qi = by * block_M + i
    kj = ko * block_N + j
    acc_s[i, j] = T.if_then_else(kj > qi, -T.infinity("float32"), acc_s[i, j])
```

### GQA (Grouped Query Attention)

Q heads 多于 KV heads 时，多个 Q heads 共享同一组 KV。通过调整 `bx` 到 KV head 的映射实现。

### Flash Decoding

Flash Decoding 用于 decode 阶段，通过 split-KV 并行加速：

```python
# Split-KV kernel
with T.Kernel(batch * heads, num_split, threads=128) as (bx, bz):
    for ko in T.Pipelined(T.ceildiv(seq_kv // num_split, block_N), num_stages=1):
        T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
        T.gemm(acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)
    T.copy(partial_out, Output[bx, bz, ...])

# Combine kernel：归约各 split 的结果
with T.Kernel(batch * heads, threads=128) as (bx):
    # reduce_sum / reduce_max 归约
```

**优化要点**：`num_split` 是关键调参维度（1, 2, 4, 8）。

## 3. Elementwise

### 向量加法

```python
with T.Kernel(T.ceildiv(N, block), threads=block) as bx:
    for i in T.Parallel(block):
        gi = bx * block + i
        if gi < N:
            C[gi] = A[gi] + B[gi]
```

### 复合 elementwise

```python
for i in T.Parallel(block):
    gi = bx * block + i
    if gi < N:
        C[gi] = T.rsqrt(A[gi]) * B[gi] + bias[gi]
```

## 4. Dequant GEMM

### INT4 Dequant

```python
for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
    T.copy(A_q[by * BM, k * BK], A_shared)
    T.copy(B_q[k * BK, bx * BN], B_shared)
    # 反量化
    for i, j in T.Parallel(BM, BK):
        A_local[i, j] = (A_shared[i, j] & 0xF).astype(dtype) * scale_A[...]
    T.gemm(A_local, B_local, C_local)
```

### FP8 GEMM

不要把 FP8 GEMM 写成默认可用模式。只有当前 TileLang/MACA backend 的示例、生成源码、编译产物和 correctness/benchmark 都证明支持时，才在项目内加入具体 FP8 kernel；否则把 FP8 作为需求约束回到 `maca-kernel-dev-and-opt` 做路径评估。

## 5. Convolution（im2col）

```python
# im2col + GEMM
with T.Kernel(T.ceildiv(N_out, block_N), T.ceildiv(C_out, block_C), threads=256) as (bx, by):
    # 先在 shared memory 中做 im2col 展开
    for i, j in T.Parallel(block_C, block_K):
        # 计算 im2col 索引
        ci, kh, kw = decode_index(i, C_in, KH, KW)
        oh, ow = decode_index(j, OH, OW)
        ih, iw = oh * stride_h + kh * dilation_h, ow * stride_w + kw * dilation_w
        im2col_shared[i, j] = Input[b, ci, ih, iw]

    # GEMM
    T.gemm(weight_shared, im2col_shared, output_local)
```

## 6. Reduction

### 全局归约

```python
with T.Kernel(1, threads=256) as bx:
    acc = T.alloc_fragment((block,), accum_dtype)
    T.clear(acc)
    for i in T.Pipelined(T.ceildiv(N, block), num_stages=1):
        for j in T.Parallel(block):
            acc[j] += Input[i * block + j]
    # warp 内归约
    val = T.warp_reduce_sum(acc[0])
    Output[0] = val
```

### Softmax

```python
# 先 reduce_max，再 exp - max，再 reduce_sum，再除
T.reduce_max(logits, logits_max, dim=-1)
for i in T.Parallel(seq_len):
    logits[i] = T.exp(logits[i] - logits_max[0])
T.reduce_sum(logits, logits_sum, dim=-1)
for i in T.Parallel(seq_len):
    logits[i] = logits[i] / logits_sum[0]
```

## 7. GEMV

```python
with T.Kernel(N, threads=128) as bx:
    acc = T.alloc_fragment((1,), accum_dtype)
    T.clear(acc)
    for k in T.serial(T.ceildiv(K, block_K)):
        for i in T.Parallel(block_K):
            acc[0] += A[bx, k * block_K + i] * x[k * block_K + i]
    y[bx] = T.warp_reduce_sum(acc[0])
```

## 8. Flash Decoding

Flash decoding 用于自回归推理中的长序列解码，将 KV cache 分块处理后归约。

## 9. DeepSeek MLA

Multi-head Latent Attention，使用压缩的 KV cache。核心是两组 GEMM（content + positional）：

```python
# Content Q @ KV（FullCol policy）
T.gemm(Q_shared, KV_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)

# Positional Q_pe @ K_pe（累加到同一个 acc_s）
T.gemm(Q_pe_shared, K_pe_shared, acc_s, transpose_B=True, clear_accum=False, policy=T.GemmWarpPolicy.FullCol)
```

**MLA 持久化 kernel**：单次启动处理 split + combine 两个阶段：
```python
with T.Kernel(sm_num, threads=256) as (block_id):
    # Phase 1: Split-KV
    for bx, by in T.Persistent([batch * heads, num_split], sm_num, block_id):
        ...
    T.sync_grid()  # 等待所有 SM 完成 split 阶段
    # Phase 2: Combine
    for bx in T.Persistent([batch * heads], sm_num, block_id):
        ...
```

完整实现见上游 `examples/maca/deepseek_mla/`（decode/persistent/ws 多种变体，本仓库不打包）。

## 10. Grouped GEMM

多个小 GEMM 打包到一个 kernel 中：

```python
with T.Kernel(num_groups, threads=256) as bx:
    g = bx  # group index
    # 每个 CTA 处理一个独立的 GEMM
    A_g = A_grouped[g]
    B_g = B_grouped[g]
    ...
```

## 11. Persistent Kernel

Persistent kernel 只启动 SM 数量的 block，循环处理所有 tile：

```python
from tilelang.carver.arch import MACA
driver = MACA("maca")
sm_num = driver.get_num_sms()

# T.Persistent 原语
with T.Kernel(sm_num, threads=128) as (block_id):
    for bx, by in T.Persistent([T.ceildiv(M, block_M), T.ceildiv(N, block_N)], sm_num, block_id):
        # 计算 tile (bx, by)
```

如果当前 TileLang/TVM 构建无法初始化 `MACA("maca")`，先用平台工具确认 AP/SM 数并把 persistent 作为候选验证；普通 GEMM 基线不依赖该路径。

## 12. Warp-Specialized Kernels

将不同 warp 分配给不同任务（如 producer / consumer）：

注意：`T.tma_copy` 属于 TMA/Hopper 风格 API，当前 MACA 资料未证明可直接作为默认路径。只有当前 backend 明确支持时才使用；否则优先验证 `T.maca_async_copy` 或 `T.copy` 路径。

```python
with T.Kernel(grid_x, grid_y, threads=384) as (bx, by):
    # 384 threads = 3 warp groups（MACA warp=64）
    bar = T.alloc_barrier(arrive_count=128)

    with T.ws(0):  # Producer（tx < 128）
        for ko in T.serial(T.ceildiv(K, block_K)):
            T.tma_copy(A[...], A_shared, barrier=bar)
            T.barrier_arrive(bar)

    with T.ws(1):  # Consumer（tx >= 128）
        for ko in T.serial(T.ceildiv(K, block_K)):
            T.barrier_wait(bar, phase=ko % 2)
            T.gemm(A_shared, B_shared, C_local)
```

**寄存器控制**：
```python
T.set_max_nreg(240, 1)  # Consumer：更多寄存器
T.set_max_nreg(80, 0)   # Producer：更少寄存器
```
