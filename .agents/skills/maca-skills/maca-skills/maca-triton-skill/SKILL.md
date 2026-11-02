---
name: maca-triton
description: "Use when mcTriton/Triton is already the intended path, or an existing Triton kernel on MetaX/MXMACA must be ported, debugged, tuned, inspected via IR, or configured for autotune/pipeline/scenario behavior."
---

# MACA Triton 使用与优化指南

版本：v1.2（2026-07-06）

mcTriton 是 MXMACA 后端的 Triton 实现。在端到端算子/内核开发或优化工作流中，本技能作为 `maca-kernel-dev-and-opt` 下的 Triton 专项实现入口。本技能不负责决定是否该用 Triton；路径选择、性能目标和交付门禁由 `maca-kernel-dev-and-opt` 负责。本技能覆盖常见语法、kernel 模式、autotune、IR 获取和排障入口；具体可用能力以当前安装的 mcTriton/MXMACA 版本为准。

## 执行流程

在 `maca-kernel-dev-and-opt` 主线中使用本技能时，需求澄清、参考实现、正确性 smoke 和 profiling 判读仍由主线负责；本技能只承担 mcTriton 专项实现分支。

1. 兼容性检查 → 安装（已有可用环境时可跳过）
2. 环境变量配置 → 验证
3. 编写 kernel（核心语法 + 常见模式）
4. Autotune 调参
5. IR 分析与优化
6. 常见故障排查

## 本技能覆盖范围

- Triton 核心语法与 API
- 常见 kernel 模式（GEMM、softmax、attention、elementwise）
- Autotune 配置与搜索空间
- mcTriton 扩展（pipeline/scenario）
- IR 获取与分析
- MACA 特定约束

## 本技能不覆盖

- C++ 手写 kernel → `maca-cute` / `maca-cpp-programming`
- CUB/warp 原语 → `maca-cub`
- mcBLAS 库调用 → `maca-mcblas-api`
- Profiling 工具 → `maca-profiling-tools`
- 端到端算子/内核开发或优化工作流 → `maca-kernel-dev-and-opt`

---

## 1. 兼容性与安装

### 兼容性门禁

- Triton 3.0.0
- Python 3.8 / 3.10 / 3.12
- 架构：x86_64 或 Arm
- 系统：Ubuntu 20/22/24 或 CentOS 8/9
- 已安装 MXMACA Driver 与 MXMACA SDK

### 安装与验证

```bash
python -m pip install torch-*.whl
python -m pip install triton-*.whl

export MACA_PATH=/opt/maca/
export LD_LIBRARY_PATH=${MACA_PATH}/lib:${MACA_PATH}/mxgpu_llvm/lib:${MACA_PATH}/ompi/lib:${LD_LIBRARY_PATH}
export MACA_CLANG_PATH=${MACA_PATH}/mxgpu_llvm/bin
python -c "import triton"
```

---

## 2. 核心语法

### 2.1 基本结构

```python
import triton
import triton.language as tl

@triton.jit
def kernel(A, B, C, M, N, K,
           stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # 程序 ID
    pid = tl.program_id(0)
    # ...
```

### 2.2 程序 ID 与 Grid

```python
# 1D grid
pid = tl.program_id(0)

# 2D grid
pid_m = tl.program_id(0)
pid_n = tl.program_id(1)

# 调用
grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
kernel[grid](...)
```

### 2.3 内存访问

```python
# 生成偏移
offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
offs_k = tl.arange(0, BLOCK_K)

# 计算指针
A_ptrs = A + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
B_ptrs = B + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

# 带 mask 的 load（边界保护）
mask_m = offs_m < M
mask_n = offs_n < N
mask_k = offs_k < K
a = tl.load(A_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)

# store
tl.store(C_ptrs, c, mask=mask_m[:, None] & mask_n[None, :])
```

### 2.4 计算

```python
# 矩阵乘（tensor core）
c = tl.dot(a, b)              # a: (M, K), b: (K, N) -> c: (M, N)

# 逐元素
c = a + b
c = a * b
c = tl.where(condition, a, b)
c = tl.maximum(a, b)
c = tl.exp(a)
c = tl.log(a)
```

### 2.5 归约

```python
# 按维归约
row_max = tl.max(scores, axis=1)       # 每行最大值
row_sum = tl.sum(scores, axis=1)       # 每行求和

# Softmax
scores_max = tl.max(scores, axis=1, keep_dims=True)
scores = tl.exp(scores - scores_max)
scores_sum = tl.sum(scores, axis=1, keep_dims=True)
scores = scores / scores_sum
```

### 2.6 控制流

```python
# 条件
if tl.any(mask):
    ...

# 循环
for k in range(0, tl.cdiv(K, BLOCK_K)):
    ...

# 静态展开循环（仅当 trip count 是编译期常量时）
for k in tl.static_range(0, BLOCK_K):
    ...
```

### 2.7 Atomics

```python
tl.atomic_add(addr, val)
tl.atomic_max(addr, val)
tl.atomic_min(addr, val)
```

---

## 3. 常见 Kernel 模式

### 3.1 GEMM

```python
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_stages=1, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_stages=1, num_warps=4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def matmul_kernel(A, B, C, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    c = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    mask_m = offs_m < M
    mask_n = offs_n < N

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_actual = k * BLOCK_K + offs_k
        mask_k = k_actual < K

        a = tl.load(A + offs_m[:, None] * stride_am + k_actual[None, :] * stride_ak,
                     mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(B + k_actual[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                     mask=mask_k[:, None] & mask_n[None, :], other=0.0)

        c += tl.dot(a, b)

    tl.store(C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, c,
             mask=mask_m[:, None] & mask_n[None, :])
```

### 3.2 Softmax

```python
@triton.jit
def softmax_kernel(X, Y, M, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(X + pid * N + offs, mask=mask, other=-float('inf'))
    x_max = tl.max(x, axis=0)
    x = tl.exp(x - x_max)
    x_sum = tl.sum(x, axis=0)
    x = x / x_sum
    tl.store(Y + pid * N + offs, x, mask=mask)
```

### 3.3 Attention

```python
@triton.jit
def attention_kernel(Q, K, V, O, seq_len,
                     BLOCK_Q: tl.constexpr, BLOCK_KV: tl.constexpr, dim: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_batch = tl.program_id(1)

    offs_m = pid_m * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_d = tl.arange(0, dim)

    acc = tl.zeros((BLOCK_Q, dim), dtype=tl.float32)
    prev_max = tl.zeros((BLOCK_Q, 1), dtype=tl.float32) - float('inf')
    prev_sum = tl.zeros((BLOCK_Q, 1), dtype=tl.float32)

    q = tl.load(Q + pid_batch * seq_len * dim + offs_m[:, None] * dim + offs_d[None, :],
                mask=offs_m[:, None] < seq_len, other=0.0)

    for start_n in range(0, seq_len, BLOCK_KV):
        offs_n = start_n + tl.arange(0, BLOCK_KV)
        mask_n = offs_n < seq_len

        k = tl.load(K + pid_batch * seq_len * dim + offs_n[:, None] * dim + offs_d[None, :],
                    mask=mask_n[:, None], other=0.0)
        v = tl.load(V + pid_batch * seq_len * dim + offs_n[:, None] * dim + offs_d[None, :],
                    mask=mask_n[:, None], other=0.0)

        # QK^T
        scores = tl.dot(q, tl.trans(k)) / (dim ** 0.5)
        scores = tl.where(mask_n[None, :], scores, -float("inf"))

        # Online softmax
        cur_max = tl.max(scores, axis=1, keep_dims=True)
        new_max = tl.maximum(prev_max, cur_max)
        exp_scores = tl.exp(scores - new_max)
        correction = tl.exp(prev_max - new_max)
        prev_sum = prev_sum * correction + tl.sum(exp_scores, axis=1, keep_dims=True)
        acc = acc * correction + tl.dot(exp_scores.to(v.dtype), v)
        prev_max = new_max

    acc = acc / prev_sum
    tl.store(O + pid_batch * seq_len * dim + offs_m[:, None] * dim + offs_d[None, :], acc,
             mask=offs_m[:, None] < seq_len)
```

该最小示例假设 `dim` 可直接作为 `tl.arange(0, dim)` 的编译期块长使用。若 `dim` 不是当前后端接受的块长（例如非 2 的幂），改用 `BLOCK_D=next_power_of_2(dim)` 并在 Q/K/V load 与 O store 中加入 `mask_d`。

### 3.4 最小端到端示例

```python
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(X, Y, Z, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    tl.store(Z + offs, x + y, mask=mask)

# Host 端
N = 1024 * 1024
x = torch.randn(N, device="cuda", dtype=torch.float32)
y = torch.randn(N, device="cuda", dtype=torch.float32)
z = torch.empty_like(x)

grid = (triton.cdiv(N, 256),)
add_kernel[grid](x, y, z, N, BLOCK=256)

# 正确性验证
torch.testing.assert_close(z, x + y)
print("Correctness verified.")
```

### 3.5 Elementwise

```python
@triton.jit
def add_kernel(X, Y, Z, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    tl.store(Z + offs, x + y, mask=mask)
```

---

## 4. Autotune 调参

### 4.1 标准调参选项

| 选项 | 典型值 | 说明 |
|:-----|:-------|:-----|
| `num_stages` | 1-5 | 软件流水线级数；`0` 只在当前 mcTriton 版本明确接受“关闭 N-buffer”语义时作为额外候选 |
| `num_warps` | 2, 4, 8 | warp 数（MACA warp=64） |
| `num_ctas` | 1, 2 | 协作 CTA 数 |
| `maxnreg` | None | 最大寄存器数 |
| `BLOCK_M/N/K` | 32-256 | tile 大小，需为 2 的幂 |

### 4.2 搜索空间设计

```python
import itertools
import triton

def get_configs():
    BLOCK_M = [64, 128, 256]
    BLOCK_N = [64, 128, 256]
    BLOCK_K = [32, 64]
    num_stages = [1, 2, 3, 4]
    num_warps = [2, 4, 8]
    return [
        triton.Config({"BLOCK_M": m, "BLOCK_N": n, "BLOCK_K": k}, num_stages=s, num_warps=w)
        for m, n, k, s, w in itertools.product(BLOCK_M, BLOCK_N, BLOCK_K, num_stages, num_warps)
    ]
```

缩小搜索空间：
- 固定 `BLOCK_K=32`，只搜 `BLOCK_M/N`
- 固定 `num_warps=4`，只搜 `num_stages`
- 使用 `key` 参数让 autotune 按 shape 分组

### 4.3 MACA 推荐配置

MACA 与 NVIDIA 在 autotune 参数上有关键差异，但具体推荐值要按当前版本和目标 shape 验证：

| 参数 | NVIDIA H100 典型值 | MACA 推荐值 | 说明 |
|:-----|:-------------------|:------------|:-----|
| `num_warps` | 4-8 | **4**（常见起点） | MACA warp=64，实际值需结合 shape 和资源测量 |
| `num_stages` | 2-4 | 先按 V06 文档范围 1-5 搜索；`0` 仅在当前版本接受时加入候选 | mcTriton 用 `triton.Config` 的 `num_stages` / `pipeline` 表达流水；不要套用 TileLang 的 `T.Pipelined` 或 barrier 语义 |
| `BLOCK_K` | 32-64 | **32-64** | 根据共享内存容量选择 |
| `BLOCK_M/N` | 64-256 | **64-128** | 根据共享内存容量选择 |

**MACA 启发式起点**：
```python
triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_stages=1, num_warps=4)
```

如当前版本确认 `num_stages=0` 表示关闭 N-buffer，可把同一 tile 配置再加入一个 `num_stages=0` 候选并实测。

**MACA 约束检查点**（以当前 mcTriton/MXMACA 版本为准）：
- Warp size = 64（不是 32）
- MMA 形状 16×16×16（主要）/ 16×16×32（变体）
- `pipeline` / `scenario` 支持情况按 V06 速查和当前安装版本验证

### 4.4 mcTriton 扩展

**pipeline**：
- `basic`：默认 N-buffer 优化
- `cpasync`：mcTriton 的 cpasync 流水模式，具体 lowering 以当前 backend 为准
- 空值：关闭 N-buffer

**scenario**：
- 专用场景：`flashattn-fwd`、`flashattn-bwd`、`mla`
- 循环策略：`unroll`、`roll`
- 其他：`unprefetch`、`fullstage`、`storeCoalesce`
- 组合：用 `;` 连接（如 `unprefetch;roll;fullstage`）
- 冲突：`flashattn-fwd/bwd/mla` 不能同组，`unroll` 与 `roll` 不能同组

### 4.5 持久化

```bash
export TRITON_ENABLE_PERSISTENT_AUTOTUNE_CONFIGS=1
export TRITON_AUTOTUNE_CONFIG_PATH=$USER_DEFINED_PERSISTENT_PATH
```

### 4.6 调试与分析环境变量

**通用调试**：

| 环境变量 | 用途 | 证据口径 |
|:---------|:-----|:---------|
| `TRITON_CACHE_DIR` | 编译缓存目录 | V06 速查 |
| `TRITON_DISABLE_SWIZZLE` | 禁用 shared memory swizzle（调试 bank conflict） | V06 速查；本次验证未在当前 Triton Python 包源码找到该开关 |
| `TRITON_ENABLE_PERSISTENT_AUTOTUNE_CONFIGS` | 持久化 autotune 结果 | V06 速查 |
| `TRITON_AUTOTUNE_CONFIG_PATH` | autotune 配置存储路径 | V06 速查 |

其他 MACA 专用优化开关必须先在当前安装的 mcTriton 源码或官方文档中 `rg` 确认，再给出建议。

**调试 bank conflict**：
```bash
export TRITON_DISABLE_SWIZZLE=1
# 运行 kernel，记录 latency
unset TRITON_DISABLE_SWIZZLE
# 再运行，对比 latency
```

本次验证未在当前 Triton Python 包源码找到该开关，不把它作为必经步骤；改用 IR/cache dump 与 profiler timeline 判断 shared memory layout。

**查看编译缓存**：
```bash
export TRITON_CACHE_DIR=/tmp/triton_cache
# 运行 kernel 后查看 IR
ls /tmp/triton_cache/<hash>/
# 文件名与目录结构以当前版本实际 dump 为准
```

---

## 5. IR 获取与分析

### 5.1 获取 IR

```python
src = triton.compiler.ASTSource(
    my_kernel,
    signature={"A": "*fp16", "B": "*fp16", "C": "*fp16", "M": "i32", "N": "i32"},
    constants={"BLOCK_M": 128, "BLOCK_N": 128},
)
compiled = triton.compile(src)
print(compiled.asm.keys())       # 以当前 backend 实际 keys 为准
for key, value in compiled.asm.items():
    print(key, type(value))
```

注意：读取 IR 或二进制产物时先打印 `compiled.asm.keys()`，只读取当前 backend 实际返回的 key；不要预设固定存在某个 IR 或二进制 artifact。

### 5.2 IR 层级分析

| IR | 关注点 | 常见问题 |
|:---|:-------|:---------|
| `ttir` | 循环结构、内存访问模式 | 不必要的循环、非 coalesced 访问 |
| `ttgir` | shared memory 布局、warp 映射 | bank conflict、低效的 shared 使用 |
| 其他 key | 最终代码或中间产物 | 以 `compiled.asm.keys()` 实际输出命名 |

### 5.3 IR 调试实战

**问题：kernel 比预期慢 2 倍，如何用 IR 定位原因？**

```python
# Step 1: 获取 IR
compiled = triton.compile(triton.compiler.ASTSource(my_kernel, ...))
asm = compiled.asm
ttir = asm.get("ttir", "")
ttgir = asm.get("ttgir", "")

# Step 2: 检查 ttir 循环结构
# 正常：scf.for 循环次数 = K / BLOCK_K
# 异常：循环次数不匹配 → BLOCK_K 设置错误
print(f"tt.dot 次数: {ttir.count('tt.dot')}")

# Step 3: 检查当前 IR 中是否包含 shared memory layout / swizzle 字段
import re
swizzle = re.search(r'vec = (\d+), perPhase = (\d+), maxPhase = (\d+)', ttgir)
if swizzle:
    vec, per, mx = swizzle.groups()
    print(f"Swizzle: vec={vec}, perPhase={per}, maxPhase={mx}")
else:
    print("当前 IR 中未找到该 swizzle 字段；字段名以当前版本为准")

# Step 4: 快速验证 bank conflict
# export TRITON_DISABLE_SWIZZLE=1 → 对比 latency
# 是否有效以当前版本的 latency 和 profiler/timeline 证据为准
```

### 5.4 缓存结构

缓存目录与文件名会随版本变化；先查看 `TRITON_CACHE_DIR`、编译日志和实际 dump 结果，再固定路径假设。

### 5.5 Interpret 模式调试

如果当前 Triton 版本支持 interpret/debug 模式，可用于快速定位数值问题；具体环境变量以当前 Triton 文档和 `--help` 为准：

**适用场景**：
- 数值不对时，若当前版本支持 interpret/debug 模式，可用于区分算法问题和编译器/后端问题。
- 如果当前版本没有对应模式，改用最小输入、CPU/reference 对比和 IR dump。

---

## 6. 优化技巧

优化决策树（memory-bound / compute-bound / latency-bound 判断与路径）见 `maca-kernel-dev-and-opt`。

**triton 层面的优化手段**：

| 手段 | 适用场景 | 做法 |
|:-----|:---------|:-----|
| Coalesced 访问 | 所有 kernel | 确保连续线程访问连续地址 |
| Mask 精简 | 边界检查多 | 只在必要时使用 mask |
| tl.static_range | 已知迭代次数 | 启用循环展开 |
| FP32 累加 | FP16/BF16 输入 | `c = tl.zeros(..., dtype=tl.float32)` |
| 减少 shared memory | OOM 或 occupancy 低 | 降低 `num_stages` 或 `BLOCK_K` |

---

## 7. 常见故障排查

| 症状 | 可能原因 | 排查方法 |
|:-----|:---------|:---------|
| 编译失败 | MXMACA SDK 未配置 | 检查 `MACA_PATH`、`MACA_CLANG_PATH` |
| 数值不对 | 边界 mask 缺失 | 检查 `tl.load` 的 `mask` 和 `other` 参数 |
| 性能差 | tile size 不合适 | autotune 搜索；检查 IR 中的访存模式 |
| OOM | shared memory 过大 | 降低 `num_stages` 或 `BLOCK_K` |
| autotune 慢 | 搜索空间过大 | 缩小范围；使用 `key` 按 shape 分组 |

---

## 相关技能分流

| 场景 | 转到 |
|:-----|:-----|
| C++ 手写 kernel | `maca-cute` |
| 跨 skill 优化工作流 | `maca-kernel-dev-and-opt` |
| Kernel 性能分析 | `maca-kernel-profiling` |
| Kernel 优化方法论 | `maca-kernel-optimization` |
| mcBLAS 库调用 | `maca-mcblas-api` |
| 替代 DSL | `maca-tilelang` |
