---
name: maca-tilelang
description: "Use when TileLang/tile-lang is already the intended path, or an existing TileLang kernel on MetaX/MXMACA must be written, ported, debugged, tuned, autotuned, profiled, or inspected through generated code."
---

# MXMACA TileLang 使用与优化指南

版本：v2.1（2026-07-06）

tilelang 是基于 TVM 的 Python DSL，用于编写高性能 GPU kernel。本技能不负责在 TileLang、mcTriton、CuTe/C++、调库之间做路径选择；这类主线目标门控交给 `maca-kernel-dev-and-opt`。本技能分两部分：**语法指南**（怎么写）和**优化技巧**（怎么快）。MACA 后端能力以当前安装版本为准。

---

## 目录

| 部分 | 内容 |
|:-----|:-----|
| Part A: 语法指南 | kernel 结构、核心 API、MACA 差异、典型场景 |
| Part B: 优化技巧 | 优化决策树、关键技巧、autotune、调试 |
| 附录 | 安装、环境变量、相关技能分流 |

---

# Part A: 语法指南

## A1. Kernel 基本结构

```python
import torch
import tilelang
import tilelang.language as T

@tilelang.jit(out_idx=[-1])
def matmul(M, N, K, block_M=64, block_N=64, block_K=32, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def kernel(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])
    return kernel

# 调用
a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
kernel = matmul(1024, 1024, 1024, 64, 64, 32)
c = kernel(a, b)
```

**参考**：`examples/maca/gemm/example_gemm.py`（最简 GEMM）。TileLang JIT 需要从源码文件中读取函数定义；不要把这类示例直接粘到 `python -c` 或 stdin 里运行。

**核心概念**：
- `@tilelang.jit(out_idx=[-1])`：JIT 编译，`out_idx` 指定返回哪个输出 tensor
- `T.Kernel(grid_x, grid_y, threads=N)`：启动 kernel，`bx/by` 为 block index
- `T.alloc_shared`：shared memory（block 内共享）
- `T.alloc_fragment`：register fragment（per-thread 累加器）
- `T.copy(src, dst)`：数据搬运（global↔shared↔fragment）
- `T.gemm(A, B, C)`：tensor core 矩阵乘
- `T.Pipelined(iters, num_stages=N)`：软件流水线循环

**完整 API 速查**：`references/tilelang-api-quickref.md`

---

## A2. T.gemm 参数

`T.gemm` 是 tilelang 的核心计算原语：

| 参数 | 默认值 | 说明 |
|:-----|:-------|:-----|
| `transpose_A/B` | False | 转置输入矩阵 |
| `policy` | Square | warp 分配策略 |
| `clear_accum` | False | GEMM 前清零累加器 |
| `k_pack` | 1 | K 维打包（向量化） |
| `mbar` | None | barrier（MACA async 同步） |

**GemmWarpPolicy**：
- `Square`（0）：通用 GEMM，warp 均匀分配到 M×N
- `FullRow`（1）：FlashAttention，warp 分配到行方向
- `FullCol`（2）：MLA decode，warp 分配到列方向

**典型调用**：
```python
T.gemm(A, B, C)                                                    # 标准
T.gemm(Q, K, acc_s, transpose_B=True)                              # QK^T
T.gemm(Q, K, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)  # Attention
T.gemm(Q_pe, K_pe, acc_s, clear_accum=False)                      # 累加到已有值
```

**参考**：`examples/maca/flash_attention/example_mha_fwd_bshd.py`（FullRow policy）

---

## A3. MACA 差异

| 特性 | CUDA | MACA |
|:-----|:-----|:-----|
| Warp size | 32 | **64** |
| MMA 形状 | 多种 | 常见资料以 `MACA_16x16x16` 为主，具体以当前 backend 为准 |
| 异步拷贝 | `cp.async` / TMA | `maca_memcpy_async` |

**MACA 专用 API**：
```python
bar = T.alloc_maca_barrier()                    # 分配 barrier
T.maca_async_copy(src, dst, barrier=bar)        # 异步拷贝
T.maca_barrier_arrive_and_wait(bar)             # 等待完成
```

**参考**：`examples/maca/gemm/example_gemm_with_maca_async_copy.py`

---

## A4. 典型场景速查

下表中的 `examples/maca/...` 是 TileLang 上游示例路径，本仓库不打包这些完整示例；使用前以当前 checkout 或安装包中的实际路径为准。

| 场景 | 上游示例 | 关键 API |
|:-----|:---------|:---------|
| GEMM | `examples/maca/gemm/example_gemm.py` | `T.gemm`, `T.Pipelined` |
| GEMM + async | `examples/maca/gemm/example_gemm_with_maca_async_copy.py` | `T.maca_async_copy`, `T.alloc_maca_barrier` |
| GEMM + intrinsics | `examples/maca/gemm/example_gemm_intrinsics.py` | `TensorCoreIntrinEmitter`, `make_swizzle_layout` |
| GEMM + schedule | `examples/maca/gemm/example_gemm_schedule.py` | `T.use_swizzle`, `T.Parallel` |
| Persistent GEMM | `examples/maca/gemm/example_gemm_persistent.py` | `T.Persistent`, `T.sync_grid` |
| FlashAttention | `examples/maca/flash_attention/example_mha_fwd_bshd.py` | `T.GemmWarpPolicy.FullRow`, `T.reduce_max` |
| Flash Decoding | `examples/maca/flash_decoding/example_gqa_decode.py` | split-KV + combine |
| DeepSeek MLA | `examples/maca/deepseek_mla/example_mla_decode.py` | `T.GemmWarpPolicy.FullCol`, dual GEMM |
| MLA Persistent | `examples/maca/deepseek_mla/example_mla_decode_persistent.py` | `T.Persistent`, `T.sync_grid` |
| Convolution | `examples/maca/convolution/example_convolution.py` | im2col + `T.gemm` |
| Dequant GEMM | `examples/maca/dequantize_gemm/example_dequant_gemm_w4a8.py` | `T.Parallel` 反量化 |
| Split-K GEMM | `examples/maca/gemm_splitk/example_tilelang_gemm_splitk.py` | 3D grid + `T.atomic_add` |
| Stream-K GEMM | `examples/maca/gemm_streamk/example_tilelang_gemm_streamk.py` | 动态循环 + partial tile |
| Grouped GEMM | `examples/maca/grouped_gemm/example_grouped_gemm_fwd.py` | 运行时 group 检测 |
| GEMV | `examples/maca/gemv/example_gemv.py` | `T.alloc_reducer`, `T.vectorized` |
| Elementwise | `examples/maca/elementwise/example_elementwise_add.py` | `T.Parallel` |

---

# Part B: 优化技巧

**通用优化方法论**（roofline 分析、任务特征判断、访存模式优化、AP 利用率、向量化平衡等）见 `maca-kernel-dev-and-opt` 和 `maca-kernel-optimization`。以下只覆盖 tilelang DSL 特有的优化技巧。

## B1. 关键优化技巧

### 技巧 1：Async Copy（MACA 候选优化）

```python
# 基线路径：同步拷贝，先确保正确性和 baseline latency
for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
    T.copy(A[...], A_shared)      # 等待拷贝完成
    T.copy(B[...], B_shared)
    T.gemm(A_shared, B_shared, C_local)

# 异步候选：需要和同步基线对比正确性、latency、生成源码
bar = T.alloc_maca_barrier()
for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
    T.maca_async_copy(A[...], A_shared, barrier=bar)
    T.maca_async_copy(B[...], B_shared, barrier=bar)
    T.gemm(A_shared, B_shared, C_local, mbar=bar)
```

若当前 TileLang/MACA 版本使用显式 wait 写法，则在 `T.gemm` 前调用 `T.maca_barrier_arrive_and_wait(bar)`；不要同时假定两种 barrier 语义都生效，必须以当前上游示例、生成源码和 correctness check 为准。

**参考**：`examples/maca/gemm/example_gemm_with_maca_async_copy.py`

### 技巧 2：Warp Policy 选择

```python
# 通用 GEMM：Square（默认）
T.gemm(A, B, C)

# Attention（行主序 tile）：FullRow
T.gemm(Q, K, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

# MLA decode（列主序 tile）：FullCol
T.gemm(Q, K, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
```

**选择依据**：tile 的 M/N 比例。M >> N 用 FullRow，N >> M 用 FullCol。

**参考**：`examples/maca/flash_attention/example_mha_fwd_bshd.py`（FullRow）

### 技巧 3：Persistent Kernel

当 tile 数量远多于 SM 数量时，persistent kernel 减少启动开销：

```python
from tilelang.carver.arch import MACA
driver = MACA("maca")
sm_num = driver.get_num_sms()

with T.Kernel(sm_num, threads=128) as (block_id):
    for bx, by in T.Persistent([T.ceildiv(M, block_M), T.ceildiv(N, block_N)], sm_num, block_id):
        # 计算 tile
```

如果当前 TileLang/TVM 构建无法初始化 `MACA("maca")`，先通过 `macainfo`、`mx-smi` 或平台查询确认 AP/SM 数，再验证 persistent 候选；不要让设备查询路径阻塞普通 GEMM 基线。

**适用**：GEMM、MLA decode 等 tile 数量 >> SM 数量的场景。

**参考**：`examples/maca/gemm/example_gemm_persistent.py`, `examples/maca/deepseek_mla/example_mla_decode_persistent.py`

### 技巧 4：Split-K（K 维并行）

当 K 维度很大、M×N 较小时，Split-K 提高 SM 利用率：

```python
with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), split_k, threads=128) as (bx, by, bz):
    for k in T.Pipelined(T.ceildiv(splitK, block_K), num_stages=0):
        T.gemm(A_shared, B_shared, C_local)
    for i, j in T.Parallel(block_M, block_N):
        T.atomic_add(C[...], C_local[i, j])
```

**调参**：`split_k` 是关键维度（1, 2, 4, 8）。过大导致 atomic 冲突。

**参考**：`examples/maca/gemm_splitk/example_tilelang_gemm_splitk.py`

---

## B2. Autotune

tilelang 提供两种 autotune 模式：装饰器模式（简单快速）和编程模式（灵活可控）。

### 模式 1：装饰器模式

适用场景：快速调参，配置空间不大，不需要自定义 profiling 逻辑。

```python
import itertools
import tilelang
from tilelang import autotune
import tilelang.language as T

def get_configs():
    block_M = [64, 128, 256]
    block_N = [64, 128, 256]
    block_K = [32, 64]
    num_stages = [0, 1, 2, 3]
    thread_num = [128, 256]
    enable_rasteration = [True, False]
    return [
        {"block_M": c[0], "block_N": c[1], "block_K": c[2],
         "num_stages": c[3], "thread_num": c[4], "enable_rasteration": c[5]}
        for c in itertools.product(block_M, block_N, block_K, num_stages, thread_num, enable_rasteration)
    ]

@autotune(configs=get_configs(), warmup=10, rep=10)
@tilelang.jit(out_idx=[-1])
def matmul(M, N, K, block_M, block_N, block_K, num_stages, thread_num, enable_rasteration):
    @T.prim_func
    def kernel(A: T.Tensor((M, K), T.float16), B: T.Tensor((K, N), T.float16), C: T.Tensor((M, N), T.float16)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=thread_num) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), T.float16)
            B_shared = T.alloc_shared((block_K, block_N), T.float16)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            T.use_swizzle(panel_size=10, enable=enable_rasteration)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])
    return kernel

# 调用时自动搜索最优配置
best = matmul(1024, 1024, 1024)
print(f"Best config: {best.config}")
```

**特点**：
- `@autotune` 装饰器在 `@tilelang.jit` 之上
- 配置空间通过 `configs` 参数传入（list of dict）
- `warmup`/`rep` 控制测量精度
- 首次调用时自动搜索，后续调用直接使用最优配置（进程内缓存）
- 当前验证环境返回 `JITKernel`，可读 `.config` / `.latency`；不返回 `.kernel`
- 适合配置空间 < 1000 种的场景

**参考**：`examples/maca/flash_attention/example_mha_fwd_bshd.py`

### 模式 2：编程模式（AutoTuner）

适用场景：需要自定义 profiling 逻辑、Carver 搜索、正确性检查、或跨进程复用结果。

```python
import tilelang as tl
import tilelang.language as T
from tilelang.autotuner import AutoTuner

# 1. 定义 kernel 工厂函数（参数为 None 时由 configs 填充）
def kernel_factory(block_M=None, block_N=None, block_K=None,
                   num_stages=None, thread_num=None, enable_rasteration=None):
    @T.prim_func
    def main(A: T.Tensor((M, K), T.float16), B: T.Tensor((N, K), T.float16), C: T.Tensor((M, N), T.float16)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=thread_num) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), T.float16)
            B_shared = T.alloc_shared((block_N, block_K), T.float16)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            T.use_swizzle(panel_size=10, enable=enable_rasteration)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[bx * block_N, k * block_K], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.copy(C_local, C[by * block_M, bx * block_N])
    return main

# 2. 定义配置空间
def get_configs(M, N, K, with_roller=False, topk=20):
    if with_roller:
        from tilelang.carver.template import MatmulTemplate
        from tilelang.carver.arch import MACA
        arch = MACA("maca")
        carve_template = MatmulTemplate(
            M=M, N=N, K=K,
            in_dtype=T.float16, out_dtype=T.float16, accum_dtype=T.float32,
        ).with_arch(arch)
        roller_hints = carve_template.recommend_hints(topk=topk)
        configs = []
        for hint in roller_hints:
            block_m, block_n = hint.block
            warp_m, warp_n = hint.warp
            block_rows, block_cols = block_m // warp_m, block_n // warp_n
            configs.append({
                "block_M": block_m, "block_N": block_n,
                "block_K": hint.rstep[0],
                "num_stages": hint.pipeline_stage if hint.pipeline_stage > 1 else 0,
                "thread_num": block_rows * block_cols * 64,  # MACA warp=64
                "enable_rasteration": hint.rasterization_plan is not None,
            })
        return configs
    else:
        return [
            {"block_M": 64, "block_N": 64, "block_K": 32,
             "num_stages": 1, "thread_num": 128, "enable_rasteration": True},
            {"block_M": 128, "block_N": 128, "block_K": 32,
             "num_stages": 1, "thread_num": 256, "enable_rasteration": True},
        ]

# 3. 运行 autotune
autotuner = (
    AutoTuner.from_kernel(kernel=kernel_factory, configs=get_configs(M, N, K, with_roller=False))
    .set_compile_args(out_idx=[-1], target="auto")
    .set_profile_args(
        supply_type=tl.TensorSupplyType.Integer,
        ref_prog=lambda A, B: A @ B.T,   # 正确性参考
        skip_check=False,
        backend="event",                   # 其他 backend 名称以当前版本为准
    )
)
result = autotuner.run(warmup=3, rep=20)

# 4. 使用结果
best_kernel = result.kernel
best_config = result.config
latency = result.latency
print(f"Best: {best_config}, latency: {latency}ms")

# 5. 保存/加载结果（跨进程复用）
result.save_to_disk("./autotune_results")
# 加载：
# from tilelang.autotuner.param import AutotuneResult, CompileArgs
# result = AutotuneResult.load_from_disk("./autotune_results", CompileArgs(...))
```

**特点**：
- `AutoTuner.from_kernel()` 接受 kernel 工厂函数（不是已编译的 kernel）
- `set_compile_args()`：控制编译参数（`out_idx`、`target`）
- `set_profile_args()`：控制 profiling（`supply_type`、`ref_prog`、`backend`）
- `supply_type`：输入 tensor 生成方式（`Integer`、`Uniform`、`Normal`、`Auto`）
- `ref_prog`：正确性参考程序（`lambda A, B: A @ B.T`）
- `backend`：profiling 后端（常用 `event`；其他 backend 名称以当前版本为准）
- 支持 `save_to_disk()`/`load_from_disk()` 跨进程复用
- 适合配置空间 > 1000 种或需要 Carver 搜索的场景

主流程先用手动配置空间完成 correctness 和 latency 验证；Carver 仅作为可选增强，避免当前环境未暴露 MACA device type 时阻塞 AutoTuner。

**Carver 自动搜索**（编程模式专用，可选增强）：
```python
from tilelang.carver.arch import MACA
from tilelang.carver.template import MatmulTemplate

arch = MACA("maca")
template = MatmulTemplate(M=M, N=N, K=K, in_dtype="float16", out_dtype="float16", accum_dtype="float").with_arch(arch)
hints = template.recommend_hints(topk=20)
# hints 包含 block_m, block_n, rstep[0](block_K), pipeline_stage, rasterization_plan
```

如果当前 TileLang/TVM 构建没有暴露 MACA device type（例如导入 `MACA("maca")` 时出现 `kDLMACA` 相关错误），说明 Carver 环境未就绪；此时不要阻塞基本流程，先使用手动配置空间完成 correctness、benchmark 和源码检查。

**参考**：`examples/maca/gemm/example_gemm_autotune.py`

---

## B3. 调试

### 正确性验证

```python
profiler = kernel.get_profiler()
profiler.assert_allclose(ref_program, atol=1e-2, rtol=1e-2)
```

### 查看生成代码

```python
src = kernel.get_kernel_source()
print(src)
```

### 检查关键特征

```python
src = kernel.get_kernel_source()
print("MMA/gemm path:", any(k in src.lower() for k in ["maca/gemm", "builtin", "mma"]))
print("Async copy:", "memcpy_async" in src)
print("Swizzle:", "swizzle" in src.lower())
```

### 运行时调试

```python
T.print(C_local, msg='accumulator:')       # 设备端打印
T.device_assert(gi < N, msg='OOB')         # 设备端断言
```

### 环境变量

| 变量 | 用途 |
|:-----|:-----|
| `TILELANG_VERBOSE=1` | 打印编译过程 |
| `TILELANG_DISABLE_CACHE=1` | 禁用缓存（强制重编译） |

### 调试隔离流程

```
数值不对
├── 1. 检查 accum_dtype（应用 float32 累加）
├── 2. 检查 T.reduce_max/T.reduce_sum 的 clear 参数
├── 3. dump 生成代码（get_kernel_source()）
│   ├── 有 gemm/MMA/intrin 路径 → 继续看 MACA 后端或参数
│   └── 无 gemm/MMA/intrin 路径 → 先查 DSL 层和 shared staging
└── 4. 性能差 → 检查是否有 memcpy_async / swizzle
```

**参考**：`docs/tutorials/debug_tools_for_tilelang.md`（Visual Layout Inference、AutoDD）

---

## B4. 生成代码阅读

`get_kernel_source()` 输出的关键检查点：

```python
src = kernel.get_kernel_source()

# 1. gemm/MMA/intrin 路径 → tensor core 是否启用
any(k in src.lower() for k in ["maca/gemm", "builtin", "mma"])

# 2. 异步拷贝 → global→shared 是否异步
"memcpy_async" in src

# 3. Swizzle → bank conflict 优化
"swizzle" in src.lower()

# 4. Shared memory 大小
import re
smem = re.search(r'extern\s+__shared__\s+\w+\s+\w+\[(\d+)\]', src)
```

**常见问题**：
| 生成代码特征 | 问题 | 修复 |
|:-------------|:-----|:-----|
| 无 gemm/MMA/intrin 相关代码 | T.gemm 可能退化为标量路径 | 检查 A/B 是否在 shared memory，并以当前 backend 源码命名为准 |
| 无 async copy | 同步拷贝 | 使用 `T.maca_async_copy` |
| 大量 if/else | 边界检查冗余 | 确保 tile 对齐 |

---

## B5. 源码生成与修改注入

tilelang 将 Python DSL 编译为 C++ 源码，然后由 mxcc 编译为二进制。可以在编译前 dump 源码、修改后重新编译，用于调试和深度优化。

### Dump 生成的源码

```python
# 方法 1：运行时获取
kernel = my_kernel.compile(a, b)
src = kernel.get_kernel_source()  # 返回生成的 C++ 源码字符串

# 方法 2：自动保存到文件
@tilelang.jit(out_idx=[-1], debug_root_path="./debug_src")
def my_kernel(...):
    ...
# 编译后自动生成：
#   ./debug_src/tilelang_jit_kernel_my_kernel.c    （设备端 kernel 源码）
#   ./debug_src/tilelang_jit_program_my_kernel.py  （TIR 程序）
```

### 注入外部 C 源码

使用 `T.import_source()` 在 kernel 中注入外部 C 代码（如自定义 intrinsic、dequant 函数）：

```python
import tilelang.language as T

# 准备外部 C 源码
custom_code = """
__device__ __forceinline__ float custom_dequant(int val, float scale) {
    return (float)val * scale;
}
"""

@T.prim_func
def kernel(...):
    with T.Kernel(...) as (bx, by):
        T.import_source(custom_code)  # 注入到生成的 kernel 代码前
        # 后续可用 T.call_extern("custom_dequant", ...) 调用
```

**适用场景**：
- 注入自定义 intrinsic 或 dequant 函数
- 注入外部库的 device 函数
- 调试时注入 printf 或 assert

### 修改生成源码后重新编译

```python
# 1. dump 生成的源码
kernel = my_kernel.compile(a, b)
src = kernel.get_kernel_source()
with open("kernel_src.c", "w") as f:
    f.write(src)

# 2. 修改源码（如调整 shared memory 布局、添加调试打印）
# ... 编辑 kernel_src.c ...

# 3. 重新编译（使用 mxcc）
import subprocess
subprocess.run(["mxcc", "-c", "kernel_src.c", "-o", "kernel.o"])
```

**注意**：修改生成源码仅用于调试和实验。`--maca-arch` 等架构参数不要硬编码示例值；需要时先用当前 SDK/设备查询确认合法取值，再写入命令。生产环境应通过调整 tilelang DSL 参数来控制生成结果。

**参考**：`examples/maca/gemm/example_gemm_intrinsics.py`（使用 `TensorCoreIntrinEmitter` 注入 MMA intrinsic）

---

# 附录

## 安装

```bash
# Docker（推荐）
docker pull cr.metax-tech.com/public-library/maca-pytorch:3.3.0.4-torch2.6-py310-ubuntu24.04-amd64

# 源码
git clone --recursive https://github.com/tile-ai/tilelang-metax.git
cd tilelang-metax
USE_MACA=ON cmake -B build && make -C build -j 32
```

**环境变量**：
```bash
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/path/to/tilelang-metax/python:$PYTHONPATH
```

## 环境变量

| 变量 | 用途 |
|:-----|:-----|
| `TILELANG_VERBOSE=1` | 编译详细信息 |
| `TILELANG_DISABLE_CACHE=1` | 禁用缓存 |
| `TILELANG_CACHE_DIR` | 缓存目录 |
| `TILELANG_TARGET` | 编译目标（auto/cuda/hip） |

## 相关技能分流

| 场景 | 转到 |
|:-----|:-----|
| C++ 手写 kernel | `maca-cute` |
| 全流程优化工作流 | `maca-kernel-dev-and-opt` |
| Kernel 性能分析 | `maca-kernel-profiling` |
| 通用优化方法论 | `maca-kernel-optimization` |
| mcBLAS 库调用 | `maca-mcblas-api` |
| mxcc 编译器 | `maca-mxcc-compiler-guide` |

## 参考资源

- `references/tilelang-api-quickref.md`：API 速查表
- `references/tilelang-maca-diff.md`：MACA 差异对照
- `references/tilelang-optimization-playbook.md`：优化检查清单
- `references/tilelang-typical-patterns.md`：典型 kernel 模式
- 上游文档：https://tile-ai.github.io/
- 上游示例：`examples/maca/`（完整示例不随本仓库打包；以当前 TileLang checkout/安装包为准）
