# TileLang MACA 后端与 CUDA 差异对照

## 硬件层面

| 特性 | CUDA (NVIDIA) | MACA (MetaX) |
|:-----|:--------------|:-------------|
| Warp size | 32 | **64** |
| MMA 形状 | 多种（16x8x16, 32x8x16 等） | 当前资料示例以 `MACA_16x16x16_F32F16F16F32` 为主；具体形状以当前 backend 为准 |
| TMA (Tensor Memory Access) | H100+ 支持 | 当前资料未证明已支持；写代码前以当前 backend 查询结果为准 |
| 异步拷贝指令 | `cp.async` / `cp.async.bulk` | `maca_memcpy_async` / BSM |
| 编译器 | `nvcc` | `mxcc`（`$MACA_PATH/mxgpu_llvm/bin/mxcc`） |
| Runtime | CUDA runtime (`cuda_runtime.h`) | mc runtime (`mcr/mc_runtime.h`) |
| 错误类型 | `cudaError_t` | `mcError_t` |
| 错误查询 | `cudaGetErrorString` | `mcGetErrorName` |
| 向量 load 宽度 | 32/64/128/256-bit | 32/64/128/256-bit + BSM 128-bit 直传 |
| 架构检测 | `nvidia-smi` / `__CUDA_ARCH__` | `macainfo` / `xcore` + 命名 |
| 设备查询 API | `cudaDeviceGetAttribute` | `libmcruntime.so` ctypes / `tvm.device(kDLMACA)` |

## tilelang API 层面

### MACA 独有 API

| API | 用途 | CUDA 等价物 |
|:----|:-----|:------------|
| `T.alloc_maca_barrier()` | 分配 MACA barrier | `T.alloc_barrier(count)`（H100+） |
| `T.maca_async_copy(src, dst, barrier=bar)` | MACA 异步 global→shared | `T.copy` 或 `T.async_copy` |
| `T.maca_barrier_arrive_and_wait(bar)` | MACA barrier 同步 | `T.sync_threads()` 或 mbarrier wait |

### 行为差异

| 操作 | CUDA 行为 | MACA 行为 |
|:-----|:----------|:----------|
| `T.copy(src, dst)` global→shared | 可能用 `cp.async` | 当前资料示例多为 `ld.global` + `st.shared` 路径；实际 lowering 以当前 backend 为准 |
| `T.gemm(A, B, C)` | 多种 MMA 指令 | 当前资料示例以 `MACA_16x16x16_F32F16F16F32` 为主；具体形状以当前 backend 为准 |
| `T.sync_threads()` | `__syncthreads()` | `__syncthreads()`（相同） |
| warp shuffle mask | `uint32` | `uint64` |
| warp shuffle width | 32 | 64 |
| `have_tma()` | True（H100+） | 当前资料未证明支持；以当前 backend 查询结果为准 |

### 编译流程差异

**CUDA 路径**：
```
Python DSL → TIR → NVCC → .cubin → CUDA runtime
```

**MACA 路径**：
```
Python DSL → TIR → mxcc → backend 实际产物 → mc runtime
```

- MACA 通过 `tilelang/contrib/mxcc.py` 调用 `mxcc`
- 产物后缀和 IR key 以当前 backend 实际输出为准；不要预设一定存在 `.mcbin`、`.mcir`、`.fatbin` 或其他固定文件
- 架构命名：以当前 SDK/CLI 实际输出为准，避免把示例命名写成固定规则
- 通过 `macainfo` 命令检测设备架构

## MACA 编程模式候选

### GEMM 模式对比

**CUDA 标准模式**：
```python
for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
    T.copy(A[by * BM, k * BK], A_shared)
    T.copy(B[k * BK, bx * BN], B_shared)
    T.gemm(A_shared, B_shared, C_local)
```

**MACA 异步候选模式**：
```python
bar = T.alloc_maca_barrier()
for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
    T.maca_async_copy(A[by * BM, k * BK], A_shared, barrier=bar)
    T.maca_async_copy(B[k * BK, bx * BN], B_shared, barrier=bar)
    T.gemm(A_shared, B_shared, C_local, mbar=bar)
```

如果当前版本的示例使用显式 wait 写法，则在 `T.gemm` 前调用 `T.maca_barrier_arrive_and_wait(bar)`；两种写法的可用性和性能都要以当前后端、生成源码和 correctness check 为准。

### 线程配置差异

| 配置 | CUDA 典型值 | MACA 启发式起点 |
|:-----|:------------|:------------|
| threads per block | 128（4 warps × 32） | **256**（4 warps × 64） |
| num_stages | 2-4 | **0-2**（倾向更少显式流水） |
| block_M × block_N | 64×64, 128×128 | **128×128**（默认启发值） |
| block_K | 32-64 | **128**（默认启发值） |

### Autotune 启发式起点（MACA）

```python
# tilelang MACA 启发值
{
    "block_M": 128,
    "block_N": 128,
    "block_K": 128,
    "num_stages": 0,        # 不使用 T.Pipelined 自动流水
    "thread_num": 256,      # 4 warps × 64
    "enable_rasteration": True  # L2 swizzle
}
```

## C++ 模板层差异

### 头文件位置

| 功能 | CUDA 路径 | MACA 路径 |
|:-----|:----------|:----------|
| 通用定义 | `src/tl_templates/cuda/common.h` | `src/tl_templates/maca/common.h` |
| GEMM | `src/tl_templates/cuda/gemm.h` | `src/tl_templates/maca/gemm.h` |
| 拷贝 | `src/tl_templates/cuda/copy.h` | `src/tl_templates/maca/copy.h` |
| Intrinsic | `src/tl_templates/cuda/intrin.h` | `src/tl_templates/maca/intrin.h` |
| 低精度辅助模板 | `src/tl_templates/cuda/fp8.h` | `src/tl_templates/maca/maca_fp8.h`，不等同于默认证明 FP8 MMA 可用 |

### MMA 指令

- CUDA：使用 `mma.sync` 指令，支持多种形状（16x8x16, 32x8x16 等）
- MACA：当前资料示例使用 `MACA_16x16x16_F32F16F16F32`，通过 CuTe `GemmTensorOp` 模板；实际 math path 以当前生成源码中的 builtin / intrinsic 为准

### BSM Intrinsic

MACA 独有的 Buffer Shared Memory 直传：
```cpp
__builtin_mxc_ldg_b128_bsm(dst_shared_addr, src_global_addr)
```
支持 global→shared 的 128-bit 直接加载，无需经过 register。

## 已知问题

### FlattenBuffer predicated maca_memcpy_async bug

**症状**：使用带 predicate 的 5 参数 `maca_memcpy_async` 时，`FlattenBuffer` pass 崩溃。

**原因**：`flatten_buffer.cc` 假设 barrier 总是在 `args[3]`，但 predicated 形式中 predicate 占据 `args[3]`，barrier 移到 `args[4]`。

**修复**：应用 `tl_maca_cp_async_fix.patch`，更新 `flatten_buffer.cc`、`legalize_safe_memory_access.cc` 和 MACA codegen。

## Python 模块差异

| 模块 | CUDA | MACA |
|:-----|:-----|:-----|
| Intrinsics | `tilelang/cuda/` | `tilelang/maca/intrinsics/` |
| MMA Generator | CUDA MMA shapes | `tilelang/maca/intrinsics/macro/mma_macro_generator.py`（16x16） |
| Layout | CUDA layout functions | `tilelang/maca/intrinsics/layout/mma_layout.py` |
| GEMM Op | CUDA GEMM lowering | `tilelang/maca/op/gemm/gemm_mma.py` |
| Carver Arch | `CUDA("cuda")` | `MACA("maca")` |
| Compiler | nvcc wrapper | `tilelang/contrib/mxcc.py` |
