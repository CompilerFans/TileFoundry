# MXMACA C++ 编程指南要点

<!-- tl;dr: Official guide excerpts — __builtin_assume_aligned/assume/expect/unreachable, __launch_bounds__(maxT, minB), #pragma unroll, Warp Shuffle (shfl_sync/up/down/xor with 64-bit mask), Warp Vote (all/any/ballot/activemask), Warp Match, Warp Matrix (MMA via wmma::fragment), Cooperative Groups (tiled_partition/coalesced_group), memcpy_async, inline assembly, C500-specific: Warp=64 (never hardcode 32), 16-byte alignment recommended -->

本文档提取自 `曦云系列_通用计算 GPU_MXMACAC++编程指南_CN_V03.pdf`，聚焦与性能优化相关的语言特性。完整 API 参考请查阅原始 PDF。

---

## 编译器优化提示函数

### `__builtin_assume_aligned()`

```cpp
void *__builtin_assume_aligned(const void *exp, size_t align)
void *__builtin_assume_aligned(const void *exp, size_t align, <integral> offset)
```

让编译器假设指针至少按 `align` 字节对齐，帮助生成更优的向量化访存指令。

```cpp
void *res = __builtin_assume_aligned(ptr, 32);     // 假设 32 字节对齐
void *res = __builtin_assume_aligned(ptr, 32, 8);   // 假设 (char*)res - 8 按 32 字节对齐
```

### `__builtin_assume()`

```cpp
void __builtin_assume(bool exp)
```

让编译器假设布尔表达式为 true，帮助消除不必要的分支和优化代码路径。运行时不为 true 则行为未定义。

### `__builtin_expect()`

```cpp
long __builtin_expect(long exp, long c)
```

提示编译器分支预测信息，指导代码布局优化。

### `__builtin_unreachable()`

```cpp
void __builtin_unreachable()
```

告知编译器某代码路径不可达，帮助消除死代码和优化控制流。

---

## Launch Bounds

```cpp
__global__ void
__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiProcessor)
MyKernel(...)
{
    ...
}
```

- **maxThreadsPerBlock**: 每个 Block 的最大线程数。编译器据此派生寄存器使用上限，确保该数量的线程可驻留在多处理器上
- **minBlocksPerMultiProcessor** (可选): 期望驻留在每个多处理器上的最小 Block 数量

编译器在寄存器使用超过上限时会降低寄存器使用 (以更多 Local Memory 或指令为代价)，从而提升 Occupancy。

---

## #pragma unroll

```cpp
#pragma unroll          // 完全展开 (循环次数为常量时)
#pragma unroll 4        // 展开因子为 4
#pragma unroll 1        // 不展开
```

编译器默认展开小次数循环。`#pragma unroll` 可指示编译器展开任意循环。对于已知的常量循环次数，完全展开可以消除循环开销并启用更多指令级优化。

---

## Warp Shuffle 函数

C500 支持在 Warp 内不通过 Shared Memory 进行线程间数据交换:

| 函数 | 说明 |
|------|------|
| `__shfl_sync(mask, var, srcLane, width)` | 从 srcLane 获取 var 值广播 |
| `__shfl_up_sync(mask, var, delta, width)` | 从 laneID - delta 获取 var 值 |
| `__shfl_down_sync(mask, var, delta, width)` | 从 laneID + delta 获取 var 值 |
| `__shfl_xor_sync(mask, var, laneMask, width)` | 从 laneID ^ laneMask 获取 var 值 |

- `width` 必须是 2 的幂，且 ≤ warpSize (64)。若 `width < warpSize`，Warp 被分割为子 Group 独立操作
- `mask` 指定参与线程 (C500 64 位掩码: `0xFFFFFFFFFFFFFFFF`)

### Warp Vote 函数

| 函数 | 说明 |
|------|------|
| `__all_sync(mask, predicate)` | 所有参与线程 predicate 非零则返回非零 |
| `__any_sync(mask, predicate)` | 任一参与线程 predicate 非零则返回非零 |
| `__ballot_sync(mask, predicate)` | 返回 64 位掩码，第 N 位 = predicate(N) |
| `__activemask()` | 返回当前 Warp 中活跃线程的 64 位掩码 |

### Warp Match 函数

| 函数 | 说明 |
|------|------|
| `__match_any_sync(mask, value)` | 返回掩码，标记 Warp 内具有相同 value 的线程 |
| `__match_all_sync(mask, value, pred)` | 所有线程 value 相同则 pred 设为 true |

---

## Warp Matrix 函数 (MMA)

C++ Warp Matrix 操作用于求解 `D = A × B + C`，需要 Warp 中所有线程共同完成:

```cpp
// 声明矩阵分片
wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

// 从内存加载矩阵分片
wmma::load_matrix_sync(a_frag, A_ptr, lda);
wmma::load_matrix_sync(b_frag, B_ptr, ldb);

// 执行矩阵乘加
wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

// 存储结果
wmma::store_matrix_sync(C_ptr, c_frag, ldc, wmma::mem_row_major);
```

支持的矩阵形状: 16×16×16, 32×8×16, 8×32×16

---

## Cooperative Groups

MXMACA 支持 Cooperative Groups 编程模型，允许显式管理线程组:

| 组类型 | 粒度 | 说明 |
|--------|------|------|
| `thread_block` | Block | 隐式组，`cg::this_thread_block()` |
| `grid_group` | Grid | 隐式组，`cg::this_grid()` |
| `tiled_partition` | Warp/SubWarp | 将 Block 分割为 Tile |
| `coalesced_group` | 任意 | 从当前活跃线程创建显式组 |

**同步**: `cg::sync(group)` — 更细粒度的同步控制，替代 `__syncthreads()`

---

## memcpy_async

异步拷贝 API，允许在计算期间后台进行 Global ↔ Shared Memory 数据传输:

```cpp
// 从 Global Memory 异步拷贝到 Shared Memory
auto dest = cg::memcpy_async(group, smem, global_ptr, sizeof(T) * n);
// ... 计算独立工作 ...
cg::wait(dest);  // 等待拷贝完成
```

---

## 内联汇编

MXMACA 支持在 Kernel 中嵌入汇编指令，用于精细控制指令调度:

```asm
asm volatile("add_u32 %0, %1, %2" : "=r"(result) : "r"(a), "r"(b));
```

汇编中可直接使用 C500 ISA 指令，如 `ldg_b128`、`mma`、`barrier` 等。

---

## 动态 Global 内存操作

Device 侧动态内存分配:

```cpp
__global__ void kernel() {
    int* p = (int*)malloc(sizeof(int) * 100);  // Per-thread 分配
    free(p);
}
```

支持 Per-Thread 和 Per-Thread-Block 分配模式。

---

## 性能相关注意事项

1. 每个 Kernel 使用的寄存器越少，多处理器上可驻留的 Thread 和 Block 越多 → 提升 Occupancy
2. Device 侧自动变量默认放在寄存器中，但编译器可能将其放入显存 (Local Memory) 导致性能瓶颈
3. `__syncwarp()` 可替代 `__syncthreads()` 用于 Warp 内同步，开销更低
4. 全局和共享内存建议按 **16 字节对齐** 以获得最佳性能
5. Kernel 边界带来隐式状态无效化和潜在性能影响
6. 使用 `__launch_bounds__` 主动帮助编译器优化寄存器分配
7. Warp Size 在 C500 上为 64，编写 Warp-Synchronize 代码时不可硬编码为 32

---

## 相关页面

- [MXMACA 语言与编译器](mxmaca-language-compiler.md) — 语言特性与编译流程
- [Kernel 优化技巧](../cuda_ops/kernel-optimization.md) — 优化 Checklist & 三大支柱
- [GEMM 优化技术](../gemm/gemm-optimization.md) — MMA 指令与 Warp Matrix 操作
- [Kernel 编程入门: Reduction](../guide/kernel-reduction.md) — Warp Shuffle 实践
