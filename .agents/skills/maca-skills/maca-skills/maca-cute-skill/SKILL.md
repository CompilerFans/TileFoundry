---
name: maca-cute
description: "Use when the task is to write, review, or debug MXMACA C++ code that explicitly uses CuTe/mctlass primitives such as Shape/Stride/Layout, Tensor, local_tile, local_partition, TiledCopy, TiledMMA, Swizzle, or MACA MMA atoms."
---

# MXMACA CuTe 原语指南

版本：v1.1（2026-06-29）

CuTe 提供 layout 代数和 tiled compute 原语。在端到端算子/内核开发或优化工作流中，本技能作为 `maca-kernel-dev-and-opt` 下的 CuTe 专项实现入口；它只覆盖 CuTe 自身 API 的使用，不涉及 pipeline 调度（→ `maca-kernel-optimization`）、epilogue 融合（→ `maca-gemm-optimization`）、profiling（→ `maca-kernel-profiling`）等外围话题。

## 本技能覆盖范围

- CuTe 核心 API：Shape/Stride/Layout、Tensor、local_tile、local_partition
- CuTe TiledCopy：global↔shared↔register 的结构化 copy
- CuTe TiledMMA：tensor core 计算的结构化封装
- CuTe Swizzle：shared memory bank conflict 消除
- MACA MMA atom 选择（5 种 atom）
- CuTe GEMM 最小工作流

## 本技能不覆盖

- Pipeline / 同步策略（arrive_gvmcnt/TSYNC）→ `maca-kernel-optimization`
- Epilogue 融合（bias/activation/residual）→ `maca-gemm-optimization`
- Warp 级 reduce/scan → `maca-cub`
- Profiling / 计时 → `maca-kernel-profiling`
- DSL 级 kernel 编写 → `maca-tilelang` / `maca-triton`
- mcBLAS 库调用 → `maca-mcblas-api`
- CUDA → MXMACA 迁移 → `maca-cu-bridge-porting`
- 端到端算子/内核开发或优化工作流 → `maca-kernel-dev-and-opt`
- GEMM 专项深度优化 → `maca-gemm-optimization`

---

## 1. CuTe 核心 API

### 1.1 Shape / Stride / Layout

```cpp
#include <cute/layout.hpp>
using namespace cute;

// Shape: 张量维度
Shape<int, int, int> shape(128, 128, 64);

// Stride: 内存布局
Stride<Int<1>, int, int> stride(1, 128, 8192);  // row-major

// Layout = Shape + Stride
auto layout = make_layout(shape, stride);

// 编译期常量 vs 运行期变量
Shape<_128, _64> static_shape;   // 编译期（enable 更多优化）
Shape<int, int> dynamic_shape;   // 运行期
```

### 1.2 Tensor

```cpp
#include <cute/tensor.hpp>

// Global tensor
auto mA = make_tensor(ptr_A, make_layout(make_shape(M, K), make_stride(ldA, 1)));

// Shared memory tensor
auto sA = make_tensor(make_smem_ptr(smem_A), make_layout(make_shape(BM, BK), make_stride(BK, 1)));

// Register fragment
auto rA = make_tensor<float>(make_shape(_16{}, _16{}));
```

### 1.3 local_tile — CTA 级分块

```cpp
// 每个矩阵用独立的 2D tiler
auto tA = local_tile(mA, make_shape(BM, BK), make_coord(blockIdx.y, _));
auto tB = local_tile(mB, make_shape(BN, BK), make_coord(blockIdx.x, _));
auto tC = local_tile(mC, make_shape(BM, BN), make_coord(blockIdx.y, blockIdx.x));
```

### 1.4 local_partition — 线程级分工

```cpp
auto thr_layout = make_layout(make_shape(NumThreads, 1));
auto tA_thr = local_partition(tA, thr_layout, threadIdx.x);
auto tB_thr = local_partition(tB, thr_layout, threadIdx.x);
auto tC_thr = local_partition(tC, thr_layout, threadIdx.x);

// 获取维度信息
size<0>(tA)  // BM
size<1>(tA)  // BK
size<2>(tA)  // K tiles
```

---

## 2. MACA MMA Atom

MACA SDK 提供 5 种 MMA atom（在 `/opt/maca/include/cute/arch/mma_sm80.hpp` 中定义）：

| Atom | Shape_MNK | 数据类型 | Builtin |
|:-----|:----------|:---------|:--------|
| `MACA_16x16x16_F32F16F16F32` | 16×16×16 | FP16→FP32 | `__builtin_mxc_mma_16x16x16f16` |
| `MACA_16x16x32_F32F16F16F32` | 16×16×32 | FP16→FP32 | 2× `__builtin_mxc_mma_16x16x16f16` |
| `MACA_16x16x16_F32BF16BF16F32` | 16×16×16 | BF16→FP32 | `__builtin_mxc_mma_16x16x16bf16` |
| `MACA_16x16x32_F32BF16BF16F32` | 16×16×32 | BF16→FP32 | 2× `__builtin_mxc_mma_16x16x16bf16` |
| `MACA_16x16x16_I32I8I8I32` | 16×16×16 | INT8→INT32 | `__builtin_mxc_mma_16x16x16i8` |

**关键约束**：
- 所有 atom 的 `ThrID = Layout<_64>`（warp size = 64）
- 不要使用 SM75/SM80 atom（`CUTE_ARCH_MMA_SM75_ENABLED` 未定义）
- 必须使用 `MACA_*` 前缀的 atom

---

## 3. TiledMMA — 结构化 MMA

### 3.1 创建 TiledMMA

```cpp
#include <cute/atom/mma_atom.hpp>

// 选择 MMA atom
using MMAAtom = MMA_Atom<MACA_16x16x16_F32F16F16F32>;

// 创建 TiledMMA（warp 布局）
// MACA: 4 warps × 64 threads = 256 threads
auto tiled_mma = make_tiled_mma(MMAAtom{},
                                 Layout<Shape<_2, _2>>{});  // 2×2 warp 布局
```

### 3.2 获取线程级视图

```cpp
auto thr_mma = tiled_mma.get_slice(threadIdx.x);

// 创建 fragment（只创建布局，不加载数据！）
auto rA = thr_mma.partition_fragment_A(sA);  // A fragment 布局
auto rB = thr_mma.partition_fragment_B(sB);  // B fragment 布局
auto rC = thr_mma.partition_fragment_C(make_tensor<float>(make_shape(_16{}, _16{})));  // C accumulator fragment

// 从 shared memory 加载数据到 fragment（关键步骤）
auto sA_part = thr_mma.partition_A(sA);  // shared → register 映射
auto sB_part = thr_mma.partition_B(sB);
copy(sA_part, rA);  // 加载 A
copy(sB_part, rB);  // 加载 B
```

**注意**：`partition_fragment_A/B` 只创建 register fragment 的布局，不加载数据。必须用 `partition_A/B` + `copy` 从 shared memory 加载。

### 3.3 执行 MMA

```cpp
clear(rC);
for (int k = 0; k < K_tiles; ++k) {
    // Global → Shared（手动 copy 或 TiledCopy）
    // Shared → Register（必须显式加载）
    copy(thr_mma.partition_A(sA), rA);
    copy(thr_mma.partition_B(sB), rB);
    gemm(tiled_mma, rA, rB, rC);  // 累加到 rC
}
```

### 3.4 Warp 布局选择

| Warp 数 | Layout<Shape> | 适用 |
|:--------|:--------------|:-----|
| 4 (256 threads) | `<_2, _2>` | 128×128 CTA |
| 4 (256 threads) | `<_4, _1>` | 256×64 CTA |
| 4 (256 threads) | `<_1, _4>` | 64×256 CTA |
| 8 (512 threads) | `<_4, _2>` | 256×128 CTA |

---

## 4. MMA Layout — Fragment 映射

CuTe 的 MMA layout 定义了 A/B/C fragment 中元素到线程的映射关系。对于 MACA 16x16x16 MMA：

### 4.1 Fragment Shape

```
MMA tile: 16×16（M×K for A, N×K for B, M×N for C）
Per-thread fragment: 4 register values（float[4] for C, uint32_t[2] for A/B）
Per-warp layout: Shape<Shape<_16,_4>, _4> = (64, 4), ThrID = 64 threads
```

每 64 个线程（1 warp）协作处理一个 16×16 的 MMA tile，每线程持有 4 个寄存器值。

### 4.2 TiledMMA 的 warp 布局

```cpp
// 4 warps (256 threads) 处理 128x128 CTA tile
// 每个 warp 处理 64x64 的子 tile（4 个 16x16 MMA）
auto tiled_mma = make_tiled_mma(
    MMA_Atom<MACA_16x16x16_F32F16F16F32>{},
    Layout<Shape<_2, _2>>{}  // 2×2 warp 布局
);

// warp 布局选择：
// <_2, _2>: 2×2 = 4 warps, 每 warp 处理 M/2 × N/2
// <_4, _1>: 4×1 = 4 warps, 每 warp 处理 M/4 × N
// <_1, _4>: 1×4 = 4 warps, 每 warp 处理 M × N/4
```

### 4.3 Fragment 到 Shared Memory 的映射

```cpp
// partition_fragment_A: 每个 warp 的 A fragment 视图
auto rA = thr_mma.partition_fragment_A(sA);
// rA shape: (16, 16) per warp — 对应 MMA 的 K 维和 M 维

// partition_fragment_B: 每个 warp 的 B fragment 视图
auto rB = thr_mma.partition_fragment_B(sB);
// rB shape: (16, 16) per warp — 对应 MMA 的 K 维和 N 维

// partition_fragment_C: 每个 warp 的 C accumulator
auto rC = thr_mma.partition_fragment_C(make_tensor<float>(make_shape(_16{}, _16{})));  // C accumulator fragment
// rC shape: (16, 16) per warp — 对应 MMA 的 M 维和 N 维
```

### 4.4 Shared Memory Layout 与 MMA 的配合

shared memory layout 需要满足两个方向的访问：
- **写入方向**：global → shared 的连续写入
- **读取方向**：MMA 指令的连续读取

```cpp
// A: row-major, BK 为 leading dimension
auto sA_layout = make_layout(make_shape(BM, BK), make_stride(BK, 1));

// B: row-major, BK 为 leading dimension（K 维连续）
auto sB_layout = make_layout(make_shape(BN, BK), make_stride(BK, 1));

// Swizzle 消除 bank conflict
auto sA_swizzled = composition(Swizzle<2, 0, 3>{}, sA_layout);
```

### 4.5 常见问题

| 问题 | 原因 | 解决 |
|:-----|:-----|:-----|
| MMA 结果全零 | fragment 未清零 | `T.clear(C_local)` 或 `clear(rC)` |
| MMA 结果错位 | shared layout 与 MMA 访问方向不匹配 | 检查 stride 是否正确 |
| Bank conflict | shared 访问模式冲突 | 使用 swizzle 或 padding |
| 寄存器溢出 | fragment 太大 | 减小 tile size 或减少 num_stages |

---

## 5. TiledCopy — 结构化 Copy

### 5.1 Copy Atom 选择

```cpp
#include <cute/atom/copy_atom.hpp>

// 通用 copy（同步）
using CopyAtom = Copy_Atom<DefaultCopy, float>;

// MACA 异步 copy（实际为同步 fallback）
using CopyAtom = Copy_Atom<MACA_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, float>;

// MACA 转置 load（arch 1500/1600）
using CopyAtom = Copy_Atom<MACA_LDS_TRANS_4X16, float>;
```

**MACA 注意**：`MACA_CP_ASYNC_CACHEGLOBAL` 的行为与流水同步实现需按当前 SDK / backend 版本核对；如果生成代码里出现 `arrive_gvmcnt` / `TSYNC`，再以实际代码和当前文档解释，不要把它写成跨版本固定事实。

### 5.2 TiledCopy 创建与使用

```cpp
// 创建 TiledCopy
auto tiled_copy = make_tiled_copy(CopyAtom{},
                                   Layout<Shape<_32, _8>>{},   // thread layout
                                   Layout<Shape<_4, _4>>{});   // value layout

// 获取线程级视图
auto thr_copy = tiled_copy.get_slice(threadIdx.x);
auto src = thr_copy.partition_S(global_tensor);  // source
auto dst = thr_copy.partition_D(shared_tensor);   // destination

// 执行 copy
tiled_copy(src, dst);
```

### 5.3 分别为 A/B 配置 TiledCopy

```cpp
// A 和 B 可以有不同的 TiledCopy
auto tiled_copy_A = make_tiled_copy_A(CopyAtom{}, tiled_mma);
auto tiled_copy_B = make_tiled_copy_B(CopyAtom{}, tiled_mma);

auto thr_copy_A = tiled_copy_A.get_slice(threadIdx.x);
auto thr_copy_B = tiled_copy_B.get_slice(threadIdx.x);
```

---

## 6. Swizzle — Bank Conflict 消除

### 6.1 CuTe Swizzle API

```cpp
// Swizzle<BBits, MBase, SShift>
// BBits: 被 XOR 的位数
// MBase: XOR 的起始位
// SShift: XOR 的偏移
auto swizzle = Swizzle<2, 0, 3>{};

// 应用到 shared memory layout
auto smem_layout = composition(Swizzle<2, 0, 3>{},
                                make_layout(make_shape(BM, BK), make_stride(BK, 1)));
```

### 6.2 MXMACA bank size = 4 bytes

Swizzle 参数需根据 4-byte bank size 调整。具体参数取决于 MMA 指令的 shared memory 访问模式。

### 6.3 手写 XOR vs CuTe Swizzle

生产 kernel 使用手写 XOR（如 `(4 * i + lane / 16) ^ lds_row`）。迁移到 CuTe Swizzle 需要：
1. 将手写 XOR 公式转换为 `Swizzle<BBits,MBase,SShift>` 参数
2. 用测试验证 byte-offset 等价性
3. 详细 playbook 见 `references/cute-gemm-playbook.md`

---

## 7. CuTe GEMM 最小工作流

```cpp
// 1. Global tensors (2D: A[M,K], B[N,K], C[M,N])
auto mA = make_tensor(ptr_A, make_layout(make_shape(M, K), make_stride(ldA, 1)));
auto mB = make_tensor(ptr_B, make_layout(make_shape(N, K), make_stride(ldB, 1)));
auto mC = make_tensor(ptr_C, make_layout(make_shape(M, N), make_stride(ldC, 1)));

// 2. CTA tiler — 每个矩阵用独立的 2D tiler
auto tA = local_tile(mA, make_shape(BM, BK), make_coord(blockIdx.y, _));
auto tB = local_tile(mB, make_shape(BN, BK), make_coord(blockIdx.x, _));
auto tC = local_tile(mC, make_shape(BM, BN), make_coord(blockIdx.y, blockIdx.x));

// 3. Shared memory
auto sA = make_tensor(make_smem_ptr(smem_A), make_layout(make_shape(BM, BK), make_stride(BK, 1)));
auto sB = make_tensor(make_smem_ptr(smem_B), make_layout(make_shape(BN, BK), make_stride(BK, 1)));

// 4. TiledMMA + TiledCopy
auto tiled_mma = make_tiled_mma(MMA_Atom<MACA_16x16x16_F32F16F16F32>{},
                                 Layout<Shape<_2, _2>>{});
auto tiled_copy_A = make_tiled_copy_A(Copy_Atom<DefaultCopy, float>{}, tiled_mma);
auto tiled_copy_B = make_tiled_copy_B(Copy_Atom<DefaultCopy, float>{}, tiled_mma);

auto thr_mma = tiled_mma.get_slice(threadIdx.x);
auto thr_copy_A = tiled_copy_A.get_slice(threadIdx.x);
auto thr_copy_B = tiled_copy_B.get_slice(threadIdx.x);

auto rA = thr_mma.partition_fragment_A(sA);
auto rB = thr_mma.partition_fragment_B(sB);
auto rC = thr_mma.partition_fragment_C(make_tensor<float>(make_shape(_16{}, _16{})));  // C accumulator fragment

// 5. K-loop — 手动迭代 K 维 tile
int num_k_tiles = (K + BK - 1) / BK;
clear(rC);
for (int k = 0; k < num_k_tiles; ++k) {
    // global -> shared (手动 copy，因为 local_tile 不含 K 维)
    auto tA_k = local_tile(mA, make_shape(BM, BK), make_coord(blockIdx.y, k));
    auto tB_k = local_tile(mB, make_shape(BN, BK), make_coord(blockIdx.x, k));
    tiled_copy_A(thr_copy_A.partition_S(tA_k), thr_copy_A.partition_D(sA));
    tiled_copy_B(thr_copy_B.partition_S(tB_k), thr_copy_B.partition_D(sB));
    __syncthreads();

    // shared -> register + MMA
    // partition_fragment_* 只创建 register fragment 的 layout；实际代码必须
    // 用匹配的 TiledCopy / copy 把 shared 数据装入 rA/rB，再传给 gemm。
    copy(thr_copy_A.partition_S(sA), rA);
    copy(thr_copy_B.partition_S(sB), rB);
    gemm(tiled_mma, rA, rB, rC);
    __syncthreads();
}

// 6. Writeback
auto tC_thr = thr_mma.partition_C(tC);
copy(rC, tC_thr);
```

**注意**：此为最小工作流，不含 pipeline、epilogue 融合、边界 predication。完整 GEMM 优化见 `maca-gemm-optimization`。

---

## 8. 真实 Kernel 中的 CuTe 使用参考：FlashAttention

FlashAttention-2 的 MACA 移植材料可作为 CuTe 在真实 kernel 中使用的参考。当前仓库没有打包 `tilelang/ref_proj/flashattn/`；如果本地项目存在该路径，再按实际文件核对下面片段。

### 8.1 MMA Atom 选择（条件编译）

```cpp
// kernel_traits.h: 根据数据类型选择 MMA atom
#if defined(__MACA_ARCH__)
    using MMA_Atom_Arch = std::conditional_t<
        std::is_same_v<elem_type, mctlass::half_t>,
        MMA_Atom<MACA_16x16x16_F32F16F16F32>,    // FP16
        MMA_Atom<MACA_16x16x16_F32BF16BF16F32>>;  // BF16
    using ValLayoutMNK = Layout<Shape<_1, _1, _1>>;  // MACA: 单值 layout
#else
    using MMA_Atom_Arch = MMA_Atom<SM75_16x8x8_F32F16F16F32_TN>;
    using ValLayoutMNK = Layout<Shape<_1, _2, _2>>;  // NVIDIA: 2x2 值 layout
#endif
```

**关键差异**：MACA 使用 `ValLayoutMNK = <1,1,1>`（每线程 1 值），NVIDIA 使用 `<1,2,2>`（每线程 4 值）。

### 8.2 TiledMMA 配置

```cpp
// kernel_traits.h: TiledMMA 定义
using TiledMma = decltype(make_tiled_mma(
    MMA_Atom_Arch{},
    Layout<Shape<_1, _1, _1>>{}  // warp 布局
));
```

### 8.3 TiledCopy 配置

```cpp
// Shared memory copy atom（同步 copy）
using SmemCopyAtom = Copy_Atom<DefaultCopy, elem_type>;
using SmemCopyAtomTransposed = Copy_Atom<DefaultCopy, elem_type>;

// Global → Shared（使用 TiledCopy）
typename Kernel_traits::GmemTiledCopyQKV gmem_tiled_copy_QKV;
auto gmem_thr_copy_QKV = gmem_tiled_copy_QKV.get_thread_slice(tidx);

// 分区 global 和 shared tensor
Tensor tQgQ = gmem_thr_copy_QKV.partition_S(gQ);   // global source
Tensor tQsQ = gmem_thr_copy_QKV.partition_D(sQ);   // shared dest

// Shared → Register（使用 make_tiled_copy_A/B）
auto smem_tiled_copy_Q = make_tiled_copy_A(
    typename Kernel_traits::SmemCopyAtom{}, tiled_mma);
auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);
```

### 8.4 Fragment 分区

```cpp
// Q/K/V fragment（从 shared memory 分区）
Tensor tSrQ = thr_mma.partition_fragment_A(sQ);   // Q fragment
Tensor tSrK = thr_mma.partition_fragment_B(sK);   // K fragment
Tensor tOrVt = thr_mma.partition_fragment_B(sVt);  // V fragment（转置）

// Output accumulator（从 CTA tile 分区）
Tensor acc_o = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});
```

### 8.5 Shared Memory Layout

```cpp
// Q layout: row-major with swizzle
using SmemLayoutAtomQ = decltype(composition(
    Swizzle<kSwizzle, MBase, SShift>{},
    Layout<Shape<_16, Int<kBlockKSmem>>, Stride<Int<kBlockKSmem>, _1>>{}));

// V transposed layout（用于 P@V 的高效访问）
using SmemLayoutAtomVtransposed = Layout<
    Shape<Int<kBlockKSmem>, Int<kBlockN>>,
    Stride<_1, Int<kBlockKSmem>>>;
```

### 8.6 GitHub 参考

- **上游仓库**：https://github.com/Dao-AILab/flash-attention
- **MACA 移植版**：如果当前项目提供 `tilelang/ref_proj/flashattn/`，按本地文件核对
- **MACA 特定说明**：如果当前项目提供 `tilelang/ref_proj/flashattn/README_MX.md`，按本地文件核对
- **Kernel traits**：`csrc/flash_attn/src/kernel_traits.h`
- **Forward kernel**：`csrc/flash_attn/src/flash_fwd_kernel.h`

---

## 9. 推荐推进顺序

```
标量 FMA baseline (local_tile + local_partition + outer product)
    → TiledCopy (结构化 copy)
    → Swizzle 优化 (消除 bank conflict)
    → TiledMMA (tensor core 路径)
    → Pipeline (多 stage, 见 maca-kernel-optimization)
    → Epilogue 融合 (见 maca-gemm-optimization)
```

详细 playbook 见 `references/cute-gemm-playbook.md`。

真实 kernel 中的 CuTe 用法可参考第 8 节；路径是否存在以当前项目为准。

---

## 10. tilelang vs CuTe 选择

| 维度 | tilelang | CuTe (C++) |
|:-----|:---------|:-----------|
| 语言 | Python DSL | C++ 模板 |
| MMA 路径 | `T.gemm` 自动选择 | TiledMMA 手动配置 |
| Copy 路径 | `T.copy` 自动选择 | TiledCopy 手动配置 |
| 适用场景 | 快速原型、autotune | 手动控制布局、C++ tiled GEMM |

**建议**：先用 tilelang 验证正确性和性能天花板，再下沉到 CuTe。

---

## 相关技能分流

| 场景 | 转到 |
|:-----|:-----|
| DSL 级 GEMM 实现 | `maca-tilelang` |
| CUB 归约/scan | `maca-cub` |
| GEMM 专项深度优化 | `maca-gemm-optimization` |
| Pipeline / 同步优化 | `maca-kernel-optimization` |
| Profiling / 计时 | `maca-kernel-profiling` |
| mcBLAS 库调用 | `maca-mcblas-api` |
| CUDA → MXMACA 迁移 | `maca-cu-bridge-porting` |
| 跨 skill 优化工作流 | `maca-kernel-dev-and-opt` |

---

## 参考资源

- `references/cute-gemm-playbook.md`：CuTe GEMM 设计检查表与推进顺序
- MACA SDK CuTe：`/opt/maca/include/cute/`（MMA atom、Copy atom、TiledMMA、TiledCopy）
- `maca_tile` 库：`${MACA_TILE_DIR}/include/maca_tile/cute_adapt.hpp`
- `maca-gemm-optimization`：GEMM 优化方法论（epilogue、pipeline、swizzle 详细推导）
