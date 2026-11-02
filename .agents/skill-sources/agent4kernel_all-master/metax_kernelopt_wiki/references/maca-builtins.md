# MACA Builtin 函数参考

<!-- tl;dr: 324 MACA builtin APIs organized by category — MMA instructions (16×16×16 bf16/f16/i8, 16×16×4 f32, 16×16×8 tf32), Global→Shared transfer (ldg_b128/b64/b32_bsm_predicator), synchronization (arrive_gvmcnt/bsmcnt, barrier_inst/shared), data conversion (f32↔bf16/f16, int8↔float, f8/bf8 pack/unpack), scheduling (schedbound, igroup_config), bit manipulation (sbfe/ubfe/byte_perm), GEMM priority guide (A: MMA, B: ldg_bsm, C: scheduling, D: conversion), BF16 GEMM how-to (A row-major, B col-major) with minimum whitelist and common pitfalls -->

MXMACA C500 全部 builtin 函数索引，从 `MACA_Builtin_Function_User_Guide.md` 提取，含 GEMM 优化专用速查和 BF16 GEMM 实战指南。

---

## GEMM 优化专用 Builtin 速查

> 按优先级排列，GEMM/WMMA/MMA Kernel 开发时快速查接口。

### A. MMA 核心（第一优先级 — 主乘加计算）

| Builtin | 输入 A | 输入 B | 累加器 C | 说明 |
|---------|--------|--------|----------|------|
| `__builtin_mxc_mma_16x16x16f16` | v4f16 | v4f16 | v4f32 | FP16 输入, FP32 累加 |
| `__builtin_mxc_mma_16x16x16bf16` | v4f16 | v4f16 | v4f32 | BF16 输入, FP32 累加 |
| `__builtin_mxc_mma_16x16x8tf32` | v2f32 | v2f32 | v4f32 | TF32 输入, FP32 累加 |
| `__builtin_mxc_mma_16x16x16i8` | int | int | v4i32 | INT8 输入, INT32 累加 |
| `__builtin_mxc_mma_16x16x16i8_clamp` | int | int | v4i32 | INT8 + clamp |
| `__builtin_mxc_mma_16x16x32i8` | v2i32 | v2i32 | v4i32 | INT8, K=32 |
| `__builtin_mxc_mma_16x16x4f32` | float | float | v4f32 | FP32 输入 (K=4) |
| `__builtin_mxc_mma_16x16x4f64` | double | double | v4f64 | FP64 输入 |
| `__builtin_mxc_mma_16x16x32bf8` | — | — | — | BF8 输入 |
| `__builtin_mxc_mma_16x16x32f8` | — | — | — | F8 输入 |
| `__builtin_mxc_mma_f16_16x16x16f16` | — | — | v4f32 | FP16 变体 |

> **命名规则**: `mma_MxNxK<type>` — M×N 输出 Tile, K 维一次乘加。C500 一个 Wave (64 threads) 协作完成一次 MMA。

MMA operand/thread layout 参考：

| Builtin | Layout |
|---------|--------|
| `__builtin_mxc_mma_16x16x4f32` | [FP32->FP32 16x16x4](../wiki/gemm/mma-fp32-in-fp32-out-16x16x4-layout.md) |
| `__builtin_mxc_mma_16x16x16f16` | [FP16->FP32 16x16x16](../wiki/gemm/mma-fp16-in-fp32-out-16x16x16-layout.md) |
| `__builtin_mxc_mma_16x16x16i8` | [INT8->INT32 16x16x16](../wiki/gemm/mma-int8-in-int32-out-16x16x16-layout.md) |

### B. Global → Shared 高效搬运（第二优先级）

替代低效标量 load，构建 tile pipeline。固定向量宽度 + predicator 做边界保护。

| Builtin | 位宽 | 用途 |
|---------|------|------|
| `__builtin_mxc_ldg_b128_bsm_predicator` | 128-bit | **首选**, 一次搬运 16B |
| `__builtin_mxc_ldg_b64_bsm_predicator` | 64-bit | 对齐/边界不满足时 |
| `__builtin_mxc_ldg_b32_bsm_predicator` | 32-bit | 更小粒度 |
| `__builtin_mxc_ldg_b16_bsm_predicator` | 16-bit | 尾块处理 |
| `__builtin_mxc_ldg_b96_bsm_predicator` | 96-bit | 非标准宽度 |
| `__builtin_mxc_ldg_b128_bsm` | 128-bit | 无条件版本 (无 predicator) |
| `__builtin_mxc_ldg_b64_bsm` | 64-bit | 无条件版本 |
| `__builtin_mxc_ldg_b32_bsm` | 32-bit | 无条件版本 |

配套等待/同步:
- `__builtin_mxc_arrive_gvmcnt(count)` — 等待 Global Memory 异步搬运完成
- `__builtin_mxc_arrive_bsmcnt(count)` — 等待 BSM 操作完成
- `__builtin_mxc_barrier_inst()` — 指令屏障 (仅同步)
- `__builtin_mxc_barrier_shared()` — Shared Memory fence

### C. 调度编排（第三优先级）

控制 LDS/MMA/STS 排布，降低 pipeline 气泡。

| Builtin | 用途 |
|---------|------|
| `__builtin_mxc_schedbound_begin()` | 标记调度边界开始 |
| `__builtin_mxc_schedbound_end()` | 标记调度边界结束 |
| `__builtin_mxc_igroup_config(...)` | 指令组配置 (需编译选项) |

> 建议先在 K-loop 外围加 `schedbound`，确认收益后再调 `igroup`。文档标记 internal，需 A/B 测试验证。

### D. 数据转换（精度链路）

| Builtin | 用途 |
|---------|------|
| `__builtin_mxc_cvt_f32tobf16` | FP32 → BF16 (单元素) |
| `__builtin_mxc_cvt_f32tobf16_fast` | FP32 → BF16 (快速版) |
| `__builtin_mxc_cvt_pk_f32tobf16` | FP32×2 → BF16×2 (packed) |
| `__builtin_mxc_bf16_to_f32` | BF16 → FP32 |
| `__builtin_mxc_cvt_pk_f16tof32` | FP16×2 → FP32×2 |
| `__builtin_mxc_f32_to_bf16` | FP32 → BF16 (返回值) |
| `__builtin_mxc_f32_to_f16` | FP32 → FP16 |
| `__builtin_mxc_f16_to_i16` / `_u16` | FP16 → INT16/UINT16 |
| `__builtin_mxc_cvt_pk_f32tou8` | FP32×4 → UINT8×4 (量化) |
| `__builtin_mxc_cvt_f32totf32` | FP32 → TF32 |
| `__builtin_mxc_cvt_pk_bf16tof8` | BF16 → F8 |
| `__builtin_mxc_cvt_pk_f8tobf16` | F8 → BF16 |

> 尽量在内循环外做转换，避免压入 MMA 热路径。

### E. 位操作（量化/打包常用）

| Builtin | 用途 |
|---------|------|
| `__builtin_mxc_sbfe(val, offset, width)` | 有符号位域提取 |
| `__builtin_mxc_ubfe(val, offset, width)` | 无符号位域提取 |
| `__builtin_mxc_byte_perm(a, b, selector)` | 字节排列 (类似 PTX `prmt.b32`) |
| `__builtin_mxc_alignbit(a, b, n)` | 按位对齐拼接 |
| `__builtin_mxc_alignbyte(a, b, n)` | 按字节对齐拼接 |

> 前置到 load 阶段处理 unpack/repack，避免在 MMA 热路径中做位操作。

### F. 同步与栅栏

| Builtin | 用途 |
|---------|------|
| `__builtin_mxc_barrier_inst()` | 指令屏障 |
| `__builtin_mxc_barrier_shared()` | Shared Memory fence |
| `__builtin_mxc_barrier_warp()` | Warp 级屏障 |
| `__builtin_mxc_barrier_and_wait<N>` | 屏障+等待 (N=1/2/4) |
| `__builtin_mxc_fence(order, scope)` | 通用内存 fence |

> 使用最小必要屏障，避免过同步导致性能损失。

### G. 不建议优先使用

- `__builtin_mxc_load_global_async*` — 文档标记 retired
- bitwise cast 老接口 — 建议用 `reinterpret_cast`
- 标记 `unreleased` 的接口 — 先确认编译器/芯片可用

---

## BF16 GEMM 实战指南 (A row-major, B col-major)

目标场景: `C = A(M×K) * B(K×N)`，其中 `A[m*K+k]` (行主序)，`B[col*K+k]` (列主序)。

### 最小白名单（5 个 API，最稳）

1. `__builtin_mxc_mma_16x16x16bf16` — 核心乘加
2. `__builtin_mxc_ldg_b128_bsm_predicator` — Global → BSM/Shared 搬运
3. `__builtin_mxc_arrive_gvmcnt` — 等待异步搬运完成
4. `__builtin_mxc_barrier_inst` — 指令屏障
5. `__builtin_mxc_cvt_f32tobf16` — FP32 累加结果 → BF16 输出

尾块或对齐复杂时补齐:
- `__builtin_mxc_ldg_b64_bsm_predicator` — 更小粒度搬运
- `__builtin_mxc_arrive_bsmcnt` — BSM 等待
- `__builtin_mxc_barrier_shared` — Shared Memory fence

### 典型代码结构

```cpp
// 双缓冲 GEMM 主循环
for (uint32_t tile_k = 0; tile_k < loop_tile_k; ++tile_k) {
    for (uint32_t stage = 0; stage < kStages; ++stage) {
        // 1. 异步加载下一批数据
        __builtin_mxc_ldg_b128_bsm_predicator(
            bsm_ldgA + stage * kSizeA,
            a_ptr + next_k_offset,
            0, true, true, false, true,  // cache, evict, volatile, bypass
            pred_val, pred_limit, MACA_ICMP_SLT);

        // 2. 同步 Shared Memory
        __syncthreads();

        // 3. 计算当前 Tile
        accum[m][n] = __builtin_mxc_mma_16x16x16bf16(
            b[stage][n][k], a[stage][m][k], accum[m][n]);

        // 4. 等待异步搬运完成
        arrive_gvmcnt((kStages - 1) * kLdgNum);
        __builtin_mxc_barrier_inst();
    }
}

// Epilogue: FP32 → BF16
output[idx] = __builtin_mxc_cvt_f32tobf16(accum[m][n]);
```

### 常见坑位

1. **数学等价 ≠ 性能等价** — A row/B col 与转置等价写法在性能上经常不等价
2. **边界 predicator 不严谨** — K 尾块 (如 K=129) 最容易读越界或补零错误
3. **等待点放错** — `arrive/barrier` 提前或滞后都会影响正确性/吞吐
4. **过早引入 internal/unreleased API** — 先跑通主路径，再逐步打开高级接口

---

## MACA vs A100 MMA 指令映射

### MMA 核心指令

| 特性 | MACA (C500) | NVIDIA A100 |
|------|------------|-------------|
| BF16 MMA | `__builtin_mxc_mma_16x16x16bf16` | `mma.sync.aligned.m16n8k16` (需 2 次覆盖 16×16) |
| FP16 MMA | `__builtin_mxc_mma_16x16x16f16` | `mma.sync.aligned.m16n8k16` (需 2 次) |
| TF32 MMA | `__builtin_mxc_mma_16x16x8tf32` | `mma.sync.aligned.m16n8k8` |
| INT8 MMA | `__builtin_mxc_mma_16x16x16i8` / `32i8` | `mma.sync.aligned.m16n8k32` |
| FP64 MMA | `__builtin_mxc_mma_16x16x4f64` | `mma.sync.aligned.m8n8k4` |
| 参与线程 | 64 threads (1 Wave) | 32 threads (1 Warp) |
| Tile 形状 | 16×16 输出 | m16n8 (需 2 次) |

> MACA 的 16×16×16 MMA 单条指令等价于 A100 两条 m16n8k16 MMA。MACA Wave=64 vs A100 Warp=32。

### 异步内存加载

| MACA | A100 |
|------|------|
| `__builtin_mxc_ldg_b128_bsm_predicator(...)` | `cp.async.cg.shared.global [dst], [src], 16, pred` |
| `__builtin_mxc_ldg_b64_bsm_predicator(...)` | `cp.async.cg.shared.global [dst], [src], 8` |
| `__builtin_mxc_ldg_b32_bsm_predicator(...)` | `cp.async.ca.shared.global [dst], [src], 4` |
| BSM (Buffered Shared Memory) | cp.async 引擎 |
| 计数器机制 (`arrive_gvmcnt`) | 组机制 (`commit_group` + `wait_group`) |

### 同步与屏障

| MACA | A100 |
|------|------|
| `arrive_gvmcnt(N)` | `cp.async.wait_group N` |
| `__builtin_mxc_barrier_inst()` | `cp.async.wait_all` |
| `__syncthreads()` | `__syncthreads()` |

### 关键架构差异

| 特性 | MACA (C500) | A100 |
|------|------------|------|
| Wave/Warp Size | **64** threads | 32 threads |
| MMA Tile | 16×16×16 (单指令) | m16n8k16 (需 2 次) |
| F32→BF16 转换 | 软件实现 (舍入+byte_perm) | 硬件指令 (`cvt.rn.bf16.f32`) |
| 异步拷贝 | BSM + 计数器 | cp.async + 组管理 |
| 缓存控制 | 参数化 (cache_op, evict_op) | 修饰符 (.ca, .cg, .cs) |

### 移植要点

1. **Wave/Warp size 适配**: 注意线程索引计算 (MACA 64 vs A100 32)
2. **MMA shape 调整**: MACA 16×16×16 单指令 vs A100 m16n8k16 需 2 次
3. **异步拷贝改写**: BSM 计数器 `arrive_gvmcnt(N)` ↔ cp.async `wait_group N`
4. **类型转换**: MACA 上 F32→BF16 需软件实现 (舍入+byte_perm)，A100 有硬件指令

### MACA 上 F32→BF16 软件实现

```cpp
// RNE (Round to Nearest Even) 舍入
#define CVT_F32X2_TO_BF16X2(dst, src0, src1) \
    (src0) = (((src0) >> 16) & 1) + (src0) + 0x7fff; \
    (src1) = (((src1) >> 16) & 1) + (src1) + 0x7fff; \
    (dst)  = __builtin_mxc_byte_perm((src0), (src1), 0x03020706);
```

---

## Builtin API 完整分类索引

### 2.1 用户数据 (线程/Block/Grid 索引)

| Builtin | 说明 |
|---------|------|
| `__builtin_mxc_thread_id_x/y/z` | 线程 ID |
| `__builtin_mxc_block_id_x/y/z` | Block ID |
| `__builtin_mxc_block_dim_x/y/z` | Block 维度 |
| `__builtin_mxc_grid_dim_x/y/z` | Grid 维度 |
| `__builtin_mxc_grid_size_x/y/z` | Grid 大小 |
| `__builtin_mxc_dispatch_ptr` | 分发指针 |
| `__builtin_mxc_implicitarg_ptr` | 隐式参数指针 |
| `__builtin_mxc_kernarg_segment_ptr` | Kernel 参数段指针 |
| `__builtin_mxc_blockstaticsize` | Block 静态 Shared Memory 大小 |

### 2.2 比较指令

| Builtin | 说明 |
|---------|------|
| `__builtin_mxc_fcmp/fcmpf/fcmph` | 浮点比较 |
| `__builtin_mxc_sicmp/sicmpl` | 有符号整数比较 |
| `__builtin_mxc_uicmp/uicmpl` | 无符号整数比较 |

### 2.3 类型转换

**标量转换**:
`__builtin_mxc_bf16_to_f32`, `__builtin_mxc_cvt_f32tobf16`, `__builtin_mxc_cvt_f32tobf16_fast`, `__builtin_mxc_cvt_f32totf32`, `__builtin_mxc_f32_to_bf16`, `__builtin_mxc_f32_to_f16`, `__builtin_mxc_f16_to_i16`, `__builtin_mxc_f16_to_u16`, `__builtin_mxc_i16_to_f16`, `__builtin_mxc_u16_to_f16`, `__builtin_mxc_b0/b1/b2/b3_cast_to_f32`

**Packed 转换**:
`__builtin_mxc_cvt_pk_f16tof32`, `__builtin_mxc_cvt_pk_f32tobf16`, `__builtin_mxc_cvt_pk_f32tou8`
`__builtin_mxc_cvt_pk4_f16tobf8/tof8`, `__builtin_mxc_cvt_pk4_f32tobf8/tof8` (及 `_cfg` 变体)
`__builtin_mxc_cvt_pk4_f4tobf16_scale_hi/lo`, `__builtin_mxc_cvt_pk4_f4tof16_scale_hi/lo` (及 `_cfg` 变体)
`__builtin_mxc_cvt_pk8_f4tobf8_scale_hi/lo`, `__builtin_mxc_cvt_pk8_f4tof8_scale_hi/lo` (及 `_cfg` 变体)
`__builtin_mxc_cvt_pk_bf16tof8`, `__builtin_mxc_cvt_pk_bf8tof16`, `__builtin_mxc_cvt_pk_f8tobf16`, `__builtin_mxc_cvt_pk_f8tof16` (及 `_cfg` 变体)

### 2.4 Bitwise Cast (建议用 `reinterpret_cast` 替代)

`__builtin_mxc_i16_cast_to_bf16/f16`, `__builtin_mxc_i32_cast_to_f32`, `__builtin_mxc_i64_cast_to_f64`, `__builtin_mxc_u16_cast_to_bf16/f16`, `__builtin_mxc_u32_cast_to_f32`, `__builtin_mxc_u64_cast_to_f64`

### 2.5 调度控制

`__builtin_mxc_igroup_config`, `__builtin_mxc_schedbound_begin`, `__builtin_mxc_schedbound_end`

### 2.6 原子操作

`__builtin_mxc_atomic_add_bf16`, `__builtin_mxc_atomic_dec32/64`, `__builtin_mxc_atomic_inc32/64`, `__builtin_mxc_bsm_faddf`

### 2.7 内存访问（完整列表）

**Global Load (ldg) 系列**: 位宽 b8/b16/b32/b64/b96/b128，每类含:
- 基础版: `__builtin_mxc_ldg_b<N>`
- BSM 版: `__builtin_mxc_ldg_b<N>_bsm` (直接到 Shared Memory)
- Predicator 版: `__builtin_mxc_ldg_b<N>_bsm_predicator` (带边界保护)
- Predicator ret 版: `__builtin_mxc_ldg_b<N>_predicator_ret` (返回是否越界)
- 向量化变体: `_v2h/_v2s/_v4c/_v4h/_v4s/_v8c/_v8h/_v8s/_v16c` (对应 half/short/char 元素)

**Global Store (stg) 系列**: `__builtin_mxc_stg_b<N>` / `_devc` / `_predicator` (及向量化变体)

**Shared Memory Load Transpose**: `__builtin_mxc_load_shared_trans_4x16` / `_8x16` (及 i64/v4i16/v8i8 变体)

**BSM 操作**: `__builtin_mxc_bsm_permute`, `__builtin_mxc_bsm_bpermute`, `__builtin_mxc_bsm_faddf`

### 2.8 Shuffle / Permute

`__builtin_mxc_bsm_bpermute`, `__builtin_mxc_bsm_permute`, `__builtin_mxc_byte_perm`, `__builtin_mxc_mov_raw_shfl`, `__builtin_mxc_mov_shfl`, `__builtin_mxc_update_shfl`

### 2.9 FMA (乘加融合)

`__builtin_mxc_fma_bf16`, `__builtin_mxc_fma_clamp`, `__builtin_mxc_fmaf_clamp`, `__builtin_mxc_fmah_clamp`, `__builtin_mxc_pk_fma_bf16`, `__builtin_mxc_pk_fma_f16`, `__builtin_mxc_pk_fma_f32`

### 2.10 MMA（完整列表）

`__builtin_mxc_mma_16x16x16bf16`, `_16x16x16f16`, `_16x16x16i8`, `_16x16x16i8_clamp`, `_16x16x32bf8`, `_16x16x32bf8_cfg`, `_16x16x32f8`, `_16x16x32f8_cfg`, `_16x16x32i8`, `_16x16x4f32`, `_16x16x4f64`, `_16x16x8tf32`, `_mma_f16_16x16x16f16`

### 2.11 计算指令

**数学**: `__builtin_mxc_rcpf` (倒数), `__builtin_mxc_rcph` (半精度倒数), `__builtin_mxc_rsqf/rsqh` (平方根倒数), `__builtin_mxc_rsq_clampf` (平方根倒数+clamp), `__builtin_mxc_sqrtf/sqrth` (平方根), `__builtin_mxc_sinf/cosf` (三角函数), `__builtin_mxc_sinh/cosh` (双曲), `__builtin_mxc_expaddf/expaddh` (exp+add), `__builtin_mxc_log_clampf` (log+clamp)

**除法辅助**: `__builtin_mxc_div_fixup/fixupf/fixuph`, `__builtin_mxc_div_fmas/fmasf` (除法 FMA 步骤), `__builtin_mxc_div_scale/scalef`

**整数**: `__builtin_mxc_mad_wide_i32/u32` (乘加宽位), `__builtin_mxc_swap_b32`

**数据操作**: `__builtin_mxc_alignbit/alignbyte`, `__builtin_mxc_sbfe/ubfe`, `__builtin_mxc_byte_perm`, `__builtin_mxc_get_exp/expf/exph`, `__builtin_mxc_get_mant/mantf/manth`, `__builtin_mxc_fract/fractf/fracth`, `__builtin_mxc_kindof/kindoff/kindofh`, `__builtin_mxc_fmul/fmulf/fmulh`

**Pack 运算**: `__builtin_mxc_pk_add_f32`, `__builtin_mxc_pk_mul_f32`
**位掩码**: `__builtin_mxc_mbcnt_hi/lo`, `__builtin_mxc_pi_seg_sel`

### 2.12 其他

**调试/性能**: `__builtin_mxc_get_time` (AP 时钟计数), `__builtin_mxc_get_pc` (PC 指针), `__builtin_mxc_get_hwreg` / `__builtin_mxc_set_hwreg` (硬件寄存器读写), `__builtin_mxc_init_debug_buffer`, `__builtin_mxc_strace_st`, `__builtin_mxc_fprintf_stderr`

**内存/缓存控制**: `__builtin_mxc_inv_il1` / `__builtin_mxc_inv_kl1` (L1 无效化), `__builtin_mxc_wb_l2` (L2 写回), `__builtin_mxc_arrive` (异步等待)

**指针判断**: `__builtin_mxc_is_private` / `__builtin_mxc_is_shared` (判断地址空间)

**控制**: `__builtin_mxc_trap`, `__builtin_mxc_nop`, `__builtin_mxc_sleep`, `__builtin_mxc_nanosleep`, `__builtin_mxc_endk`, `__builtin_mxc_uimp`, `__builtin_mxc_program_assist`

**Lane 操作**: `__builtin_mxc_readlane`, `__builtin_mxc_writelane`, `__builtin_mxc_readfirstlane`

**掩码**: `__builtin_mxc_read_xmsk` / `_hi` / `_lo`, `__builtin_mxc_sendmsg`

---

## 与现有 Wiki 内容的关系

- 本文档的 MMA 指令补充了 [GEMM 优化技术](../wiki/gemm/gemm-optimization.md) 中的 MMA 章节 (新增 bf16/f16/i8/tf32 变体和完整 API 名称)
- 类型转换 builtin 补充了 [Reformat 优化](../wiki/cuda_ops/operator-reformat.md) 中底层指令信息
- FMA/Bitwise 操作补充了 [Arithmetic 优化](../wiki/cuda_ops/operator-arithmetic.md)
- `__builtin_mxc_get_time` 用法详见 [性能分析工具](profiling-tools.md)
- `__builtin_mxc_rcpf` 在 [激活函数优化](../wiki/cuda_ops/operator-activations.md) 中有实战用法
- MACA vs A100 架构差异详见 [C500 芯片架构](../wiki/hardware/c500-arch-overview.md)

---

## 相关页面

- [GEMM 优化技术](../wiki/gemm/gemm-optimization.md) — MMA 指令详解、内存优化、Split-K
- [MXMACA C++ 编程指南要点](../wiki/hardware/mxmaca-programming-guide.md) — WMMA C++ API, Warp Shuffle/Vote/Match
- [C500 芯片架构](../wiki/hardware/c500-arch-overview.md) — 硬件架构与存储子系统
- [Kernel 优化技巧](../wiki/cuda_ops/kernel-optimization.md) — 三大优化支柱
- [Reformat 优化](../wiki/cuda_ops/operator-reformat.md) — 数据格式转换 Kernel
- [Arithmetic 优化](../wiki/cuda_ops/operator-arithmetic.md) — 算术运算 Kernel
