# MACA vs NVIDIA A100 MMA 指令对应关系

本文档详细记录了 MACA 架构的 builtin 函数与 NVIDIA A100 Tensor Core MMA 指令之间的对应关系。

## 目录
- [核心 MMA 指令](#核心-mma-指令)
- [异步内存加载指令](#异步内存加载指令)
- [同步和屏障指令](#同步和屏障指令)
- [数据转换和操作指令](#数据转换和操作指令)
- [Shared Memory 访问](#shared-memory-访问)
- [关键架构差异](#关键架构差异)
- [代码模式对应示例](#代码模式对应示例)

---

## 核心 MMA 指令

### MACA 实现
```cpp
__builtin_mxc_mma_16x16x16bf16(b, a, accum)
```

**参数说明**:
- `b`: bfloat16 类型的 B 矩阵片段
- `a`: bfloat16 类型的 A 矩阵片段
- `accum`: float32 类型的累加器
- **返回**: 更新后的 float32 累加结果

**使用示例** (from kernel_utils.h:23):
```cpp
#define MMA_STAGE_MNK(stage, m, n, k) \
    accum[m][n] = __builtin_mxc_mma_16x16x16bf16(b[stage][n][k], a[stage][m][k], accum[m][n]);
```

### NVIDIA A100 对应
```cuda
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {d0,d1,d2,d3}, {a0,a1}, {b0,b1}, {c0,c1,c2,c3}
```

或使用 WMMA API:
```cuda
wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
```

### 对应关系
| 特性 | MACA | A100 |
|------|------|------|
| Tile 大小 | 16×16×16 | m16n8k16 (需要2次覆盖16×16) |
| 输入类型 | bfloat16 | bfloat16 |
| 输出类型 | float32 | float32 |
| 操作 | D = A×B + C | D = A×B + C |
| 每 warp/wave 参与线程数 | 64 threads | 32 threads |

---

## 异步内存加载指令

### MACA 实现

#### 128-bit 加载 (带条件)
```cpp
__builtin_mxc_ldg_b128_bsm_predicator(
    dst,        // BSM 目标地址
    src,        // Global memory 源地址
    offset,     // 偏移量
    cache_op,   // 缓存操作
    evict_op,   // 驱逐策略
    volatile,   // 是否 volatile
    bypass,     // 是否绕过缓存
    pred_val,   // 条件值
    pred_limit, // 条件限制
    pred_cmp    // 比较操作符
);
```

**使用示例** (from w8a16gemm_tn_16x64x128_2stage.h:130-141):
```cpp
__builtin_mxc_ldg_b128_bsm_predicator(
    bsm_ldgA + kLdgASize * ldgi + stage * kSizeA,
    a_ptr + ldg_m[ldgi] * K + (num_tile_k - 1) * kTileK * kStages + stage * kTileK + ldg_k,
    0,
    true,  // cache
    true,  // evict first
    false, // not volatile
    true,  // bypass L2
    ldg_k + stage * kTileK,  // predicate value
    k_head,                   // predicate limit
    MACA_ICMP_SLT            // signed less than
);
```

#### 64-bit 加载 (带条件)
```cpp
__builtin_mxc_ldg_b64_bsm_predicator(dst, src, offset, ...);
```

#### 16-bit 加载 (带条件)
```cpp
__builtin_mxc_ldg_b16_predicator(src, offset, ...);
```

### NVIDIA A100 对应

```cuda
// 异步拷贝 - 128-bit (16 bytes)
cp.async.cg.shared.global [dst], [src], 16, pred;

// 异步拷贝 - 64-bit (8 bytes)
cp.async.cg.shared.global [dst], [src], 8, pred;

// 异步拷贝 - 带条件
@pred cp.async.cg.shared.global [dst], [src], size;
```

或使用 CUDA API:
```cuda
__pipeline_memcpy_async(dst, src, size);
```

### 对应关系
| 特性 | MACA | A100 |
|------|------|------|
| 机制 | BSM (Buffered Shared Memory) | cp.async |
| 支持大小 | 16B, 8B, 2B | 16B, 8B, 4B |
| 条件执行 | predicator 参数 | PTX predicate |
| 缓存控制 | cache_op, evict_op 参数 | .ca, .cg 修饰符 |
| 目标 | Shared Memory | Shared Memory |

---

## 同步和屏障指令

### MACA 实现

#### 等待异步操作完成
```cpp
#define arrive_gvmcnt(count) __builtin_mxc_arrive(64 + count);
```

**使用示例** (from w8a16gemm_tn_16x64x128_2stage.h:194):
```cpp
arrive_gvmcnt((kStages - 1) * (kLdgNumA + kLdgNumB) + kStages * kLdgScaleBNum);
```

#### 屏障指令
```cpp
__builtin_mxc_barrier_inst();
```

#### 线程块同步
```cpp
__syncthreadshared();
```

### NVIDIA A100 对应

```cuda
// 等待异步拷贝组完成
cp.async.wait_group N;  // 等待除了最近 N 组之外的所有组

// 提交异步拷贝组
cp.async.commit_group;

// 等待所有异步操作
cp.async.wait_all;

// 线程块同步
__syncthreads();
```

### 对应关系
| MACA | A100 | 说明 |
|------|------|------|
| `arrive_gvmcnt(N)` | `cp.async.wait_group N` | 等待 N 个异步操作完成 |
| `__builtin_mxc_barrier_inst()` | `cp.async.wait_all` | 等待所有异步操作 |
| `__syncthreadshared()` | `__syncthreads()` | 线程块同步 |

**关键差异**:
- MACA 使用计数器机制 (arrive)
- A100 使用组机制 (commit_group + wait_group)

---

## 数据转换和操作指令

### 位域提取 (Bit Field Extract)

#### MACA 实现
```cpp
__builtin_mxc_sbfe(value, offset, width)
```

**使用示例** (from w8a16gemm_tn_16x64x128_2stage.h:217-224):
```cpp
// 从 packed int8 中提取每个字节
reinterpret_cast<uint32_t *>(&b_i32)[0] = __builtin_mxc_sbfe(b_tmp[i][0], 0, 8);
reinterpret_cast<uint32_t *>(&b_i32)[1] = __builtin_mxc_sbfe(b_tmp[i][0], 8, 8);
reinterpret_cast<uint32_t *>(&b_i32)[2] = __builtin_mxc_sbfe(b_tmp[i][0], 16, 8);
reinterpret_cast<uint32_t *>(&b_i32)[3] = __builtin_mxc_sbfe(b_tmp[i][0], 24, 8);
```

#### NVIDIA A100 对应
```cuda
// PTX 指令
bfe.s32 d, a, b, c;  // d = extract signed bits from a, starting at b, width c

// 或使用 CUDA intrinsic
int extracted = __bfe(value, offset, width);
```

### Float32 到 BFloat16 转换

#### MACA 实现
```cpp
#define CVT_F32X2_TO_BF16X2(dst, src0, src1) \
    (src0) = (((src0) >> 16) & 1) + (src0) + 0x7fff; \
    (src1) = (((src1) >> 16) & 1) + (src1) + 0x7fff; \
    (dst)  = __builtin_mxc_byte_perm((src0), (src1), 0x03020706);
```

**说明**:
- 实现 RNE (Round to Nearest Even) 舍入
- 使用 byte_perm 重新排列字节

**使用示例** (from w8a16gemm_tn_16x64x128_2stage.h:233-238):
```cpp
CVT_F32X2_TO_BF16X2(reinterpret_cast<uint *>(&b[0][i])[0],
                    reinterpret_cast<uint *>(&b_f32)[0],
                    reinterpret_cast<uint *>(&b_f32)[1]);
```

#### NVIDIA A100 对应
```cuda
// PTX 指令
cvt.rn.bf16.f32 d, a;  // 硬件转换，带舍入

// 或使用 CUDA intrinsic
__nv_bfloat16 result = __float2bfloat16_rn(float_val);
```

### 字节排列

#### MACA 实现
```cpp
__builtin_mxc_byte_perm(a, b, selector)
```

#### NVIDIA A100 对应
```cuda
prmt.b32 d, a, b, c;  // Permute bytes

// 或使用 CUDA intrinsic
unsigned result = __byte_perm(a, b, selector);
```

### 对应关系
| 操作 | MACA | A100 | 说明 |
|------|------|------|------|
| 位域提取 | `__builtin_mxc_sbfe` | `bfe.s32` / `__bfe` | 提取有符号位域 |
| F32→BF16 | 软件实现 (舍入+perm) | `cvt.rn.bf16.f32` | A100 有硬件支持 |
| 字节排列 | `__builtin_mxc_byte_perm` | `prmt.b32` / `__byte_perm` | 字节级重排 |

---

## Shared Memory 访问

### MACA 实现

#### Load from Shared Memory
```cpp
#define LDS(dst, src, ldstype) \
    cp_async_fenc(); \
    *reinterpret_cast<ldstype *>(&(dst)) = *reinterpret_cast<ldstype *>(&(src)); \
    cp_async_fenc();
```

#### Store to Shared Memory
```cpp
#define STS(dst, src, ststype) \
    cp_async_fenc(); \
    *reinterpret_cast<ststype *>(&(dst)) = *reinterpret_cast<ststype *>(&(src)); \
    cp_async_fenc();
```

**使用示例** (from w8a16gemm_tn_16x64x128_2stage.h:199-204):
```cpp
LDS(b_tmp[i], smem_B[lds_n[i] * kTileK + lds_k], LdsBType);
LDS(a[0][i][0], smem_A[lds_m[i] * kTileK + lds_k], LdsType);
```

### NVIDIA A100 对应

```cuda
// 向量化加载
ld.shared.v4.b32 {r0,r1,r2,r3}, [addr];
ld.shared.v2.b32 {r0,r1}, [addr];

// 向量化存储
st.shared.v4.b32 [addr], {r0,r1,r2,r3};
st.shared.v2.b32 [addr], {r0,r1};

// Memory fence
fence.proxy.async.shared::cta;
```

### 对应关系
| 特性 | MACA | A100 |
|------|------|------|
| 向量化访问 | 通过类型系统 (LdsType) | PTX 向量指令 (.v2, .v4) |
| Memory fence | `cp_async_fenc()` | `fence.proxy.async` |
| 目的 | 确保内存顺序 | 确保内存顺序 |

---

## 关键架构差异

### 1. Wave/Warp Size
| 架构 | Wave/Warp Size | 说明 |
|------|----------------|------|
| MACA | 64 threads/wave | 类似 AMD RDNA/CDNA |
| A100 | 32 threads/warp | NVIDIA 标准 |

**影响**:
- 线程索引计算不同
- 每个 wave/warp 处理的数据量不同
- 同步粒度不同

### 2. MMA Tile Shape
| 架构 | Tile Shape | 每次操作 |
|------|-----------|----------|
| MACA | 16×16×16 | 单次 MMA 指令 |
| A100 | m16n8k16 | 需要 2 次覆盖 16×16 |

**代码示例**:
```cpp
// MACA: 1 次 MMA 覆盖 16×16
accum[m][n] = __builtin_mxc_mma_16x16x16bf16(b[n][k], a[m][k], accum[m][n]);

// A100: 2 次 MMA 覆盖 16×16
wmma::mma_sync(c_frag[0], a_frag, b_frag[0], c_frag[0]); // 16×8
wmma::mma_sync(c_frag[1], a_frag, b_frag[1], c_frag[1]); // 16×8
```

### 3. 异步拷贝机制
| 特性 | MACA | A100 |
|------|------|------|
| 机制名称 | BSM (Buffered Shared Memory) | cp.async |
| 管理方式 | 计数器 (arrive_gvmcnt) | 组 (commit_group/wait_group) |
| 缓存控制 | 参数化 (cache_op, evict_op) | 修饰符 (.ca, .cg, .cs) |

### 4. 数据类型转换
| 操作 | MACA | A100 |
|------|------|------|
| F32→BF16 | 软件实现 (舍入+byte_perm) | 硬件指令 (cvt.rn.bf16.f32) |
| 性能 | 需要多条指令 | 单条指令 |
| 精度 | RNE 舍入 | RNE 舍入 |

---

## 代码模式对应示例

### 示例 1: MMA 计算循环

#### MACA 实现
```cpp
// 从 w8a16gemm_tn_16x64x128_2stage.h
AccumType accum[MMA_M][MMA_N] = {0};

for (uint32_t tile_k = 0; tile_k < loop_tile_k; ++tile_k) {
    for (uint32_t stage = 0; stage < kStages; ++stage) {
        // 加载数据到寄存器
        LDS(a[stage][m][k], smem_A[...], LdsType);
        LDS(b[stage][n][k], smem_B[...], LdsBType);

        // MMA 计算
        MMA_STAGE_MNK(stage, m, n, k);
        // 展开为: accum[m][n] = __builtin_mxc_mma_16x16x16bf16(b[stage][n][k], a[stage][m][k], accum[m][n]);
    }
}
```

#### NVIDIA A100 对应
```cuda
wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;

wmma::fill_fragment(c_frag, 0.0f);

for (int tile_k = 0; tile_k < loop_tile_k; ++tile_k) {
    // 加载数据
    wmma::load_matrix_sync(a_frag, smem_A + ..., lda);
    wmma::load_matrix_sync(b_frag, smem_B + ..., ldb);

    // MMA 计算
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
}
```

### 示例 2: 异步数据加载 + 双缓冲

#### MACA 实现
```cpp
// 预加载 2 个 stage
for (uint32_t stage = 0; stage < kStages; ++stage) {
    __builtin_mxc_ldg_b128_bsm_predicator(
        bsm_ldgA + stage * kSizeA,
        a_ptr + stage * kTileK + ldg_k,
        0, true, true, false, true,
        ldg_k + stage * kTileK, k_head, MACA_ICMP_SLT
    );
}

// 主循环
for (uint32_t tile_k = 0; tile_k < loop_tile_k; ++tile_k) {
    for (uint32_t stage = 0; stage < kStages; ++stage) {
        __syncthreadshared();

        // 加载下一个 tile
        __builtin_mxc_ldg_b128_bsm(bsm_ldgA + stage * kSizeA, a_ptr + ldg_k, ...);

        // 计算当前 tile
        MMA_STAGE_MNK(stage, m, n, k);

        // 等待加载完成
        arrive_gvmcnt((kStages - 1) * kLdgNum);
        __builtin_mxc_barrier_inst();

        a_ptr += kTileK;
    }
}
```

#### NVIDIA A100 对应
```cuda
// 预加载 2 个 stage
for (int stage = 0; stage < kStages; ++stage) {
    __pipeline_memcpy_async(smem_A + stage * kSizeA,
                           a_ptr + stage * kTileK,
                           kSizeA);
    __pipeline_commit();
}

// 主循环
for (int tile_k = 0; tile_k < loop_tile_k; ++tile_k) {
    for (int stage = 0; stage < kStages; ++stage) {
        __syncthreads();

        // 加载下一个 tile
        __pipeline_memcpy_async(smem_A + stage * kSizeA,
                               a_ptr + kTileK * (tile_k + kStages),
                               kSizeA);
        __pipeline_commit();

        // 计算当前 tile
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        // 等待加载完成
        __pipeline_wait_prior(kStages - 1);
    }
}
```

### 示例 3: Int8 权重反量化

#### MACA 实现
```cpp
// 从 w8a16gemm_tn_16x64x128_2stage.h:217-244
LdgBType b_tmp;  // 2×uint32, 包含 8 个 int8
float B_scale_f32;
float b_f32[8];
int32_t b_i32[8];

// 加载 packed int8
LDS(b_tmp, smem_B[...], LdsBType);

// 提取每个 int8 字节
reinterpret_cast<uint32_t *>(&b_i32)[0] = __builtin_mxc_sbfe(b_tmp[0], 0, 8);
reinterpret_cast<uint32_t *>(&b_i32)[1] = __builtin_mxc_sbfe(b_tmp[0], 8, 8);
reinterpret_cast<uint32_t *>(&b_i32)[2] = __builtin_mxc_sbfe(b_tmp[0], 16, 8);
reinterpret_cast<uint32_t *>(&b_i32)[3] = __builtin_mxc_sbfe(b_tmp[0], 24, 8);
// ... 继续提取剩余 4 个字节

// 反量化: int8 → float32
for (int i = 0; i < 8; ++i) {
    b_f32[i] = static_cast<float>(b_i32[i]) * B_scale_f32;
}

// 转换: float32 → bfloat16
CVT_F32X2_TO_BF16X2(reinterpret_cast<uint *>(&b[0][i])[0],
                    reinterpret_cast<uint *>(&b_f32)[0],
                    reinterpret_cast<uint *>(&b_f32)[1]);
```

#### NVIDIA A100 对应
```cuda
// 使用 CUDA intrinsics
int8_t b_i8[8];
float b_f32[8];
__nv_bfloat16 b_bf16[8];

// 加载 packed int8
int2 b_tmp = *reinterpret_cast<int2*>(smem_B + ...);

// 提取每个 int8 字节 (使用位操作或 __bfe)
b_i8[0] = __bfe(b_tmp.x, 0, 8);
b_i8[1] = __bfe(b_tmp.x, 8, 8);
b_i8[2] = __bfe(b_tmp.x, 16, 8);
b_i8[3] = __bfe(b_tmp.x, 24, 8);
// ... 继续提取

// 反量化: int8 → float32
#pragma unroll
for (int i = 0; i < 8; ++i) {
    b_f32[i] = static_cast<float>(b_i8[i]) * scale;
}

// 转换: float32 → bfloat16 (硬件指令)
#pragma unroll
for (int i = 0; i < 8; ++i) {
    b_bf16[i] = __float2bfloat16_rn(b_f32[i]);
}
```

---

## 性能考虑

### MACA 优势
1. **Wave size 64**: 更大的并行度，适合某些访存模式
2. **16×16×16 MMA**: 单次操作覆盖更大的 tile
3. **灵活的缓存控制**: BSM 机制提供细粒度控制

### A100 优势
1. **硬件类型转换**: F32↔BF16 转换更快
2. **成熟的生态**: 更多优化工具和库
3. **Warp size 32**: 更好的分支效率

### 移植建议
1. **Wave/Warp size 适配**: 注意线程索引计算
2. **MMA shape 调整**: MACA 的 16×16×16 vs A100 的 m16n8k16
3. **异步拷贝改写**: BSM ↔ cp.async 的语义差异
4. **类型转换优化**: 利用 A100 的硬件转换指令

---

## 参考资料

### MACA 相关
- MACA Runtime API 文档
- mcblas 汇编代码参考

### NVIDIA 相关
- [CUDA C++ Programming Guide - Warp Matrix Functions](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#wmma)
- [PTX ISA - Asynchronous Data Copies](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async)
- [CUTLASS - GEMM Optimization Techniques](https://github.com/NVIDIA/cutlass)

---
