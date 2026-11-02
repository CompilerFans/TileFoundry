# GEMM 优化技术

<!-- tl;dr: Complete GEMM optimization: MMA instructions (16×4 × 4×16 in 32 cycles), Global Memory (L2 cacheline 128B, GVM Buffer ≤12 safe), Shared Memory (Bank Conflict with C500 Wave=64, Swizzle, BSM Buffer 16 entries), Split-K (AtomicAdd/Reduction modes), McSim ISA simulator, instruction latency hiding, L2 cache reuse via block dispatch order -->

GEMM (General Matrix Multiplication) 是 GPU 计算的核心算子。本文档从 MMA 指令、分块策略、内存优化到 Split-K 完整覆盖 GEMM 优化技术。

---

## GEMM 基础

### 矩阵乘定义

$$C_{m \times n} = A_{m \times k} \times B_{k \times n}$$

CPU 朴素实现需要 `m*n*k` 次乘法和加法，且需重复从内存加载数据。

### Tiling (分块)

GEMM 优化的核心概念，通过对 M/N/K 维度分块利用局部性和并行性:

```cpp
for (int m = 0; m < M; m += mtile)
    for (int n = 0; n < N; n += ntile)
        for (int k = 0; k < K; ++k)
            for (int i = 0; i < mtile; ++i)    // compute one tile
                for (int j = 0; j < ntile; ++j)
                    C[m+i][n+j] += A[m+i][k] * B[k][n+j];
```

**优点**: 多个 C 的 Tiles 可以并行计算，C 的 Tile 可以放入 Cache/Shared Memory。

### 矩阵存储顺序

| 术语 | 行主序 (Row Major) | 列主序 (Col Major) |
|------|-------------------|-------------------|
| lda (leading dimension) | 列数 | 行数 |
| 连续方向 | 行方向 | 列方向 |

lda/ldb/ldc 用于计算元素偏移:
- 行主序: `A[i][j] = A[i*lda + j]`
- 列主序: `A[i][j] = A[i + j*lda]`

---

## MACA GEMM 术语

| 术语 | 说明 |
|------|------|
| **AP** | Accelerator Processor，Block 的执行单元。由多个 PEU 组成 |
| **PEU** | Processing Element Unit，Wave 执行的最小单元 |
| **Wave** | 线程束，64 个线程。一个 Wave 在一个 PEU 上执行 |
| **Block** | 线程组，通常是 Wave 的整数倍 (如 64、256) |
| **Grid** | 多个 Block 构成 Grid |

---

## MMA 指令

MMA (Matrix Multiply Accumulate) 指令以单条指令完成矩阵乘法。

### 基本规格 (float32)

```
C = A × B

A 矩阵: M × K = 16 × 4  (列主序排布)
B 矩阵: K × N = 4 × 16  (行主序排布)
C 矩阵: M × N = 16 × 16 (列主序排布)

由 MMA(C, A, B) 一条指令即可完成
```

### 线程排布

对于 C 矩阵 (16×16)，一个线程负责计算 **4 个数**。Wave 内 64 线程协作完成整个 Tile 的计算。

### 算力计算

```
峰值算力 = flops / time
fmma 需要的 cycle 数: 32 cycles
一条 MMA 的计算量: 16×16×4×2 = 2048 flops
104 AP 同时计算: 2048 × 104 × 4 PEU
```

---

### 全部 MMA 变体

`__builtin_mxc_mma_<M>x<N>x<K><type>` 命名规则: M×N 输出 Tile, K 维一次乘加。

| Builtin | 精度 | 输入类型 | 累加器 | K/指令 | 说明 |
|---------|------|----------|--------|--------|------|
| `mma_16x16x4f32` | FP32 | float | v4f32 | 4 | 基础浮点 MMA (现有描述) |
| `mma_16x16x16f16` | FP16 | v4f16 | v4f32 | 16 | FP16 输入, FP32 累加 |
| `mma_16x16x16bf16` | BF16 | v4f16 | v4f32 | 16 | BF16 输入, FP32 累加 |
| `mma_16x16x8tf32` | TF32 | v2f32 | v4f32 | 8 | TF32 输入 (A100 对应) |
| `mma_16x16x16i8` | INT8 | int | v4i32 | 16 | INT8 输入, INT32 累加 |
| `mma_16x16x32i8` | INT8 | v2i32 | v4i32 | 32 | INT8 宽 K 版 |
| `mma_16x16x32bf8` | BF8 | — | — | 32 | BF8 输入 |
| `mma_16x16x32f8` | F8 | — | — | 32 | F8 输入 |
| `mma_16x16x4f64` | FP64 | double | v4f64 | 4 | 双精度 |

### MACA vs A100 MMA 对比

| 特性 | MACA C500 | NVIDIA A100 |
|------|-----------|-------------|
| 参与线程 | **64** (1 Wave) | 32 (1 Warp) |
| FP16/BF16 Tile | 16×16×16 (1 指令) | m16n8k16 (2 指令覆盖 16×16) |
| TF32 Tile | 16×16×8 | m16n8k8 |
| FP64 Tile | 16×16×4 | m8n8k4 |
| F32→BF16 转换 | 软件实现 (舍入+byte_perm) | 硬件指令 cvt.rn.bf16.f32 |
| 异步拷贝机制 | BSM + 计数器 (arrive_gvmcnt) | cp.async + 组 (wait_group) |

> MACA 单条 16×16×16 MMA 等价 A100 两条 m16n8k16。MACA Wave=64 相比 A100 Warp=32 每个线程负责更多计算。

完整 builtin API 参考和移植代码模式详见 [MACA Builtin 函数参考](../../references/maca-builtins.md)。
需要确认 Wave 内线程、A/B/C operand 与 MTREG 对应关系时，参考 MMA layout 文档：
[FP32->FP32 16x16x4](mma-fp32-in-fp32-out-16x16x4-layout.md)、
[FP16->FP32 16x16x16](mma-fp16-in-fp32-out-16x16x16-layout.md)、
[INT8->INT32 16x16x16](mma-int8-in-int32-out-16x16x16-layout.md)。

## Global Memory 优化

### L2 Cache Line

- Cache Line = **128 Bytes**
- L2 从 Global Memory 读取以 128 Bytes 为单位
- 硬件将连续线程访问的连续内存合并为一次 Global Memory 读取
- 连续线程应尽量满足连续的 128 Bytes 对齐

```
ldg_b64  → 128 Byte / 8 = 16 线程连续即可填满一个 Cache Line
ldg_b128 → 128 Byte / 16 = 8 线程连续即可填满一个 Cache Line
```

### GVM Buffer

访存指令 Issue 以 AP 为单元，存在 GVM Buffer 存储发射但数据未返回的指令:

| Buffer 深度 | 状态 |
|-------------|------|
| ≤ 12 条 | 正常，无堵塞 |
| 13-16 条 | 逐渐拥堵 |
| ≥ 17 条 | **严重堵塞** |

**优化**: 使用宽位访存指令减少 GVM 指令数量:
```
ldg_b32 × 2 条/线程  →  ldg_b64 × 1 条/线程
ldg_b64 × 2 条/线程  →  ldg_b128 × 1 条/线程
```

### GvmFlBsm (Global to Shared Memory Direct)

`ldg` 指令可直接从 Global Memory 读取到 Shared Memory，跳过 Register:

```
普通路径:  Global Memory → Register → SM → Register
GvmFlBsm:  Global Memory → SM → Register
```

减少了 Register 中转，降低寄存器压力。

---

## Shared Memory 优化

### Bank 组织

- Shared Memory 中连续 32 bit (4 Bytes) 依次分配到 32 个 Bank
- 每 Bank 带宽: 32 bit/clock cycle

### Bank Conflict 规则 (64 线程)

| 指令宽度 | 判断粒度 | 规则 |
|----------|----------|------|
| `sts/lds_b16` | 32 线程/组 | 连续 32 线程无 conflict |
| `sts/lds_b32` | 32 线程/组 | 连续 32 线程无 conflict |
| `sts/lds_b64` | 16 线程/组 | 连续 16 线程无 conflict |
| `sts/lds_b128` | 8 线程/组 | 连续 8 线程无 conflict (已最大化 Bank 利用率) |

> 特殊情况: 连续地址访问时，硬件 Buffer 最多同时读取 32 线程，需判断 32 线程范围内是否存在 Conflict。

### Swizzle 解决 Bank Conflict

列主序 A (行主序 B) 矩阵的 MMA 排布与 Global Memory 连续方向一致，基本无 Bank Conflict。

行主序 A 矩阵需要 Swizzle:

```
// sts_b64 无 conflict; lds_b64 存在 conflict
// Swizzle: 对每组 64 Bytes 进行循环偏移 (XOR)

s[threadIdx.x][threadIdx.y ^ threadIdx.x]  // XOR 打散地址映射
```

**效果**: STS 时对每 64 Bytes 循环偏移，LDS 时 Bank 对齐，消除 Conflict。

### BSM Buffer

BSM 访存指令 Issue 以 AP 为单元，两个通道:
- Channel 0: PEU0 + PEU1
- Channel 1: PEU2 + PEU3

Buffer 大小 = **16 条**。4 个 PEU 同时连续 Issue 4 条 BSM 指令 = 通道占满 → 堵塞。

`sts` 指令不能连续 cycle Issue。

### BSM 访存合并

将多个窄位宽访存合并为一次宽位宽访存:

```
// 优化前: sts/lds_b32 × 4 次
// 优化后: sts/lds_b128 × 1 次
```

部分指令支持一次访存储两组数据到不同地址 (当成两条指令但只 Issue 一次)。`lds` 指令需要的 cycle 数在几十到 ~100 cycle 之间，与位宽等因素有关。

### 线程间数据交换

当 Shared Memory 不够用时 (如 256 线程需要 32KB SM，512 线程需要 64KB SM)，可使用**线程间数据交换指令**减少 SM 使用 (TN 模式下使用)。

---

## 指令排序

### 指令延迟

| 指令类型 | Issue 间隔 | 延迟 |
|----------|-----------|------|
| 大部分指令 | 4 cycle | - |
| fmma | 32 cycle | 有空闲 cycle 可穿插其他指令 |

### 延迟隐藏策略

**用计算的 Latency 掩盖访存的 Latency**:
- 在一个循环内对 A/B 矩阵进行 Global Memory Load 后立即进行 MMA 计算
- 在 MMA 计算期间穿插下一轮 Global Memory Load 指令
- 块内部时序穿插: 将不影响数据依赖的指令交叉排列

### 计算访存比

- `tile_m` 和 `tile_n` 越大，计算访存比越大
- 大 Tile 的 Kernel 更容易实现计算 Latency 掩盖访存 Latency，达到更高利用率
- **设计 Kernel 关注一个循环的计算访存比** (不涉及 C 的 Load/Store)
- 需要保证一个循环内**足够多的 MMA 数量**才能掩盖访存 Latency

---

## L2 Cache 复用

GVM 指令首先访问 L2 Cache。L2 命中则无需访问 Global Memory。

**Block 下发顺序** 对 L2 Cache 复用率有影响:
- Grid 的 Block 按 `x, y, z` 三个维度顺序下发
- 不同下发顺序对应不同 L2 Cache 复用率
- 对于 `m >> n` 的输入，调换 `gridx` 和 `gridy` 下发顺序可能更好:
  ```cpp
  gridx = ceil(n / tile_n);
  gridy = ceil(m / tile_m);
  ```

---

## S 寄存器使用建议

普通 STE 指令对 S 寄存器的访问和 GVM 指令对 S 寄存器的访问**共用一个通道**:
- GVM 指令堵塞 → STE 指令 Issue 受影响 → 影响 Kernel 运行
- **建议**: 在一个 kloop 内进行数据 Load 时，mtreg 足够的情况下使用更多 offset 而非 STE 指令累加基地址

---

## 长尾效应 (Tile Effects)

在追求极致性能时需考虑不同输入 Size 对 Kernel 执行的影响:
- 核心思想: **将硬件计算资源的利用率调整到最大**
- 大 Tile Kernel (如 256×192) 对硬件资源的利用率更高
- 对于非整除的 Size，边缘 Tile 的计算效率下降

---

## 硬件资源推荐配置

| Threads/Block | Shared Memory | 说明 |
|---------------|---------------|------|
| 256 | 32 KB | 标准配置 |
| 512 | 64 KB | 大 Block，更高 Occupancy |

---

## Batched GEMM 与 StridedBatched GEMM

| 类型 | 数据指针 | Batch 维度 |
|------|---------|-----------|
| **Batched** | `T**` (指针数组) | `gridDim_z` |
| **StridedBatched** | `T*` (单一指针 + 跨步) | `gridDim_z` |

StridedBatched 使用单一连续内存块 + stride 参数定位不同 batch 的矩阵。

### Offset 参数

用于实现大矩阵输入下的局部计算:
- 如 A 矩阵 `m=1024, k=2048`, 实际参与计算的 A 是 `m=512, k=1024`
- 通过 `abase` offset 指定起始位置

---

## Split-K

将 K 维度切分到多个 Block，每个 Block 计算部分 K 的结果，最后汇总。

### 两种实现模式

**1. AtomicAdd 模式** (原子累加):
```
C0 = C0 * beta  (额外函数)
C0 += KPartition GEMM() * alpha
```

**2. Reduction 模式** (归约累加):
```
C[1..nk] = KPartition GEMM() * alpha
C0 = beta * C0 + C1 + C2 + ... + Cnk  (CalcDstReduction 函数)
```

### Split-K 实现步骤

1. **K Partition GEMM**: `bidz` 映射到 K 维度分块 (与 batched/stridedbatched 的 `gridDim_z` 冲突)
2. 通过 `bidz` 计算 A、B、C 矩阵的地址偏移
3. 通过 `bidz` 计算每个 Block 需要计算的 K 大小
4. 利用非 32 整数倍支持的 Kernel 运行

### Split-K 寄存器变量

**Mtype (向量寄存器)**:
- `ak`: Load A 数据的 K 位置
- `bk`: Load B 数据的 K 位置

**Stype (标量寄存器)**:
- `bidz`: K 维度分块 (可复用)
- `ktail`: K 非 32 整数倍部分 `(k-1)%32 + 1`
- `kOffset`: ktail 部分的地址偏移
- `kmsk`: K 位置的 Mask
- `aColScale`: A 矩阵一行偏移
- `bRowScale`: B 矩阵一列偏移
- `kbegin`: 当前 Block 起始 K
- `kslice`: K 维度切片大小 `k / ksplit`
- `ksplit`: K 维度分块数量
- `bank`: Reduction 模式中 C 做 ksplit 的块 Offset

**新增 Push 参数**:
- `kslice`: K 维度切片大小
- `ksplit`: K 维度分块数量

---

## McSim 仿真器

McSim 是包含 C500 ISA 的仿真器，使用类 C 语言模拟 GPU Kernel 执行。

### 基本用法

```cpp
// 真实汇编: add_u32 r0, r0, r1
// McSim 写法:
add_u32(r0, r0, r1);
```

### 寄存器类型

| 类型 | 作用域 | 说明 |
|------|--------|------|
| `mtreg` (r0, r1, ...) | 单线程 | 每个线程独有的向量寄存器 |
| `sreg` (s0, s1, ...) | 单 Wave | 64 线程共有的标量寄存器 |
| 特殊寄存器 | - | `cmsk`, `xmsk`, `smsk` 等 |

### 运行与调试

```bash
# 运行特定 Kernel
./example_kernels --gtest_filter=*SGemmnt32x32*

# 启用 Trace
export MC_TRACE_ON=1

# 仅运行指定 Block
export MC_DEBUG_BLOCK=0,0,1

# Dump 寄存器
DUMP_REG_U32 / DUMP_REG_U64
```

---

## 相关页面

- [SGEMM 性能建模与优化](kernel-sgemm.md) — SGEMM 完整优化链路
- [MACA Builtin 函数参考](../../references/maca-builtins.md) — 完整 Builtin API + MACA vs A100 MMA 映射
- [Kernel 优化技巧](../cuda_ops/kernel-optimization.md) — 优化 Checklist & 三大支柱
- [C500 芯片架构](../hardware/c500-arch-overview.md) — 硬件架构与存储子系统
- [MXMACA 语言与编译器](../hardware/mxmaca-language-compiler.md) — 语言特性与编译流程
