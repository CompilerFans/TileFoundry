---
name: maca-mxcc-builtins
description: "Use when MXMACA code directly uses mxcc __builtin_mxc_* functions such as MMA builtins, predicated global load/store, global-to-shared (BSM) loads, shared-memory transpose loads, shuffle operations, warp compare masks, or math/conversion builtins. Grounded in the official MXMACA 编译器内建函数编程指南 (CN_V01)."
---

# MXMACA 编译器 Builtin 函数指南

版本：v2.0（2026-08-15）

本技能覆盖 mxcc 编译器提供的 `__builtin_mxc_*` 低级内置函数。这些函数直接映射到硬件指令，用于需要手动控制指令选择的场景。

证据口径：官方《MXMACA 编译器内建函数编程指南》（OG-26013-000-F5_V01，2026-08-03）随本 skill 打包：

- `references/mxmaca-builtin-functions-guide-cn-v01.pdf`（原文）
- `references/mxmaca_builtin_functions_guide_cn_v01.txt`（提取文本，带 `===== Page N =====` 标记）

用 `rg "__builtin_mxc_..." references/mxmaca_builtin_functions_guide_cn_v01.txt` 检索并引用 Page 标记。注意：PDF 打印页码 = 提取文本 Page 标记 − 6（前 6 页为封面/目录/更新记录），下文引用均指提取文本的 Page 标记。本指南是唯一权威证据源：签名、参数语义与架构限制一律以指南描述为准。

## 本技能覆盖范围

指南 3.1-3.8 共 8 类接口（提取文本 Page 9-46）：

| 类别 | 函数族 | Page |
|:--|:--|:--|
| 访存 | `ldg_*_predicator`、`stg_*_predicator`、`ldg_*_predicator_ret`、`ldg_*_bsm` | 9-15 |
| 访存同步（3.1） | `load_shared_trans_*`、`arrive`、`arrive_gvmcnt`、`arrive_bsmcnt`、`barrier_ex`、`barrier_and_wait1/2/4` | 16-21 |
| 比较 | `uicmp/uicmpl`、`sicmp/sicmpl`、`fcmp/fcmpf/fcmph`（返回 warp 内 64-bit 比较结果掩码） | 21-23 |
| 类型转换 | `cvt_f32totf32`、`cvt_pk_f32tou8`、`b0~b3_cast_to_f32` | 23-25 |
| 混洗 | `mov_shfl`、`update_shfl`、`bsm_bpermute`、`bsm_permute`、`byte_perm` | 25-31 |
| 浮点乘加 | `pk_fma_f32/bf16/f16`、`fma_bf16` | 31-32 |
| MMA | 16x16x16f16 / 16x16x4f32 / 16x16x16i8 / 16x16x32i8 / 16x16x16bf16 / 16x16x4f64 / 16x16x8tf32 | 32-37 |
| 常用计算 | `mad_wide_i32/u32`、`pk_mul_f32`、`pk_add_f32`、`ubfe`、`sbfe`、`alignbit`、`cos/sin/rcp/sqrt/rsq`（f/h 变体）、`log_clampf` | 37-43 |
| 其他 | `get_time`、`read_xmsk`、`readfirstlane`、`readlane`、`writelane`、`nop` | 43-46 |

## 本技能不覆盖

- CuTe TiledMMA（封装了 MMA builtin）→ `maca-cute`
- 编译器选项 → `maca-mxcc-options`
- mxcc 编译流程 → `maca-mxcc-compiler-guide`
- C++ 编程指南 → `maca-cpp-programming`

---

## 1. 类型定义（Page 8）

指南签名使用 `__NATIVE_VECTOR__(N, T)` 定义的内置 vector 类型：

```cpp
typedef __NATIVE_VECTOR__(4, char)    v4i8;
typedef __NATIVE_VECTOR__(8, char)    v8i8;
typedef __NATIVE_VECTOR__(16, char)   v16i8;
typedef __NATIVE_VECTOR__(4, short)   v4i16;
typedef __NATIVE_VECTOR__(8, short)   v8i16;
typedef __NATIVE_VECTOR__(4, int)     v4i32;
typedef __NATIVE_VECTOR__(2, _Float16) v2f16;
typedef __NATIVE_VECTOR__(4, _Float16) v4f16;
typedef __NATIVE_VECTOR__(8, _Float16) v8f16;
typedef __NATIVE_VECTOR__(2, float)   v2f32;
typedef __NATIVE_VECTOR__(4, float)   v4f32;
typedef __NATIVE_VECTOR__(4, double)  v4f64;
// 另有 v1u8/v1u16/v2i16/v1u32/v2u32/v4u32/v2i32，共 19 个
```

---

## 2. 访存函数（Page 9-15）

### 2.1 谓词访存 `__builtin_mxc_ldg_*_predicator` / `stg_*_predicator`

活跃线程掩码由函数参数中 `cmp_operand1` 与 `cmp_operand2` 的比较结果生成（而非 `__activemask()`），因此可做边界谓词加载/存储。`ldg` 有 b8/b16/b32/b64/b128 及 `_v2s/_v2h/_v4c/_v4s/_v4h/_v8c/_v8s/_v8h/_v16c` 布局变体，`stg` 同族。

```cpp
// 通用签名模式（以 b32 为例，Page 9）
v1u32 __builtin_mxc_ldg_b32_predicator(void *global_addr, int offset, bool ret0_en,
        bool saddr_flag, bool pred_neg, bool is_async,
        unsigned cmp_operand1, unsigned cmp_operand2, int cmp_flag);
void __builtin_mxc_stg_b32_predicator(int *global_addr, int offset, v1u32 data,
        bool saddr_flag, bool pred_neg, bool is_async,
        unsigned cmp_operand1, unsigned cmp_operand2, int cmp_flag);
```

参数要点：

- `ret0_en=true`：非活跃线程返回 0（ldg 专用）
- `pred_neg=true`：活跃线程掩码取反
- `saddr_flag=true`：暗示编译器用 streg（single thread register）存地址
- `is_async=true`：编译器不再自动同步，用户必须自行插入 `__builtin_mxc_arrive*` 访存栅栏。**谨慎使用**
- `cmp_flag`：`MACA_ICMP_EQ/NE/UGT/UGE/ULT/ULE/SGT/SGE/SLT/SLE`（Page 10）

### 2.2 带默认返回值的谓词加载 `__builtin_mxc_ldg_*_predicator_ret`（Page 13-14）

与 `_predicator` 同族，额外第一个参数 `ret_val` 指定**非活跃线程的返回值**（`_predicator` 仅能通过 `ret0_en` 控制非活跃线程是否返回 0）。变体命名如 `__builtin_mxc_ldg_b32_predicator_v2h_ret`。

### 2.3 全局→共享直传 `__builtin_mxc_ldg_*_bsm`（Page 15-16）

从全局内存加载并**直接写入共享内存**（不经寄存器），返回一个标志位用于配对的 `barrier_and_wait*`；用 `__syncthreads()` 同步时返回值可忽略。

```cpp
v4u32 __builtin_mxc_ldg_b128_bsm(__shared__ void *shared_addr, void *global_addr,
        int offset, size_t mask, bool ret0_en, bool saddr_flag, bool pred_neg, bool is_async);
// offset: shared 与 global 地址共用的常量偏移；mask: 只能填 -1（当前无实际意义）
// 变体：b32→v1u32、b64→v2u32、b128→v4u32，返回值与 barrier_and_wait1/2/4 一一对应
```

### 2.4 访存栅栏（Page 16-21）

```cpp
void __builtin_mxc_arrive(unsigned flag);
// flag[5:0]=gvm_cnt, flag[6]=gvm_cnt_enable, flag[10:7]=bsm_cnt, flag[12]=bsm_cnt_enable
// flag=0 表示等待此前所有全局+共享内存操作完成
void __builtin_mxc_arrive_gvmcnt(unsigned gvmcnt);  // 全局队列剩余未完成数目标值，0~63
void __builtin_mxc_arrive_bsmcnt(unsigned bsmcnt);  // 共享队列剩余未完成数目标值，0~15
void __builtin_mxc_barrier_ex(int flag);
// 0: 指令屏障+内存栅栏（编译器按访存类型自动加）；1: 指令屏障+共享内存栅栏
// 2: 仅指令屏障（不加任何内存栅栏）；3: 无同步，仅阻止编译器优化
void __builtin_mxc_barrier_and_wait1(int scope, v1u32 ret_flag);  // 配 32-bit bsm
void __builtin_mxc_barrier_and_wait2(int scope, v2u32 ret_flag);  // 配 64-bit bsm
void __builtin_mxc_barrier_and_wait4(int scope, v4u32 ret_flag);  // 配 128-bit bsm
// scope=0: 仅内存栅栏语义（无跨 warp 共享时用）；scope=1: 等价 __syncthreads()
```

`ldg_*_bsm` + `barrier_and_wait*` 是官方给出的软件流水线原语：对两次 BSM 加载分别等待，可在两次拷贝之间插入 compute（Page 20 示例）。

### 2.5 共享内存转置加载 `__builtin_mxc_load_shared_trans_*`（Page 16）

```cpp
int64_t __builtin_mxc_load_shared_trans_4x16(__shared__ int64_t *shared_ptr);
int64_t __builtin_mxc_load_shared_trans_4x16_i64(__shared__ int64_t *shared_ptr);
v4i16  __builtin_mxc_load_shared_trans_4x16_v4i16(__shared__ v4i16 *shared_ptr);
// 另有 8x16 / 8x16_i64 / 8x16_v8i8 变体
```

**架构限制**：offload arch ≥ xcore1500（如 `--offload-arch=xcore1500`）。

---

## 3. 比较函数（Page 21-23）

返回 `uint64_t`，每 bit 对应 warp 内一个线程（warp=64）的比较结果：

```cpp
uint64_t __builtin_mxc_uicmp(unsigned int src0, unsigned int src1, int ICMP_OP);
uint64_t __builtin_mxc_uicmpl(uint64_t src0, uint64_t src1, int ICMP_OP);   // 64-bit
uint64_t __builtin_mxc_sicmp(int src0, int src1, int ICMP_OP);              // 有符号
uint64_t __builtin_mxc_sicmpl(long src0, long src1, int ICMP_OP);
uint64_t __builtin_mxc_fcmp(double src0, double src1, int fcmp_op);
uint64_t __builtin_mxc_fcmpf(float src0, float src1, int fcmp_op);
uint64_t __builtin_mxc_fcmph(_Float16 src0, _Float16 src1, int fcmp_op);
```

- 整数比较 `ICMP_OP` 取 `MACA_ICMP_*`（与 2.1 相同）
- 浮点比较 `fcmp_op` 取 `CMP_EQ/LT/LE/GT/GE/NEQ`，以及 `CMP_O`（有序，两者非 NaN 为 1）、`CMP_U`（无序，任一为 NaN 为 1）

---

## 4. 类型转换函数（Page 23-25）

```cpp
float __builtin_mxc_cvt_f32totf32(float);                      // float -> tf32，arch ≥ xcore1500
unsigned int __builtin_mxc_cvt_pk_f32tou8(float src0, unsigned int src1, unsigned int src2);
// float -> u8，插入到 src2 的 src1(0~3) 字节位置；连续 4 次可打包 int8x4
float __builtin_mxc_b0_cast_to_f32(int S0);  // S0.u[7:0]   -> float（无符号 u8 数值）
float __builtin_mxc_b1_cast_to_f32(int S0);  // S0.u[15:8]  -> float
float __builtin_mxc_b2_cast_to_f32(int S0);  // S0.u[23:16] -> float
float __builtin_mxc_b3_cast_to_f32(int S0);  // S0.u[31:24] -> float
```

---

## 5. 混洗函数（Page 25-31）

### 5.1 行内混洗 `__builtin_mxc_mov_shfl` / `update_shfl`

warp 内 64 线程分 4 个 row（row0=thread 0-15，…，row3=thread 48-63），每个 row 内做 16 线程混洗：

```cpp
int __builtin_mxc_mov_shfl(int val, int mode, int rmsk, int bmsk, int bc);
int __builtin_mxc_update_shfl(int old_val, int src, int mode, int rmsk, int bmsk, int bc);
// update_shfl: 索引越界且 bc=1 时返回 old_val（mov_shfl 无 old_val，bc=1 时保持原值）
```

- `mode` 编码（Page 25-26）：
  - `0x000-0x0FF` Quad Permutation（row 内 4 个 4 线程区间的置换）
  - `0x101-0x10F` Row Shift Left；`0x111-0x11F` Row Shift Right；`0x121-0x12F` Row Rotate Right
  - `0x140` Row Mirror；`0x150-0x15F` Row Broadcast
- `rmsk` bit0-3 对应 row0-3 是否参与；`bmsk` 控制每 row 内的 4 个 lane 组
- `bc=0` 越界线程写 0，`bc=1` 保持原值（mov_shfl）/ 写 old_val（update_shfl）

```cpp
// 每 16 线程反转（指南 Page 27 示例）
__builtin_mxc_mov_shfl(val, 0x140, 0xf, 0xf, false);
```

### 5.2 全 warp 混洗 `bsm_bpermute` / `bsm_permute`（Page 28-30）

```cpp
int __builtin_mxc_bsm_bpermute(int index, int data);  // dest[n] = data[floor(index[n]/4) % 64]
int __builtin_mxc_bsm_permute(int index, int data);   // dest[floor(index[n]/4) % 64] = data[n]
// index[0:63] = {256, 254, ..., 4, 0} 可实现 64 线程反转
```

### 5.3 字节重排 `__builtin_mxc_byte_perm`（Page 30-31）

```cpp
unsigned int __builtin_mxc_byte_perm(unsigned int s0, unsigned int s1, unsigned perm);
// dest 每个字节 = byte_permute({s0,s1}, perm 对应字节的索引)
// 选择子: 0-7 取 {s0,s1} 对应字节; 8-11 取字节 1/3/5/7 的符号位扩展
// （8→s0.byte1、9→s0.byte3、10→s1.byte1、11→s1.byte3）; 12=0x00; >=13=0xff
```

---

## 6. 浮点乘加函数（Page 31-32）

```cpp
v2f32    __builtin_mxc_pk_fma_f32(v2f32 a, v2f32 b, v2f32 c);       // 向量 FMA
v2f16    __builtin_mxc_pk_fma_bf16(v2f16 a, v2f16 b, v2f16 c);      // arch ≥ xcore1500
v2f16    __builtin_mxc_pk_fma_f16(v2f16 a, v2f16 b, v2f16 c);       // arch ≥ xcore1500
_Float16 __builtin_mxc_fma_bf16(_Float16 a, _Float16 b, _Float16 c); // 标量 FMA, arch ≥ xcore1500
```

---

## 7. MMA 指令（Page 32-37）

全部语义为 `D = A * B + C`，warp=64 协作执行。签名如下：

| Builtin | 签名 | 输出 | 架构限制 |
|:--|:--|:--|:--|
| `mma_16x16x16f16` | `v4f32 (v4f16 a, v4f16 b, v4f32 c)` | 16x16 f32 | — |
| `mma_16x16x4f32` | `v4f32 (float a, float b, v4f32 c)` | 16x16 f32 | — |
| `mma_16x16x16i8` | `v4i32 (int a, int b, v4i32 c)` | 16x16 i32 | arch < xcore1500 |
| `mma_16x16x32i8` | `v4i32 (v2i32 a, v2i32 b, v4i32 c)` | 16x16 i32 | arch ≥ xcore1500 |
| `mma_16x16x16bf16` | `v4f32 (v4f16 a, v4f16 b, v4f32 c)` | 16x16 f32 | — |
| `mma_16x16x4f64` | `v4f64 (double a, double b, v4f64 c)` | 16x16 f64 | — |
| `mma_16x16x8tf32` | `v4f32 (v2f32 a, v2f32 b, v4f32 c)` | 16x16 f32 | — |

```cpp
// Page 33 示例
__device__ v4f32 test_builtin_mxc_mma_16x16x16f16(v4f16 a, v4f16 b, v4f32 c) {
    v4f32 d = __builtin_mxc_mma_16x16x16f16(a, b, c);
    return d;
}
```

注意 int8 MMA 的架构分叉：xcore1000/xcore1080 用 `16x16x16i8`，xcore1500 及以上用 `16x16x32i8`（Page 34-35）。优先用 CuTe `TiledMMA` 封装，直接调用 builtin 仅在需要手动控制指令选择时使用。

---

## 8. 常用计算函数（Page 37-43）

```cpp
int64_t  __builtin_mxc_mad_wide_i32(int a, int b, int64_t c);        // 32x32+64 整数乘加
uint64_t __builtin_mxc_mad_wide_u32(unsigned a, unsigned b, uint64_t c);
v2f32    __builtin_mxc_pk_mul_f32(v2f32 a, v2f32 b);                 // 向量乘
v2f32    __builtin_mxc_pk_add_f32(v2f32 a, v2f32 b);                 // 向量加
unsigned __builtin_mxc_ubfe(unsigned data, unsigned field_offset, unsigned field_width); // 无符号位域提取
int      __builtin_mxc_sbfe(unsigned data, unsigned field_offset, unsigned field_width); // 有符号位域提取
unsigned __builtin_mxc_alignbit(unsigned a, unsigned b, unsigned shift); // 漏斗移位 ({a,b} >> shift[4:0]) & 0xffffffff
float    __builtin_mxc_cosf(float);  _Float16 __builtin_mxc_cosh(_Float16);  // 余弦
float    __builtin_mxc_sinf(float);  _Float16 __builtin_mxc_sinh(_Float16);  // 正弦
float    __builtin_mxc_rcpf(float);  _Float16 __builtin_mxc_rcph(_Float16);  // 倒数
float    __builtin_mxc_sqrtf(float); _Float16 __builtin_mxc_sqrth(_Float16); // 平方根
float    __builtin_mxc_rsqf(float);  _Float16 __builtin_mxc_rsqh(_Float16);  // 平方根倒数
float    __builtin_mxc_log_clampf(float);  // log2(x)，结果 clamp 到 [0,1]
```

---

## 9. 其他（Page 43-46）

```cpp
int64_t __builtin_mxc_get_time();          // 64-bit 时间戳
int64_t __builtin_mxc_read_xmsk();         // 当前线程活跃掩码
int     __builtin_mxc_readfirstlane(int data);  // 首个活跃线程的值；无活跃线程时取线程 0
int     __builtin_mxc_readlane(int data, int thread);      // 指定线程的值
int     __builtin_mxc_writelane(int val, int lane, int old_data); // 向指定线程写入新值
int     __builtin_mxc_nop(int n);          // 插入 n 个空操作，每个空操作 = 4 拍
```

---

## 10. 架构支持限制汇总

| Builtin | 限制 |
|:--|:--|
| `load_shared_trans_*` | ≥ xcore1500 |
| `cvt_f32totf32` | ≥ xcore1500 |
| `pk_fma_bf16` / `pk_fma_f16` / `fma_bf16` | ≥ xcore1500 |
| `mma_16x16x16i8` | < xcore1500（xcore1000/xcore1080） |
| `mma_16x16x32i8` | ≥ xcore1500 |

---

## 11. 使用建议

| 场景 | 推荐方式 | 原因 |
|:-----|:---------|:-----|
| GEMM kernel | CuTe TiledMMA | 封装了 MMA builtin，自动处理布局 |
| 自定义 MMA | 直接调用 builtin | 需要手动控制指令选择或特殊布局 |
| 边界 tile 的全局加载 | `__builtin_mxc_ldg_*_predicator[_ret]` | 谓词掩码避免越界 |
| 全局→共享流水线 | `ldg_*_bsm` + `barrier_and_wait1/2/4` | 不经寄存器、可对单次拷贝局部等待 |
| warp 内比较掩码 | `uicmp/sicmp/fcmp` | 一次指令得到 64-bit 比较结果 |
| 转置加载 | `load_shared_trans_*` | 需要 ≥ xcore1500 |

---

## 12. 实战调用模式（通用化示例）

以下示例演示本指南各类 builtin 的典型组合用法，均按指南签名编写，场景为通用 kernel（分块 GEMM、attention 类算子、归约等）。

### 12.1 边界谓词加载/写回

bool 谓词转换成比较对：`(pred, 1, MACA_ICMP_EQ)` 即 `exec_mask = (pred == 1)`；范围谓词用 `(index, limit, MACA_ICMP_SLT)` 即 `index < limit`。

```cpp
// 谓词 128-bit 加载：pred=false 的 lane 写 0（ret0_en=true）
// (gaddr, offset, ret0_en, saddr_flag, pred_neg, is_async, cmp1, cmp2, cmp_flag)
v4u32 v = __builtin_mxc_ldg_b128_predicator(
    gmem_ptr, 0, true, true, false, false, in_bounds, 1, MACA_ICMP_EQ);

// 范围谓词标量加载：index < limit 的 lane 加载，其余返回 0
v1u32 x = __builtin_mxc_ldg_b32_predicator(
    ptr, 0, true, true, false, false, index, limit, MACA_ICMP_SLT);

// 谓词写回：注意 stg 系列没有 ret0_en，第一个 bool 是 saddr_flag
__builtin_mxc_stg_b128_predicator(
    dst, 0, val, true, false, false, col_mask, 1, MACA_ICMP_EQ);
```

K 维尾部加载的分层写法：完整分片 → 恒真比较的谓词 b128（无条件 + 零填充语义）；需要逐 lane K 范围检查 → 范围谓词 b128（越界 lane 零填充）；尾部或非对齐 → 逐字节 guard 拷贝。

```cpp
if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0) {
    if (fragment_fully_valid) {
        return __builtin_mxc_ldg_b128_predicator(
            ptr, 0, true, true, false, false, 1, 1, MACA_ICMP_EQ);
    }
    return __builtin_mxc_ldg_b128_predicator(
        ptr, 0, true, true, false, false, k_lo, k_hi, MACA_ICMP_SLT);
}
// 逐字节 guard 拷贝（valid_bytes < 16 或地址非对齐）
```

### 12.2 全局→共享 BSM 流水线

BSM 是"全局直写共享内存"路径（指南 3.1.4），多级 tile 搬运与软件流水线的核心原语：

```cpp
// 全局→共享直传，mask 只能填 -1（指南 Page 15-16）
// 返回值为配对的 barrier_and_wait* 标志位；用 __syncthreads() 同步时可省略
v4u32 ret_flag = __builtin_mxc_ldg_b128_bsm(
    smem_dst, gmem_src, 0, -1, true, true, false, true);
__builtin_mxc_barrier_and_wait4(1, ret_flag);  // 128-bit 加载配 wait4

// 流水线模式（指南 Page 20）：对单次拷贝局部等待，两次拷贝间插入计算
v4u32 flag1 = __builtin_mxc_ldg_b128_bsm(smem1, gmem1, 0, -1, true, true, false, true);
v4u32 flag2 = __builtin_mxc_ldg_b128_bsm(smem2, gmem2, 0, -1, true, true, false, true);
__builtin_mxc_barrier_and_wait4(0, flag1);  // 只等第一次拷贝，然后 compute1()
__builtin_mxc_barrier_and_wait4(0, flag2);  // 再等第二次拷贝，然后 compute2()

// is_async=true 时自行同步的队列栅栏（指南 Page 16-18）
__builtin_mxc_arrive_gvmcnt(0);   // 全局队列目标值 0~63
__builtin_mxc_arrive_bsmcnt(0);   // 共享队列目标值 0~15
__builtin_mxc_barrier_ex(1);      // 指令屏障 + 共享内存栅栏
```

### 12.3 MMA 主循环

按指南的 `(a, b, c)` 顺序 + vector 累加器调用。K32 逻辑分块 = 2 条 K16 指令级联（i8 为例，对应指南 3.6.3/3.6.4 的架构限制）：

```cpp
// __MACA_ARCH__ 对应编译目标的 offload arch（如 xcore1500 → 1500）
__device__ __forceinline__ v4i32 int8_mma_k32(
    v2i32 a, v2i32 b, v4i32 c)
{
#if !defined(__MACA_ARCH__) || __MACA_ARCH__ >= 1500
    return __builtin_mxc_mma_16x16x32i8(a, b, c);   // xcore1500 及以上原生 K32
#else
    v4i32 acc = __builtin_mxc_mma_16x16x16i8(a[0], b[0], c);  // 低于 xcore1500：两条 K16
    return    __builtin_mxc_mma_16x16x16i8(a[1], b[1], acc);
#endif
}
```

用 MMA 做分片归约（ones-vector 技巧）：`B = {partial, 0}` 时结果 lane 0 即为跨 quad 的和，避免 smem 往返：

```cpp
__device__ __forceinline__ v4f32 quad_reduce_tf32(const v4f32& partial) {
    const v4f32 zero = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f32 r0 = __builtin_mxc_mma_16x16x8tf32({1.0f, 1.0f}, {partial[0], 0.0f}, zero);
    v4f32 r1 = __builtin_mxc_mma_16x16x8tf32({1.0f, 1.0f}, {partial[1], 0.0f}, zero);
    v4f32 r2 = __builtin_mxc_mma_16x16x8tf32({1.0f, 1.0f}, {partial[2], 0.0f}, zero);
    v4f32 r3 = __builtin_mxc_mma_16x16x8tf32({1.0f, 1.0f}, {partial[3], 0.0f}, zero);
    return v4f32{r0[0], r1[0], r2[0], r3[0]};
}
```

### 12.4 FP8 的 BF16 模拟路径

无原生 FP8 MMA 的目标上，把 e4m3 字节在位域内转成 BF16 对，再走 BF16 MMA（每个有限 E4M3FN 值都能精确表示为 BF16）：

```cpp
// e4m3 (sign:1 exp:4 man:3, bias=7) -> bf16 位模式，纯整数运算，无 FP 转换
__device__ __noinline__ unsigned short e4m3_to_bf16_bits(uint8_t x);
// 4 个 e4m3 -> bf16 对（按指南签名 v4f16 打包）
__device__ __forceinline__ v4f16 fp8x4_to_bf16_mma_frag(unsigned int packed);

__device__ __forceinline__ v4f32 fp8_mma_16x16x16(unsigned int a, unsigned int b, v4f32 c) {
    v4f16 a_bf16 = fp8x4_to_bf16_mma_frag(a);
    v4f16 b_bf16 = fp8x4_to_bf16_mma_frag(b);
    return __builtin_mxc_mma_16x16x16bf16(a_bf16, b_bf16, c);
}
```

### 12.5 packed FMA 与逐元素数学

softmax 类缩放惯用 `x * scale + beta` 一步完成；向量乘法 = 加数为 0 的 FMA：

```cpp
// softmax 缩放: x_vec = x_vec * scale_vec + beta_vec（每指令 2 个 float）
x_vec = __builtin_mxc_pk_fma_f32(x_vec, scale_vec, beta_vec);

// 逐元素向量乘（zero2 = {0.f, 0.f}）
result[i] = __builtin_mxc_pk_fma_f32(lhs[i], rhs[i], zero2);
```

### 12.6 lane 操作与归约

word-wise 泛型 shuffle（按 32/16/8-bit 字长拆对象逐字 shuffle）：

```cpp
template <typename T>
__device__ __forceinline__ T read_lane(T input, int lane_id) {
    using Word = /* uint32_t / uint16_t / uint8_t, 按 sizeof/align 选择 */;
    T output;
    auto* out_words = reinterpret_cast<Word*>(&output);
    const auto* in_words = reinterpret_cast<const Word*>(&input);
    #pragma unroll
    for (int w = 0; w < sizeof(T) / sizeof(Word); ++w)
        out_words[w] = static_cast<Word>(
            __builtin_mxc_readlane((unsigned int)in_words[w], lane_id));
    return output;
}

// row 混洗：old_val = 自身，bc=1 越界保持原值
word = __builtin_mxc_update_shfl(word, word, SHFL_MODE, ROW_MASK, BANK_MASK, 1);

// 块内一致值广播：首个活跃 lane 的值
int uniform = __builtin_mxc_readfirstlane(value);
```

### 12.7 位操作与布局转换

```cpp
// 位域提取（sbfe 对应有符号版）
return __builtin_mxc_ubfe(source, bit_start, num_bits);

// 寄存器内 fragment 布局置换（如 accumulator -> 转置存储布局），
// 每条指令做一次 2×32-bit 的字节级重排
uint32_t a = __builtin_mxc_byte_perm(ptr[2], ptr[0], perm_mask[0]);
ptr[2]    = __builtin_mxc_byte_perm(ptr[2], ptr[0], perm_mask[1]);
ptr[0]    = a;

// 共享内存转置加载（指南 3.1.5，需 offload arch ≥ xcore1500）
*(uint64_t*)frag = __builtin_mxc_load_shared_trans_4x16_i64((int64_t*)smem_ptr);
```

---

## 相关技能

| 场景 | 转到 |
|:-----|:-----|
| CuTe TiledMMA 封装 | `maca-cute` |
| 编译器选项 | `maca-mxcc-options` |
| mxcc 编译流程 | `maca-mxcc-compiler-guide` |
| C++ 编程指南 | `maca-cpp-programming` |
| GEMM 优化 | `maca-gemm-optimization` |
