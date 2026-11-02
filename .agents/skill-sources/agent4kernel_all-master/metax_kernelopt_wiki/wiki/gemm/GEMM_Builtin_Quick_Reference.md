# GEMM 优化专用 MACA Builtin 速查表

> 来源：`maca_builtin/MACA_Builtin_Function_User_Guide.md`
> 用途：给 GEMM / WMMA / MMA 内核开发时快速查接口。

## A. MMA 核心（第一优先级）

- `__builtin_mxc_mma_16x16x16f16(v4f16 a, v4f16 b, v4f32 c) -> v4f32`
- `__builtin_mxc_mma_16x16x16bf16(v4f16 a, v4f16 b, v4f32 c) -> v4f32`
- `__builtin_mxc_mma_16x16x8tf32(v2f32 a, v2f32 b, v4f32 c) -> v4f32`
- `__builtin_mxc_mma_16x16x16i8(int a, int b, v4i32 c) -> v4i32`
- `__builtin_mxc_mma_16x16x32i8(v2i32 a, v2i32 b, v4i32 c) -> v4i32`

**用途**：主乘加计算  
**建议**：BF16 原生 kernel 优先 `...16bf16`，acc 保持 `v4f32`。

---

## B. Global→Shared 高效搬运（第二优先级）

- `__builtin_mxc_ldg_b64_bsm_predicator(...)`
- `__builtin_mxc_ldg_b128_bsm_predicator(...)`

配套等待/同步：
- `__builtin_mxc_arrive_gvmcnt(...)`
- `__builtin_mxc_arrive_bsmcnt(...)`
- `__builtin_mxc_barrier_inst()` / `__syncthreads()`

**用途**：替代低效 scalar load，构建 tile pipeline。  
**建议**：固定向量宽度（64/128bit）+ predicator 做边界。

---

## C. 调度编排（第三优先级）

- `__builtin_mxc_schedbound_begin()`
- `__builtin_mxc_schedbound_end()`
- `__builtin_mxc_igroup_config(...)`（需编译选项）

**用途**：控制 LDS/MMA/STS 排布，降低 pipeline 气泡。  
**建议**：先在 K-loop 外围加 schedbound，再调 igroup。

---

## D. 数据转换（精度链路）

- `__builtin_mxc_cvt_f32tobf16(...)`
- `__builtin_mxc_bf16_to_f32(...)`
- `__builtin_mxc_cvt_pk_f16tof32(...)`
- `__builtin_mxc_cvt_pk_f32tobf16(...)`

**用途**：输入预处理、epilogue、pack/unpack。  
**建议**：尽量在内循环外做转换。

---

## E. 位操作（量化/打包常用）

- `__builtin_mxc_sbfe(...)`
- `__builtin_mxc_ubfe(...)`
- `__builtin_mxc_byte_perm(...)`
- `__builtin_mxc_alignbit(...)`
- `__builtin_mxc_alignbyte(...)`

**用途**：i8/f8/bf8 路线的解包与重排。  
**建议**：前置到 load 阶段，避免压在 MMA 热路径。

---

## F. 同步与栅栏

- `__builtin_mxc_barrier_inst()`（仅同步）
- `__builtin_mxc_barrier_shared()`（shared fence）
- `__builtin_mxc_fence(order, scope)`

**用途**：保证 bsm/lds 数据可见性。  
**建议**：使用最小必要屏障，避免过同步。

---

## G. 不建议优先用（除非特定场景）

- `__builtin_mxc_load_global_async*`（文档标 retired）
- bitwise cast 老接口（文档标 retired，建议 `reinterpret_cast`）
- 大量 `unreleased` 接口（先确认编译器/芯片可用）

