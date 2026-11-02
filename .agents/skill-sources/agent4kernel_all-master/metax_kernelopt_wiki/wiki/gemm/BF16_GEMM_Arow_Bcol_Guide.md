# BF16 GEMM 指南（A=row, B=col）

> 目标：在 MACA 上实现 A 行主序、B 列主序的 BF16 矩阵乘法。
> 场景：`C = A(MxK) * B(KxN)`，其中 `A[m*K+k]`，`B[col*K+k]`。

## 1. 必用 API（主路径）

### 1.1 MMA 主计算
- `__builtin_mxc_mma_16x16x16bf16(a_frag, b_frag, c_frag)`

用途：
- 内核核心乘加，BF16 输入，FP32 累加。
- K 主循环每个 tile 都会调用。

---

### 1.2 Global -> BSM/Shared 搬运
- `__builtin_mxc_ldg_b128_bsm_predicator(...)`
- `__builtin_mxc_ldg_b64_bsm_predicator(...)`（边界/对齐不满足时）

用途：
- 从全局内存高效搬到 BSM/shared。
- predicator 用于尾块边界保护（如 K 不是 16 的倍数）。

---

### 1.3 同步与等待
- `__builtin_mxc_arrive_gvmcnt(...)`
- `__builtin_mxc_arrive_bsmcnt(...)`
- `__builtin_mxc_barrier_inst()`
- `__builtin_mxc_barrier_shared()`（按需）

用途：
- 保证异步搬运完成后再读取 shared。
- 防止读未就绪 tile 导致错误或性能抖动。

---

## 2. 可选增强 API（稳定后再加）

### 2.1 调度控制
- `__builtin_mxc_schedbound_begin()`
- `__builtin_mxc_schedbound_end()`
- `__builtin_mxc_igroup_config(...)`

用途：
- 降低 pipeline 气泡，改善指令排布。

注意：
- 文档里有 internal 标记，建议用 A/B 测试验证收益。

---

### 2.2 Epilogue 转换
- `__builtin_mxc_cvt_f32tobf16(...)`（或 `__float2bfloat16`）

用途：
- 将 FP32 累加结果转回 BF16 输出。

---

## 3. 实战最小白名单

先只用这 5 个，最稳：
1. `__builtin_mxc_mma_16x16x16bf16`
2. `__builtin_mxc_ldg_b128_bsm_predicator`
3. `__builtin_mxc_arrive_gvmcnt`
4. `__builtin_mxc_barrier_inst`
5. `__builtin_mxc_cvt_f32tobf16`

如果尾块或对齐复杂，再补：
- `__builtin_mxc_ldg_b64_bsm_predicator`
- `__builtin_mxc_arrive_bsmcnt`
- `__builtin_mxc_barrier_shared`

---

## 4. 常见坑位

1. **把数学等价当成性能等价**
- A row/B col 与转置等价写法在性能上经常不等价。

2. **边界 predicator 不严谨**
- K 尾块（如 K=129）最容易读越界或补零错误。

3. **等待点放错**
- `arrive/barrier` 提前或滞后都会影响正确性/吞吐。

4. **过早引入 internal/unreleased API**
- 先跑通主路径，再逐步打开高级接口。
