# TileLang 优化检查清单

## 优化前准备

- [ ] kernel 输出正确（`profiler.assert_allclose(ref_program)`）
- [ ] 已有 baseline latency（`profiler.do_bench()`）
- [ ] 已知问题规模（M, N, K 或 seq_len, dim 等）

## 优先级 1：内存搬运

### Global → Shared

- [ ] 所有 global 访问都经过 shared memory staging（不在 fragment 循环中直接读 global）
- [ ] MACA 上把 `T.maca_async_copy` + barrier 作为候选方案，与 `T.copy` 基线对比 correctness、latency 和生成源码
- [ ] `T.copy` 的源地址对齐到 128-bit（16 字节），编译器才能生成向量 load

### L2 Cache Locality

- [ ] 启用 swizzle：`T.use_swizzle(panel_size=10, enable=True)`
- [ ] panel_size 根据 tile 形状调整（典型值 8-16）

### Shared Memory Bank Conflict

- [ ] shared memory shape 的最后一维不是 warp size（64）的倍数
- [ ] 如有 bank conflict，考虑 `make_swizzled_layout()` 或调整 tile shape

## 优先级 2：Tile Size

### MACA 启发式起点

```
block_M=128, block_N=128, block_K=128, threads=256, num_stages=0
```

### 调参方向

- [ ] block_M/N：受 shared memory 容量限制，先试 128，再试 64/256
- [ ] block_K：影响 K 循环次数和 shared memory 用量，典型 64/128
- [ ] threads：256（4 warps × 64）为默认，128 用于小 tile
- [ ] 用 autotune 搜索（见下方）

### Tile Shape 与 MMA 对齐

- [ ] block_M 和 block_N 应为 16 的倍数（MACA MMA = 16x16）
- [ ] block_K 应为 16 的倍数

## 优先级 3：流水线

### MACA 流水策略

- [ ] 方案 A：`T.Pipelined(num_stages=2)` + `T.copy`（简单，编译器管理流水）
- [ ] 方案 B：`T.Pipelined(num_stages=0)` + `maca_async_copy` + barrier（显式控制，作为候选优化验证）
- [ ] 对比两种方案的 latency

### 流水深度

- [ ] `num_stages=0`：无显式流水，通常需要配合 `maca_async_copy` 候选方案实测验证
- [ ] `num_stages=2`：双缓冲候选，期望 copy 和 compute 重叠；必须用生成源码、timeline 或 latency 对比验证是否真的生效
- [ ] `num_stages=3`：三缓冲，更深流水，但占用更多 shared memory
- [ ] shared memory 不够时降低 num_stages 或 block_K

## 优先级 4：Warp Policy

- [ ] `T.GemmWarpPolicy.Square`：默认，适合方阵 tile
- [ ] `T.GemmWarpPolicy.FullRow`：每 warp 处理完整一行，适合 M >> N
- [ ] `T.GemmWarpPolicy.FullCol`：每 warp 处理完整一列，适合 N >> M

## 优先级 5：数学精度

- [ ] `TL_ENABLE_FAST_MATH=True`：启用 fast exp/log 等（精度允许时）
- [ ] accum_dtype 用 `float32`（即使输入是 float16），避免累加精度损失
- [ ] 对比 fast-math 前后的数值差异

## 优先级 6：归约优化

- [ ] `T.reduce_max` / `T.reduce_sum` 的 `dim` 参数选择正确
- [ ] FlashAttention 中的 online softmax 需要两次归约（max + sum），确保顺序正确
- [ ] `clear=False` 参数：连续归约时不清零，减少冗余操作

## Autotune 检查

- [ ] 搜索空间覆盖：block_M/N [64, 128, 256]、block_K [64, 128]、num_stages [0, 1, 2]、threads [128, 256]
- [ ] warmup >= 10, rep >= 10（避免 GPU 频率波动影响）
- [ ] 用 `best.config` 和 `best.latency` 记录最优配置
- [ ] 对比 autotune 结果与启发式起点的加速比

## Profiling 检查

- [ ] `kernel.get_kernel_source()` 检查生成代码：
  - 是否有向量 load（128/256-bit）
  - 是否有 `memcpy_async` 指令
  - 是否出现 gemm/MMA/intrin 相关路径（具体名称以当前 backend 生成源码为准）
  - 是否有冗余同步
- [ ] `profiler.do_bench(backend="event")` 获取 kernel latency
- [ ] 对比不同 tile size 的 latency 曲线

## 常见性能问题

| 问题 | 现象 | 解决 |
|:-----|:-----|:-----|
| global 直接读 | latency 高，bandwidth 低 | 用 shared memory staging |
| bank conflict | shared memory 访问延迟高 | 调整 tile shape 或 swizzle |
| 流水不足 | compute 和 copy 无法重叠 | 增加 num_stages，或把 `maca_async_copy` 作为候选方案实测 |
| tile 太小 | SM 利用率低 | 增大 block_M/N |
| tile 太大 | shared memory 溢出 / occupancy 低 | 减小 block_M/N 或 num_stages |
| 未用 swizzle | L2 miss 率高 | `T.use_swizzle(panel_size=10, enable=True)` |
| 冗余同步 | 多余的 `T.sync_threads()` | 检查是否在 `T.Pipelined` 内外重复同步 |
