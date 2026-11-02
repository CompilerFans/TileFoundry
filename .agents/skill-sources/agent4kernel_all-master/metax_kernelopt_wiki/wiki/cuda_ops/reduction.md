# Reduction 算子技能

## 使用时机

当算子对一个或多个维度做 reduction 时，使用此技能。

示例：

```text
sum
mean
max
min
argmax
variance
norm
```

## 默认策略

- 先识别 reduction axis 和 output shape。
- 当被 reduce 的维度中等时，从 one block per output row/tile 开始。
- 每个 thread 用 strided loop 累加多个 elements。
- 对 fp16/bf16 inputs，除非明确禁止，否则使用 fp32 accumulation。
- 优化前先实现正确的 block-level reduction。
- 每次全局内存读取都要做边界检查。

## 必测项

- reduction dimension = 1
- reduction dimension = 31, 32, 33
- reduction dimension = 1023, 1024, 1025
- batch 较小、归约维度较大
- batch 较大、归约维度较小
- fp32
- 支持时测试 fp16/bf16
- max/min 使用 negative values
- sum/mean/variance 使用数值幅度很大的输入

## 常见正确性失败

- 沿错误 axis 做 reduction。
- output shape 错误。
- 假设 reduction size 是 2 的幂。
- inactive lanes 缺少 boundary checks。
- neutral element 使用错误。
- 使用 fp16 accumulation。
- block reduction 中缺少 synchronization。
- 多个 blocks 写同一 output 时出现 race conditions。

## 常见性能问题

- 单个 thread 内串行归约。
- 过多 global atomics。
- synchronization 过多。
- block size 配置不合理。
- shared memory 或 registers 过多导致 occupancy 低。
- 单次或两阶段策略足够时，却使用多个 kernel launches。

## 优化方向

- MACA/C500 目标上，warp-level reduction 必须按 64-lane warp 设计；优先用 shuffle/shared-memory partials，避免 hot path global atomic。

- 在每个 warp 内使用 warp-level reduction。
- 只将 shared memory 用于 cross-warp partials。
- 根据 reduction dimension 调优 block size。
- 当一个 block 可以独占一个 output 时，避免 global atomics。
- 只有一个 block 无法高效覆盖 reduction 时才使用 two-stage reduction。

## 组合算子优化规则

- 对 pooling/reduction -> linear 这类固定语义组合，优先评估单 kernel fusion，减少 per-call allocation、host 初始化拷贝、中间 global buffer 和额外 launch；只允许利用 `tmp_check.cuh` 中真实存在的常量/生成逻辑，不能从测试脚本推断数据规律。
- 对 reduction -> concat/duplicate 组合，优先评估 producer 直接写入重复输出位置，避免中间 buffer、device-to-device copy 和额外 launch；必须保持 `tmp_check.cuh` 中的 axis、channel subset 和输出布局语义。

## 边界规则

对任意归约长度，未参与计算的 lane 都必须使用正确的中性值：

```text
sum/mean: 0
max: -inf
min: +inf
product: 1
```

每次 load 都必须用 `idx < valid_size` 保护。

## 相关 wiki

| 触发条件 | 读取资料 | 用途 |
|---|---|---|
| 处理具体 reduction 变体或组合算子 | `../../../../../metax_kernelopt_wiki/wiki/operators/operator-reduce.md` | 补充 sum、mean、max/min、variance、argmax 等 reduce 算子的语义、axis/output shape 和中性值规则 |
| 需要从正确实现推进到性能优化 | `../../../../../metax_kernelopt_wiki/wiki/guide/kernel-reduction.md` | 补充 block/warp reduction、shared-memory partials、shuffle 和多阶段归约实现模式 |
