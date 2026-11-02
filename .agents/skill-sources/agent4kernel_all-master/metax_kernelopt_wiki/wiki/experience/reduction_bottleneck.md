# Reduction 瓶颈技能

## 使用时机

正确性通过，但 reduction-heavy operator 很慢时使用，例如 sum、max、softmax 或 layernorm。

## 典型表现

- 每个 output 使用 serial loop。
- 全局原子操作竞争严重。
- shared memory 归约中的同步过多。
- 归约维度较大时延迟很高。

## 常见原因

- reduction 没有利用 warp 或 block parallelism。
- 多次从 global memory 读取同一行。
- 对每个 element 重复计算相同 reduction。
- 对独立 rows/segments 使用过少 blocks。

## 修复策略

1. 先确认正确性和边界 guard。
2. 使用 block-level 或 warp-level reduction，而不是单线程串行 reduction。
3. 对多个 rows/segments 并行分配 blocks。
4. 只有在能减少重复 global reads 时才引入 shared memory。
5. 对 softmax，避免为每个 output 重复计算 row max 和 row sum。

## 验证

- 使用相同的性能用例与基线比较。
- 测试非 2 的幂 reduction sizes。
- 检查 fp16/bf16 precision 不回归。

## 风险

更复杂的 reduction 容易引入同步、边界和 precision bugs。
