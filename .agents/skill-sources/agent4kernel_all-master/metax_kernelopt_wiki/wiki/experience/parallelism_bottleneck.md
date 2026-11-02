# 并行度瓶颈技能

## 使用时机

正确性通过，但性能较差，原因是有效工作的 threads 或 blocks 太少时使用。

## 典型表现

- grid size 相对数据规模太小。
- 一个 block 串行处理过多工作。
- small shapes 主要受 launch overhead 支配。
- block 过大、寄存器压力过高或 shared memory 使用过多，导致 occupancy 偏低。

## 常见原因

- 单个 thread 内部有 serial loops。
- 需要多个 blocks 时却让一个 block 处理大任务。
- 每个 thread 工作量过大。
- launch configuration 没有随问题规模扩展。

## 修复策略

1. 存在独立工作时增加 grid coverage。
2. 对 large tensors 使用 grid-stride loops。
3. 用固定性能用例实测调优 block size。
4. 避免用需要昂贵 atomics 的方式增加并行度。

## 验证

- 比较 small、medium 和 large shapes 的延迟。
- 检查 `runtime_ratio` 改善不是只限于一个挑选出来的单个用例。

## 风险

更多并行度可能增加 synchronization、atomics 或 memory traffic。
