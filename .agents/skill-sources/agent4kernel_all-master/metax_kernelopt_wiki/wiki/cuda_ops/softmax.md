# Softmax 算子技能

## 使用时机

当算子在一行或最后一个维度上计算 softmax 时，使用此技能：

```text
Y[i, j] = exp(X[i, j] - max_j X[i, j]) / sum_j exp(X[i, j] - max_j X[i, j])
```

常见 shapes：

```text
X: [B, N]
Y: [B, N]
```

## 默认策略

- `N` 中等时，一个 block 处理一行。
- 先对 softmax dimension 做 max reduction。
- 再做 exponential sum reduction。
- 然后 normalize 并写 output。
- 对 fp16/bf16 input 使用 fp32 intermediates。
- 始终减去 row max 以保证数值稳定性。

## 必测项

- B = 1
- N = 1
- N = 31, 32, 33
- N = 1023, 1024, 1025
- fp32
- 支持时测试 fp16
- 较大的正值和负值
- 所有元素完全相同的行

## 常见正确性失败

- 忘记 max subtraction。
- 沿错误 axis 做 reduction。
- 假设 softmax dimension 是 2 的幂。
- 对 inactive max lanes 使用 `0` 而不是 `-inf`。
- exponent/sum 使用低精度。
- normalization denominator 错误。

## 边界规则

- 不要假设 softmax dimension 是 2 的幂。
- 做最大值归约时，未参与计算的 lane 必须用 `-inf` 作为中性值。
- 做求和归约时，未参与计算的 lane 必须用 `0` 作为中性值。
- 每次全局内存读取都必须用 `col < N` 做边界检查。
- 必需 tail tests：N = 1023, 1024, 1025。

## 常见性能问题

- 对全局内存的遍历次数过多。
- synchronization 过多。
- `N` 较小时 reduction 效率低。
- `N` 较大时 block size 配置不合理。
- 连续行未使用向量化访问。

## 优化方向

- MACA/C500 目标上，按 64-lane warp 重新检查 warp reduction、broadcast 和 mask；不要沿用写死 32-lane 的模板。

- small `N` 使用 warp-level reduction。
- moderate `N` 使用 block-level reduction。
- 根据 `N` 调优 block size。
- 尽可能将 intermediate values 保存在 registers 中。
- 如果任务重复，可考虑 small fixed `N` 的 specialized paths。

## 组合/掩码 softmax 规则

- 对 masked softmax / log-softmax，优先消除重复的 row max、exp-sum 或中间 mask 写回，但必须保持输入依赖、mask 语义和数值稳定规则。
- 只允许依据 `tmp_check.cuh` 中的算子定义做 specialization；不得从黑盒测试脚本推断固定输入、mask 或 shape 常量来预生成输出。

## 相关 wiki

| 触发条件 | 读取资料 | 用途 |
|---|---|---|
| 处理 softmax 变体或组合算子 | `../../../../../metax_kernelopt_wiki/wiki/operators/operator-softmax.md` | 补充 softmax、masked softmax、log-softmax 的数值稳定语义、axis 处理和 reduction/normalization 优化策略 |
| 出现精度失败、fp16/bf16 输入或极端数值输入 | `../../../../../metax_kernelopt_wiki/wiki/guide/precision-guard.md` | 补充 max subtraction、inactive lane 中性值、exp/sum 精度和误差判断规则 |
