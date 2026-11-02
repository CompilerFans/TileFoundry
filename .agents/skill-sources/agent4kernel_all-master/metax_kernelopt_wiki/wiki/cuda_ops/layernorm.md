# LayerNorm 算子技能

## 使用时机

当算子对每一行或最后一个维度做归一化时，使用此技能：

```text
Y = (X - mean) / sqrt(var + eps) * gamma + beta
```

常见 shapes：

```text
X:     [B, N]
gamma: [N]
beta:  [N]
Y:     [B, N]
```

## 默认策略

- `N` 中等时，一个 block 处理一行。
- 每个 thread 处理多个 columns。
- 使用 fp32 累加 sum 和 squared sum。
- 使用 block-level reduction 计算 mean 和 variance。
- 归一化后写出 output。
- 对 fp16/bf16 input，使用 fp32 accumulation，只在最终写出时 cast back。

## 必测项

- B = 1
- N = 1
- N = 31, 32, 33
- N = 1023, 1024, 1025
- fp32
- 支持时测试 fp16
- large B, small N
- small B, large N
- 方差很小的输入
- 数值幅度很大的输入

## 常见正确性失败

- 沿错误 axis 做 reduction。
- 对 mean 或 variance 使用 fp16 accumulation。
- 假设 `N` 是 2 的幂。
- 当 `N > blockDim.x` 或 `N` 不能被 block size 整除时缺少 boundary checks。
- gamma/beta indexing 不正确。
- variance 计算精度不足。
- 忘记在 `sqrt(var + eps)` 中加入 epsilon。

## 边界规则

- 每次从 `X[row, col]`、`gamma[col]` 和 `beta[col]` 加载时，都必须用 `col < N` 保护。
- 不要假设 `N <= blockDim.x`。
- Threads 可通过 `for (int col = threadIdx.x; col < N; col += blockDim.x)` 处理多个 columns。
- 必需 tail tests：N = 1023, 1024, 1025。

## 精度规则

- 对 fp16/bf16 input，sum 和 squared sum 使用 fp32 计算。
- mean 和 variance 使用 fp32 计算。
- 只在写最终 output 时 cast 到 output dtype。
- fp16 tolerance 可适度放宽，但不要用 tolerance 掩盖系统性错误。

## 常见性能问题

- 全局内存读取次数过多。
- reduction 低效。
- block size 配置不合理。
- `N` 较小时并行度低。
- 连续输入未使用向量化内存访问。

## 优化方向

- MACA/C500 目标上，优先评估 64-lane warp reduction、fp32 accumulation、shared-memory partials 和对齐向量化读写。

- small `N` 使用 warp-level reduction。
- moderate `N` 使用 block-level reduction。
- 根据 hidden dimension 调优 block size。
- 当 `N` 大、contiguous 且 aligned 时使用 vectorized loads。
- 避免不必要 synchronization。

## 相关 wiki

| 触发条件 | 读取资料 | 用途 |
|---|---|---|
| 处理归一化变体或不确定输入布局 | `../../../../../metax_kernelopt_wiki/wiki/operators/operator-normalization.md` | 补充 LayerNorm、BatchNorm、RMSNorm 等归一化算子的语义、axis 选择、参数索引和常见优化策略 |
| 出现精度失败、fp16/bf16 输入或方差很小的输入 | `../../../../../metax_kernelopt_wiki/wiki/guide/precision-guard.md` | 补充 fp32 accumulation、epsilon、方差计算和误差判断规则 |
