# 精度错误技能

## 使用时机

数值误差过大时使用，尤其是 fp16/bf16、reductions、normalization、variance、exponentials 或 softmax。

## 典型表现

- fp32 通过但 fp16/bf16 失败。
- max absolute 或 relative error 超过 tolerance。
- 大幅值 inputs 失败。
- softmax 输出包含 NaN 或 sum 不接近 1。

## 常见原因

- 用 fp16 累加 reduction。
- softmax 没有先减 max。
- variance 公式数值不稳定。
- 比较 tolerance 对 dtype 不合理。
- 忽略 intermediate fp32 accumulation。

## 规则

- fp16/bf16 reduction 默认使用 fp32 accumulation。
- softmax 使用 max-subtraction 提升稳定性。
- LayerNorm mean 和 variance 使用 fp32 intermediate values。
- 根据 dtype 设置合理 tolerance，但不要放宽到掩盖真实 bug。

## 验证

- 测试 fp32 和 fp16/bf16（如适用）。
- 测试 large-magnitude 和 small-magnitude inputs。
- 报告 max absolute error 与 max relative error。

## 风险

过宽 tolerance 会隐藏错误。先修数值稳定性，再调整 tolerance。
