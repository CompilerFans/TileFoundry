# Roofline 优化方法论

<!-- tl;dr: Roofline-driven optimization loop: profile, compute gaps, identify bottleneck, apply one concrete edit, verify performance and correctness. -->

Roofline 用于把 kernel 的实测性能放到“算力上限”和“带宽上限”之间，判断优化方向。它适合做迭代决策，不适合替代源码、汇编和正确性检查。

边界分工：工具采集流程见 [性能分析工具](../../references/profiling-tools.md)；指标含义和信号解释见 [性能指标解释](../../references/performance-metric-interpretation.md)；本页只回答“拿到 Roofline 和指标后下一轮该怎么选优化方向”。

## 四阶段循环

1. **Profile**: 采集耗时、FLOPs、Bytes、Achieved Bandwidth、Roofline 位置和关键 stall。
2. **Compute Gaps**: 计算 compute gap、bandwidth gap、roofline gap。
3. **Identify Bottleneck**: 判断当前更像 compute-bound、memory-bound 还是 under-roof。
4. **Optimize**: 选择一个最小可验证修改，重新采集同一 shape。

每轮只改一个主要因素。多个修改一起上会让收益和回退都难以归因。

---

## 基本公式

```text
AI = FLOPs / Bytes
Bandwidth Utilization = Achieved Bandwidth / Peak Bandwidth
Compute Gap = 1 - Measured FLOPS / Peak FLOPS
Bandwidth Gap = 1 - Achieved Bandwidth / Peak Bandwidth
Roofline Ceiling = min(Peak FLOPS, AI * Peak Bandwidth)
Roofline Gap = 1 - Measured FLOPS / Roofline Ceiling
```

百分比展示时，将 gap 乘以 100。

---

## 分流策略

| 判断 | 常见原因 | 优先动作 |
|------|----------|----------|
| Memory-bound | AI 低，带宽上限限制性能 | 减少 bytes、合并访存、向量化、提高 cache 命中、增加数据复用 |
| Compute-bound | AI 高，计算峰值限制性能 | 检查 MMA/MTE 路径、减少类型转换、展开热循环、提高指令吞吐 |
| Under-roof | 离当前屋檐远 | 查 occupancy、stall、bank conflict、同步、依赖链、tail effect |
| Mixed | 多个信号同时明显 | 先处理最小、风险最低且证据最强的瓶颈 |

---

## 优化顺序建议

1. 先修正确性和稳定性，避免在错误结果上优化。
2. 先处理明显的 private memory、越界、同步错误和无效 launch。
3. memory-bound 优先减少数据搬运，再考虑更复杂的 shared memory staging。
4. compute-bound 先确认实际指令路径，再调整 tile、dtype 和循环结构。
5. under-roof 优先查 stall、shared memory conflict 和 occupancy。
6. 每轮记录 shape、输入分布、编译选项、耗时和关键指标。

---

## 验证要求

- 同一 shape、同一输入分布、同一编译选项做 A/B。
- 保留 warmup，统计稳定区间。
- 同时检查性能、正确性和精度。
- 只把可复现的收益写入经验库。

相关页面：

- [性能指标解释](../../references/performance-metric-interpretation.md)
- [Kernel 性能优化技巧](kernel-optimization.md)
- [优化踩坑库](../../references/optimization-pitfalls.md)
