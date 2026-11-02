# Global→Shared 异步搬运经验

<!-- tl;dr: C500 Global-to-Shared/BSM transfer guidance: use wide predicated loads when layout is compatible, validate wait/barrier placement, and verify both performance and correctness. -->

本文总结 Global Memory 到 Workgroup Shared Memory 的搬运经验。重点是何时值得引入 BSM/shared staging，以及如何避免 layout、同步和边界错误。

## 适用场景

- 数据会在 block 内被重复使用。
- Global load 后进入 tile 化计算路径。
- 访存路径是主要瓶颈，且 shared memory footprint 不会显著压低 occupancy。
- 输入地址连续或可以按较宽粒度合并读取。

不适合的场景：

- 每个元素只用一次，shared memory 往返反而增加指令。
- shape 很小，barrier 和搬运调度开销占主导。
- layout 不连续，搬运后还需要大量重排。

---

## C500 推荐路径

优先使用 Global→BSM/Shared 的宽位搬运 builtin，接口速查见 [MACA Builtin 函数参考](../../references/maca-builtins.md#b-global--shared-高效搬运第二优先级)。

建议顺序：

1. 128-bit 搬运优先，用 predicator 处理边界。
2. 对齐或尾块不满足时降级到 64/32/16-bit。
3. 搬运完成后用匹配的 wait / barrier 保证可见性。
4. 先跑通单缓冲，再考虑 double buffering。
5. 先验证正确性，再比较性能。

---

## Layout 约束

- Global 地址应连续或自然对齐，避免宽位 load 被拆成多条窄指令。
- Shared layout 应与搬运粒度兼容。
- padding / swizzle 可能改变 shared layout，必须确认不会破坏搬运假设。
- 需要时可以分离“搬运布局”和“计算布局”，但要显式验证额外重排成本。

---

## 同步与等待

常见错误：

- wait 点太早，异步搬运没有覆盖计算。
- wait 点太晚，读取未完成数据。
- 每个微小操作后都 barrier，导致过同步。
- barrier 范围过大，阻塞本可并行的 wave。

建议：

- 将 wait/barrier 放在数据第一次被读取前的最近必要位置。
- 用汇编或计数器确认搬运和计算是否重叠。
- 对每次移动 wait/barrier 的修改做 correctness A/B。

---

## 验证清单

- 对齐 shape 与非对齐 shape 都正确。
- K/N/C 尾块正确。
- shared memory 未读未初始化数据。
- 搬运指令宽度符合预期。
- barrier 数量没有明显增加。
- Achieved Bandwidth、stall、总耗时均有改善或至少不回退。

相关页面：

- [性能指标解释](../../references/performance-metric-interpretation.md)
- [精度防护](../guide/precision-guard.md)
- [优化踩坑库](../../references/optimization-pitfalls.md)

