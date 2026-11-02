# 精度防护

<!-- tl;dr: Correctness and precision guardrail for kernel optimization: shape coverage, special values, dtype tolerances, NaN prevention, and A/B validation. -->

性能优化必须和正确性、精度验证绑定。向量化、重排、异步搬运、低精度转换和 shared memory tiling 都可能改变边界行为。

## 基本原则

- correctness first，再看性能。
- 每个优化步骤保留 A/B 对照。
- shape、输入分布、dtype、编译选项必须可复现。
- 不同 dtype 使用不同 tolerance，不共用一套误差阈值。
- 性能提升不能以 silent wrong result 为代价。

---

## Shape 覆盖

| 类型 | 示例 | 目的 |
|------|------|------|
| 对齐 shape | tile/vector width 的整数倍 | 验证主路径 |
| 非对齐 shape | K/N/C 不是 tile 或 vector width 倍数 | 验证尾块 |
| 边界 shape | 1×N、N×1、小 batch | 验证索引和 guard |
| 大 shape | 接近真实业务规模 | 验证性能和溢出风险 |
| 奇异 stride/layout | 非连续、转置、padding | 验证地址计算 |

---

## 输入分布

- 全 0。
- 正负混合。
- 极大值 / 极小值。
- 重复值，用于检查 tie-break。
- NaN / Inf，按算子语义决定传播或过滤。
- 随机输入，固定 seed。

---

## 常见 NaN / 错误来源

| 现象 | 常见原因 | 检查方式 |
|------|----------|----------|
| 非对齐 shape 错 | 尾块 predicator 或边界判断错误 | 专门跑尾块 shape |
| 部分输出随机 | 越界读或 shared memory 未初始化 | 初始化输出、加边界输入 |
| C500 wave 内半数线程异常 | shuffle mask 未覆盖 64 线程 | 检查 mask 宽度 |
| 向量化后元素错位 | 字节数和元素数理解错误 | 对比 scalar 版本 |
| 低精度误差突增 | 转换/舍入路径变化 | 按 dtype 设置 tolerance |
| reduction 不稳定 | 初值、顺序、NaN 传播规则变化 | 固定输入并对比参考实现 |

---

## Dtype 误差策略

- FP32：优先使用较严格的 absolute / relative tolerance。
- FP16 / BF16：允许更大舍入误差，重点检查溢出、下溢和 NaN。
- INT8 / INT4：检查 scale、zero point、饱和和打包顺序。
- FP8 / BF8：必须明确格式、舍入、饱和和特殊值语义。

---

## 优化前后检查

1. 跑 scalar 或已知正确版本作为 reference。
2. 跑主路径 shape。
3. 跑非对齐与边界 shape。
4. 跑特殊值输入。
5. 比较输出误差分布，而不只看最大误差。
6. 性能数据只在 correctness 通过后记录。

相关页面：

- [Global→Shared 异步搬运经验](../experience/memcpy-async-experience.md)
- [优化踩坑库](../../references/optimization-pitfalls.md)

