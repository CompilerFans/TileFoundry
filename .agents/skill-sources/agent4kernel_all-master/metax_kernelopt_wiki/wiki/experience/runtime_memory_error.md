# 运行时内存错误技能

## 使用时机

Kernel 编译通过，但运行时崩溃、非法访问或报告内存相关错误时使用。

## 典型表现

- 非法内存访问。
- misaligned address。
- 启动失败但错误信息不明确。
- MACA error 出现在 kernel launch 之后。
- crash 只出现在特定 shape 或 dtype。

## 常见原因

- out-of-bounds load/store。
- vectorized access 未满足 alignment。
- 对输出 tensor 的 shape 或 stride 假设错误。
- wrapper 传入了 non-contiguous tensor，但 kernel 假设 contiguous。
- grid/block 配置覆盖超出有效 elements 且缺少 guard。

## 修复策略

1. 为所有 global loads/stores 添加 bounds checks。
2. 检查输入/输出 tensor 的 size 和 stride。
3. 如果 kernel 要求 contiguous，在 wrapper 中强制 `.contiguous()` 或拒绝不支持布局。
4. 禁用 vectorized path，直到 alignment 与 tail handling 被证明正确。
5. 用最小 failing shape 复现。

## 验证

- 运行 failing shape 以及边界邻近 shapes。
- 在每次 kernel launch 后同步以定位错误。
- 检查 correctness，不只检查“不崩溃”。

## 风险

只修崩溃可能仍会留下静默错误结果。修复后必须运行正确性测试。
