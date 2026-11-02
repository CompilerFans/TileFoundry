# 编译错误技能

## 使用时机

MACA extension、C++ binding 或 kernel source 编译失败时使用。

## 典型表现

- `nvcc` error。
- 缺少 symbol 或 function signature 错误。
- 无效 template instantiation。
- dtype dispatch 失败。
- 缺少 include 或 namespace。

## 常见原因

- MACA kernel 的函数签名与 Python binding 不匹配。
- `AT_DISPATCH_*` macro 使用不正确。
- 在 device code 中使用 host-only functions。
- 缺少 `#include <maca_fp16.h>` 或 PyTorch 扩展头文件。
- `torch::Tensor` 与 raw pointers 类型不匹配。

## 修复策略

1. 先修编译错误，再改算法逻辑。
2. 从 Python wrapper 到 C++ 再到 MACA kernel 检查 function signatures。
3. 检查 dtype dispatch 和 pointer casts。
4. 必要时将 kernel 缩减为最小可编译版本。

## 验证

- Extension 可以从干净进程编译。
- 导出的 Python function 可以在最小 tensor 上调用。

## 风险

不要通过删除 dtype support 或默默改变算子语义来修编译错误。
