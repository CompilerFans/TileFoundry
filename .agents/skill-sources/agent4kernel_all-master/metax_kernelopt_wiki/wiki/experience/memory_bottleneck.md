# 内存瓶颈技能

## 使用时机

正确性已经通过，但 kernel 明显偏慢，并且瓶颈很可能来自全局内存访问时使用。

## 典型表现

- 简单 elementwise 或 bandwidth-heavy operator 很慢。
- 重复 global loads。
- 相邻 threads 访问不相邻地址。
- 数据 contiguous 且 aligned，但缺少 vectorized load/store。

## 常见原因

- 全局内存访问没有合并。
- 重复读取同一个 tensor。
- 产生了不必要的中间结果写回全局内存。
- 线程到数据的映射不合理。
- 简单 elementwise chains 缺少 fusion。

## 反例

```cpp
int idx = threadIdx.x * stride + blockIdx.x;
```

这会让相邻 threads 映射到相距很远的地址。

## 推荐做法

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

当 tensors contiguous 时，相邻 threads 访问相邻 elements。

## 修复策略

1. 尽可能让 `threadIdx.x` 对应 contiguous elements。
2. 避免重复 global reads。
3. 只有 alignment 和 tail handling 正确时才使用 vectorized loads。
4. 在不损害正确性或可读性的前提下融合简单操作。

## 验证

- 使用与基线相同的性能用例。
- 同时检查 small 和 large tensors。
- 确认没有正确性回归。

## 风险

Vectorization 和 fusion 可能引入边界与 alignment bugs。
