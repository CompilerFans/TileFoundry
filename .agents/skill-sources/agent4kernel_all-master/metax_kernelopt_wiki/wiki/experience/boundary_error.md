# 边界错误技能

## 使用时机

正确性只在边缘 shape、非 2 的幂尺寸、tail elements 或很小维度上失败时使用。

## 典型表现

- `N=1024` 通过但 `N=1025` 失败。
- mismatch 出现在最后几个 elements 附近。
- `N=1`、`B=1` 或奇数尺寸 shape 失败。

## 常见原因

- 假设 block size 等于问题规模。
- 假设 reduction 维度是 2 的幂。
- vectorized loads 缺少 guard。
- 未参与归约的 lane 使用了未初始化值。

## 反例

```cpp
float v = x[row * N + col]; // col may be >= N
```

## 推荐做法

```cpp
float v = (col < N) ? x[row * N + col] : neutral;
```

sum 使用 `0` 作为 neutral，max 使用 `-inf` 作为 neutral。

## 验证

始终测试：

```text
N = 1, 31, 32, 33, 1023, 1024, 1025
```

## 风险

边界 guard 会引入 branch。只有正确性稳定后再优化。
