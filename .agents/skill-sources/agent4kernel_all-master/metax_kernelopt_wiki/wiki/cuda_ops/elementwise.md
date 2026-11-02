# Elementwise 算子技能

## 使用时机

当每个输出 element 都能由一个或多个输入 elements 独立计算时，使用此技能。

示例：

```text
Y = X + bias
Y = sigmoid(X)
Y = A * B + C
Y = relu(X)
Y = scale * X + shift
```

## 默认策略

- 对总 element 数使用 1D grid-stride loop。
- 将相邻 threads 映射到相邻 memory locations。
- 只有 wrapper 强制 contiguous inputs 时，才假设 tensors contiguous。
- 当 tensor size 可能超过 `2^31 - 1` 时，用 `int64_t` 或 `size_t` 表示 total elements。
- 第一版保持简单且正确。

## 必测项

- total elements = 1
- 小的奇数 sizes
- 大 sizes
- 非 block size 整数倍
- fp32
- 支持时测试 fp16
- 只有算子规格要求 broadcasting 时才测试 broadcasting cases

## 常见正确性失败

- 从 linear index 到 tensor dimensions 的 flattening 不正确。
- tail elements 缺少 bounds check。
- 需要 broadcasting 时假设 strides 完全相同。
- 写入了错误 output index。
- index calculation 中发生 integer overflow。

## 常见性能问题

- 内存访问未合并（non-coalesced）。
- 每次 launch 处理 elements 太少。
- 关键循环内存在不必要的分支。
- 大规模连续 tensor 没有使用向量化读写。
- 简单链式 elementwise 操作被拆成过多独立 kernel。

## 优化方向

- MACA/C500 目标上，可从 `hardware/c500.md` 中选择 512 threads/block、`float4`/`half2` 向量化、`__ldg()` 和 104-SM grid 覆盖作为候选方向；每次只评估一个方向。

- 使用 grid-stride loop 保证覆盖。
- 对大规模连续 elementwise，若按全量元素直接发射会产生数万级 blocks，优先实测 C500 SM 倍数的 capped grid-stride 配置（例如从 `104*32`、`104*64` 等候选中选择），避免 block 调度开销；不要假设 cap 越大越好。
- layout 允许时使用连续的线性访问。
- 融合简单 elementwise operations。
- 当 data alignment 和 shape 允许时考虑 vectorized loads/stores。
- 尽量避免复杂 control flow。

## 最小 Kernel 模板

```cpp
__global__ void elementwise_kernel(const float* __restrict__ x,
                                   float* __restrict__ y,
                                   int64_t n) {
    for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < n;
         idx += (int64_t)blockDim.x * gridDim.x) {
        y[idx] = /* expression using x[idx] */;
    }
}
```

## 相关 wiki

| 触发条件 | 读取资料 | 用途 |
|---|---|---|
| 优化激活类 elementwise 算子 | `../../../../../metax_kernelopt_wiki/wiki/operators/operator-activations.md` | 补充 ReLU、Sigmoid、GELU 等 unary activation 的语义、边界和常见融合方向 |
| 存在广播、复合表达式或多输入索引 | `../../../../../metax_kernelopt_wiki/wiki/operators/operator-arithmetic.md` | 补充二元/多元算术、fused arithmetic、bitwise 和 einsum 类 elementwise 规则 |
| 需要对齐 PyTorch elementwise 行为 | `../../../../../metax_kernelopt_wiki/wiki/torch/torch-cudaloops.md` | 补充 Torch CUDA Loops 风格的元素级索引、连续/非连续布局处理和通用 kernel 组织方式 |
