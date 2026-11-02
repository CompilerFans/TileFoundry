# Arithmetic / Fused Arithmetic / Bitwise / Einsum 优化

<!-- tl;dr: 45 kernels (Arithmetic 29 + FusedArithmetic 9 + Bitwise 6 + Einsum 1) — float4 vectorization, scale pre-computation on Host (s = in_scale/out_scale eliminates kernel division), one_scalar mode uses cudaMemcpy to fetch scalar as kernel param, first_shorter splits into 2 kernels eliminating branches (~2-4× speedup), uint64 for int8 bitwise ops, Host-side checklist for DivModFast init and mode selection -->

从 45 个优化 Kernel 中提炼的算术运算优化经验。

---

## Arithmetic（逐元素算术）— 29 Kernels

### 功能

Add / Sub / Mul / Div 等逐元素算术运算，支持 broadcast 和多种数据模式。

**优化技术**: float4 向量化、循环展开、Host 端 Scale 预计算、DivModFast、标量预加载

### 优化前（Naive — no_broadcast 量化模式）

```cpp
__global__ void arithmetic_naive(const T* in0, const T* in1, T* out,
    float in_scale0, float in_scale1, float out_scale, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    // 问题1: 每线程 1 元素
    // 问题2: 量化计算中有多次 float 除法
    float v0 = (in0[idx] - zp0) * in_scale0;
    float v1 = (in1[idx] - zp1) * in_scale1;
    float res = round((v0 + v1) / out_scale); // 浮点除法!
    out[idx] = clamp(res);
}
```

### 优化后

```cpp
// Host 端预计算缩放因子:
// s0 = in_scale0 / out_scale, s1 = in_scale1 / out_scale
// 传入 Kernel, 消除 Kernel 内除法

__global__ void ppl_cukernel_arithmetic_one_broadcast_float4_opt(
    const uint64_t num_elems,
    const int outer_stride,
    const int inner_dim,
    const bool first_shorter,
    const T *input0, const T* input1, T *output)
{
    uint64_t index = (blockIdx.x * blockDim.x + threadIdx.x) * N;
    if (index >= num_elems) return;
    int inner_idx = index % inner_dim;
    int outer_idx = index / outer_stride;
    uint64_t calc_index = outer_idx * inner_dim + inner_idx;

    // float4 向量化: 一次加载 4 元素
    float4 val0 = *(float4*)(input0 + index);
    float4 val1 = *(float4*)(input1 + calc_index);
    float4 dst;
    T* ptr_val0 = (T*)&val0;
    T* ptr_val1 = (T*)&val1;
    T* ptr_dst  = (T*)&dst;

    #pragma unroll N
    for (int i = 0; i < N; i++) {
        ptr_dst[i] = ppl_arithmetic_scalar<op_type, T>(ptr_val0[i], ptr_val1[i]);
    }
    *(float4*)(output + index) = dst;  // 一次写回 4 元素
}
```

### 使用条件

| 模式 | 优化方式 | 效果 |
|------|----------|------|
| `no_broadcast` | float4 向量化 + `#pragma unroll N` | 每线程 4+ 元素 |
| `one_broadcast` | float4 + 广播维度索引简化 | 减少冗余访存 |
| `one_scalar` | Host 端 `cudaMemcpy` 取 `input[0]` 作 Kernel 参数 | 寄存器替代全局内存读 |
| `first_shorter` | 拆分为两个 Kernel 分别处理 | 分支消除, ~2-4× 提升 |
| Scale 常量 | Host 端 `s = in_scale / out_scale` 传入 Kernel | 消除除法指令 |

**效果**: 2~4× 提升，与 A100 持平或更优。

---

## Fused Arithmetic（融合算术）— 9 Kernels

### 功能

融合乘加 (Multiply-Add) 等复合操作，将两步算术合并为一次 Kernel 调用。

**优化技术**: DivModFast、Shared Memory、uint64 向量化

### 使用条件

| 变体 | 条件 |
|------|------|
| `fused_arithmetic_4x1_aba_nhwc_nopadding` | NHWC 格式, 4×1 模式, 无 padding |
| `fused_arithmetic_4x1_aba_nhwcp` | NHWC 格式, 带 channel padding |

---

## Bitwise（按位运算）— 6 Kernels

### 功能

按位与 (`and`)、或 (`or`)、非 (`not`)、异或 (`xor`)、左移、右移。

**优化技术**: uint64 向量化 (每线程 8×int8)

```cpp
__global__ void ppl_cukernel_and(
    const T* input0, const T* input1,
    T* output, uint64_t num_elems);

__global__ void ppl_cukernel_not(
    const T* input, T* output, uint64_t num_elems);
```

### 使用条件

- 输入/输出类型必须相同
- 移位操作需要 `shift_bits` 参数

---

## Einsum — 1 Kernel

### 功能

三维索引 → 二维索引的元素选择映射 (爱因斯坦求和约定)。

**优化技术**: uint64 向量化

```cpp
__global__ void ppl_cukernel_einsum_ii_i(
    const T* input, T* output,
    uint64_t i, uint64_t j, uint64_t k);
```

---

## Host 端优化 Checklist

1. **Scale 预计算**: `s = in_scale / out_scale` 在 Host 端计算，作为 Kernel 参数
2. **标量预加载**: one_scalar 模式下 Host 端 `cudaMemcpy` 取出 `input[0]`
3. **模式选择**: 在 Host 端判断 broadcast/first_shorter/one_scalar 模式
4. **DivModFast 初始化**: Host 端初始化 `DivModFast(divisor)`

---

## 相关页面

- [激活函数优化](operator-activations.md)
- [Reduce 优化](operator-reduce.md)
- [Kernel 优化技巧](kernel-optimization.md)
