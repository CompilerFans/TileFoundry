# 激活函数（Unary Activations）优化

<!-- tl;dr: 48 kernels, 14 activation functions — uint64 vectorization (8×int8 per load/store) is the universal pattern, Swish uses __builtin_expf + __builtin_mxc_rcpf (~50% improvement), ReLU zero_point bypass skips int8↔float conversion (~6x speedup), GELU uses float4 + erff, LeakyReLU uses float4 + FP16 version, _int82float division optimized with rcpf, all int8 activations follow: load uint64→unpack 8×int8→convert→activate→pack→store uint64 -->

从 48 个优化 Kernel 中提炼的一元激活函数优化经验，覆盖 14 种激活函数。

---

## 通用优化框架

所有 int8 量化激活函数采用统一优化模式：

```cpp
// 典型 int8 一元激活优化模式:
uint64_t in_val = ((uint64_t*)input)[index];  // 一次读 8 个 int8
uint64_t out_val = 0;
#pragma unroll 8
for (int i = 0; i < 8; i++) {
    int8_t in_int8 = (int8_t)(in_val & 0xFF);
    float in_f = _int82float(in_int8, inScale, 0.0);
    float out_f = activation_func(in_f);  // 具体激活函数
    int8_t out_int8 = _float2int8(out_f, outScale, 0.0);
    out_val |= (((uint64_t)(out_int8) & 0xFF) << (i * 8));
    in_val >>= 8;
}
((uint64_t*)output)[index] = out_val;  // 一次写 8 个 int8
```

**核心优化点**:
- `uint64_t` 一次加载/存储 8 个 int8 元素
- `_int82float` / `_float2int8` 量化转换融合在循环中
- `#pragma unroll 8` 完全展开消除循环开销
- float 版本使用 `float4` 向量化 (4×float = 16 bytes)

---

## Swish — 6 Kernels

### 功能

Swish 激活: `f(x) = x / (1 + exp(-x))`。

### 优化前

```cpp
__global__ void SwishKernel(uint64_t size, const T* input, T* output) {
    uint64_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;
    T value = input[index];
    T div_value = 1.0 + expf(-value); // expf 开销大
    output[index] = value / div_value; // 除法开销大
}
```

### 优化后

```cpp
__global__ void SwishQuant_int8_opt_16(
    const uint64_t num_elems,
    const int8_t* input, int8_t* output,
    float inScale, float outScale)
{
    uint64_t index = blockIdx.x * blockDim.x + threadIdx.x;
    index *= 16;  // 线程粗化: 每线程 16 个 int8
    if (index >= num_elems) return;
    const uint64_t *ip = (uint64_t*)(input + index);
    uint64_t in_val0 = ip[0], in_val1 = ip[1];  // 一次读 16 个 int8

    uint64_t out0 = 0;
    #pragma unroll 8
    for (int i = 0; i < 8; i++) {
        int8_t in_val_int8 = (int8_t)(in_val0 & 0xFF);
        float in_val_f = _int82float(in_val_int8, inScale, 0.0);
        // __builtin_expf 硬件加速, __builtin_mxc_rcpf 替代除法
        float out_val_f = __builtin_mxc_rcpf(__builtin_expf(-in_val_f) + 1.0) * in_val_f;
        int8_t out_val_int8 = _float2int8(out_val_f, outScale, 0.0);
        out0 |= (((uint64_t)(out_val_int8) & 0xFF) << (i * 8));
        in_val0 >>= 8;
    }
    // ... out1 同理
    uint64_t *op = (uint64_t*)(output + index);
    op[0] = out0; op[1] = out1;  // 一次写 16 个 int8
}
```

### 使用条件

| 变体 | 条件 | 说明 |
|------|------|------|
| `SwishQuant_int8_opt_16` | int8 量化推理, 大 batch | 每线程 16 元素, **最佳路径** |
| `SwishQuant_int8_opt_8` | int8 量化推理, 小 batch | 每线程 8 元素 |
| `SwishKernel` | 通用 float/half | 标量回退版本 |

**效果**: 性能提升约 50%，达到 A100 的 50%。

**精度说明**: `__builtin_expf` 和 `__builtin_mxc_rcpf` 误差 ~1e-8，int8 转换后误差消失。

---

## ReLU — 7 Kernels

### 功能

ReLU 激活: `f(x) = max(0, x)`。

**优化技术**: float4/uint64 向量化, 循环展开

### 量化实现与优化

原始 int8 ReLU 需要 `int8→float→ReLU→int8` 三阶段转换:

```cpp
// _int82float: (data_in - zeroPoint) * step
// _float2int8: data_in / step + zeroPoint (含 clamp -128~127)
```

### zero_point 特化优化

当 `zero_point` 为特定值（如 0）时，float 转换不影响 ReLU 的判断结果。可以针对 `i_step`, `o_step`, `i_zero_point`, `o_zero_point` 的特殊值做特化处理，直接跳过 float 转换:

```cpp
// 当 zero_point == 0 时:
// int8 < 0 → 输出 0 (符号位直接判断)
// int8 >= 0 → 保持原值 (只需 step 比例缩放)
```

**效果**: 消除 int8↔float 转换开销，ReLU 效率提升约 **6 倍**。

### uint64 向量化实现

```cpp
__global__ void ppl_cukernel_unary_relu_int8_opt(
    const uint64_t num_elems,
    const int8_t* input, int8_t* output,
    QuantKernelParamCuda qparam)
{
    uint64_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_elems / INT8_COMPAT) return;
    uint64_t in_val = ((uint64_t*)input)[index];
    uint64_t out_val = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        float in_val_f = _int82float((int8_t)(in_val & 0xff),
                                      qparam.i_step, qparam.i_zero_point);
        float out_val_f = ppl_scalar_unary<Unary_Relu, float>(in_val_f);
        int8_t oc = _float2int8(out_val_f, qparam.o_step, qparam.o_zero_point);
        out_val |= (((uint64_t(oc)) & 0xff) << (i * 8));
        in_val >>= 8;
    }
    ((uint64_t*)output)[index] = out_val;
}
```

### 使用条件

| 条件 | 说明 |
|------|------|
| `zero_point == 0` | 可绕过 float 转换，用符号位直接判断（更快） |
| `num_elems` 较大 | `num_elems / 8` 整除部分用 uint64 向量化 |

### _int82float 除法优化

`_int82float` 中的除法可替换为倒数乘 (`__builtin_mxc_rcpf`)，目前未发现精度问题。

```cpp
// 优化前: float tmp = (data_in - zeroPoint) * step; // step 已预计算
// 优化方向: 用 __builtin_mxc_rcpf 替代除法
```

---

## LeakyReLU — 3 Kernels

### 功能

LeakyReLU 激活: `f(x) = x > 0 ? x : alpha * x`。

**优化技术**: float4 向量化, FP16 专用版本

```cpp
__global__ void ppl_cukernel_unary_leakyrelu_opt(
    const uint64_t num_elems, const uint64_t disc,
    const int remainder, const float* input,
    float* output, float alpha)
{
    uint64_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index > disc) return;
    if (index < disc) {
        float4 in_val = *((float4*)input + index);
        float4 *out_val = (float4*)output + index;
        float4 reg;
        float *ptr_data = (float*)&in_val;
        float *ptr_reg = (float*)&reg;
        #pragma unroll
        for (int i = 0; i < 4; i++)
            ptr_reg[i] = ppl_scalar_leakyrelu(ptr_data[i], alpha);
        *out_val = reg;  // 一次写回 4 个 float
    } else {
        // 尾数处理（不足 float4 的部分）
    }
}
```

### 使用条件

| 条件 | 说明 |
|------|------|
| `num_elems` 较大 | `disc = num_elems / 4`, 整除部分用 float4 |
| `remainder = num_elems % 4` | 剩余元素逐元素处理 |
| FP16 数据 | 使用 `leakyrelu_opt_fp16` 专用版本 |

---

## GELU — 2 Kernels

### 功能

GELU 激活: `f(x) = x * 0.5 * (1 + erf(x / sqrt(2)))`。

```cpp
__global__ void ppl_cukernel_gelu_int8(
    const size_t count, const int8_t *input, int8_t *output,
    float in_scale, float out_scale,
    int block_dim_x, int gridDim_x)
{
    int block_size = block_dim_x << 4;  // 每线程 16 元素
    const int8_t* ptr_input = input + block_offset;
    int8_t* ptr_output = output + block_offset;
    float div_scale = 1.0 / out_scale;  // Host 端预计算
    if (blockIdx.x != gridDim_x - 1) {
        int thread_offset = threadIdx.x << 4;
        float4 reg_input = *(float4*)(ptr_input + thread_offset);
        int8_t* ptr_reg_input = (int8_t*)&reg_input;
        float4 reg_dst;
        int8_t* ptr_reg_dst = (int8_t*)&reg_dst;
        #pragma unroll 16
        for (int i = 0; i < 16; i++) {
            float val = ptr_reg_input[i] * in_scale;
            float out_val = val * 0.5f * (1.0f + erff(val * 0.707106781f));
            val = out_val * div_scale;
            int dst = round(val);
            dst = max(min(dst, 127), -128);
            ptr_reg_dst[i] = dst;
        }
        *(float4*)(ptr_output + thread_offset) = reg_dst;
    } else {
        // 最后一个 block 处理余数
        for (int i = threadIdx.x; i < block_size; i += block_dim_x) { ... }
    }
}
```

### 使用条件

| 变体 | 条件 |
|------|------|
| `gelu_int8` | int8 量化推理, float4 向量化 |
| `gelu_fp16_pack_x4` | FP16 半精度, half2 向量化 |

---

## QuickGELU — 4 Kernels

### 功能

QuickGELU 激活: `f(x) = x * sigmoid(1.702 * x)` (GELU 的快速近似)。

**优化技术**: uint64 向量化 (8×int8), int8 量化 + 通用类型

---

## 其他激活函数

以下激活函数均采用 **uint64 向量化 (8×int8) + int8↔float 转换 + 循环展开** 的通用优化模式。

| 算子 | Kernels | 公式 | 特殊说明 |
|------|---------|------|----------|
| `hardsigmoid` | 5 | `clamp(0, 1, x/6 + 0.5)` | float4/uint64 双版本 |
| `celu` | 2 | `max(0, x) + min(0, alpha*(exp(x/alpha)-1))` | int8 量化 + 通用 |
| `elu` | 2 | `x > 0 ? x : alpha*(exp(x)-1)` | int8 量化 + 通用 |
| `selu` | 2 | `scale * elu(x, alpha)` | int8 量化 + 通用 |
| `shrink` | 2 | `abs(x) < lambda ? 0 : x` | int8 量化 + 通用 |
| `thresholdedrelu` | 2 | `x > threshold ? x : 0` | int8 量化 + 通用 |
| `cast` | 1 | 类型转换 (T1→T2) | uint64 + 循环展开 |
| `isinf` | 1 | 判断无穷大 | uint64 向量化 |
| `isnan` | 1 | 判断 NaN | uint64 向量化 |
| `unary_zero` | 4 | 通用零操作 | float4/uint64 + DivModFast |

---

## 相关页面

- [Arithmetic 优化](operator-arithmetic.md)
- [Pooling 优化](operator-pooling.md)
- [GELU / QuickGELU 详情见 NN 算子](operator-other.md)
