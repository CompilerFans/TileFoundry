# Torch 索引与 Scatter/Gather 优化

<!-- tl;dr: 25 Torch Index/Scatter/Gather kernels — IndexKernelMaca (12): index tensor lookup + multi-input broadcast fused with element-wise op, indexing_opt (7): scatter-add gradient accumulation with LargeIndex detection, ScatterGatherKernel (4): dim2 scatter using aligned_vector + multi-dim offset table (int64_t offsets[NARGS]), Indexing Backward (2), all use aligned_vector<T,VEC> + compile-time stride unrolling + grid y-dimension for row parallelism -->

从 25 个优化 Kernel 中提炼的 Torch 索引操作优化经验。

---

## IndexKernelMaca — 12 Kernels

### 功能

通过索引张量从输入选取元素，支持多索引和多输入。

**优化技术**: 循环展开

### 变体

| 变体 | 输入数 | 索引数 | 说明 |
|------|--------|--------|------|
| `index_elementwise_kernel_1_2_broadcast` | 1 | 2 | 1 输入 + 2 索引 (broadcast) |
| `index_elementwise_kernel_2_1` | 2 | 1 | 2 输入 + 1 索引 |
| `index_elementwise_kernel_2_2` | 2 | 2 | 2 输入 + 2 索引 |

### 优化后

```cpp
__global__ void index_elementwise_kernel_2_1(
    int n,
    char* out_ptr, char* in_ptr,
    int64_t s0, int64_t s1, int64_t st0, int64_t st1,
    char* index_ptr0, char* index_ptr1,
    index_t size0,
    stride_t stride00, stride_t stride01, stride_t stride02,
    func_t f)
{
    int tid = threadIdx.x;
    int nv = nt * vt;  // 线程粗化
    int64_t idx = nv * blockIdx.x + tid;
    constexpr int num_indices = 2;

    #pragma unroll
    for (int i = 0; i < vt; i++) {
        if (idx < n) {
            int64_t offsets[3];
            auto linear_idx = idx;
            constexpr int NARGS = 3;

            #pragma unroll
            for (int arg = 0; arg < NARGS; arg++) {
                offsets[arg] = 0;
            }

            // DivModFast 风格的除模运算
            auto divmod_div = linear_idx / size0;
            auto divmod_mod = linear_idx % size0;
            linear_idx = divmod_div;

            // 根据索引计算偏移量
            offsets[0] += divmod_mod * stride00;
            offsets[1] += divmod_mod * stride01;
            // ...
        }
        idx += nt;
    }
}
```

---

## indexing_opt — 7 Kernels

### 功能

索引反向传播 (scatter-add 梯度累加) 和索引选择。

### 变体

| 变体 | 功能 | 条件 |
|------|------|------|
| `indexFuncLargeIndexAdd_2_2_true` | scatter-add 梯度累加 | 大索引, 2 输入 + 2 索引 |
| `indexFuncLargeIndex_3_3_true_half` | 索引选择 | 3 输入 + 3 索引, Half 精度 |

### 使用条件

- `LargeIndex`: 索引值范围大, 需要特殊处理
- `true/false`: 是否使用 shared memory 加速
- `half`: FP16 数据

---

## ScatterGatherKernel — 4 Kernels

### 功能

Scatter 元素分散操作: 根据索引将源数据写入目标指定位置。

**优化技术**: Shared Memory + 循环展开

### 优化后 (dim2 scatter)

```cpp
__global__ void _scatter_elementwise_kernel_dim2_opt(
    int64_t numel, int64_t index_size, int64_t index_stride,
    char* self_ptr, char* src_ptr, char* index_ptr,
    index_t size0, index_t size1,
    stride_t stride00, stride_t stride01, stride_t stride02,
    stride_t stride10, stride_t stride11, stride_t stride12,
    func_t f)
{
    int64_t offsets[3];
    constexpr int NARGS = 3;

    using LoadT = at::native::memory::aligned_vector<scalar_t, v_x>;
    scalar_t ld_val[v_x];
    LoadT* p_ld_val = reinterpret_cast<LoadT*>(&ld_val);

    int tid = threadIdx.x;
    size_t row_offset = blockIdx.y;

    // 根据索引计算 scatter 位置
    offsets[2] = (blockIdx.x * blockDim.x + tid) * stride02
               + row_offset * stride12;
    int64_t idx_dim = *(int64_t*)(index_ptr + offsets[2]);

    // 向量化加载源数据
    offsets[1] = (blockIdx.x * blockDim.x + tid) * v_x * stride01
               + row_offset * stride11;
    *p_ld_val = *reinterpret_cast<LoadT*>(src_ptr + offsets[1]);

    // 写入目标位置
    for (int v = 0; v < v_x; ++v) {
        offsets[0] = (blockIdx.x * blockDim.x + tid) * v_x * stride00
                   + v * stride00 + row_offset * stride10;
        if (idx_dim >= 0)
            offsets[0] += idx_dim * stride01;
        *(self_ptr + offsets[0]) = ld_val[v];
    }
}
```

### 变体

| 变体 | 说明 |
|------|------|
| `scatter_elementwise_kernel_dim2_opt` | dim2 scatter + 函数应用 |
| `scatter_elementwise_kernel_dim2_opt_assign` | dim2 scatter, 直接赋值 (无函数) |

---

## Indexing Backward — 2 Kernels

### 功能

索引操作反向传播 (backward)。

---

## 核心优化模式

1. **多维 stride 预计算**: offset 通过 stride 乘积在编译期展开
2. **对齐向量化**: `aligned_vector<T, v_x>` 批量加载/存储
3. **索引维度分离**: grid 的 y 维度处理 row, x 维度并行处理元素
4. **偏移量表**: 使用 `int64_t offsets[NARGS]` 统一管理多维坐标

---

## 相关页面

- [Gather 优化](../cuda_ops/operator-gather.md) — PPL Gather/Scatter 对应
- [Torch CUDA Loops](torch-cudaloops.md)
- [Torch 其他算子](torch-other.md)
