# SGEMM 性能建模与优化

<!-- tl;dr: SGEMM optimization from naive to cuBLAS-level: memory coalescing → Block tiling (Shared Memory) → hierarchical tiling → thread-level tiling (TM×TN), compute-to-memory ratio evolution (0.25→BM×BN/2(BM+BN)→TM×TN/2(TM+TN)), hierarchical Roofline (DRAM vs SM bandwidth ceilings), Bank Conflict solutions (padding + swizzle), inner product vs outer product -->

单精度通用矩阵乘法（SGEMM, $C = A \times B$）是 GPU 最核心的应用场景。本章循序渐进地展示从朴素实现到 cuBLAS 级别性能的完整优化链路。

## 问题描述

- **输入**: 矩阵 A (M×K), 矩阵 B (K×N)
- **输出**: 矩阵 C (M×N)，$C_{ij} = \sum_k A_{ik} B_{kj}$
- **计算量**: 2×M×N×K FLOP
- **访存量**: 4×(M×K + K×N + M×N) Byte
- **计算访存比** (朴素): 0.25 FLOP/Byte

## BLAS 接口

```cpp
void sgemm(char transa, char transb, int m, int n, int k,
           float alpha, float *A, int lda,
           float *B, int ldb,
           float beta,  float *C, int ldc);
```

计算：$C = \alpha \times op(A) \times op(B) + \beta \times C$

**S** = Single precision (float32), **GE** = General matrix, **MM** = Matrix-Matrix multiply

## 内存布局

| 布局 | 默认语言 | 访问公式 | BLAS 记号 |
|------|----------|----------|-----------|
| 行主序 (Row-Major) | C/NumPy/PyTorch | `C[i][j] = i*N + j` | T (Transposed) |
| 列主序 (Column-Major) | Fortran/BLAS | `C[i][j] = j*M + i` | N (Not Transposed) |

> 关键技巧：用列主序方式读取行主序存储的矩阵 = 读取了原矩阵的转置！

## 渐进式优化

```
[Native 三重循环] → [内存聚合] → [Block 分块] → [层次化分块] → [Bank Conflict 优化]
```

### 阶段 1: GPU 朴素实现

```cpp
__global__ void sgemm_naive(int M, int N, int K, float *A, float *B, float *C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k)
            sum += A[row * K + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}
```

**问题**: 内存访问不连续、数据无复用、每个线程独立从 Global Memory 加载。

### 阶段 2: 内存聚合 (Memory Coalescing)

重新设计线程映射，使 Warp 内相邻线程访问连续内存地址：

```cpp
int row = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCK);
int col = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCK);
```

**原理**: Warp 内 32 个线程各加载 4B float = 128B，完美合并为一次内存 Transaction。

### 阶段 3: Block 级分块 (Tiling)

将 A 和 B 的 BM×BK 和 BK×BN 子块加载到 Shared Memory：

```cpp
__shared__ float s_a[BM][BK];
__shared__ float s_b[BK][BN];
for (size_t k1 = 0; k1 < K; k1 += BK) {
    s_a[tx][ty] = A[load_addr_a];
    s_b[tx][ty] = B[load_addr_b];
    __syncthreads();
    for (size_t k2 = 0; k2 < BK; k2++)
        sum += s_a[tx][k2] * s_b[k2][ty];
    __syncthreads();
}
```

**效果**: 计算访存比提高到 $\frac{BM \times BN}{2(BM + BN)}$ FLOP/Byte。当 BM=BN 时达到最大。

### 阶段 4: 层次化分块 & 线程级分块

Block 级分块后，Shared Memory 带宽成为新瓶颈。引入**线程级分块 (TM×TN)**：

```cpp
float r_c[TM][TN] = {0.0};
for (int m = 0; m < TM; m++)
    for (int n = 0; n < TN; n++)
        for (int k = 0; k < BK; k++)
            r_c[m][n] += s_a[comp_m][k] * s_b[k][comp_n];
```

**效果**: 计算访存比达到 $\frac{TM \times TN}{2(TM + TN)}=2$ FLOP/Byte，超过 1 FLOP/Byte 的 Shared Memory 算力带宽比，共享内存不再成为瓶颈。

## 层次化屋檐模型

![层次化屋檐模型](figure/ch4/hierarchical_roofline.png)

两条关键斜线：
- **DRAM 带宽** (~1800 GB/s): 靠 Block 级分块突破
- **Shared Memory 带宽** (~14976 GB/s): 靠线程级分块突破

## 内积 vs 外积

- **内积**: A 行向量 × B 列向量，直接但数据复用少
- **外积**: A 列向量 × B 行向量，理论上更优

实际测试中性能差异不大，因为现代编译器（nvcc/cucc）会自动展开小循环并重排指令，实现类似的数据复用。

## Bank Conflict 解决方案

### Padding

```cpp
__shared__ float s_a[BM][BK + 1];  // 加一列 padding
```

### Swizzle

```cpp
bTile[threadIdx.x][threadIdx.y ^ threadIdx.x]  // 异或打散访问
```

类似图书馆将同一科目的书分散到不同书架，减少并行访问冲突。

## 矩阵维度的影响

- **方形矩阵** (M=N=K): 适合均衡分块
- **小矩阵** (如 1024): 启动开销占比大
- **细长矩阵** (如 M>>N): 需特殊处理负载均衡

> cuBLAS 等库包含数十种不同 Kernel，通过启发式规则动态选择最优实现。

## 相关页面

- [Kernel 编程入门: Reduction](../guide/kernel-reduction.md)
- [Kernel 优化技巧](../cuda_ops/kernel-optimization.md)
- [C500 芯片架构](../hardware/c500-arch-overview.md)
