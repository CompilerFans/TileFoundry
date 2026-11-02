# 环境搭建 & 第一个 Kernel

<!-- tl;dr: MXMACA environment setup, `cucc` compiler, vector_add from CPU→GPU, memory management (cudaMalloc/Memcpy/Free), GPU timing with cudaEvent, warmup necessity, error handling macro, SIMT execution model (Warp=64) -->

本章介绍 MXMACA 异构编程的基本概念，以向量加法为例。

## 环境配置

### 编译器路径

```bash
export CUCC_PATH=/opt/maca/tools/cu-bridge
export CUDA_PATH=/opt/maca/tools/cu-bridge
export PATH=$PATH:${CUCC_PATH}/tools:${CUCC_PATH}/bin
```

编译命令：`cucc your_code.cu -o your_binary`

### 权限问题

如遇 `MxcInit: mxkwOpenMXCD() return fail!` 错误，将当前用户加入 video 组：
```bash
sudo usermod -a -G video <username>
```
重新登录后生效。

## 基本概念

| 概念 | 说明 |
|------|------|
| **Host** | CPU 端，运行控制代码 |
| **Device** | GPU 端，运行并行计算 |
| **Kernel** | 在 GPU 上执行的函数，用 `__global__` 修饰 |
| **Thread** | 执行计算的最小单元 |
| **Block** | 线程的集合，Block 内线程可共享内存和同步 |
| **Grid** | Block 的集合，构成整个执行单元 |

## 从 CPU 到 GPU

### CPU 基线

```cpp
void vector_add(int array_size, float *x, float *y, float *z) {
    for (int i = 0; i < array_size; i++)
        z[i] = x[i] + y[i];
}
```

### GPU 并行化

每个线程计算一个元素。线程索引计算：

```cpp
__global__ void vector_add(int array_size, float *x, float *y, float *z) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < array_size; i += stride)
        z[i] = x[i] + y[i];
}
```

### Kernel 启动

```cpp
int block_dim = 256;
int grid_dim = 32;
vector_add<<<grid_dim, block_dim>>>(array_size, x_gpu, y_gpu, z_gpu);
```

`<<<grid, block>>>` 指定线程组织。上例使用 256×32=8192 个线程。

## 内存管理

### 两种内存分配

| 函数 | 位置 | 访问者 | 特点 |
|------|------|--------|------|
| `cudaMallocHost` | CPU (统一内存) | CPU + GPU | 自动迁移，性能较低 |
| `cudaMalloc` | GPU 显存 | GPU | 手动管理，性能更高 |

### 典型流程

```cpp
// 1. CPU 端分配
float *x = (float*)malloc(size);

// 2. GPU 端分配
float *x_gpu;
cudaMalloc(&x_gpu, size);

// 3. 数据拷贝到 GPU
cudaMemcpy(x_gpu, x, size, cudaMemcpyHostToDevice);

// 4. 启动 Kernel
vector_add<<<grid, block>>>(n, x_gpu, y_gpu, z_gpu);

// 5. 结果拷回 CPU
cudaMemcpy(z, z_gpu, size, cudaMemcpyDeviceToHost);

// 6. 释放
cudaFree(x_gpu); free(x);
```

## 计时

### GPU 精确计时 (推荐)

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start);
vector_add<<<grid, block>>>(...);
cudaEventRecord(stop);

cudaEventSynchronize(stop);
float ms;
cudaEventElapsedTime(&ms, start, stop);
```

### 热身 (Warmup)

首次执行 Kernel 存在重编译和指令传输开销。计时前应热身：

```cpp
vector_add<<<1, 1>>>(1, x, y, z);  // 热身
cudaEventRecord(start);
vector_add<<<grid, block>>>(...);   // 正式计时
cudaEventRecord(stop);
```

## 错误处理

```cpp
#define checkGPUErrors(val) __check((val), #val, __FILE__, __LINE__)

void __check(cudaError_t result, const char *func, const char *file, int line) {
    if (result) {
        fprintf(stderr, "CUDA error at %s:%d code=%d(%s) \"%s\"\n",
                file, line, (unsigned)result, cudaGetErrorName(result), func);
        exit(EXIT_FAILURE);
    }
}
```

Kernel 异步执行，检查错误需要在同步后：

```cpp
kernel<<<grid, block>>>(...);
cudaDeviceSynchronize();
checkGPUErrors(cudaGetLastError());
```

## SIMT 执行模型

- **Warp**: C500 上一个 Warp 为 64 个线程，是调度的最小单元
- **SIMT**: Warp 内所有线程执行相同指令，操作不同数据
- **零开销调度**: AP 在 Warp 间切换无需保存/恢复寄存器状态，相比 CPU 上下文切换效率极高

## 相关页面

- [C500 芯片架构](../hardware/c500-arch-overview.md)
- [Kernel 优化技巧](../cuda_ops/kernel-optimization.md)
