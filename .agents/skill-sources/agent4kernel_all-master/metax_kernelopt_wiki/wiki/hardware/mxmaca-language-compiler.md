# MXMACA 语言与编译器

<!-- tl;dr: MXMACA language features (__global__/__device__/__host__ modifiers, __shared__/__constant__/__managed__ storage), compiler flow (mxcc frontend→IR→C500 ISA), PTX Rejuvenator (ptxrjvt for reverse translation), C500 Wave=64 Shared Memory (32 banks, 512×32 2-port RAM, read optimization for 8/16-bit, write serialization), Bank Conflict rules for different access widths -->

MXMACA 语言特性、编译器架构与开发工具链。

---

## MXMACA 语言特性

MXMACA 围绕 C500 体系结构特点提供了 C++ 语言扩展。

### 函数执行空间标识符

| 修饰符 | 运行位置 | 调用方 | 说明 |
|--------|----------|--------|------|
| `__global__` | Device | Host | Kernel 函数，Host 发起调用，Device 端并行运行 |
| `__device__` | Device | Device | 只能被 Device 侧函数 (Kernel 或其他 `__device__` 函数) 调用 |
| `__host__` | Host | Host | 默认修饰符，不能从 Device 侧调用 |
| `__host__ __device__` | Host + Device | 均可 | 同时编译到 Host 和 Device，可被两侧函数调用 |

**Kernel 启动语法**:
```cpp
func<<<grid_size, block_size, shared_mem_size, stream>>>(...)
```
四个执行参数依次为: Block 数量、Thread 数量、Shared Memory 动态大小、控制 Kernel 间并行状态的 Stream。

### 变量存储空间标识符

| 修饰符 | 存储位置 | 生命周期 | 可见性 |
|--------|----------|----------|--------|
| `__device__` | Global Memory | 应用程序 | Grid 内所有线程 |
| `__shared__` | Shared Memory (片上) | Block | Block 内所有线程 |
| `__constant__` | Constant Memory (缓存) | 应用程序 | Grid 内所有线程 |
| `__managed__` | Unified Memory | 应用程序 | Host + Device |
| (无修饰符) | Local Memory / 寄存器 | Thread | 单线程 |

### 内置变量

通过内建变量获取当前线程信息，控制每个线程各自的行为:

| 变量 | 类型 | 说明 |
|------|------|------|
| `gridDim` | dim3 | Grid 中 Block 的总数 (3D) |
| `blockIdx` | dim3 | 当前 Block 在 Grid 中的索引 |
| `blockDim` | dim3 | Block 中 Thread 的总数 (3D) |
| `threadIdx` | dim3 | 当前 Thread 在 Block 中的索引 |
| `warpSize` | int | Warp 大小 (C500 = 64) |

**线程唯一索引计算**:
```cpp
int tid = blockIdx.x * blockDim.x + threadIdx.x;
if (tid < N) {
    // 定制每个线程的行为
}
```

---

## MXMACA 编译器

### 编译流程

```bash
mxcc add_vectors.maca -o a.out
./a.out
```

编译器架构分前后端:
- **前端**: 解析 MXMACA 语言扩展，生成中间表示 (IR)
- **后端**: 将 IR 翻译为 C500 ISA 机器码

### CMake 工程

```cmake
# CMakeLists.txt 示例
project(add_vectors)
mx_add_executable(add_vectors add_vectors.cpp)
mx_add_library(cube cube.cpp)
```

```bash
cd build
cmake ..
make -j
```

---

## PTX Rejuvenator

PTX Rejuvenator (`ptxrjvt`) 将 PTX 中间代码翻译回高级语言 (Rejuvenator 意为 "返老还童")。

```bash
./ptxrjvt cube.maca cube_rjvt.maca
```

用于调试和分析编译后的代码，辅助性能调优。

---

## 异构计算模型

### 基本概念

| 概念 | 说明 |
|------|------|
| **Host** | CPU 及主存 (Host Memory) |
| **Device** | GPU 及显存 (Device Memory) |
| **异构计算** | 由不同类型指令集和体系结构的计算单元组成的系统的计算方式 |

### 执行层次

```
Grid → Blocks → Threads (组织为 Warps/Waves)
```

- GPU 将线程组织为 Block 的 Grid
- 每个 Block 映射到 AP 执行
- Block 内线程以 Warp (C500: 64 线程) 为单位调度

---

## C500 Wave=64 特性

### Shared Memory 组织

- 64KB memory per AP
- 每个 Bank: 512×32 two-port RAM (每时钟周期 1R/1W)
- 共 32 个 Bank
- 一个周期内可同时执行 32 个线程的读或写操作 (同一 Wave)

### Bank Conflict 与访问步长

访问模式 `shrd[baseIndex + s*threadIdx.x]` 的 Bank Conflict 条件:
- 当 `s*n` 是 32 的整数倍时，线程 `tid` 和 `tid+n` 访问相同 Bank
- 只有 Warp 大小 ≤ `32/d` 时才无 Conflict (`d` = gcd(32, s))
- **C500 Warp = 64 > 32**: 即使 `s` 为奇数也可能有 Conflict (与 CUDA Warp=32 不同)

### 8-bit / 16-bit 读优化

C500 对 8-bit 或 16-bit 访问做了读优化:
- 读取同一 Bank 相同地址的 32 bit → 一次性读取 32 bit → 分发到不同线程
- **写入会发生串行化** (不支持类似的写优化)

---

## 相关页面

- [C500 芯片架构](c500-arch-overview.md) — 硬件架构与存储子系统
- [Kernel 优化技巧](../cuda_ops/kernel-optimization.md) — 三大优化支柱
- [GEMM 优化技术](../gemm/gemm-optimization.md) — MMA 指令与 GEMM 优化
