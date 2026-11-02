# 词汇表

<!-- tl;dr: Quick reference — hardware terms (AP/PEU/Warp/DRAM/WSM/VL1), software terms (Kernel/Grid/Block/SIMT/Occupancy), performance terms (FLOP/AI/HFU/MFU/Roofline/Bank Conflict/Coalescing), operation terms (FMA/GEMM/SGEMM/HGEMM/Reduction/Tiling) -->

MXMACA Kernel 性能优化常用术语速查。

## 硬件术语

| 术语 | 英文 | 说明 |
|------|------|------|
| DPC | Data Processing Cluster | 数据处理集群，C500 第一层计算核心；C500 有 8 个 DPC |
| AP | Accelerator Processor | 加速处理器，C500 第二层计算核心；C500 有 104 个 AP，即每个 DPC 13 个 AP；可近似类比 Nvidia 的 SM (Streaming Multiprocessor) |
| PEU | Processing Element Unit | 处理单元，每个 AP 有 4 个 PEU，C500 共 416 个 PEU；负责执行 Wave 上的指令 |
| VPG | Vector Processing Group | PEU 内的一组 ALU 集合，每个 PEU 包含 4 个 VPG |
| DPE | Double-precision Processing Element | VPG 内的双精度浮点计算单元，每个 VPG 有 8 个 DPE |
| CPE | Common/Compute Processing Element | VPG 内的单精度浮点计算单元，每个 VPG 有 4 个 CPE |
| SPE | Special Processing Element | VPG 内处理和计算无关操作的单元，每个 VPG 有 4 个 SPE |
| MPE | Matrix Processing Element | VPG 内的矩阵计算单元，每个 VPG 有 8 个 MPE |
| TPE | Transcendental Processing Element | VPG 内的超越函数计算单元，如 sin/cos；每个 VPG 有 1 个 TPE |
| RM | Resource Manager | 资源管理模块，负责 WorkGroup 的寄存器、共享内存等稀缺资源分配 |
| Lane | - | 数据通路，每个 PEU 有 16 个 Lane，一次执行一个线程 |
| Warp | - | 64 个线程的集合（C500），调度最小单元；每个 PEU 可容纳 8 个 Wave/Warp。Nvidia GPU 为 32 |
| DRAM | Dynamic RAM | 片外显存，大容量但高延迟 |
| SRAM | Static RAM | 片上存储，小容量低延迟，包括寄存器、共享内存、L1/L2 Cache |
| VL1 | Vector L1 Cache | 向量 L1 缓存，32KB/AP；C500 有 104 个 VL1，默认关闭 |
| SL1 | Scalar L1 Cache | 标量 L1 缓存，2 个 AP 共享，只读保存常量数据和执行代码 |
| IL1 | Instruction L1 Cache | 指令 L1 缓存，是 SL1 的一部分，拥有独立 ATUL1 单元 |
| Dcache L1 | Data Cache L1 | 常量数据 L1 缓存，16KB |
| WSM | Workgroup Shared Memory | 共享内存，64KB/AP，每个 AP 独占一份 |

## 软件术语

| 术语 | 英文 | 说明 |
|------|------|------|
| Kernel | - | 在 GPU 上执行的函数，用 `__global__` 修饰 |
| Grid | - | 一个 Kernel Launch 对应的所有线程块 |
| Block | Thread Block | 线程块，Block 内线程可共享内存和同步 |
| Thread | - | 最小执行单元 |
| SIMT | Single Instruction Multiple Threads | 单指令多线程，Warp 内所有线程执行相同指令 |
| SIMD | Single Instruction Multiple Data | 单指令多数据，多个 Lane 复用同一指令单元 |
| Occupancy | - | Active Warp 数 / AP 最大 Warp 数 |

## 性能术语

| 术语 | 英文 | 说明 |
|------|------|------|
| FLOP | Floating Point Operation | 浮点运算次数 |
| FLOPS | Floating Point Operations Per Second | 每秒浮点运算次数 |
| AI | Arithmetic Intensity | 计算访存比 = FLOP / Byte |
| HFU | Hardware Floating-point Utilization | 实测性能 / 峰值性能 |
| MFU | Model FLOP Utilization | 模型实际计算利用率，与矩阵乘法实测利用率正相关 |
| Roofline | - | 屋檐模型，可视化程序性能上限的分析工具 |
| Bank Conflict | - | 多线程同时访问同一 Shared Memory Bank 的不同地址 |
| Coalescing | - | 将 Warp 内多线程的内存访问合并为一次 Transaction |
| Transaction | - | 一次 128B 的内存传输，对应一个 L2 Cacheline |

## 操作术语

| 术语 | 英文 | 说明 |
|------|------|------|
| FMA | Fused Multiply-Add | 融合乘加，一条指令完成 a×b+c |
| GEMM | General Matrix Multiply | 通用矩阵乘法 |
| SGEMM | Single-precision GEMM | 单精度矩阵乘法（float32） |
| HGEMM | Half-precision GEMM | 半精度矩阵乘法（float16） |
| Reduction | - | 归约操作，如求和、求最大值 |
| Tiling | - | 分块策略，将大矩阵切分为小块分别计算 |

## 相关页面

- [环境搭建 & 第一个 Kernel](../wiki/guide/getting-started.md)
- [C500 芯片架构](../wiki/hardware/c500-arch-overview.md)
- [Kernel 优化技巧](../wiki/cuda_ops/kernel-optimization.md)
