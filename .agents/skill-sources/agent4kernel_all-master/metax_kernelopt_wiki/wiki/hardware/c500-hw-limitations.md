# C500 软硬件限制

<!-- tl;dr: C500 hardware limitations — max 256 mtreg/thread, 5 Private Memory elimination methods (forceinline, vector types, reduce lifecycle, eliminate loop PM, launch_bounds), thread throughput ~85/cycle at 50% efficiency, Partial Write (RMW on 128B cacheline), Page Size Dilemma, detection via `ldp`/`stp` in assembly -->

C500 作为沐曦第一代全自研硬件架构，其软硬件设计与实现存在一些限制。本章介绍如何识别和规避这些限制。

## 限制总表

| 硬件限制 | 识别方法 | 优化策略 |
|----------|----------|----------|
| **Private Memory** | 汇编中出现 `stp`/`ldp` 指令 | `__inline__` 修饰 Device 函数，避免结构体复制传参 |
| **Partial Write** | Cycle Trace 中 GVM Store → Arrive 间隔 >600ns | 数据重排确保每个 128B Cacheline 不被部分写入；使用 RMW Atomics |
| **Page Size Dilemma** | 全局内存性能差，且访问范围 >256MB×(ATUL2 entries) | 若能预知访问区间 ≤64MB，使用 2MB Page Size |
| **Shuffle 延迟大** | - | 使用内置 Reduce 函数、FFT 等优化库、fast_shuffle |
| **Partial Read** | Perf Counter | Memory Coalesce；Block 内多次复用的数据放 Shared Memory |

## Private Memory

Private Memory 名为"私有"实为片外。当编译器发现寄存器空间不够（大型结构体、动态索引数组），会将变量溢出到 Private Memory。

**C500 寄存器限制**:
- 每个 Warp 最多使用 256 个 MT_REG (向量寄存器)
- 单个线程最大 mtreg_count = 256
- 线程数增大时，可用 MT_REG 数量下降
- 使用过多时溢出到 Private Memory，访存延时远大于寄存器

**检测**: 汇编中出现 `.local` 声明和 `ld.local`/`st.local` 指令，或在 Compiler Explorer 中搜索 `ldp` 指令 (有 `ldp` = 有 Private Memory)。

### 消除 Private Memory 的方法

**1. 函数内联**:
```cpp
__forceinline__ void my_device_func(...) { ... }
```
注意: inline 后可能导致编译时间变长、寄存器溢出等问题，需综合评估性能是否提升。

**2. 向量类型替换栈变量**:
```cpp
// 优化前: 栈上的数组可能导致 PM
float arr[4];
// 优化后: 使用向量类型
typedef __NATIVE_VECTOR_(4, float) v4f;
v4f arr;
```

**3. 减少变量生命周期**: 缩小数组长度/结构体规模，尽早释放不再使用的变量。

**4. 消除循环中的 PM**: 若变量在循环条件中导致 PM，用具体值替代变量，在循环体内加判断条件控制循环。

**5. Launch Bounds**: 寄存器文件大小固定，Block 线程数越多单线程可用寄存器越少。使用 `__launch_bounds__` 告知编译器线程数，阻止重编译导致的寄存器溢出。

### C500 线程吞吐量分析

C500 每 6 个 cycle 产生 512 个 thread (每 cycle ~85 thread)。若每 thread 数据 16 bytes:
- 数据量 = 85 × 16 = 1360 bytes/cycle
- 运行频率 ~955MHz → 每 cycle 只能读写约 1200 bytes
- 考虑其他开销，效率仅约 50%

**优化方向**: 每 thread 处理 2-4 倍数据量才能提高效率，如简单 `D = a*b + C` 计算需要线程粗化。

## Partial Write

当 Kernel 在单个 128B Cacheline 中只写入了部分数据（而非完整 128B），硬件需要先读取整行再修改再写回（Read-Modify-Write）。

**检测**: Cycle Trace 中 GVM Store 与 Arrive 间超过 600ns。

**解决**:
- 确保每个 Warp 写入完整的 128B 对齐块
- 使用 RMW Atomics 替代部分写入

## Page Size Dilemma

**配置方法**:
```bash
rmmod metax
insmod metax.ko xcore_page_size=16
```
将 Page Size 设为 2^16 × 4KB = 256MB，可提高大范围连续访问的全局内存性能。

## 相关页面

- [性能分析工具](../../references/profiling-tools.md)
- [Kernel 优化技巧](../cuda_ops/kernel-optimization.md)
