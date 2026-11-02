# Kernel 性能优化技巧

<!-- tl;dr: Complete optimization guide — 3-pillar framework (maximize utilization/memory throughput/instruction throughput), Occupancy formula (min(2048/mtreg, 800/streg)), DivModFast (~5 vs ~20 instructions), C500 Wave=64 Bank Conflict rules, GVM Buffer limits (≤12 safe, ≥17 severe), BSM Buffer (16 entries, 2 channels), 4-step practical workflow (analyze→CycleTrace→assembly→verify), vectorized memory access (float4/uint64), thread coarsening, warp specialization -->

GPU Kernel 优化的 Checklist 与最佳实践。

## 快速诊断流程

1. 计算应用的**计算访存比**，与硬件算力带宽比比较 → 判断算力受限还是带宽受限
2. 测量实际性能，在[屋檐模型](../guide/kernel-reduction.md#屋檐模型-roofline-model)上定位 → 判断是否接近理论上限
3. 若远离理论上限，对照下表选择优化策略

## 优化策略总表

| 优化策略 | 对计算的好处 | 对访存的好处 | 要点 |
|----------|-------------|-------------|------|
| **最大化占用率** | 更多任务隐藏延迟 | 更多并行访问隐藏 DRAM 延迟 | 调整 Block 大小、Shared Memory 和寄存器用量 |
| **线程粗化** | 平摊线程创建开销 | 提高数据复用 | 每个线程处理多个任务 |
| **合并全局内存访问** | - | 减少内存事务数 | 连续对齐访问，128B Cacheline |
| **向量化访存** | - | 减少访存指令数 | 使用 uint64/float4 一次加载更多数据 |
| **减少 Bank Conflict** | - | 提高共享内存带宽 | Padding 或 Swizzle 重排数据 |
| **减少控制发散** | 减少无效线程 | 增加合并访问 | 让控制条件对齐 Warp 边界 |
| **编译期常量** | 减少指令数 | 循环展开增加并行性 | 用 `constexpr` 和模板参数替代运行期变量 |
| **`__builtin` 函数** | 减少指令数 | - | 如 `__builtin_mxc_rcpf` 替代除法 |
| **`__restrict__`** | 给编译器更大重排空间 | - | 告知编译器指针无别名 |
| **`__launch_bounds__`** | 提高 Occupancy | - | 限制 Block 线程数和 Shared Memory |
| **Warp 特化** | 避免加载阻塞计算 | - | Block 内不同 Warp 不同执行路径 |
| **私有化** | - | 减少原子操作竞争 | 线程/Block 保存私有副本，最后汇总 |

## 最大化占用率 (Occupancy)

$$Occupancy = \frac{\text{Active Warp 数}}{\text{AP 最大 Warp 数}}$$

### C500 vs A100 资源限制

| 资源 | C500 | A100 |
|------|------|------|
| Warp Size | 64 | 32 |
| 最大 Warp/AP | 32 (2048 线程) | 64 (2048 线程) |
| 最大 Block/AP | 32 | 32 |
| Shared Memory/AP | 64KB | 160KB |
| 最大线程/Block | 1024 | 1024 |
| 向量寄存器/AP | 2048×64×32-bit | 2048×32×32-bit |
| 最大向量寄存器/线程 | 256 | 256 |

### Occupancy 计算公式

**StaticActiveWarp** (编译器静态分析):
$$StaticActiveWarp = \min\left(\left\lfloor\frac{2048}{mtreg}\right\rfloor, \left\lfloor\frac{800}{streg}\right\rfloor\right)$$

**RuntimeActiveWarp** (运行期):
$$RuntimeActiveWarp = \min\left(\lceil\frac{blockDim}{64}\rceil \times \lceil\frac{gridDim}{AP}\rceil, SharedActiveWarp, StaticActiveWarp\right)$$

### 最佳实践

- 每个 AP 至少 8 个 Active Warp（512 线程），即 25% Occupancy
- 计算密集型：Active Warp ≥ AP 数量 × 4
- 访存密集型：Block 数量 ≥ 64
- Grid 维度为 AP 数量的整数倍，避免**尾部效应**
- 时刻关注汇编代码中的 Occupancy 报告，警惕**性能悬崖**

## 线程粗化 (Thread Coarsening)

每个线程处理多个数据元素，减少线程创建/销毁开销，提高数据复用。

**与 Occupancy 优化的权衡**：粗化提高每线程工作量但减少并行度。先确保 Occupancy ≥ 25%，再尝试粗化。

**示例** (swish 算子):
- 优化前：每个线程处理 1 个 int8 数据
- 优化后：每个线程处理 16 个 int8，用 uint64_t 一次加载 8 个

## 合并全局内存访问

一个 Warp 内每 16 线程聚合为 128B Transaction。确保：
1. 访问连续（stride=1）
2. 首地址对齐到 128B

**技巧**: 将非合并的全局内存访问转为合并访问加载到 Shared Memory，再用非合并方式从 Shared Memory 读取。

## 减少 Shared Memory Bank Conflict

C500 有 32 个 Bank，每 Bank 4 Byte。避免同一阶段多线程访问同一 Bank 不同地址。

**解决方案**:
- **Padding**: `__shared__ float s[BM][BK+1]` — 简单但有空间开销
- **Swizzle**: `s[threadIdx.x][threadIdx.y ^ threadIdx.x]` — 无空间开销，利用异或打散地址映射

**注意**: 向量化访存时，Bank Conflict 的判断阶段数需按位宽调整（64-bit → 4 阶段，128-bit → 8 阶段）。

## 避免 Warp Divergence

让控制条件仅依赖于 `(threadIdx / warpSize)`，避免 Warp 内线程走向不同分支。

## 编译期常量

用 `constexpr` 和模板参数替代运行期变量，避免除法和取模的高昂代价（整型除法≈20条指令）。

## DivModFast

```cpp
struct DivModFast {
    DivModFast(int d);           // 构造函数预计算
    __device__ int div(int idx); // 快速除法 (~5条指令)
    __device__ int mod(int idx); // 快速取模
};
```

## 三大优化支柱

GPU Kernel 性能优化围绕三个基本策略展开（源自 CUDA C Programming Guide）:

| 支柱 | 目标 | 核心方法 |
|------|------|----------|
| **最大化利用率** | 让系统各组件保持忙碌 | 暴露并行性、流并发、Occupancy 调优 |
| **最大化内存吞吐量** | 减少低带宽传输 | 合并访存、SM Tiling、向量化、减少 Bank Conflict |
| **最大化指令吞吐量** | 减少指令开销 | 算法化简、内置函数、减少 Warp Divergence |

---

## 第一支柱: 最大化利用率

### 应用级别

- 使用**异步函数调用和流 (Stream)** 最大化 Host、Device、总线之间的并行执行
- 串行工作负载分配给 Host，并行工作负载分配给 Device
- 将更多代码从 Host 移到 Device，减少 Host-Device 数据传输

### Device 级别

- 使用**流 (Stream)** 实现 Kernel 间的并行执行
- 多个 Kernel 在不同流中可并发执行

### 多处理器级别

GPU 多处理器依赖**线程级并行性**来最大化功能单元利用率。利用率与常驻 Warp 数量直接相关。

- **指令延迟隐藏**: Warp Scheduler 在每个 cycle 选择就绪的指令发射，利用其他 Warp 的独立指令隐藏延迟
- **访存延迟隐藏**: 足够多的活跃 Warp 可以在某些 Warp 等待访存时切换到其他 Warp
- **同步延迟隐藏**: 避免 `__syncthreads()` 强制多处理器空闲

### Kernel 执行配置

```cpp
kernel<<<grid_size, block_size, 0, stream>>>(...);
```

- `block_size` 最大 1024 (C500 和 A100 相同)
- Block Size 建议 ≥ 512 (C500 Warp=64, 需 8+ Warps 填满 4 PEU)

---

## 第二支柱: 最大化内存吞吐量

内存吞吐优化先处理传输路径，再处理 Kernel 内访存路径。建议按下面顺序排查，避免一开始就引入 shared memory 或异步搬运导致复杂度上升：

1. 减少 Host-Device 传输次数和数据量。
2. 将多个小传输批处理为大传输。
3. 对必须跨 Host-Device 的数据，选择 Pinned / Mapped Memory 或异步 Stream。
4. 检查 Global Memory 是否连续、合并、自然对齐。
5. 对尾块或非对齐 shape 使用 padding / predicate，避免破坏主路径宽位访问。
6. 只有当数据在 Block 内复用时，再考虑 Shared/BSM staging、double buffering 和 barrier 调度。

### Host-Device 数据传输优化

- 最小化 Host 和 Device 之间的数据传输
- 将更多代码移到 Device 侧执行
- 中间数据结构在 Device 内存中创建、操作、销毁
- **批处理**: 将多个小传输合并为单个大传输
- 使用**页锁定主机内存** (Page-Locked / Pinned Memory) 提高传输带宽
- 使用**映射锁页内存** (Mapped Memory) 避免显式传输
- Mapped Memory 适合数据只读/只写一次、访问可合并、或 Host/Device 物理内存一致的场景；若 Kernel 会多次访问同一数据，显式拷贝到 Device Memory 通常更可控
- 使用 Stream 和异步 API 时，目标是让 Host、Device 和总线传输重叠；若依赖关系串行，异步调用本身不会提升带宽

### Global Memory 合并访问

全局内存通过 32、64 或 128 字节的内存事务访问。事务必须自然对齐：事务首地址需要是事务大小的整数倍。Warp 内线程地址越分散，需要的事务越多，随事务一同传输但未被使用的字节也越多，实际吞吐会下降。

Memory Coalescing 的目标是让同一条 load/store 指令下的相邻线程访问相邻地址。DRAM 实际按连续 burst 提供数据；若 warp 内线程只使用 burst 中少量分散字节，就会产生 over-fetch 和额外 transaction。

全局内存优化目标是让主路径满足：
- Warp 内线程访问连续或规则递增地址
- 首地址满足 32/64/128B 自然对齐
- 每线程访问的数据类型大小为 1/2/4/8/16B，且类型本身自然对齐
- 边界 shape 通过 predicate、单独尾处理或 padding 处理，不拖慢对齐主路径

**Coalescing 判断 Checklist**:
1. 一个 warp/wave 内相邻线程是否访问相邻元素，而不是同一列、同一 stride 或随机索引。
2. 首线程地址是否落在目标 transaction/cacheline 的自然边界上。
3. 每线程访问宽度是否能被编译成 `b32/b64/b128`，并在汇编中确认。
4. 尾块、mask、padding 是否只影响边界路径，不污染主路径的连续访问。
5. 若访问天然不规则，是否可以先合并读入 Shared/BSM，再在 shared 内重排。

**C500 编译器合并规则** (Warp 粒度):
- `ldg_b32` + `ldg_b32` (地址连续) → 合并为 `ldg_b64`
- 指令最大到 `b128`
- 小于 `b32` 的指令**不会合并** (如 4 个 `ldg_b8` 连续也不会合并成 `ldg_b32`)
- Store 指令遵循相同规则

**合并模式**:

| 模式 | 每线程数据 | Warp 事务数 (64线程) | 说明 |
|------|-----------|---------------------|------|
| b32 | 4 Byte | 连续偏移 → 合并为 b64/b128 | 对齐到 4B |
| b64 | 8 Byte | 连续偏移 → 合并为 b128 | 对齐到 8B |
| b128 | 16 Byte | 单次 128B 事务 | 对齐到 16B |

**Cache Line**: L2 Cache Line = 128 Byte，映射到设备内存中 128 字节对齐的段。仅在 L2 缓存中使用 32 字节内存事务 (减少过度获取)。

### Padding 与尾块处理

Padding 的目标不是单纯补齐尺寸，而是让高频主路径保持合并访问和自然对齐。

适合使用 padding 的情况：
- Tensor 行宽、channel 或 tile 尺寸导致下一行首地址无法对齐 128B。
- 尾块比例很小，可以用额外空间换取主路径宽位 load/store。
- Shared layout 需要避开 bank conflict，同时不破坏 Global→Shared 搬运粒度。

不适合使用 padding 的情况：
- Padding 后的数据量增长接近或超过减少 transaction 的收益。
- 下游算子不能接受 padded layout，额外 reformat 成本更高。
- 边界分支非常少，用 predicate 或单独尾 kernel 更简单。

### GVM Buffer 优化

访存指令的 Issue 以 AP 为单元，存在 GVM Buffer 来存储发射但数据未返回的指令:
- AP 内 **12 条以内**不会堵塞
- 第 **13 条**开始逐渐拥堵
- **17 条**开始严重堵塞

**优化方法**: 使用宽位指令减少 GVM 指令数量:
```
// 同样的数据访问量, 宽位指令减少 buffer 占用
ldg_b32 × 2 条/线程 → ldg_b64 × 1 条/线程
```

**GvmFlBsm**: `ldg` 指令可直接从 Global Memory 读取数据到 Shared Memory，不经过 Register:
```
普通 load: Global Memory → Register → SM → Register
GvmFlBsm:  Global Memory → SM → Register
```

### 大小和对齐要求

全局内存指令支持读取或写入大小为 1、2、4、8、16 字节的字。当且仅当数据类型大小满足要求且**自然对齐**时，编译为单个全局内存指令。

- 内置向量类型 (`float4`, `uint64` 等) 的**对齐要求自动满足**
- 对于结构体，使用 `__align__(n)` 说明符强制对齐
- 不满足要求时编译为多条指令，阻止合并
- 对 8B/16B 宽访问，非自然对齐不只是性能问题，也可能读到错误的相邻字；自定义大块内存切分多个数组时，要保证每个数组起始偏移仍满足对齐

### Local Memory

Local Memory 位于 Device Memory 中 (片外)，与 Global Memory 有相同的高延迟和低带宽。

编译器可能将以下内容放入 Local Memory:
- 不能确定是否以常量为索引的数组
- 消耗过多寄存器空间的大型结构或数组
- 寄存器溢出 (Kernel 使用的寄存器多于可用寄存器)

**合并特性**: Local Memory 被组织为连续的 32 位字由连续的线程 ID 访问，因此 Warp 内线程访问相同相对地址时，访问是完全合并的 (自动交错合并)。

判断条件：只有当所有线程访问同一数组索引或同一结构体成员这类“相同相对地址”时才容易合并；若每个线程用不同动态索引访问本地数组，仍会退化成不规则片外访问。

### Shared Memory 与 Bank Conflict

Shared Memory 是片上内存，高带宽低延迟。C500 有 **32 个 Bank**，每个 Bank 为 512×32 two-port RAM (每时钟周期 1R/1W)。

Shared Memory 也可作为 coalescing 缓冲：先让 Global load 按连续地址合并搬入 Shared/BSM，再让线程按计算需要从 Shared 中非连续读取。适用前提是数据在 Block 内有复用，或 global 非合并损失大于 shared 往返、barrier 和 bank conflict 成本。

- 每个时钟周期带宽为 32 bit
- 同时访问不同 Bank → 无冲突，满带宽
- 同时访问同一 Bank 的不同地址 → **n-way Bank Conflict**，吞吐量降为 1/n
- 同时访问同一 Bank 的同一地址 → **Broadcast**，无冲突

**C500 Wave=64 特殊性**:
- 64KB Shared Memory per AP
- 8-bit 或 16-bit 访问: 读取同一 Bank 相同地址的 32 bit 时，可一次性读取 32 bit 然后分发给不同线程。**写入会发生串行化**。

**Bank Conflict 判断规则 (C500)**:

| 指令宽度 | 连续线程组 | 判断条件 |
|----------|-----------|----------|
| `sts/lds_b16` | 32 线程 | 连续 32 线程无 conflict 即可 |
| `sts/lds_b32` | 32 线程 | 连续 32 线程无 conflict 即可 |
| `sts/lds_b64` | 16 线程 | 连续 16 线程无 conflict 即可 |
| `sts/lds_b128` | 8 线程 | 连续 8 线程无 conflict 即可 |

> 特殊情况: 如果访存地址连续，硬件有 Buffer，最多同时读取 32 个线程，需判断连续 32 线程是否存在 Bank Conflict。

**BSM Buffer**: BSM 访存指令 Issue 以 AP 为单元，存在两个通道 (PEU0/1 共用, PEU2/3 共用)。Buffer 大小为 16 条。4 个 PEU 同时连续 Issue 4 条 BSM 指令时会将通道占满导致堵塞。`sts` 指令不能在连续 cycle Issue。

**BSM 访存合并**: 将需要访存的数据合并 Store 和 Load，如用 `sts/lds_b128` 一次存取替代 `sts/lds_b32` 分 4 次存取。

### Constant Memory

常量内存空间驻留在 Device Memory 中，缓存在常量缓存中。缓存命中按常量缓存吞吐量处理，未命中按 Device Memory 吞吐量处理。

### 寄存器文件与 Local Memory

- **寄存器文件 (RF)**: 出于吞吐量考虑划分成 Bank，相比 CPU 寄存器延迟更大，有更多潜在 Bank Conflict
- **Local Memory (LM)**: 不是物理空间，而是 Global Memory 的一部分。线程私有，主要用于临时 spilling (寄存器溢出、无法准确索引的数组声明)。可以被 L1 和 L2 缓存

---

## 第三支柱: 最大化指令吞吐量

### 指令优化策略

- **减少指令数量**: 算法化简、公共计算外提、指令透传和组合
- **减少低吞吐量算术指令**: 使用内置函数替代常规函数、单精度替代双精度、将非规范化数字 flush 为零
- **减少控制发散**: 最小化 Warp Divergence

### 常用内置函数

| 需求 | 推荐 | 避免 |
|------|------|------|
| 单精度浮点除法 | `__fdividef(x, y)` | `/` 运算符 |
| 单精度倒数平方根 | `rsqrtf()` | `1.0/sqrtf()` |
| 整型除法/取模 | 位运算、DivModFast | `/`, `%` (编译为 ~20 条指令) |
| 半精度运算 | `half2`, `__nv_bfloat162` 向量化 | 标量 half |

### 控制流指令

任何控制流指令 (`if`, `switch`, `do`, `for`, `while`) 可能导致同一 Warp 的线程发散 (执行不同路径)，需要串行化不同路径。

**最佳实践**: 让控制条件仅依赖于 `(threadIdx / warpSize)`，避免 Warp 内线程走向不同分支。

### 同步指令

`__syncthreads()` 会强制多处理器空闲直至 Block 内所有线程到达同步点，可能显著影响性能。

---

## 实战优化工作流

从 `算子优化.docx` 提炼的端到端算子优化流程。

### 第一步: 代码分析

1. **检查读写连续性**: Warp 内连续读取是 C500 最高效的访存方式
   - 最大读写位宽: `float4` (16 bytes, 需 16 字节对齐)
   - 对齐要求 = `sizeof(T)`: int64_t 需 8 字节对齐, float4 需 16 字节对齐
   - 若 Warp 内读写不连续，尽量让 Cacheline (128B) 填满
2. **估算带宽**: 带宽达到 1TB/s 则 Kernel 已优化较好
3. **检查计算方式**: 让 Kernel 尽可能简单，计算量越少越好
4. **消除重复**: 重复计算的只算一次，重复 Load 的数据放 Shared Memory

### 第二步: Cycle Trace 深度分析

```bash
export ENABLE_DPG=1
export ENABLE_DPG_DUMP=1
export ISU_FASTMODEL=0
export DISABLE_QUEUE_SCHEDULE=ON
export CYCLE_TRACE_ENABLED=ON

cycle-trace-sampler <应用程序>
cycle-trace ./c-trace_output.dat_dpc_0 0
# 产生 .pftrace 文件，上传到 Cycle Trace Web UI
```

**关键观察点**:
- **Wave In Flight**: Wave 并行度
- **AP1 Per Type**: AP 各类型指令分布
- **计算瓶颈**: MTE 占满
- **访存瓶颈**: `ldg` 上耗时过多

### 第三步: 汇编检查

在 Compiler Explorer 中检查:
- 搜索 `ldp` 指令 → 有则存在 Private Memory，需优先消除
- 确认访存指令位宽 (b32/b64/b128)
- 查看 Occupancy 报告

### 第四步: 效果验证

计算带宽利用率:
```
带宽利用率 = (输入数据量 + 输出数据量) GB / 耗时(s)
```
- 达到 1TB/s → 带宽不是瓶颈，检查计算
- 未达到 → 继续分析优化空间

---

## DivModFast 完整实现

```cpp
// 基于论文: https://gmplib.org/~tege/divcnst-pldi94.pdf
#include <stdint.h>

struct DivModFast {
    DivModFast(int d = 1) {
        d_ = (d == 0) ? 1 : d;
        for (l_ = 0;; ++l_) {
            if ((1U << l_) >= d_) break;
        }
        uint64_t one = 1;
        uint64_t m = ((one << 32) * ((one << l_) - d_)) / d_ + 1;
        m_ = static_cast<uint32_t>(m);
    }

    __device__ __inline__ int div(int idx) const {
        uint32_t tm = __umulhi(m_, idx); // 取乘积的高 32 位
        return (tm + idx) >> l_;
    }

    __device__ __inline__ int mod(int idx) const {
        return idx - d_ * div(idx);
    }

    __device__ __inline__ void divmod(int idx, int &quo, int &rem) {
        quo = div(idx);
        rem = idx - quo * d_;
    }

    uint32_t d_; // 除数
    uint32_t l_; // ceil(log2(d_))
    uint32_t m_; // m' (预计算乘数)
};
```

**使用方式**: Host 端 `DivModFast fm(w)` → Kernel 参数 → Device 端 `fm.divmod(idx, q, r)`

**效果**: 将 ~20 条除法和 ~20 条取模指令替换为 ~5 条指令 (一次高位乘 + 移位)。

> 替代方案 `int oy = i * __builtin_mxc_rcpf(out_width)` 存在精度问题 (如 `110 * rcpf(55) = 1` 而非 2)，DivModFast 精确无误差。

---

## 相关页面

- [SGEMM 性能建模与优化](../gemm/kernel-sgemm.md)
- [Kernel 编程入门: Reduction](../guide/kernel-reduction.md)
- [C500 芯片架构](../hardware/c500-arch-overview.md)
- [C500 软硬件限制](../hardware/c500-hw-limitations.md)
- [GEMM 优化技术](../gemm/gemm-optimization.md)
- [MXMACA 语言与编译器](../hardware/mxmaca-language-compiler.md)
