---
name: maca-cpp-programming
description: "Use when MXMACA C++ source has language or API semantics questions, including execution/memory qualifiers, kernel launch syntax, synchronization, atomics, cooperative groups, memcpy_async, documented intrinsics, or C++ standard support."
---

# MXMACA C++ Programming

本技能是面向 **MXMACA C++ 编程指南** 的引用型 / 规范型技能。它的职责是把问题映射到正确章节，提取指南明确规定或清晰隐含的约束，并给出可快速验证的最小示例。本技能回答 MXMACA C++ 语义/API 事实；CUDA 工程迁移走 `maca-cu-bridge-porting`，直接 `__builtin_mxc_*` 指令走 `maca-mxcc-builtins`，性能调优走 `maca-kernel-dev-and-opt` 主线。

当前正文与配套 Markdown 基于仓库内已整理的 V05 版本材料（《曦云® 系列通用 GPU_MXMACA C++ 编程指南》PG-23006-020-F5_V05，2025-09-15）。若后续 `reference/metax-docs/` 出现更新版本，应整体刷新本技能的引用基线（PDF、提取文本、Markdown 章节、guide-map 页码），而不是只替换单个段落。

## MXMACA / CUDA 常见术语对照

- `wave`：本地解释性正文优先使用这个词；与 CUDA 语境中的 `warp` 接近，但回答时不应机械把 CUDA 经验当作本地事实。
- `warpSize`：这是指南 / API 原名，引用原文时保留；解释时明确它对应 `waveSize=64` 的本地语义。
- `共享内存`：与 CUDA 常见的 `shared memory` 对应。
- `私有内存（PrivateMemory）`：与 CUDA 语境中常提到的线程私有存储概念对应。
- `__global__` / `__device__` / `__host__` / `__shared__`：这些名字本身就是语言 / API 术语，应保留原名并结合指南解释。

## 高频问题速查

- 执行空间限定符：优先查 chapter 1 的 `1.1` 节。
- 内存空间限定符：优先查 chapter 1 的 `1.2` 节。
- `warpSize` / wave 级协作：优先查 chapter 1 的 `1.5.5` 节与 chapter 2。
- cooperative groups 相关问题优先查 chapter 2。
- `grid_group` / `multi_grid_group` / cooperative 启动前提：优先查 chapter 2。
- 原子操作：优先查 chapter 1 的 `1.14` 节。
- `memcpy_async` 相关问题优先查 chapter 1.25 与 chapter 2；底层编译器 API（`memcpy_async<CopySize>` / `memcpy_async_pred` / `barrier_arrive_and_wait`）优先查本节「memcpy_async 编译器 API」与 `references/memcpy_async_api_guide.txt`。
- `__launch_bounds__` / `#pragma unroll`：优先查 chapter 1 的 `1.31`-`1.33` 节。
- C++ 标准支持：优先查 chapter 3。

## 头文件与启用条件速查

- `maca_cooperative_groups.h`：需要 cooperative groups 相关能力时引入。
- `maca_async.h`：需要 `memcpy_async`、`reduce`、`scan` 相关能力时引入。
- `__global__` / `__device__` / `__shared__` 这类语言内建标识符不需要额外头文件，但要先确认执行空间和内存空间语义。
- 如果问题涉及 `grid_group` 或 `multi_grid_group`，不要只补头文件，还要同时检查 cooperative 启动前提。

## 问题类型 -> 章节 -> 最小模板

- 函数签名 / 限定符问题 -> chapter 1 `1.1` -> 最小 `__global__` kernel 模板
- 内存空间限定符问题 -> chapter 1 `1.2` -> `__shared__` / `extern __shared__` 模板
- 原子操作问题 -> chapter 1 `1.14` -> 原子操作模板
- 同步 / 栅栏问题 -> chapter 1 `1.6`-`1.7` -> 同步与内存栅栏速查
- wave / cooperative groups 问题 -> chapter 1 `1.5.5` + chapter 2 -> cooperative groups / async copy 模板
- `memcpy_async` 问题 -> chapter 1 `1.25` + chapter 2 -> cooperative groups / async copy 模板
- C++ 标准支持问题 -> chapter 3 -> 先确认支持状态，再决定能否给代码

## 最常见代码骨架

### 最小 `__global__` kernel 模板

```cpp
__global__ void Kernel(float* out, const float* in, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = in[idx];
    }
}
```

### `__shared__` / `extern __shared__` 模板

```cpp
__global__ void Kernel(float* out) {
    __shared__ float tile[128];
    extern __shared__ float dyn[];
    int tid = threadIdx.x;
    tile[tid] = dyn[tid];
    __syncthreads();
    out[tid] = tile[tid];
}
```

### 原子操作模板

```cpp
__global__ void Kernel(int* counter) {
    if (threadIdx.x == 0) {
        atomicAdd(counter, 1);
    }
}
```

## 同步与内存栅栏速查

- 同一个 block 内的线程汇合与共享内存可见性：优先看 `__syncthreads()`
- 只需要保证同 block 内的内存顺序：优先看 `__threadfence_block()`
- 需要同一 device 上其他线程观察到顺序：优先看 `__threadfence()`
- 需要 host / peer device 也观察到顺序：优先看 `__threadfence_system()`
- 只做 wave 内同步时，先查 `warpSize` / `__syncwarp()` / chapter 2 中的 group 同步
- 如果问题本质是 cooperative groups 里的同步，先回 chapter 2，不要只凭 `__syncthreads()` 猜

## 同步原语选择表

- 同 block 内共享内存可见性：`__syncthreads()`
- 只要求同 block 内存顺序：`__threadfence_block()`
- 需要同 device 可见：`__threadfence()`
- 需要 host / peer device 可见：`__threadfence_system()`
- wave 内同步：`__syncwarp()` 或 chapter 2 中的 group 同步
- cooperative groups block 同步：`g.sync()`
- grid 级同步：先确认 cooperative 启动前提，再看 `grid_group`

## cooperative 启动前提

- `grid_group` 相关能力不是只靠 `this_grid()` 就能安全使用，必须先确认 cooperative 启动前提。
- 如果要做 grid 级同步，先核对是否需要 `mcLaunchCooperativeKernel`。
- `multi_grid_group` 需要更严格的 cooperative multi-device 启动前提，且指南明确给出额外限制。
- 如果只想做 block 内或 wave 内协作，不要误上 `grid_group` / `multi_grid_group`。

## 原子操作作用域与后缀选择

- 默认原子操作如 `atomicAdd`：先按指南核对其默认作用域与适用内存空间
- `atomicAdd_block`：用于 block 级作用域场景
- `atomicAdd_system`：用于 system 级作用域场景
- 如果只是同 block 内协作，不要默认上 `system` 级原子
- 如果要让 host 或 peer device 观察顺序，先同时核对原子作用域和相应内存栅栏

### cooperative groups / async copy 模板

```cpp
#include <maca_cooperative_groups.h>
#include <maca_async.h>
namespace cg = cooperative_groups;

__global__ void Kernel(int* dst, const int* src) {
    auto block = cg::this_thread_block();
    extern __shared__ int smem[];
    cg::memcpy_async(block, smem, src, sizeof(int) * block.size());
    cg::wait(block);
    dst[threadIdx.x] = smem[threadIdx.x];
}
```

## memcpy_async 编译器 API（官方《memcpy_async API 使用手册》）

`memcpy_async` 在 MXMACA 中有两层 API，按需选择：

- **上层（C++ 指南 §1.25）**：`cooperative_groups::memcpy_async` + `cooperative_groups::wait`，由 `maca_async.h` 提供。
- **底层（官方《memcpy_async API 使用手册》）**：编译器提供的 `memcpy_async` / `memcpy_async_pred` / `barrier_arrive_and_wait`，定义在 `__clang_maca_device_function.h`（mxcc 自动 include）。本质是带 bsm modifier 的 ldg 指令：global 数据不经寄存器直接写入 shared，可与其它指令异步执行，只需在使用 shared 数据前用 barrier + arrive 同步。

### 底层 API 签名（手册 Page 2-3）

```cpp
// 默认 xmsk 作 predicator；CopySize ∈ {4, 8, 16}；Ret0=true 时非活跃线程对应的 shared 写 0
template <int CopySize, bool Ret0 = false>
__device__ b128vectype /* 或 b64vectype / b32vectype */ memcpy_async(void* dst_shared, void* src_global);

// streg-pair 作 predicator（由比较指令产生）；CmpFlag 只能取 MACA_ICMP_* 枚举值
template <int CopySize, int CmpFlag, bool Ret0 = false>
__device__ b128vectype /* 或 b64vectype / b32vectype */ memcpy_async_pred(void* dst_shared, void* src_global, int cmp_op1, int cmp_op2);

enum class mxc_thread_scope { thread_scope_warp = 0, thread_scope_block = 1 };
template <typename T, mxc_thread_scope = mxc_thread_scope::thread_scope_block>
void barrier_arrive_and_wait(const T dummyRet);
```

要点：

- 返回值类型随 CopySize：16→`b128vectype`、8→`b64vectype`、4→`b32vectype`；返回值用于建立与 `barrier_arrive_and_wait` 的 use-def 链。
- `CmpFlag` 枚举值（手册 Page 3）：`MACA_ICMP_EQ=32、NE=33、UGT=34、ULT=35、ULE=36、SGT=37、SGE=39、SLT=40、SLE=41`。
- `barrier_arrive_and_wait`：编译器自动计算 arrive gvmcnt，替代手动插入的 barrier + arrive；`thread_scope_block`（默认）生成 barrier + arrive，`thread_scope_warp` 只生成 arrive。
- 两个 memcpy 函数默认优先匹配 Saddr 地址模式。

### 用法示例（手册 Page 3-4）

带谓词的边界拷贝（非活跃线程写 0）：

```cpp
__global__ void copy_bound(int* res, const int* in, int N) {
    int id = threadIdx.x;
    extern __shared__ int sm[];
    b32vectype* tmpsm = reinterpret_cast<b32vectype*>(sm);
    b32vectype* tmpin = reinterpret_cast<b32vectype*>(in);
    b32vectype dummyRet;
    if (id >= N) {
        dummyRet = memcpy_async<4, true>(&tmpsm[0], &tmpin[id]);
    }
    barrier_arrive_and_wait(dummyRet);
    // 此时可读 tmpsm
}
```

多级流水线（手册 Page 4）：逐级发起 `memcpy_async<8>` 拷贝，`barrier_arrive_and_wait<..., thread_scope_warp>` 只等待对应级的返回值，即可在拷贝之间插入计算。

### 性能与调度（手册 Page 4）

- 手册案例：用 memcpy_async + IGroup schedule builtin 改写 GEMM demo，性能 210.3 → 226.3 TFLOPS（约 +7.6%）。
- memcpy_async 与手动插入 barrier + arrive 可能产生不同的指令调度结果，理想性能建议配合 IGroup 调度策略。

### 注意事项（手册 Page 5）

1. 支持 if-else 分支与可完全展开的循环；不能全展开的循环等场景暂不支持。
2. 数据写入 shared 时，每个线程的数据依次连续排列（无论该线程是否活跃）；若 shared 地址是 divergent 变量，取第一个活跃线程的地址作为起始地址。

手册检索：`rg "memcpy_async|barrier_arrive_and_wait" references/memcpy_async_api_guide.txt`

### 最小 cooperative launch 模板

```cpp
#include <maca_cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void Kernel(int* out) {
    cg::grid_group g = cg::this_grid();
    g.sync();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = 1;
    }
}

// host 侧需要使用 cooperative 启动接口
// mcLaunchCooperativeKernel(...)
```

## 典型错误写法 vs 正确写法

### 1. kernel 返回类型

错误：

```cpp
__global__ int Kernel() { return 0; }
```

正确：

```cpp
__global__ void Kernel() {}
```

### 2. 不合法的执行空间调用

错误：

```cpp
__device__ void DeviceFunc() {}
__host__ void HostFunc() { DeviceFunc(); }
```

正确：

```cpp
__device__ void DeviceFunc() {}
__global__ void Kernel() { DeviceFunc(); }
```

### 3. 共享内存写后缺同步

错误：

```cpp
__global__ void Kernel(float* out) {
    __shared__ float buf[128];
    buf[threadIdx.x] = 1.0f;
    out[threadIdx.x] = buf[0];
}
```

正确：

```cpp
__global__ void Kernel(float* out) {
    __shared__ float buf[128];
    buf[threadIdx.x] = 1.0f;
    __syncthreads();
    out[threadIdx.x] = buf[0];
}
```

### 4. 直接照搬 `warp=32` 假设

错误：

```cpp
if ((threadIdx.x & 31) == 0) { /* ... */ }
```

正确：

```cpp
if ((threadIdx.x % warpSize) == 0) { /* ... */ }
```

## 最优先语法注意事项

- `__global__` 声明的 kernel 返回类型必须为 `void`，不要写成返回普通值的函数。
- `__global__` / `__device__` / `__host__` 的组合限制必须先核对，再写函数签名。
- 跨执行空间调用如果被指南判定为未定义行为，就不要按 CUDA 常识继续猜测。
- `__shared__` / `extern __shared__` 的作用域和生命周期都属于线程块，必须明确区分静态共享内存和动态共享内存。
- `warpSize` 是 API / 指南原名；解释时按 `waveSize=64` 理解，但不要改写 API 名称本身。
- `memcpy_async` 不是普通 memcpy 的直接替代品，头文件、对齐和同步条件都要先按章节核对。
- `__launch_bounds__` / `#pragma unroll` 先作为语义 / 编译约束核对，再考虑是否用于优化。
- C++17 及之后支持不完整，不要默认启用；先回 chapter 3 核对。

## CUDA 代码迁移到 MACA 时先检查什么

- `warp=32 假设`：先检查代码里是否隐含依赖 32 线程 warp，MXMACA 解释时按 `waveSize=64` 理解。
- `warpSize` / shuffle / vote / reduce：保留 API 原名，但要重新确认它在本地 guide 下的语义和分组宽度。
- `cooperative groups`：先确认是否需要 chapter 2 中规定的用法和额外头文件。
- `memcpy_async`：不要把 CUDA 版本的使用条件直接照搬，先回到 MXMACA 对齐、头文件和 `wait` 语义。
- `__launch_bounds__` / `#pragma unroll`：先确认编译语义，再决定是否保留原有调优写法。
- 内联汇编：不要假设 CUDA 的 inline asm 可直接迁移，当前 MXMACA 指南明确说明不支持。
- 语言标准：如果 CUDA 代码依赖 C++17 或更高标准特性，先在 chapter 3 重新确认支持状态。

## 工程迁移 / 构建前先检查什么

- `<<<>>>` 语法必须写成严格的三尖括号形式，不要保留带空格的 CUDA 变体写法。
- 如果工程里存在“用户主动替换 CUDA 头文件、宏或 API 适配代码”的情况，先清理这些局部改动，避免与 `cu-bridge` 或当前工具链重复适配。
- 如果问题已经进入 `nvcc` / `mxcc` / `cucc` / CMake / Makefile / 设备链接层面，不要继续在本技能里展开，直接转到 `maca-mxcc-compiler-guide`。
- 如果是“CUDA 工程如何迁移到 MXMACA 工程”这一类问题，完整迁移路径优先转到 `maca-cu-bridge-porting`；本技能只补语言、限定符和语义约束。

## 项目迁移最短流程

- 完整迁移路径优先转到 `maca-cu-bridge-porting`，本节只保留最短分流记忆点。
- 先检查代码是否存在 `warp=32`、内联汇编、特殊头文件替换等显式迁移风险。
- 如果是单文件或简单工程，可把 `cu-bridge` 作为迁移入口。
- Makefile 工程优先看 `make_maca`。
- CMake 工程优先看 `cmake_maca`。
- 遇到含 PTX 内联汇编的项目，先看是否需要 `ptx2cpp`，再决定能否继续迁移。
- 一旦进入编译器选项、链接阶段、设备链接或构建系统规则，立即转到 `maca-mxcc-compiler-guide`。

## 与 CUDA 的对应理解

- 可借用 CUDA 术语帮助理解，但结论必须回到 MXMACA 指南。
- 当 CUDA 与 MXMACA 在语义、限制或硬件行为上不一致时，优先以 MXMACA 指南为准。
- 性能优化、profiling、并行模式选型不要在本技能里展开，路由到对应优化技能。

## 与 CUDA 编程指南对照时的使用原则

- CUDA Guide 只作为对照材料，用来帮助理解编程模型和常见概念，不作为本技能的事实来源。
- 语法、限定符、API 可用性、未定义行为、语言支持矩阵，都必须回到 MXMACA 指南确认。
- 当 CUDA Guide 与 MXMACA Guide 的术语或限制不一致时，要显式指出“不一致”，而不是直接套用 CUDA 写法。
- 如果用户问题本质是“CUDA 里这样写，MXMACA 能不能照搬”，答案必须先给出 MXMACA 章节，再讨论对应理解。

## 本技能负责什么

- 将请求路由到正确的章节和近似页码。
- 提取指南中明确写出或清晰隐含的语言 / API 约束。
- 生成基于指南的最小可编译示例。

## 本技能不负责什么

- 不替代 `maca-kernel-optimization` 做系统化性能优化。
- 不替代 `maca-kernel-profiling` 做热点归因。
- 不替代 `maca-parallel-patterns` 做 kernel 结构选型。

如果用户在问“如何优化得更快”，而不是“指南允许 / 禁止什么”，应当显式路由到上述优化技能。

## 相关技能分流

- 编译报错、选项含义、设备链接、`-fgpu-rdc`、`--maca-link`、`-lineinfo`、`-device-debug` 这类问题：转到 `maca-mxcc-compiler-guide`
- CUDA 工程迁移、`cucc` / `make_maca` / `cmake_maca` / `ptx2cpp` 路线选择：转到 `maca-cu-bridge-porting`
- stream / event / memcpy / graph、默认流语义、host/device overlap、capture 这类问题：转到 `maca-runtime-api` 或 `maca-runtime-optimization`
- 性能热点、瓶颈归因、并行模式、访存优化这类问题：转到 `maca-kernel-profiling`、`maca-kernel-optimization`、`maca-parallel-patterns`
- 本技能只负责语言、语义、约束、章节和最小示例，不负责完整编译工具链或运行时调度分析。

## 工作流程

1. 先分类请求。
- 把问题归到这些域之一：执行空间限定符 / 内存模型、内建函数与数学函数、原子操作、wave 级协作、cooperative groups、launch 配置、C++ 标准支持。
- 如果本质是优化问题，路由到 `maca-kernel-optimization`、`maca-kernel-profiling` 或 `maca-parallel-patterns`。

2. 回答前先定位权威章节。
- 先读 [guide-map.md](references/guide-map.md) 做章节路由。
- 优先检索 Markdown 原文：`rg -n "<keyword>" references/markdown/*.md`
- 需要上下文时，使用 `python scripts/search_mxmaca_markdown.py --query "<keyword>"`。

3. 只抽取指南支撑的约束。
- 对目标 API，先读命中的 Markdown 片段。
- 引用格式保持为 `章节 + 页码`。
- 优先给出指南支撑的“必须 / 禁止”约束，而不是泛泛建议。

4. 带引用地产出答案 / 代码。
- 至少给出一个 `章节 + 页码`。
- 明确区分“指南保证的语义”和“工程建议”。
- 优先给出最小可编译示例，只有在确有必要时再给可选变体。

5. 返回前做一致性检查。
- 检查执行空间与内存空间使用是否一致。
- 检查同步范围（block/device/system/grid/multi-device）。
- 遇到语言特性时，先在 C++ 支持章节确认可用性。

## 输出契约

对于实现或调试类请求，按这个顺序输出：
1. 章节映射（`章节 + 页码`）。
2. 指南中的规则 / 约束（`must / must not`）。
3. 最小可编译示例。
4. 简短验证清单（要测试什么）。

对于 API 对比类请求，输出：
1. 每个 API 对应的章节。
2. 语义差异。
3. 按工作负载形态给出选择建议。

## 高风险语义提醒

- `__global__` 声明的 kernel 函数返回类型保持为 `void`。
- 对于指南明确说明未定义行为的跨执行空间调用，不要“按 CUDA 常识猜”，直接按未定义行为处理。
- `__shared__` 对象的生命周期和作用域必须按线程块解释；动态共享内存与静态共享内存要明确区分。
- `memcpy_async` 不是普通 memcpy 的直接替换，它的使用条件、同步方式和头文件要求都要按指南章节核对。
- 关于内联汇编：当前指南明确说明 MXMACA 暂时不支持内联汇编，遇到相关需求要直接点明这一点。

## C++11 / C++14 / C++17

- C++11：指南明确支持。
- C++14：指南明确支持。
- C++17 及之后：指南明确说明支持不完整，不建议直接假定可用。
- 遇到模板元编程、标准库、lambda、constexpr 等语言特性问题，必须先回到 chapter 3 确认支持状态。

## 常见护栏

- 对于指南明确说明未定义行为的跨执行空间调用，按未定义行为处理。
- 不混用不兼容的函数限定符。
- kernel 返回类型保持为 `void`。
- 明确点出共享内存的生命周期和作用域。
- 按同步范围区分原语；不要用 block 级同步替代 grid 级同步。
- 解释性文字优先使用 `wave` 这个本地术语；像 `warpSize` 这类名字只在引用现有 API / 指南原名时保留。
- 内存空间解释优先使用 `共享内存` 和 `私有内存（PrivateMemory）`。

## 资源

- [guide-map.md](references/guide-map.md): chapter/section routing and quick lookup.
- `references/markdown/`: Markdown export files (primary source for this skill).
- `references/memcpy_async_api_guide.txt`: 官方《memcpy_async API 使用手册》提取文本（底层编译器 API）。
- `scripts/search_mxmaca_markdown.py`: context-aware Markdown search utility.
- `scripts/export_mxmaca_markdown.py`: PDF-to-Markdown exporter used when regenerating Markdown.

## 常用命令

```bash
python scripts/export_mxmaca_markdown.py --force
rg -n "__global__|atomicAdd|cooperative_groups" references/markdown/*.md
python scripts/search_mxmaca_markdown.py --query "__global__|atomicAdd" --context 2
python scripts/search_mxmaca_markdown.py --query "1\\.31|Launch Bounds|#pragma unroll"
```
