# GEMM Shape 特征优化经验

本文从一批 `tmp_ori.cuh` / `tmp_use.cuh` 的静态对比中，提炼 BF16 MMA GEMM 在 C500 上的 shape 特征优化经验。

约定：

- 这里只总结“哪一类 shape 倾向于用哪类 kernel 组织”
- 不写死具体 shape 数值
- 结论以代码差异为依据；少量地方会明确标注为“推断”

## 核心结论

同一套 BF16 MMA 主骨架，在不同 shape 上通常不需要推倒重写，而是按下面顺序逐层特化：

1. 线程数
2. warp 布局
3. `WARP_TILE_M/N`
4. `BK` 深度
5. shared memory padding / skew
6. pipeline 结构
7. `Split-K`

真正决定方向的，不是某个绝对 shape，而是以下几个特征：

- `M/N/K` 是否都很小
- `N` 是否非常窄
- `N` 是否非常宽
- `K` 是否很浅
- 是否存在明显的 A 侧复用强于 B 侧复用
- 当前 block 是否被同步和 shared memory 访问模式拖慢

## 默认骨架的局限

原始版本常见配置大致是：

- `THREADS_PER_BLOCK = 256`
- `BLOCK_COL_WARPS = 2`
- `WARP_TILE_M = 1`
- `WARP_TILE_N = 1`
- `OFFSET = 0`
- 双缓冲 shared memory

这套配置适合“没有明显偏科”的中等 shape，但一旦出现下面几类特征，就往往需要专门化：

- 极小矩阵
- 窄 `N`
- 宽 `N`
- 浅 `K`
- 明显的 shared memory 冲突

## 跨 shape 的稳定经验

### 1. 第一波优化通常不是改 MMA，而是改线程组织

从优化后的 kernel 看，最稳定的第一批动作通常是：

- 给 shared memory 加 padding，常见是 `OFFSET = 8`，少数是 `4`
- 加 `__launch_bounds__(...)`
- 重新选择 `THREADS_PER_BLOCK`

这说明在很多 shape 上，第一波收益主要来自：

- occupancy 更合适
- barrier 压力更低
- shared memory 冲突更少
- load/store 组织更合理

### 2. 宽位安全加载几乎是通用增强项

优化版普遍会把加载逻辑改造成：

- `int4` 路径，对应 128-bit 宽 load
- `longlong2` 路径，对应 64-bit 宽 load
- `safe` 与 `direct` 双入口

本质上是在做两件事：

- 对齐且完整时尽量走宽 load
- 边界 tile 不完整时补零或走 fallback

这是一条通用规则：先把尾块处理从热路径上的零散判断，整理成”宽 load + 少量兜底”。

#### 2.1 ⚠️ 增大 BK 必须与 int4 宽 load 耦合

这是一条非常容易踩坑的硬规则：

**BK 从 16 增大到 32/64 时，`LOAD_VEC_A` 和 `LOAD_VEC_B` 同步翻倍。如果不把 scalar load 升级为 int4（128-bit），每个线程的 load 次数翻倍会直接抵消 BK 增大带来的 barrier 减少收益，甚至倒退。**

实测数据（shape `128_512_1124`）：

| 配置 | BK | load 方式 | LOAD_VEC | 每次 load | ratio vs cuBLAS |
|------|----|-----------|----------|-----------|-----------------|
| 基线 | 16 | scalar | 4 | 4×1bf16 | 7.10× |
| BK=32 scalar | 32 | scalar | 8 | 8×1bf16 | 2.88× ✅ |
| BK=64 scalar | 64 | scalar | 16 | 16×1bf16 | 5.91× ❌ 倒退 |
| **BK=64 int4** | **64** | **int4** | **8** | **1×int4 (8bf16)** | **1.44×** 🔥 |

规则：

- 当 `LOAD_VEC = BK / (THREADS_PER_BLOCK / BM)` ≥ 8 时，**必须**走 int4 宽 load
- A 侧 load 用 `load_global_a_int4_bf16`：一次 int4 加载 8 个 bf16（128-bit），带 16B 对齐检测
- B 侧 load 同理
- `LOAD_VEC` 不是越大越好：int4 一次覆盖 8 个 bf16，如果 `LOAD_VEC = 8`，则每个线程只需 1 条 int4 指令完成 load；`LOAD_VEC = 16` 则需要 2 条 int4 指令，效果反而不如控制 BK 使 `LOAD_VEC = 8`

换句话说：**调 BK 之前先算 `LOAD_VEC`，如果 ≥8 就必须上 int4；上了 int4 之后，BK 最佳值通常是让 `LOAD_VEC = 8`（恰好一次 int4 覆盖）的那个值。**

## 按 shape 特征归类

### 1. 极小矩阵

典型特征：

- `M/N/K` 都不大
- 一个 block 很容易覆盖大量有效工作
- kernel 更容易被启动、同步和调度开销主导

常见优化方向：

- 把 `THREADS_PER_BLOCK` 直接降到单 warp 或接近单 warp
- 把 `BLOCK_COL_WARPS` 压小，甚至到 1
- 适当增大 `BK`，减少 K-loop 次数
- 保留 MMA 主路径，但减少 block 内部组织复杂度

经验：

- 这类 shape 最大问题通常不是算力不足，而是“为了不多的工作开了太大的阵仗”。
- 因此先砍线程，再谈 tile。

实用规则：

- 如果测试发现增大 block 没有带来吞吐提升，反而让时延上升，优先尝试单 warp block。

### 2. 窄 N、深 K

典型特征：

- `N` 很窄，N 方向并行度天然不足
- `K` 很深，主要工作量沿 K 轴展开

常见优化方向：

- 把 `BLOCK_COL_WARPS` 压到 1 或较小值
- 把 block 做成“高而窄”
- 保持 `BN` 小，但提高 `BM`
- 评估 `Split-K`

经验：

- 当 `N` 太窄时，给 N 方向分配更多 warp 往往只会造成浪费。
- 真正该扩的不是 N 向并行，而是 K 向分摊能力。

实用规则：

- 如果 `N` 的 tile 宽度已经接近一个 MMA tile，却还有大量 K 工作没法并行消化，应优先怀疑需要 `Split-K`。

### 3. 浅 K 或单阶段可覆盖的 K

典型特征：

- `K` 不深
- 把 `BK` 拉大后，可以用较少轮数完成主循环
- 双缓冲的控制逻辑开始显得”重”

常见优化方向：

- 增大 `K_TILE_STEPS`
- 让 `BK = 32` 或 `64`
- 比较双缓冲与单缓冲
- 在某些场景下直接去掉 async pipeline 管理逻辑

经验：

- 不是所有 kernel 都需要深 pipeline。
- 如果一个更粗的 `BK` 已经能吃下主要工作，单缓冲可能更直接。

实用规则：

- `K` 较浅时，应把”更大的 `BK`”作为第一优先搜索项，而不是默认沿用双缓冲小步长。

### 3.5 深 K：增大 BK + int4 宽 load 是最优先组合

典型特征：

- `K` 深（如 ≥ 512），barrier 次数多，同步开销显著
- 默认 `BK = 16` 导致数十甚至上百次主循环迭代
- `__syncthreads()` 和 shared memory 访问模式成为瓶颈

常见优化方向：

- **优先把 `BK` 推到 32 或 64**（配合 int4 宽 load，见 §2.1）
- 保持 `WARP_TILE_M = 1, WARP_TILE_N = 1`（低寄存器压力，多 block 并行）
- 让 `K_TILE_STEPS = BK / WMMA_K`，使每个 barrier 内做多步 MMA
- `BLOCK_COL_WARPS = 2`，保持 64 block 的 grid 规模以保证 occupancy

经验：

- 深 K 场景下，barrier 次数是最大的敌人。BK 从 16→32→64 分别把 barrier 次数减半、再减半。
- 但 BK 增大后 `LOAD_VEC` 翻倍，**必须先上 int4 宽 load**（见 §2.1），否则 scalar load 次数翻倍会完全吃掉 barrier 减少的收益。
- 这是浅 K 和深 K 的关键区别：浅 K 只需要增大 BK 就能见效；深 K 必须 BK + int4 同时上。
- `WARP_TILE` 不建议超过 1×1：深 K 时每个 warp 的 accumulator 数多会加重寄存器压力，反而拖慢。

实用规则：

- 深 K shape 的最优先搜索顺序：**先上 int4 宽 load（§2.1），再把 BK 推到 LOAD_VEC=8 对应的最大值**。
- 以 `128_512_1124` 为例：256 threads, BM=32 → LOAD_VEC = BK / 8。BK=64 时 LOAD_VEC=8，恰好一次 int4 覆盖。最终 ratio 从 7.10× 降到 1.44×。

### 4. 中等偏大、但不极端的 shape

典型特征：

- `M/N/K` 都不算极端
- 但默认 256 线程不一定最优
- 通常不是单一维度决定问题，而是资源平衡问题

常见优化方向：

- 将 `THREADS_PER_BLOCK` 从 256 下调到 128 做对照
- 配合 `__launch_bounds__(128)`
- `BM/BN` 保持相对保守
- 必要时小幅增加 `BK`

经验：

- 这类 shape 往往不是“越大 block 越好”，而是需要在寄存器、shared memory、同步成本之间找更稳的折中。

实用规则：

- 初始调参时，`128 threads` 应与 `256 threads` 并列测试，而不是只把它当备选。

### 5. 宽 N

典型特征：

- `N` 很宽
- N 方向有充足并行度可吃
- 吞吐上限更容易受 N 向 tile 宽度和 B 侧访问模式影响

常见优化方向：

- 增加 `BLOCK_COL_WARPS`
- 增大 `BN`
- 让 `WARP_TILE_N` 或 `WARP_TILE_M` 至少一个大于 1
- 必要时提高总线程数到更大的 block

经验：

- 宽 N 场景通常更值得把资源投给 N 向吞吐，而不是只增加 M 向堆叠。
- 如果 N 足够宽，更多列 warp 往往比更深的 K 流水更直接见效。

实用规则：

- 当 N 很宽时，优先尝试更宽的 `BN` 和更多的 `BLOCK_COL_WARPS`。

### 6. 宽 tile 下的 shared memory 冲突

典型特征：

- tile 已经变宽
- B 侧 shared memory 访问高度规律
- profiler 或代码结构显示 B 访问可能发生 bank conflict

常见优化方向：

- 不是只加 `OFFSET`
- 而是对 B 单独加额外 skew
- 例如让 B 的 shared stride 大于 `BN + OFFSET`

经验：

- `OFFSET` 是通用 padding。
- `B_SKEW` 这类更激进的 stride 改写，通常只在宽 tile 和宽 N 方向下才值得引入。

实用规则：

- 如果已经扩大 `BN` 或列 warp 数，但 shared memory 效率仍不理想，优先检查 B 侧 stride 是否需要单独 skew。

### 7. A 侧复用强于 B 侧复用

典型特征：

- block 沿 M 方向展开较多
- A 片段被重复消费的价值高
- B 片段更像按步推进的输入流

常见优化方向：

- 先把多个 `K-step` 的 A fragments 预加载到寄存器
- 在 MMA 主循环里按步加载 B
- 减少 A 在 shared memory 上的重复读取

经验：

- 这是一种不对称优化：A 和 B 不再被完全同等对待。
- 适合“ A 更值得缓存，B 更值得流式推进”的场景。

实用规则：

- 如果 profiler 或代码分析显示 A 的复用显著更强，可以尝试“预加载 A、按步加载 B”的结构。

### 8. 什么时候考虑 Split-K

典型特征：

- `K` 深
- `N` 窄，导致每个 block 在 `M×N` 平面上的可并行工作有限
- 现有 grid 在 `x/y` 维度上不容易把机器喂满

常见优化方向：

- 增加 `grid.z`
- 沿 K 方向切 slice
- 每个 block 只处理部分 K 累加

经验：

- `Split-K` 不是通用优化，而是“平面并行度不够时”的补偿手段。

实用规则：

- 当 block 已经被压成窄 N 形态，但机器仍吃不满时，再评估 `Split-K`。

## 一份简化决策表

| Shape 特征 | 优先尝试 |
|------|------|
| 极小矩阵 | 降线程数、缩到单 warp、增大 `BK` 减少循环轮数 |
| 窄 `N` + 深 `K` | 减少列 warp、做高而窄的 block、评估 `Split-K` |
| 浅 `K` | 增大 `BK`、比较单缓冲与双缓冲 |
| **深 `K`** | **先上 int4 宽 load，再 BK 推到 LOAD_VEC=8 的最大值，保持 WARP_TILE=1×1** |
| 中等均衡 shape | 对比 `128` 与 `256` 线程，优先做资源平衡 |
| 宽 `N` | 增大 `BN`、增加列 warp、必要时增大 block |
| 宽 tile 后 shared memory 变差 | 检查 `OFFSET`，再评估 B 侧额外 skew |
| A 复用明显更强 | 预加载多个 A fragments，B 侧按步流式加载 |
| ⚠️ 增大 BK | **必须先上 int4 宽 load（§2.1），否则 LOAD_VEC 翻倍导致倒退** |

## 调参顺序建议

对于新 shape，建议按以下顺序试，而不是一开始就改太多结构：

1. `THREADS_PER_BLOCK`
2. `BLOCK_COL_WARPS`
3. `WARP_TILE_M/N`
4. `K_TILE_STEPS` / `BK`
5. `OFFSET`
6. `B_SKEW`
7. 单缓冲 / 双缓冲切换
8. `Split-K`
9. A/B 不对称预加载

## 限制

- 本文来自静态代码对比，总结的是“最终留下来的特化方向”。
- 它适合指导初始搜索空间，不等价于替代 profiling。
- 真实最优配置仍然要以具体 shape 的 trace 和 benchmark 为准。

