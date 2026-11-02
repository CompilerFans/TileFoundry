# CuTe GEMM 结构化指南

## 核心原则

CuTe 的价值不是自动生成最快 kernel，而是把 GEMM 的 shape、stride、layout、partition、copy、compute 和 predication 变成可检查的结构。

使用 CuTe 后，代码里应该只有一套坐标来源：global tensor -> CTA tile -> thread / wave partition -> register fragment -> writeback。不要一边用 CuTe 表达 tile，一边在旁边手写另一套 `threadIdx` / pointer offset 逻辑。

## 最小可用 CuTe 工作流

一个最小可用的 CuTe GEMM 流程通常是：

1. 用 `cute::Tensor` 包装 global memory
2. 定义 CTA tiler
3. 用 `local_tile` 提取 CTA-local 的 `A/B/C` tiles
4. 定义 shared-memory layouts
5. 用 `local_partition` 划分线程工作
6. 在 K-loop 中执行 `cute::copy`
7. 用 `cute::gemm` 或等价 outer-product 在寄存器片段上计算
8. 带 predication 地写回边界 micro-tile

这对应“先用结构化 tensor / layout / partition 表达教学版 register-tiled GEMM”的路线。

## `sgemm_2` 往前推进了什么

下一阶段通常会引入：

- `TiledCopy`
- `TiledMMA`
- 更好的 shared-memory layout
- 用 padding 或 swizzle 避免 bank conflict

也就是说，`sgemm_2` 更像是从“教学版 register-tiled baseline”走向“更像库内核的结构化版本”。

## 什么时候引入 CuTe

适合引入 CuTe 的时机：

- 已经有正确的 CTA-tiled baseline
- copy/layout 逻辑开始变得难读难改
- 需要系统表达 CTA tile、thread tile、shared layout、register fragment
- 需要从手写主循环迁到 `TiledCopy` / `TiledMMA`

不适合把 CuTe 当作第一步的情况：

- naive kernel 还没完成基本分块
- shared/register 复用路径还没想清楚
- 当前主要问题还是正确性或边界处理

## CuTe 设计检查表

设计一个 CuTe GEMM 时，至少显式回答下面问题：

1. global tensors `A/B/C` 的 shape 和 stride 是什么
2. CTA tile `BM/BN/BK` 是多少
3. shared-memory 中 `A/B` 的 layout 是什么
4. thread 或 wave 如何分工
5. 每个线程持有的 register fragment 是什么
6. copy 用 `local_partition` 还是 `TiledCopy`
7. compute 用 outer-product、`cute::gemm` 还是 `TiledMMA`
8. 边界 tile 如何 predication

只要这些问题里有一项答不清，说明 CuTe 结构还没收敛。

## 落地方法

### 1. 先固定 logical GEMM 语义

先写清楚矩阵语义，再写 CuTe：

- A/B/C 的 logical shape 和 stride
- A/B 是否转置或等价转置访问
- leading dimension 是否等于 logical 列数
- batch stride 是否和单个矩阵范围重叠
- accumulator、输出 dtype、`alpha/beta` 和 epilogue

如果这些语义不清楚，`local_tile` 后面的坐标通常会越改越乱。

### 2. 用 `local_tile` 固定 CTA 视图

每个 CTA 应该拿到明确的 `A[BM, BK]`、`B[BN, BK]`、`C[BM, BN]` 视图。建议把 CTA tile 坐标命名成 `cta_m`、`cta_n`、`cta_k`，不要直接把 block id 散落在 pointer 算术里。

检查点：

- `BM/BN/BK` 和 K-loop 步长一致
- A/B 的 K 维 tile 使用同一个 `cta_k`
- C tile 只由 `cta_m/cta_n` 决定
- 边界 tile 的 predication 不改变内部 tile 形状

### 3. 用 shared layout 承接读取模式

shared layout 要服务两个方向：global 写入 shared 的连续性，以及后续从 shared 读入 register fragment 的冲突情况。

实践顺序：

1. 先做最朴素 layout，确认正确性。
2. 再检查 A/B 两个 operand 的读取方向是否不同。
3. 分别为 A/B 决定 padding、swizzle、transpose-on-load 或 transpose-in-shared。
4. 每次 layout 改动后，同时跑边界 shape 和性能 shape。

不要为了让写入路径更连续，牺牲后续主循环读取，反之亦然。

### 4. `local_partition` 先表达所有权

在引入 `TiledCopy` 前，先让 `local_partition` 清楚回答：

- 每个线程负责哪些 global 元素
- 每个线程写哪些 shared 元素
- 每个线程持有哪些 accumulator fragment
- wave 内相邻线程是否访问连续或规则地址

如果 partition 的结果只能靠脑补，先不要继续加 pipeline 或专用矩阵路径。

### 5. `TiledCopy` 只在 copy 路径稳定后引入

`TiledCopy` 适合把已经明确的 copy 模式固化下来，不适合用来掩盖未想清楚的 layout。

使用技巧：

- A/B 可以有不同的 `TiledCopy`，不要强行共用。
- vector width 必须跟对齐、边界 predication 和寄存器压力一起看。
- 尾部 tile 优先用 predicate 保护，不要让向量化读越界。
- global -> shared 和 shared -> register 是两条 copy 路径，分别检查。
- 改 `TiledCopy` 后复测 transaction 质量和 shared bank conflict。

### 6. `TiledMMA` 或专用矩阵路径要先验能力

只有确认当前 MXMACA 头文件、编译器、库或本地样例暴露了对应 primitive，才把 `TiledMMA` 当作性能路径。否则先保留 outer-product / `cute::gemm` 风格的标量 FMA baseline。

切换前必须明确：

- operand fragment shape
- accumulator fragment shape
- A/B shared layout 是否能被 compute primitive 直接消费
- accumulator 初始化和 K-loop 累加语义
- epilogue 是否仍能正确处理边界、cast、`alpha/beta` 和融合逻辑

### 7. Pipeline 先加 stage 维度，再加异步语义

双缓冲的第一步不是换 API，而是让 shared tensor 多一个 stage 维度，例如 `[stage, BM, BK]` 和 `[stage, BN, BK]`。

检查点：

- stage index 和 `cta_k` 不混用
- compute stage 读的是已经填好的 shared tile
- 下一次 copy 不覆盖仍在使用的 stage
- 每个 wait / sync 都对应一个真实的数据可见性或 buffer reuse 需求

如果同步关系说不清，先退回单 stage 正确版本。

### 8. Epilogue 不要最后才补

GEMM 主循环快不代表整体快。CuTe 结构里也要提前规划写回：

- C store 是否 coalesced
- `alpha/beta` 是否改变读 C 的需求
- bias、activation、scale 等融合是否增加寄存器压力
- accumulator 到输出 dtype 的 cast 是否和参考结果一致
- 边界 tile 是否只写合法 C 元素

## 常用技巧

- 用 `BM/BN/BK`、`TM/TN`、`CTA_M/CTA_N/CTA_K` 这类稳定名字，避免魔法数字。
- 为 A/B/C 分别画出 shape/stride，不要假设三个矩阵同 layout。
- 优先用编译期常量表达 tile shape；运行期变量只保留在 problem shape 和边界判断上。
- 每次改 layout 后跑非整除 shape，例如 `M=BM+7`、`N=BN+13`、`K=BK+5`。
- 使用非单位 leading dimension 做正确性测试，能更快暴露 stride 错误。
- 对小 shape 做逐元素 diff，对大 shape 看 max error / relative error / 是否存在整行整列错位。
- review 时要求输出一张 “global tile -> shared tile -> register fragment -> C writeback” 对照表。
- CuTe 代码变慢时，先看 layout 和 partition 是否引入了额外搬运，再看寄存器压力和 occupancy。

## 常见陷阱

- `local_tile` 的 logical 坐标正确，但底层 stride 仍按 contiguous 假设写死。
- A/B 共享同一个 copy partition，实际其中一个 operand 访问方向很差。
- vectorized copy 在完整 tile 上正确，边界 tile 越界或写入脏值。
- shared padding 只修了 A，B 的读取路径仍有 bank conflict。
- accumulator fragment 形状改变后，C 写回映射没有同步修改。
- pipeline 多 stage 后，stage 切换和 K-loop index 混在一起。
- 用 CuTe 包装了旧代码，但旧的 pointer offset 仍在决定真实访问。

## 什么时候继续手写 mainloop

继续手写 CuTe mainloop 的场景：

- 还在频繁改 tile 参数
- 还在修 copy / layout 问题
- 需要自定义 epilogue 或未来 fusion
- 需要透明地观察和调试性能

## 什么时候转向更高层 mctlass 或 mcBLAS GEMM

更适合转向平台库或 device-level GEMM 的场景：

- 目标是快速集成，不是教学或研究 kernel
- 当前重点已经是核对当前 SDK 暴露的 mctlass/CuTe MMA 路径
- epilogue 很简单
- 你需要稳定组装好的 kernel，而不是持续演化的实验结构

## 推荐推进顺序

### 面向标量 FMA baseline

1. block tiling + shared memory
2. register micro-tiling
3. vectorized global/shared copy
4. bank-conflict cleanup
5. double buffering
6. `TiledCopy` / `TiledMMA`

### 面向最终专用矩阵计算路径

1. 稳定的 vectorized copy
2. 稳定的 shared-memory layout
3. 成形的 staged pipeline
4. fragment / instruction mapping
5. 决定是继续手写专用矩阵计算路径，还是切到 device GEMM

## MetaX / MXMACA 注意点

- 线程映射复杂起来后，始终带着 `wave64` 假设去思考
- shared-memory layout 是一等设计变量，不要等到最后才处理
- 每次结构性修改都先验证正确性，再看大矩阵吞吐和 shape 稳定性
- 只有在 MXMACA 提供对应 primitive 时，才采用相应的 CuTe 风格结构
