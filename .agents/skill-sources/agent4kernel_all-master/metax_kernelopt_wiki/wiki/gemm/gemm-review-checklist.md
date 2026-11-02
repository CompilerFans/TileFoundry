# GEMM 代码评审检查清单

做 GEMM code review 时，优先找结构性风险、性能上限风险和验证缺口，不要先纠结 launch 参数和编译器微调。

## 1. 目标与对比口径

- 这是教学版 baseline、生产版 kernel，还是准备逼近 mcBLAS/cuBLAS 的版本
- 对比对象是否用了不同的 math path，比如 tensor/MMA 指令
- 测试是否覆盖大方阵、tall-skinny、wide-skinny、large-K，而不是只测单一 shape

## 2. 正确性与边界

- `M/N/K` 不是 tile 整数倍时，边界 predication 是否正确
- leading dimension、stride、transpose 语义是否一致
- batched / strided-batched 的 batch stride 是否可能越界
- shared-memory 与寄存器累加结果写回时，是否存在错位或重复写
- `alpha/beta`、bias、epilogue 融合逻辑是否改变了数值语义

## 3. Global-memory 路径

- A/B/C 读写是否 coalesced
- 是否存在明显跨大 stride 的坏访问模式
- 向量化 load/store 是否真的满足对齐要求
- 是否为了更宽向量宽度，引入了 partial transaction 或额外寄存器压力

## 4. Shared-memory 设计

- staging 是否真的带来了跨线程复用，而不是只多一次搬运
- `A/B` 的 shared layout 是否容易触发 bank conflict
- 是否使用了 padding、swizzle、transpose-in-shared 等解冲突手段
- shared footprint 是否已经明显压低并发 block 数

## 5. 寄存器与线程级分块

- 每线程持有的 `TM x TN` 输出 tile 是否合理
- micro-tile 是否过大，容易 spill
- 临时数组、复杂 struct、动态索引是否显著抬高寄存器压力
- unroll 是否引起明显寄存器膨胀

## 6. 主循环与流水线

- 主循环是否形成明确的 `load -> compute -> next load` 结构
- async copy 是否满足平台要求，而不是"名为异步，实为同步"
- 是否每个 `BK` 步都强同步，导致 latency hiding 很弱
- `BK` 是否太小，无法摊薄同步与调度开销

## 7. CuTe 结构表达

- 全局 tensor、CTA tile、shared layout、thread partition、register fragment 是否都显式可见
- `local_tile`、`local_partition`、`TiledCopy`、`TiledMMA` 的角色是否清楚
- 用了 CuTe 之后，结构是否真的更清晰，而不是只包了一层新 API

## 8. 调度与并行度

- 输出 tile 总数是否足够覆盖所有 AP
- 是否某些 shape 下 tile 数天然偏少
- large-K 情况是否适合 split-K
- grouped 或不规则任务下，是否应考虑 persistent kernel

## 9. MXMACA 特有风险

- 是否把 warp 写死成 32
- wave 协作是否按 `warpSize` / `tiled_partition<64>` 设计
- `memcpy_async` 是否满足 `global -> shared` 与对齐条件
- 是否错误假设 shared-memory bank width 可以切换
- 是否直接照搬 H100/CUDA 特有 primitive 或调度假设

## 10. 评审输出顺序

建议把 review 结论按下面顺序写：

1. 正确性风险
2. 会直接卡住性能上限的结构问题
3. 次一级的访存或流水问题
4. 可以延后处理的微调项
5. 缺失的测试或基准
