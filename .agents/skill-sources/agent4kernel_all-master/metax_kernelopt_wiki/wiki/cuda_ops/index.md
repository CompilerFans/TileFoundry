# CUDA Ops 索引

<!-- tl;dr: 通用算子优化全量入口 — 通用优化策略、Roofline方法论、PPL 15类算子、maca_operator_skill 算子技能文件、经典案例 -->

C500 GPU 通用算子优化资料，覆盖内存访问、Reduction、Norm、Softmax、Elementwise 等。

## 通用优化策略

| 文件 | 摘要 |
|------|------|
| [kernel-optimization.md](kernel-optimization.md) | 优化 Checklist：Occupancy 公式、DivModFast（~5 vs ~20 指令）、Wave=64 Bank Conflict 规则、GVM/BSM Buffer 限制、向量化访存（float4/uint64）、线程粗化、Warp 特化、4步实战工作流 |
| [roofline-methodology.md](roofline-methodology.md) | Roofline 驱动优化循环：Profile → 计算 Gap → 识别瓶颈 → 最小可验证优化 → 验证性能和正确性 |
| [operator-optimization.md](operator-optimization.md) | 算子专题导航索引：PPL 19 类 + Torch 4 类算子优化页面入口 |

## 算子技能文件（maca_operator_skill）

| 文件 | 摘要 |
|------|------|
| [elementwise.md](elementwise.md) | Elementwise 算子技能：每输出独立计算，uint64 向量化 + float4 |
| [reduction.md](reduction.md) | Reduction 算子技能：维度规约，Warp Shuffle + SM 层次化归约 |
| [layernorm.md](layernorm.md) | LayerNorm 算子技能：行/最后维度归一化，VPT + Block Reduction |
| [softmax.md](softmax.md) | Softmax 算子技能：三步法（max→exp+sum→normalize），Warp Shuffle |
| [relu_float4_grid_opt.md](relu_float4_grid_opt.md) | ReLU float4 + grid 优化实战案例（case_id: 20260522_relu_001） |

## PPL 算子优化页面

### 内存操作类
| 文件 | 摘要（kernel 数量 · 核心技术） |
|------|------|
| [operator-concat.md](operator-concat.md) | 20 kernels · float4/uint64 + DivModFast + thread_capacity变体 |
| [operator-transpose.md](operator-transpose.md) | 19 kernels · SM Tiling + DIM+1 padding消除 Bank Conflict |
| [operator-pad.md](operator-pad.md) | 6 kernels · SM ping-pong buffer + Warp行处理 |
| [operator-slice.md](operator-slice.md) | 10 kernels · float2/float4 + 3D Grid + stride特化 |
| [operator-reformat.md](operator-reformat.md) | 97 kernels · uint64类型转换 + SM Tiling格式转换 |
| [operator-gather.md](operator-gather.md) | 11 kernels · SM批量加载 + DivModFast坐标变换 |
| [operator-split-expand.md](operator-split-expand.md) | 12 kernels · SM中间buffer + FusedSplit(Split+Sigmoid+Mul) |

### 算术与激活
| 文件 | 摘要 |
|------|------|
| [operator-arithmetic.md](operator-arithmetic.md) | 45 kernels · float4 + Host预计算scale + first_shorter双kernel |
| [operator-activations.md](operator-activations.md) | 48 kernels · uint64向量化(8×int8) + __builtin_expf + rcpf |

### NN 常用算子
| 文件 | 摘要 |
|------|------|
| [operator-pooling.md](operator-pooling.md) | 43 kernels · 消除条件Load + 模板特化 + DivModFast三坐标 |
| [operator-normalization.md](operator-normalization.md) | 53 kernels · VPT+BlockReduce + FusedAddLayerNorm + 激活融合 |
| [operator-resize.md](operator-resize.md) | 39 kernels · SM Tiling缓存输入tile + 通道维线程粗化(16ch/线程) |
| [operator-reduce.md](operator-reduce.md) | 17 kernels · Global→SM→无分歧→无BC→粗化→Shuffle，C500用64位mask |
| [operator-softmax.md](operator-softmax.md) | 22 kernels · 三步法 + VPT + Warp Shuffle + Persistent Softmax |

### 其他
| 文件 | 摘要 |
|------|------|
| [operator-other.md](operator-other.md) | 28 kernels · TopK/TriLu/CumSum/SplitActivation/Conv FP16/BGEMM等 |

## 快速查询

- **内存太慢** → `kernel-optimization.md` Memory Coalescing / 向量化访存
- **Reduction 算子** → `operator-reduce.md` + `reduction.md`
- **LayerNorm/GroupNorm** → `operator-normalization.md` + `layernorm.md`
- **Softmax** → `operator-softmax.md` + `softmax.md`
- **Elementwise 通用** → `elementwise.md` + `operator-activations.md`
- **Roofline 分析** → `roofline-methodology.md`
