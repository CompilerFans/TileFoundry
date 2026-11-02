# Change Log

## 2026-05-13
- 初始化 Wiki，从 `raw/` 目录中的 mxmaca-performance-tuning-guide、文档和演示稿构建知识库
- **核心页面 (10)**:
  - `getting-started.md` — 环境搭建与第一个 Kernel (Vector Add)
  - `c500-architecture.md` — C500 芯片架构与存储子系统
  - `kernel-reduction.md` — Kernel 编程入门: Reduction 渐进优化
  - `kernel-sgemm.md` — SGEMM 性能建模与优化完整链路
  - `kernel-optimization.md` — 优化 Checklist & 最佳实践
  - `profiling-tools.md` — 性能分析工具链
  - `host-optimization.md` — Host 代码优化 (施工中)
  - `tensor-hgemm.md` — 张量编程 HGEMM (施工中)
  - `hw-limitations.md` — C500 软硬件限制
  - `compiler-env-vars.md` — Compiler 参数 & 环境变量 (施工中)
- **补充页面 (3)**:
  - `cuda-migration.md` — CUDA 应用迁移指南 (从 docx 提取)
  - `operator-optimization.md` — 算子优化实战案例 (从 docx 提取)
  - `glossary.md` — 术语速查表
- **索引**: `index.md` — 分级阅读路径
- 所有页面均已建立交叉引用链接

## 2026-05-13 (更新)
- **全面重写 `operator-optimization.md`**: 从 10 个算子扩展到覆盖全部 62 类 PPL 算子 + 29 类 Torch 算子 (共 658 Kernels)
  - 新增通用优化模式速查表 (8 大共性模式)
  - 内存操作: Concat, Transpose, Pad, Slice, Gather, Split, Expand 等 14 类算子详解
  - 算术运算: Arithmetic, Fused Arithmetic, Bitwise, Einsum 共 4 类
  - 激活函数: Swish, ReLU/LeakyReLU, GELU/QuickGELU 等 14 类一元激活
  - 池化操作: Max/Average/Global Average Pooling 含消除条件 Load 优化
  - 归一化: LayerNorm, GroupNorm, FusedAddLayerNorm, BatchNorm Backward
  - 图像缩放: Resize (双线性/最近邻, NHWC/NCHW, int8/float)
  - Reduce 与 Softmax: Warp Shuffle 归约, 三步法 Softmax, 多维度特化
  - 数据格式转换: CvtType, CvtFormatType, CvtTypeTensor, Reformat 共 97 Kernels
  - Torch CUDA Loops: Copy/Arity0~5/Multiout/Highdim 共 146 Kernels
  - Torch 索引/Scatter/Gather/UpSample/Dropout 等
  - 每个算子含: 功能描述 + 优化技术 + 使用条件表 + 代码示例
- **重写 `kernel-catalog.md`**: 改为按算子类型组织的完整索引表, 每个算子注明 Kernels 数量和核心优化技术，链接到 operator-optimization.md
- **拆分算子文档**: 将 operator-optimization.md (846行) 拆分为 19 个独立文件，按算子名检索:
  - PPL: `operator-concat.md`, `operator-transpose.md`, `operator-pad.md`, `operator-slice.md`, `operator-gather.md`, `operator-split-expand.md`, `operator-arithmetic.md`, `operator-activations.md`, `operator-pooling.md`, `operator-resize.md`, `operator-normalization.md`, `operator-reduce.md`, `operator-softmax.md`, `operator-reformat.md`, `operator-other.md`
  - Torch: `torch-cudaloops.md`, `torch-index-scatter.md`, `torch-normalization-softmax.md`, `torch-other.md`
  - `operator-optimization.md` 改为索引页链接到所有独立文件

## 2026-05-13 (补充 PPTX/PDF 内容)
- **从 5 个 PPTX 提取内容创建/补充页面**:
  - `mxmaca-language-compiler.md` — MXMACA 语言特性、编译器架构、PTX Rejuvenator (来自 pptx-ngc-operator)
  - `gemm-optimization.md` — GEMM 优化完整指南: MMA 指令、Global/Shared Memory 优化、BSM/GVM Buffer、Split-K、McSim (来自 pptx-gemm-opt/mcsim/ext)
  - `mxmaca-programming-guide.md` — 官方编程指南性能相关要点: 编译器优化提示、Launch Bounds、Warp Shuffle/Vote/Match/Matrix、Cooperative Groups (来自 PDF)
- **补充已有页面**:
  - `c500-architecture.md` — 新增 C500 vs A100 架构对比、AP 指令发射能力、术语映射表 (来自 pptx-ngc-operator)
  - `profiling-tools.md` — 大幅扩充: mcTracer/mcProfiler/Cycle Trace 详细安装与使用指南、工具选择决策流程 (来自 pptx-profiling-tools 65 页)
  - `kernel-optimization.md` — 新增三大优化支柱框架: 最大化利用率/内存吞吐量/指令吞吐量、GVM Buffer 优化、BSM 访存合并、C500 Wave=64 Bank Conflict 特化、控制流/同步优化 (来自 pptx-ngc-operator)
- **更新索引**: `index.md` 阅读路径新增 3 个页面

## 2026-05-13 (速查卡)
- **新建 `SUMMARY.md`**: Agent 优先速查卡，浓缩关键参数、8 大优化模式、常见问题→页面映射、实战工作流

## 2026-05-13 (Agent 优化)
- **新建 `CLAUDE.md`**: 项目根目录，告诉 agent wiki 结构和使用方式 (先读 SUMMARY.md → 按需展开 → 代码在 code/)
- **每页添加 TL;DR**: 32 个页面顶部添加 `<!-- tl;dr: ... -->` HTML 注释，agent 读第一行即可判断是否展开
- 跳过 SUMMARY.md、index.md、log.md (已有不同用途)

## 待办
- [x] Agent 消费优化 (TL;DR + CLAUDE.md)
- [ ] Host 代码性能优化章节完成
- [ ] 张量编程 HGEMM 章节完成
- [ ] Compiler 参数和环境变量章节完善

## 2026-05-13 (清理)
- **删除无关页面**: `cuda-migration.md` (CUDA 迁移，非优化)、`host-optimization.md` (Host Stream/Graph，非算子优化)
- **删除空 stub**: `tensor-hgemm.md`、`compiler-env-vars.md` (无实质内容)
- 更新 `index.md` 阅读路径编号
- 清理所有交叉引用链接

## 2026-05-13 (补充 算子优化.docx + 代码文件)
- **从 `算子优化.docx` 提取内容补充**:
  - `hw-limitations.md` — 新增 C500 寄存器限制、线程吞吐量分析、5 种 Private Memory 消除方法
  - `kernel-optimization.md` — 新增实战优化工作流 (4 步端到端流程)、DivModFast 完整实现代码
  - `operator-pooling.md` — 新增 Average Pooling 原始实现分析、TI/TL 策略对比、Max vs Avg Pooling 优化思路差异
  - `operator-activations.md` — 新增 ReLU zero_point 特化优化 (跳过 int8↔float 转换, 6 倍提升)、_int82float 除法优化
- **拷贝代码文件**: `case/` (43 文件) + `microbenchmark/` (62 文件) → `wiki/code/` (共 105 文件)
- **更新索引**: `index.md` 代码路径更新
