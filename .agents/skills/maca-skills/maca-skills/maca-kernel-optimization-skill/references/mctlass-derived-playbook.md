# 从 mcTlass 提炼的可复用 Kernel 优化方法

本参考基于 mcTlass commit `94d1e4f1f4deb77755c86088a31385fddb544caf` 的静态源码分析。它沉淀的是“如何组织一个高性能 MXMACA kernel”的方法，不是 mcTlass API 文档，也不是把库实现复制到其他项目的指令。文中的具体 tile、stage、阈值和 builtin 都是案例证据；迁移到别的算子、SDK 或架构前必须重新核对语义并 benchmark。

## 1. 先建立实现地图

mcTlass 把一个算子分成几层，每层拥有不同的性能控制点：

| 层 | 当前源码证据 | 可迁移的问题 | 不应直接复制 |
|---|---|---|---|
| layout / tensor | `include/cute/layout.hpp`、`include/cute/tensor.hpp`、`gemm_demo/cute_gemm_NT_xcore1500.h` | 逻辑坐标到物理地址、tile 和线程分工是否一致 | 某个 `Swizzle<...>` 参数 |
| MMA atom | `include/cute/arch/mma_sm80.hpp:108`、`include/cute/atom/mma_traits_sm80.hpp:122` | 指令形状、输入 fragment、累加类型、lane 所有权 | CUDA SM atom、未经核实的 warp 宽度 |
| threadblock mainloop | `include/mctlass/gemm/threadblock/maca_mma_multistage/` | tile、wave 排布、global/shared/register 数据流、stage 生命周期 | 某个 `128x128x256` 作为通用最优 |
| device/kernel | `include/mctlass/gemm/kernel/maca_gemm_universal.h:364` | grid、batch、尾块、epilogue 与 shared storage 生命周期 | host selector 或库的启发式阈值 |
| 特化路径 | `include/mctlass/arch/maca_memory.h`、`include/mctlass/gemm/threadblock/maca_mma_multistage/maca_mma_multistage_i8_tn_128x128x256.h` | BSM、predication、寄存器排程和架构分叉 | 只凭源码名字推断生成指令或收益 |
| 显式卷积/融合 | `convolution/flexgemm_128x128x64_stage2_fp16_nhwc_fwd.hpp`、`include/mctlass/conv/kernel/default_conv2d_fprop.h` | 逻辑坐标变换、边界 mask、空间复用和激活融合 | 把卷积的 padding/stride/dilation 当成普通 GEMM 尾块 |

分析任何目标 kernel 时先填这张图：

```text
输入坐标/stride -> wave 内 lane 映射 -> global transaction
                 -> staging buffer / shared layout
                 -> register fragment -> MMA/FMA/reduction
                 -> accumulator ownership -> epilogue/store
```

如果其中一个箭头没有明确的地址、生命周期或所有权，先补静态分析和小规模 correctness，再做参数搜索。

## 2. 线程、tile 与 MMA 的共同设计

### 2.1 64-lane 是当前案例的约束，不是跨架构常量

`MMA_Traits<MACA_...>` 使用 `ThrID = Layout<_64>`；多个 mcTlass kernel 通过 `threadIdx.x / 64` 和 `% 64` 得到 wave/lane。该信息说明 fragment 映射和归约协议依赖 64-lane。迁移时从目标 SDK、编译宏和实际生成代码确认 wave 宽度；不要把 CUDA 的 32-lane shuffle、全 mask 或 warp-level reduction 直接移植。

### 2.2 先定所有权，再定参数

对一个 tile，明确：

```text
CTA tile = (BM, BN, BK)
wave grid = (waves_m, waves_n)
每个 wave 的 MMA 子块 = (BM / waves_m, BN / waves_n)
每线程 accumulator 元素 = 输出所有权 / 线程数
每线程 A/B fragment = atom 输入布局要求
```

例如 `GemmConfig` 中的 4-wave 案例采用 `waves_m=2, waves_n=2`，并把 128x128 输出分给四个 wave；MMA atom 本身是 16x16x16，fragment layout 再把 64 个 lane 映射到四个输出值。该结构可迁移为“wave 排布要和输出复用、store 连续性、shared 读取方向共同选择”，不能迁移为固定的 2x2。

### 2.3 MMA 输入与 shared layout 必须成对验证

`partition_fragment_A/B` 只产生寄存器布局；实际数据还要通过匹配的 shared→register copy 装入。验证顺序应是：

1. 用单位矩阵、单个非零坐标和非对称值确认 global 坐标。
2. 记录 shared writer 的 lane→地址和 MMA reader 的 lane→地址。
3. 检查 fragment 中的 K 顺序是否与 atom 要求一致。
4. 检查 accumulator 到输出的重排和 store 所有权。

“global 地址读对了”不等于 MMA 结果对了；转置、swizzle、byte permutation 和 atom layout 任意一处不匹配都会造成系统性错位。

## 3. 访存路径：先宽度合法，再谈宽度收益

### 3.1 128-bit 访问是一个契约

`maca_memory.h` 对 4/8/16-byte load/store 提供 predicated builtin，`maca_mma_multistage_i8_tn_128x128x256.h` 用 b128 BSM load 把 A/B 直接搬进 shared。可迁移的原则是：

- 访问宽度、真实基址、stride、offset、allocation span 和尾部 predicate 必须一起满足；仅检查首元素越界不够。
- 对齐主路径与 scalar/较窄尾路径分开；不要为了向量化把非对齐输入强行 reinterpret_cast。
- predicate 的无效值必须是该计算的 identity。sum/MMA 通常是 0，但 max、argmax、量化偏置和特殊值要按契约定义。
- 源码中的 vector 类型、`#pragma unroll` 或 C++ 赋值不证明生成了宽 load；检查生成代码、事务数和寄存器。

### 3.2 BSM 直传要用生产者-消费者模型分析

BSM（global-to-shared）可以减少寄存器中转，但不是免费的异步 copy。对每个 tile 记录：

```text
producer: 哪些 lane 发起 BSM
completion: 哪个 gvm/bsm 计数或 wait 表示完成
visibility: 哪个 barrier 让读者看见 shared 写入
consumer: 哪些 lane 从哪个 stage 读取
reuse: 何时允许覆盖该 stage
```

当前 mcTlass 有两种不能混淆的实现：

- CuTe `MACA_CP_ASYNC_CACHEGLOBAL` 的 `copy` 在 `include/cute/arch/copy_sm80.hpp:102-121` 是普通 C++ 赋值，`cp_async_fence/wait` 在 `:126-149` 为空实现；它不能单独证明硬件异步重叠。
- 手写特化路径调用 `__builtin_mxc_ldg_*_bsm_predicator`，再用 `arrive_gvmcnt/arrive_bsmcnt` 和 `__builtin_mxc_barrier_inst`（如 `include/mctlass/gemm/threadblock/maca_mma_multistage/maca_mma_multistage_i8_tn_128x128x256.h:163-189`）。其等待计数、屏障和参与线程必须按当前 SDK 文档验证。

因此，迁移时不要把 `cp_async` 名字、空 wait 或某个 `arrive` 数值当成语义；先确认 backend 的实际生成代码和官方同步规则。

## 4. Shared layout、swizzle 与转置加载

mcTlass 的 TN/NT CuTe 配置展示了一个重要事实：A/B 的 global 连续方向与 MMA 的 shared 读取方向可能不同，因此写入 layout 和读取 layout 需要联动设计。`GemmConfig` 中为不同转置方向使用不同的 shared layout；xcore1500 路径还使用 `MACA_LDS_TRANS_4X16`，其实现受 `__MACA_ARCH__ == 1500 || 1600` 限制。

迁移步骤：

1. 画出 global→shared writer 和 shared→register reader 的二维地址表。
2. 以目标架构的 4-byte bank 配置和实际指令宽度计算 bank 访问；先测无 swizzle、padding，再测 swizzle。
3. 若使用转置加载，确认目标架构支持对应 builtin，并测量转置收益是否超过指令/同步成本。
4. 对每个 layout 运行单位坐标和边界测试；swizzle 只改地址映射，不应改变逻辑坐标。

Swizzle 参数是由 tile、元素大小、MMA reader 和 bank 映射共同决定的。mcTlass 的 `Swizzle<2,4,2>`、`Swizzle<3,3,3>` 等只能作为候选，不是硬件普适公式。

## 5. 流水线与 buffer 生命周期

### 5.1 stage 的含义必须先定义

有的实现把 stage 作为完整 K tile 的双缓冲，有的实现把一个大 K tile 拆成多个 16/32-K 子阶段。INT8 特化 `128x128x256` 的 `kStage=4` 仍以 `kABSize * 2` 计算 shared A/B 空间（约 64 KiB 的两份 128x256 byte tile），四阶段是加载/寄存器/计算的时间排程，不是四份完整 256-K tile。计算 shared 预算时按同时存活的实际字节数，而不是简单乘模板参数。

### 5.2 用四状态表审查每个 stage

| 状态 | 进入条件 | 禁止事项 |
|---|---|---|
| 可填充 | 前一轮所有消费者已结束 | 覆盖仍被读的 shared |
| 填充中 | copy 已发出但未完成 | reader 提前读取 |
| 可读取 | completion + 可见性屏障成立 | producer 覆盖 |
| 可复用 | 所有 reader 完成 | 把局部 wait 当成全 block 同步 |

主循环可以交错 `MMA -> 下一 stage BSM -> LDS -> MMA`，但每次交错都要注明它释放了哪条依赖链，以及是否增加寄存器 live range。没有 profiler 证据前，不因“stage 越深越能隐藏延迟”而加深 stage。

### 5.3 prologue/drain 是短 K 的关键

长 K 可能摊薄首尾等待；短 K 可能由首个 load、barrier、fragment 重排和 epilogue 主导。至少比较：单 buffer、双 buffer、目标 stage；分别报告 K 足够大和 K 很短的结果。最后一个 tile 的 prefetch、无效 lane、shared 覆盖和 epilogue 复用必须单独验证。

## 6. 寄存器、shared 与输出 epilogue

### 6.1 逻辑 accumulator 不等于编译后寄存器数

`AccumType accum[MMA_M][MMA_N]` 或 CuTe `acc_C` 只说明逻辑输出数量；临时地址、加载 fragment、scale、重排 buffer 和 unroll 都会改变编译后的寄存器。使用编译器资源报告/Kernel Doctor 和生成代码确认：

- register/private memory 是否跨过 occupancy 阶梯
- 大局部数组是否被地址化或 spill
- stage 深度是否延长 fragment live range
- epilogue 融合是否增加峰值资源

优先缩短生命周期、静态化索引、缩小 per-thread 输出或拆分 epilogue，再尝试 register cap；cap 把寄存器压力转成 spill 的风险很高。

### 6.2 复用已结束的 shared

`MacaGemmUniversal` 用 union 复用 main loop 和 epilogue 的 shared storage（`include/mctlass/gemm/kernel/maca_gemm_universal.h:363-367`）。这是可迁移的生命周期优化：只有当主循环所有 shared/BSM reader 已完成、epilogue 不再触碰旧数据时才可复用。复用前应有明确的 wait/barrier 和最后消费者记录；不能因为两个数组大小相同就重叠。

### 6.3 epilogue 可能吞掉主循环收益

mcTlass 的 direct-store epilogue 将 scale、bias、zero-point、类型转换和 predicated store 合并；`MacaLinearCombinationScale` 明确了转换、缩放、bias 的顺序。迁移时逐项记录：

```text
accumulator dtype -> zero-point correction -> scale/bias -> activation -> output dtype/store
```

beta=0、bias 轴、量化 scale 粒度、尾块 mask、NaN/Inf 和中间舍入都属于数学契约。只测 MMA kernel 或把后处理时间排除在 benchmark 外，不能证明融合值得保留。

## 7. shape 特化、grouped 与 MoE 调度

### 7.1 特化谓词要覆盖完整合法域

mcTlass 用大量 `enable_if` 选择 `(tile, layout, dtype, architecture)` 特化，并在 host `can_implement` 检查维度对齐。可迁移的 selector 结构是：

```text
if dtype/layout/stride/alignment/shape/arch 满足完整谓词:
    使用特化主路径
else:
    使用正确的 masked/scalar/fallback 路径
```

谓词不能只检查 `M/N/K` 整除；还要检查地址对齐、leading dimension、alias、batch stride、尾块和 math mode。每个特化都要有相邻 shape（tile±1）、非对齐地址和短 K 回归。

### 7.2 Grouped GEMM 的调度代价属于 kernel

`include/mctlass/gemm/threadblock/maca_group_mma_multistage/maca_group_mma_multistage_bf16_and_fp16_tn_128x128x128.h` 根据 `same_m/same_n` 选择不同的 block→problem 映射；问题大小不同时需要在 group 列表中扫描累计 block。该扫描、指针读取和分支会在小问题或 group 很多时成为可见成本。

通用 kernel 应比较三种策略：host 预计算映射表、device 线性扫描、按形状分桶后批量执行。以真实 group 分布计时，不能只看单个 GEMM 的 TFLOPS。每个 problem 的输出所有权、尾块和 pointer array 访问必须独立验证。

### 7.3 MoE 的有效 token 与 padded token

MoE 特化按 expert/token id 访问 A，按 expert 权重矩阵访问 B；`include/mctlass/gemm/threadblock/maca_moe_mma_multistage/maca_moe_mma_multistage_i8_tn_16x128x128.h` 只让部分 wave 参与 token load，并用 `num_tokens_post_padded` 做 block 退出。迁移到稀疏或动态 batch 算子时，要测：有效工作比例、空 block、索引解码、expert 间负载不均和输出 token 重排。不要把“空线程尽早 return”用于仍需参与 block barrier 的路径。

## 8. Split-K 与两阶段归约

`include/mctlass/frontend_op/mctlass_splitk_parallel_gemm.h` 根据 grid 覆盖、K 长度和 stage 约束选择 split 数；workspace 近似为 `M*N*split*sizeof(accumulator)`，随后用第二个 reduction kernel 合并 partial。可迁移的设计规则：

1. 先计算原始输出 tile 数与每个 AP 的工作覆盖；grid 不足时再考虑 split-K。
2. split stride 按主循环 K tile 对齐，尾 slice 用 identity 处理。
3. partial 只写自己拥有的 scratch 槽；第二阶段完成后才应用 beta、bias、activation 和 output conversion。
4. 完整 benchmark 包括 workspace memset、主 kernel、reduction kernel 和必要同步。
5. 记录确定性和加法顺序要求；atomic 不是无成本替代，可能改变结果和可重复性。

短输出/少 split 时，第二阶段 launch 和每输出的同步可能超过主循环收益；保留 `split=1` 快速路径。

## 8.1 隐式 GEMM、卷积边界与融合

卷积或带索引的算子不能只把问题改写成 `(M,N,K)` 就结束。mcTlass 的通用隐式 GEMM 路径把激活/滤波器坐标迭代器、MMA mainloop 和 epilogue 分开；显式 `flexgemm_128x128x64_stage2_fp16_nhwc_fwd.hpp` 则进一步把 NHWC 坐标解码、padding/dilation 判断、BSM/共享内存搬运、MMA 和激活融合写在一条数据流里。迁移到卷积、attention、gather 或窗口算子时，按下面顺序审查：

1. **先定义逻辑坐标契约。** 把输出 `(n,p,q,k)` 到输入 `(n, h_i, w_i, c)` 的 stride、padding、dilation、layout 和 filter 顺序写成表；`FastDivmod` 或 magic division 只是减少索引开销的实现手段，不能代替对边界和整数溢出的验证。
2. **把边界 predicate 按可复用维度分解。** 该卷积特化用行/列 bit mask 表示 kernel footprint 的有效性，再与 `K` tile 的尾部条件合并到向量 load predicate；一般算子也应让无效元素写入明确 identity（卷积累加通常为 0），并分别测试 interior、单边 padding、四边 padding、stride/dilation 和非整除 channel。
3. **区分无边界快路径和通用路径。** 无 padding 的路径可以去掉部分 mask 和坐标判断，但 selector 必须同时检查 layout、对齐、stride、filter 形状和 alias；不要用“输入大多数有效”作为删掉保护条件的依据。
4. **记录空间 buffer 的最后消费者。** 特化 kernel 显式让 stage1/stage2 共用 shared memory，并用寄存器预取穿插 `MMA`、global load 和 shared store。复用 shared 前要证明上一 tile 的读者已经结束；增加预取或减少 barrier 时同时记录新增的寄存器 live range。
5. **把融合数学当作算子契约。** alpha/beta、bias、激活和输出转换的顺序必须固定；`relu`、hard-swish、sigmoid、mish 等函数会改变特殊值、近似误差、指令吞吐和寄存器压力。对每一种激活和 beta 分支做独立 correctness，并比较融合与分离实现的完整端到端时间。

这一节的可迁移结果是“坐标解码—有效性 mask—数据复用—融合数学”的审查流程，不是固定的 `128x128x64` tile、两 stage 或某个激活实现。

## 9. 反模式：从源码表象跳到结论

| 表象 | 不能推出的结论 | 应补的证据 |
|---|---|---|
| `float4`/`uint128` 类型 | 生成了 128-bit 合并 load | 生成代码、地址对齐、事务计数 |
| 变量名 `cp_async` | 存在硬件异步重叠 | builtin 语义、wait/barrier、timeline |
| `kStage=4` | 有四份完整 tile 或一定更快 | 实际 shared 生命周期、资源和 K sweep |
| 256 threads | occupancy 最优 | 编译资源、驻留能力、issue/stall |
| 早退边界线程 | 可安全删除 barrier | 所有参与者和 buffer 生命周期 |
| 主循环 TFLOPS 高 | 完整算子更快 | epilogue、reduction、launch 的端到端 event |
| 某 shape 有特化 | 相邻 shape 也适用 | 完整 selector 谓词和 fallback correctness |

## 10. 可复用实验表

每轮只改变一个主结构变量，保存下面字段。没有实测的列填“未测”，不要用静态推断填 speedup。

```text
case / shape / dtype / layout / stride / alignment:
formula, alias, mask, accumulator and rounding contract:
device / SDK / compiler / flags / source revision:
baseline path and timing boundary:
primary hypothesis and one structural change:
BM, BN, BK / waves / threads / vector width / stages:
global transactions / shared conflicts / BSM or copy completion:
compiled registers / private memory / shared bytes / occupancy:
kernel event p50/p95 or avg+std; end-to-end event:
correctness: max abs/rel error, NaN/Inf, deterministic repeat:
tail, misalignment, short-K and alias cases:
convolution or indexed-operator cases: interior / padding / stride / dilation / odd spatial shape:
decision: keep / revert / specialize / fallback; reason:
```

## 11. 最小交付门槛

交付一个借鉴 tlass 机制的自定义 kernel 时，至少提供：

- 目标算子契约和完整的 layout/线程/fragment 所有权图
- baseline 与候选的同口径 GPU event，包含波动和完整算子时间
- 至少一个 memory、compute、short/tail 的代表 shape
- 资源报告或明确说明资源数据尚未可用
- 单独的正确性、边界、非对齐、重复执行和确定性结果
- 特化谓词、fallback 和未覆盖 shape
- 对每个 BSM/async/barrier 改动的生产-消费证明

只完成静态代码分析时，交付“机制、风险、待测假设”，不要声称已加速、已达到峰值或已通过 GPU 验证。
