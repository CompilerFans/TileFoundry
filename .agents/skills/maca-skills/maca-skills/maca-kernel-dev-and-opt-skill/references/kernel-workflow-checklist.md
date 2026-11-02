# 算子优化工作流检查清单

## Phase 0: 需求分析

- [ ] 明确算子数学定义（公式、shape、dtype、layout）
- [ ] 明确 scale / bias / mask / causal / paged cache 等附加约束
- [ ] 设定性能目标（TFLOPS / GB/s / 加速比）
- [ ] 明确对标对象与计时口径（mcBLAS、现有实现、端到端框架时间等）
- [ ] 明确停止门槛（目标阈值、目标 shape、允许误差、最大可接受回归）
- [ ] 明确交付层级偏好：torch/调库、DSL（tilelang/mcTriton）或 MACA C/C++/CuTe
- [ ] 获取参考实现（PyTorch / numpy / 项目已有实现）
- [ ] 列出 smoke shape、目标 shape、边界 shape

## Phase 1: 算法本质分析

- [ ] 算法分类：Tensor Core / 访存 / 混合 / 不规则
- [ ] 判断是否需要 MMA / Tensor Core 路径
- [ ] Roofline / 并发预判：memory-bound / compute-bound / latency-bound
- [ ] 获取硬件峰值来源（设备规格、项目基线或当前工具；不要把 mx-smi 瞬时利用率当理论峰值）
- [ ] 选择首版实现路径，按目标驱动阶梯推进：
  - torch / mcPyTorch / mcBLAS / mcThrust / 项目已有实现
  - tilelang / mcTriton
  - CuTe / MXMACA C++ / MACA C 源码
  - mcCUB 原语
- [ ] 确定 kernel 或调用结构（GEMM / Attention / Elementwise / Reduce / Library wrapper）

## Phase 2: 首版实现路径落地

- [ ] 进入对应 satellite skill 实现最小 baseline
- [ ] 小尺寸或 smoke shape 正确性验证通过
- [ ] 对比参考实现；tilelang 场景可用 `profiler.assert_allclose(ref_program)`
- [ ] 记录 baseline latency、shape、dtype、layout、计时方法
- [ ] 写清是否包含 launch / sync / memcpy / host 预处理
- [ ] 对照停止门槛判定：当前层是否已可交付
- [ ] 若 torch/调库层达标，停止下钻并进入 Phase 6
- [ ] 若 DSL 层达标，停止下钻并进入 Phase 6
- [ ] 只有 DSL/调库未达标或要求源码控制时，才进入 MACA C/C++/CuTe

## Phase 3: 基线测量与瓶颈分析

### 计时与指标

- [ ] 用 GPU event、torch.profiler 或项目指定工具获取稳定 latency
- [ ] 说明 warmup、rep、min/avg/max 或 avg+stddev
- [ ] 计算 TFLOPS（按算子类型选择公式）
  - GEMM: `2*M*N*K/latency/1e9`
  - Attention: `(2*batch*heads*seq_q*seq_kv*dim*2 + 3*batch*heads*seq_q*seq_kv)/latency/1e9`
  - Conv: `2*N*C_out*H_out*W_out*C_in*KH*KW/latency/1e9`
  - Elementwise/Reduce: 用带宽代替 TFLOPS
- [ ] 计算带宽（`(input_bytes + output_bytes)/latency/1e6` GB/s）

### Roofline / AP / Occupancy

- [ ] 计算算术强度：`flops / bytes_total`（FLOPS/Byte）
- [ ] 计算拐点：`ridge_point = peak_tflops * 1e3 / peak_bw`
- [ ] 第一层判断：算术强度 < 拐点 → memory-bound 候选，否则 → compute-bound 候选
- [ ] 第二层复核：block 数、尾波、问题规模、stall 和 launch gap；并发不足或等待主导时补充标记 latency-bound
- [ ] 计算 block 总数：`grid_x * grid_y`
- [ ] 确认 AP 数量并分析尾波利用率
- [ ] Shared memory per block vs max shared per AP → 限制 occupancy
- [ ] Registers per thread vs max regs per AP → 限制 occupancy

### 源码或调用路径检查

- [ ] DSL/C++ 路径：检查 MMA 指令（如 `MACA_16x16x16` 或当前 atom）
- [ ] DSL/C++ 路径：检查 async copy、向量 load、shared memory、swizzle、barrier
- [ ] 调库路径：确认 API、dtype、layout、transA/transB、alpha/beta 与对标口径一致
- [ ] PyTorch 路径：拆分 kernel 时间、copy/sync、layout transform 和 host 调度

### 决策

- [ ] 对比目标，决定下一步
  - torch/调库层已达目标 → Phase 6，交付 torch/调库版本
  - DSL 层已达目标 → Phase 6，交付 tilelang/mcTriton 版本
  - MACA C/C++ 层已达目标 → Phase 6，交付源码版本
  - 差距小且结构正确 → Phase 4（参数/autotune/调用方式优化）
  - 差距明显且源码检查有问题 → Phase 4 + Phase 5
  - 差距极大或 math path 不匹配 → 回 Phase 1（换算法/结构）
  - AP 覆盖率低于项目基线 → 增加 block 数或改调度结构
  - Occupancy 被 shared/register 明确限制 → 减少 shared/寄存器
  - kernel 内 barrier 开销高 → `maca-kernel-optimization` / `maca-parallel-patterns`
  - host/runtime 同步开销高 → `maca-runtime-optimization`

## Phase 4: 高层/DSL 级优化

- [ ] Autotune 或参数搜索 tile size / block size / primitive 组合
- [ ] 调整 pipeline / `num_stages` / thread 数
- [ ] DSL 路径：尝试 swizzle、warp policy、persistent / split-K 等结构
- [ ] C++/CuTe 路径：调整 TiledCopy / TiledMMA / layout / epilogue 结构
- [ ] 调库路径：调整 API、layout、batch/stride、workspace、fusion 或框架调用方式
- [ ] 每次只改一个结构变量
- [ ] 重新做正确性 smoke test
- [ ] 记录优化后 latency、配置和波动
- [ ] 重新测量并执行目标门禁：达标则进入 Phase 6，不达标且需要源码级控制才进入 Phase 5

## Phase 5: 源码级优化

- [ ] maca-kernel-doctor 静态诊断
- [ ] 检查寄存器压力、spill、private memory
- [ ] 检查 shared memory 用量和 occupancy
- [ ] 修改源码（barrier 位置、向量化、BSM 直传、layout、epilogue）
- [ ] `mxcc` 重新编译，记录编译选项和资源输出
- [ ] 正确性验证通过后再比较 latency
- [ ] 达标则停止于 MACA C/C++/源码版本；仍未达标且差距来自算法结构时回 Phase 1
- [ ] 可选：注入优化源码回 tilelang（`T.import_source()`）

## Phase 6: 验证与交付评估

- [ ] 正确性验证通过（目标 dtype 的 atol/rtol 写清）
- [ ] 多 shape 性能测试（小/中/大/边界）
- [ ] 保存 baseline 性能数据
- [ ] 回归测试（确保不退化）
- [ ] 记录已知未达标项和后续风险
- [ ] 选择集成方式（torch/调库 / DSL kernel / MACA C/C++ 源码 / 注入回 tilelang / 集成到目标项目）
- [ ] 写明停止理由：已达目标、用户要求当前层交付，或更底层收益不足
