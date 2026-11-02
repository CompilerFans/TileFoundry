---
name: mhc-c500-tilefoundry-optimize
description: "在 MACA C500 上优化 MHC pre、gate/Sinkhorn/RMSNorm 融合算子，建立可追溯的 TileFoundry HIR/runtime-twin 与 TileLang 调优流程，或在更新 TileLang 后重测该算子的性能。"
---

# MHC pre / RMSNorm on C500

把 Torch 语义、结构候选、runtime twin、TileLang 编译产物和目标设备实测关联起来。
先读仓库 AGENTS.md 及 [tilefoundry-maca](../tilefoundry-maca/SKILL.md)。
需要本案例参数、失败候选或证据路径时，读 [references/mhc-case.md](references/mhc-case.md)。
不要将案例参数当成其他 shape 或编译器版本的最优解。

## 先确定本次工作的层次

- **结构优化**：比较 projection 并行组织、partial 布局、CTA 映射、融合/拆分。
  用户要求 HIR 演进时，先编写表达相应结构决策的 HIR，再实现对应 twin 并比较。
- **配置调优**：同一 TileLang 工厂搜索 tile、stages、split-K、threads。
  可以共用语义 HIR；不要把配置数量称作不同 HIR 数量。
- **更新后复测**：保持两边源码、配置、输入、容差和计时范围不变，只核实新环境并重编译。
  不顺带改变实现，否则不能与前次环境结果直接比较。

TileFoundry 能力以当前安装为准。本案例没有使用 HIR→MACA codegen，
而是 agent 编写 TileLang runtime twin，由 TileLang/MACA 编译执行。
没有 MACA codegen 并不阻止此 twin 工作流。Twin 是 agent 应交付的实现，
不要求客户手写，也不自动生成多个更快 kernel。

## 语义与环境基线

1. 从 Torch reference 提取 shape、dtype、权重布局、标量、输出 rank 和中间舍入点。
   对 MHC pre，特别核对：
   - `fn=[N*N+2*N,N*C]`，投影为 `X @ fn.T`。
   - 首次 Sinkhorn 是稳定 `softmax + eps`，softmax 的分母没有 epsilon；
     随后的行/列归一化分母加 epsilon。
   - residual 加权求和后先转 BF16，再计算 RMSNorm。
   - 本案例 norm 是 `rsqrt(sum_sq / (C + norm_eps))`，不是常见的
     `rsqrt(mean_sq + norm_eps)`。
   - `post=[B,N,1]`、`comb=[B,N,N]`、`layer=[B,C]`。
2. 在实际容器中记录 `tilelang.__file__`、版本/发行元数据、Torch、Python、
   device properties、MACA 编译器信息、PYTHONPATH 与源码 SHA256。
   使用用户刚安装的 TileLang 时，不能追加旧 vendored TileLang 路径覆盖它。
   版本号不含 git hash 时可补查 distribution 的 `direct_url.json` 或包/库哈希。
3. 新建独立轮次目录，在导入 TileLang/kernel 前设置独立 `TILELANG_CACHE_DIR`。
   保留旧候选，拒绝覆盖已有结果目录。先验证小候选，再测目标 shape。
   C500 本案例单 CTA dynamic shared 上限为 64 KiB，仍需读取当前设备确认。

## 结构与实现循环

对每个候选记录：假设、相对父候选的改变、预期代价、正确性门限、性能和选择理由。

1. 测 projection、epilogue 与整条 pipeline，先识别主耗时。
2. 有针对性地比较结构：
   - split-K 与 full-K；将 partial 合并融入消费者，权衡并行度和中间流量。
   - `[split,token,channel]` 与 `[token,split,channel]` partial。
   - epilogue 每 token 一 CTA 与按 hidden 分块，RMSNorm 融合或独立。
   - shared staging 与直接 residual global load。
   然后在有效结构上搜索 BM/BK、stages、projection/epilogue threads。
   不要只做配置 sweep 就声称完成用户要求的结构循环。
3. 若在 HIR 中表达结构，查当前 TileFoundry DSL 对 function boundary、
   reshape/transpose、Mesh/placement/storage 的支持，并验证生成的 HIR
   确实包含该决策。不要虚构接口或用未使用的 HIR 装饰 kernel 结果。
   不可表达的低层决策明确记录为 TileLang-only；用户要求的链路不能静默降级。
4. 每个结构 HIR 配对相应 twin：`@runtime_module(sem)`，函数名一一对应；
   `@runtime_func` 保留语义函数所有参数（含 ConstTensor 权重，顺序一致）。
   调用者仅传 activation，权重通过 resource 绑定。
5. 对照 HIR evaluator 执行 `tilefoundry check`；通过后运行目标 shape 的独立
   Torch reference 和同步设备计时。大 shape HIR 评估成本高时先用代表性小 shape，
   但输出报告必须区分小 shape twin 证据与完整 workload 证据。

## 正确性与数值约束

- HIR 本身先与独立 Torch 语义核对，至少包含多组有代表性的输入。
  HIR 和 twin 同时写错也可能互相通过，不能只依赖二者一致。
- 显式指定 reduce `keepdim`，检查实际 return type；不要用 reshape 掩盖错误广播。
- CLI 为每个 `--out 'output[i]'` 指定 `--fn` 和门限，无默认正确性容差。
  用实际 workload 权重尺度，并增加适合应用的边界或压力输入；标准正态随机权重
  不等于生产权重，也不能只靠极小权重降低误差来证明一般正确性。
- FP32 权重→BF16 MMA 属于数值路径变更，记录并按应用要求验证，不能称为精确等价。
  禁止为了让候选通过而随意放宽容差。失败时区分 HIR、输入绑定、rank、精度与 kernel 错误。
- 历史 `T.copy` partial store 去除了编译器静态 race warning；警告消失和参考检查
  通过不是形式化无竞争证明。不要直接关闭 race checker 来挑选最快候选。

## 计时与版本比较

- CUDA-shaped MACA API 用事件计时，预热、同步，保存各样本和 median。
  本案例最终比较用每样本 10 次、7 组，并交替原始/当前顺序；小差异应复测。
- 分别报告 projection、epilogue、直接测得的 pipeline，不能相加阶段 median 代替总计时。
- 明确是否包含分配、padding、输入 copy、Python wrapper、编译、graph capture；
  kernel-only 时间不能当作 callable 总延迟。
- 原始完整 MHC 示例实际限制 split-K=1，而优化实例用 split-K=4。
  独立 epilogue 对比若消费不同 partial 份数，明确说明，不能声称完全相同中间输入。
- 更新 TileLang 后两边重新编译，保存环境与生成代码。跨日期/环境结果只作观察，
  未控制时钟、负载等因素时，不将变化全部归因于编译器更新。

## 可追溯交付

每轮保存：语义 DSL、实际 HIR dump/hash、结构 diff、twin 源码/配置、独立 kernel
工厂源码与依赖、TIR、MACA、环境、原始样本、正确性报告和候选决策。
结构不变的配置候选可链接同一 HIR，写 `hir_changed: false` 及原因。
建议候选记录字段：`parent`、`change_kind`、`hir_hash`、`hir_changed`、
`twin_config`、`kernel_config`、`correctness`、`timing_scope`、`samples`、`decision`。

实际编译可用 `kernel.get_tir(*args).script()` / `get_kernel_source(*args)` 导出，
先核对当前版本 API。工厂片段不是独立完整模块，需保存其 imports/constants；
不要把完整同一文件复制两份命名为两个独立生成 kernel 而不说明。

统计独立语义/结构 HIR、shape 特化、重复文件、twin 定义、配置实例、TIR/MACA 时分开计数。
直接 TileLang 调优没有经过 HIR，按事实记录，不事后声称是从补写 HIR 优化而来。
交付可运行入口、复现命令、最佳已测候选、误差和缓冲区复用限制；只称“已测最佳”，
不称全局最优。结构优化结果应能追溯到 HIR→twin→C500 证据，而不只是配置表。
