# agent4kernel_all

这是一个面向 MetaX / MACA / C500 kernel 优化工作的总项目，用来汇总多个相关子工程。  
它不是单一可直接编译运行的应用，而更像一个“工作台 + 知识库 + Skill 集合”：

- 有的子目录是优化 Agent / Skill
- 有的子目录是 Wiki / 参考资料
- 有的子目录是 trace profiling 与诊断脚本
- 有的子目录是面向 vLLM 的专项优化流程

如果你第一次打开这个目录，建议先看下面这张总览表。

## 根目录总览

| 路径 | 作用 |
|---|---|
| `gemm_kernel_optimize_ako4all_assistant/` | 基础版 GEMM 算子优化 Skill（AKO4ALL 的 MetaX C500 适配版），驱动 profile → optimize → bench → commit 闭环 |
| `gemm_kernel_optimize_assistant/` | 面向 MACA/C500 平台 BF16 GEMM kernel 的专项优化助手 |
| `maca_kernel_optimize_assistant/` | 更通用的 MACA 算子优化 Agent，覆盖算子优化、profiling 决策、经验沉淀 |
| `metax_kernelopt_wiki/` | MetaX 曦云 C500 kernel 优化知识库和示例代码 |
| `trace-report/` | 新版 trace 采集与诊断流程，偏“标准化 workflow + 脚本 + 文档化质量门” |
| `vllm_opt_skill/` | 面向 `vLLM + vllm_metax` 的端到端模型性能优化 Skill 集合 |

## 这个总项目怎么理解

可以把这 7 个子目录分成 3 类：

1. `优化执行类`
   - `gemm_kernel_optimize_ako4all_assistant`
   - `gemm_kernel_optimize_assistant`
   - `maca_kernel_optimize_assistant`
   - `vllm_opt_skill`

2. `知识资料类`
   - `metax_kernelopt_wiki`

3. `性能分析类`
   - `trace-report`

## 各子项目详细说明

### 0. `gemm_kernel_optimize_ako4all_assistant/`

这是一个 **基础版的 GEMM 算子优化 Skill**，是 [AKO4ALL](https://github.com/TongmingLAIC/AKO4ALL) 的 **MetaX C500 (MACA) 适配版**：从 NVIDIA GPU 迁移到国产 MACA 平台，聚焦 GEMM 内核优化。

相比 `gemm_kernel_optimize_assistant`，它更轻量、入口更直接，适合作为单 shape GEMM 优化的起步流程。

它的工作流大意是：在 Docker 容器内驱动 **profile → optimize → bench → commit** 的闭环迭代：
- 解析参数、验证工作区
- 跑基线测试，记录 `time/ratio`
- 用内嵌的 trace-report 做基线性能分析
- 迭代修改 `inc/tmp_use.cuh`，每轮 bench + commit
- 连续多次改进不足时重新 profile，直到 `ratio` 达标或触及物理极限

调用方式：

```
/ako4all /path/to/gemm_10testcase 64_64_64 docker_name
```

#### 目录说明

| 路径 | 作用 |
|---|---|
| `SKILL.md` | 入口 — Claude Code skill 协议文档，定义参数、采集流程、迭代约束 |
| `HINTS.md` | 智能体行为约束模板 |
| `ITERATIONS.md` | 迭代日志模板 |
| `bench-wrapper.sh` | bench 脚本包装模板 |
| `reference/` | MACA C500 GEMM 优化参考材料（GEMM 实例、MMA 模式、SGEMM 阶梯、调优指南、CUDA→MACA 兼容桥等） |
| `trace-report-master/` | 内嵌的性能分析 skill（三工具联合分析），供本流程直接调用 |

> 详细说明见 `gemm_kernel_optimize_ako4all_assistant/README.md`。

---

### 1. `gemm_kernel_optimize_assistant/`

这是一个 **专门做 BF16 GEMM kernel 优化** 的 Agent/Skill 工程，目标平台是 **MACA / C500**。

它的工作流大意是：
- 先做环境预检
- 再读测试 case 和 kernel 实现
- 基于 `report.json` / trace 做瓶颈判断
- 只改指定 kernel 文件进行迭代优化
- 最后把经验沉淀进知识库

#### 子目录说明

| 路径 | 作用 |
|---|---|
| `agent/` | Agent 入口说明，定义整个 GEMM 优化流程如何协作 |
| `config/` | Agent 配置文件，例如 `agents.json` |
| `doc/` | 面向使用者/开发者的说明文档和样例 |
| `skills/` | 真正的技能实现与流程定义 |

#### `skills/` 下面主要内容

| 路径 | 作用 |
|---|---|
| `skills/maca_optimizer_preflight/` | 优化前环境检查，确认容器、工具链、能力开关等是否可用 |
| `skills/maca_builtin_optimizer/` | GEMM 优化总控流程，核心入口 |
| `skills/maca_bottleneck_analysis/` | 做瓶颈分析，判断是访存、smem、pipeline、tile 还是其他问题 |
| `skills/maca_skill_evolution/` | 把本轮优化经验整理进知识库，支持后续复用 |

---

### 2. `maca_kernel_optimize_assistant/`

这是一个 **更通用的 cudacore MACA 算子优化 Agent**。  

它负责组织三个能力：
- 算子本体优化
- profiling 决策
- 经验库自进化

#### 子目录说明

| 路径 | 作用 |
|---|---|
| `agent/` | 主 Agent 定义，说明整个算子优化工作流 |
| `config/` | Agent 配置 |
| `doc/` | 使用说明、样例 Agent 文档 |
| `skills/` | 具体 skill 定义和参考资料 |

#### `skills/` 下面主要内容

| 路径 | 作用 |
|---|---|
| `skills/maca_operator_skill/` | 算子优化主入口，负责理解算子、修改 `inc/tmp_use.cuh`、验证性能与精度 |
| `skills/c500_profile_decision/` | 需要 profiling 证据时，用来辅助给出 top-3 优化方向 |
| `skills/maca_skill_evolver/` | 优化结束后提炼经验，更新外部经验库与参考资料 |

---

### 3. `metax_kernelopt_wiki/`

这是 **MetaX 曦云 C500 kernel 性能优化 Wiki**，也是整个总项目里最像“教材/手册”的部分。

内容包括：
- 环境搭建
- C500 架构介绍
- Reduction / SGEMM 等优化教程
- profiling 工具说明
- 算子优化案例
- 代码示例与 microbenchmark

#### 子目录说明

| 路径 | 作用 |
|---|---|
| `wiki/` | 主体文档区，按主题组织页面 |
| `raw/` | 原始参考材料、摘录和速查文档 |
| `CLAUDE.md` | 项目内协作说明文件 |

#### `wiki/` 下面主要内容

| 路径 | 作用 |
|---|---|
| `wiki/index.md` | Wiki 首页和阅读路径入口 |
| `wiki/guide/` | 新手/教程类内容，如环境搭建、reduction、sgemm 入门 |
| `wiki/arch/` | C500 架构、语言、硬件限制等背景资料 |
| `wiki/optimize/` | Kernel/GEMM 优化方法论 |
| `wiki/ref/` | profiling tools、kernel catalog、glossary 等参考资料 |
| `wiki/operators/` | 按算子类别组织的优化经验页面 |
| `wiki/torch/` | Torch 侧算子优化案例 |
| `wiki/code/` | 配套示例代码，包括 vector add、reduction、sgemm、microbenchmark |
| `wiki/log.md` | Wiki 更新记录 |
| `wiki/SUMMARY.md` | 文档目录索引 |
---

### 4. `trace-report/`

这是一个 **标准化 trace 采集与诊断流程**，通过 mcTracer、CycleTrace、mcProfiler 三种工具对 C500 kernel 做证据采集，生成基础瓶颈诊断报告，并在 LLM follow-up diagnosis 后形成最终交付报告。

核心原则：**先 profile，再诊断；不编造指标，缺失数据必须写成边界。**

#### 适用场景

- benchmark 只能说明慢，但不能解释瓶颈来源
- 需要判断算子是 compute、memory、latency、occupancy、mixed 还是 unclear bound
- 需要基于真实 trace/report 输出可验证的诊断结论和数据边界
- 需要做候选版本之间的 trace 对比
- 需要 source-latency 源码行级 cycle attribution
- 需要把同名 kernel 的多个 usecase 拆成单 usecase 报告

#### 子目录说明

| 路径 | 作用 |
|---|---|
| `SKILL.md` | Skill 主说明，定义 profiling scope、Workflow 步骤、质量门和诊断要求 |
| `README.md` | 子项目使用说明 |
| `scripts/` | 自动化脚本（环境 CLI、采集、pipeline、模块化实现） |
| `config/` | 环境配置模板（`trace_report_env.yaml`） |
| `reference/` | 流程规范文档，覆盖 preflight、collection、analysis、LLM follow-up、source-latency、usecase split、troubleshooting 和模块索引 |
| `maca_compare_ncu_metrics.md` / `_zh.md` | MACA 指标与 NCU 指标对照说明（中英文） |

#### `scripts/` 下面主要内容

| 路径 | 作用 |
|---|---|
| `scripts/trace_report_env.py` | 标准环境 CLI 入口，负责 active config、环境校验、脚本同步、`collect-run`、`finalize-run`、`sync-artifacts` 和目标环境包装 |
| `scripts/collect_trace_profile.sh` | 目标环境内的底层采集脚本，由 `collect-run` 调用；标准 workflow 不手工直接调用 |
| `scripts/trace_profile_pipeline.py` | trace pipeline CLI，支持 `collect` / `analyze` / `run` / `compare` / `source-latency` / `split-usecases` / `append-diagnosis` / `check-report` |
| `scripts/install_cycle_trace_pydpg_bulk.sh` | 可选脚本，用于加速 `cycle-trace-ng --kernel-probe` 源码映射写入 |
| `scripts/trace_report/` | 模块化实现目录；职责索引见 `reference/14-script-module-map.md`，标准 workflow 不直接调用内部模块 |

#### `reference/` 下面主要内容

| 路径 | 作用 |
|---|---|
| `00-preflight.md` | Preflight 环境配置、active config、执行模式、受保护配置和工具路径规则 |
| `01-directory-layout.md` | run 目录命名、`PROFILE_*` 派生、标准产物目录结构和同步边界 |
| `02-collection.md` | `collect-run` 标准入口、采集行为参数、成功产物质量门、阶段恢复、清理、离线解析和 compare 入口 |
| `03-common-issues.md` | 非报错类常见问题、采集口径、指标现象和背景解释 |
| `04-analysis-dimensions.md` | C500 六维分析框架和 bound 分类默认判断 |
| `05-c500-metric-names.md` | 指标含义、字段对照、覆盖度字段和旧口径禁用说明 |
| `06-diagnosis-playbook.md` | 从指标组合映射到可执行修改建议的诊断手册 |
| `07-report-template.md` | 基础 `REPORT_<tag>.md` 结构、报告质量门和交付格式 |
| `08-llm-followup-diagnosis.md` | LLM 第 9 章、`finalize-run`、普通单报告和 generated usecase reports 的诊断追加与结构校验 |
| `09-error-troubleshooting.md` | `[TR-*]` 报错 ID、失败条件、处理方法和重跑边界 |
| `10-source-latency.md` | source-latency 后处理、源码行 cycle attribution 和 lineinfo/objdump 输入关系 |
| `11-pydpg-bulk.md` | CycleTrace pydpg bulk helper 安装、启用和排查 |
| `12-cycle-trace-options.md` | CycleTrace sample mode、PEU bitmap、DPC/AP/DPG 和未暴露工具参数语义 |
| `13-usecase-split.md` | 多 kernel / 多 usecase 拆分、manifest、generated reports 和父级/usecase 报告边界 |
| `14-script-module-map.md` | 脚本模块职责、调用层级和维护边界 |
| `C500-architecture.md` | C500 芯片架构、硬件并行性、存储子系统及与 A100 对比 |

#### 标准输出

`collect-run` 成功后基础产物位于 `PROFILE_RUN_DIR`：

- `REPORT_<tag>.md` — 基础诊断报告；最终交付前还需要第 9 章 LLM follow-up diagnosis
- `analysis/digest_<tag>.md` — 摘要
- `analysis/metrics_all_<tag>.json` — 全量指标
- `analysis/metrics_key_<tag>.json` — 关键指标
- `artifacts/` — 原始采集产物

`ENABLE_SOURCE_LATENCY=true` 时还会生成并校验 `analysis/source_latency_<tag>.{md,csv,json}` 和 `artifacts/lineinfo/`。

完整 workflow 必须包含 `## 9. LLM Follow-up Diagnosis`。`collect-run` 只表示采集和基础报告完成；最终交付前优先执行 `trace_report_env.py finalize-run`，由它根据 `usecases/manifest_<tag>.json.generated_reports` 自动判断是普通单报告还是 generated usecase reports，并通过最终 `check-report` 校验。

多 usecase 场景中，父级 `REPORT_<tag>.md` 是 run-level scope/audit 报告，不是单 case 优化决策报告；最终优化方向必须落到 `generated_reports` 指向的 usecase 报告。启用 source-latency 时，父级 source-latency 是 aggregate attribution，不能替代 per-usecase source-latency。

#### 你什么时候看它

- benchmark 数据不够，需要更细粒度 profiling 证据
- 你想要标准化输出 `REPORT_*.md` 和指标 JSON
- 你需要做候选版本之间的 trace 对比
- 你需要源码行级 cycle attribution

---

### 5. `vllm_opt_skill/`

这是一个 **面向 `vLLM + vllm_metax` 的端到端模型优化 Skill 工程**。  
重点不是单个 kernel，而是围绕“某个具体模型”的端到端性能优化 campaign。

它会把优化流程拆成：
- baseline profiling
- hotspot 分析
- source patch 方案
- kernel deep 优化方案
- build / install / 对比报告

#### 子目录说明

| 路径 | 作用 |
|---|---|
| `README.md` | 该子项目自己的使用说明 |
| `skills/` | 具体优化 skill 集合 |

#### `skills/` 下面主要内容

| 路径 | 作用 |
|---|---|
| `skills/vllm-sota-humanize-loop/` | 主入口，总控单模型优化 campaign |
| `skills/vllm-metax-model-optimization-guide/` | 模型优化指导，结合历史经验提供候选方向 |
| `skills/vllm-cudagraph-profiling/` | 做 profiling 与 graph 相关证据采集 |
| `skills/vllm-baseline-hotspot-analysis/` | baseline 热点分析 |
| `skills/llm-pipeline-analysis/` | 从 LLM 推理链路角度分析瓶颈 |
| `skills/vllm-metax-build-install/` | 构建与安装相关流程 |
| `skills/vllm-e2e-compare-report/` | 生成端到端对比报告 |
| `skills/vllm-custom-op-integration/` | 自定义 op 接入模板与流程 |
| `skills/vllm-cuda-shape-capture/` | dominant shape 捕获 |
| `skills/model-pr-optimization-history/` | 历史模型优化案例库，按 `vllm`、`sglang`、`vllm_metax` 分类沉淀 |

#### `model-pr-optimization-history/` 是什么

这是一个历史案例库，下面沉淀了很多模型的优化记录，通常按运行框架区分：

| 路径 | 作用 |
|---|---|
| `.../vllm/` | vLLM 侧模型优化历史 |
| `.../sglang/` | SGLang 侧模型优化历史 |
| `.../vllm_metax/` | vLLM-MetaX 侧模型优化历史 |

每个模型目录下常见会有：
- `README.zh.md`
- `README.en.md`

用于记录该模型优化背景、修改点、效果和经验。
