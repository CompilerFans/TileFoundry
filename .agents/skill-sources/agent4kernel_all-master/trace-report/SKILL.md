---
name: trace-report
description: "通过 mcTracer、CycleTrace、mcProfiler 采集 C500 算子 trace，诊断瓶颈并形成证据报告。Collect C500 kernel profiling traces via mcTracer/CycleTrace/mcProfiler, diagnose bottlenecks, and produce evidence-based reports."
---

# trace-report

当 benchmark 数据不足以支撑性能判断时，用 CycleTrace + mcTracer + mcProfiler 采集证据，形成 C500 kernel 瓶颈诊断报告。

核心规则：先 profile，再诊断；不要编造指标，缺失数据必须写成边界。

## Profiling Scope

- 未设置 `CYCLE_TRACE_KERNEL_NAME` 时，主报告使用命令级 CycleTrace/mcProfiler；mcTracer launch/resource 字段取第一个 kernel launch。该模式不是严格单 kernel 单 usecase。
- 设置 `CYCLE_TRACE_KERNEL_NAME` 后，CycleTrace 按目标 kernel 收敛采集，mcTracer 分析字段按目标 kernel 收敛，mcProfiler 使用 per-kernel 采集；主报告的可信粒度取决于三工具是否都能落到同一个目标 kernel 和同一个 usecase。
- 设置 `CYCLE_TRACE_KERNEL_NAME` 且目标 kernel 在三工具中只有一个可匹配 usecase/occurrence 时，主报告是目标 kernel 的单 usecase 报告。
- 设置 `CYCLE_TRACE_KERNEL_NAME` 且目标 kernel 有多个 usecase/occurrence 时，主报告只展示 scope 边界；`collect-run` 会自动执行 `split-usecases`，必须按 `reference/13-usecase-split.md` 检查 `usecases/manifest_<tag>.json`，并读取 `generated_reports` 指向的单 usecase 报告。
- 多 usecase 场景中，父级 `REPORT_<tag>.md` 是 run-level scope/audit 报告，不是单 case 优化决策报告。最终优化方向必须落到 `generated_reports` 指向的 usecase 报告；父级 LLM 诊断只能总结采集范围、拆分状态、aggregate 边界和 usecase 入口。
- 多 usecase 且启用 source-latency 时，父级 `analysis/source_latency_<tag>.*` 来自父级 CycleTrace，是 aggregate source-line attribution。若 `split-usecases` 生成 `generated_reports`，`collect-run` 会逐个生成 per-usecase source-latency 并刷新 usecase 报告；任一 usecase 生成或刷新失败都会使 `collect-run` 返回非 0。若某个 usecase 没有自己的 source-latency 产物，不得把父级 source-latency 当成该 usecase 的源码行热点。

## Workflow Reference Map

每个 Workflow 步骤执行前，先按动作读取对应 reference；不要凭记忆猜测路径、参数或质量门。

| 动作 | 必需参考 |
|---|---|
| 确定 run 目录名、理解 `PROFILE_RUN_DIR` / `PROFILE_TAG` / `PROFILE_KERNEL` / `PROFILE_VERSION` 派生 | `reference/01-directory-layout.md` |
| 执行 `collect-run`、确认会影响采集行为的参数、必需产物、阶段恢复、清理、离线解析和 compare 入口 | `reference/00-preflight.md`、`reference/02-collection.md` |
| 处理明确 `[TR-*]` 报错、失败阶段、清理/重跑策略 | `reference/09-error-troubleshooting.md` |
| 处理非报错类背景、指标现象或常见误解 | `reference/03-common-issues.md` |
| 理解 CycleTrace 参数语义细节、sample mode、PEU bitmap、DPC/AP/DPG | `reference/12-cycle-trace-options.md` |
| 在同一 run 中把不同 kernel / 不同 usecase 拆成单 kernel 单 usecase 报告 | `reference/13-usecase-split.md` |
| 准备 source-latency lineinfo 输入、使用后处理或解释源码行 cycle attribution | `reference/10-source-latency.md` |
| 安装、启用或排查 CycleTrace pydpg bulk fast path | `reference/11-pydpg-bulk.md` |
| 分析 `metrics_all`、`metrics_key` 和报告字段 | `reference/04-analysis-dimensions.md`、`reference/05-c500-metric-names.md`、`reference/06-diagnosis-playbook.md` |
| 理解 C500 架构、硬件并行性、存储子系统或与 A100 对比 | `reference/C500-architecture.md` |
| 检查最终报告结构、质量门和交付格式 | `reference/07-report-template.md` |
| 追加 LLM follow-up diagnosis | `reference/08-llm-followup-diagnosis.md` |
| 同步远端/容器产物回本地 | `reference/01-directory-layout.md`、`reference/09-error-troubleshooting.md` |

## Workflow

1. 按 `reference/02-collection.md` 执行标准入口 `trace_report_env.py collect-run`。首次无 active config 时用 `--set KEY=VALUE` 初始化并采集；已有 active config 时必须显式传 `--config "$ACTIVE_CONFIG"`。除非用户明确要求，不得修改 `CONTAINER_NAME`、`SERVER_USER`、`SERVER_HOST`、`LOCAL_WORKDIR`、`REMOTE_WORKDIR`、`OP_EXEC_CMD`。若本次需要源码行号级归因，必须在执行 `collect-run` 前设置 `ENABLE_SOURCE_LATENCY=true`，并按 `reference/10-source-latency.md` 准备 lineinfo 输入。
2. 若 `collect-run` 失败，先按 `reference/09-error-troubleshooting.md` 定位 `[TR-*]` 报错；没有明确报错或属于背景解释时，再看 `reference/03-common-issues.md`。agent 侧最多执行 3 次 `collect-run` 尝试，不手工调用底层脚本，不手工拼接非标准路径的部分产物继续分析。单 kernel 采集、采集范围收敛、阶段恢复和清理规则以 `reference/02-collection.md` 为准；sample mode 和工具参数语义见 `reference/12-cycle-trace-options.md`。三次失败后停止 workflow，报告每次尝试的失败阶段、缺失/无效产物、最近一次 `[TR-*]` 和建议修改项。
3. 诊断前先读取 `reference/04-analysis-dimensions.md`、`reference/05-c500-metric-names.md` 和 `reference/06-diagnosis-playbook.md`，再按 `REPORT_<tag>.md`、`analysis/metrics_all_<tag>.json` 和 `analysis/metrics_key_<tag>.json` 诊断瓶颈；缺失数据必须写成边界。若主报告显示需要 usecase 拆分，或用户要求单 kernel 单 usecase 结论，必须按 `reference/13-usecase-split.md` 检查 `usecases/manifest_<tag>.json` 和 `generated_reports`，不得只用主报告给出单 usecase 结论。
4. 收尾前先按 `reference/07-report-template.md` 检查基础报告结构。完整 workflow 必须按 `reference/08-llm-followup-diagnosis.md` 使用 `trace_report_env.py finalize-run` 写入 `## 9. LLM Follow-up Diagnosis` 并通过最终 `check-report`；该入口会自动处理普通单报告和 generated usecase reports。非 LLM 的 source-latency 与 usecase 拆分边界分别以 `reference/10-source-latency.md` 和 `reference/13-usecase-split.md` 为准。
5. 若 `REMOTE_WORKDIR` 和 `LOCAL_WORKDIR` 不同，先按 `reference/01-directory-layout.md` 确认同步边界，再用 `python3 scripts/trace_report_env.py --config "$ACTIVE_CONFIG" sync-artifacts --run-dir "$PROFILE_RUN_DIR"` 只同步本次 run 目录到本地 `$LOCAL_WORKDIR/profile-artifacts/<run-basename>/`。ssh+docker staging 和同步失败处理见 `reference/09-error-troubleshooting.md`。

## 质量门

- 一键采集成功条件是必需原始产物、`analysis/*.json`、`analysis/*.md` 和
  `REPORT_<tag>.md` 都存在，且 CycleTrace 内容有效。mcProfiler 是否必需由
  `REQUIRE_MCPROFILER` 决定；单 kernel、multi-occurrence 和 usecase profiler scope 的完整规则见
  `reference/02-collection.md` 与 `reference/13-usecase-split.md`。
- 设置或切换 `CYCLE_TRACE_KERNEL_NAME` 会改变 CycleTrace 和 mcProfiler 的采集 scope；同一 run
  目录里旧的命令级 CycleTrace/mcProfiler、pipeline 输出和 report 不能作为目标 kernel 证据复用。
  允许跨 scope 复用的只有 mcTracer `tracer_out.json`，因为它用于校验/选择 kernel launch；其余产物
  必须重采，或具备匹配当前 `CYCLE_TRACE_KERNEL_NAME` / repeat / sample mode 的 scope 证据。
- `ENABLE_SOURCE_LATENCY=true` 时，`analysis/source_latency_<tag>.md/.csv/.json`
  都是强制产物，且基础 `REPORT_<tag>.md` 必须吸收 source-latency summary；完整输入、输出和归因边界见 `reference/10-source-latency.md`。
- CycleTrace 有效条件：JSON 可读，`traceEvents` 非空，并至少包含
  MTE/STE/MMA/BSM/GLOBAL/ARRIVE/LDU 硬件类别事件。空文件、metadata-only 文件或没有硬件
  事件的文件必须重采。
- `collection_manifest.json.invalid_required` 非空时，workflow 必须停止或重采，不得把旧报告
  当成有效诊断。
- 完整 workflow 必须包含 `## 9. LLM Follow-up Diagnosis`，并通过 `reference/08-llm-followup-diagnosis.md` 定义的 `finalize-run` / `check-report` 质量门。
- 诊断必须遵守 `reference/04-analysis-dimensions.md` 和 `reference/06-diagnosis-playbook.md` 的数据边界；尤其不能把缺失指标、`dur=4`、`effective_occupancy_pct == 0` 或不匹配 kernel 类型的建议写成高置信结论。

## 标准采集命令

命令中的 run 目录必须符合 `profile-artifacts/<kernel>_v<N>_<tag>`；`PROFILE_RUN_DIR`、`PROFILE_TAG`、`PROFILE_KERNEL` 和 `PROFILE_VERSION` 由 `collect-run` 自动派生，不向用户另行索取。所有采集模式统一使用 `trace_report_env.py collect-run`；会影响采集行为的参数、离线解析和 compare 入口见 `reference/02-collection.md`，CycleTrace 工具参数语义细节见 `reference/12-cycle-trace-options.md`。

采集成功后应得到 `REPORT_<tag>.md`、`analysis/digest_<tag>.md`、`analysis/metrics_all_<tag>.json` 和 `analysis/metrics_key_<tag>.json`。明确报错和处理方式见 `reference/09-error-troubleshooting.md`；不得手工拼接部分产物继续分析。

## 诊断要求

- 指令分布、SOL、memory、WSM、occupancy、Roofline 和 source-line attribution 的判断顺序与阈值见 `reference/04-analysis-dimensions.md`。
- 指标字段含义、可用性和不要使用的旧口径见 `reference/05-c500-metric-names.md`。
- 从指标组合收敛到一个 Next Concrete Edit 时，必须按 `reference/06-diagnosis-playbook.md` 选择可被当前 artifacts 支撑的诊断模式。
- `## 9. LLM Follow-up Diagnosis` 只做 LLM 增量诊断；结构化要求、多 usecase 父级/usecase 职责和 source-latency 引用边界以 `reference/08-llm-followup-diagnosis.md` 为准。

## 入口脚本

| 文件 | 用途 |
|---|---|
| `scripts/trace_report_env.py` | 环境 CLI 入口；读取 YAML、校验目标环境、导出环境变量并包装 local/docker/ssh/ssh+docker 执行 |
| `scripts/collect_trace_profile.sh` | 端到端采集三种工具并生成报告 |
| `scripts/trace_profile_pipeline.py` | trace pipeline CLI 入口；提供采集解析、报告生成、compare、source-latency、usecase split 和 LLM/check-report 子命令 |
| `scripts/trace_report/*.py` | pipeline 实现模块；通常只通过上述入口调用，不手工拼接模块级产物；模块索引见 `reference/14-script-module-map.md` |
| `scripts/install_cycle_trace_pydpg_bulk.sh` | 可选 ensure CycleTrace pydpg bulk helper；未安装时构建 `pydpg_bulk.so` 并 patch 目标 `code_mapper.py`，已安装时直接输出启用方式，用于加速 `cycle-trace-ng --kernel-probe` 源码映射写入 |

## Anti-Patterns

- 一次混跑多个 shape。
- 正确性没通过就 profile。
- 只给多个方向，不收敛到一个具体修改。
- 编造缺失指标。
- 只看 CycleTrace 指令占比，不看 mcProfiler 硬件占比。
