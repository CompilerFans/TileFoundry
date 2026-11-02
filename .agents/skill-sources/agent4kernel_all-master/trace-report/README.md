# trace-report

`trace-report` 用于在 MetaX C500 上分析算子性能时，通过 mcTracer、CycleTrace 和 mcProfiler 采集 trace，提取可信性能指标并形成瓶颈诊断报告。

## 适用场景

- benchmark 只能说明慢，但不能解释瓶颈来源。
- 需要判断算子是 compute、memory、latency、occupancy、mixed 还是 unclear bound。
- 需要基于真实 trace/report 输出可验证的诊断结论和数据边界。

## 环境配置

标准入口以 `SKILL.md` Workflow 和 `reference/02-collection.md` 为准。环境、active
config、SSH/password SSH、目标工具路径和受保护配置规则见 `reference/00-preflight.md`。
本仓库的 `config/trace_report_env.yaml` 只作为本地模板；实际运行配置位于当前服务器的
`[LOCAL_WORKDIR]/.trace-report/config/trace_report_env.yaml`。

若远端需要密码认证，由用户在本地设置 `TRACE_REPORT_SSH_PASSWORD`；密码不要写入 YAML、
本地模板或本地 active config。

```bash
export TRACE_REPORT_SSH_PASSWORD='your-password'
# unset TRACE_REPORT_SSH_PASSWORD
```

run 目录命名、`PROFILE_*` 派生和同步边界见 `reference/01-directory-layout.md`；明确报错和处理方式见
`reference/09-error-troubleshooting.md`。

## 输出

标准输出位于 `PROFILE_RUN_DIR`：

- `REPORT_<tag>.md`
- `analysis/digest_<tag>.md`
- `analysis/metrics_all_<tag>.json`
- `analysis/metrics_key_<tag>.json`
- `artifacts/`

`ENABLE_SOURCE_LATENCY=true` 时，标准 `collect-run` 还会生成并强制校验
`analysis/source_latency_<tag>.{md,csv,json}` 和 `artifacts/lineinfo/`。

LLM 进一步诊断是完整 workflow 的必需步骤。`collect-run` 只代表采集和基础报告完成；命令结束时会输出
`workflow_state`、`final_diagnosis_target` 和推荐的 `required_next_command`。最终交付前优先使用
`trace_report_env.py finalize-run --run-dir "$PROFILE_RUN_DIR" ...`，由它自动判断最终目标是主报告还是
`usecases/manifest_<tag>.json.generated_reports`，写入 `## 9. LLM Follow-up Diagnosis` 并通过最终
`check-report`；完整规范见 `reference/08-llm-followup-diagnosis.md`。

## 标准入口

标准采集统一使用 `trace_report_env.py collect-run`。首次无 active config 和已有 active
config 两种调用方式、采集行为参数、成功产物质量门、阶段恢复、清理、离线解析和 compare 入口见
`reference/02-collection.md`。标准 workflow 不手工拆分执行 `derive-run`、目标
`mkdir`、`sync-scripts` 或 `.trace-report/scripts/collect_trace_profile.sh`。
source-latency 后处理、源码行 cycle attribution 和 lineinfo/objdump 输入关系见
`reference/10-source-latency.md`。

执行时按 `SKILL.md` 的 Workflow 确定 run 目录，例如：

```text
profile-artifacts/bf16_gemm_kernel_v0_baseline/
```

该目录会自动派生：

- `PROFILE_RUN_DIR=profile-artifacts/bf16_gemm_kernel_v0_baseline`
- `PROFILE_TAG=baseline`
- `PROFILE_KERNEL=bf16_gemm_kernel`
- `PROFILE_VERSION=v0`

采集所需 YAML 键、受保护配置、可调整参数和 source-latency 输入见
`reference/00-preflight.md`、`reference/02-collection.md` 和 `reference/10-source-latency.md`。

普通单报告 run 的收尾示例：

```bash
python3 scripts/trace_report_env.py --config "$ACTIVE_CONFIG" finalize-run \
  --run-dir "$PROFILE_RUN_DIR" \
  --diagnosis-file <llm_followup_diagnosis.md>
```

若 `collect-run` 输出 `final_diagnosis_target: usecases generated_reports`，需要同时准备主报告
scope 诊断文件和每个 `usecase_XXX` 的 `<diagnosis-dir>/usecase_XXX.md`。当前最终
`check-report` 会校验主报告和所有 generated usecase 报告的第 9 章：

```bash
python3 scripts/trace_report_env.py --config "$ACTIVE_CONFIG" finalize-run \
  --run-dir "$PROFILE_RUN_DIR" \
  --diagnosis-file <parent_scope_diagnosis.md> \
  --diagnosis-dir <diagnosis-dir>
```

LLM 诊断追加完成后，若 `REMOTE_WORKDIR` 与 `LOCAL_WORKDIR` 不同，同步本次 run 产物回本地：

```bash
python3 scripts/trace_report_env.py --config "$ACTIVE_CONFIG" sync-artifacts --run-dir "$PROFILE_RUN_DIR"
```

如果 `collect-run` 失败，按 `SKILL.md` Workflow 和 `reference/09-error-troubleshooting.md`
报告失败阶段、缺失/无效产物、报错 ID 和建议修改项。阶段恢复、清理和重试边界见
`reference/02-collection.md`；不要手工混用跨 run、旧版本或未校验的部分产物继续生成报告。

## 参考文件
[maca_compare_ncu_metrics.md](./maca_compare_ncu_metrics.md)，本文档将该skill已有数据及报告输出与一些NCU指标进行对比映射，中文版：[maca_compare_ncu_metrics_zh.md](./maca_compare_ncu_metrics_zh.md)
