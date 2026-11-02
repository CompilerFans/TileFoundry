# MACA C500 GEMM 内核优化助手

从 AKO4ALL 改编，用于 MACA/C500 平台上 BF16 GEMM 内核的自主迭代优化。围绕 **profile → 修改 → benchmark → 记录 → commit** 循环，在 Docker 容器内持续压榨内核性能，直到跑赢 cuBLAS 参考或命中停止条件，全程不破坏计算精度。

## 重点能力

- 只需输入 `<M_N_K> <Docker容器名>` 即可启动端到端优化，无需手动准备工作区
- 工作区不存在时自动调用 `gemm_builtin_testgen`，按 shape 从模板复制整套 GEMM 单测目录并验证
- 自动初始化 git 工作区（分支 `opt/<M_N_K>`），每次迭代提交快照，全程可回溯、可回退
- 基线与停滞期自动调用 `trace-report`，采集 mcTracer / CycleTrace / mcProfiler 三类证据定位瓶颈
- 瓶颈驱动的优化方向选择：从 tile 拓扑、shared memory layout、pipeline、MMA builtin 等技术中匹配当前最有效的改动
- 每次迭代自动 benchmark 并解析四标签输出，追加结构化迭代日志 `ITERATIONS.md`
- 默认自主跑到停止条件，无需逐轮人工确认；收尾时自动把 HEAD 固定到 precision 通过且最优的迭代

## 适用场景

- **新 shape 的 GEMM 内核优化**
  对新出现的矩阵维度组合（M×N×K）做端到端调优，自动建工作区、跑基线、profile 并迭代，无需手动分析 profiling 报告。

- **已优化 shape 的进一步压榨**
  对已初步优化的 shape，通过 trace-report 发现更深层瓶颈，在 tile/pipeline/shared memory 层面继续挖掘性能空间。

- **批量 shape 的优化**
  每个 shape 独立维护工作区、git 分支和 `ITERATIONS.md`，互不干扰，可逐个推进。

- **MACA GEMM 性能回归排查**
  MACA 驱动或运行时更新后，重建工作区跑基线并对比 `runtime_ratio`，通过 profiling 数据定位回归来源。

## 支持范围

- **数据类型**：BF16 GEMM，FP32 累加
- **矩阵布局**：A row-major × B col-major
- **参考基准**：cuBLAS（内嵌于测试框架）
- **唯一可编辑内核文件**：`inc/tmp_use.cuh`（不改 `tmp_ori.cuh`、`src/tmp_test.cu`、`run.sh`、`Makefile`）
- **验证闭环**：`bash run.sh 10 100 0` 输出四标签 → trace-report 采集诊断 → git 提交，所有优化结论基于实测数据

## 编排的 Skill

| Skill | 职责 |
|---|---|
| `gemm_builtin_optimizer` | 总控入口：解析参数、初始化 git、跑基线、驱动迭代循环、判定停止条件、收尾固定最佳 HEAD |
| `gemm_builtin_testgen` | 工作区生成：按 `M_N_K` 复制模板单测目录到 `workspace_for_openclaw/<M_N_K>/` 并验证 |
| `trace-report` | 性能诊断：采集 mcTracer / CycleTrace / mcProfiler 证据，生成报告定位瓶颈 |

## 典型输入

- **shape 名**：`M_N_K` 格式的 3 个整数，如 `800_4096_80`
- **容器名**：已安装 MACA 运行时和编译工具链的 Docker 容器，如 `jxie_test`

工作区固定生成于 `/mnt/data_hdd2/user/jxie/work/workspace_for_openclaw/<M_N_K>/`，无需用户预先准备。

## 预期输出

- 优化后的内核 `inc/tmp_use.cuh`，HEAD 指向 precision 通过且 `runtime_ratio` 最优的迭代
- 结构化迭代日志 `ITERATIONS.md`，每次迭代记录假设 / 结果（四标签）/ 分析
- git 分支 `opt/<M_N_K>`，每次迭代一个提交，可回溯回退
- trace-report 产物 `profile-artifacts/<kernel>_v<N>_<tag>/`：诊断报告 `REPORT_<tag>.md`、摘要 `analysis/digest_<tag>.md`、结构化指标 `analysis/metrics_all_<tag>.json`
- 收尾精简报告：最终 `runtime_ratio`、precision、最佳迭代号、停止原因与剩余风险
