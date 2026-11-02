# MACA C500 GEMM 内核优化助手使用样例

只需提交 `<M_N_K> <Docker容器名>`，Agent 即自动建工作区、跑基线、profile 并自主迭代优化，直到跑赢 cuBLAS 或命中停止条件。

## 使用要点

- **无需预先准备工作区**：工作区不存在时，Agent 会自动调用 `gemm_builtin_testgen` 从模板按 shape 生成整套单测目录到 `workspace_for_openclaw/<M_N_K>/` 并验证。
- **自动初始化 git**：Agent 自动建分支 `opt/<M_N_K>` 并提交基线，每次迭代一个提交，可回溯回退。
- **自主跑到停止条件**：默认不逐轮停下确认，持续执行 `profile → 修改 → benchmark → 记录 → commit`。仅在硬阻塞（容器不可用、`run.sh` 跑不起来、四标签缺失、trace 采集三次仍失败）时才打断用户。
- **停滞自动重 profile**：连续 3 次迭代改进 <5% 时，自动重新调用 `trace-report` 采集最新 profiling 数据再决定方向，不盲目猜测。
- **收尾固定最佳 HEAD**：命中停止条件后，Agent 自动把 HEAD 切到 precision 通过且 `runtime_ratio` 最优的迭代。

## 推荐提问

**方式一：全新优化任务**

```text
800_4096_80 jxie_test
```

直接给 `<M_N_K> <容器名>` 即可。Agent 会自动建工作区、跑基线、profile 并自主迭代。

**方式二：附带任务描述**

```text
优化 MACA GEMM 内核 800_4096_80，容器 jxie_test，目标降低 time_macabuiltin、跑赢 cuBLAS。
```

shape 和容器名是必需参数，其余描述会作为优化偏好被采纳。

**方式三：指定优化方向（已知瓶颈类型）**

```text
优化 MACA GEMM 内核 128_16_2048，容器 jxie_test。
K 维较大，优先从减少同步开销、加宽 N tile 方向入手。
```

Agent 会在自主迭代中优先尝试指定方向，再结合 trace-report 证据调整。

## 使用说明

- **最佳实践**：提交前确认 `docker exec <容器名> sh -lc 'echo ok'` 返回 ok，确保容器可达。
- **证据闭环**：所有优化结论基于 `bash run.sh 10 100 0` 的四标签实测输出（`<time_cublas>`、`<time_macabuiltin>`、`<runtime_ratio>`、`<precision>`）和 trace-report 报告，不会仅凭源码推测给出结论。
- **唯一可修改文件**：Agent 只会修改 `inc/tmp_use.cuh`，不会改动 `inc/tmp_ori.cuh`、`src/tmp_test.cu`、`run.sh` 或 `Makefile` 来制造性能提升。
- **正确性优先**：`precision=True` 必须成立，precision 失败的版本不更新 best；错误结果的速度提升无意义。
- **回退策略**：每次迭代都有 git 提交，性能退化或精度失败时可回到任一历史提交；收尾时 HEAD 自动指向最佳迭代。
- **停止条件**：达成目标 `runtime_ratio`（跑进 cuBLAS 邻域）、约 30 次迭代无改进且 profiling 显示已达物理极限、或 `ITERATIONS.md` 记录了 30+ 个不同方向，任一即停。
