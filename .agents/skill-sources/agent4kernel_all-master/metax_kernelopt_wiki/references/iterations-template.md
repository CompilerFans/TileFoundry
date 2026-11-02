# MACA C500 算子优化迭代记录

## 运行信息

- 宿主机单测目录：
- 容器内单测目录：
- 开始时间：
- 结束时间：
- 验证容器：用户指定容器
- 验证命令：`cd <container_unit_test_dir> && export MACA_PATH=/opt/maca/ && bash run.sh`

## 目标签名

- 算子：
- 家族：
- Dtype：
- Shape：
- Layout：
- 元素数量：
- 主要瓶颈判断：
- 关键假设：
- 不确定性：

## 参考文件读取记录

只记录本次实际读取的 `maca_operator_skill/` 文件。不要记录未读取文件。

| 阶段/轮次 | 参考文件 | 类型 | 触发原因 | 策略影响 |
|---|---|---|---|---|
| 理解 | `maca_operator_skill/references/routing.md` | routing | 选择 family/issue 路由 |  |
| 理解 | `maca_operator_skill/references/hardware/c500.md` | hardware | 固定 C500 硬件上下文 |  |
| 理解 | `maca_operator_skill/references/verification.md` | verification | 固定容器与输出标签 |  |
| 理解 | `maca_operator_skill/references/operator_families/<family>.md` | family | 已识别算子家族 |  |
| 性能 | `maca_operator_skill/references/issues/<issue>.md` | issue | 观测到失败或瓶颈标签 |  |

## Baseline

- 原始文件：`inc/tmp_check.cuh`
- 优化文件：`inc/tmp_use.cuh`
- Round 0 命令：
- Round 0 输出：
  - `<time_before_opt>`：
  - `<time_after_opt>`：
  - `<runtime_ratio>`：
  - `<precision>`：

## Iteration Summary

| Round | Title | Commit | `<precision>` | `<runtime_ratio>` | Status | Stall Reanalysis |
|---:|---|---|---|---:|---|---|
| 0 | baseline |  |  |  | baseline | no |

## Iterations

### 迭代 N: <优化方向>

**目标**: <本轮只验证一个主要思路>
**假设**: <预期改进内容>
**参考依据**: <family/issue/case/trace 结论>
**变更**: <改了什么>
**结果**:
- **commit**: `<sha>`
- **compiled**: True/False
- `<time_before_opt>`: X.XXX ms
- `<time_after_opt>`: X.XXX ms
- `<runtime_ratio>`: X.XX
- `<precision>`: True/False
**分析**: <发生了什么，为什么>
**决策**: 保留 / 回退
**停滞重分析**: 未触发 / 已触发（`profile-artifacts/<kernel>_v<N>_stall/`）
**下一步**: <下一轮方向或停止理由>

## Final Result

```xml
<time_before_opt></time_before_opt>
<time_after_opt></time_after_opt>
<runtime_ratio></runtime_ratio>
<precision></precision>
```

- 最终保留文件：
- 最终保留策略：
- Rejected variants：
- 是否达到 `<runtime_ratio> < 0.8`：
- 剩余风险：
