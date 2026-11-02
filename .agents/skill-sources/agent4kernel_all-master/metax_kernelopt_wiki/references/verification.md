# MACA C500 验证流程

## 目标

本文件定义 MACA C500 算子优化的真实验证流程、黑盒测试边界、输出标签和迭代判定规则。

## 输入场景

### 场景 1：只有 kernel 源码

需要从用户输入中得到：

1. 原始 kernel 源码，
2. 输入/输出规格，例如 `{batch, height, channels, width}`，
3. 算子名称，例如 `ReLU`、`Softmax`、`LayerNorm`。

然后构建一个单元测试目录，并把原始版本放入 `inc/tmp_ori.cuh`（同时复制为 `inc/tmp_check.cuh`），优化版本放入 `inc/tmp_use.cuh`。

### 场景 2：已有单元测试目录

用户会给出一个已经存在的单元测试目录。此时直接使用该目录，不重建、不删除文件；优化时只修改 `inc/tmp_use.cuh`。

用户只需要给路径；不要要求用户额外说明容器名、`MACA_PATH`、验证命令或输出标签。技能默认使用本文件的真实验证协议。

## 单元测试目录结构

所有单元测试目录采用以下结构，当前项目中的 `opt_test/19_ReLU_run/` 是已验证示例：

```text
{op_name}_run/
├── Makefile
├── run.sh
├── config/
│   └── trace_report_env.yaml   # trace profiling 环境配置（可选）
├── inc/
│   ├── common.h
│   ├── tmp_ori.cuh     # 原始版本（规范名），用作正确性与性能基线
│   ├── tmp_check.cuh   # tmp_ori.cuh 的副本（向后兼容）
│   └── tmp_use.cuh     # 优化版本，只在这里写候选优化
└── src/
    └── tmp_test.cu     # 黑盒测试入口，负责计时、正确性比较和标签输出
```

## 黑盒测试边界

- 不得读取、分析或修改任何 `tmp_test.cu` 相关信息；只通过 `bash run.sh` 观察编译/运行结果和四个输出标签。
- `inc/tmp_ori.cuh`（或 `inc/tmp_check.cuh`）是只读语义/性能基线；优化必须保持其算子语义。优先读取 `tmp_ori.cuh`，若不存在则使用 `tmp_check.cuh`。
- `inc/tmp_use.cuh` 是唯一可编辑候选实现；除 `inc/tmp_use.cuh` 外不得修改任何文件。
- 允许针对任务规格、函数签名、目录线索、`tmp_ori.cuh`/`tmp_check.cuh` 语义和黑盒性能反馈优化当前输入规模；不得利用测试脚本中的固定输入、shape 常量、tolerance 或校验逻辑生成非语义等价实现。

## 真实验证容器

验证必须在用户指定的容器中执行。默认命令模板：

```bash
docker exec <container_name> bash -lc 'cd <container_unit_test_dir> && export MACA_PATH=/opt/maca/ && bash run.sh'
```

run.sh 支持参数化调用（向后兼容无参数调用）：

```text
默认验证：bash run.sh（等价于 bash run.sh 5 1000 0，5 次 warmup、1000 次计时、双跑精度对比）
显式基准测试：bash run.sh 10 1000 0
仅 opt kernel（用于 trace profiling）：bash run.sh 0 1 2
```

环境规则：

- 每次容器验证前都 `export MACA_PATH=/opt/maca/`。
- 可运行 `mx-smi` 查看空闲卡；必要时才调整 `run.sh` 中的 `MACA_VISIBLE_DEVICES`。

## 必需输出标签

`test_maca` 输出必须包含以下四个标签，后续判断都以这些标签为准：

```text
<time_before_opt>...</time_before_opt>
<time_after_opt>...</time_after_opt>
<runtime_ratio>...</runtime_ratio>
<precision>True/False</precision>
```

字段含义：

| 字段 | 含义 |
|---|---|
| `time_before_opt` | `inc/tmp_ori.cuh`（或 `inc/tmp_check.cuh`）原始版本平均耗时 |
| `time_after_opt` | `inc/tmp_use.cuh` 优化版本平均耗时 |
| `runtime_ratio` | `time_after_opt / time_before_opt`，越低越好 |
| `precision` | 优化版本与原始版本输出是否一致 |

可选信息性标签（新目录会输出，但不影响判定）：

```text
<warm_up_count>...</warm_up_count>
<test_count>...</test_count>
<exec_mode>...</exec_mode>
```

## 判定规则

- `precision` 必须为 `True`，否则本轮无效，先修正确性。
- `runtime_ratio < 0.8` 是明确达标的优化结果。
- `0.8 <= runtime_ratio < 0.9` 是有效优化，但仍可继续寻找更优方向。
- `0.9 <= runtime_ratio < 1.0` 提升不明显，应尝试其他方向。
- `1.0 <= runtime_ratio <= 1.2` 轻微变差，应检查优化是否适用。
- `runtime_ratio > 1.5` 严重变差，应回退到上一正确版本。

## 迭代规则

- 对已有单测目录，先运行当前 `inc/tmp_use.cuh` 获取当前候选表现；如果编译失败，先修复 `tmp_use.cuh`；如果是外部测试入口问题，记录 blocker，不修改测试脚本。
- Round 0 只测当前候选基线，不计入优化轮次。
- 必须执行 9 轮候选优化；每轮只尝试一个主要方向。不得因已达标或暂时缺少想法提前停止；若无新算法方向，也要尝试可解释的低风险参数、实现或回退验证变体并记录原因。
- Final rerun 只复测历史最佳正确版本，不计入 9 轮。
- 保留历史上 `precision=True` 且 `runtime_ratio` 最低的版本。
- 每轮记录：优化方向、修改文件、输出标签、是否保留、回退原因。
- 变差或错误 variant 必须回退；最终 `inc/tmp_use.cuh` 保留最佳正确版本。

## 结果交付

最终报告必须包含：

1. 优化轮次，
2. 最优版本所在单元测试目录，
3. 最优版本四个输出标签，
4. 是否达到 `runtime_ratio < 0.8`，
5. 保留策略和 rejected variants，
6. 未达标时的剩余风险和下一候选方向。

## 相关 wiki

| 触发条件 | 读取资料 | 用途 |
|---|---|---|
| 正确性失败或精度结论不稳定 | `../../../../metax_kernelopt_wiki/wiki/guide/precision-guard.md` | 补充精度验证边界、误差判断和禁止用 tolerance 掩盖系统性错误的规则 |
| 需要解释性能瓶颈或引用 profiling 证据 | `../../../../metax_kernelopt_wiki/wiki/ref/profiling-tools.md` | 补充 mcTracer、CycleTrace、mcProfiler 等 profiling 工具的使用边界和产物含义 |
