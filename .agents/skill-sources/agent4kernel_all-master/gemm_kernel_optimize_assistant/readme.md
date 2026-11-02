# MACA C500 GEMM Builtin Optimizer

基于 Claude Code 的 MACA C500 GEMM 算子自动优化框架，驱动 **profile → 修改 → benchmark → 记录 → commit** 循环，自动迭代优化直到性能达标。

## 项目结构

```
builtin_c_opt/
├── .claude/skills/
│   ├── gemm_builtin_optimizer/    # 主优化 skill（驱动迭代循环）
│   │   ├── SKILL.md               #    skill 定义与工作流
│   │   └── reference/             #    参考材料（架构/优化/builtin 文档）
│   ├── gemm_builtin_testgen/      # 子 skill（创建单元测试工作区）
│   │   ├── SKILL.md
│   │   └── reference/template/    #    工作区模板
│   └── trace-report/              # 子 skill（性能采集与瓶颈诊断）
│       ├── SKILL.md
│       ├── scripts/               #    采集脚本（mcTracer/CycleTrace/mcProfiler）
│       └── reference/             #    采集规范与诊断文档
├── workspace/                     # 各 shape 的优化工作区（按 M_N_K 命名）
│   └── <M_N_K>/
│       ├── inc/tmp_use.cuh        # 优化目标内核（可修改）
│       ├── inc/tmp_ori.cuh        # 基线内核（只读参考）
│       ├── src/tmp_test.cu        # 测试框架（cuBLAS 对照）
│       ├── run.sh                 # 编译 + 性能测试 + 正确性检查
│       ├── Makefile
│       ├── ITERATIONS.md          # 迭代记录
│       └── profile-artifacts/     # profiling 产物目录
└── README.md
```

## 环境要求

- **容器**: `metax_gemm_opt`（含 MACA 工具链、cuBLAS）
- **编译器**: `/opt/maca/tools/cu-bridge/bin/cucc`（容器里已配置）
- **Profiling 工具**: mcTracer / cycle-trace-ng / mcProfiler（容器里已配置）
- **Git**: 工作区在共享文件系统上，宿主机和容器内均可操作（容器里已配置）

## 使用方法

```bash
# 1. 进入项目目录
cd /home/ailab/mx_jxie/builtin_c_opt

# 2. 启动 Claude Code
claude --dangerously-skip-permissions --model claude-opus-4-8

# 3. 输入优化指令
/gemm_builtin_optimizer <M_N_K> <容器名> 在容器内创建单元测试并优化，直到达到停止条件，中途不要停下来
```

**参数说明**：
- `<M_N_K>` — 算子 shape，格式为 `M_N_K`（如 `128_512_1124`）
- `<容器名>` — Docker 容器名（如 `metax_gemm_opt`）

如果 `workspace/<M_N_K>/` 下没有对应单元测试，会自动从调用gemm_builtin_testgen skill模板创建并验证。

## 当前效果

日志位置：`/home/ailab/mx_jxie/builtin_c_opt/workspace/<M_N_K>/ITERATIONS.md`

`runtime_ratio` = MACA Builtin 耗时 / cuBLAS 耗时，**< 1.0 表示快于 cuBLAS**。

| Shape | Ratio | 备注 |
|-------|------:|------|
| 1500_256_40 | 0.68 | 快于 cuBLAS |
| 5000_128_32 | 0.66 | 快于 cuBLAS |
| 64_64_64 | 0.69 | 快于 cuBLAS |
| 4096_256_64 | 0.84 | 快于 cuBLAS |
| 1024_512_64 | 0.88 | 快于 cuBLAS |
| 512_512_144 | 0.97 | 快于 cuBLAS |
| 128_512_1124 | 1.06 | 与 cuBLAS 持平 |
| 800_4096_80 | 1.14 | 接近 cuBLAS |
| 2048_2048_64 | 1.36 | — |
| 1024_16_4096 | 1.85 | 极端窄 N |
| 300_5000_256 | 1.98 | 极端宽 N |

> 模型: deepseek-v4-pro

## 优化流程

1. **参数解析** — 提取 M_N_K、容器名，确定工作区路径
2. **创建单元测试** — 从模板复制工作区，在容器内验证编译和正确性
3. **基线测试** — 运行 `bash run.sh 500 500 0` 获取 cuBLAS 对照数据
4. **性能分析** — 调用 trace-report 采集 CycleTrace/mcProfiler 数据
5. **迭代优化** — 每轮：改代码 → benchmark → 记录 → commit，直到满足停止条件
6. **停滞处理** — 连续改进 <5% 时重新 profiling，参考大方向提示表

