# 本次 MHC pre / RMSNorm 案例证据

以下都是本工作区的历史观察，不是硬件或编译器的普遍结论。
工作区文件路径相对 `/home/jcao/github_tilelang`；容器当时挂载为 `/code`，
容器名 `tilef_jcao`。后续任务应检查实际路径和环境，不假定容器永远可用。

## 输入和已测配置

- Torch 语义：`mhc_pre_with_norm/test.py`。
- workload：`hidden_size=4096, sinkhorn_repeat=20, mhc_mult=4,
  num_tokens=7937, hc_mult3=24`，标注 `n_splits=16` 是初始实现策略。
- 最佳已测 projection：BM64、BK64、stages=1、threads=64、split-K=4，
  split-major partials、整块 `T.copy` partial store。
- 最佳已测 epilogue：每 token 一 CTA、直接 residual global load、128 threads，
  gate/Sinkhorn/BF16 mix/RMSNorm 融合。有效 token 补齐为 8000，返回裁回 7937。
- device 路径 FP32 projection 权重转 BF16；原始示例 projection 是 TF32。
- 随机输入参考生成在 `mhc_pre_with_norm_foundry/test_mhc_pre_c500.py`：
  `fn` 约 `1e-4`，scale/base/norm weight 约 `0.1`。本例通过不能外推任意权重。

## 哪些方向有效，哪些失败

证据源：`mhc_pre_with_norm_foundry/ITERATIONS.md` 及每个 candidate 的 JSON。

| 比较 | 历史观察 | 下次怎么用 |
|---|---|---|
| residual shared staging→direct global | epilogue 约 941→446 us | 优先测试去掉无效 staging，不假定 shared 一定更快 |
| row-major→split-major partials | row-major 较慢 | 同时看 producer store 与 consumer merge 代价 |
| 每 token/256 hidden CTA + 独立 norm | pipeline 约 6025 us，明显较慢 | CTA 数和重复 gate/Sinkhorn 可能抵消并行收益 |
| 1024/2048 hidden 分块 + 独立 norm | 也未胜出 | 比较完整 pipeline，不只看某个拆分阶段 |
| split-K 1 / 2 / 4 / 8 | 最终组合 split4 较好 | 并行度、partial 流量和 merge 工作量需要一起测 |
| partial 逐元素 store→整块 T.copy | 静态 race warning 消失 | 检查实际映射和 dump，不能靠禁用 checker |
| epilogue 256→128→64 threads | pipeline 959.67→834.28→839.32 us | 线程少不一定一直更快；分别调整两阶段线程数 |

第 05 轮这些结构变化直接写在 TileLang 中，没有对应结构 HIR。
第 10 轮补的是一个语义 twin，不能反称第 05 轮走过完整 HIR 结构优化流程。

## HIR / twin 的确切历史

- `00-baseline/foundry/`：4 个 shape 特化 HIR，3 个小 shape 加目标 shape；
  不是 4 次结构优化。
- 01–09：没有新增 HIR，保存的是 TileLang / TIR / MACA 候选。
- `10-runtime-twin/semantic.py`：新增 `(64,4,256)` 小 shape 语义模型，
  显式 weighted reduction `keepdim=False` 与输出 `[B,C]`。
- 第 10 轮一个 `MHCPreTwin` 类、三种线程配置，共用同一 HIR。
  三个 final candidate 的 HIR 文件只是副本。
- 初次调试曾错误地认为 softmax denominator 需要 epsilon，最终已撤回；
  以 Torch `softmax + eps` 为准。device epilogue 多出的 denominator epsilon
  是实际保留的微小语义差别，需要报告和验证，不应抹掉。
- HIR-vs-Torch 三个 seed 在小 shape 上通过；strict twin FP32 max-abs≤2e-6，
  BF16 max-abs≤0.004。full target 检查独立执行，未声称小 shape 证明全部输入。

## 同输入 C500 比较结果

每行是一次独立环境实测；原始 split1、当前 split4，kernel-only、10 launches×7 samples。

| 结果目录 | 环境 | 原始 pipeline | 当前 pipeline | 加速 |
|---|---|---:|---:|---:|
| `10-runtime-twin/original-comparison` | 旧 vendored TileLang 环境 | 1868.24 us | 838.89 us | 2.23x |
| `11-installed-tilelang/comparison` | 0.1.15+maca.git90d49f35 | 1867.93 us | 879.59 us | 2.12x |
| `12-installed-tilelang/comparison` | 0.1.15+maca | 1806.85 us | 810.29 us | 2.23x |

以上目录都在 `mhc_pre_with_norm_foundry/iterations/`。
最后一行独立 epilogue：原始 289.74 us，当前 260.22 us（1.11x）。
它们消费各自 projection 产生的不同份数 partial。
两边在历史容差 `atol=0.04, rtol=0.02` 下通过；最大误差：
原始 `(1.192e-7,1.490e-7,0.0078125)`，当前 `(1.788e-7,4.470e-7,0.00390625)`。
不能把跨环境差异全部归因于编译器，也不能把 BF16/TF32 路径称为同精度运算。

## 可直接查阅的代码入口

- `mhc_pre_with_norm_foundry/iterations/10-runtime-twin/c500_operator.py`：
  buffered callable。输出复用，下次调用会覆盖；同一实例不支持并发 stream。
  wrapper 含输入 copy，kernel-only 性能不包含它。
- 同目录 `runtime_twin.py`、`prepare_weights.py`、`validate.py`：
  twin、checkpoint 和 HIR-vs-Torch 示例。依赖当前 TileFoundry API，使用前检查。
- 同目录 `run_round.py`：三个配置的 strict check→target benchmark。
  已存在输出时会停止；不要直接覆盖历史目录。
- `mhc_pre_with_norm_foundry/iterations/12-installed-tilelang/compare_installed.py`：
  更新环境后成对计时示例，任务独立 cache、source hash、environment、TIR/MACA dumps。
  使用时复制至新目录并核对相对路径，不能原地重跑覆盖旧输出。
