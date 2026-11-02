# MACA Agent Skills

[English](README_EN.md) | 中文

![MACA Agent Skills](docs/assets/maca-skills-banner.svg)

面向 MetaX GPU / MXMACA 平台的 Agent Skills 仓库，26 个可安装 skill，默认安装到 Codex，兼容 Claude Code、Gemini CLI 与 Cursor。

## 一等公民：MACA Kernel Dev Workflow

本项目以 **`maca-kernel-dev-and-opt`** 作为一等公民：它不是某个单点优化技巧，而是 MXMACA kernel/operator 从需求、路径选择、测量、调优到交付门禁的主流程协调器。其他 skill 都是围绕这条主线工作的专业分流：当某个问题已经明确落在 TileLang、mcTriton、CuTe、mcCUB、mcBLAS、Runtime API、Kernel Doctor 或 profiling 工具上，可以直接进入对应专业 skill；当需要重新判断实现层级、性能目标、瓶颈归因或是否停止下钻时，再回到 `maca-kernel-dev-and-opt`。

核心原则是 **按目标推进、按证据停止**：优先停在满足正确性、性能目标和集成约束的最高层实现；只有 torch/调库层、DSL 层无法满足目标，或用户明确要求源码控制时，才继续下钻到 MACA C/C++/CuTe/builtin。

```mermaid
flowchart TD
    W["maca-kernel-dev-and-opt<br/>主流程协调器"] --> P0["Phase 0<br/>需求与目标<br/>shape / dtype / reference / stop gate"]
    P0 --> P1["Phase 1<br/>算法分类<br/>tensor-core / memory / mixed / irregular"]
    P1 --> R0["Roofline + 并发预判<br/>memory-bound / compute-bound / latency-bound"]
    R0 --> L1{"实现层级 1<br/>torch / 调库"}
    L1 -->|可表达需求| LIB["maca-mcpytorch<br/>maca-mcblas-api<br/>maca-mcthrust-api"]
    LIB --> G1{"达成目标?"}
    G1 -->|是| SHIP["验证交付<br/>停在当前层"]
    G1 -->|否| L2{"实现层级 2<br/>DSL"}
    L2 --> DSL["maca-tilelang<br/>maca-triton"]
    DSL --> G2{"达成目标?"}
    G2 -->|是| SHIP
    G2 -->|否| L3{"实现层级 3<br/>MACA C/C++"}
    L3 --> CPP["maca-cute<br/>maca-cpp-programming<br/>maca-cub<br/>maca-mxcc-builtins"]
    CPP --> G3{"达成目标?"}
    G3 -->|是| SHIP
    G3 -->|否| OPT["测量归因与优化闭环"]
    OPT --> PROF["maca-kernel-profiling<br/>maca-profiling-tools"]
    PROF --> TUNE["maca-kernel-optimization<br/>maca-parallel-patterns<br/>maca-gemm-optimization<br/>maca-runtime-optimization<br/>maca-kernel-doctor"]
    TUNE --> API["maca-runtime-api<br/>必要时查询 Runtime API 语义"]
    API --> TUNE
    TUNE --> R0
    style W fill:#fff3cd,stroke:#ffc107
    style SHIP fill:#d4edda,stroke:#28a745
```

## PDCA Loop：四阶段怎么干

`maca-kernel-dev-and-opt` 的 Phase 0-6 按 PDCA 闭环推进：每一轮只围绕一个明确目标或一个主要瓶颈行动，先计划、再落地、再检查，最后把结果标准化或带入下一轮。PDCA 不是只描述“首版实现”的线性流程；首次循环通常产出 baseline，后续循环则执行本轮优化、修复或换路径动作。关键是**当前层达标就停止，未达标才带着证据进入下一轮**。

```mermaid
flowchart LR
    P["P - Plan<br/>Phase 0-1 或上一轮结论<br/>问题、目标、本轮假设、路径方案"]
    D["D - Do<br/>Phase 2/4/5<br/>baseline 或本轮优化执行"]
    C["C - Check<br/>Phase 3<br/>测量、归因、目标门禁"]
    A["A - Act<br/>Phase 6 或下一轮入口<br/>标准化交付或固化下一轮问题"]
    S["Stop<br/>停在 torch/调库、DSL 或 MACA C/C++ 当前达标层"]

    P --> D --> C --> A
    A -->|已达目标| S
    A -->|未达目标或风险未闭合| P
```

| PDCA 阶段 | 对应主流程 | 具体怎么干 | 输出 / 门禁 |
|:--|:--|:--|:--|
| **P - 计划** | 首次循环：Phase 0 需求分析 + Phase 1 算法本质分析；后续循环：上一轮 C/A 的偏差结论 | 首次循环先写清楚要解决的算子问题：数学语义、shape、dtype、layout、scale/bias/mask 等约束；定义 reference、目标 TFLOPS/GB/s/latency、对标对象、目标 shape、允许误差和停止门槛；再做算法分类、Roofline + 并发预判，选择最高层且最短可验证路径。后续循环不重复泛化需求，而是基于上一轮测量偏差，明确本轮假设、一个主要改动、预期收益和验收标准。P 阶段只做算法分析、结构方案和路径选择，不写 kernel/调用实现。 | 产出问题定义、目标门槛、测试 shape、候选实现层级、需要分流的 skill 和本轮行动方案；如果目标、假设或验收标准不清楚，不能进入实现。 |
| **D - 执行** | 首次循环：Phase 2 baseline 落地；后续循环：Phase 4 高层/DSL 优化或 Phase 5 源码级优化动作 | 按计划进入对应专业 skill。首次循环把 P 阶段的算法/结构方案实现成可运行 baseline：`maca-mcpytorch` / `maca-mcblas-api` / `maca-mcthrust-api`、`maca-tilelang` / `maca-triton`、`maca-cute` / `maca-cpp-programming` / `maca-cub` / `maca-mxcc-builtins`。后续循环执行本轮唯一主改动，例如参数/autotune/调用方式调整、Runtime 编排、Kernel Doctor 指出的资源修复、源码级修改，或路径切换后的新 baseline。 | 产出可运行实现、本轮改动记录、小尺寸正确性结果和 latency；正确性不过不进入性能调优，先修实现。 |
| **C - 检查** | 每轮 D 之后都回到 Phase 3 基线测量与瓶颈分析 | 对照 P 阶段目标检查实际结果：计算 TFLOPS 或 GB/s，做 memory-bound / compute-bound 的 Roofline 判断，并用 AP 覆盖率、occupancy、timeline、源码/IR/API 路径检查补充 latency-bound、sync-bound 或 math path 问题；明确“达标、差距小、结构错、并发不足、资源受限、runtime 开销高”等分类。 | 产出测量报告、偏差原因、主导瓶颈和下一步决策；没有测量证据，不下性能结论。 |
| **A - 处理** | 达标时进入 Phase 6 验证交付；未达标时形成下一轮 P 的输入 | 如果已达目标，把当前层实现标准化：多 shape correctness、性能回归、交付层级、停止理由和已知风险写清楚，停在当前层交付；如果未达目标，先总结本轮结果，不直接连续乱改，把未解决问题固化成下一轮 P：高层参数/autotune/调用方式优化、Runtime 编排优化、Kernel Doctor 静态诊断、源码级修改，或回 Phase 1 换算法结构。 | 达标则形成交付记录和回归基线；未达标则形成下一轮 PDCA 的问题、假设、行动项和验收标准。 |

## 主流程依赖的 Skill

| 主流程节点 | 依赖 skill | 职责 | 分流 / 回流关系 |
|:--|:--|:--|:--|
| 需求、目标、停止门禁 | `maca-kernel-dev-and-opt` | 明确数学语义、shape/dtype、reference、目标 TFLOPS/GB/s/latency、停止条件 | 目标或路径不清楚时留在主流程；专项问题明确时分流 |
| 平台与设备准备 | `maca-platform-guide`, `maca-mx-smi` | 平台上手、环境 readiness、设备状态、利用率、persistence mode | 只提供环境证据；性能结论回到 profiling / 主流程 |
| torch / 调库层 | `maca-mcpytorch`, `maca-mcblas-api`, `maca-mcthrust-api` | 优先验证框架和库调用能否覆盖需求 | 达标即交付；语义缺失、layout/copy 开销过大或性能不达标时进入 DSL 层 |
| DSL 层 | `maca-tilelang`, `maca-triton` | 已选 DSL 路径或已有 kernel 的实现、迁移、调参、生成代码/IR 检查 | 达标即交付；后端能力不足或需要源码级控制时进入 C/C++ 层 |
| MACA C/C++ 层 | `maca-cute`, `maca-cpp-programming`, `maca-cub`, `maca-mxcc-builtins` | CuTe/mctlass 原语、C++ 语义、mcCUB reduce/scan、底层 builtin | 代码级实现后回到主流程做 correctness、benchmark、profiling |
| CUDA 迁移入口 | `maca-cu-bridge-porting` | 既有 CUDA 工程迁移到 MXMACA，处理 cucc/make_maca/cmake_maca 和 PTX 风险 | 可编译可运行后回主流程做目标门禁和优化 |
| 编译构建 | `maca-mxcc-compiler-guide`, `maca-mxcc-options` | mxcc 编译/链接/设备链接流程，flag 语义和资源选项 | 编译问题在构建 skill 内解决；性能影响必须回到 benchmark 证明 |
| Runtime API 查询 | `maca-runtime-api` | Runtime API、API 编程指南、stream/event/memcpy/capture 等语义查询 | API 语义作为证据返回 runtime 优化或主流程；不直接替代 benchmark |
| 测量与归因 | `maca-kernel-profiling`, `maca-profiling-tools` | GPU event、torch.profiler、mcProfiler/mcTracer、kernel-vs-copy/sync 拆分、roofline/occupancy/stall 证据 | 归因结果回主流程，决定进入 kernel/runtime/GEMM/doctor 分支 |
| 优化落地 | `maca-kernel-optimization`, `maca-parallel-patterns`, `maca-gemm-optimization`, `maca-runtime-optimization`, `maca-kernel-doctor` | kernel 内调优、结构选型、GEMM 专项、host/device orchestration、静态资源诊断 | 每轮优化后回到主流程重新验证正确性和目标门禁 |
| 验证交付 | `maca-kernel-dev-and-opt` | 多 shape correctness、性能回归、交付层级确认 | 只要当前层满足目标，就停止继续下钻 |
| **TBC** benchmark 设计 | `maca-benchmark-design` (TBC) | 测试矩阵设计、shape sweep、统计严谨性、性能基线定义 | 主流程需求阶段分流；基线数据回到主流程做目标门禁 |
| **TBC** roofline 计算器 | `maca-perf-model` (TBC) | arithmetic intensity → 带宽/峰值公式、roofline 计算器 | 嵌入 profiling 阶段；计算结果回到主流程判断瓶颈类型 |
| **TBC** 自动化测试 | `maca-test-framework` (TBC) | 正确性验证 + 性能回归检测、自动化测试框架 | 验证交付阶段分流；测试结果回到主流程做交付门禁 |

## 专业 Skill 分流图

```mermaid
flowchart LR
    W["maca-kernel-dev-and-opt<br/>目标门禁与总路由"]

    W --> ENV["环境/设备<br/>maca-platform-guide<br/>maca-mx-smi"]
    W --> LIB["torch / 调库<br/>maca-mcpytorch<br/>maca-mcblas-api<br/>maca-mcthrust-api"]
    W --> DSL["DSL 实现<br/>maca-tilelang<br/>maca-triton"]
    W --> SRC["MACA C/C++ 实现<br/>maca-cute<br/>maca-cpp-programming<br/>maca-cub<br/>maca-mxcc-builtins"]
    W --> BUILD["编译构建<br/>maca-mxcc-compiler-guide<br/>maca-mxcc-options"]
    W --> RAPI["Runtime API<br/>maca-runtime-api"]
    W --> MIG["CUDA 迁移<br/>maca-cu-bridge-porting"]
    W --> MEASURE["测量归因<br/>maca-kernel-profiling<br/>maca-profiling-tools"]
    W --> OPT["优化诊断<br/>maca-kernel-optimization<br/>maca-parallel-patterns<br/>maca-gemm-optimization<br/>maca-runtime-optimization<br/>maca-kernel-doctor"]

    ENV --> W
    LIB --> W
    DSL --> W
    SRC --> W
    BUILD --> W
    RAPI --> W
    MIG --> W
    MEASURE --> W
    OPT --> W
```

## Skill 分组

| 分组 | Skill | 说明 |
|:--|:--|:--|
| 主流程 | **maca-kernel-dev-and-opt** | 一等公民；负责路径选择、目标门禁、跨 skill 编排和回流 |
| 平台支撑 | **maca-platform-guide**, **maca-mx-smi** | 平台 readiness、设备状态与运行环境证据 |
| 框架 / 调库 | **maca-mcpytorch**, **maca-mcblas-api**, **maca-mcthrust-api** | 优先尝试最高层、最易维护的实现路径 |
| DSL | **maca-tilelang**, **maca-triton** | 已选 DSL 路径或已有 kernel 的实现、迁移、调试、autotune、源码/IR 检查 |
| C++ / 原语 | **maca-cute**, **maca-cpp-programming**, **maca-cub**, **maca-mxcc-builtins** | 源码级控制、CuTe/mctlass、C++ 语义、reduce/scan、底层 builtin |
| API / 编译 / 迁移 | **maca-runtime-api**, **maca-mxcc-compiler-guide**, **maca-mxcc-options**, **maca-cu-bridge-porting** | Runtime API 查询、mxcc 构建、flag 语义、CUDA 工程迁移 |
| 测量 / 工具 | **maca-kernel-profiling**, **maca-profiling-tools** | benchmark 设计、GPU 计时、profiler / tracer 工具采集与解释 |
| 优化 / 诊断 | **maca-kernel-optimization**, **maca-parallel-patterns**, **maca-gemm-optimization**, **maca-runtime-optimization**, **maca-kernel-doctor** | kernel 内优化、结构选型、GEMM 专项、runtime overlap、静态资源诊断 |
| 媒体编解码 | **maca-ffmpeg**, **maca-mcjpeg**, **maca-vpu** | FFmpeg 命令行（h264/hevc/av1 等 mxenc/mxvid + metax filter）、mcJPEG 硬件 JPEG 编解码、VPU 视频编解码 C API |
| 待建 (TBC) | **maca-benchmark-design**, **maca-perf-model**, **maca-test-framework** | benchmark 设计、roofline 计算器、自动化测试框架 |

## Skill 调用链

Skill 之间通过 triage 规则相互路由。以下为典型场景的调用链：

**① 从零开发 kernel**：
```
maca-kernel-dev-and-opt（全流程编排）
  → maca-tilelang / maca-triton（实现）
  → maca-mxcc-compiler-guide（编译）
  → maca-kernel-profiling（定位瓶颈）
  → maca-kernel-optimization（优化）
  → maca-kernel-doctor（静态诊断）
  → 迭代直到达标
```

**② GEMM 性能不达标**：
```
maca-gemm-optimization
  ├── 瓶颈不明 → maca-kernel-profiling → maca-kernel-optimization
  ├── 寄存器/shared memory 限制 → maca-kernel-doctor
  ├── 需要 CuTe 原语 → maca-cute
  ├── 需要并行模式（split-K/persistent） → maca-parallel-patterns
  ├── barrier/sync 开销 → maca-runtime-optimization
  └── 参考 mcBLAS 性能 → maca-mcblas-api
```

**③ CUDA 代码迁移到 MACA**：
```
maca-cu-bridge-porting
  ├── C++ 语义问题 → maca-cpp-programming
  ├── 编译器/链接错误 → maca-mxcc-compiler-guide
  ├── Runtime API 问题 → maca-runtime-api
  └── 迁移后性能差 → maca-kernel-profiling → maca-kernel-optimization
```

**④ Kernel 慢，不知道为什么**：
```
maca-kernel-profiling（测量、分类、归因）
  ├── memory-bound → maca-kernel-optimization（coalescing、向量化）
  ├── compute-bound → maca-kernel-optimization（MMA、unroll）
  ├── occupancy 受限 → maca-kernel-doctor（寄存器/shared memory 诊断）
  ├── bank conflict → maca-kernel-optimization（shared layout、swizzle）
  ├── sync/barrier 开销 → maca-runtime-optimization
  └── 需要结构模板 → maca-parallel-patterns
```

**⑤ 搭建开发环境 / 初次使用 MXMACA**：
```
maca-platform-guide（平台快速上手）
  ├── 设备状态查询 → maca-mx-smi
  ├── C++ 编程语义 → maca-cpp-programming
  └── 编译器用法 → maca-mxcc-compiler-guide
```

**⑥ 自定义 kernel 集成到 PyTorch**：
```
maca-mcpytorch
  ├── 需要写高性能 kernel → maca-kernel-dev-and-opt / maca-tilelang / maca-triton
  ├── 需要调库 → maca-mcblas-api
  └── CUDA 迁移 → maca-cu-bridge-porting
```

**⑦ 正确性调试（输出结果不对）**：
```
(TBC) maca-test-framework
  当前可用路径：
  maca-kernel-dev-and-opt（Phase 6 验证阶段）
  → maca-kernel-doctor（静态诊断：越界、shared memory 冲突）
  → maca-mxcc-options（`-g -device-debug` 调试编译）
```

## 安装

```bash
# 默认安装到 Codex；--agent 选择 claude/gemini/cursor
bash install.sh
bash install.sh --agent claude

# 无法使用软链接时可改为全量复制
bash install.sh --copy
```

安装脚本默认采用混合模式：`SKILL.md` 直接复制，`references/`/`scripts/`/`agents/` 软链接回仓库。脚本结束时自动验证。详见 [INSTALL.md](INSTALL.md)。

### 安装目标

| 工具 | 安装路径 | 命令 |
|:-----|:---------|:-----|
| Codex | `~/.agents/skills/` | `bash install.sh` |
| Claude Code | `~/.claude/skills/` | `bash install.sh --agent claude` |
| Gemini CLI | `~/.gemini/skills/` | `bash install.sh --agent gemini` |
| Cursor | `~/.cursor/skills/` | `bash install.sh --agent cursor` |

## 当前目录状态

- `maca-skills/`：26 个可安装本地 skill 目录，是仓库主体。
- `reference/`：当前包含 `cu-bridge-docs/`、`cuda-agent/`、`metax-docs/` 3 组本地参考资料。
- `scripts/`：PDF 文本提取脚本。
- `docs/maca-kernel-workflow-skill-stages.csv`：主流程阶段与 skill 分工的机器可读清单。
- `docs/assets/`：3 个 SVG 视觉素材。
- 根目录文档：`README.md`、`README_EN.md`、`maca-skills-summary.md`、`INSTALL.md`、`THIRD_PARTY_NOTICES.md`、`AGENTS.md`、`CLAUDE.md`。

```text
.
├── README.md
├── README_EN.md
├── maca-skills-summary.md
├── INSTALL.md
├── THIRD_PARTY_NOTICES.md
├── AGENTS.md
├── CLAUDE.md
├── install.sh
├── update-docs.sh
├── docs/
│   ├── maca-kernel-workflow-skill-stages.csv
│   └── assets/
│       ├── maca-skills-banner.svg
│       ├── maca-skills-title-banner.svg
│       └── metax-logo-official.svg
├── scripts/
│   └── extract_pdf_text.py
├── maca-skills/
│   ├── maca-cpp-programming-skill/
│   ├── maca-cu-bridge-porting-skill/
│   ├── maca-cub-skill/
│   ├── maca-cute-skill/
│   ├── maca-ffmpeg-skill/
│   ├── maca-kernel-dev-and-opt-skill/
│   ├── maca-gemm-optimization-skill/
│   ├── maca-kernel-doctor-skill/
│   ├── maca-kernel-optimization-skill/
│   ├── maca-kernel-profiling-skill/
│   ├── maca-mcblas-api-skill/
│   ├── maca-mcjpeg-skill/
│   ├── maca-mcpytorch-skill/
│   ├── maca-mcthrust-api-skill/
│   ├── maca-mx-smi-skill/
│   ├── maca-mxcc-builtins-skill/
│   ├── maca-mxcc-compiler-guide-skill/
│   ├── maca-mxcc-options-skill/
│   ├── maca-parallel-patterns-skill/
│   ├── maca-platform-guide-skill/
│   ├── maca-profiling-tools-skill/
│   ├── maca-runtime-api-skill/
│   ├── maca-runtime-optimization-skill/
│   ├── maca-tilelang-skill/
│   ├── maca-triton-skill/
│   └── maca-vpu-skill/
└── reference/
    ├── cu-bridge-docs/
    ├── cuda-agent/
    └── metax-docs/
```

## 维护与更新

```bash
# 批量刷新内置 PDF 的可检索文本
bash update-docs.sh

# 只刷新单个 PDF
python scripts/extract_pdf_text.py --pdf <file>.pdf --out <file>.txt --force

# 安装依赖
python -m pip install pypdf

# 检索关键词
rg -n "keyword" maca-skills/*/references
```

## 参考与致谢

- `reference/cu-bridge-docs/`
- `reference/cuda-agent/`
- `reference/metax-docs/`

第三方引用与许可边界说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
