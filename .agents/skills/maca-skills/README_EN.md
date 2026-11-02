# MACA Agent Skills

English | [中文版](README.md)

![MACA Agent Skills](docs/assets/maca-skills-banner.svg)

Agent Skills repository for MetaX GPU / MXMACA platforms. 26 installable skills, defaulting to Codex, with support for Claude Code, Gemini CLI, and Cursor.

## First-Class Citizen: MACA Kernel Dev Workflow

This project treats **`maca-kernel-dev-and-opt`** as the first-class workflow. It is not a single optimization tip; it is the main coordinator for MXMACA kernel/operator work from requirements and path selection through measurement, tuning, and ship gates. All other skills are specialist branches around this spine. If a task is already scoped to TileLang, mcTriton, CuTe, mcCUB, mcBLAS, Runtime API, Kernel Doctor, or profiling tools, start with that specialist skill; return to `maca-kernel-dev-and-opt` when path selection, performance target, bottleneck attribution, or stop/ship gating must be decided again.

The core rule is **advance by target, stop by evidence**: prefer the highest-level implementation that satisfies correctness, performance, and integration constraints. Only move below torch/library or DSL when that layer cannot meet the target, lacks required semantics, or the user explicitly needs source-level control.

```mermaid
flowchart TD
    W["maca-kernel-dev-and-opt<br/>main coordinator"] --> P0["Phase 0<br/>requirements and targets<br/>shape / dtype / reference / stop gate"]
    P0 --> P1["Phase 1<br/>algorithm classification<br/>tensor-core / memory / mixed / irregular"]
    P1 --> R0["Roofline + concurrency precheck<br/>memory-bound / compute-bound / latency-bound"]
    R0 --> L1{"Layer 1<br/>torch / library"}
    L1 -->|semantics covered| LIB["maca-mcpytorch<br/>maca-mcblas-api<br/>maca-mcthrust-api"]
    LIB --> G1{"Target met?"}
    G1 -->|yes| SHIP["verify and ship<br/>stop at current layer"]
    G1 -->|no| L2{"Layer 2<br/>DSL"}
    L2 --> DSL["maca-tilelang<br/>maca-triton"]
    DSL --> G2{"Target met?"}
    G2 -->|yes| SHIP
    G2 -->|no| L3{"Layer 3<br/>MACA C/C++"}
    L3 --> CPP["maca-cute<br/>maca-cpp-programming<br/>maca-cub<br/>maca-mxcc-builtins"]
    CPP --> G3{"Target met?"}
    G3 -->|yes| SHIP
    G3 -->|no| OPT["measurement and optimization loop"]
    OPT --> PROF["maca-kernel-profiling<br/>maca-profiling-tools"]
    PROF --> TUNE["maca-kernel-optimization<br/>maca-parallel-patterns<br/>maca-gemm-optimization<br/>maca-runtime-optimization<br/>maca-kernel-doctor"]
    TUNE --> API["maca-runtime-api<br/>Runtime API semantics when needed"]
    API --> TUNE
    TUNE --> R0
    style W fill:#fff3cd,stroke:#ffc107
    style SHIP fill:#d4edda,stroke:#28a745
```

## PDCA Loop: How To Run The Four Stages

`maca-kernel-dev-and-opt` runs Phase 0-6 as a PDCA loop. Each iteration targets one concrete goal or one dominant bottleneck: plan the work, execute the smallest useful change, check it against evidence, then standardize the result or carry the unresolved issue into the next loop. PDCA is not only the first baseline implementation path; the first loop usually produces the baseline, while later loops execute one optimization, fix, or path-change action. The rule is to **stop at the current layer once it meets the target, and only continue with evidence**.

```mermaid
flowchart LR
    P["P - Plan<br/>Phase 0-1 or previous-loop result<br/>problem, target, hypothesis, path plan"]
    D["D - Do<br/>Phase 2/4/5<br/>baseline or current-loop action"]
    C["C - Check<br/>Phase 3<br/>measurement, attribution, target gate"]
    A["A - Act<br/>Phase 6 or next-loop input<br/>standardize or capture next problem"]
    S["Stop<br/>ship at torch/library, DSL, or MACA C/C++ current layer"]

    P --> D --> C --> A
    A -->|target met| S
    A -->|target missed or risk open| P
```

| PDCA stage | Workflow phases | How to execute | Output / gate |
|:--|:--|:--|:--|
| **P - Plan** | First loop: Phase 0 requirements + Phase 1 algorithm analysis. Later loops: deviation evidence from the previous C/A result | In the first loop, define the operator problem: math semantics, shape, dtype, layout, scale/bias/mask constraints, reference, target TFLOPS/GB/s/latency, baseline, target shapes, tolerances, and stop threshold. Then classify the algorithm, run the Roofline + concurrency precheck, and choose the highest-level shortest verifiable path. In later loops, do not repeat generic requirements; use the previous measurement gap to define this loop's hypothesis, one primary change, expected gain, and acceptance gate. Plan is for algorithm analysis, structural design, and path selection; it does not write kernel or call-path implementation. | Problem statement, target gate, test shapes, candidate implementation layer, specialist skills to route to, and the action plan for this loop. Do not implement while the target, hypothesis, or acceptance gate is still unclear. |
| **D - Do** | First loop: Phase 2 baseline implementation. Later loops: Phase 4 high-level/DSL optimization or Phase 5 source-level action | Execute through the selected specialist skill. In the first loop, turn the Plan-stage algorithm/structure decision into a runnable baseline: `maca-mcpytorch` / `maca-mcblas-api` / `maca-mcthrust-api`, `maca-tilelang` / `maca-triton`, or `maca-cute` / `maca-cpp-programming` / `maca-cub` / `maca-mxcc-builtins`. In later loops, execute exactly one main change, such as parameter/autotune/call-path tuning, Runtime orchestration, a Kernel Doctor resource fix, source-level modification, or a new baseline after path change. | Runnable implementation, change record for this loop, smoke correctness result, and latency. If correctness fails, fix implementation before performance tuning. |
| **C - Check** | Return to Phase 3 baseline measurement and bottleneck analysis after every D | Compare actual results with the Plan target: compute TFLOPS or GB/s, classify memory-bound vs compute-bound through Roofline, and use AP coverage, occupancy, timeline, source/IR/API path checks to identify latency-bound, sync-bound, resource-bound, or math-path issues. Classify the result as target met, small gap, wrong structure, low concurrency, resource-limited, or runtime-heavy. | Measurement report, deviation analysis, dominant bottleneck, and next decision. No performance conclusion without measurement evidence. |
| **A - Act** | If target is met, enter Phase 6 verification and handoff. If not, create the next loop's P input | If target is met, standardize the current layer: multi-shape correctness, performance regression baseline, delivery layer, stop reason, and known risks, then ship without drilling lower. If target is missed, summarize this loop first instead of making unstructured consecutive edits, and turn the unresolved issue into the next Plan: high-level parameter/autotune/call-path tuning, Runtime orchestration, Kernel Doctor static diagnosis, source-level change, or return to Phase 1 for a new algorithm structure. | If target is met, a handoff record and regression baseline. If not, the next PDCA loop gets a concrete problem, hypothesis, action item, and acceptance gate. |

## Skills Used By The Main Workflow

| Workflow node | Dependent skills | Responsibility | Branch / return rule |
|:--|:--|:--|:--|
| Requirements, targets, stop gates | `maca-kernel-dev-and-opt` | Define math semantics, shape/dtype, reference, target TFLOPS/GB/s/latency, and stop conditions | Stay in the spine while path or target is unclear; branch when a specialist scope is clear |
| Platform and device readiness | `maca-platform-guide`, `maca-mx-smi` | Platform onboarding, environment readiness, device status, utilization, persistence mode | Provides environment evidence only; performance conclusions return to profiling / the spine |
| torch / library layer | `maca-mcpytorch`, `maca-mcblas-api`, `maca-mcthrust-api` | Prefer the highest-level, most maintainable implementation path first | Ship if target is met; move to DSL if semantics, layout/copy overhead, or performance misses |
| DSL layer | `maca-tilelang`, `maca-triton` | Implement, port, tune, and inspect generated code/IR when DSL is already selected or an existing kernel is present | Ship if target is met; move to C/C++ if backend capability or source-control needs require it |
| MACA C/C++ layer | `maca-cute`, `maca-cpp-programming`, `maca-cub`, `maca-mxcc-builtins` | CuTe/mctlass primitives, C++ semantics, mcCUB reduce/scan, low-level builtins | Return to the spine for correctness, benchmark, and profiling gates after implementation |
| CUDA migration entry | `maca-cu-bridge-porting` | Port existing CUDA projects to MXMACA and handle cucc/make_maca/cmake_maca/PTX risks | After it compiles and runs, return to the spine for target gating and optimization |
| Build | `maca-mxcc-compiler-guide`, `maca-mxcc-options` | mxcc compile/link/device-link workflow plus flag semantics and resource options | Build issues stay in build skills; performance impact must be benchmarked through the spine |
| Runtime API lookup | `maca-runtime-api` | Runtime API and API programming-guide semantics for stream/event/memcpy/capture behavior | API semantics return as evidence to runtime optimization or the spine; they do not replace benchmarks |
| Measurement and attribution | `maca-kernel-profiling`, `maca-profiling-tools` | GPU events, torch.profiler, mcProfiler/mcTracer, kernel-vs-copy/sync split, roofline/occupancy/stall evidence | Return attribution evidence to the spine to choose kernel/runtime/GEMM/doctor branches |
| Optimization landing | `maca-kernel-optimization`, `maca-parallel-patterns`, `maca-gemm-optimization`, `maca-runtime-optimization`, `maca-kernel-doctor` | In-kernel tuning, parallel structure selection, GEMM-specific strategy, host/device orchestration, static resource diagnostics | After every optimization pass, return to the spine for correctness and target gates |
| Verification and handoff | `maca-kernel-dev-and-opt` | Multi-shape correctness, performance regression, implementation-layer decision | Stop drilling down once the current layer meets the target |
| **TBC** benchmark design | `maca-benchmark-design` (TBC) | Test matrix design, shape sweep, statistical rigor, performance baseline definition | Branches from requirements phase; baseline data returns to spine for target gates |
| **TBC** roofline calculator | `maca-perf-model` (TBC) | Arithmetic intensity → bandwidth/peak formulas, roofline calculator | Embedded in profiling stage; results return to spine for bottleneck classification |
| **TBC** automated testing | `maca-test-framework` (TBC) | Correctness verification + performance regression detection, automated test framework | Branches from verification stage; test results return to spine for handoff gates |

## Specialist Branch Map

```mermaid
flowchart LR
    W["maca-kernel-dev-and-opt<br/>target gates and routing"]

    W --> ENV["platform/device<br/>maca-platform-guide<br/>maca-mx-smi"]
    W --> LIB["torch / library<br/>maca-mcpytorch<br/>maca-mcblas-api<br/>maca-mcthrust-api"]
    W --> DSL["DSL implementation<br/>maca-tilelang<br/>maca-triton"]
    W --> SRC["MACA C/C++ implementation<br/>maca-cute<br/>maca-cpp-programming<br/>maca-cub<br/>maca-mxcc-builtins"]
    W --> BUILD["build<br/>maca-mxcc-compiler-guide<br/>maca-mxcc-options"]
    W --> RAPI["Runtime API<br/>maca-runtime-api"]
    W --> MIG["CUDA migration<br/>maca-cu-bridge-porting"]
    W --> MEASURE["measurement<br/>maca-kernel-profiling<br/>maca-profiling-tools"]
    W --> OPT["optimization and diagnosis<br/>maca-kernel-optimization<br/>maca-parallel-patterns<br/>maca-gemm-optimization<br/>maca-runtime-optimization<br/>maca-kernel-doctor"]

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

## Skill Groups

| Group | Skills | Description |
|:--|:--|:--|
| Main workflow | **maca-kernel-dev-and-opt** | First-class citizen; owns path selection, target gates, cross-skill routing, and returns |
| Platform support | **maca-platform-guide**, **maca-mx-smi** | Platform readiness, device state, and environment evidence |
| Framework / library | **maca-mcpytorch**, **maca-mcblas-api**, **maca-mcthrust-api** | Highest-level, most maintainable paths to try first |
| DSL | **maca-tilelang**, **maca-triton** | Implementation, porting, debugging, autotune, and generated-code/IR inspection when the DSL path is selected |
| C++ / primitives | **maca-cute**, **maca-cpp-programming**, **maca-cub**, **maca-mxcc-builtins** | Source-level control, CuTe/mctlass, C++ semantics, reduce/scan, low-level builtins |
| API / build / migration | **maca-runtime-api**, **maca-mxcc-compiler-guide**, **maca-mxcc-options**, **maca-cu-bridge-porting** | Runtime API lookup, mxcc build, flag semantics, CUDA project migration |
| Measurement / tools | **maca-kernel-profiling**, **maca-profiling-tools** | Benchmark design, GPU timing, profiler/tracer collection and interpretation |
| Optimization / diagnosis | **maca-kernel-optimization**, **maca-parallel-patterns**, **maca-gemm-optimization**, **maca-runtime-optimization**, **maca-kernel-doctor** | Kernel tuning, structure selection, GEMM strategy, runtime overlap, static resource diagnostics |
| Media / codec | **maca-ffmpeg**, **maca-mcjpeg**, **maca-vpu** | FFmpeg command-line (h264/hevc/av1 mxenc/mxvid + metax filters), mcJPEG hardware JPEG codec, VPU video codec C API |
| To be built (TBC) | **maca-benchmark-design**, **maca-perf-model**, **maca-test-framework** | Benchmark design, roofline calculator, automated testing framework |

## Skill Call Chains

Skills route to each other via triage rules. Here are typical call chains:

**① Build kernel from scratch**:
```
maca-kernel-dev-and-opt (full lifecycle orchestration)
  → maca-tilelang / maca-triton (implementation)
  → maca-mxcc-compiler-guide (build)
  → maca-kernel-profiling (locate bottleneck)
  → maca-kernel-optimization (optimize)
  → maca-kernel-doctor (static diagnosis)
  → iterate until target met
```

**② GEMM performance gap**:
```
maca-gemm-optimization
  ├── Bottleneck unclear → maca-kernel-profiling → maca-kernel-optimization
  ├── Register/shared mem limits → maca-kernel-doctor
  ├── Need CuTe primitives → maca-cute
  ├── Need parallel patterns (split-K/persistent) → maca-parallel-patterns
  ├── Barrier/sync overhead → maca-runtime-optimization
  └── mcBLAS reference perf → maca-mcblas-api
```

**③ CUDA porting to MACA**:
```
maca-cu-bridge-porting
  ├── C++ semantics → maca-cpp-programming
  ├── Compiler/linker errors → maca-mxcc-compiler-guide
  ├── Runtime API questions → maca-runtime-api
  └── Ported code is slow → maca-kernel-profiling → maca-kernel-optimization
```

**④ Kernel is slow, unknown cause**:
```
maca-kernel-profiling (measure, classify, attribute)
  ├── Memory-bound → maca-kernel-optimization (coalescing, vectorization)
  ├── Compute-bound → maca-kernel-optimization (MMA, unroll)
  ├── Occupancy limited → maca-kernel-doctor (register/shared mem diagnosis)
  ├── Bank conflict → maca-kernel-optimization (shared layout, swizzle)
  ├── Sync/barrier overhead → maca-runtime-optimization
  └── Need structure template → maca-parallel-patterns
```

**⑤ Set up dev environment / first use MXMACA**:
```
maca-platform-guide (platform quick-start)
  ├── Device status → maca-mx-smi
  ├── C++ programming semantics → maca-cpp-programming
  └── Compiler usage → maca-mxcc-compiler-guide
```

**⑥ Integrate custom kernel into PyTorch**:
```
maca-mcpytorch
  ├── Need high-perf kernel → maca-kernel-dev-and-opt / maca-tilelang / maca-triton
  ├── Need library calls → maca-mcblas-api
  └── CUDA porting → maca-cu-bridge-porting
```

**⑦ Debugging correctness (wrong output)**:
```
(TBC) maca-test-framework
  Current available path:
  maca-kernel-dev-and-opt (Phase 6 verification)
  → maca-kernel-doctor (static diag: out-of-bounds, shared mem conflict)
  → maca-mxcc-options (`-g -device-debug` debug build)
```

## Installation

```bash
# Default: Codex; use --agent for claude/gemini/cursor
bash install.sh
bash install.sh --agent claude

# Full copy mode if symlinks are not acceptable
bash install.sh --copy
```

The installer uses hybrid mode: `SKILL.md` is copied directly, `references/`/`scripts/`/`agents/` are symlinked back. Auto-verification runs at exit. See [INSTALL.md](INSTALL.md).

### Installation Targets

| Tool | Install Path | Command |
|:-----|:-------------|:--------|
| Codex | `~/.agents/skills/` | `bash install.sh` |
| Claude Code | `~/.claude/skills/` | `bash install.sh --agent claude` |
| Gemini CLI | `~/.gemini/skills/` | `bash install.sh --agent gemini` |
| Cursor | `~/.cursor/skills/` | `bash install.sh --agent cursor` |

## Current Repository Layout

- `maca-skills/`: 26 installable local skill directories, the main payload of the repo.
- `reference/`: 3 local reference groups in the current checkout: `cu-bridge-docs/`, `cuda-agent/`, and `metax-docs/`.
- `scripts/`: PDF text extraction helper.
- `docs/maca-kernel-workflow-skill-stages.csv`: machine-readable map of workflow stages to skill responsibilities.
- `docs/assets/`: 3 SVG visual assets.
- Root documents: `README.md`, `README_EN.md`, `maca-skills-summary.md`, `INSTALL.md`, `THIRD_PARTY_NOTICES.md`, `AGENTS.md`, and `CLAUDE.md`.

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

## Maintenance

```bash
# Batch refresh PDF-derived searchable text
bash update-docs.sh

# Refresh a single PDF
python scripts/extract_pdf_text.py --pdf <file>.pdf --out <file>.txt --force

# Install dependency
python -m pip install pypdf

# Spot-check keywords
rg -n "keyword" maca-skills/*/references
```

## References and Attribution

- `reference/cu-bridge-docs/`
- `reference/cuda-agent/`
- `reference/metax-docs/`

For third-party attribution and license boundaries, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
