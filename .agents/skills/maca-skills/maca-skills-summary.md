# MACA Kernel Dev Workflow Skill Map

> Current-state map for the local worktree.
> Last updated: 2026-07-06.

## Scope

This repository packages 26 installable skills under `maca-skills/` for MetaX GPU / MXMACA operator development, porting, profiling, and optimization. The first-class citizen is `maca-kernel-dev-and-opt`: it owns the kernel/operator workflow spine, while the other skills are professional branches that provide platform checks, framework/library lookup, DSL implementation, C++/primitive guidance, Runtime API lookup, build support, measurement, optimization, and static diagnosis.

The workflow is evidence-driven. A flow is ready to ship only when the target project has correctness tests, stable benchmark output, and profiling or timing evidence for the selected implementation layer. This repository documents the routing and reference material; it does not by itself prove that every operator reaches deployment or matches a library baseline.

## Main Workflow

```mermaid
flowchart TD
    W["maca-kernel-dev-and-opt<br/>first-class workflow spine"] --> R["Requirements<br/>math / shape / dtype / reference / target"]
    R --> C["Algorithm classification<br/>tensor-core / memory / mixed / irregular"]
    C --> B["Roofline + concurrency precheck<br/>memory-bound / compute-bound / latency-bound"]
    B --> T0{"torch / library layer"}
    T0 -->|covered by framework/library| LIB["maca-mcpytorch<br/>maca-mcblas-api<br/>maca-mcthrust-api"]
    LIB --> G0{"correctness + target met?"}
    G0 -->|yes| S["Ship current layer"]
    G0 -->|no| T1{"DSL layer"}
    T1 --> DSL["maca-tilelang<br/>maca-triton"]
    DSL --> G1{"correctness + target met?"}
    G1 -->|yes| S
    G1 -->|no| T2{"MACA C/C++ layer"}
    T2 --> SRC["maca-cute<br/>maca-cpp-programming<br/>maca-cub<br/>maca-mxcc-builtins"]
    SRC --> G2{"correctness + target met?"}
    G2 -->|yes| S
    G2 -->|no| M["Measure and optimize"]
    M --> P["maca-kernel-profiling<br/>maca-profiling-tools"]
    P --> O["maca-kernel-optimization<br/>maca-parallel-patterns<br/>maca-gemm-optimization<br/>maca-runtime-optimization<br/>maca-kernel-doctor"]
    O --> API["maca-runtime-api<br/>Runtime API semantics when needed"]
    API --> O
    O --> B
```

## Flow Nodes And Dependent Skills

| Workflow node | Skill dependencies | What the node decides | What returns to the spine |
|:--|:--|:--|:--|
| Requirements and target gate | `maca-kernel-dev-and-opt` | Operator semantics, reference implementation, target shapes, dtype/layout, performance goal, stop threshold | Baseline requirements and the current ship/no-ship decision |
| Platform readiness | `maca-platform-guide`, `maca-mx-smi` | Whether the platform, SDK, device visibility, utilization, and persistence mode are suitable for development or benchmarking | Environment facts; not performance conclusions |
| Algorithm classification | `maca-kernel-dev-and-opt`, optionally `maca-parallel-patterns` | Tensor-core-heavy, memory-bound, mixed, reduction/scan, irregular, or runtime/orchestration-heavy work | Candidate implementation layer and likely bottleneck |
| torch / library layer | `maca-mcpytorch`, `maca-mcblas-api`, `maca-mcthrust-api` | Whether existing PyTorch/mcPyTorch, mcBLAS, or mcThrust semantics cover the operator | Correctness and benchmark evidence; if target is met, stop here |
| DSL layer | `maca-tilelang`, `maca-triton` | Whether TileLang or mcTriton can express the custom kernel and tune it enough for the target | Correctness, generated code/IR inspection, benchmark evidence |
| MACA C/C++ layer | `maca-cute`, `maca-cpp-programming`, `maca-cub`, `maca-mxcc-builtins` | Whether source-level control, CuTe/mctlass, mcCUB, or direct builtins are required | Source implementation plus correctness/resource/performance evidence |
| CUDA migration branch | `maca-cu-bridge-porting` | How to move an existing CUDA tree through cucc/make_maca/cmake_maca and handle PTX or warp32 assumptions | A compiling/runnable MXMACA path that re-enters target gating |
| Build and compiler branch | `maca-mxcc-compiler-guide`, `maca-mxcc-options` | mxcc compile/link/device-link workflow, debug/profile flags, resource options | Build outcome, resource reports, and option changes that still require benchmark proof |
| Runtime API branch | `maca-runtime-api` | Runtime API and API programming-guide semantics for stream/event/memcpy/capture behavior | API evidence that feeds runtime optimization or build decisions, not standalone performance proof |
| Measurement branch | `maca-kernel-profiling`, `maca-profiling-tools` | Stable timing method, kernel-vs-copy/sync split, roofline direction, occupancy/stall/tool evidence | Bottleneck evidence used to choose the next optimization branch |
| Optimization branch | `maca-kernel-optimization`, `maca-parallel-patterns`, `maca-gemm-optimization`, `maca-runtime-optimization`, `maca-kernel-doctor` | Whether to change kernel dataflow, parallel structure, GEMM strategy, runtime orchestration, or resource footprint | One scoped change at a time, followed by correctness and benchmark rerun |
| Verification and handoff | `maca-kernel-dev-and-opt` | Whether the current implementation layer satisfies correctness, target performance, integration constraints, and regression tolerance | Final layer choice: torch/library, DSL, or MACA C/C++ |

## Professional Branch Responsibilities

| Branch | Skills | Use when | Do not use as |
|:--|:--|:--|:--|
| Platform / device | `maca-platform-guide`, `maca-mx-smi` | Environment setup, quick-start readiness, device/process/utilization/health checks | A profiler or bottleneck oracle |
| Framework / library | `maca-mcpytorch`, `maca-mcblas-api`, `maca-mcthrust-api` | Framework behavior, supported API lookup, library-call feasibility | A custom-kernel tuning guide |
| DSL | `maca-tilelang`, `maca-triton` | TileLang/mcTriton is already selected, or an existing DSL kernel needs writing, porting, debugging, tuning, profiling, generated-code/IR inspection | The place to decide whether DSL is the right layer; that decision belongs to the workflow spine |
| C++ / primitives | `maca-cute`, `maca-cpp-programming`, `maca-cub`, `maca-mxcc-builtins` | CuTe/mctlass code, C++ semantics, mcCUB reduce/scan primitives, direct `__builtin_mxc_*` use | A replacement for benchmark-driven optimization |
| CUDA migration | `maca-cu-bridge-porting` | Existing CUDA source trees or build systems need a MACA migration path | A performance optimization workflow after migration succeeds |
| Build / compiler | `maca-mxcc-compiler-guide`, `maca-mxcc-options` | mxcc command structure, compile/link stages, device linking, documented flag semantics, resource display | Proof that an option improves performance without measurement |
| Runtime API | `maca-runtime-api` | Runtime API signatures, programming-guide semantics, stream/event/memcpy/capture lookup | A replacement for timing, profiler evidence, or runtime optimization strategy |
| Measurement tools | `maca-kernel-profiling`, `maca-profiling-tools` | Need GPU-event/torch-profiler timing, roofline/occupancy/stall evidence, mcProfiler/mcTracer collection or report reading | A code-change strategy by itself |
| Optimization / diagnosis | `maca-kernel-optimization`, `maca-parallel-patterns`, `maca-gemm-optimization`, `maca-runtime-optimization`, `maca-kernel-doctor` | A hotspot or resource issue has been identified and needs a scoped optimization/diagnosis branch | A reason to skip correctness or target gates |

## Evidence Base

- Skill entrypoints: each `maca-skills/*-skill/SKILL.md`.
- Agent metadata: each `maca-skills/*-skill/agents/openai.yaml`.
- Workflow stage CSV: `docs/maca-kernel-workflow-skill-stages.csv` maps workflow phases to skill responsibilities and return rules.
- Packaged references: each skill's `references/` directory.
- Official MetaX PDFs and extracted text under `reference/metax-docs/` and skill-local `references/*.txt`.
- Current local SDK probes, when explicitly noted, such as `mxcc --help` and `/opt/maca/include/...`.

The current checkout has no `.gitmodules` and no `tests/` directory. Do not describe `reference/agent-gpu-skills/`, `reference/cu-bridge/`, or test scripts as required local evidence unless those paths are reintroduced and verified.

## Skill Inventory

| Skill | Directory | Packaged refs | Text/PDF refs | Notes |
|:--|:--|--:|--:|:--|
| `maca-kernel-dev-and-opt` | `maca-kernel-dev-and-opt-skill` | 1 | Markdown checklist | First-class workflow spine; target gates and cross-skill routing. |
| `maca-platform-guide` | `maca-platform-guide-skill` | 6 | 3 extracted text refs | Platform onboarding and readiness; concrete mx-smi commands route to `maca-mx-smi`. |
| `maca-mx-smi` | `maca-mx-smi-skill` | 2 | 1 extracted text ref | mx-smi command and field lookup. |
| `maca-mcpytorch` | `maca-mcpytorch-skill` | 2 | 1 extracted text ref | mcPyTorch framework behavior and integration routing. |
| `maca-mcblas-api` | `maca-mcblas-api-skill` | 2 | 1 extracted text ref | mcBLAS API/reference lookup; GEMM performance routes to `maca-gemm-optimization`. |
| `maca-mcthrust-api` | `maca-mcthrust-api-skill` | 2 | 1 extracted text ref | mcThrust API/reference lookup. |
| `maca-tilelang` | `maca-tilelang-skill` | 4 | Markdown notes | TileLang path after DSL is selected; route back to the main workflow for stop-gate decisions. |
| `maca-triton` | `maca-triton-skill` | 1 | Markdown reference | mcTriton path after Triton is selected; backend output must be inspected from actual keys/files. |
| `maca-cute` | `maca-cute-skill` | 1 | Markdown playbook | CuTe/mctlass primitives; GEMM strategy routes to `maca-gemm-optimization`. |
| `maca-cpp-programming` | `maca-cpp-programming-skill` | 5 | 2 PDF + 2 extracted text refs + Markdown chapters | MXMACA C++ semantics on V05 baseline; bundles official memcpy_async API 使用手册. |
| `maca-cub` | `maca-cub-skill` | 2 | 1 extracted text ref | mcCUB/reduction/scan primitives. |
| `maca-mxcc-builtins` | `maca-mxcc-builtins-skill` | 2 | 1 PDF + 1 extracted text ref | Official MXMACA 编译器内建函数编程指南 (CN_V01) lookup with page citations; plus generalized real-world usage patterns. |
| `maca-cu-bridge-porting` | `maca-cu-bridge-porting-skill` | 3 | Markdown notes | CUDA source/build migration via packaged notes and `reference/cu-bridge-docs/`. |
| `maca-mxcc-compiler-guide` | `maca-mxcc-compiler-guide-skill` | 2 | 1 extracted text ref | mxcc V05 command/build workflow lookup. |
| `maca-mxcc-options` | `maca-mxcc-options-skill` | 0 | None packaged | Flag semantics via compiler guide and current `mxcc --help`; benchmark required for performance claims. |
| `maca-ffmpeg` | `maca-ffmpeg-skill` | 2 | 1 PDF + 1 extracted text ref | MetaX FFmpeg CLI: h264/hevc/mjpeg mxenc & h264/hevc/av1/avs2/mjpeg mxvid, host/device hwaccel, metax filters, composite pipelines. |
| `maca-mcjpeg` | `maca-mcjpeg-skill` | 2 | 1 PDF + 1 extracted text ref | mcJPEG hardware JPEG codec: decode/encode flow, output formats, chroma subsampling, device allocators. |
| `maca-vpu` | `maca-vpu-skill` | 2 | 1 PDF + 1 extracted text ref | MetaX VPU video codec C API: device/memory management, encode (mcVpue*) and decode (mcVpud*) flows, multi-process codec. |
| `maca-kernel-profiling` | `maca-kernel-profiling-skill` | 2 | Markdown maps | Benchmark design and bottleneck attribution; no bundled tool-output corpus. |
| `maca-profiling-tools` | `maca-profiling-tools-skill` | 4 | 2 extracted text refs | mcProfiler/mcTracer collection and report reading. |
| `maca-kernel-optimization` | `maca-kernel-optimization-skill` | 2 | Markdown maps/playbook | Code-level kernel tuning after a hotspot is identified; includes mcTlass-derived dataflow and pipeline cases without requiring the library. |
| `maca-parallel-patterns` | `maca-parallel-patterns-skill` | 1 | Markdown map | Parallel structure selection; not a performance library. |
| `maca-gemm-optimization` | `maca-gemm-optimization-skill` | 4 | Markdown playbooks/maps | GEMM/matmul/bmm hotspot strategy; no blanket mcBLAS parity claim. |
| `maca-runtime-optimization` | `maca-runtime-optimization-skill` | 1 | Markdown map | Host/device orchestration, stream/sync/copy overlap. |
| `maca-kernel-doctor` | `maca-kernel-doctor-skill` | 1 | Markdown map | Static resource diagnostics; local tool path may exist outside repo. |
| `maca-runtime-api` | `maca-runtime-api-skill` | 4 | 2 extracted text refs | Runtime API/API programming-guide lookup with page markers. |

## Claims To Avoid

- Numeric maturity or coverage percentages unless a scoring rubric and raw evidence are committed.
- "Verified end-to-end" unless backed by runnable tests and artifacts in this repo.
- Paths not present in the checkout, such as `reference/agent-gpu-skills/`, `reference/cu-bridge/`, or bundled `examples/maca/`.
- Performance claims such as "close to mcBLAS" or "best/default" without shape, dtype, hardware, compiler flags, timing method, variance, and baseline.
- Undocumented compiler suboptions. `-mllvm` forwarding exists, but suboptions must be verified against the current SDK before recommendation.

## Current Gaps

- No repository test suite is present in this checkout.
- `maca-mxcc-builtins` and `maca-mxcc-options` need packaged references or extraction hooks if they are intended to be portable skills.
- Several optimization skills are methodology guides; they should continue requiring measurement before conclusions.
- TileLang/Triton installed skills describe workflow patterns; keep requiring runnable verification before treating examples or generated artifacts as evidence.
