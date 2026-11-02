# MetaX GPU Kernel Profiling Map

## Scope

This map is for diagnosis, not kernel design. Use it before editing kernels when the bottleneck is still ambiguous.

## Methodology Sources

- NVIDIA CUDA C++ Best Practices Guide
  - https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- NVIDIA CUDA C++ Programming Guide
  - https://docs.nvidia.com/cuda/cuda-c-programming-guide/

这些外部资料只提供 profiling 和性能分析方法论；不要在回答中输出 MACA 上没有的工具名或命令。MXMACA 平台语义仍以本仓库本地文档为准。

## Local MXMACA Sources

- `maca-skills/maca-runtime-api-skill/references/mxmaca_runtime_api_reference_cn_v03.txt`
- `maca-skills/maca-runtime-api-skill/references/mxmaca_runtime_api_programming_guide_cn_v13.txt`
- `maca-skills/maca-cpp-programming-skill/references/markdown/mxmaca-guide-full.md`

## Optional Local Methodology Notes

The current checkout includes `reference/cuda-agent/SKILL.md` as a compact CUDA/GPU methodology reference. Do not cite `reference/agent-gpu-skills/` unless that directory is present in the local worktree.

## Imported AMD/ROCm Methodology

- HIP hardware implementation
  - `https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/understand/hardware_implementation.html`
- HIP performance optimization
  - `https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/understand/performance_optimization.html`
- rocprofiler-compute pipeline descriptions
  - `https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/conceptual/pipeline-descriptions.html`
- CK Tile LDS bank conflicts
  - `https://rocm.docs.amd.com/projects/composable_kernel/en/latest/conceptual/ck_tile/hardware/lds_bank_conflicts.html`

Only methodology is imported. Local terminology stays:

| AMD/ROCm term | Local term in this repo |
|---|---|
| `CU` | `AP（对应 CUDA 的 SM）` |
| `wavefront` | `wave` |
| `LDS` | `shared memory` |
| `VGPR` | `MTREG（向量寄存器）` |

## Quick Routing

- Event timing and stream synchronization: Runtime API V03 event section
- Occupancy APIs: Runtime API V03 section `2.6`
- `warpSize`, cooperative groups, `memcpy_async`: MXMACA C++ guide chapter `1` and `2`

## What To Look For

1. Is the hotspot really a kernel?
2. Is it memory-bound, compute-bound, latency-bound, or sync-bound?
3. Is the next action dataflow, memory pattern, parallel mapping, or runtime orchestration?

## Search Commands

```bash
rg -n "mcEventElapsedTime|mcEventRecord|mcEventDisableTiming" maca-skills/maca-runtime-api-skill/references/*.txt
rg -n "mcOccupancyMaxPotentialBlockSize|mcOccupancyMaxActiveBlocksPerMultiprocessor" maca-skills/maca-runtime-api-skill/references/*.txt
rg -n "warpSize|tiled_partition|coalesced_threads|memcpy_async" maca-skills/maca-cpp-programming-skill/references/markdown/*.md
rg -n -i "bank conflict|spill|occupancy|memory workload|roofline" reference/cuda-agent/SKILL.md maca-skills/*-skill/references/*.md
rg -n -i "wavefront|occupancy|issue|lds|bank conflict" reference/cuda-agent/SKILL.md maca-skills/*-skill/references/*.md
```

## Output Pattern

- Baseline first
- Hotspot and timeline second
- Bottleneck classification third
- Evidence points fourth
- Next-skill routing last
