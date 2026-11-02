# MetaX GPU Parallel Patterns Map

## Scope

This map is for choosing a kernel structure, not for measuring bottlenecks and not for runtime orchestration.

## Methodology Sources

- NVIDIA CUDA C++ Best Practices Guide
  - https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- NVIDIA CUDA C++ Programming Guide
  - https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- Public GPU optimization blogs / writeups
  - https://siboehm.com/articles/22/CUDA-MMM
  - https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/
  - https://leimao.github.io/blog/CUDA-Shared-Memory-Swizzling/
  - https://arxiv.org/html/2312.11918v1

这些外部资料提供的是并行模式设计原则；MXMACA 约束仍以本仓库本地文档为准。

## Local MXMACA Sources

- `maca-skills/maca-cpp-programming-skill/references/guide-map.md`
- `maca-skills/maca-cpp-programming-skill/references/markdown/mxmaca-guide-full.md`
- `maca-skills/maca-runtime-api-skill/references/mxmaca_runtime_api_reference_cn_v03.txt`

## Optional Local Methodology Notes

The current checkout includes `reference/cuda-agent/SKILL.md` as a compact CUDA/GPU methodology reference. Do not cite `reference/agent-gpu-skills/` unless that directory is present in the local worktree.

## Imported AMD/ROCm Methodology

- HIP performance optimization
  - `https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/understand/performance_optimization.html`
- CK Tile hardware
  - `https://rocm.docs.amd.com/projects/composable_kernel/en/develop/conceptual/ck_tile/hardware/`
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

- Reduction / scan / shuffle / vote: chapter `1`, warp collective sections
- `warpSize`: section `1.5.5`
- `tiled_partition`, `coalesced_threads`, `memcpy_async`: chapter `2`
- Shared memory bank config: Runtime API V03 `mcDeviceGetSharedMemConfig`

## Search Commands

```bash
rg -n "warpSize|__shfl|reduce|scan" maca-skills/maca-cpp-programming-skill/references/markdown/*.md
rg -n "tiled_partition|coalesced_threads|thread_block_tile" maca-skills/maca-cpp-programming-skill/references/markdown/*.md
rg -n "memcpy_async|wait" maca-skills/maca-cpp-programming-skill/references/markdown/*.md
rg -n "mcDeviceGetSharedMemConfig|mcSharedMemBankSizeFourByte" maca-skills/maca-runtime-api-skill/references/*.txt
rg -n -i "transpose|bank conflict|padding|occupancy|threads per block" reference/cuda-agent/SKILL.md maca-skills/*-skill/references/*.md
rg -n -i "wavefront|lds|bank conflict|tile|vector" reference/cuda-agent/SKILL.md maca-skills/*-skill/references/*.md
```

## Pattern Selection Order

1. Reduction / scan
2. Tiled compute
3. Stencil reuse
4. Irregular gather-scatter
5. Async-copy pipeline
6. Persistent kernel / warp specialization

## Portable Pattern Hints

- 先问数据是否会被复用；不会复用的算子通常先按 streaming / bandwidth-bound 处理。
- 先问访问是否规则；不规则访问先做 reorder / bucket / compact，而不是直接调 block size。
- 先问输出 tile 数是否足够覆盖 AP；不足时再考虑 split work、persistent 或合批。
- 先问同步是否必要；能在 wave 内完成的聚合不要过早落到 shared 或 global atomic。
- 先问 shared staging 是否同时改善 global transaction 和片上复用；如果只多了一次搬运，通常不值得。
