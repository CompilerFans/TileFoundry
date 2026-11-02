# MetaX GPU Kernel Optimization Map

## Source Base

- mcTlass-derived implementation evidence: the mcTlass checkout at commit `94d1e4f1f4deb77755c86088a31385fddb544caf`; see `mctlass-derived-playbook.md`. The analysis used a local checkout, but the skill only depends on the cited source concepts and commit, not on a machine-specific path, library linkage, or performance oracle.

- Primary architecture semantics: `maca-skills/maca-cpp-programming-skill/references/guide-map.md`
- Search source: `maca-skills/maca-cpp-programming-skill/references/markdown/mxmaca-guide-full.md`
- Runtime-side validation: `maca-skills/maca-runtime-api-skill/references/mxmaca_runtime_api_reference_cn_v03.txt`
- Local optimization framework reference: `reference/cuda-agent/SKILL.md`
- External methodology references:
  - NVIDIA CUDA C++ Best Practices Guide: `https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/`
  - NVIDIA CUDA C++ Programming Guide: `https://docs.nvidia.com/cuda/cuda-c-programming-guide/`
  - Siboehm CUDA matmul worklog: `https://siboehm.com/articles/22/CUDA-MMM`
  - Lei Mao CUDA matrix multiplication optimization: `https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/`
  - Lei Mao shared-memory swizzling: `https://leimao.github.io/blog/CUDA-Shared-Memory-Swizzling/`
- Optional imported CUDA methodology references may exist in other checkouts, but `reference/agent-gpu-skills/` is not part of the current repository state. Do not cite it unless the path is present locally.

## Imported AMD/ROCm Methodology

- HIP hardware implementation
  - `https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/understand/hardware_implementation.html`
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

## Internet Methodology Digest

公开 GPU / CUDA 优化资料的共同结论可以压缩成一条链：**先测量，后减字节；先修事务，再加复用；先稳 layout，再做流水；先看资源平衡，最后调编译器和微参数。**

### Profiling and Roofline

- 先判断 kernel 是 memory-bound、compute-bound、latency-bound 还是 sync-bound。
- Roofline 只给方向：低算术强度优先减少字节和提高复用；高算术强度但吞吐低时，优先查 issue、依赖链、math path 和调度。
- 不要只看单个指标。把利用率、stall、global transaction、shared conflict、register / private memory、occupancy 放在同一张假设表里。

### Global Memory

- coalescing 是第一层，不连续访问要先重排映射或 staging。
- 对 bandwidth-bound kernel，写路径连续通常比读路径连续更重要；读路径可通过 shared 重排补偿。
- vectorized load/store 要同时满足对齐、边界和寄存器压力。更宽不一定更快。
- 如果有效带宽和理论带宽差距大，通常先怀疑 partial transaction、stride 或重复读写。

### Shared Memory

- shared memory 是显式复用缓存，不是自动加速器。
- 常见用途：复用 tile、把不连续 global 访问改成连续 global 访问后在 shared 中重排、为后续 register fragment 提供稳定布局。
- bank conflict 先用 padding 验证方向，再决定是否需要 swizzle 或更复杂 layout。
- padding 可能浪费 shared 或破坏 vectorized alignment；swizzle 可省空间，但会增加索引复杂度和 review 成本。

### Register, Occupancy, and ILP

- occupancy 低可能影响隐藏延迟，但更高 occupancy 不保证更快。
- 对 compute-heavy kernel，较大 per-thread tile 可能提升 ILP；对 memory-bound kernel，优先保证事务和覆盖率。
- spill / PrivateMemory 一旦出现，优先缩短变量生命周期、减小 per-thread work、减少大局部数组和动态索引。
- unroll 是 ILP 工具，也可能是 register-pressure 放大器。

### Operator-Level Patterns

- elementwise / format convert：优先 coalesced + vectorized + fusion。
- reduction / scan：优先 wave/tile 内聚合，再做 block / grid 多级规约。
- transpose / layout convert：先确保 global 读写至少一侧连续，再用 shared padding / swizzle 处理 bank conflict。
- stencil / neighborhood：先估算 halo 复用收益，边界可拆成 interior / boundary。
- gather-scatter：优先分桶、排序、压缩或 two-phase，把随机访问变成局部规则访问。
- small kernel：常常被 launch / sync 主导，先分清 kernel 时间和端到端时间。

## Highest-Priority Topics

1. Decide whether this is a kernel problem at all
2. Measure before editing
3. Classify bottleneck before tuning
4. Algorithm and dataflow first
5. Global memory coalescing and reuse
6. Shared-memory staging and bank-conflict avoidance
7. Warp=64 mapping and cooperative groups
8. Register pressure / occupancy balance
9. Compiler flags and micro-tuning last

## Quick Routing

- `warpSize`: section `1.5.5`, doc page `7`
- Warp collectives and shuffle: sections `1.19`-`1.22`, doc page `219`-`221`
- `memcpy_async`: section `1.25`, doc page `226`-`227`
- Launch config / `__launch_bounds__`: section `1.31`, doc page `232`-`234`
- `#pragma unroll`: section `1.33`, doc page `233`
- Cooperative Groups overview: chapter `2`, doc page `235`-`245`
- `tiled_partition<64>` and `coalesced_threads()`: chapter `2`, doc page `240`-`243`
- Shared memory bank config query: Runtime API V03 `mcDeviceGetSharedMemConfig`, page `30`
- Occupancy APIs: Runtime API V03 section `2.6`, page `58` onward
- Bottleneck still unclear: route to `maca-kernel-profiling`
- Structure choice unclear: route to `maca-parallel-patterns`

## Search Commands

```bash
rg -n "warpSize|tiled_partition|coalesced_threads" maca-skills/maca-cpp-programming-skill/references/markdown/*.md
rg -n "__launch_bounds__|pragma unroll" maca-skills/maca-cpp-programming-skill/references/markdown/*.md
rg -n "memcpy_async|wait" maca-skills/maca-cpp-programming-skill/references/markdown/*.md
rg -n "mcDeviceGetSharedMemConfig|mcOccupancyMaxPotentialBlockSize|mcOccupancyMaxActiveBlocksPerMultiprocessor" maca-skills/maca-runtime-api-skill/references/*.txt
rg -n -i "bank conflict|local memory|register pressure|occupancy|latency hiding|threads per block" reference/cuda-agent/SKILL.md maca-skills/*-skill/references/*.md
rg -n -i "wavefront|occupancy|vector|register|lds|bank conflict" reference/cuda-agent/SKILL.md maca-skills/*-skill/references/*.md
```

## Response Pattern

- 先判定是否是 kernel 问题
- 先给瓶颈判断，不要直接扫参数
- 先列高收益结构性优化，再列低收益调参项
- 遇到 MXMACA 特性时标注 doc page
- 明确提醒 warp=64、`memcpy_async` 对齐/`wait`、occupancy 不是目标
