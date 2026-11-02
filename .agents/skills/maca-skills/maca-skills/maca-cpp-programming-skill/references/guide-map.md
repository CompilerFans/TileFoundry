# MXMACA C++ Guide Map (CN_V05)

## Source
- File: `references/mxmaca-cpp-guide-cn-v05.pdf`
- Title: `曦云® 系列通用 GPU_MXMACA C++ 编程指南`
- Version string in cover: `PG-23006-020-F5_V05`（2025-09-15；V05 新增 1.18.6-1.18.14 编译器内置函数，V04 更新 1.22/1.32）
- Total PDF pages: `312`
- Page offset: document content page `1` appears on PDF page `9`（offset 8）

## Preferred References
- Use `references/markdown/mxmaca-guide-full.md` for broad keyword search.
- Use chapter files in `references/markdown/` for narrower context windows.
- Use Markdown as the operational source for this skill.

## Quick Routing
- Execution qualifiers (`__global__`, `__device__`, `__host__`): section `1.1`, doc page `1`
- Memory space qualifiers (`__device__`, `__constant__`, `__shared__`, `__managed__`): section `1.2`, doc page `2`
- Built-in types and vectors (`maca_bfloat16`, `half`, `half2`, `dim3`): sections `1.3`-`1.4`, doc page `4`-`6`
- Built-in vars (`gridDim`, `blockIdx`, `blockDim`, `threadIdx`, `warpSize`): section `1.5`, doc page `8`
- Memory fence and sync: sections `1.6`-`1.7`, doc page `8`-`11`
- Math/intrinsics (half, bfloat16, fp32/fp64/int, SIMD): section `1.8`, doc page `12` 起
- Texture APIs: section `1.9`, doc page `250`
- Atomics: section `1.14`, doc page `254`
- Address-space predicates and conversion: sections `1.15`-`1.16`, doc page `258`
- Compiler builtins (`__builtin_mxc_*`，V05 新增）：section `1.18`, doc page `260` 起
- Warp collectives (vote/match/reduce/shuffle): sections `1.19`-`1.22`, doc page `270`-`273`
- Warp matrix operations: section `1.24`, doc page `275`
- Asynchronous copies (`memcpy_async`): section `1.25`, doc page `279`
- Kernel launch config / launch bounds / pragma unroll / inline asm: sections `1.31`-`1.34`, doc page `287`-`289`
- Cooperative Groups model and APIs: chapter `2`, doc page `290`-`303`
- C++ standard support matrix (C++98/11/14/17+): chapter `3`, doc page `304`

## Chapter Outline
- Chapter 1: `C++ 语言扩展` (sections `1.1`-`1.34`, doc page `1`-`289`, PDF `9`-`297`)
- Chapter 2: `Cooperative Groups` (doc page `290`-`303`, PDF `298`-`311`)
- Chapter 3: `C++ 语言支持` (doc page `304`, PDF `312`)

## Additional Reference: memcpy_async API 使用手册

- File: `references/memcpy-async-api-guide.pdf`（原文） / `references/memcpy_async_api_guide.txt`（提取文本，`===== Page N =====` 标记）
- Scope: compiler-level async copy API —— `memcpy_async<CopySize>` / `memcpy_async_pred` / `barrier_arrive_and_wait`，定义于 `__clang_maca_device_function.h`，本质是带 bsm modifier 的 ldg 指令（global → shared，不经寄存器）
- Total PDF pages: `5`
- Route here when: the question is about the raw compiler async-copy API（模板参数、CmpFlag 枚举、mxc_thread_scope 语义、流水线示例）；`cooperative_groups::memcpy_async` 层仍路由到 section `1.25`

## Search Commands
- Search Markdown first:
  - `rg -n "atomicAdd|__threadfence|warp|cooperative" references/markdown/*.md`
  - `rg -n "1\\.24|wmma|memcpy_async" references/markdown/*.md`
- Search Markdown with context:
  - `python scripts/search_mxmaca_markdown.py --query "atomicAdd|atomicCAS" --context 2`
  - `python scripts/search_mxmaca_markdown.py --query "__threadfence|__syncthreads" --context 2`
  - `python scripts/search_mxmaca_markdown.py --query "1\\.24|wmma" --context 1`

## Response Pattern for Coding Tasks
- Always include the section number and an approximate page in the answer.
- Prefer explicit constraints over assumptions (for example: cross execution-space call behavior, launch constraints, memory visibility scope).
- Provide a minimal compilable snippet first, then optimization variants.
- If feature support is uncertain, route to chapter `3` and state support status before coding.
