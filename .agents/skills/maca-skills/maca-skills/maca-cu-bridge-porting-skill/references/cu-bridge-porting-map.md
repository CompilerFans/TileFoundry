# MetaX cu-bridge Porting Map

## Scope

This map is for CUDA-to-MXMACA migration flow and cu-bridge entry selection. It is not a replacement for the MXMACA C++ guide, runtime API reference, or mxcc compiler guide.

## Primary Sources

- Packaged local reference: `references/cu-bridge-build-notes.md`
- Packaged local reference: `references/cu-bridge-cmake-entry2-notes.md`
- Current local supplementary reference: `reference/cu-bridge-docs/cu-bridge总文档.md`
- Current local supplementary reference: `reference/cu-bridge-docs/CUCC_CMAKE_ENTRY=2 使用.md`

Do not assume `reference/cu-bridge/` exists in this checkout; the packaged notes above are the evidence base that travels with the skill. If a local full cu-bridge checkout is available in another environment, treat it as optional additional evidence and cite the exact path used.

## Companion Skills

- `maca-cpp-programming`
- `maca-mxcc-compiler-guide`
- `maca-runtime-api`
- `maca-kernel-profiling`
- `maca-kernel-optimization`

## Quick Routing

- 单文件 / Makefile / CMake / PTX：先定迁移入口，再给命令。
- CMake：先区分传统路径还是 `CUCC_CMAKE_ENTRY=2` 路径，再判断是否要回退到真实 CUDA toolkit。
- PyTorch / extension：先判断是否应直接使用 `mcPytorch`，否则再走官方 PyTorch + cu-bridge 路线。
- `warpSize`、`<<<>>>`、wave 原语、内联 PTX：先排雷，再决定是否能继续自动迁移。
- 编译器、链接、CMake 规则：立即分流到 `maca-mxcc-compiler-guide`。
- C++ 扩展语法、内存空间、cooperative groups：转到 `maca-cpp-programming`。

## High-Value Checks

- `warpSize` 是否硬编码为 32
- `__shfl_sync` / vote / reduce 是否默认按 32 线程 mask 设计
- `__activemask()` / `__match_any_sync` / `__match_all_sync` / ballot 封装结果是否仍被 32-bit 变量承载
- mask 改成 64-bit 后，是否仍在使用 `__popc` / `__ffs` / `__brev` / `1u << lane`
- 是否先区分了 cmake / make / cucc / setup.py 的失败阶段
- `WCUDA_DEBUG=1`、`WCUDA_HOME`、`pre_makefile`、`CCACHE_NODIRECT` 是否需要介入
- `CUCC_CMAKE_ENTRY=2` 是否命中了 `try_compile` / nvcc 探测限制
- launch 语法是否为严格 `<<<>>>`
- 是否需要 `ptx2cpp`
- 是否有用户手工替换 CUDA 头文件或 API
- 是否依赖 CUDA 默认清零行为
- PyTorch 是否需要 `DispatchKey` / `PrivateUseOne` / `USE_MACA` / `cpp_extension.py` 适配

## Search Commands

```bash
rg -n "warpSize|__shfl_sync|<<<>>>|ptx2cpp" maca-skills/maca-cu-bridge-porting-skill/references/*.md reference/cu-bridge-docs/*.md
rg -n "__activemask|__match_any_sync|__match_all_sync|__popcll|__ffsll" maca-skills/maca-cpp-programming-skill/references/markdown/*.md
rg -n "WCUDA_DEBUG|WCUDA_HOME|CCACHE_NODIRECT|cmake --build|pre_makefile|which nvcc|ninja|try_compile|CUCC_CMAKE_ENTRY=2" maca-skills/maca-cu-bridge-porting-skill/references/cu-bridge-*.md
rg -n "make_maca|cmake_maca|cucc|CUCC_PATH|CUDA_PATH" maca-skills/maca-cu-bridge-porting-skill/references/*.md reference/cu-bridge-docs/*.md
rg -n "DispatchKey|PrivateUseOne|USE_MACA|cpp_extension.py|mcPytorch" maca-skills/maca-cu-bridge-porting-skill/references/*.md reference/cu-bridge-docs/*.md
rg -n "用户主动替换CUDA头文件|Global memory分配的清零策略|asm inline|不支持NV PTX" maca-skills/maca-cu-bridge-porting-skill/references/*.md reference/cu-bridge-docs/*.md
```

## Output Pattern

1. Identify project type
2. List migration blockers first
3. Give minimal env setup
4. Give first executable command
5. Route the next question to the right skill
