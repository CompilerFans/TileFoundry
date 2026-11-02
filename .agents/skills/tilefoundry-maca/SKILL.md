---
name: tilefoundry-maca
description: "Use when running, porting, or tuning a TileFoundry program (compile / check / analyze, the qwen3_1_7b-tilelang example, a HIR-authored model) on MetaX / MXMACA / C500 hardware, or when a TileFoundry CUDA build fails under mxcc/cucc. Covers the device-profile mechanism, the tile-sweep method, single-CUDA-graph capture, the mxcc PTX-asm constraint set, and the four-level verification workflow."
---

# TileFoundry on MetaX C500

TileFoundry's codegen backends are `cpu` and `cuda`; there is no MetaX target.
Everything here is about running the **tilelang** route on MXMACA and knowing
exactly where the in-tree CUDA backend stops.

Full worked example: `examples/qwen3_1_7b-tilelang/C500.md`, with `README.md`
beside it for the H200 numbers. Read those before deep-diving.

## When this applies

- Running or tuning `examples/qwen3_1_7b-tilelang` on C500.
- `tilefoundry.compile(...)` on a MACA host fails in cmake configure or in the
  device TU.
- Deciding whether a TileFoundry program is portable to MXMACA at all.

## The three facts that decide everything

1. **mxcc's inline-asm backend is MACA-native, not PTX.** `nop;`, `mov.u32`,
   `bar.sync`, `mbarrier.*`, `cp.async.bulk.*`, `red.gpu.*`,
   `tanh.approx.f16x2` are all rejected. Operand constraints accept only `"r"`
   (32/64-bit reg) and `"n"` — `"l"`/`"h"`/`"f"`/`"d"` are `invalid constraint`.
   MACA's own `mctlass` keeps its PTX asm inside `#if 0` and uses
   `__builtin_mxc_*` on live paths.
2. **64 KiB dynamic shared per block, no opt-in.** Any config whose staged
   bytes exceed 65536 is refused with `mcErrorInvalidValue` — a launch failure,
   not a slowdown. H200 tiles (98688 B) are refused outright.
3. **The device profile is read, not written.** Tile geometry keys off
   `torch.cuda.get_device_properties(i).shared_memory_per_block`, never off a
   product name.

## Device profile

`examples/qwen3_1_7b-tilelang/fast/profiles.py` is the single mechanism that
makes the C500 run possible: `for_device(index)` returns `_WIDE` when the
per-block shared limit is `>= 131072` (or unreadable), else `_NARROW`.
`Engine.__init__` calls it before building; class defaults stay wide so callers
that never touch it (the twin, tests) see H200 shapes.

Tiles are `(BN, BK, SK, threads)`; `split` (attention splits) and `stages`
move with them. Narrow wins because a smaller stage fits the ramp better, not
because it is the smallest thing that fits — measure with the engine's own
argument shapes, fused variants included.

## Workflow

```sh
python run.py --ckpt <published dir> --prompt "..." --max-new-tokens 2048
python prepare.py --ckpt <published dir> --out <prepared dir>
cd fast && python -m tilefoundry.cli check twin.py:RootTwin.layer0.self_attention \
    --weights ckpt:<prepared dir> --inputs random --dim ctx_len=16 \
    --out 'output[0]' --fn cosine --min 0.999
python teacher_check.py --ckpt <published dir> --device cuda:0 --positions 256
```

Four verification levels, each answering what the one above cannot: kernel vs.
torch twin; `check` vs. authored HIR; an independent f64 reference
(`arbitrate.py`) to break `check`'s ties; Hugging Face on real weights.
`check` a FAIL only proves disagreement — level 3 exists to say which side is
closer.

Select twin functions **through a root** (`RootTwin.layer0....`) so resources
scope to `layer0.`; a bare `LayerTwin` loses the prefix. Each `--out` must be
followed by its `--fn`; tuple returns are addressed positionally.

## Building TileFoundry for MXMACA

cmake configure is solved and in-tree (`src/tilefoundry/codegen/linker.py`):
put MACA's overlay (`$CUDA_PATH/cmake_module/maca`) on `-DCMAKE_MODULE_PATH`
and pass `-DCMAKE_CUDA_FLAGS=-Xcompiler=-fPIC`. Do **not** pass
`-DCMAKE_CUDA_COMPILER` under the overlay — CMake re-runs configure when the
compiler changes and silently drops the command-line module path.

The device TU is a **per-program** property, not a repo property. A rmsnorm TU
can be made to compile and link with `-D__CUDA__` plus four
constraint/`declval` fixes, but any op that reaches a real PTX asm site
(`ops::tma_copy`) still faults. Do not read a green `device_0.cu` as a working
kernel. `mctlass` is not a substitute (cutlass 2.10 vs. CuTe's 4.5 — the trees
do not mix).

## Tilelang pitfalls on this stack

- `from __future__ import annotations` breaks `@T.prim_func` — buffer
  annotations become strings and fail to evaluate without a factory closure.
- `T.atomic_min` on shared costs ~18 ms vs. ~2 us for `T.reduce_max`; write
  argmax as two max reductions with a `BN - j` tie-break to match `torch.argmax`.
- In-place reduction into a GEMV accumulator spills (19 ms vs. 165 us); stage
  through shared into a fresh fragment.

## Related skills

`maca-tilelang` (language + tuning), `maca-cu-bridge-porting` (CUDA→MACA
migration paths), `maca-mxcc-compiler-guide` / `maca-mxcc-builtins` (compiler
options and the `__builtin_mxc_*` set), `maca-platform-guide` (environment).

## Bundled MACA skills

For TileOPs-Metax kernel optimization, start with the
[MetaX kernel optimization knowledge base](../metax-kernelopt-wiki/SKILL.md).
For RMSNorm and other reductions, use its general-operator routing and read only
the relevant norm/reduction, memory, and hardware references.

- [trace-report](../trace-report/SKILL.md): MACA profiling and evidence-based bottleneck diagnosis.
- [maca_operator_skill](../maca_operator_skill/SKILL.md): native MACA optimization workflow and case references.
- [gemm_builtin_optimizer](../gemm_builtin_optimizer/SKILL.md): native GEMM builtin optimization.

These imported skills supplement the TileLang route; they do not require replacing
TileOPs kernels with native C++ harnesses. Their original machine paths, containers,
and plugin dependencies must be resolved against the actual task environment.
The older related skill names above are not supplied by this archive.
