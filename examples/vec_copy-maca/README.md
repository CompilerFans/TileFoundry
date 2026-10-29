# vec_copy on MACA C

The MACA counterpart of `granite_4_0_h_small-cuda/`: one hand-written MACA C
kernel, compiled on the device, declared to TileFoundry as an opaque runtime
function, and analysed against `MacaTarget("maca.c600u")`.

```
kernels/vec_copy_maca.maca   device kernel + extern "C" launcher  (mxcc)
kernels/bind.cpp             pybind11 surface                     (torch load)
kernels/__init__.py          builds both, caches on mtime
model.py                     the authored HIR the analysis reads
runtime_model.py             the @runtime_module twin that launches the kernel
run.py                       compile, run, compare, time
```

## Build and run

```sh
export MACA_PATH=/path/to/maca          # the SDK root, mxcc under mxgpu_llvm/bin
python run.py
```

`kernels/__init__.py` runs two stages, because MACA splits what CUDA does in
one:

1. `mxcc -x maca --offload-arch=xcore1600 --compiler-options=-fPIC,-O3 -shared`
   turns the `.maca` unit into `libvec_copy_maca.so`. The offload target is the
   family name, not an `sm_` number; override it with `VEC_COPY_MACA_ARCH`.
2. `torch.utils.cpp_extension.load` compiles `bind.cpp` and links that library,
   the same way a CUDA example hands `granite.cu` to nvcc. `with_cuda=True` is
   required even though no source is a `.cu`: the shim reads the current
   stream, so the extension links the CUDA torch libraries.

TileFoundry itself parses no C. The kernel reaches it as the opaque call inside
`@runtime_func`; everything the analysis says comes from `model.py`.

## What the analysis says

```sh
tilefoundry analyze model.py --compute-cost --memory --roofline
```

`gmem:r4.00MiB/w4.00MiB@total`, `smem:r4.00MiB/w4.00MiB`, no flops, and the
function's bound is `memory`. That bound is the Little's-law ceiling of one
16-byte access per thread in flight (256 threads x 16 B x 28 APs / 800 ns), not
the HBM peak: see the parent target's README on reading the absolute number.

## Check the twin against the authored program

```sh
tilefoundry check runtime_model.py:VecCopy.vec_copy --inputs random \
    --out output --fn equal
```

The evaluator runs the authored `@func` on torch and the twin runs the kernel
on the same draw; `equal` is exact because a copy must be.
