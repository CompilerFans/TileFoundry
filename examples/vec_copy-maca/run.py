#!/usr/bin/env python3
"""Run the MACA C vector copy on the device and report what it did.

    python run.py

Three things happen, in this order:

1. ``kernels/__init__.py`` compiles ``vec_copy_maca.maca`` with mxcc and links
   the pybind11 shim through ``torch.utils.cpp_extension.load``.
2. The runtime twin of the authored Module (``runtime_model.VecCopy``, whose
   ``module`` is ``model.VecCopy`` on ``MacaTarget("maca.c600u")``) launches it.
3. The result is compared bit for bit against ``x.clone()``, and a cold-launch
   loop reports the device time.

Answering what the kernel costs before writing it is `tilefoundry analyze
model.py --compute-cost --memory --roofline`; this script is the other half --
the implementation the analysis is read against.
"""
from __future__ import annotations

from time import perf_counter

import torch

import model as sem
import runtime_model as rt


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("run.py: no accelerator; this example needs a MACA device")

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    print(f"device: {props.name}, {props.multi_processor_count} APs", flush=True)

    twin = rt.VecCopy()
    print(f"twin of: {twin.module.name} on {twin.module.target!r}", flush=True)

    x = torch.randn(sem.N, dtype=torch.float32, device=device)
    out = twin.vec_copy(x)
    torch.cuda.synchronize()

    ok = torch.equal(out, x.clone())
    print(f"vec_copy: N={sem.N} bitwise-equal={ok}", flush=True)
    if not ok:
        bad = (out != x).nonzero().flatten()[:8].tolist()
        print(f"  first differing positions: {bad}", flush=True)
        return 1

    for _ in range(10):
        twin.vec_copy(x)
    torch.cuda.synchronize()
    iters = 200
    started = perf_counter()
    for _ in range(iters):
        twin.vec_copy(x)
    torch.cuda.synchronize()
    seconds = (perf_counter() - started) / iters
    moved = 2 * x.numel() * x.element_size()
    print(
        f"cold launch: {seconds * 1e6:.2f} us/iter, "
        f"{moved / seconds / 1e9:.1f} GB/s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
