"""The runtime twin of ``model.VecCopy``: one launch into ``kernels/vec_copy_maca.maca``.

``@runtime_module`` holds the two sides to the same shape -- same function
names, same entry -- so ``tilefoundry check runtime_model.py:VecCopy.vec_copy``
can run the authored ``@func`` and this implementation over one draw and report
whether they agree.

TileFoundry never parses the C: the compiled extension is an opaque call, and
the authored Module is what the analysis prices.
"""
from __future__ import annotations

from kernels import ops
from tilefoundry.runtime import runtime_func, runtime_module

import model as sem

_K = ops()


@runtime_module(sem.VecCopy)
class VecCopy:
    """One kernel: read, stage, write back."""

    @runtime_func
    def vec_copy(self, x):
        return _K.vec_copy(x)
