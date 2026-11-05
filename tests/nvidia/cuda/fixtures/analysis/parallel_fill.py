"""A row reduction whose access is latency-bound rather than bandwidth-bound.

Sixty-four threads per CTA keep one 16-byte access each, so a CTA moves far less
than its share of the machine's memory peak. That leaves the read bounded by how
many accesses are in flight, which is what the two parallel-fill inputs state.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import CudaTarget

_ROWS = 264
_COLS = 64
_THREADS = 64
_H200 = CudaTarget("nvidia.h200_sxm")


@module(
    entry="f",
    target=_H200,
    topologies=(Topology("cta", _ROWS), Topology("thread", _THREADS)),
)
class _ParallelFill:
    @func
    def f(scores: Tensor[(_ROWS, _COLS), "f32"], out: Tensor[(_ROWS,), "i32"]):
        with Mesh(("cta",), layout=(_ROWS,), names=("row",)) as cta:
            with Mesh(("thread",), layout=(_THREADS,), names=("t",)) as _thread:
                row = tf.reshard(scores, (_ROWS @ cta.row, _COLS), "smem")
                counted = tf.cast(row, "i32")
                total = tf.reduce(counted, (1,), False, ReduceKind.SUM)
                return tf.reshard(total, (_ROWS @ cta.row,), "gmem")
