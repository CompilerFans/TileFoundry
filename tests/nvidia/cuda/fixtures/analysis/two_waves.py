"""A program the machine runs in two waves of CTA positions.

The grid is 264 CTAs over 132 physical units, and each CTA reads one row and
reduces it: a whole-grid bound covers both waves' bytes, while the local
timeline covers one CTA's row. That difference is what a prediction has to keep
in one domain before it multiplies by the wave count.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import CudaTarget

_ROWS = 264
_COLS = 128
_THREADS = 1024
_H200 = CudaTarget("nvidia.h200_sxm")


@module(
    entry="f",
    target=_H200,
    topologies=(Topology("cta", _ROWS), Topology("thread", _THREADS)),
)
class _TwoWaves:
    @func
    def f(scores: Tensor[(_ROWS, _COLS), "f32"], out: Tensor[(_ROWS,), "i32"]):
        with Mesh(("cta",), layout=(_ROWS,), names=("row",)) as cta:
            with Mesh(("thread",), layout=(_THREADS,), names=("t",)) as _thread:
                row = tf.reshard(scores, (_ROWS @ cta.row, _COLS), "smem")
                counted = tf.cast(row, "i32")
                total = tf.reduce(counted, (1,), False, ReduceKind.SUM)
                return tf.reshard(total, (_ROWS @ cta.row,), "gmem")
