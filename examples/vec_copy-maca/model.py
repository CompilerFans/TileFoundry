#!/usr/bin/env python3
"""TileFoundry model of the vector-copy kernel in ``kernels/vec_copy_maca.maca``.

    out = x                     x: f32 [N]

One CTA owns ``N / 64`` contiguous elements, one wave of 256 threads walks
them, and the storage level of the round trip is stated so the traffic analysis
has something to price: gmem in, smem in flight, gmem out.

The target is analysis-only: ``MacaTarget`` supplies the facts the roofline
divides by, and the kernel itself is MACA C (see ``kernels/``).
"""

from tilefoundry.dsl import *
from tilefoundry_maca import MacaTarget

N = 1 << 20   # 4 MiB of f32
CTAS = 64

_C600U = MacaTarget("maca.c600u")
_CTA = Topology("cta", CTAS)
_THREAD = Topology("thread", 256)   # kThreads, one wave per CTA


@module(entry="vec_copy", target=_C600U, topologies=(_CTA, _THREAD))
class VecCopy:
    """Read N floats, stage them, write them back unchanged."""

    @func
    def vec_copy(x: Tensor[(N,), "f32"]):
        with Mesh(("cta",), (CTAS,), ("tile",)) as cta:
            with Mesh(("thread",), (256,), ("t",)) as m:
                held = tf.reshard(x, (N @ cta.tile,), "smem")
                return tf.reshard(held, (N,), "gmem")
