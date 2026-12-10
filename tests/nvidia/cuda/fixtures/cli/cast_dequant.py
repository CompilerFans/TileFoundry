from tilefoundry.dsl import *
from tilefoundry_nvidia import CudaTarget

N = 1024 * 128
_H200 = CudaTarget("nvidia.h200_sxm")


@module(entry="dequant", target=_H200, topologies=(Topology("cta", 8),))
class Dequant:
    """A packed e4m3 byte stream widened to bf16 before the MMA consumes it."""

    @func
    def dequant(x: Tensor[(N,), "u8"]) -> Tensor[(N,), "bf16"]:
        with Mesh(("cta",), layout=(8,), names=("block",)) as m:
            placed = tf.reshard(x, (N @ m.block,), "gmem")
            regs = tf.reshard(placed, (N @ m.block,), "rmem")
            wide = tf.cast(regs, "bf16")
            return tf.reshard(wide, (N,), "gmem")
