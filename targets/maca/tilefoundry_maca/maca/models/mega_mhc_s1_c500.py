"""Price mega_mhc's fused S1 pass at the MC3-17007 serving shapes on C500.

Same dataflow as `mega_mhc_s1`, retargeted to `maca.c500` and sized for the
network's shapes: H=5120 with T=1024 for prefill and T=24 for decode.  The
weights carry no CTA axis, so the model charges one weight read per CTA, which
is what the kernel does before split-K divides the hidden axis.

    tilefoundry analyze targets/maca/tilefoundry_maca/maca/models/mega_mhc_s1_c500.py:S1MixC500 \
        /tmp/s1_c500.txt --compute-cost --memory --roofline
"""
from tilefoundry.dsl import *
from tilefoundry_maca import MacaTarget

T = 1024       # prefill point; decode variant sets 24
H = 5120
R = 4
N = 24
BM = 128
CTAS = T // BM if T >= BM else 1

_TARGET = MacaTarget("maca.c500")
_CTA = Topology("cta", CTAS)
_THREAD = Topology("thread", 256)


@module(entry="s1", target=_TARGET, topologies=(_CTA, _THREAD))
class S1MixC500:
    @func
    def s1(x: Tensor[(T, H), "bf16"],
           residual: Tensor[(T, R, H), "bf16"],
           fn: ConstTensor[(N, R, H), "f32"]):
        with Mesh(("cta",), (CTAS,), ("tile",)) as cta:
            with Mesh(("thread",), (256,), ("t",)) as th:
                xt = tf.reshard(x, (T @ cta.tile, H @ th.t), "rmem")
                rt = tf.reshard(
                    residual, (T @ cta.tile, R, H @ th.t), "rmem")
                ft = tf.reshard(fn, (N, R, H @ th.t), "rmem")
                nr = rt + tf.reshape(xt, new_shape=(T, 1, H))
                x1 = tf.reduce(nr, (1,), False, ReduceKind.SUM)
                wsum = tf.reduce(ft, (0, 1), False, ReduceKind.SUM)
                return (
                    tf.reshard(nr, (T @ cta.tile, R, H), "gmem"),
                    tf.reshard(x1, (T @ cta.tile, H), "gmem"),
                    tf.reshard(wsum, (H,), "gmem"),
                )
