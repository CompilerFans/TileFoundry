"""Price the dense FP8 MQA logits kernel on the simulated-FP8 families.

The kernel is the merged dense body (`dense_kv256.hpp`) with the
bf16-staged FP8 policy: packed FP8 is decoded to bf16 fragments at staging
and the native 16x16x16 bf16 MMA accumulates in FP32.  Neither xcore1000
nor xcore1500 has a native FP8 MMA, so the device facts publish no fp8e4m3
rate and the compute axis is priced in **bf16**: the model states the
emulation's floor, not a hardware fp8 rate.

Per CTA: one 64-query group against a 256-row KV tile, K = 128 a head.

* ``dense_traffic`` -- the bytes the kernel moves: the KV tile (one byte an
  element), the group's Q tile re-staged per query row, and the logits
  store priced as the per-row reduction the kernel forms internally.  Q is
  charged once per CTA per the kernel's staging; L2 reuse across the KV
  tiles of one query group is not modelled, which overstates the Q side.
* ``dense_compute`` -- the contraction the MMA issues: KV[256, 128] times
  the group's 64 x 32-head Q tile, so every (query, head, KV) product of
  the tile is counted once.  The analysis charges the tile rectangle; the
  measured TFLOPS reports the window's visible pairs, a sub-percent
  difference at this aspect ratio.

Run from the TileFoundry checkout (the two devices in turn):

    DQ_DEVICE=maca.c500 python3 ~/tf.py analyze \
        targets/maca/tilefoundry_maca/maca/models/dense_mqa_fp8.py:DenseCompute \
        /tmp/dq500.txt --roofline --performance --launch-latency-ns 3000

    DQ_DEVICE=maca.c600 python3 ~/tf.py analyze \
        targets/maca/tilefoundry_maca/maca/models/dense_mqa_fp8.py:DenseCompute \
        /tmp/dq600.txt --roofline --performance --launch-latency-ns 3000
"""
from tilefoundry.dsl import *

from dense_mqa_fp8_shapes import (BQ, CTAS, HEAD_DIM, HEADS, ROWS, TILE_KV,
                                  target)

THREADS = 256
WAVE = 64

_TARGET = target()
_CTA = Topology("cta", CTAS)
_THREAD = Topology("thread", THREADS)
_WAVE = Topology("thread", WAVE)

# The accumulators live on a 64-lane wave; the 256-thread CTA is the
# topologies the traffic entry stages with.


@module(entry="dense_traffic", target=_TARGET, topologies=(_CTA, _THREAD))
class DenseTraffic:
    """KV tile + the group's Q rows + the logits store."""

    @func
    def dense_traffic(q: Tensor[(CTAS, BQ * HEADS, HEAD_DIM), "u8"],
                      kv: Tensor[(ROWS, HEAD_DIM), "u8"]):
        with Mesh(("cta",), (CTAS,), ("tile",)) as cta:
            with Mesh(("thread",), (THREADS,), ("t",)) as th:
                # The Q rows are staged per query row by every CTA of the
                # group's KV walk, so the charge is the whole tile a CTA.
                qt = tf.reshard(
                    q, (CTAS @ cta.tile, BQ * HEADS, HEAD_DIM), "smem")
                kt = tf.reshard(kv, (ROWS @ cta.tile, HEAD_DIM), "smem")
                # The per-row reduction stands in for the BQ logits the
                # kernel stores for each KV row of the tile.
                out = tf.reduce(kt, axes=(1,), keepdim=False, kind=ReduceKind.SUM)
                return tf.reshard(out, (ROWS,), "gmem")


@module(entry="dense_compute", target=_TARGET, topologies=(_CTA, _WAVE))
class DenseCompute:
    """The bf16 contraction the emulation issues, whole group wide."""

    @func
    def dense_compute(q: Tensor[(BQ * HEADS, HEAD_DIM), "bf16"],
                      kv: Tensor[(ROWS, HEAD_DIM), "bf16"]):
        with Mesh(("cta",), (CTAS,), ("tile",)) as cta:
            with Mesh(("thread",), (WAVE,), ("t",)) as th:
                # No CTA axis on the group's Q tile: the analysis charges it
                # per CTA, which is what the kernel re-stages (per query).
                qt = tf.reshard(q, (BQ * HEADS, HEAD_DIM @ th.t), "smem")
                kt = tf.reshard(kv, (ROWS @ cta.tile, HEAD_DIM @ th.t), "smem")
                acc = tf.matmul(kt, qt, b_layout="NK")
                return tf.reshard(tf.reduce(acc, axes=(1,), keepdim=False,
                                            kind=ReduceKind.SUM),
                                  (ROWS,), "gmem")


@module(entry="dense_dequant_mma", target=_TARGET, topologies=(_CTA, _WAVE))
class DenseDequantMma:
    """The implemented pipeline: fp8 bytes decoded to bf16, then bf16 MMA.

    Prices the decode the kernel actually runs: each packed FP8 element is
    converted to bf16 before the native 16x16x16 bf16 MMA consumes it, so
    the elementwise conversion work enters the compute axis beside the
    contraction.  (The kernel's decode is a SWAR integer sequence, so the
    cast line is the minimal one-op-per-element charge; the measured
    decode residual sits above it.)
    """

    @func
    def dense_dequant_mma(q: Tensor[(BQ * HEADS, HEAD_DIM), "u8"],
                          kv: Tensor[(ROWS, HEAD_DIM), "u8"]):
        with Mesh(("cta",), (CTAS,), ("tile",)) as cta:
            with Mesh(("thread",), (WAVE,), ("t",)) as th:
                qt = tf.reshard(q, (BQ * HEADS, HEAD_DIM @ th.t), "rmem")
                kt = tf.reshard(kv, (ROWS @ cta.tile, HEAD_DIM @ th.t), "rmem")
                qb = tf.cast(qt, "bf16")
                kb = tf.cast(kt, "bf16")
                acc = tf.matmul(kb, qb, b_layout="NK")
                return tf.reshard(tf.reduce(acc, axes=(1,), keepdim=False,
                                            kind=ReduceKind.SUM),
                                  (ROWS,), "gmem")


@module(entry="dense_dequant", target=_TARGET, topologies=(_CTA, _WAVE))
class DenseDequant:
    """The decode axis alone: one FP8 element converted per element charged.

    Every KV row of the tile is decoded once a CTA; the group's Q rows are
    decoded once a query row (the kernel re-stages them per query).  The
    per-element cast is the minimal charge -- the kernel runs a SWAR integer
    sequence whose op count sits above one a element.
    """

    @func
    def dense_dequant(q: Tensor[(BQ * HEADS, HEAD_DIM), "u8"],
                      kv: Tensor[(ROWS, HEAD_DIM), "u8"]):
        with Mesh(("cta",), (CTAS,), ("tile",)) as cta:
            with Mesh(("thread",), (WAVE,), ("t",)) as th:
                qt = tf.reshard(q, (BQ * HEADS, HEAD_DIM @ th.t), "rmem")
                kt = tf.reshard(kv, (ROWS @ cta.tile, HEAD_DIM @ th.t), "rmem")
                qb = tf.cast(qt, "bf16")
                kb = tf.cast(kt, "bf16")
                qs = tf.reduce(qb, axes=(1,), keepdim=False, kind=ReduceKind.SUM)
                ks = tf.reduce(kb, axes=(1,), keepdim=False, kind=ReduceKind.SUM)
                return (tf.reshard(qs, (BQ * HEADS,), "gmem"),
                        tf.reshard(ks, (ROWS,), "gmem"))
