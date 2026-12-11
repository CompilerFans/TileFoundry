"""Roofline models for the stable region top-k selection on C600U.

The production coarse12 entry supplies a value-correct top-k with arbitrary
order and boundary ties.  The stable finish adds a full-row validation scan,
cutoff tie repair and ascending logical-id emission.  The three traffic
entries isolate the cost:

* ``UnstableTraffic`` -- coarse12 plus its packed output: C reads of the
  visible row and two top-k words (block-table read plus packed store).
* ``StableTraffic`` -- the validation/fallback pipeline: C+1 row reads and
  three top-k words (logical-id store, selected-score gather/table/output).
  It also scans the row's shared bitmap, one bit per logical region.
* ``StableIdealTraffic`` -- the fused normal path: coarse12 leaves its exact
  cutoff and candidate frame in shared memory, so a single tie is repaired
  without another row read.  C row reads with the same stable outputs.

C is one for visible lengths up to 10240 and two above it.  Reductions stand
in for the per-element key conversion/comparison work; they are lower bounds
on the arithmetic, not a model of an exact radix-select instruction stream.

Run from the TileFoundry checkout, for example:

    RT_LEN=10240 python3 ~/tf.py analyze \
        targets/maca/tilefoundry_maca/maca/models/region_topk_stable.py:StableTraffic \
        /tmp/rt_stable.txt --roofline --performance --launch-latency-ns 3000
"""
from tilefoundry.dsl import *

from region_topk_stable_shapes import (BITMAP_WORDS, COARSE_READS, CTAS,
                                       LENGTH, THREADS, TOP_K, target)

_TARGET = target()
_CTA = Topology("cta", CTAS)
_THREAD = Topology("thread", THREADS)


@module(entry="unstable", target=_TARGET, topologies=(_CTA, _THREAD))
class UnstableTraffic:
    @func
    def unstable(scores: Tensor[(CTAS, COARSE_READS * LENGTH), "f32"]):
        with Mesh(("cta",), (CTAS,), ("tile",)) as cta:
            with Mesh(("thread",), (THREADS,), ("t",)) as th:
                staged = tf.reshard(
                    scores, (CTAS @ cta.tile, COARSE_READS * LENGTH), "smem")
                reduced = tf.reduce(staged, axes=(1,), keepdim=False,
                                    kind=ReduceKind.SUM)
                bits = tf.slice(staged, (0, 0), sizes=(CTAS, BITMAP_WORDS),
                                strides=(1, 1))
                scanned = tf.reduce(bits, axes=(1,), keepdim=False,
                                    kind=ReduceKind.SUM)
                out = tf.slice(staged, (0, 0), sizes=(CTAS, 2 * TOP_K),
                               strides=(1, 1))
                emitted = tf.reshard(out, (CTAS @ cta.tile, 2 * TOP_K), "gmem")
                return reduced, emitted, scanned


@module(entry="stable", target=_TARGET, topologies=(_CTA, _THREAD))
class StableTraffic:
    @func
    def stable(scores: Tensor[(CTAS, (COARSE_READS + 1) * LENGTH), "f32"]):
        with Mesh(("cta",), (CTAS,), ("tile",)) as cta:
            with Mesh(("thread",), (THREADS,), ("t",)) as th:
                staged = tf.reshard(
                    scores, (CTAS @ cta.tile, (COARSE_READS + 1) * LENGTH), "smem")
                reduced = tf.reduce(staged, axes=(1,), keepdim=False,
                                    kind=ReduceKind.SUM)
                bits = tf.slice(staged, (0, 0), sizes=(CTAS, BITMAP_WORDS),
                                strides=(1, 1))
                scanned = tf.reduce(bits, axes=(1,), keepdim=False,
                                    kind=ReduceKind.SUM)
                out = tf.slice(staged, (0, 0), sizes=(CTAS, 3 * TOP_K),
                               strides=(1, 1))
                emitted = tf.reshard(out, (CTAS @ cta.tile, 3 * TOP_K), "gmem")
                return reduced, emitted, scanned


@module(entry="stable_ideal", target=_TARGET, topologies=(_CTA, _THREAD))
class StableIdealTraffic:
    @func
    def stable_ideal(scores: Tensor[(CTAS, COARSE_READS * LENGTH), "f32"]):
        with Mesh(("cta",), (CTAS,), ("tile",)) as cta:
            with Mesh(("thread",), (THREADS,), ("t",)) as th:
                staged = tf.reshard(
                    scores, (CTAS @ cta.tile, COARSE_READS * LENGTH), "smem")
                reduced = tf.reduce(staged, axes=(1,), keepdim=False,
                                    kind=ReduceKind.SUM)
                bits = tf.slice(staged, (0, 0), sizes=(CTAS, BITMAP_WORDS),
                                strides=(1, 1))
                scanned = tf.reduce(bits, axes=(1,), keepdim=False,
                                    kind=ReduceKind.SUM)
                out = tf.slice(staged, (0, 0), sizes=(CTAS, 3 * TOP_K),
                               strides=(1, 1))
                emitted = tf.reshard(out, (CTAS @ cta.tile, 3 * TOP_K), "gmem")
                return reduced, emitted, scanned
