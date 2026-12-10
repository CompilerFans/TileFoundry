"""Shape facts for the dense FP8 MQA logits model (simulated-FP8 families).

One measured cell: the GLM/Jira prefill 512 queries x 124544 KV tokens,
H=32, D=128, one query group of 64 rows a CTA against a 256-row KV tile
(the merged dense route's launch geometry after the qgroup widening).

The device is an env input so the same model prices xcore1000 (C500) and
xcore1500 (C600): ``DQ_DEVICE=maca.c500`` or ``maca.c600``, and the cell
itself via ``DQ_S`` / ``DQ_SKV``.
"""
import os

from tilefoundry_maca import MacaTarget

HEADS = 32
HEAD_DIM = 128
BQ = int(os.environ.get("DQ_BQ", "64"))   # queries a CTA (launch argument)
TILE_KV = 256                      # KV rows a CTA tile

S = int(os.environ.get("DQ_S", "512"))
SKV = int(os.environ.get("DQ_SKV", "124544"))

CTAS_Q = (S + BQ - 1) // BQ
CTAS_KV = (SKV + TILE_KV - 1) // TILE_KV
CTAS = CTAS_Q * CTAS_KV
# KV rows staged over the whole grid (the KV extent re-read per query group).
ROWS = CTAS * TILE_KV


def target(device: str | None = None) -> MacaTarget:
    """The analysed device; both simulated-FP8 families publish bf16 rates."""
    return MacaTarget(device or os.environ.get("DQ_DEVICE", "maca.c500"))
