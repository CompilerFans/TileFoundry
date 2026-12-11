"""Shape facts for the stable region top-k roofline models.

One CTA owns one score row.  ``RT_LEN`` is the visible region count, not the
capacity of the allocation.  The coarse12 arm stages at most 10240 columns in
registers, so it reads the visible row once at or below that size and twice
above it.
"""
import os

from tilefoundry_maca import MacaTarget

ROWS = int(os.environ.get("RT_ROWS", "8192"))
LENGTH = int(os.environ.get("RT_LEN", "10240"))
TOP_K = int(os.environ.get("RT_TOPK", "512"))
CTAS = ROWS
THREADS = 512

COARSE_READS = 1 if LENGTH <= 10240 else 2
BITMAP_WORDS = (LENGTH + 31) // 32


def target() -> MacaTarget:
    return MacaTarget(os.environ.get("RT_DEVICE", "maca.c600u"))
