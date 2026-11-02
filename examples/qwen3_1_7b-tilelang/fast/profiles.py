"""Launch geometry selected by the accelerator's shared-memory capacity."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    # GEMVs use (BN, BK, SK, threads); the head has no split-K dimension.
    tiles: dict[str, tuple[int, ...]]
    split: int
    stages: int


_WIDE = Profile(
    tiles={
        "qkv": (256, 64, 8, 256),
        "o": (128, 128, 8, 128),
        "gate_up": (256, 64, 2, 256),
        "down": (128, 128, 8, 128),
        "head": (128, 128, 128),
    },
    split=256,
    stages=3,
)

_NARROW = Profile(
    tiles={
        "qkv": (128, 32, 8, 128),
        "o": (128, 32, 8, 128),
        "gate_up": (128, 32, 2, 128),
        "down": (128, 32, 8, 128),
        "head": (64, 32, 128),
    },
    split=64,
    stages=2,
)


def for_device(index: int = 0) -> Profile:
    """Use smaller tiles below 128 KiB; retain wide defaults without a device."""
    try:
        import torch

        limit = torch.cuda.get_device_properties(index).shared_memory_per_block
    except (ImportError, AttributeError, AssertionError, RuntimeError):
        return _WIDE
    return _WIDE if limit >= 131072 else _NARROW
