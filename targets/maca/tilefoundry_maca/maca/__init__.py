"""The ``maca`` target provider exported to TileFoundry's entry-point loader.

``MacaTarget`` derives from ``CudaTarget`` to reuse its fact projections, so
importing this provider also registers the CUDA target. Registration is
narrowed back to MACA here: the analysis environment is MACA-only, and a CUDA
hardware document must not name two owners.
"""

from tilefoundry.target.base import _unregister_target
from tilefoundry_nvidia.cuda.target.target import CudaTarget

from ..target import MacaTarget

_unregister_target(CudaTarget)

__all__ = ["MacaTarget"]
