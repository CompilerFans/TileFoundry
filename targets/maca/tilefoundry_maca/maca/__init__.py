"""The ``maca`` target provider exported to TileFoundry's entry-point loader.

``MacaTarget`` derives from ``CudaTarget`` to reuse its fact projections, so
importing this provider also registers the CUDA target. Registration is
narrowed back to MACA here: the analysis environment is MACA-only, and a CUDA
hardware document must not name two owners.
"""

from tilefoundry.target import unregister
from tilefoundry_nvidia.cuda.target.target import Target as CudaTarget

from ..target import MacaTarget

unregister(CudaTarget)

__all__ = ["MacaTarget"]
