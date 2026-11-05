"""Build ``vec_copy_maca.maca`` on first import and hand back the loaded extension.

The same two-stage shape the CUDA examples use, with the MACA split made
explicit: the ``.maca`` translation unit is mxcc's input and becomes a shared
library, and the pybind11 shim is compiled and linked by
``torch.utils.cpp_extension.load`` exactly as a CUDA example's ``.cu`` would be.

Both stages cache on the source's mtime, so a run after an edit rebuilds and a
run after nothing does not.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_BUILD = _HERE / ".build"

#: The offload target mxcc compiles for.  Family-named, not a CUDA sm number.
_ARCH = os.environ.get("VEC_COPY_MACA_ARCH", "xcore1600")

_ext = None


def _maca_root() -> Path:
    """The MACA SDK root: ``$MACA_PATH`` when set, ``/opt/maca`` otherwise."""
    for candidate in (os.environ.get("MACA_PATH"), "/opt/maca"):
        if candidate and (Path(candidate) / "mxgpu_llvm" / "bin" / "mxcc").is_file():
            return Path(candidate)
    raise RuntimeError("cannot find mxcc: set MACA_PATH to the MACA SDK root")


def _stale(target: Path, *sources: Path) -> bool:
    return not target.is_file() or any(
        source.stat().st_mtime > target.stat().st_mtime for source in sources
    )


def _build_maca_library() -> Path:
    """Compile the ``.maca`` unit into ``libvec_copy_maca.so`` with mxcc."""
    _BUILD.mkdir(exist_ok=True)
    library = _BUILD / "libvec_copy_maca.so"
    source = _HERE / "vec_copy_maca.maca"
    if _stale(library, source):
        subprocess.run(
            [
                str(_maca_root() / "mxgpu_llvm" / "bin" / "mxcc"),
                "-x", "maca",
                f"--offload-arch={_ARCH}",
                "--compiler-options=-fPIC,-O3",
                "-shared",
                "-o", str(library),
                str(source),
            ],
            check=True,
        )
    return library


def ops():
    """The compiled extension module, built on the first call."""
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load  # noqa: PLC0415

        _BUILD.mkdir(exist_ok=True)
        library = _build_maca_library()
        _ext = load(
            name="vec_copy_kernels",
            sources=[str(_HERE / "bind.cpp")],
            build_directory=str(_BUILD),
            extra_cflags=["-O3"],
            # with_cuda: the shim asks for the current CUDA stream, so the
            # extension links the CUDA torch libraries even with no .cu source.
            extra_ldflags=[str(library), f"-Wl,-rpath,{library.parent}"],
            with_cuda=True,
            verbose=os.environ.get("VEC_COPY_BUILD_VERBOSE", "") == "1",
        )
    return _ext


__all__ = ["ops"]
