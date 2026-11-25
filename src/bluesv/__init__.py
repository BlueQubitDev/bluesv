"""bluesv -- a from-scratch reimplementation of NVIDIA cuStateVec.

* :mod:`bluesv.ref` (M0) -- a pure-NumPy reference model of the library's
  semantics, plus a differential test suite that pins every convention against
  the real cuStateVec.
* :mod:`bluesv.gpu` (M1 + M2) -- the GPU library itself: CuPy ``RawModule``
  kernels behind the same API surface.  Imported lazily, because it needs
  ``cupy`` and an NVIDIA GPU while ``bluesv.ref`` does not.
"""

__version__ = "0.0.3"

#: cuStateVec API version this model is pinned to (1.6.0, cuQuantum 24.08).
CUSTATEVEC_API_VERSION = 1600

from . import ref  # noqa: E402,F401

__all__ = ["ref", "gpu", "CUSTATEVEC_API_VERSION", "__version__"]


def __getattr__(name):
    if name == "gpu":
        import importlib

        mod = importlib.import_module("bluesv.gpu")
        globals()["gpu"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
