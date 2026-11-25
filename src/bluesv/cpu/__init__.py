"""bluesv.cpu -- the production CPU engine behind the same NumPy-facing
surface as :mod:`bluesv.gpu`: the C++ extension ``_native`` (an
AVX-512 or an AVX2+FMA instance of the kernels, chosen at import, ADR
0005), driven by :class:`bluesv.cpu.engine.CpuStateVec`.

Importing this package raises ``ImportError`` when the extension is not
built (``pip install .``) or the CPU lacks AVX2 with FMA; there is no
pure-Python fallback engine (docs/decisions/0004-remove-numba-cpu-kernels.md,
docs/decisions/0005-cpu-avx2-second-build.md).  It is
imported lazily from ``bluesv``'s point of view for that reason, while
:mod:`bluesv.ref` needs nothing beyond NumPy.
"""

from .engine import CpuStateVec

__all__ = ["CpuStateVec"]
