"""Interposer that makes ``cuquantum.custatevec`` resolve to :mod:`bluesv.gpu`.

Plan section 6b / NOTES_benchmarks.md section D.  The ``cuquantum-benchmarks``
0.3.2 ``api`` benchmarks do ``from cuquantum import custatevec as cusv``, so we
shadow **only that submodule** and leave the rest of the real ``cuquantum``
package alone -- ``cuquantum.cudaDataType``, ``cuquantum.ComputeType`` and the
whole ``cuquantum.cutensornet`` tree are still needed to even import
``cuquantum_benchmarks.backends`` (``backend_cutn`` imports cuTensorNet at
module scope).  Replacing the package wholesale, or ``PYTHONPATH``-shadowing a
``cuquantum/`` directory, breaks that import.

Zero edits to the benchmark package are required.  Two ways in:

* ``python -m bluesv.shim.bench api --benchmark apply_matrix ...`` -- a wrapper
  launcher that installs the shim and then calls the suite's own entry point;
* ``BLUESV_SHIM=1`` plus :func:`install_if_enabled` from a ``sitecustomize``
  module, for driving the stock ``cuquantum-benchmarks`` console script.

Both end up calling :func:`install`, which is idempotent.
"""

from __future__ import annotations

import os
import sys

__all__ = ["install", "installed", "install_if_enabled"]


def installed():
    """True if ``cuquantum.custatevec`` currently resolves to the shim."""
    mod = sys.modules.get("cuquantum.custatevec")
    return getattr(mod, "__bluesv_shim__", False)


def install():
    """Point ``cuquantum.custatevec`` at bluesv.  Idempotent.

    Both the ``sys.modules`` entry (for ``import cuquantum.custatevec``) and
    the package attribute (for ``from cuquantum import custatevec``) have to be
    replaced -- the benchmarks use the latter form.
    """
    if installed():
        return sys.modules["cuquantum.custatevec"]

    import cuquantum  # the real package: cudaDataType / ComputeType / cutensornet

    from . import custatevec as shim

    sys.modules["cuquantum.custatevec"] = shim
    cuquantum.custatevec = shim
    return shim


def install_if_enabled():
    """Install iff ``BLUESV_SHIM`` is set to a truthy value (for sitecustomize)."""
    if os.environ.get("BLUESV_SHIM", "").lower() in ("1", "true", "yes", "on"):
        return install()
    return None
