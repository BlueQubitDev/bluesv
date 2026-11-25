"""``cuquantum-benchmarks``, but with cuStateVec replaced by bluesv.

    python -m bluesv.shim.bench api -v --benchmark apply_matrix --nqubits 30 ...
    python -m bluesv.shim.bench circuit --frontend cirq --backend cirq-bluesv ...

Every argument is forwarded verbatim to the suite's own ``run()``.  The only
thing this module adds is installing the interposer *before* the benchmark
package is imported: ``cuquantum_benchmarks.benchmarks.apply_matrix`` does
``from cuquantum import custatevec as cusv`` at module scope, so the shadow has
to be in place first.
"""

from __future__ import annotations

import sys

from . import install


def main(argv=None):
    install()
    from cuquantum_benchmarks.run import run
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
