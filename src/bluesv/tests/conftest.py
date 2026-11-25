"""Shared fixtures/helpers for the bluesv differential tests.

Every test compares :mod:`bluesv.ref` against an implementation behind the
``real`` fixture.  That fixture is **parametrized over three backends**:

* ``real`` -- NVIDIA's cuStateVec (``src/bluesv/tests/realsv.py``).  This is the
  ground truth for the reference model: a mismatch means :mod:`bluesv.ref` is
  wrong.
* ``gpu``  -- our own kernels (``bluesv.gpu``, milestones M1+M2).  Here the
  reference model is the oracle: a mismatch means the kernel is wrong.
* ``cpu``  -- the C++ CPU engine (``bluesv.cpu``, ADR 0004; an AVX-512 or an
  AVX2+FMA instance of the kernels, chosen at import, ADR 0005).  Same
  oracle relationship as ``gpu``; runs on GPU-less boxes, where the two GPU
  legs skip instead of aborting the whole suite.

Because the legs share the same cases, every assertion is effectively an
n-way ref / cuStateVec / bluesv.gpu / bluesv.cpu agreement check.
"""

from __future__ import annotations

import numpy as np
import pytest

from bluesv.ref.enums import ComputeType, MatrixLayout

try:
    import cupy  # noqa: F401
    import cuquantum  # noqa: F401

    HAVE_GPU = True
except ImportError:
    HAVE_GPU = False

#: Tolerances.  C64 is looser because real cuStateVec accumulates in fp32 over
#: up to 2**6 terms while the reference model accumulates in fp64; the measured
#: worst-case deviation over the 1..6-target sweep is ~1.3e-8 absolute.
TOL = {
    np.dtype(np.complex64): dict(rtol=1e-6, atol=1e-6),
    np.dtype(np.complex128): dict(rtol=1e-12, atol=1e-12),
}

DTYPES = [np.complex64, np.complex128]
LAYOUTS = [MatrixLayout.ROW, MatrixLayout.COL]


def default_compute_type(dtype):
    """The compute type real cuStateVec accepts for a given SV precision."""
    return (ComputeType.COMPUTE_32F if np.dtype(dtype) == np.complex64
            else ComputeType.COMPUTE_64F)


def matrix_dtypes_for(sv_dtype):
    """Matrix dtypes accepted for a given SV dtype (matrix may be higher precision)."""
    if np.dtype(sv_dtype) == np.complex64:
        return [np.complex64, np.complex128]
    return [np.complex128]


#: backends exercised by the ``real`` fixture
BACKENDS = ["real", "gpu", "cpu"]


def _make_backend(name):
    if name == "cpu":
        try:
            from bluesv.cpu import CpuStateVec
        except ImportError as e:  # extension not built, or no AVX2+FMA (ADR 0004/0005)
            pytest.skip(f"backend 'cpu': {e}")
        return CpuStateVec()
    if not HAVE_GPU:
        pytest.skip(f"backend {name!r} needs a GPU + CuPy + cuquantum-python")
    if name == "real":
        from .realsv import RealStateVec
        return RealStateVec()
    from bluesv.gpu import BlueStateVec
    return BlueStateVec()


@pytest.fixture(scope="session", params=BACKENDS)
def real(request):
    """Session-scoped backend wrapper (real cuStateVec, bluesv.gpu, bluesv.cpu)."""
    backend = _make_backend(request.param)
    yield backend
    backend.close()


@pytest.fixture(scope="session")
def real_only():
    """The real cuStateVec specifically (for tests that pin *its* behaviour)."""
    if not HAVE_GPU:
        pytest.skip("real cuStateVec needs a GPU + CuPy + cuquantum-python")
    from .realsv import RealStateVec
    r = RealStateVec()
    yield r
    r.close()


def rng_for(*key):
    """Deterministic RNG seeded from a tuple of test parameters."""
    seed = abs(hash(tuple(str(k) for k in key))) % (2**32)
    return np.random.default_rng(seed)


def random_state(rng, n_index_bits, dtype, normalize=True):
    n = 1 << n_index_bits
    v = rng.normal(size=n) + 1j * rng.normal(size=n)
    if normalize:
        v /= np.linalg.norm(v)
    return v.astype(dtype)


def random_unitary(rng, dim, dtype):
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(a)
    q = q * (np.diag(r) / np.abs(np.diag(r)))
    return np.ascontiguousarray(q).astype(dtype)


def random_targets_controls(rng, n_index_bits, n_targets, n_controls):
    bits = rng.permutation(n_index_bits)[: n_targets + n_controls]
    targets = [int(b) for b in bits[:n_targets]]
    controls = [int(b) for b in bits[n_targets:]]
    values = [int(v) for v in rng.integers(0, 2, size=n_controls)]
    return targets, controls, values


def assert_close(got, expected, dtype, what=""):
    tol = TOL[np.dtype(dtype)]
    np.testing.assert_allclose(got, expected, err_msg=what, **tol)
