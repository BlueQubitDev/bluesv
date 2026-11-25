"""The api-mode shim: argument marshalling, checked against ``bluesv.ref``.

The three ``api``-mode benchmarks call ``cuquantum.custatevec`` with a mix of
raw host pointers, raw *device* pointers and Python tuples for the same
arguments (NOTES_benchmarks.md section A.3).  Those conventions -- not the
kernels, which the differential suite already covers -- are what this file
pins down, using exactly the calls the benchmarks make.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from bluesv import ref  # noqa: E402
from bluesv.shim import custatevec as cusv  # noqa: E402

C64, C128 = 4, 5          # cudaDataType
COMPUTE_32F = 4
ROW = 1

N = 6


@pytest.fixture
def handle():
    h = cusv.create()
    stream = cp.cuda.Stream()
    cusv.set_stream(h, stream.ptr)
    yield h
    cusv.destroy(h)


def _sv():
    rng = np.random.default_rng(11)
    a = (rng.normal(size=1 << N) + 1j * rng.normal(size=1 << N)).astype(np.complex64)
    return a / np.linalg.norm(a)


def test_enums_match_the_real_library():
    assert (int(cusv.MatrixLayout.COL), int(cusv.MatrixLayout.ROW)) == (0, 1)
    assert int(cusv.SamplerOutput.RANDNUM_ORDER) == 0
    assert int(cusv.SamplerOutput.ASCENDING_ORDER) == 1
    assert cusv.get_version() == 1600


@pytest.mark.parametrize("location", ["host", "device"])
def test_apply_matrix_pointer_conventions(handle, location):
    """targets/controls as raw host int32 pointers; matrix on host *or* device."""
    host = _sv()
    sv = cp.asarray(host)
    targets_data = np.asarray([1, 3], dtype=np.int32)
    controls_data = np.asarray([5], dtype=np.int32)

    rng = np.random.default_rng(3)
    m = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    m = np.ascontiguousarray(m, dtype=np.complex64)
    xp = cp if location == "device" else np
    matrix = xp.asarray(m)
    matrix_ptr = (matrix.data.ptr if location == "device"
                  else matrix.ctypes.data)

    assert cusv.apply_matrix_get_workspace_size(
        handle, C64, N, matrix_ptr, C64, ROW, 0, 2, 1, COMPUTE_32F) == 0
    cusv.apply_matrix(
        handle, sv.data.ptr, C64, N, matrix_ptr, C64, ROW, 0,
        targets_data.ctypes.data, 2,
        controls_data.ctypes.data, 0, 1,   # control_bit_values = NULL
        COMPUTE_32F, 0, 0)

    want = ref.apply.apply_matrix(host.copy(), N, m, ROW, 0, [1, 3], [5],
                                  None, COMPUTE_32F)
    np.testing.assert_allclose(cp.asnumpy(sv), want, atol=1e-5)


@pytest.mark.parametrize("location", ["host", "device"])
def test_generalized_permutation_pointer_conventions(handle, location):
    """targets/controls as tuples; permutation and diagonals as raw pointers."""
    host = _sv()
    sv = cp.asarray(host)
    xp = cp if location == "device" else np
    perm = xp.asarray([3, 0, 1, 2], dtype=xp.int64)
    diag = xp.asarray(np.array([1, 1j, -1, -1j], dtype=np.complex64))
    ptr = (lambda a: a.data.ptr) if location == "device" else (lambda a: a.ctypes.data)

    assert cusv.apply_generalized_permutation_matrix_get_workspace_size(
        handle, C64, N, ptr(perm), ptr(diag), C64, (0, 4), 2, 0) == 0
    cusv.apply_generalized_permutation_matrix(
        handle, sv.data.ptr, C64, N, ptr(perm), ptr(diag), C64, 0,
        (0, 4), 2, (), 0, 0, 0, 0)

    want = ref.apply.apply_generalized_permutation_matrix(
        host.copy(), N, [3, 0, 1, 2],
        np.array([1, 1j, -1, -1j], dtype=np.complex64), 0, [0, 4], [], None)
    np.testing.assert_allclose(cp.asnumpy(sv), want, atol=1e-5)


def test_sampler_host_pointer_conventions(handle):
    """bit_strings and randnums are host pointers; bit_ordering is a tuple."""
    host = _sv()
    sv = cp.asarray(host)
    n_shots = 32
    bit_strings = np.empty((n_shots,), dtype=np.int64)
    randnums = np.random.default_rng(5).random(n_shots)

    sampler, ws_size = cusv.sampler_create(handle, sv.data.ptr, C64, N, n_shots)
    assert ws_size == 8 * (1 << N) + 128       # the real library's grid
    try:
        ws = cp.cuda.alloc(ws_size)
        cusv.sampler_preprocess(handle, sampler, ws.ptr, ws_size)
        cusv.sampler_sample(
            handle, sampler, bit_strings.ctypes.data, tuple(range(N)), N,
            randnums.ctypes.data, n_shots, cusv.SamplerOutput.RANDNUM_ORDER)
    finally:
        cusv.sampler_destroy(sampler)

    model = ref.sampler.Sampler(host, N, n_shots)
    model.preprocess()
    want = model.sample(list(range(N)), randnums, 0)
    np.testing.assert_array_equal(bit_strings, np.asarray(want))


def test_install_shadows_only_the_submodule():
    import cuquantum

    from bluesv.shim import install, installed

    install()
    assert installed()
    from cuquantum import custatevec as shadowed
    assert shadowed is cusv
    # the rest of the real package must survive -- the suite imports
    # cudaDataType/ComputeType from it and cutensornet at module scope
    assert int(cuquantum.cudaDataType.CUDA_C_32F) == C64
    assert int(cuquantum.ComputeType.COMPUTE_32F) == COMPUTE_32F
    assert cuquantum.cutensornet is not None
