"""Tests specific to :mod:`bluesv.gpu` (milestones M1 + M2).

The bulk of the GPU coverage comes for free: ``conftest.py``'s ``real``
fixture is parametrized over ``real`` (NVIDIA cuStateVec) and ``gpu``
(bluesv.gpu), so every differential case in the suite runs against both.

What is left here is what that shared suite cannot reach:

* the handle / workspace / stream plumbing, which has no ``bluesv.ref`` twin;
* code paths outside the differential grid -- more than 6 targets, the
  ``n >= 18`` sampler blueprint, larger state vectors;
* the raw pointer-level API (the shape the benchmark binding shim will use).
"""

from __future__ import annotations

import numpy as np
import pytest

from bluesv import ref
from bluesv.ref.enums import ComputeType, MatrixLayout, Pauli, SamplerOutput

from .conftest import DTYPES, assert_close, random_state, random_unitary, rng_for

cp = pytest.importorskip("cupy")
gpu = pytest.importorskip("bluesv.gpu")


@pytest.fixture(scope="module")
def blue():
    b = gpu.BlueStateVec()
    yield b
    b.close()


# ------------------------------------------------------------------- handle

def test_handle_lifecycle_and_version():
    h = gpu.create()
    try:
        assert gpu.get_version() == 1600
        assert gpu.get_default_workspace_size(h) == gpu.DEFAULT_WORKSPACE_SIZE
        assert gpu.DEFAULT_WORKSPACE_SIZE == 18874368
    finally:
        gpu.destroy(h)
    with pytest.raises(ValueError):
        gpu.get_default_workspace_size(h)


def test_set_stream_and_custom_workspace():
    """Gates must run on the bound stream and out of a caller-owned workspace."""
    h = gpu.create()
    stream = cp.cuda.Stream(non_blocking=True)
    ws = cp.empty(1 << 20, dtype=cp.uint8)
    try:
        gpu.set_stream(h, stream.ptr)
        gpu.set_workspace(h, int(ws.data.ptr), ws.nbytes)
        n = 8
        rng = rng_for("gpu-stream")
        sv0 = random_state(rng, n, np.complex64)
        d = cp.asarray(sv0)
        u = random_unitary(rng, 2, np.complex64)
        gpu.apply_matrix(h, d.data.ptr, 4, n, u, 4, int(MatrixLayout.ROW), 0,
                         [3], 1, [], [], 0, int(ComputeType.COMPUTE_32F))
        stream.synchronize()
        want = ref.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0, [3])
        assert_close(cp.asnumpy(d), want, np.complex64)
    finally:
        gpu.set_stream(h, 0)
        gpu.destroy(h)


def test_tiny_workspace_falls_back_gracefully():
    """A workspace too small for the staged matrix must still be correct."""
    h = gpu.create()
    try:
        gpu.set_workspace(h, int(cp.empty(64, dtype=cp.uint8).data.ptr), 64)
        n = 10
        rng = rng_for("gpu-tiny-ws")
        sv0 = random_state(rng, n, np.complex128)
        d = cp.asarray(sv0)
        u = random_unitary(rng, 16, np.complex128)
        gpu.apply_matrix(h, d.data.ptr, 5, n, u, 5, int(MatrixLayout.ROW), 0,
                         [1, 4, 7, 9], 4, [0], [1], 1,
                         int(ComputeType.COMPUTE_64F))
        want = ref.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0,
                                [1, 4, 7, 9], [0], [1])
        assert_close(cp.asnumpy(d), want, np.complex128)
    finally:
        gpu.destroy(h)


def test_workspace_sizes_are_zero(blue):
    """0 bytes for <= 5 targets (parity with the real library) and for genperm."""
    for k in range(1, 6):
        dim = 1 << k
        m = np.eye(dim, dtype=np.complex128)
        assert blue.apply_matrix_workspace_size(
            np.complex128, 20, m, MatrixLayout.ROW, 0, k, 0,
            ComputeType.COMPUTE_64F) == 0
    perm = np.arange(4, dtype=np.int64)[::-1].copy()
    assert blue.gen_perm_workspace_size(
        np.complex64, 20, perm, None, [0, 1], 0) == 0


def test_too_many_targets_is_rejected(blue):
    rng = rng_for("gpu-too-many")
    sv = random_state(rng, 14, np.complex64)
    m = np.eye(1 << 11, dtype=np.complex64)
    with pytest.raises(ValueError):
        blue.apply_matrix(sv, 14, m, MatrixLayout.ROW, 0, list(range(11)),
                          (), None, ComputeType.COMPUTE_32F)


# ------------------------------------------- paths outside the shared grid

@pytest.mark.parametrize("n_targets", [7, 8, 9, 10])
@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_matrix_many_targets(blue, n_targets, dtype):
    """The generic (k >= 7) kernel, which the differential grid stops short of."""
    rng = rng_for("gpu-many", n_targets, dtype)
    n = n_targets + 4
    sv0 = random_state(rng, n, dtype)
    u = random_unitary(rng, 1 << n_targets, dtype)
    targets = [int(b) for b in rng.permutation(n)[:n_targets]]
    ct = (ComputeType.COMPUTE_32F if np.dtype(dtype) == np.complex64
          else ComputeType.COMPUTE_64F)
    got = blue.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0, targets,
                            (), None, ct)
    want = ref.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0, targets,
                            (), None, ct)
    assert_close(got, want, dtype, f"k={n_targets}")


@pytest.mark.parametrize("n_targets", [7, 9])
def test_gen_perm_many_targets(blue, n_targets):
    rng = rng_for("gpu-genperm-many", n_targets)
    n, dtype = n_targets + 3, np.complex128
    dim = 1 << n_targets
    sv0 = random_state(rng, n, dtype)
    perm = rng.permutation(dim).astype(np.int64)
    diag = np.exp(1j * rng.uniform(0, 2 * np.pi, size=dim)).astype(dtype)
    targets = [int(b) for b in rng.permutation(n)[:n_targets]]
    for adjoint in (0, 1):
        got = blue.apply_generalized_permutation_matrix(
            sv0.copy(), n, perm, diag, adjoint, targets)
        want = ref.apply_generalized_permutation_matrix(
            sv0.copy(), n, perm, diag, adjoint, targets)
        assert_close(got, want, dtype, f"adjoint={adjoint}")


@pytest.mark.parametrize("n", [17, 18, 20])
@pytest.mark.parametrize("dtype", DTYPES)
def test_sampler_across_the_block_threshold(blue, n, dtype):
    """n < 18 uses the full fp64 cumulative; n >= 18 the 1024-block blueprint."""
    rng = rng_for("gpu-sampler-threshold", n, dtype)
    sv = random_state(rng, n, dtype)
    bit_ordering = [int(b) for b in rng.permutation(n)[:6]]
    randnums = rng.uniform(0.0, 1.0, size=256)
    sampler = ref.Sampler(sv, n, n_max_shots=len(randnums)).preprocess()
    want = sampler.sample(bit_ordering, randnums)
    got = blue.sample(sv, n, bit_ordering, randnums)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_allclose(blue.sampler_squared_norm(sv, n),
                               sampler.get_squared_norm(), rtol=1e-9)
    asc = blue.sample(sv, n, bit_ordering, randnums,
                      SamplerOutput.ASCENDING_ORDER)
    np.testing.assert_array_equal(asc, np.sort(want))


def test_sampler_extra_workspace_size_matches_the_real_grid(blue):
    """SamplerCreate's reported size depends on n_index_bits only."""
    h = gpu.create()
    try:
        for n in (10, 14, 17, 18, 22, 26):
            d = cp.zeros(4, dtype=cp.complex64)   # never dereferenced by create
            for shots in (1, 1 << 16):
                s, size = gpu.sampler_create(h, d.data.ptr, 4, n, shots)
                gpu.sampler_destroy(s)
                assert size == 8 * (1 << (n if n < 18 else n - 10)) + 128
    finally:
        gpu.destroy(h)


@pytest.mark.parametrize("n_targets", [1, 2, 3, 5])
def test_large_state_vector(blue, n_targets):
    """A grid big enough to exercise multi-block enumeration end to end."""
    rng = rng_for("gpu-large", n_targets)
    n, dtype = 20, np.complex64
    sv0 = random_state(rng, n, dtype)
    u = random_unitary(rng, 1 << n_targets, dtype)
    bits = rng.permutation(n)[: n_targets + 2]
    targets = [int(b) for b in bits[:n_targets]]
    controls = [int(b) for b in bits[n_targets:]]
    got = blue.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0, targets,
                            controls, [1, 0], ComputeType.COMPUTE_32F)
    want = ref.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0, targets,
                            controls, [1, 0], ComputeType.COMPUTE_32F)
    assert_close(got, want, dtype)


def test_abs2sum_array_with_no_bit_ordering(blue):
    """An empty bit_ordering yields the single total-probability bin."""
    rng = rng_for("gpu-abs2sum-empty")
    n, dtype = 12, np.complex128
    sv = random_state(rng, n, dtype)
    got = blue.abs2sum_array(sv, n, [], [], [])
    want = ref.abs2sum_array(sv, n, [], [], [])
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)


def test_pauli_rotation_with_no_targets(blue):
    """An empty Pauli string is a global phase on the control-matching subspace."""
    rng = rng_for("gpu-pauli-empty")
    n, dtype, theta = 10, np.complex128, 0.37
    sv0 = random_state(rng, n, dtype)
    got = blue.apply_pauli_rotation(sv0.copy(), n, theta, [], [], [2], [1])
    want = ref.apply_pauli_rotation(sv0.copy(), n, theta, [], [], [2], [1])
    assert_close(got, want, dtype)


def test_expectation_on_many_basis_bits(blue):
    rng = rng_for("gpu-expect-many")
    n, dtype, k = 12, np.complex128, 8
    sv = random_state(rng, n, dtype)
    dim = 1 << k
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    herm = ((a + a.conj().T) / 2).astype(dtype)
    basis = [int(b) for b in rng.permutation(n)[:k]]
    got, res = blue.compute_expectation(sv, n, herm, MatrixLayout.ROW, basis,
                                        ComputeType.COMPUTE_64F)
    want, _ = ref.compute_expectation(sv, n, herm, MatrixLayout.ROW, basis,
                                      ComputeType.COMPUTE_64F)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)
    assert res == 0.0


# --------------------------------------------------- raw pointer-level API

def test_pointer_level_api_round_trip():
    """The C-shaped surface the benchmark shim (plan 6b) will bind to."""
    h = gpu.create()
    try:
        n, dtype = 12, np.complex64
        d = cp.empty(1 << n, dtype=cp.complex64)
        gpu.initialize_state_vector(h, d.data.ptr, 4, n, 0)   # ZERO
        hgate = np.array([[1, 1], [1, -1]], dtype=np.complex64) / np.sqrt(2)
        x = np.array([[0, 1], [1, 0]], dtype=np.complex64)
        gpu.apply_matrix(h, d.data.ptr, 4, n, hgate, 4, int(MatrixLayout.ROW),
                         0, [0], 1, [], [], 0, int(ComputeType.COMPUTE_32F))
        for q in range(1, n):
            gpu.apply_matrix(h, d.data.ptr, 4, n, x, 4, int(MatrixLayout.ROW),
                             0, [q], 1, [q - 1], [1], 1,
                             int(ComputeType.COMPUTE_32F))
        expected = np.zeros(1 << n, dtype=dtype)
        ref.initialize_state_vector(expected, n, 2)           # GHZ
        assert_close(cp.asnumpy(d), expected, dtype)

        # sampler quintet on the same device pointer
        sampler, ws_size = gpu.sampler_create(h, d.data.ptr, 4, n, 8)
        ws = cp.empty(ws_size, dtype=cp.uint8)
        gpu.sampler_preprocess(h, sampler, int(ws.data.ptr), ws_size)
        out = np.zeros(8, dtype=np.int64)
        gpu.sampler_sample(h, sampler, out.ctypes.data, list(range(n)), n,
                           np.linspace(0.01, 0.99, 8), 8,
                           int(SamplerOutput.RANDNUM_ORDER))
        np.testing.assert_allclose(
            gpu.sampler_get_squared_norm(h, sampler), 1.0, rtol=1e-6)
        gpu.sampler_destroy(sampler)
        # a GHZ state only ever samples |0...0> or |1...1>
        assert set(out.tolist()) <= {0, (1 << n) - 1}
    finally:
        gpu.destroy(h)


def test_pauli_expectation_pointer_level():
    h = gpu.create()
    try:
        n, dtype = 10, np.complex128
        rng = rng_for("gpu-pauli-expect-ptr")
        sv = random_state(rng, n, dtype)
        d = cp.asarray(sv)
        out = np.zeros(2, dtype=np.float64)
        gpu.compute_expectations_on_pauli_basis(
            h, d.data.ptr, 5, n, out.ctypes.data,
            [[int(Pauli.Z), int(Pauli.X)], [int(Pauli.Y)]], 2,
            [[1, 4], [7]], [2, 1])
        want = ref.compute_expectations_on_pauli_basis(
            sv, n, [[Pauli.Z, Pauli.X], [Pauli.Y]], [[1, 4], [7]])
        np.testing.assert_allclose(out, want, rtol=1e-11, atol=1e-12)
    finally:
        gpu.destroy(h)
