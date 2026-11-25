"""The recorded real-cuStateVec workspace sizes must still match the live library.

The fixture (``src/bluesv/fixtures/real_workspace_sizes.json``, regenerate with
``python -m bluesv.tools.probe_workspace_sizes``) is what M1 has to reproduce
in its own ``*GetWorkspaceSize`` implementations.

These pin the *real* library's grid, so they use the ``real_only`` fixture
rather than the backend-parametrized ``real`` one: ``bluesv.gpu`` matches the
0-byte answers for <= 5 targets but deliberately reports 0 above that too (its
kernels stage the gate matrix in the handle's own workspace), which is
strictly more permissive than -- not identical to -- NVIDIA's numbers.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from bluesv.ref.enums import ComputeType, MatrixLayout

FIXTURE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "fixtures", "real_workspace_sizes.json",
)

_DTYPES = {"complex64": np.complex64, "complex128": np.complex128}


@pytest.fixture(scope="module")
def fixture_data():
    with open(FIXTURE) as f:
        return json.load(f)


def test_fixture_is_present_and_tagged(fixture_data):
    meta = fixture_data["_meta"]
    assert meta["custatevec_version"] == 1600
    for key in ("apply_matrix_get_workspace_size",
                "apply_generalized_permutation_matrix_get_workspace_size",
                "compute_expectation_get_workspace_size",
                "sampler_create_extra_workspace_size"):
        assert len(fixture_data[key]) > 0


def test_apply_matrix_workspace_sizes_match_live(real_only, fixture_data):
    rows = fixture_data["apply_matrix_get_workspace_size"]
    # spot-check a deterministic subset (the full grid is re-probed by the tool)
    for row in rows[::37]:
        dtype = _DTYPES[row["sv_dtype"]]
        dim = 1 << row["n_targets"]
        matrix = np.zeros((dim, dim), dtype=_DTYPES[row["matrix_dtype"]])
        live = real_only.apply_matrix_workspace_size(
            dtype, row["n_index_bits"], matrix, MatrixLayout[row["layout"]],
            row["adjoint"], row["n_targets"], row["n_controls"],
            ComputeType[row["compute_type"]],
        )
        assert live == row["workspace_size_in_bytes"], row


def test_gen_perm_workspace_sizes_match_live(real_only, fixture_data):
    rows = fixture_data["apply_generalized_permutation_matrix_get_workspace_size"]
    for row in rows[::53]:
        dtype = _DTYPES[row["sv_dtype"]]
        dim = 1 << row["n_targets"]
        perm = (np.arange(dim, dtype=np.int64)[::-1].copy()
                if row["kind"] in ("both", "perm") else None)
        diag = (np.ones(dim, dtype=_DTYPES[row["diagonals_dtype"]])
                if row["kind"] in ("both", "diag") else None)
        live = real_only.gen_perm_workspace_size(
            dtype, row["n_index_bits"], perm, diag,
            list(range(row["n_targets"])), row["n_controls"],
        )
        assert live == row["workspace_size_in_bytes"], row


def test_observed_workspace_thresholds(fixture_data):
    """Pin the qualitative findings M1 must reproduce."""
    rows = fixture_data["apply_matrix_get_workspace_size"]
    assert all(r["workspace_size_in_bytes"] == 0
               for r in rows if r["n_targets"] <= 5)
    assert all(r["workspace_size_in_bytes"] >= 1 << 20
               for r in rows if r["n_targets"] >= 6)

    gp = fixture_data["apply_generalized_permutation_matrix_get_workspace_size"]
    assert all(r["workspace_size_in_bytes"] == 0 for r in gp)

    exp = fixture_data["compute_expectation_get_workspace_size"]
    assert all(r["workspace_size_in_bytes"] == 0
               for r in exp if r["n_basis_bits"] <= 4)
    assert all(r["workspace_size_in_bytes"] >= 1 << 20
               for r in exp if r["n_basis_bits"] >= 5)

    # Sampler workspace is a function of n_index_bits only, and follows
    # 8 * 2**n + 128 below 18 index bits, 8 * 2**(n-10) + 128 at/above it
    # (i.e. it switches from a full fp64 cumulative array to per-1024-amplitude
    # block sums).
    for row in fixture_data["sampler_create_extra_workspace_size"]:
        n = row["n_index_bits"]
        expected = 8 * (1 << (n if n < 18 else n - 10)) + 128
        assert row["extra_workspace_size_in_bytes"] == expected, row
