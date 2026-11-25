"""Probe real cuStateVec's workspace-size queries and record them as a fixture.

Kernel-level details of cuStateVec are undocumented; the workspace-size queries
are one of the few observable signals about when the library needs staging
memory.  Recording them (plan section 9) lets M1 reproduce the two-call
``GetWorkspaceSize`` -> ``Execute`` contract with the same numbers.

Usage::

    python -m bluesv.tools.probe_workspace_sizes [-o src/bluesv/fixtures/real_workspace_sizes.json]
"""

from __future__ import annotations

import argparse
import json
import os
import platform

import numpy as np

import cupy as cp
from cuquantum import custatevec as cusv

from bluesv.ref.enums import ComputeType, MatrixLayout
from bluesv.tests.realsv import RealStateVec

N_QUBITS_GRID = list(range(10, 25, 2))          # 10, 12, ..., 24
N_TARGETS_GRID = list(range(1, 9))              # 1..8
N_CONTROLS_GRID = [0, 1, 2]
PRECISIONS = [("complex64", np.complex64), ("complex128", np.complex128)]
# Every n (not just the step-2 grid): the sampler's workspace formula has a
# threshold between 16 and 18 index bits that is worth locating exactly.
SAMPLER_QUBITS = list(range(10, 25))
SAMPLER_MAX_SHOTS = [1, 1024, 65536]


def _compute_type(dtype):
    return (ComputeType.COMPUTE_32F if np.dtype(dtype) == np.complex64
            else ComputeType.COMPUTE_64F)


def _matrix_dtype(dtype):
    # The matrix must be at least the precision of the state vector.
    return dtype


def probe(real):
    out = {}

    apply_matrix = []
    for prec_name, dtype in PRECISIONS:
        ct = _compute_type(dtype)
        for n_targets in N_TARGETS_GRID:
            dim = 1 << n_targets
            matrix = np.zeros((dim, dim), dtype=_matrix_dtype(dtype))
            for n_qubits in N_QUBITS_GRID:
                for n_controls in N_CONTROLS_GRID:
                    if n_targets + n_controls > n_qubits:
                        continue
                    for adjoint in (0, 1):
                        size = real.apply_matrix_workspace_size(
                            dtype, n_qubits, matrix, MatrixLayout.ROW, adjoint,
                            n_targets, n_controls, ct,
                        )
                        apply_matrix.append(dict(
                            sv_dtype=prec_name, n_index_bits=n_qubits,
                            n_targets=n_targets, n_controls=n_controls,
                            adjoint=adjoint, layout="ROW",
                            matrix_dtype=prec_name,
                            compute_type=ComputeType(ct).name,
                            matrix_location="host",
                            workspace_size_in_bytes=int(size),
                        ))
    out["apply_matrix_get_workspace_size"] = apply_matrix

    gen_perm = []
    for prec_name, dtype in PRECISIONS:
        for n_targets in N_TARGETS_GRID:
            dim = 1 << n_targets
            perm = np.arange(dim, dtype=np.int64)[::-1].copy()
            diag = np.ones(dim, dtype=dtype)
            for kind, p, d in (("both", perm, diag), ("diag", None, diag),
                               ("perm", perm, None)):
                for n_qubits in N_QUBITS_GRID:
                    for n_controls in N_CONTROLS_GRID:
                        if n_targets + n_controls > n_qubits:
                            continue
                        targets = list(range(n_targets))
                        size = real.gen_perm_workspace_size(
                            dtype, n_qubits, p, d, targets, n_controls,
                        )
                        gen_perm.append(dict(
                            sv_dtype=prec_name, n_index_bits=n_qubits,
                            n_targets=n_targets, n_controls=n_controls,
                            kind=kind, diagonals_dtype=prec_name,
                            permutation_location="host",
                            workspace_size_in_bytes=int(size),
                        ))
    out["apply_generalized_permutation_matrix_get_workspace_size"] = gen_perm

    expectation = []
    for prec_name, dtype in PRECISIONS:
        ct = _compute_type(dtype)
        for n_basis_bits in N_TARGETS_GRID:
            dim = 1 << n_basis_bits
            matrix = np.zeros((dim, dim), dtype=dtype)
            for n_qubits in N_QUBITS_GRID:
                if n_basis_bits > n_qubits:
                    continue
                size = cusv.compute_expectation_get_workspace_size(
                    real.handle, _cuda_dtype(dtype), n_qubits,
                    matrix.ctypes.data, _cuda_dtype(dtype),
                    int(MatrixLayout.ROW), n_basis_bits,
                    _real_ct(ct),
                )
                expectation.append(dict(
                    sv_dtype=prec_name, n_index_bits=n_qubits,
                    n_basis_bits=n_basis_bits,
                    workspace_size_in_bytes=int(size),
                ))
    out["compute_expectation_get_workspace_size"] = expectation

    sampler = []
    for prec_name, dtype in PRECISIONS:
        for n_qubits in SAMPLER_QUBITS:
            d = cp.zeros(1 << n_qubits, dtype=dtype)
            for n_max_shots in SAMPLER_MAX_SHOTS:
                s, ws = cusv.sampler_create(
                    real.handle, d.data.ptr, _cuda_dtype(dtype), n_qubits,
                    n_max_shots)
                cusv.sampler_destroy(s)
                sampler.append(dict(
                    sv_dtype=prec_name, n_index_bits=n_qubits,
                    n_max_shots=n_max_shots,
                    extra_workspace_size_in_bytes=int(ws),
                ))
            del d
            cp.get_default_memory_pool().free_all_blocks()
    out["sampler_create_extra_workspace_size"] = sampler

    out["default_workspace_size_in_bytes"] = int(
        cusv.get_default_workspace_size(real.handle))
    return out


def _cuda_dtype(dtype):
    from bluesv.tests.realsv import cuda_dtype
    return cuda_dtype(dtype)


def _real_ct(ct):
    from bluesv.tests.realsv import real_compute_type
    return real_compute_type(ct)


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_out = os.path.join(here, "fixtures", "real_workspace_sizes.json")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--output", default=default_out)
    args = ap.parse_args()

    real = RealStateVec()
    try:
        data = probe(real)
    finally:
        real.close()

    props = cp.cuda.runtime.getDeviceProperties(0)
    payload = {
        "_meta": {
            "custatevec_version": int(cusv.get_version()),
            "gpu": props["name"].decode(),
            "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
            "cupy": cp.__version__,
            "platform": platform.platform(),
            "note": (
                "Sizes reported by the real library's *GetWorkspaceSize queries "
                "(host-resident matrices / permutation tables). Observed on "
                "cuStateVec 1.6.0: apply_matrix needs extra workspace only for "
                ">= 6 targets (>= 1 MiB, growing with n_index_bits and "
                "saturating at n_index_bits = 22); "
                "apply_generalized_permutation_matrix never needs any; "
                "compute_expectation needs it only for >= 5 basis bits; the "
                "sampler's extra workspace depends on n_index_bits alone (not "
                "on n_max_shots)."
            ),
        },
        **data,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(payload, f, indent=1, sort_keys=False)
    print(f"wrote {args.output}")
    for key, rows in data.items():
        if isinstance(rows, list):
            sizes = {r.get("workspace_size_in_bytes",
                           r.get("extra_workspace_size_in_bytes")) for r in rows}
            print(f"  {key}: {len(rows)} rows, distinct sizes = {sorted(sizes)}")
        else:
            print(f"  {key}: {rows}")


if __name__ == "__main__":
    main()
