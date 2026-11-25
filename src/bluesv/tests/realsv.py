"""Thin wrapper putting the REAL cuStateVec behind the same call signatures as
:mod:`bluesv.ref`, so the differential tests read as ``ref.f(...) == real.f(...)``.

State vectors go in and out as NumPy arrays; the wrapper stages them on the GPU
with CuPy.  Requires an NVIDIA GPU, ``cupy`` and ``cuquantum-python`` (24.08,
i.e. the ``cuquantum.custatevec`` module layout with ``get_version() == 1600``).
"""

from __future__ import annotations

import numpy as np

import cupy as cp
from cuquantum import ComputeType as _RealComputeType
from cuquantum import cudaDataType
from cuquantum import custatevec as cusv

from bluesv.ref.enums import ComputeType, MatrixLayout, SamplerOutput

_DTYPE_TO_CUDA = {
    np.dtype(np.complex64): cudaDataType.CUDA_C_32F,
    np.dtype(np.complex128): cudaDataType.CUDA_C_64F,
}


def cuda_dtype(dtype):
    return _DTYPE_TO_CUDA[np.dtype(dtype)]


def real_compute_type(compute_type):
    return _RealComputeType(int(ComputeType(compute_type)))


def matrix_buffer(matrix, layout):
    """Return a host array whose memory layout matches ``layout``."""
    a = np.asarray(matrix)
    if a.ndim == 1:
        return np.ascontiguousarray(a)
    if MatrixLayout(layout) == MatrixLayout.ROW:
        return np.ascontiguousarray(a)
    return np.asfortranarray(a)


class RealStateVec:
    """Owns a cuStateVec handle for the lifetime of the test session."""

    def __init__(self):
        self.handle = cusv.create()
        self._md_handles = []    # per-device handles for the multi-device swap

    def close(self):
        if self.handle:
            cusv.destroy(self.handle)
            self.handle = 0
        for d, h in enumerate(self._md_handles):
            with cp.cuda.Device(d):
                cusv.destroy(h)
        self._md_handles = []

    # ---------------------------------------------------------------- gates
    def apply_matrix(
        self,
        sv,
        n_index_bits,
        matrix,
        layout=MatrixLayout.ROW,
        adjoint=0,
        targets=(),
        controls=(),
        control_bit_values=None,
        compute_type=ComputeType.COMPUTE_DEFAULT,
    ):
        d = cp.asarray(sv)
        buf = matrix_buffer(matrix, layout)
        controls = list(controls or ())
        cbv = list(control_bit_values or ())
        ws = cusv.apply_matrix_get_workspace_size(
            self.handle, cuda_dtype(sv.dtype), n_index_bits, buf.ctypes.data,
            cuda_dtype(buf.dtype), int(MatrixLayout(layout)), int(adjoint),
            len(targets), len(controls), real_compute_type(compute_type),
        )
        wsbuf = cp.empty(ws, dtype=cp.uint8) if ws else None
        cusv.apply_matrix(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits,
            buf.ctypes.data, cuda_dtype(buf.dtype), int(MatrixLayout(layout)),
            int(adjoint), list(targets), len(targets), controls, cbv,
            len(controls), real_compute_type(compute_type),
            wsbuf.data.ptr if ws else 0, ws,
        )
        sv[...] = cp.asnumpy(d)
        return sv

    def apply_generalized_permutation_matrix(
        self,
        sv,
        n_index_bits,
        permutation=None,
        diagonals=None,
        adjoint=0,
        targets=(),
        controls=(),
        control_bit_values=None,
    ):
        d = cp.asarray(sv)
        perm = 0 if permutation is None else np.ascontiguousarray(permutation, dtype=np.int64)
        diag = None if diagonals is None else np.ascontiguousarray(diagonals)
        diag_ptr = 0 if diag is None else diag.ctypes.data
        diag_dt = cuda_dtype(sv.dtype) if diag is None else cuda_dtype(diag.dtype)
        controls = list(controls or ())
        cbv = list(control_bit_values or ())
        perm_arg = 0 if permutation is None else perm.tolist()
        ws = cusv.apply_generalized_permutation_matrix_get_workspace_size(
            self.handle, cuda_dtype(sv.dtype), n_index_bits, perm_arg, diag_ptr,
            diag_dt, list(targets), len(targets), len(controls),
        )
        wsbuf = cp.empty(ws, dtype=cp.uint8) if ws else None
        cusv.apply_generalized_permutation_matrix(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits, perm_arg,
            diag_ptr, diag_dt, int(adjoint), list(targets), len(targets),
            controls, cbv, len(controls), wsbuf.data.ptr if ws else 0, ws,
        )
        sv[...] = cp.asnumpy(d)
        return sv

    def apply_pauli_rotation(
        self, sv, n_index_bits, theta, paulis=(), targets=(),
        controls=(), control_bit_values=None,
    ):
        d = cp.asarray(sv)
        cusv.apply_pauli_rotation(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits,
            float(theta), [int(p) for p in paulis], list(targets), len(targets),
            list(controls or ()), list(control_bit_values or ()),
            len(controls or ()),
        )
        sv[...] = cp.asnumpy(d)
        return sv

    # ---------------------------------------------------------- measurement
    def abs2sum_on_z_basis(self, sv, n_index_bits, get_parity0, get_parity1, basis_bits):
        d = cp.asarray(sv)
        return cusv.abs2sum_on_z_basis(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits,
            bool(get_parity0), bool(get_parity1), list(basis_bits), len(basis_bits),
        )

    def abs2sum_array(
        self, sv, n_index_bits, bit_ordering=(), mask_bit_string=(), mask_ordering=()
    ):
        d = cp.asarray(sv)
        out = np.zeros(1 << len(bit_ordering), dtype=np.float64)
        cusv.abs2sum_array(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits,
            out.ctypes.data, list(bit_ordering), len(bit_ordering),
            list(mask_bit_string or ()), list(mask_ordering or ()),
            len(mask_ordering or ()),
        )
        return out

    def collapse_on_z_basis(self, sv, n_index_bits, parity, basis_bits, norm):
        d = cp.asarray(sv)
        cusv.collapse_on_z_basis(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits,
            int(parity), list(basis_bits), len(basis_bits), float(norm),
        )
        sv[...] = cp.asnumpy(d)
        return sv

    def collapse_by_bit_string(self, sv, n_index_bits, bit_string, bit_ordering, norm):
        d = cp.asarray(sv)
        cusv.collapse_by_bit_string(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits,
            list(bit_string), list(bit_ordering), len(bit_string), float(norm),
        )
        sv[...] = cp.asnumpy(d)
        return sv

    def measure_on_z_basis(self, sv, n_index_bits, basis_bits, randnum, collapse):
        d = cp.asarray(sv)
        parity = cusv.measure_on_z_basis(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits,
            list(basis_bits), len(basis_bits), float(randnum), int(collapse),
        )
        sv[...] = cp.asnumpy(d)
        return int(parity)

    def batch_measure(self, sv, n_index_bits, bit_ordering, randnum, collapse):
        d = cp.asarray(sv)
        out = np.zeros(len(bit_ordering), dtype=np.int32)
        cusv.batch_measure(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits,
            out.ctypes.data, list(bit_ordering), len(bit_ordering),
            float(randnum), int(collapse),
        )
        sv[...] = cp.asnumpy(d)
        return out.tolist()

    # ---------------------------------------------------------- swap bits
    def swap_index_bits(self, sv, n_index_bits, swapped_bits,
                        mask_bit_string=(), mask_ordering=()):
        d = cp.asarray(sv)
        cusv.swap_index_bits(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits,
            [list(p) for p in swapped_bits], len(swapped_bits),
            list(mask_bit_string or ()), list(mask_ordering or ()),
            len(mask_ordering or ()),
        )
        sv[...] = cp.asnumpy(d)
        return sv

    # ------------------------------------------------ multi-device swap bits
    def _mdsib_handles(self, n_sub):
        """One real handle per device 0..n_sub-1, created lazily under its
        device (the sub-SV order pinned against cuStateVec)."""
        while len(self._md_handles) < n_sub:
            with cp.cuda.Device(len(self._md_handles)):
                self._md_handles.append(cusv.create())
        return self._md_handles[:n_sub]

    def multi_device_swap_index_bits(self, sv, n_global_index_bits,
                                     n_local_index_bits, swapped_bits,
                                     mask_bit_string=(), mask_ordering=(),
                                     device_network_type=1):
        """Stages sub-SV ``p`` on device ``p``, swaps, gathers back into ``sv``."""
        from bluesv.gpu.multisv import enable_peer_access  # kernel-free helper

        n_global, n_local = int(n_global_index_bits), int(n_local_index_bits)
        n_sub = 1 << n_global
        enable_peer_access(range(n_sub))
        handles = self._mdsib_handles(n_sub)
        subs = []
        for p in range(n_sub):
            with cp.cuda.Device(p):
                subs.append(cp.asarray(sv[p << n_local:(p + 1) << n_local]))
        cusv.multi_device_swap_index_bits(
            handles, n_sub, [int(s.data.ptr) for s in subs],
            cuda_dtype(sv.dtype), n_global, n_local,
            [list(p) for p in swapped_bits], len(swapped_bits),
            list(mask_bit_string or ()), list(mask_ordering or ()),
            len(mask_ordering or ()), int(device_network_type))
        for p in range(n_sub):
            with cp.cuda.Device(p):
                cp.cuda.runtime.deviceSynchronize()
                sv[p << n_local:(p + 1) << n_local] = cp.asnumpy(subs[p])
        return sv

    # -------------------------------------------------------------- sampler
    def sample(self, sv, n_index_bits, bit_ordering, randnums,
               output=SamplerOutput.RANDNUM_ORDER):
        d = cp.asarray(sv)
        randnums = list(np.asarray(randnums, dtype=np.float64).reshape(-1))
        sampler, ws = cusv.sampler_create(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits,
            max(len(randnums), 1),
        )
        try:
            wsbuf = cp.empty(ws, dtype=cp.uint8) if ws else None
            cusv.sampler_preprocess(
                self.handle, sampler, wsbuf.data.ptr if ws else 0, ws
            )
            out = np.zeros(len(randnums), dtype=np.int64)
            cusv.sampler_sample(
                self.handle, sampler, out.ctypes.data, list(bit_ordering),
                len(bit_ordering), randnums, len(randnums), int(output),
            )
            return out
        finally:
            cusv.sampler_destroy(sampler)

    def sampler_squared_norm(self, sv, n_index_bits):
        d = cp.asarray(sv)
        sampler, ws = cusv.sampler_create(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits, 1
        )
        try:
            wsbuf = cp.empty(ws, dtype=cp.uint8) if ws else None
            cusv.sampler_preprocess(
                self.handle, sampler, wsbuf.data.ptr if ws else 0, ws
            )
            return cusv.sampler_get_squared_norm(self.handle, sampler)
        finally:
            cusv.sampler_destroy(sampler)

    # ---------------------------------------------------------- expectation
    def compute_expectation(
        self, sv, n_index_bits, matrix, layout=MatrixLayout.ROW, basis_bits=(),
        compute_type=ComputeType.COMPUTE_DEFAULT,
    ):
        d = cp.asarray(sv)
        buf = matrix_buffer(matrix, layout)
        ev = np.zeros(1, dtype=np.complex128)
        ws = cusv.compute_expectation_get_workspace_size(
            self.handle, cuda_dtype(sv.dtype), n_index_bits, buf.ctypes.data,
            cuda_dtype(buf.dtype), int(MatrixLayout(layout)), len(basis_bits),
            real_compute_type(compute_type),
        )
        wsbuf = cp.empty(ws, dtype=cp.uint8) if ws else None
        cusv.compute_expectation(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits,
            ev.ctypes.data, cudaDataType.CUDA_C_64F, buf.ctypes.data,
            cuda_dtype(buf.dtype), int(MatrixLayout(layout)), list(basis_bits),
            len(basis_bits), real_compute_type(compute_type),
            wsbuf.data.ptr if ws else 0, ws,
        )
        # NOTE: the C API's residualNorm output is documented as "not available
        # in this version" and is left uninitialized -- deliberately ignored.
        return complex(ev[0]), 0.0

    def compute_expectations_on_pauli_basis(
        self, sv, n_index_bits, pauli_operators_array, basis_bits_array
    ):
        d = cp.asarray(sv)
        out = np.zeros(len(pauli_operators_array), dtype=np.float64)
        cusv.compute_expectations_on_pauli_basis(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits,
            out.ctypes.data, [[int(p) for p in ps] for ps in pauli_operators_array],
            len(pauli_operators_array), [list(b) for b in basis_bits_array],
            [len(b) for b in basis_bits_array],
        )
        return out

    # ------------------------------------------------------------------ init
    def initialize_state_vector(self, sv, n_index_bits, sv_type):
        d = cp.asarray(sv)
        cusv.initialize_state_vector(
            self.handle, d.data.ptr, cuda_dtype(sv.dtype), n_index_bits, int(sv_type)
        )
        sv[...] = cp.asnumpy(d)
        return sv

    # -------------------------------------------------------- workspace query
    def apply_matrix_workspace_size(
        self, sv_dtype, n_index_bits, matrix, layout, adjoint, n_targets,
        n_controls, compute_type,
    ):
        buf = matrix_buffer(matrix, layout)
        return cusv.apply_matrix_get_workspace_size(
            self.handle, cuda_dtype(sv_dtype), n_index_bits, buf.ctypes.data,
            cuda_dtype(buf.dtype), int(MatrixLayout(layout)), int(adjoint),
            int(n_targets), int(n_controls), real_compute_type(compute_type),
        )

    def gen_perm_workspace_size(
        self, sv_dtype, n_index_bits, permutation, diagonals, targets, n_controls
    ):
        perm_arg = 0 if permutation is None else list(np.asarray(permutation, dtype=np.int64))
        if diagonals is None:
            diag_ptr, diag_dt = 0, cuda_dtype(sv_dtype)
        else:
            diag = np.ascontiguousarray(diagonals)
            diag_ptr, diag_dt = diag.ctypes.data, cuda_dtype(diag.dtype)
        return cusv.apply_generalized_permutation_matrix_get_workspace_size(
            self.handle, cuda_dtype(sv_dtype), n_index_bits, perm_arg, diag_ptr,
            diag_dt, list(targets), len(targets), int(n_controls),
        )
