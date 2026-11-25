"""Run a Cirq circuit on :mod:`bluesv.gpu` -- the engine behind the
``cirq-bluesv`` benchmark backend (plan section 6a / C3).

This is a *driver*, not a simulator: it lowers each Cirq operation to one
``custatevecApplyMatrix``-shaped call and defers everything else (sampling) to
the bluesv sampler.  The lowered record list *is* the circuit IR, and it is where
gate fusion happens -- :mod:`bluesv.fusion` rewrites it into a shorter list of
the same shape before ``run()`` ever sees it, which is exactly the division of
labour cuStateVec assumes: fusion lives in the caller (plan section 1.1, and
``docs/decisions/0002-cirq-gate-fusion.md``).  ``fusion_max_qubits=0`` restores the
historical one-op-one-call behaviour bit for bit, and ``BLUESV_COMMUTE=0``
restores the pre-F3 order-preserving clustering (plan section 3.4c).

Two conventions have to line up, and getting either wrong is invisible until a
benchmark's post-processing fails:

* **Qubit order.**  Cirq numbers ``LineQubit(i)`` and we map it to state-vector
  index bit ``i`` (bit 0 = LSB).  Note this is *not* Cirq's own state-vector
  layout, where the first qubit is the most significant bit -- see
  :func:`state_vector_to_cirq`.
* **Matrix index order.**  In ``cirq.unitary(op)`` the *first* qubit of
  ``op.qubits`` is the most significant matrix index bit; bluesv's
  ``targets[0]`` is the *least* significant.  Hence ``targets`` is
  ``op.qubits`` reversed.
"""

from __future__ import annotations

import numpy as np

import cupy as cp

from bluesv import gpu
from bluesv.lower import (  # noqa: F401  -- re-exported
    _default_fusion_cap,
    lower_circuit,
    state_vector_to_cirq,
)

__all__ = ["CirqRunner", "state_vector_to_cirq", "DTYPES"]

#: ``cudaDataType`` / ``custatevecComputeType`` pairs, keyed by precision name
DTYPES = {
    "single": (np.dtype(np.complex64), 4, 4),    # CUDA_C_32F, COMPUTE_32F
    "double": (np.dtype(np.complex128), 5, 16),  # CUDA_C_64F, COMPUTE_64F
}

_ROW = 1  # custatevec.MatrixLayout.ROW


class CirqRunner:
    """Owns a device state vector and replays a Cirq circuit onto it.

    ``compile()`` does all the host-side work (unitaries, qubit index maps, gate
    fusion) once; ``run()`` is then a pure sequence of bluesv calls, which is what
    the benchmark times.

    ``fusion_max_qubits`` caps the width of a fused gate (plan section 3.2 of
    ``docs/decisions/0002-cirq-gate-fusion.md``: k <= 4 holds 78-84 % of peak bandwidth, k=5
    halves it); ``0`` or ``None`` disables fusion entirely.

    ``ngpus`` (a power of two <= the visible devices, default 1) spreads the
    state vector over that many GPUs via :mod:`bluesv.multigpu`;
    ``1`` is exactly the historical single-GPU path.
    """

    def __init__(self, nqubits, precision="single", fusion_max_qubits="auto",
                 ngpus=1):
        try:
            self.dtype, self.cuda_type, self.compute_type = DTYPES[precision]
        except KeyError:
            raise ValueError(f"unknown precision {precision!r}") from None
        self.nqubits = int(nqubits)
        if fusion_max_qubits == "auto":
            fusion_max_qubits = _default_fusion_cap(self.nqubits,
                                                    int(ngpus or 1))
        self.fusion_max_qubits = int(fusion_max_qubits or 0)
        if int(ngpus or 1) > 1:
            # multi-GPU: compile() is shared as-is; the
            # engine replaces the single sv/handle and the run-time methods
            # below branch to it.  ngpus=1 never touches bluesv.multigpu.
            from bluesv.multigpu import MultiGpuEngine
            self._multi = MultiGpuEngine(self.nqubits, int(ngpus), self.dtype,
                                         self.cuda_type, self.compute_type)
            self.handle = None
            self.sv = None
        else:
            self._multi = None
            self.handle = gpu.create()
            self.sv = cp.empty(1 << self.nqubits, dtype=self.dtype)
        self.ops = []           # (matrix, targets, controls, control_values)
        self.measured = []      # SV index bits, in Cirq measurement-key order
        self._rng = np.random.default_rng(1234)

    # ------------------------------------------------------------- compile

    def compile(self, circuit):
        """Lower a Cirq circuit to a flat list of ``apply_matrix`` arguments.

        The list is the *fused* one unless ``fusion_max_qubits`` is falsy, in
        which case it is exactly one record per Cirq operation.
        """
        self.ops, self.measured = lower_circuit(
            circuit, self.nqubits, self.dtype, self.fusion_max_qubits)
        return self.ops

    # ----------------------------------------------------------------- run

    def apply_all(self, initial_state=None):
        """Initialize and apply every compiled operation in place.

        ``initial_state`` is a full state vector in bluesv qubit order (bit i
        = qubit i), host or device; ``None`` means |0...0>.
        """
        if self._multi is not None:
            return self._multi.apply_all(self.ops, initial_state)
        if initial_state is None:
            gpu.initialize_state_vector(self.handle, self.sv, self.cuda_type,
                                        self.nqubits, 0)  # StateVectorType.ZERO
        else:
            initial_state = cp.asarray(initial_state, dtype=self.dtype)
            if initial_state.shape != self.sv.shape:
                raise ValueError(
                    f"initial_state must have shape {self.sv.shape}, got"
                    f" {initial_state.shape}")
            self.sv[...] = initial_state
        for matrix, targets, controls, values in self.ops:
            gpu.apply_matrix(
                self.handle, self.sv, self.cuda_type, self.nqubits, matrix,
                self.cuda_type, _ROW, 0, targets, len(targets), controls,
                values, len(controls), self.compute_type)
        return self.sv

    def sample(self, nshots):
        """``nshots`` bit strings over the measured qubits, packed little-endian.

        Bit ``j`` of the returned int64 is the value of ``self.measured[j]``,
        i.e. the j-th qubit of the circuit's measurement gate.
        """
        if nshots <= 0 or not self.measured:
            return np.empty(0, dtype=np.int64)
        if self._multi is not None:
            return self._multi.sample(self.measured, self._rng.random(nshots))
        sampler, ws_size = gpu.sampler_create(
            self.handle, self.sv, self.cuda_type, self.nqubits, nshots)
        try:
            ws = cp.cuda.alloc(ws_size) if ws_size > 0 else None
            gpu.sampler_preprocess(self.handle, sampler,
                                   ws.ptr if ws is not None else 0, ws_size)
            randnums = self._rng.random(nshots)
            return gpu.sampler_sample(
                self.handle, sampler, None, self.measured,
                len(self.measured), randnums, nshots, 0)  # RANDNUM_ORDER
        finally:
            gpu.sampler_destroy(sampler)

    def bit_string_matrix(self, bit_strings):
        """``(nshots, nmeasured)`` array of ``'0'``/``'1'`` characters.

        Same shape and dtype as the Qiskit backend's
        ``np.array([list(s) for s in result.get_memory()])``, which is what
        ``Simon.postProcess`` -- the suite's only implicit correctness gate --
        consumes.
        """
        m = len(self.measured)
        if bit_strings.size == 0 or m == 0:
            return None
        bits = (bit_strings[:, None] >> np.arange(m)[None, :]) & 1
        return bits.astype("U1")

    def state_vector(self):
        """The state vector as a host NumPy array (bluesv qubit order)."""
        if self._multi is not None:
            return self._multi.state_vector()
        return cp.asnumpy(self.sv)

    def close(self):
        if self._multi is not None:
            self._multi.close()
            self._multi = None
            return
        gpu.destroy(self.handle)
        self.handle = None
        self.sv = None
