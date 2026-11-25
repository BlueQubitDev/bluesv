"""Run a Cirq circuit on :mod:`bluesv.cpu` -- the CPU twin of
:class:`bluesv.cirqsim.CirqRunner` (docs/decisions/0003-cpu-numba-avx.md, milestone CPU3).

Same division of labour as the GPU driver: :func:`bluesv.lower.lower_circuit`
does all the host-side work (unitaries, qubit index maps, gate fusion) once in
``compile()``; ``run()``-side methods are then a pure sequence of engine calls.
The lowering and fusion are literally shared with ``CirqRunner``, so the two
runners can only diverge in the engine they drive.  Sampling goes through
``ref.Sampler`` (cumsum + searchsorted -- one pass over the state vector, not
the bottleneck).

Nothing in this module's import chain touches cupy, so it works on a CPU-only
box; the built ``bluesv.cpu._native`` extension and an x86-64 CPU with
AVX-512 or AVX2+FMA are required (lazily, via :mod:`bluesv.cpu`; see
docs/decisions/0004-remove-numba-cpu-kernels.md and
docs/decisions/0005-cpu-avx2-second-build.md).
"""

from __future__ import annotations

import os

import numpy as np

from bluesv.cpu import CpuStateVec
from bluesv.lower import (  # noqa: F401  -- state_vector_to_cirq re-exported
    _cpu_fusion_cap,
    lower_circuit,
    state_vector_to_cirq,
)
from bluesv.ref.enums import (
    ComputeType,
    SamplerOutput,
    StateVectorType,
)

__all__ = ["CpuRunner", "state_vector_to_cirq", "DTYPES"]

#: state-vector dtype / ``custatevecComputeType`` pairs, keyed by precision
#: name -- the CPU engine takes the same compute-type contract as the GPU one
DTYPES = {
    "single": (np.dtype(np.complex64), ComputeType.COMPUTE_32F),
    "double": (np.dtype(np.complex128), ComputeType.COMPUTE_64F),
}


class CpuRunner:
    """Owns a host state vector and replays a Cirq circuit onto it.

    Mirrors :class:`bluesv.cirqsim.CirqRunner`'s interface
    (``compile`` / ``apply_all`` / ``sample`` / ``bit_string_matrix`` /
    ``state_vector`` / ``close``) minus ``ngpus``: this runner *is* the
    ``ngpus == 0`` answer.
    """

    def __init__(self, nqubits, precision="single", fusion_max_qubits="auto"):
        try:
            self.dtype, self.compute_type = DTYPES[precision]
        except KeyError:
            raise ValueError(f"unknown precision {precision!r}") from None
        self.nqubits = int(nqubits)
        # "auto": cap 3 or 4 by ISA and thread count, re-chosen at compile
        # (lower._cpu_fusion_cap)
        self._auto = fusion_max_qubits == "auto"
        self.fusion_max_qubits = (self._auto_cap() if self._auto
                                  else int(fusion_max_qubits or 0))
        self.engine = CpuStateVec()
        self.sv = np.empty(1 << self.nqubits, dtype=self.dtype)
        self.ops = []           # (matrix, targets, controls, control_values)
        self.measured = []      # SV index bits, in Cirq measurement-key order
        self._rng = np.random.default_rng(1234)

    # ------------------------------------------------------------- compile

    def compile(self, circuit):
        """Lower a Cirq circuit to a flat list of ``apply_matrix`` arguments.

        The list is the *fused* one unless ``fusion_max_qubits`` is falsy, in
        which case it is exactly one record per Cirq operation.
        """
        if self._auto:
            self.fusion_max_qubits = self._auto_cap()
        self.ops, self.measured = lower_circuit(
            circuit, self.nqubits, self.dtype, self.fusion_max_qubits,
            split_min_bit=self._split_min_bit())
        return self.ops

    @staticmethod
    def _auto_cap():
        from bluesv.cpu.engine import ISA, NATIVE
        return _cpu_fusion_cap(ISA, int(NATIVE.num_threads()))

    def _split_min_bit(self):
        """Lowest target a fused record may be split on
        (:func:`bluesv.lower.split_block_diagonal`): the engine's SIMD lane
        bits for this dtype.  ``BLUESV_CPU_SPLIT=0`` turns splitting off."""
        if os.environ.get("BLUESV_CPU_SPLIT", "1") == "0":
            return None
        from bluesv.cpu.engine import _NATIVE_LOW_BITS
        return _NATIVE_LOW_BITS[self.dtype]

    # ----------------------------------------------------------------- run

    def apply_all(self, initial_state=None):
        """Initialize and apply every compiled operation in place.

        ``initial_state`` is a full state vector in bluesv qubit order (bit i
        = qubit i); ``None`` means |0...0>.
        """
        if initial_state is None:
            self.engine.initialize_state_vector(
                self.sv, self.nqubits, StateVectorType.ZERO)
        else:
            initial_state = np.asarray(initial_state, dtype=self.dtype)
            if initial_state.shape != self.sv.shape:
                raise ValueError(
                    f"initial_state must have shape {self.sv.shape}, got"
                    f" {initial_state.shape}")
            self.sv[...] = initial_state
        self.engine.apply_records(
            self.sv, self.nqubits, self.ops, self.compute_type)
        return self.sv

    def sample(self, nshots):
        """``nshots`` bit strings over the measured qubits, packed little-endian.

        Bit ``j`` of the returned int64 is the value of ``self.measured[j]``,
        i.e. the j-th qubit of the circuit's measurement gate.
        """
        if nshots <= 0 or not self.measured:
            return np.empty(0, dtype=np.int64)
        randnums = self._rng.random(nshots)
        return self.engine.sample(self.sv, self.nqubits, self.measured,
                                  randnums, SamplerOutput.RANDNUM_ORDER)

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
        """The state vector as a host NumPy array (bluesv qubit order).

        This is the live buffer, not a copy -- a later ``apply_all`` mutates
        it in place.
        """
        return self.sv

    def close(self):
        self.sv = None
