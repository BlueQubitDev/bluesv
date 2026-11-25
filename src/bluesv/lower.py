"""Lower a Cirq circuit to bluesv ``apply_matrix`` records -- host-only.

This is the body of :meth:`bluesv.cirqsim.CirqRunner.compile`, extracted
move-only (docs/decisions/0003-cpu-numba-avx.md section 2) so that :class:`bluesv.cpusim.
CpuRunner` can share it without importing cupy.  The record list
``(matrix, targets, controls, control_values)`` is the circuit IR, and gate
fusion (:mod:`bluesv.fusion`) rewrites it here, before any engine sees it.

Two conventions have to line up, and getting either wrong is invisible until a
benchmark's post-processing fails (see :mod:`bluesv.cirqsim` for the long
form):

* **Qubit order.**  Cirq ``LineQubit(i)`` maps to state-vector index bit ``i``
  (bit 0 = LSB) -- not Cirq's own big-endian layout; see
  :func:`state_vector_to_cirq`.
* **Matrix index order.**  ``cirq.unitary(op)`` puts the *first* qubit of
  ``op.qubits`` in the most significant matrix index bit; bluesv's
  ``targets[0]`` is the *least* significant.  Hence ``targets`` is
  ``op.qubits`` reversed.
"""

from __future__ import annotations

import os

import numpy as np

from bluesv.fusion import fuse

__all__ = ["lower_circuit", "split_block_diagonal", "state_vector_to_cirq"]


def state_vector_to_cirq(sv, nqubits):
    """Reorder a bluesv state vector into Cirq's big-endian qubit layout."""
    return np.asarray(sv).reshape((2,) * nqubits).transpose(
        tuple(range(nqubits - 1, -1, -1))).reshape(-1)


def _control_values(op):
    """The required control-bit values of a Cirq controlled op, or ``None``.

    ``None`` means "not expressible as plain per-qubit control values" (e.g. a
    ``SumOfProducts``), in which case the caller falls back to applying the
    dense unitary of the whole operation.
    """
    try:
        prod = tuple(op.control_values)  # ProductOfSums: allowed values per qubit
    except TypeError:
        return None
    values = []
    for allowed in prod:
        if len(allowed) != 1:
            return None
        values.append(int(allowed[0]))
    return values


def _default_fusion_cap(nqubits, ngpus):
    """The ``fusion_max_qubits`` used when the caller does not choose one.

    ``BLUESV_FUSION_MAX`` overrides for experiments.  Single-GPU keeps the
    historical 4 (plan section 3.2: k <= 4 holds 78-84 % of peak bandwidth,
    k=5 halves it); the multi-GPU default is set by the M5d sweep
    and only ever diverges behind ``ngpus > 1``.
    """
    env = os.environ.get("BLUESV_FUSION_MAX")
    if env is not None:
        return int(env)
    return 4


def _cpu_fusion_cap(isa, threads):
    """The ``fusion_max_qubits`` of ``CpuRunner(fusion_max_qubits="auto")``.

    ``BLUESV_FUSION_MAX`` pins it, as for :func:`_default_fusion_cap`.
    Otherwise cap 3 below ``T_switch`` threads (8 with the AVX2 kernels, 4
    with AVX-512) and 4 at or above: at few threads the arithmetic dominates
    and cap 3 with its split records (:func:`split_block_diagonal`) wins, at
    many the memory passes do and the fewer records of cap 4 win.  On AMD
    Zen 3/4 this matches a per-host cost model at every measured point; on
    Intel AVX-512 at T <= 4 the best cap depends on the circuit, and the rule
    gives up to 10% there.
    """
    env = os.environ.get("BLUESV_FUSION_MAX")
    if env is not None:
        return int(env)
    return 3 if threads < (8 if isa == "avx2" else 4) else 4


def _is_block_diag(mm, j):
    """Whether the square matrix ``mm`` has no nonzero entry between index
    bit ``j`` = 0 and = 1 (exact zeros), i.e. is block diagonal in it."""
    bit = (np.arange(len(mm)) >> j) & 1
    return not mm[bit[:, None] != bit[None, :]].any()


def split_block_diagonal(ops, min_bit):
    """Split each record that is block diagonal in one of its targets into
    two records controlled on that target.

    A fused block whose qubit ``q`` only ever sees diagonal gates at one end
    (most cap-3 records of the H/RZ/CNOT brickwork) has a matrix
    ``|0><0|_q (x) A + |1><1|_q (x) B``: half its entries are exact zeros, yet
    a dense kernel spends an FMA on each.  ``A`` controlled on ``q = 0`` and
    ``B`` on ``q = 1`` each touch half the amplitudes with a ``k - 1`` target
    matrix, so the pair does half the multiply-adds in the same memory
    traffic (each reads only its half).  When ``A == B``, ``q`` is dropped
    and one uncontrolled record remains.

    Only targets ``>= min_bit`` are split: a control below it (inside the
    engine's SIMD lanes) is a store mask over full-width arithmetic, which
    saves nothing.  Only exact zeros count, so the result is the same
    product bit for bit up to FMA ordering.  Applied repeatedly, so a record
    block diagonal in several targets splits in each.
    """
    return [r for rec in ops for r in _split_record(*rec, min_bit)]


def _split_record(m, t, c, v, min_bit):
    """:func:`split_block_diagonal` of one record: a list of records."""
    k = len(t)
    if k >= 2:
        mm = np.asarray(m).reshape(1 << k, 1 << k)
        for j in range(k):
            if t[j] < min_bit or not _is_block_diag(mm, j):
                continue
            lo = ((np.arange(1 << k) >> j) & 1) == 0
            a = np.ascontiguousarray(mm[np.ix_(lo, lo)]).reshape(-1)
            b = np.ascontiguousarray(mm[np.ix_(~lo, ~lo)]).reshape(-1)
            rest = list(t[:j]) + list(t[j + 1:])
            if np.array_equal(a, b):
                return _split_record(a, rest, c, v, min_bit)
            # A first, then B (they commute)
            return (_split_record(a, rest, list(c) + [t[j]], list(v) + [0], min_bit)
                    + _split_record(b, rest, list(c) + [t[j]], list(v) + [1], min_bit))
    return [(m, t, c, v)]


def lower_circuit(circuit, nqubits, dtype, fusion_max_qubits=0, split_min_bit=None,
                  peephole=None):
    """Lower a Cirq circuit to a flat list of ``apply_matrix`` arguments.

    Returns ``(ops, measured)``: the record list -- the *fused* one unless
    ``fusion_max_qubits`` is falsy, in which case it is exactly one record per
    Cirq operation -- and the measured SV index bits in Cirq
    measurement-key order.

    ``split_min_bit``, when not ``None`` and fusion is on, runs
    :func:`split_block_diagonal` on the fused list (the CPU runner passes its
    SIMD lane bit count).

    ``peephole`` is passed to :func:`bluesv.fusion.fuse`, which (when fusion
    is on) first composes runs of ops on the same ``<= min(2, cap)`` qubits
    as far as they compose to a diagonal matrix, so a CNOT.Rz.CNOT reaches
    the planner as one diagonal record.  ``None``
    (the default) reads ``BLUESV_PEEPHOLE`` (on unless set to 0).
    """
    import cirq

    qubits = sorted(circuit.all_qubits())
    if all(isinstance(q, cirq.LineQubit) for q in qubits):
        # the benchmark frontend builds `cirq.LineQubit.range(nqubits)`, so
        # the line index *is* the qubit number even if some qubit is idle
        qmap = {q: int(q.x) for q in qubits}
    else:
        qmap = {q: i for i, q in enumerate(qubits)}
    if qmap and max(qmap.values()) >= nqubits:
        raise ValueError("circuit has more qubits than the runner")
    ops = []
    measured = []

    for op in circuit.all_operations():
        if isinstance(op.gate, cirq.MeasurementGate):
            measured = [qmap[q] for q in op.qubits]
            continue

        controls, values, sub = (), (), op
        if isinstance(op, cirq.ControlledOperation):
            vals = _control_values(op)
            if vals is not None:
                controls, values, sub = op.controls, vals, op.sub_operation

        u = np.ascontiguousarray(cirq.unitary(sub), dtype=dtype)
        # cirq.unitary puts sub.qubits[0] in the most significant matrix
        # index bit; bluesv puts targets[0] in the least significant one.
        targets = [qmap[q] for q in reversed(sub.qubits)]
        ops.append((u.reshape(-1), targets,
                    [qmap[q] for q in controls], list(values)))

    # greedy gate fusion (docs/decisions/0002-cirq-gate-fusion.md): list of records in,
    # shorter list of the same records' shape out.  `dtype` is passed
    # explicitly so an emitted fused matrix can never differ from the
    # precision `apply_all` declares to `check_compute_type`.
    ops = fuse(ops, nqubits, int(fusion_max_qubits or 0), dtype=dtype,
               peephole=peephole)
    if split_min_bit is not None and fusion_max_qubits:
        ops = split_block_diagonal(ops, split_min_bit)
    return ops, measured
