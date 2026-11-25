"""Composing several lowered ops into one dense k-qubit unitary.

Everything here works in **the bluesv convention** the lowered records already
use (plan ``docs/decisions/0002-cirq-gate-fusion.md`` section 3.5): for a record
``(matrix, targets, ...)``, ``targets[0]`` is the *least* significant bit of the
matrix index, i.e. the matrix sub-index is ``sum_j bit_{targets[j]}(i) << j``
(``README.md``, "Matrix sub-index").

Composition is therefore done with ``np.tensordot`` + ``transpose`` on a
``(2,)*2k`` tensor and **never** with ``np.kron`` on matrices in Cirq qubit
order: ``kron`` would re-raise the endianness trap ``src/bluesv/cirqsim.py``'s module
docstring warns about, while the tensor form is the same contraction shape
``src/bluesv/ref`` uses for its NumPy model.

All arithmetic is complex128 regardless of run precision, so a long single-qubit
run does not accumulate C64 rounding before it ever reaches the GPU; the cast to
the run dtype happens once, at emit (see :mod:`bluesv.fusion.cluster`).
"""

from __future__ import annotations

import numpy as np

__all__ = ["ACC", "compose_cluster", "dense_from_controlled"]

#: fusion always composes in double precision (plan section 3.5)
ACC = np.dtype(np.complex128)


def _lsb_axes(m):
    """Axis permutation between plain ``reshape`` order and LSB-first order.

    ``M.reshape((2,)*2m)`` puts bit ``m-1`` of the row index on axis 0 (numpy is
    row-major, so axis 0 is the *most* significant bit).  We want axis ``j`` to
    be bit ``j`` -- the qubit ``targets[j]`` -- for the output index, and axis
    ``m + j`` the same bit of the input index.  Reversing each half does it, and
    the permutation is its own inverse.
    """
    return list(range(m - 1, -1, -1)) + list(range(2 * m - 1, m - 1, -1))


def _to_tensor(matrix, m):
    """``2^m x 2^m`` bluesv-convention matrix -> ``(2,)*2m`` LSB-first tensor.

    Axis ``j`` is bit ``j`` (qubit ``targets[j]``) of the output index, axis
    ``m + j`` the same bit of the input index.
    """
    dim = 1 << m
    a = np.asarray(matrix, dtype=ACC).reshape(dim, dim)
    return a.reshape((2,) * (2 * m)).transpose(_lsb_axes(m))


def _from_tensor(tensor, k):
    """Inverse of :func:`_to_tensor`: LSB-first tensor -> ``2^k x 2^k`` matrix."""
    dim = 1 << k
    return np.ascontiguousarray(
        tensor.transpose(_lsb_axes(k)).reshape(dim, dim))


def compose_cluster(members, qubits):
    """The dense unitary of a cluster, over the sorted qubit list ``qubits``.

    ``members`` is ``[(matrix, member_qubits), ...]`` **in application order**;
    each ``matrix`` is a ``2^m x 2^m`` (or flat ``4^m``) unitary in the bluesv
    convention over ``member_qubits`` (``member_qubits[0]`` = LSB), and every
    member qubit must appear in ``qubits``.

    Returns a C-contiguous ``(2^k, 2^k)`` complex128 array in the same
    convention, with ``qubits[0]`` as the least significant matrix index bit.

    Cost is one ``2^2m`` contraction into the ``2^2k`` cluster tensor per member,
    which is what keeps the whole pass O(ops * 2^2k) (plan sections 3.1, 3.5).
    """
    k = len(qubits)
    pos = {q: j for j, q in enumerate(qubits)}
    # the identity tensor is invariant under _lsb_axes, so a plain reshape is
    # already in LSB-first form
    tensor = np.eye(1 << k, dtype=ACC).reshape((2,) * (2 * k))

    for matrix, member_qubits in members:
        m = len(member_qubits)
        p = [pos[q] for q in member_qubits]
        gate = _to_tensor(matrix, m)
        # apply *after* what is already in the cluster: contract the gate's
        # input axes with the cluster's output axes for the gate's qubits
        out = np.tensordot(gate, tensor,
                           axes=(list(range(m, 2 * m)), p))
        # tensordot leaves the gate's output axes first (in member_qubits
        # order), then the cluster's untouched output axes (ascending), then the
        # cluster's input axes (ascending) -- undo that into canonical order.
        touched = set(p)
        rest = [j for j in range(k) if j not in touched]
        src = [0] * (2 * k)
        for j, axis in enumerate(p):
            src[axis] = j
        for j, axis in enumerate(rest):
            src[axis] = m + j
        for j in range(k):
            src[k + j] = k + j
        tensor = np.transpose(out, src)

    return _from_tensor(tensor, k)


def dense_from_controlled(matrix, targets, controls, values):
    """Expand a peeled-control record into a dense unitary (plan section 3.6).

    A controlled op joins clustering as a dense unitary over
    ``targets + controls``; this undoes ``cirqsim``'s control peeling.  Returns
    ``(u, qubits)`` with ``qubits = list(targets) + list(controls)`` and ``u`` a
    ``2^(m+c) x 2^(m+c)`` complex128 matrix in the bluesv convention: ``matrix``
    acts on the target block of every index whose control bits equal ``values``,
    identity elsewhere.

    An empty ``values`` means all-ones, as in cuStateVec's
    ``control_bit_values`` contract.
    """
    m, c = len(targets), len(controls)
    dim_t = 1 << m
    sub = np.asarray(matrix, dtype=ACC).reshape(dim_t, dim_t)
    if c == 0:
        return sub, list(targets)

    vals = list(values) if values else [1] * c
    if len(vals) != c:
        raise ValueError("controls and control values must have the same length")
    dim = 1 << (m + c)
    u = np.zeros((dim, dim), dtype=ACC)
    # in `qubits` order the controls sit above the m target bits, so the active
    # block (all control bits at their required value) is the contiguous index
    # range [base, base + 2^m)
    base = sum(int(v) << (m + j) for j, v in enumerate(vals))
    idx = np.arange(dim)
    inactive = idx[(idx & (((1 << c) - 1) << m)) != base]
    u[inactive, inactive] = 1.0
    u[base:base + dim_t, base:base + dim_t] = sub
    return u, list(targets) + list(controls)
