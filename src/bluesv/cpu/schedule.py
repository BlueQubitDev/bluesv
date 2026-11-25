"""Run scheduling for L2-blocked record application (PLAN_cpu_native_kernels.md,
milestone N2).

``schedule_runs`` splits a record sequence into *runs*: a ``("low", [...])``
run is a maximal batch of records whose targets and controls all lie below
``block_bits`` and is sent to ``_native.apply_run`` (every record applied to
one cache-resident chunk of the state vector before the next chunk); a
``("high", record)`` run is a single full pass over the state vector.
"""

from __future__ import annotations

import os

import numpy as np

__all__ = ["schedule_runs", "default_block_bits"]


def default_block_bits(dtype):
    """Chunk size (in index bits) for blocked application: 16 for complex64,
    15 for complex128 (both 512 KiB, under the 1.25 MiB L2/core of the large
    machine type).  ``BLUESV_CPU_BLOCK_BITS`` overrides, read at call time."""
    env = os.environ.get("BLUESV_CPU_BLOCK_BITS")
    if env:
        return int(env)
    return 16 if np.dtype(dtype) == np.complex64 else 15


def _qubits(record):
    _, targets, controls, _ = record
    return set(targets) | set(controls)


def schedule_runs(records, block_bits, is_low=None):
    """Group ``(matrix, targets, controls, control_values)`` records into
    ``("low", [records])`` / ``("high", record)`` runs by greedy hoisting.

    Invariant: applying the runs in order (each low run's records in list
    order) equals applying ``records`` sequentially.  A record is only ever
    moved in front of records whose qubit sets (targets | controls) are
    disjoint from its own, and gates on disjoint qubits commute; records keep
    their relative order otherwise.

    ``is_low[i]`` says whether record ``i`` may go into a low run; the default
    is "every target and control bit < block_bits".  The engine passes its own
    flags so records the native kernel cannot take (k > 4) count as high.
    """
    remaining = list(records)
    if is_low is None:
        is_low = [max(_qubits(r), default=0) < block_bits for r in remaining]
    remaining = list(zip(remaining, is_low))
    runs = []
    while remaining:
        low, skipped, blocked = [], [], set()
        for rec, flag in remaining:
            q = _qubits(rec)
            if flag and not (q & blocked):
                low.append(rec)
            else:
                skipped.append((rec, flag))
                blocked |= q
        if low:
            runs.append(("low", low))
        remaining = skipped
        # the first skipped record is necessarily high: a low record at the
        # front of the walk sees an empty ``blocked`` set and is collected
        if remaining:
            rec, flag = remaining.pop(0)
            assert not flag
            runs.append(("high", rec))
    return runs
