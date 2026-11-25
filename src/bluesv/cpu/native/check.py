"""Standalone correctness check of bluesv.cpu._native.apply_matrix and
apply_run against bluesv.ref.apply_matrix (no pytest).  Run from the repo root:

    python src/bluesv/cpu/native/check.py
    BLUESV_CPU_ISA=avx2 python src/bluesv/cpu/native/check.py   # the other instance

It checks whichever instance the import chose (printed first).
"""
import itertools
import sys

import os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from bluesv import ref
from bluesv.cpu import _native

if _native.ISA is None:
    sys.exit("bluesv.cpu._native: this CPU supports neither instance (no AVX-512, no AVX2+FMA)")
print(f"instance: {_native.ISA} (has_avx512={_native.has_avx512()} has_avx2={_native.has_avx2()}), "
      f"LOW_BITS c64/c128={_native.LOW_BITS_C64}/{_native.LOW_BITS_C128}, HB_MAX={_native.HB_MAX}")

TOL = {np.complex64: 1e-5, np.complex128: 1e-12}


def random_unitary(dim, rng):
    q, r = np.linalg.qr(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def target_sets(n, k, rng):
    """One all-high, one all-low (k <= 3), and a few mixed target tuples, unsorted."""
    out = [tuple(rng.permutation(np.arange(3, n))[:k])]
    if k <= 3:
        out.append(tuple(rng.permutation(3)[:k]))
    if k >= 2:
        for nl in range(1, min(k, 3) + 1):
            if k - nl > n - 3:
                continue
            low = rng.permutation(3)[:nl]
            high = rng.permutation(np.arange(3, n))[:k - nl]
            out.append(tuple(int(x) for x in rng.permutation(np.concatenate([low, high]))))
    return [tuple(int(t) for t in ts) for ts in out]


def control_sets(n, targets, rng):
    free = [b for b in range(n) if b not in targets]
    lows = [b for b in free if b < 3]
    highs = [b for b in free if b >= 3]
    out = [()]
    if lows:
        out.append((lows[0],))
    if highs:
        out.append((highs[0],))
    if lows and highs:
        out.append((lows[0], highs[-1]))
    if len(highs) >= 2:
        out.append((highs[0], highs[1]))
    return out


def main():
    rng = np.random.default_rng(1234)
    n_cases = 0
    worst = {np.complex64: 0.0, np.complex128: 0.0}
    for dtype, n, k in itertools.product((np.complex64, np.complex128), (8, 9, 10), (1, 2, 3, 4)):
        dim = 1 << k
        for targets in target_sets(n, k, rng):
            for controls in control_sets(n, targets, rng):
                cvals = tuple(int(v) for v in rng.integers(0, 2, size=len(controls)))
                m = random_unitary(dim, rng).astype(dtype)
                sv0 = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
                sv0 = (sv0 / np.linalg.norm(sv0)).astype(dtype)
                want = ref.apply_matrix(sv0.copy(), n, m, targets=list(targets),
                                        controls=list(controls), control_bit_values=list(cvals))
                got = sv0.copy()
                _native.apply_matrix(got, n, m, list(targets), list(controls), list(cvals))
                err = float(np.max(np.abs(got - want)))
                worst[dtype] = max(worst[dtype], err)
                n_cases += 1
                if err > TOL[dtype]:
                    print(f"FAIL dtype={dtype.__name__} n={n} targets={targets} "
                          f"controls={controls} values={cvals} max|d|={err:.3e}")
                    return 1
    print(f"OK: {n_cases} cases; worst max|d| complex64={worst[np.complex64]:.2e} "
          f"complex128={worst[np.complex128]:.2e}")
    # error paths
    sv = np.zeros(1 << 8, np.complex64)
    for bad in (dict(targets=[], ),
                dict(targets=[0, 1, 2, 3, 4]),
                dict(targets=[3, 3]),
                dict(targets=[3], controls=[3]),
                dict(targets=[3], controls=[4], control_values=[2]),
                dict(targets=[8])):
        kw = dict(targets=[3], controls=[], control_values=[]); kw.update(bad)
        kw.setdefault("control_values", [0] * len(kw["controls"]))
        dim = 1 << max(1, len(kw["targets"]))
        try:
            _native.apply_matrix(sv, 8, np.eye(dim, dtype=np.complex64), kw["targets"],
                                 kw["controls"], kw["control_values"])
        except ValueError:
            pass
        else:
            print("FAIL: expected ValueError for", bad); return 1
    try:
        _native.apply_matrix(sv, 8, np.eye(2, dtype=np.complex128), [3], [], [])
    except TypeError:
        pass
    else:
        print("FAIL: dtype mismatch did not raise"); return 1
    print("OK: error paths")
    return check_run(rng)


LB = {np.complex64: _native.LOW_BITS_C64, np.complex128: _native.LOW_BITS_C128}   # of the chosen instance


def random_record(block_bits, rng, dtype):
    """(matrix, targets, controls, control_values) with every bit < block_bits."""
    k = int(rng.integers(1, min(4, block_bits) + 1))
    nc = int(rng.integers(0, min(2, block_bits - k) + 1))
    bits = [int(b) for b in rng.permutation(block_bits)[:k + nc]]
    cvals = [int(v) for v in rng.integers(0, 2, size=nc)]
    return random_unitary(1 << k, rng).astype(dtype), bits[:k], bits[k:], cvals


def check_run(rng):
    """apply_run(sv, n, B, records) == the records applied one at a time by ref."""
    n_cases = 0
    worst = {np.complex64: 0.0, np.complex128: 0.0}
    for dtype, n in itertools.product((np.complex64, np.complex128), (8, 10)):
        for block_bits in (LB[dtype], 5, n):
            for _ in range(12):
                records = [random_record(block_bits, rng, dtype)
                           for _ in range(int(rng.integers(1, 9)))]
                sv0 = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
                sv0 = (sv0 / np.linalg.norm(sv0)).astype(dtype)
                want = sv0.copy()
                for m, t, c, v in records:
                    want = ref.apply_matrix(want, n, m, targets=t, controls=c, control_bit_values=v)
                got = sv0.copy()
                _native.apply_run(got, n, block_bits, records)
                err = float(np.max(np.abs(got - want)))
                worst[dtype] = max(worst[dtype], err)
                n_cases += 1
                if err > TOL[dtype]:
                    print(f"FAIL apply_run dtype={dtype.__name__} n={n} block_bits={block_bits} "
                          f"records={[(t, c, v) for _, t, c, v in records]} max|d|={err:.3e}")
                    return 1
    print(f"OK: apply_run {n_cases} cases; worst max|d| complex64={worst[np.complex64]:.2e} "
          f"complex128={worst[np.complex128]:.2e}")
    # empty list is a no-op; error paths
    sv = np.zeros(1 << 8, np.complex64); sv[0] = 1
    _native.apply_run(sv, 8, 5, [])
    assert sv[0] == 1
    eye = lambda k, dt=np.complex64: np.eye(1 << k, dtype=dt)
    for exc, block_bits, records in (
            (ValueError, 5, [(eye(1), [5], [], [])]),               # target >= block_bits
            (ValueError, 5, [(eye(1), [0], [5], [0])]),             # control >= block_bits
            (ValueError, 5, [(eye(1), [0], [], []), (eye(2), [1, 6], [], [])]),  # 2nd record bad
            (ValueError, LB[np.complex64] - 1, [(eye(1), [0], [], [])]),  # block_bits < LB (c64)
            (ValueError, 9, [(eye(1), [0], [], [])]),               # block_bits > n
            (ValueError, 5, [(eye(1), [0], [0], [0])]),             # control == target
            (ValueError, 5, [(eye(1), [0], [])]),                   # not a 4-tuple
            (TypeError, 5, [(eye(1, np.complex128), [0], [], [])]),  # matrix dtype != sv dtype
            (TypeError, 5, [7]),                                    # record not a sequence
    ):
        try:
            _native.apply_run(sv, 8, block_bits, records)
        except exc:
            pass
        else:
            print(f"FAIL: apply_run expected {exc.__name__} for block_bits={block_bits} {records}")
            return 1
    _native.apply_run(sv, 8, 5, [[eye(1), [0], [], []]])   # a list record is accepted too
    sv128 = np.zeros(1 << 8, np.complex128)
    _native.apply_run(sv128, 8, LB[np.complex128], [(eye(1, np.complex128), [0], [], [])])  # block_bits = LB legal
    try:
        _native.apply_run(sv128, 8, LB[np.complex128] - 1, [(eye(1, np.complex128), [0], [], [])])
    except ValueError:
        pass
    else:
        print("FAIL: apply_run block_bits=LB-1 did not raise for complex128"); return 1
    print("OK: apply_run error paths")
    return 0


if __name__ == "__main__":
    sys.exit(main())
