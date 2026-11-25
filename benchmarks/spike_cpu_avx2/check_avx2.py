"""Correctness check of the AVX2+FMA port (_native_avx2) against bluesv.ref and
against the AVX-512 build (_native), both loaded by path from this directory.
Run from the bluesv repo root:  python $S/check_avx2.py
"""
import importlib.util, itertools, os, sys, sysconfig
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.getcwd()
sys.path.insert(0, REPO)
from bluesv import ref

EXT = sysconfig.get_config_var("EXT_SUFFIX")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + EXT))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


A2 = load("_native_avx2")
A5 = load("_native")
print("avx2 module:", A2.__doc__, "| has_avx2 =", A2.has_avx2(), "has_avx512 =", A2.has_avx512(),
      "| LOW_BITS c64/c128 =", A2.LOW_BITS_C64, A2.LOW_BITS_C128)
TOL = {np.complex64: 1e-5, np.complex128: 1e-12}
LB2 = {np.complex64: A2.LOW_BITS_C64, np.complex128: A2.LOW_BITS_C128}
LB5 = {np.complex64: 3, np.complex128: 2}


def random_unitary(dim, rng):
    q, r = np.linalg.qr(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def random_sv(n, rng, dtype):
    v = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    return (v / np.linalg.norm(v)).astype(dtype)


def target_sets(n, k, rng):
    """Every low/high split matters: all 1-target positions; for k >= 2 a fixed
    set of low-heavy, mixed, high and unsorted tuples plus random ones."""
    if k == 1:
        return [(t,) for t in range(n)]
    fixed = {
        2: [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1), (0, 3), (3, 0), (1, 3), (2, 3),
            (3, 2), (1, 4), (0, n - 1), (n - 1, 0), (n - 2, n - 1), (n - 1, n - 2), (4, 6)],
        3: [(0, 1, 2), (2, 0, 1), (1, 2, 0), (0, 1, 3), (3, 1, 0), (0, 2, 3), (1, 2, 3),
            (0, 1, n - 1), (1, 0, 5), (2, 3, 4), (0, 3, n - 1), (3, 4, 5), (n - 3, n - 2, n - 1),
            (n - 1, 2, 4), (0, 2, 4)],
        4: [(0, 1, 2, 3), (3, 1, 0, 2), (2, 3, 0, 1), (0, 1, 2, 4), (0, 1, 3, 4), (0, 2, 3, 4),
            (1, 2, 3, 4), (0, 1, 5, 9), (0, 2, 4, 6), (1, 3, n - 1, n - 2), (4, 5, 6, 7),
            (0, n - 1, 5, 1), (n - 4, n - 3, n - 2, n - 1), (2, n - 1, 3, 4), (3, 4, 5, 6)],
    }[k]
    out = [t for t in fixed if len(set(t)) == k and max(t) < n]
    for _ in range(6):
        out.append(tuple(int(x) for x in rng.permutation(n)[:k]))
    return out


def control_sets(n, targets, rng):
    free = [b for b in range(n) if b not in targets]
    lows = [b for b in free if b < 3]
    highs = [b for b in free if b >= 3]
    out = [((), ())]
    for c in lows:                                    # every free low control, both values
        out.append(((c,), (0,))); out.append(((c,), (1,)))
    if highs:
        out.append(((highs[0],), (1,))); out.append(((highs[-1],), (0,)))
    if lows and highs:
        out.append(((lows[0], highs[-1]), (1, 1))); out.append(((highs[0], lows[-1]), (0, 1)))
    if len(lows) >= 2:
        out.append((tuple(lows[:2]), (1, 0)))
    if len(highs) >= 2:
        out.append(((highs[0], highs[1]), tuple(int(v) for v in rng.integers(0, 2, 2))))
    return out


def check_apply_matrix(rng):
    n_cases = 0
    worst_ref = {np.complex64: 0.0, np.complex128: 0.0}
    worst_a5 = {np.complex64: 0.0, np.complex128: 0.0}
    for dtype, n, k in itertools.product((np.complex64, np.complex128), (3, 4, 5, 10, 12, 14), (1, 2, 3, 4)):
        if k > n:
            continue
        dim = 1 << k
        for targets in target_sets(n, k, rng):
            for controls, cvals in control_sets(n, targets, rng):
                m = random_unitary(dim, rng).astype(dtype)
                sv0 = random_sv(n, rng, dtype)
                want = ref.apply_matrix(sv0.copy(), n, m, targets=list(targets),
                                        controls=list(controls), control_bit_values=list(cvals))
                got2 = sv0.copy()
                A2.apply_matrix(got2, n, m, list(targets), list(controls), list(cvals))
                got5 = sv0.copy()
                A5.apply_matrix(got5, n, m, list(targets), list(controls), list(cvals))
                e_ref = float(np.max(np.abs(got2 - want)))
                e_a5 = float(np.max(np.abs(got2 - got5)))
                worst_ref[dtype] = max(worst_ref[dtype], e_ref)
                worst_a5[dtype] = max(worst_a5[dtype], e_a5)
                n_cases += 1
                if e_ref > TOL[dtype] or e_a5 > TOL[dtype]:
                    print(f"FAIL apply_matrix dtype={dtype.__name__} n={n} targets={targets} "
                          f"controls={controls} values={cvals} max|d| vs ref={e_ref:.3e} vs avx512={e_a5:.3e}")
                    return 1
    print(f"OK: apply_matrix {n_cases} cases; worst max|d| vs ref: c64={worst_ref[np.complex64]:.2e} "
          f"c128={worst_ref[np.complex128]:.2e}; vs avx512: c64={worst_a5[np.complex64]:.2e} "
          f"c128={worst_a5[np.complex128]:.2e}")
    return 0


def check_threaded(rng):
    """Exercise the pool (nblocks >= 4096 needs n - LB - n_ins >= 12) on both
    builds with the same thread count, vs the AVX-512 build."""
    worst = 0.0; n_cases = 0
    for mod in (A2, A5):
        mod.set_num_threads(6)
    for dtype, n in ((np.complex64, 17), (np.complex128, 16)):
        for k, targets, controls, cvals in [(1, [0], [], []), (1, [n - 1], [], []), (2, [1, 0], [], []),
                                            (2, [0, n - 1], [2], [1]), (3, [0, 1, 2], [5], [0]),
                                            (4, [0, 1, 2, 3], [], []), (4, [3, 9, 1, n - 1], [0, 12], [1, 0]),
                                            (4, [4, 8, 12, n - 2], [n - 1], [1])]:
            m = random_unitary(1 << k, rng).astype(dtype)
            sv0 = random_sv(n, rng, dtype)
            got2 = sv0.copy(); A2.apply_matrix(got2, n, m, targets, controls, cvals)
            got5 = sv0.copy(); A5.apply_matrix(got5, n, m, targets, controls, cvals)
            err = float(np.max(np.abs(got2 - got5))); worst = max(worst, err); n_cases += 1
            if err > TOL[dtype]:
                print(f"FAIL threaded dtype={dtype.__name__} n={n} targets={targets} controls={controls} max|d|={err:.3e}")
                return 1
    print(f"OK: threaded (6 threads, n=16/17) {n_cases} cases vs avx512; worst max|d|={worst:.2e}")
    return 0


def random_record(block_bits, rng, dtype):
    k = int(rng.integers(1, min(4, block_bits) + 1))
    nc = int(rng.integers(0, min(2, block_bits - k) + 1))
    bits = [int(b) for b in rng.permutation(block_bits)[:k + nc]]
    cvals = [int(v) for v in rng.integers(0, 2, size=nc)]
    return random_unitary(1 << k, rng).astype(dtype), bits[:k], bits[k:], cvals


def check_run(rng):
    n_cases = 0
    worst = {np.complex64: 0.0, np.complex128: 0.0}
    for dtype, n in itertools.product((np.complex64, np.complex128), (8, 10, 13)):
        for block_bits in sorted({LB2[dtype], LB5[dtype], 3, 5, 8, n}):
            for _ in range(12):
                records = [random_record(block_bits, rng, dtype) for _ in range(int(rng.integers(1, 9)))]
                sv0 = random_sv(n, rng, dtype)
                want = sv0.copy()
                for m, t, c, v in records:
                    want = ref.apply_matrix(want, n, m, targets=t, controls=c, control_bit_values=v)
                got = sv0.copy()
                A2.apply_run(got, n, block_bits, records)
                err = float(np.max(np.abs(got - want)))
                worst[dtype] = max(worst[dtype], err); n_cases += 1
                if err > TOL[dtype]:
                    print(f"FAIL apply_run dtype={dtype.__name__} n={n} block_bits={block_bits} "
                          f"records={[(t, c, v) for _, t, c, v in records]} max|d|={err:.3e}")
                    return 1
    print(f"OK: apply_run {n_cases} cases vs ref (block_bits down to the AVX2 LB); worst max|d| "
          f"c64={worst[np.complex64]:.2e} c128={worst[np.complex128]:.2e}")
    return 0


def check_errors():
    sv = np.zeros(1 << 8, np.complex64)
    for bad in (dict(targets=[]), dict(targets=[0, 1, 2, 3, 4]), dict(targets=[3, 3]),
                dict(targets=[3], controls=[3]), dict(targets=[3], controls=[4], control_values=[2]),
                dict(targets=[8])):
        kw = dict(targets=[3], controls=[], control_values=[]); kw.update(bad)
        kw.setdefault("control_values", [0] * len(kw["controls"]))
        dim = 1 << max(1, len(kw["targets"]))
        try:
            A2.apply_matrix(sv, 8, np.eye(dim, dtype=np.complex64), kw["targets"], kw["controls"], kw["control_values"])
        except ValueError:
            pass
        else:
            print("FAIL: expected ValueError for", bad); return 1
    try:
        A2.apply_matrix(sv, 8, np.eye(2, dtype=np.complex128), [3], [], [])
    except TypeError:
        pass
    else:
        print("FAIL: dtype mismatch did not raise"); return 1
    eye = lambda k, dt=np.complex64: np.eye(1 << k, dtype=dt)
    sv[0] = 1
    A2.apply_run(sv, 8, 5, [])
    assert sv[0] == 1
    for exc, block_bits, records in (
            (ValueError, 5, [(eye(1), [5], [], [])]), (ValueError, 5, [(eye(1), [0], [5], [0])]),
            (ValueError, 1, [(eye(1), [0], [], [])]),           # block_bits < LB (c64: LB = 2 in AVX2)
            (ValueError, 9, [(eye(1), [0], [], [])]), (ValueError, 5, [(eye(1), [0], [0], [0])]),
            (ValueError, 5, [(eye(1), [0], [])]), (TypeError, 5, [(eye(1, np.complex128), [0], [], [])]),
            (TypeError, 5, [7])):
        try:
            A2.apply_run(sv, 8, block_bits, records)
        except exc:
            pass
        else:
            print(f"FAIL: apply_run expected {exc.__name__} for block_bits={block_bits}"); return 1
    A2.apply_run(sv, 8, 2, [(eye(2), [0, 1], [], [])])        # block_bits = 2 legal for c64 in AVX2
    sv128 = np.zeros(1 << 8, np.complex128); sv128[0] = 1
    A2.apply_run(sv128, 8, 1, [(eye(1, np.complex128), [0], [], [])])   # block_bits = 1 legal for c128
    try:
        A2.apply_run(sv128, 8, 0, [(eye(1, np.complex128), [0], [], [])])
    except ValueError:
        pass
    else:
        print("FAIL: apply_run block_bits=0 did not raise for complex128"); return 1
    print("OK: error paths (LB-dependent ones adjusted to the AVX2 LB = 2 / 1)")
    return 0


if __name__ == "__main__":
    rng = np.random.default_rng(1234)
    rc = check_apply_matrix(rng) or check_threaded(rng) or check_run(rng) or check_errors()
    print("ALL OK" if rc == 0 else "FAILED")
    sys.exit(rc)
