"""Differential tests for the native ``apply_matrix`` extension
(``bluesv.cpu._native``, PLAN_cpu_native_kernels.md milestone N1) behind
:class:`bluesv.cpu.CpuStateVec`, with :mod:`bluesv.ref` as the oracle.

The whole module skips unless the extension is built and usable on this CPU.
The general differential suite (``conftest.BACKENDS`` -> ``cpu``) and
``test_cpusim.py`` exercise the same dispatch; this file pins the cases the
kernels specialize on: every k in 1..4, targets below / above bit 3, unsorted
target order, controls on both sides of bit 3, and the shapes outside the
native contract that fall to :mod:`bluesv.ref`.
"""

from __future__ import annotations

import numpy as np
import pytest

# ``import bluesv.cpu`` raises ImportError when the extension is not built
# (`pip install .` builds it) or this CPU lacks AVX2 with FMA (ADR 0004, ADR
# 0005); the skip message carries that reason.  Which instance (AVX-512 or
# AVX2) runs is ``engine.ISA``; test_cpu_native_isa.py covers the choice.
# (exc_type: since pytest 9 importorskip only skips on ModuleNotFoundError by
# default; the engine raises a plain ImportError for a missing ISA)
pytest.importorskip("bluesv.cpu", exc_type=ImportError)

from bluesv import ref  # noqa: E402
from bluesv.cpu import engine  # noqa: E402
from bluesv.ref.enums import MatrixLayout  # noqa: E402

from .conftest import (  # noqa: E402
    DTYPES,
    assert_close,
    random_state,
    random_unitary,
    rng_for,
)

ROW = MatrixLayout.ROW

#: target layouts by name: a function of k giving the target list, or None if
#: the layout does not fit
TARGET_LAYOUTS = {
    "high": lambda k, n: list(range(3, 3 + k)) if 3 + k <= n else None,
    "low": lambda k, n: list(range(k)) if k <= 3 else None,
    "mixed": lambda k, n: ([0, 3, 1, 4][:k] if 4 + 1 <= n else None) if k >= 2 else None,
    "unsorted": lambda k, n: ([5, 0, 3, 7][:k] if n >= 8 else None) if k >= 2 else None,
}

#: control layouts by name: (controls, values) as a function of the targets
CONTROL_LAYOUTS = {
    "none": lambda t, n: ([], []),
    "ctl_low": lambda t, n: _pick(t, n, [0, 1, 2], [1]),
    "ctl_high": lambda t, n: _pick(t, n, [3, 4, 5, 6, 7, 8], [1]),
    "ctl_two": lambda t, n: _pick(t, n, [2, 6, 1, 8, 0, 7, 5, 4, 3], [0, 1]),
}


def _pick(targets, n, candidates, values):
    free = [c for c in candidates if c < n and c not in targets][:len(values)]
    if len(free) < len(values):
        return None
    return free, values


def _case(dtype, n, k, tl, cl):
    targets = TARGET_LAYOUTS[tl](k, n)
    if targets is None:
        pytest.skip(f"target layout {tl} does not fit k={k} n={n}")
    ctl = CONTROL_LAYOUTS[cl](targets, n)
    if ctl is None:
        pytest.skip(f"control layout {cl} does not fit targets={targets} n={n}")
    controls, values = ctl
    rng = rng_for("cpu_native", dtype, n, k, tl, cl)
    sv0 = random_state(rng, n, dtype)
    u = random_unitary(rng, 1 << k, dtype)
    return sv0, u, targets, controls, values


@pytest.mark.parametrize("cl", list(CONTROL_LAYOUTS))
@pytest.mark.parametrize("tl", list(TARGET_LAYOUTS))
@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("n", [3, 5, 9])
@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_matrix_matches_ref(dtype, n, k, tl, cl):
    sv0, u, targets, controls, values = _case(dtype, n, k, tl, cl)
    want = ref.apply_matrix(sv0.copy(), n, u, ROW, 0, targets, controls, values)
    got_in = sv0.copy()
    got = engine.CpuStateVec().apply_matrix(
        got_in, n, u, ROW, 0, targets, controls, values)
    assert got is got_in, "native apply_matrix must work in place"
    assert_close(got, want, dtype, f"n={n} targets={targets} controls={controls}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_native_path_is_taken(monkeypatch, dtype):
    n, targets = 5, [4, 1]
    rng = rng_for("cpu_native_taken", dtype)
    sv0 = random_state(rng, n, dtype)
    u = random_unitary(rng, 4, dtype)
    calls = []
    real = engine.NATIVE.apply_matrix

    def spy(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(engine.NATIVE, "apply_matrix", spy)
    got = engine.CpuStateVec().apply_matrix(sv0.copy(), n, u, ROW, 0, targets)
    assert len(calls) == 1
    assert calls[0][3] == targets and calls[0][4] == [] and calls[0][5] == []
    want = ref.apply_matrix(sv0.copy(), n, u, ROW, 0, targets)
    assert_close(got, want, dtype)


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("dtype", DTYPES)
def test_adjoint(dtype, k):
    n, targets = 7, [6, 2, 0][:k]
    rng = rng_for("cpu_native_adjoint", dtype, k)
    sv0 = random_state(rng, n, dtype)
    u = random_unitary(rng, 1 << k, dtype)
    want = ref.apply_matrix(sv0.copy(), n, u, ROW, 1, targets, [1], [0])
    got = engine.CpuStateVec().apply_matrix(
        sv0.copy(), n, u, ROW, 1, targets, [1], [0])
    assert_close(got, want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_records_is_sequential_apply_matrix(dtype):
    n = 8
    rng = rng_for("cpu_native_records", dtype)
    sv0 = random_state(rng, n, dtype)
    records = []
    for k, targets, controls, values in [
        (1, [5], [], []), (2, [0, 6], [3], [1]), (3, [7, 1, 4], [], []),
        (4, [2, 3, 5, 6], [0, 7], [0, 1]), (2, [1, 2], [], []),
    ]:
        records.append((random_unitary(rng, 1 << k, dtype).reshape(-1),
                        targets, controls, values))
    want = sv0.copy()
    for m, t, c, v in records:
        ref.apply_matrix(want, n, m, ROW, 0, t, c, v)
    got_in = sv0.copy()
    got = engine.CpuStateVec().apply_records(got_in, n, records)
    assert got is got_in
    assert_close(got, want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_fallback_shapes_still_match_ref(dtype):
    """k=5 and n=2 are outside the native contract: they fall to ``bluesv.ref``."""
    eng = engine.CpuStateVec()
    rng = rng_for("cpu_native_fallback", dtype)
    for n, targets in [(8, [7, 0, 3, 5, 1]), (2, [1, 0]), (2, [1])]:
        sv0 = random_state(rng, n, dtype)
        u = random_unitary(rng, 1 << len(targets), dtype)
        want = ref.apply_matrix(sv0.copy(), n, u, ROW, 0, targets)
        got = eng.apply_matrix(sv0.copy(), n, u, ROW, 0, targets)
        assert_close(got, want, dtype, f"n={n} targets={targets}")


# ---------------------------------------------------------------- N2: blocking

from bluesv.cpu.schedule import schedule_runs  # noqa: E402
from .conftest import random_targets_controls  # noqa: E402

#: chunks can be no smaller than the kernels' vector width (engine constant)
LOW_BITS = {dt: engine._NATIVE_LOW_BITS[np.dtype(dt)] for dt in DTYPES}


def _need_apply_run():
    if not hasattr(engine.NATIVE, "apply_run"):
        pytest.skip("bluesv.cpu._native does not export apply_run yet (N2)")


def _random_records(rng, n, dtype, count, kmax, ncontrols_max=2):
    records = []
    for _ in range(count):
        k = int(rng.integers(1, kmax + 1))
        nc = int(rng.integers(0, min(ncontrols_max, n - k) + 1))
        t, c, v = random_targets_controls(rng, n, k, nc)
        records.append((random_unitary(rng, 1 << k, dtype), t, c, v))
    return records


def _apply_sequential(sv, n, records):
    for m, t, c, v in records:
        ref.apply_matrix(sv, n, m, ROW, 0, t, c, v)
    return sv


def _flatten(runs):
    out = []
    for kind, payload in runs:
        out.extend(payload if kind == "low" else [payload])
    return out


def test_schedule_runs_preserves_product():
    n, block_bits = 7, 4
    # hand-written: a low pair hoists in front of an untouched high record ...
    hi5, lo01, lo2 = ("h", [5], [], []), ("a", [0, 1], [], []), ("b", [2], [], [])
    assert schedule_runs([hi5, lo01, lo2], block_bits) == [
        ("low", [lo01, lo2]), ("high", hi5)]
    # ... but not past one that shares a qubit (here via the high's control)
    hi5c = ("h", [5], [1], [1])
    assert schedule_runs([hi5c, lo01, lo2], block_bits) == [
        ("low", [lo2]), ("high", hi5c), ("low", [lo01])]
    # a low record blocked by a skipped *low* record is not hoisted either
    lo1_big = ("k5", [0, 1, 2, 3], [], [])
    assert schedule_runs([hi5, lo1_big, lo2, lo01], block_bits,
                         [False, False, True, True]) == [
        ("high", hi5), ("high", lo1_big), ("low", [lo2, lo01])]
    assert schedule_runs([], block_bits) == []

    dtype = np.complex128
    for trial in range(40):
        rng = rng_for("cpu_schedule", trial)
        records = _random_records(rng, n, dtype, int(rng.integers(1, 13)), 3)
        runs = schedule_runs(records, block_bits)
        flat = _flatten(runs)
        assert len(flat) == len(records)
        for kind, payload in runs:
            if kind == "low":
                assert all(max(t + c) < block_bits for _, t, c, _ in payload)
            else:
                assert max(payload[1] + payload[2]) >= block_bits
        sv0 = random_state(rng, n, dtype)
        want = _apply_sequential(sv0.copy(), n, records)
        got = _apply_sequential(sv0.copy(), n, flat)
        assert_close(got, want, dtype, f"trial {trial}")


@pytest.mark.parametrize("bb", ["LB", 4, "n"])
@pytest.mark.parametrize("n", [6, 9])
@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_records_matches_ref(dtype, n, bb):
    _need_apply_run()
    block_bits = {"LB": LOW_BITS[dtype], "n": n}.get(bb, bb)
    for trial in range(3):
        rng = rng_for("cpu_apply_records", dtype, n, bb, trial)
        records = _random_records(rng, n, dtype, 10, 4)
        sv0 = random_state(rng, n, dtype)
        want = _apply_sequential(sv0.copy(), n, records)
        got_in = sv0.copy()
        got = engine.CpuStateVec().apply_records(
            got_in, n, records, block_bits=block_bits)
        assert got is got_in
        assert_close(got, want, dtype, f"n={n} block_bits={block_bits} trial={trial}")


@pytest.mark.parametrize("n", [2, 9])
@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_records_default_block_bits(dtype, n):
    _need_apply_run()
    rng = rng_for("cpu_apply_records_default", dtype, n)
    records = _random_records(rng, n, dtype, 8, min(4, n))
    sv0 = random_state(rng, n, dtype)
    want = _apply_sequential(sv0.copy(), n, records)
    got = engine.CpuStateVec().apply_records(sv0.copy(), n, records)
    assert_close(got, want, dtype, f"n={n}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_records_uses_apply_run(monkeypatch, dtype):
    _need_apply_run()
    n, block_bits = 7, 4
    rng = rng_for("cpu_apply_run_spy", dtype)
    runs, passes = [], []
    real_run, real_mat = engine.NATIVE.apply_run, engine.NATIVE.apply_matrix

    def spy_run(*args):
        runs.append(args)
        return real_run(*args)

    def spy_mat(*args):
        passes.append(args)
        return real_mat(*args)

    monkeypatch.setattr(engine.NATIVE, "apply_run", spy_run)
    monkeypatch.setattr(engine.NATIVE, "apply_matrix", spy_mat)
    eng = engine.CpuStateVec()

    low = [(random_unitary(rng, 2, dtype), [1], [], []),
           (random_unitary(rng, 4, dtype), [0, 3], [2], [1]),
           (random_unitary(rng, 8, dtype), [2, 1, 0], [], [])]
    sv0 = random_state(rng, n, dtype)
    got = eng.apply_records(sv0.copy(), n, low, block_bits=block_bits)
    assert len(runs) == 1 and len(passes) == 0
    sv_arg, n_arg, bb_arg, recs_arg = runs[0]
    assert n_arg == n and bb_arg == block_bits and len(recs_arg) == 3
    assert [r[1] for r in recs_arg] == [[1], [0, 3], [2, 1, 0]]
    assert_close(got, _apply_sequential(sv0.copy(), n, low), dtype)

    runs.clear()
    high = (random_unitary(rng, 4, dtype), [5, 0], [6], [0])
    got = eng.apply_records(sv0.copy(), n, [high] + low, block_bits=block_bits)
    # [1] shares no qubit with the high record and hoists in front of it; the
    # other two touch qubit 0 and stay behind: low run, full pass, low run
    assert len(passes) == 1 and len(runs) == 2
    assert passes[0][3] == [5, 0] and passes[0][4] == [6] and passes[0][5] == [0]
    assert [r[1] for r in runs[0][3]] == [[1]]
    assert [r[1] for r in runs[1][3]] == [[0, 3], [2, 1, 0]]
    assert_close(got, _apply_sequential(sv0.copy(), n, [high] + low), dtype)


# ------------------------------------------------------------------ tiles
# Records with targets at or above the tile boundary (a 512 B segment: bit 6
# for complex64, 5 for complex128) are gathered into an L1 scratch and back
# (kernels.cpp "tiles").  Mode 2 tiles every such record, so
# these cases cover the gather/scatter, far and near controls and the
# remapped plan; mode 0 is the untiled reference path.
@pytest.fixture(params=[0, 1, 2], ids=["tile0", "tile1", "tile2"])
def tile_mode(request):
    nat = engine.NATIVE
    if not hasattr(nat, "set_tile_mode"):
        pytest.skip("extension predates tile_mode")
    old = nat.tile_mode()
    nat.set_tile_mode(request.param)
    yield request.param
    nat.set_tile_mode(old)


@pytest.mark.parametrize("n", [7, 10, 12])
@pytest.mark.parametrize("dtype", DTYPES)
def test_tiled_apply_matrix_matches_ref(tile_mode, dtype, n):
    for trial in range(40):
        rng = rng_for("cpu_tiles", dtype, n, trial)
        k = int(rng.integers(1, 5))
        nc = int(rng.integers(0, min(3, n - k) + 1))
        # bias the targets high, so most records have 1..k far targets
        pool = list(range(n))
        w = np.array([4.0 if b >= 5 else 1.0 for b in pool])
        bits = [int(b) for b in rng.choice(pool, size=k + nc, replace=False, p=w / w.sum())]
        t, c = bits[:k], bits[k:]
        v = [int(x) for x in rng.integers(0, 2, size=nc)]
        u = random_unitary(rng, 1 << k, dtype)
        sv0 = random_state(rng, n, dtype)
        want = ref.apply_matrix(sv0.copy(), n, u, ROW, 0, t, c, v)
        got = engine.CpuStateVec().apply_matrix(sv0.copy(), n, u, ROW, 0, t, c, v)
        assert_close(got, want, dtype, f"n={n} targets={t} controls={c}={v}")


@pytest.mark.parametrize("bb", [7, 9])
@pytest.mark.parametrize("dtype", DTYPES)
def test_tiled_apply_records_matches_ref(tile_mode, dtype, bb):
    _need_apply_run()
    n = 11
    for trial in range(4):
        rng = rng_for("cpu_tiles_records", dtype, bb, trial)
        records = _random_records(rng, n, dtype, 16, 4)
        sv0 = random_state(rng, n, dtype)
        want = _apply_sequential(sv0.copy(), n, records)
        got = engine.CpuStateVec().apply_records(sv0.copy(), n, records, block_bits=bb)
        assert_close(got, want, dtype, f"block_bits={bb} trial={trial}")
