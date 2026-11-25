"""The two-instance layout of ``bluesv.cpu._native`` (ADR 0005, Decision
§2 to §4): an AVX-512 and an AVX2+FMA instance of the same kernels live in
one extension, one is chosen at import (``BLUESV_CPU_ISA`` overrides), and
``engine.py`` reads the chosen instance's ``LOW_BITS`` instead of hardcoding
them.  test_cpu_native.py is the differential suite against ``bluesv.ref``
and runs on whichever instance is chosen; this file pins the choice itself
and checks that the two instances agree with each other.

The module skips, like test_cpu_native.py, unless the extension is built and
usable on this CPU; the cross-instance tests skip unless the CPU has both
ISAs (an AVX-512 box does).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("bluesv.cpu", exc_type=ImportError)

import bluesv  # noqa: E402
from bluesv.cpu import _native  # noqa: E402
from bluesv.cpu import engine  # noqa: E402

from .conftest import (  # noqa: E402
    DTYPES,
    random_state,
    random_targets_controls,
    random_unitary,
    rng_for,
)

ISAS = ("avx512", "avx2")

#: what ADR 0005 §3 fixes per instance: (LOW_BITS_C64, LOW_BITS_C128, HB_MAX)
EXPECTED = {"avx512": (3, 2, 8), "avx2": (2, 1, 4)}

INSTANCE_EXPORTS = ("apply_matrix", "apply_run", "LOW_BITS_C64",
                    "LOW_BITS_C128", "HB_MAX", "ISA")

ATOL = {np.complex64: 1e-6, np.complex128: 1e-13}


def _need_both():
    if not (_native.has_avx512() and _native.has_avx2()):
        pytest.skip("cross-instance tests need a CPU with both AVX-512 and AVX2")


# ---------------------------------------------------------------- the choice

def test_isa_chosen_and_exposed():
    assert _native.ISA in ISAS
    assert engine.ISA == _native.ISA
    assert "ISA" in engine.__all__
    assert _native.instance is getattr(_native, _native.ISA)
    assert _native.instance.ISA == _native.ISA
    # the top level aliases the chosen instance
    for name in ("apply_matrix", "apply_run", "LOW_BITS_C64", "LOW_BITS_C128",
                 "HB_MAX"):
        assert getattr(_native, name) is getattr(_native.instance, name) or \
            getattr(_native, name) == getattr(_native.instance, name), name


def test_isa_matches_cpu_when_not_forced():
    if os.environ.get("BLUESV_CPU_ISA"):
        pytest.skip("BLUESV_CPU_ISA is set; the forced case is tested separately")
    want = "avx512" if _native.has_avx512() else "avx2"
    assert _native.ISA == want
    assert _native.has_avx2()  # anything that imported has at least this


def test_isa_matches_override_when_forced():
    forced = os.environ.get("BLUESV_CPU_ISA")
    if not forced:
        pytest.skip("BLUESV_CPU_ISA is not set")
    assert _native.ISA == forced.lower()
    assert engine.ISA == forced.lower()


def test_engine_low_bits_come_from_the_extension():
    assert engine._NATIVE_LOW_BITS == {
        np.dtype(np.complex64): int(_native.LOW_BITS_C64),
        np.dtype(np.complex128): int(_native.LOW_BITS_C128),
    }
    c64, c128, hb = EXPECTED[_native.ISA]
    assert (int(_native.LOW_BITS_C64), int(_native.LOW_BITS_C128)) == (c64, c128)
    assert int(_native.HB_MAX) == hb


@pytest.mark.parametrize("isa", ISAS)
def test_both_instances_present_with_their_constants(isa):
    inst = getattr(_native, isa, None)
    assert inst is not None, f"_native.{isa} submodule missing"
    for name in INSTANCE_EXPORTS:
        assert hasattr(inst, name), f"_native.{isa}.{name} missing"
    for name in ("has_avx512", "has_avx2", "num_threads", "set_num_threads"):
        assert callable(getattr(inst, name, None)), f"_native.{isa}.{name}"
    assert inst.ISA == isa
    c64, c128, hb = EXPECTED[isa]
    assert (int(inst.LOW_BITS_C64), int(inst.LOW_BITS_C128)) == (c64, c128)
    assert int(inst.HB_MAX) == hb


def test_top_level_probes():
    assert isinstance(_native.has_avx512(), bool)
    assert isinstance(_native.has_avx2(), bool)
    assert int(_native.num_threads()) >= 1


# ---------------------------------------------------------------- the override, in a child

def _child_env(**overrides):
    env = dict(os.environ)
    env.pop("BLUESV_CPU_ISA", None)
    root = str(Path(bluesv.__file__).resolve().parents[1])
    env["PYTHONPATH"] = root + os.pathsep + env["PYTHONPATH"] \
        if env.get("PYTHONPATH") else root
    env.update(overrides)
    return env


def _import_native_in_child(**overrides):
    return subprocess.run(
        [sys.executable, "-c",
         "import bluesv.cpu._native as m; print(m.ISA)"],
        env=_child_env(**overrides), capture_output=True, text=True,
        timeout=120)


@pytest.mark.parametrize("isa", ISAS)
def test_override_forces_instance(isa):
    if not getattr(_native, f"has_{isa}")():
        pytest.skip(f"this CPU lacks {isa}")
    proc = _import_native_in_child(BLUESV_CPU_ISA=isa)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == isa


def test_override_is_case_insensitive():
    proc = _import_native_in_child(BLUESV_CPU_ISA="AVX2")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "avx2"


def test_override_rejects_unknown_value():
    proc = _import_native_in_child(BLUESV_CPU_ISA="nonsense")
    assert proc.returncode != 0
    assert "BLUESV_CPU_ISA" in proc.stderr
    assert "ImportError" in proc.stderr


def test_engine_passes_override_rejection_through_without_build_hint():
    """A rejected ``BLUESV_CPU_ISA`` reaches the user through ``bluesv.cpu``
    as the extension's own message, not as "extension not built"."""
    proc = subprocess.run(
        [sys.executable, "-c", "import bluesv.cpu"],
        env=_child_env(BLUESV_CPU_ISA="nonsense"), capture_output=True,
        text=True, timeout=120)
    assert proc.returncode != 0
    assert "ImportError" in proc.stderr
    assert "BLUESV_CPU_ISA" in proc.stderr
    assert "extension not built" not in proc.stderr


def test_engine_import_error_names_avx2_when_no_isa():
    """``engine.py`` raises the ADR 0005 §4 wording when ``_native.ISA`` is
    None; simulated by stubbing the extension in a child interpreter, since
    this CPU imported it."""
    code = r"""
import sys, types
import bluesv.cpu._native as real
stub = types.ModuleType("bluesv.cpu._native")
for name in ("has_avx512", "has_avx2", "num_threads", "set_num_threads"):
    setattr(stub, name, getattr(real, name))
stub.ISA = None
stub.instance = None
sys.modules["bluesv.cpu._native"] = stub
sys.modules.pop("bluesv.cpu.engine", None)
sys.modules.pop("bluesv.cpu", None)
try:
    import bluesv.cpu.engine
except ImportError as e:
    print(e)
    sys.exit(0)
sys.exit(3)
"""
    proc = subprocess.run([sys.executable, "-c", code], env=_child_env(),
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "lacks AVX2 with FMA" in proc.stdout
    assert "AVX-512 or AVX2+FMA" in proc.stdout


# ---------------------------------------------------------------- the two instances agree

def _records(rng, n, dtype, count, kmax=4, ncontrols_max=2):
    """``(op, targets, controls, values)`` in kernel form: ``op`` the
    C-contiguous row-major matrix in the sv dtype, the rest plain lists (the
    tuple ``_native.apply_run`` takes and the argument order
    ``_native.apply_matrix`` takes after ``sv, n``)."""
    out = []
    for _ in range(count):
        k = int(rng.integers(1, kmax + 1))
        nc = int(rng.integers(0, min(ncontrols_max, n - k) + 1))
        t, c, v = random_targets_controls(rng, n, k, nc)
        op = np.ascontiguousarray(random_unitary(rng, 1 << k, dtype), dtype=dtype)
        out.append((op, list(t), list(c), list(v)))
    return out


def _agree(a, b, dtype, what):
    np.testing.assert_allclose(a, b, rtol=0, atol=ATOL[dtype], err_msg=what)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_matrix_agrees_across_instances(dtype, k):
    _need_both()
    n = 10
    for trial in range(3):
        rng = rng_for("cpu_isa_apply_matrix", dtype, k, trial)
        sv0 = random_state(rng, n, dtype)
        nc = int(rng.integers(0, 3))
        t, c, v = (list(x) for x in random_targets_controls(rng, n, k, nc))
        op = np.ascontiguousarray(random_unitary(rng, 1 << k, dtype), dtype=dtype)
        a, b = sv0.copy(), sv0.copy()
        _native.avx512.apply_matrix(a, n, op, t, c, v)
        _native.avx2.apply_matrix(b, n, op, t, c, v)
        _agree(a, b, dtype, f"k={k} targets={t} controls={c} trial={trial}")
        assert not np.allclose(a, sv0, rtol=0, atol=ATOL[dtype]), "gate was a no-op"


@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_run_agrees_across_instances(dtype):
    _need_both()
    n = 10
    # a chunk must clear both instances' floors; 6 is above every LOW_BITS
    block_bits = 6
    assert block_bits >= max(int(_native.avx512.LOW_BITS_C64),
                             int(_native.avx2.LOW_BITS_C64))
    for trial in range(3):
        rng = rng_for("cpu_isa_apply_run", dtype, trial)
        sv0 = random_state(rng, n, dtype)
        recs = _records(rng, block_bits, dtype, 8)  # every bit < block_bits
        assert all(max(t + c) < block_bits for _, t, c, _ in recs)
        a, b = sv0.copy(), sv0.copy()
        _native.avx512.apply_run(a, n, block_bits, recs)
        _native.avx2.apply_run(b, n, block_bits, recs)
        _agree(a, b, dtype, f"apply_run trial={trial}")
        # and the run equals the sequential product on the chosen instance
        want = sv0.copy()
        for op, t, c, v in recs:
            _native.apply_matrix(want, n, op, t, c, v)
        _agree(a, want, dtype, f"apply_run vs sequential trial={trial}")
