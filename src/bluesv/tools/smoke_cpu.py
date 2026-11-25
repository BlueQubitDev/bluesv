"""Smoke test of the built CPU extension, as installed: import it, check the
instance chosen at import, and run one controlled 2-qubit ``apply_matrix``
in both dtypes against :mod:`bluesv.ref` (ADR 0004/0005).

This is the check ``build_wheel.sh`` runs on a fresh wheel, factored out so
CI can run the very same code on an AVX2-only machine (GitHub-hosted x86-64
runners are EPYC Milan: no AVX-512).  Importing ``bluesv.cpu`` there is the
regression test for the SIGILL an AVX-512 COMDAT leak causes: the
pybind11 numpy-API loader instantiated in the AVX-512 TU used to be the copy
the linker kept, and it ran ``kxnorw``/``vpgatherdq %zmm`` at module init.

Usage (from anywhere; the package must be importable, e.g. the installed
wheel in a venv)::

    python -m bluesv.tools.smoke_cpu                     # ISA must match the CPU's probes
    python -m bluesv.tools.smoke_cpu --expect-isa avx2   # and must be avx2 (AVX2-only CI runner)
    python -m bluesv.tools.smoke_cpu --from /path/to/venv  # bluesv must come from there

Exit status 0 when everything holds, 1 with the first failing check named.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

#: what ADR 0005 §3 fixes per instance: (LOW_BITS_C64, LOW_BITS_C128, HB_MAX)
EXPECTED_CONSTANTS = {"avx512": (3, 2, 8), "avx2": (2, 1, 4)}

TOL = {np.complex64: 1e-5, np.complex128: 1e-12}


def fail(msg):
    print(f"smoke_cpu: FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--expect-isa", choices=("auto", "avx512", "avx2"), default="auto",
                    help="instance the import must have chosen; auto = whatever "
                         "this CPU's probes call for (default)")
    ap.add_argument("--from", dest="from_prefix", metavar="PREFIX",
                    help="require bluesv to be imported from under this directory "
                         "(a venv, an unpacked wheel), not from a source checkout")
    ap.add_argument("-n", type=int, default=10, help="state-vector qubits (default 10)")
    args = ap.parse_args(argv)

    import bluesv
    if args.from_prefix:
        prefix = os.path.realpath(args.from_prefix)
        got = os.path.realpath(bluesv.__file__)
        if not got.startswith(prefix + os.sep):
            fail(f"bluesv imported from {got}, not from under {prefix}")
    try:
        import bluesv.cpu  # noqa: F401  -- raises ImportError without the extension / AVX2+FMA
    except ImportError as exc:
        fail(f"import bluesv.cpu: {exc}")
    from bluesv import ref
    from bluesv.cpu import _native, engine

    # -- which instance runs
    probes = ("avx512" if _native.has_avx512() else
              "avx2" if _native.has_avx2() else None)
    forced = os.environ.get("BLUESV_CPU_ISA")
    expect = probes if args.expect_isa == "auto" else args.expect_isa
    if args.expect_isa == "auto" and forced:
        expect = forced.lower()
    if _native.ISA != expect:
        fail(f"_native.ISA is {_native.ISA!r}, expected {expect!r} "
             f"(probes: has_avx512={_native.has_avx512()} has_avx2={_native.has_avx2()}"
             + (f", BLUESV_CPU_ISA={forced}" if forced else "") + ")")
    if engine.ISA != _native.ISA:
        fail(f"engine.ISA {engine.ISA!r} != _native.ISA {_native.ISA!r}")

    # -- both instances shipped, with their constants
    for isa, want in EXPECTED_CONSTANTS.items():
        sub = getattr(_native, isa, None)
        if sub is None:
            fail(f"_native.{isa} submodule missing")
        for name in ("apply_matrix", "apply_run"):
            if not callable(getattr(sub, name, None)):
                fail(f"_native.{isa}.{name} missing")
        got = (int(sub.LOW_BITS_C64), int(sub.LOW_BITS_C128), int(sub.HB_MAX))
        if got != want:
            fail(f"_native.{isa} (LOW_BITS_C64, LOW_BITS_C128, HB_MAX) = {got}, expected {want}")
    print(f"smoke_cpu: bluesv {bluesv.__version__} from {bluesv.__file__}")
    print(f"smoke_cpu: ISA={_native.ISA} (has_avx512={_native.has_avx512()} "
          f"has_avx2={_native.has_avx2()}), LOW_BITS c64/c128="
          f"{_native.LOW_BITS_C64}/{_native.LOW_BITS_C128}, HB_MAX={_native.HB_MAX}, "
          f"threads={_native.num_threads()}")

    # -- the hot path vs the reference model, both dtypes: a controlled
    #    2-qubit gate (build_wheel.sh's case) and an uncontrolled one on
    #    (1, 4) (the Milan repro's case)
    rng = np.random.default_rng(0)
    n = args.n
    cases = [dict(targets=[5, 1], controls=[7], control_bit_values=[1]),
             dict(targets=[1, 4])]
    sv_engine = engine.CpuStateVec()
    for dtype in (np.complex64, np.complex128):
        sv = rng.standard_normal(1 << n) + 1j * rng.standard_normal(1 << n)
        sv = (sv / np.linalg.norm(sv)).astype(dtype)
        q, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
        u = q.astype(dtype)
        for kw in cases:
            want = ref.apply_matrix(sv.copy(), n, u, **kw)
            got = sv_engine.apply_matrix(sv.copy(), n, u, **kw)
            err = float(np.abs(got - want).max())
            if not err < TOL[dtype]:
                fail(f"{dtype.__name__} {kw}: max |native - ref| = {err}")
            if np.allclose(got, sv, rtol=0, atol=TOL[dtype]):
                fail(f"{dtype.__name__} {kw}: the gate was a no-op")
            print(f"smoke_cpu: {dtype.__name__:10s} {kw}: max |native - ref| = {err:.1e}")
    print("smoke_cpu: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
