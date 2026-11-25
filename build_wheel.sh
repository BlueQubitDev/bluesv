#!/usr/bin/env bash
#
# Build a binary wheel of bluesv with the CPU extension bluesv.cpu._native
# (both kernel instances, AVX-512 and AVX2+FMA, one chosen at import; ADR
# 0005) -- the CPU distribution: no CUDA, no CuPy in the wheel (bluesv.gpu
# stays importable only where the `gpu` extra is installed).
#
# Two flavours:
#
#   ./build_wheel.sh            portable (default).  The extension is compiled
#                               against glibc $GLIBC (default 2.28) through
#                               the zig-backed compiler (`-target
#                               x86_64-linux-gnu.$GLIBC`; zig ships the old
#                               headers and stubs, and links libc++
#                               statically), then `auditwheel repair` checks
#                               the ELF and retags the wheel
#                               manylinux_2_28_x86_64.  It installs on any
#                               x86-64 Linux with glibc >= 2.28 (RHEL/Alma 8,
#                               Debian 10, Ubuntu 18.10 and newer).  At run
#                               time the CPU needs AVX2 with FMA (the AVX-512
#                               instance is used where the CPU has it):
#                               without AVX2 `import bluesv.cpu` raises
#                               ImportError (ADR 0004, 0005).
#
#   ./build_wheel.sh --local    this box only: native glibc, `linux_x86_64`
#                               tag, no auditwheel.  Fine for other
#                               machines running the same image.
#
# Output: dist/bluesv-<version>-cp3XX-cp3XX-<platform>.whl, and a smoke test
# of that exact file.  First the ISA-leak check, src/bluesv/tools/check_isa_leak.py
# on the wheel: every AVX-512 instruction in the extension must sit in a
# function whose name says avx512 (the 0.0.2 wheel failed this and SIGILLed
# on AVX2-only CPUs, ADR 0005 changelog); the extension keeps its .symtab for
# that (CMakeLists.txt drops only the DWARF).  Then the wheel is unpacked to
# a temp dir and imported from there by the build interpreter; `import
# bluesv.cpu` must succeed (built extension + AVX2 or AVX-512, ADR
# 0004/0005), the chosen instance (`_native.ISA`) must be the one this CPU's
# probes call for, both instances must be present, and a controlled 2-qubit
# apply_matrix must match bluesv.ref in both dtypes.
#
# Options:
#   --local        see above
#   --no-test      build only, skip the smoke test
#   -o DIR         output directory (default: dist/)
#   PYTHON=...     interpreter to build for (env var; default: `python` on
#                  PATH).  It fixes the cp3XX tag of the wheel.
#   GLIBC=...      portable flavour only: glibc floor (env var; default 2.28).
#                  It fixes the manylinux_2_XX tag.  auditwheel must know the
#                  matching policy, so use a version it lists (2.17, 2.24,
#                  2.27, 2.28, 2.31, 2.34, 2.35, ...).
#
# Needs network access: pip fetches scikit-build-core, cmake, ninja and
# pybind11 into an isolated build env (pyproject.toml), and auditwheel,
# patchelf and capstone (the disassembler behind check_isa_leak.py where
# there is no objdump) go into a throwaway venv under build/wheel-tools/ the
# first time.
# On hosts with no gcc/clang, `c++` can be a zig-backed wrapper, e.g. in
# <workspace>/.local/bin, put on PATH here the same way src/bluesv/cpu/native/build.sh does.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

FLAVOUR=portable
TEST=1
OUT=dist
while [ $# -gt 0 ]; do
    case "$1" in
        --local) FLAVOUR=local ;;
        --no-test) TEST=0 ;;
        -o) OUT=$2; shift ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

PY=${PYTHON:-python}
GLIBC=${GLIBC:-2.28}
PLAT=manylinux_${GLIBC/./_}_x86_64     # portable flavour: auditwheel policy / wheel tag
command -v c++ >/dev/null || { echo "build_wheel.sh: no C++ compiler (c++) on PATH" >&2; exit 1; }

VERSION=$("$PY" -c "import re;print(re.search(r'__version__ = \"([^\"]+)\"', open('src/bluesv/__init__.py').read()).group(1))")
BDIR=build/wheel-$FLAVOUR          # scikit-build-core build dir, wiped so the flags always apply
TOOLS=build/wheel-tools            # venv holding auditwheel + patchelf
STAGE=$OUT/.stage-$$               # where pip drops the linux_x86_64 wheel
trap 'rm -rf "$STAGE"' EXIT
rm -rf "$BDIR" "$STAGE"
mkdir -p "$OUT" "$STAGE"

echo "== building bluesv $VERSION ($FLAVOUR) with $("$PY" -c 'import sys;print(sys.executable)') and $(command -v c++)"
CONFIG=(-C "build-dir=$BDIR/{wheel_tag}")
if [ "$FLAVOUR" = portable ]; then
    CONFIG+=(-C "cmake.define.CMAKE_CXX_FLAGS=-target x86_64-linux-gnu.$GLIBC")
fi
"$PY" -m pip wheel . --no-deps -w "$STAGE" "${CONFIG[@]}"
RAW=$(ls "$STAGE"/bluesv-*.whl)

# The tools venv: auditwheel + patchelf for the portable flavour, capstone
# for the ISA-leak check of either flavour (added to an existing venv too).
ensure_tools() {
    if [ ! -x "$TOOLS/bin/python" ]; then
        echo "== creating $TOOLS (one-off)"
        "$PY" -m venv "$TOOLS"
    fi
    for pkg in "$@"; do
        "$TOOLS/bin/python" -c "import $pkg" 2>/dev/null || {
            echo "== installing $pkg into $TOOLS (one-off)"
            "$TOOLS/bin/python" -m pip install -q "$pkg"
        }
    done
}

if [ "$FLAVOUR" = portable ]; then
    ensure_tools auditwheel patchelf
    echo "== auditwheel: verifying the ELF and retagging to $PLAT"
    # --only-plat: tag exactly $PLAT.  Without it auditwheel also stacks every
    # older policy the ELF happens to satisfy onto the filename
    # (manylinux2014.manylinux_2_17.manylinux_2_28...).
    PATH="$TOOLS/bin:$PATH" auditwheel repair --plat "$PLAT" --only-plat -w "$OUT" "$RAW"
    WHL=$(ls -t "$OUT"/bluesv-"$VERSION"-*"$PLAT"*.whl | head -1)
else
    mv -f "$RAW" "$OUT/"
    WHL=$OUT/$(basename "$RAW")
fi

echo "== wheel: $WHL ($(du -h "$WHL" | cut -f1))"
"$PY" - "$WHL" <<'PYEOF'
# What the extension inside the wheel needs from glibc: the ceiling is the
# oldest glibc the wheel will load on (2.28 -> manylinux_2_28).
import re, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    sos = [n for n in z.namelist() if re.search(r"bluesv/cpu/_native.*\.so$", n)]
    if not sos:
        sys.exit("   no bluesv/cpu/_native*.so in the wheel: the extension was not built")
    for n in sos:
        syms = set(m.decode() for m in re.findall(rb"GLIBC_\d+\.\d+", z.read(n)))
        top = max(syms, key=lambda s: tuple(int(x) for x in s[6:].split("."))) if syms else "none"
        print(f"   {n}: {z.getinfo(n).file_size/1e6:.1f} MB, highest glibc symbol version {top}")
PYEOF

[ "$TEST" = 1 ] || exit 0
echo "== ISA-leak check: no AVX-512 instruction outside the avx512 instance (src/bluesv/tools/check_isa_leak.py)"
ensure_tools capstone
"$TOOLS/bin/python" src/bluesv/tools/check_isa_leak.py "$WHL" --max 20
echo "== smoke test: import from the unpacked wheel, chosen ISA, native path vs bluesv.ref"
TMP=$(mktemp -d)
trap 'rm -rf "$STAGE" "$TMP"' EXIT
"$PY" -m zipfile -e "$WHL" "$TMP"
(cd "$TMP" && WHEEL_DIR=$TMP PYTHONPATH=$TMP "$PY" -P - <<'PYEOF'
import os, sys
import numpy as np
import bluesv, bluesv.cpu
from bluesv import ref
from bluesv.cpu import engine
from bluesv.cpu import _native

assert bluesv.__file__.startswith(os.environ["WHEEL_DIR"]), bluesv.__file__
# `import bluesv.cpu` above already raised ImportError if _native did not
# load or this CPU has neither AVX-512 nor AVX2+FMA (ADR 0004/0005).  Check
# the wheel carries both instances and that the import chose the one this
# CPU's probes call for (BLUESV_CPU_ISA is not set here).
expect = "avx512" if _native.has_avx512() else "avx2" if _native.has_avx2() else None
assert _native.ISA == expect, (_native.ISA, expect)
for sub in (_native.avx512, _native.avx2):
    assert callable(sub.apply_matrix) and callable(sub.apply_run), sub
assert (_native.avx512.LOW_BITS_C64, _native.avx512.LOW_BITS_C128, _native.avx512.HB_MAX) == (3, 2, 8)
assert (_native.avx2.LOW_BITS_C64, _native.avx2.LOW_BITS_C128, _native.avx2.HB_MAX) == (2, 1, 4)
print(f"   ISA={_native.ISA} (has_avx512={_native.has_avx512()} has_avx2={_native.has_avx2()}), "
      f"LOW_BITS c64/c128={_native.LOW_BITS_C64}/{_native.LOW_BITS_C128}, HB_MAX={_native.HB_MAX}")
rng = np.random.default_rng(0)
n = 10
for dtype, tol in ((np.complex64, 1e-5), (np.complex128, 1e-12)):
    sv = rng.standard_normal(1 << n) + 1j * rng.standard_normal(1 << n)
    sv = (sv / np.linalg.norm(sv)).astype(dtype)
    q, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
    u = q.astype(dtype)
    kw = dict(targets=[5, 1], controls=[7], control_bit_values=[1])
    want = ref.apply_matrix(sv.copy(), n, u, **kw)
    got = engine.CpuStateVec().apply_matrix(sv.copy(), n, u, **kw)
    err = float(np.abs(got - want).max())
    assert err < tol, f"{dtype.__name__}: max |native - ref| = {err}"
    print(f"   {dtype.__name__}: max |native - ref| = {err:.1e}")
print(f"   ok: bluesv {bluesv.__version__} from {bluesv.__file__}")
PYEOF
)
echo "== done: $WHL"
