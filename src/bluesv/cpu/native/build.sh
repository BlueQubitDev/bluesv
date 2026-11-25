#!/usr/bin/env bash
# Build src/bluesv/cpu/_native<EXT_SUFFIX>: one extension holding two instances
# of kernels.cpp -- AVX-512 (kernels_avx512.cpp) and AVX2+FMA
# (kernels_avx2.cpp) -- plus the shared thread pool / CPUID probes
# (common.cpp) and the pybind11 module that checks arguments and picks one
# instance at import (module.cpp).
# See docs/decisions/0005-cpu-avx2-second-build.md.
#
# On hosts with no gcc/clang, `c++` can be a zig-backed wrapper on PATH
# (clang 21).  Explicit ISA flags rather than -march=native so
# the build box and the run box may differ (PLAN_cpu_native_kernels.md, s.4);
# each kernel TU gets only its own ISA flags, so the AVX2 object carries no
# AVX-512 instruction (it is what runs on CPUs without AVX-512).  The kernel
# TUs are pybind11-free (kernels.hpp) so no function body is shared with
# module.cpp: per-TU flags cannot protect a COMDAT that two TUs emit.
# No -ffast-math: reductions must stay IEEE (plan s.7).
#
# Flags mirror CMakeLists.txt (the `pip install .` path), including:
#   * -target x86_64-linux-gnu.$GLIBC (default 2.28, as build_wheel.sh):
#     without an explicit target zig builds its statically linked libc++ for
#     the *native* CPU, which on an AVX-512 box puts zmm code into std::sort
#     and friends -- an ISA leak of its own.  BLUESV_TARGET= (empty) disables.
#   * -g0 and strip_debug.py after the link: no DWARF, .symtab kept, so
#     src/bluesv/tools/check_isa_leak.py can attribute every AVX-512 instruction.
set -euo pipefail
cd "$(dirname "$0")"
GLIBC=${GLIBC:-2.28}
TARGET=${BLUESV_TARGET-x86_64-linux-gnu.$GLIBC}
PYINC=$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])")
PBINC=$(python -c "import pybind11;print(pybind11.get_include())")
EXT=$(python -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
OUT="../_native$EXT"
OBJ=$(mktemp -d)
trap 'rm -rf "$OBJ"' EXIT
CXXFLAGS=(-O3 -g0 -std=c++17 -fPIC -fvisibility=hidden -pthread -Wno-nullability-completeness
          -I"$PYINC" -I"$PBINC")
LDFLAGS=(-shared -pthread)
if [ -n "$TARGET" ]; then
    CXXFLAGS+=(-target "$TARGET")
    LDFLAGS+=(-target "$TARGET")
fi
# common.cpp / module.cpp: no vector ISA; -mxsave is for _xgetbv in the probes.
c++ "${CXXFLAGS[@]}" -mxsave -c common.cpp -o "$OBJ/common.o"
c++ "${CXXFLAGS[@]}" -mxsave -c module.cpp -o "$OBJ/module.o"
c++ "${CXXFLAGS[@]}" -mavx512f -mavx512vl -mavx512dq -mavx512bw -mfma \
    -c kernels_avx512.cpp -o "$OBJ/kernels_avx512.o"
c++ "${CXXFLAGS[@]}" -mavx2 -mfma -c kernels_avx2.cpp -o "$OBJ/kernels_avx2.o"
c++ "${LDFLAGS[@]}" "$OBJ"/common.o "$OBJ"/module.o "$OBJ"/kernels_avx512.o "$OBJ"/kernels_avx2.o -o "$OUT"
python strip_debug.py "$OUT"
echo "built src/bluesv/cpu/_native$EXT (avx512 + avx2 instances)"
