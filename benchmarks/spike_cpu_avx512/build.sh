#!/usr/bin/env bash
# Build the AVX-512 pybind11 spike with the ziglang wheel (clang 20), which is
# a C++ toolchain for hosts with no gcc/g++/clang installed.  Install once:  pip install ziglang
# then:  bash benchmarks/spike_cpu_avx512/build.sh && python benchmarks/spike_cpu_avx512/bench.py
set -euo pipefail
cd "$(dirname "$0")"
PYINC=$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])")
PBINC=$(python -c "import pybind11;print(pybind11.get_include())")
EXT=$(python -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
python -m ziglang c++ -O3 -march=native -std=c++17 -shared -fPIC \
    -I"$PYINC" -I"$PBINC" spike.cpp -o "spike$EXT"
echo "built spike$EXT"
