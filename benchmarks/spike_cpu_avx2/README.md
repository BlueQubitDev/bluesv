# spike_cpu_avx2 — the AVX2 port of `bluesv/cpu/native/kernels.cpp` and its measurements

Evidence for [ADR 0005](../../docs/decisions/0005-cpu-avx2-second-build.md).
Made 2026-09-14 on the Intel Xeon 8573C machine; nothing here is
imported by `bluesv`.

- `kernels_avx2.cpp` — the port (module `_native_avx2`; `-DBLUESV_HB_MAX=4`
  for the register-matched variant); `kernels_avx2.diff` against
  `kernels.cpp`; `port.py` regenerates it.
- Build: as `bluesv/cpu/native/build.sh` but with `-mavx2 -mfma -pthread -mxsave`
  in place of the `-mavx512*` flags; the AVX-512 comparison build is the
  unmodified `kernels.cpp` with the stock flags. The `.so` files are not kept.
- `check_avx2.py`, `run_tests_avx2.py` — correctness against the reference and
  the AVX-512 build, and the test suite with the AVX2 module injected as
  `bluesv.cpu._native`.
- `stream.cpp` — pthread STREAM probe for the in-place DRAM ceiling.
- `bench_native.py --module <so> --label <l> ...` — per-kernel sweep and
  thread scaling; `compare.py` — ratios per gate class; `e2e_circuit.py` —
  the production path (`fuse` cap 4, `apply_records`); `run_all_avx2.sh` — the
  driver that produced `data/`; `plot_0005.py` — the ADR figure.
- `data/` — every JSON, console log and `compare.txt` the record quotes.
