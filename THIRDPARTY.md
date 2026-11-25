# Third-party code in this repository

## qsim (qsimcirq test suite)

`src/bluesv/tests/qsimcirq_port/test_qsimcirq_port.py` is a modified copy of
`qsimcirq_tests/qsimcirq_test.py` from Google's qsim:

- Upstream: https://github.com/quantumlib/qsim
- Copyright 2019 Google LLC. All Rights Reserved.
- License: Apache License 2.0 (see the `LICENSE` file at the repository root)
- Fetched 2026-08-27 from qsim @ main
  (`b8302c5af618b1ade82e7655e46d099861ab0a7c`); the file was last modified
  upstream by `c5bc02394ace624aba9f040de38487972c4ce230` (2026-05-18),
  SHA-256 `f3ba907b85f160df763f1a1bec674d8ae21fdbc6b6c975d8801a475bd91e74c6`.
- Modifications: `qsimcirq.QSimSimulator` is replaced by the local
  `BluesvSimulator` adapter, and tests exercising features bluesv does not
  provide are skipped with per-test reasons. The file's docstring describes
  the changes in detail. Upstream ships no NOTICE file.

The adapter itself (`src/bluesv/tests/qsimcirq_port/bluesv_simulator.py`) is
original code of this repository, not derived from qsim.

## cuQuantum benchmarks (not vendored)

NVIDIA's cuquantum-benchmarks suite is not part of this repository. It is
fetched on demand into the git-ignored `vendor/cuQuantum/` directory, following
the recipe in `NOTES_benchmarks.md` §0 (a clone of
https://github.com/NVIDIA/cuQuantum at v24.08.0; Copyright (c) 2021-2024
NVIDIA CORPORATION & AFFILIATES, BSD-3-Clause). Its license text ships inside
the clone at `vendor/cuQuantum/benchmarks/LICENSE`; since NVIDIA's sources are
never committed or redistributed here, this repository carries no copy of it.
