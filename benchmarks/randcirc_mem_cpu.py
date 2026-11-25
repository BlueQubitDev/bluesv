"""Peak-HOST-RAM (and wall-clock) sweep: the ``bluesv`` NumPy reference model
(``bluesv.ref``), the C++ CPU engine (``bluesv.cpu.CpuStateVec``, AVX-512 or
AVX2+FMA instance chosen at import, ADR 0005) — both
driven through ``CirqRunner.compile``'s lowering plus ``bluesv.fusion`` —
vs qsim's CPU backend
(``qsimcirq.QSimSimulator``, ``max_fused_gate_size=4``), on the same random
U3 + brickwork-CZ circuits as ``benchmarks/randcirc_mem_bluesv_vs_qsim.py``.

    PYTHONPATH=src:. python benchmarks/randcirc_mem_cpu.py \
        --out benchmarks/data/randcirc_mem_cpu.json

**What is actually being measured.**  bluesv has no production CPU path:
``CirqRunner`` is GPU-only (``src/bluesv/cirqsim.py`` imports cupy at module
level, and ``ngpus`` picks how many devices, never zero).  The only CPU
state-vector code in the tree is :mod:`bluesv.ref`, the pure-NumPy reference
model that the differential test suite uses as the oracle for the GPU
kernels.  That is what runs here, driven exactly the way the CPU correctness
checks in docs/RESULTS_bluesv_vs_qsimcusv_memory_gpu.md drove it: the circuit is
lowered to ``(matrix, targets, controls, control_values)`` records with
``CirqRunner.compile``'s conventions (LineQubit index = SV index bit,
``targets`` = ``op.qubits`` reversed), fused by :mod:`bluesv.fusion` at the
same cap of 4, and each record becomes one ``bluesv.ref.apply_matrix`` call.
So the bluesv-ref numbers characterize the reference model, not a tuned CPU
simulator -- expect it to be slow and memory-hungry (``apply_matrix`` builds
an int64 index array over all 2**n amplitudes and gathers the state into a
complex128 accumulation buffer per call).

``bluesv-cpu`` is the real CPU engine that grew out of this sweep's numbers
(docs/decisions/0003-cpu-numba-avx.md): the identical lowering+fusion records applied by
``bluesv.cpu.CpuStateVec``'s in-place C++ kernels (``src/bluesv/cpu/native``,
ADR 0004; AVX-512 or AVX2 instance per ADR 0005) instead of ``ref``, so
the three backends differ only in the engine under the same circuit.

The headline question is the same as the GPU sweep's: does a simulator hold
exactly **one** state vector?  ``2**n * amp_bytes`` is the floor;
``ratio`` ~1 means one vector, ~2+ means double-buffering or a host result
copy.  For qsim-cpu note that ``simulate_into_1d_array`` hands back a NumPy
copy of the state, and on CPU that copy lives in the *same* RAM as the
simulator's own vector -- unlike the GPU sweep, where the host copy is
invisible to the device-memory ruler -- so ~2.0 is the expected floor-honest
answer for qsim here, and the number to compare bluesv's future CPU path
against.

**Measurement.**  Peak host memory is the process RSS
(``psutil.Process().memory_info().rss``) polled by a thread every
millisecond, mirroring the GPU script's ``DeviceMemoryPeak``; the baseline is
taken right before simulator setup and subtracted.
``resource.getrusage(RUSAGE_SELF).ru_maxrss`` is recorded as a cross-check
(``ru_maxrss_bytes``; note it can only ever grow within a process, which is
why per-point fork isolation matters twice over here).

**Isolation.**  Every (backend, dtype, n, depth) point runs in its own
``fork()``ed child (the harness is imported from the GPU script), so one
backend's allocator, arena growth, or ru_maxrss high-water mark can never
colour another's number.  The circuit is built once per ``n`` in the parent
and inherited copy-on-write.

**Precision.**  qsimcirq is single-precision only (complex64 hardcoded), so
the default sweep is complex64 vs complex64.  ``bluesv.ref`` genuinely
supports both complex64 and complex128 state vectors (it always *accumulates*
in complex128 internally regardless -- that shows up in its overhead, not its
``theoretical_bytes``, which uses the actual SV dtype).  Ask for both with
``--dtypes complex64 complex128``; qsim complex128 points are recorded with
``status="skipped"`` like in the GPU sweep.

``--ref-max-nqubits`` caps bluesv-ref's n without shrinking qsim's range
(points above the cap are recorded as ``status="skipped"``): the reference
model is O(100x) slower than qsim, so the two backends earn different
ceilings under one wall-clock budget.

**Threads and ISA.**  ``--threads T1 T2 ...`` (default: ``os.cpu_count()``)
adds a thread-count axis to the sweep: each point is run once per T, with
the count pinned child-side (``BLUESV_CPU_THREADS`` + ``_native.set_num_threads``
for bluesv-cpu, ``QSimOptions(cpu_threads=T)`` for qsim-cpu).
``--bluesv-isa avx2|avx512`` sets ``BLUESV_CPU_ISA`` in the child before
``bluesv.cpu`` is imported (ADR 0005 §4); ``--qsim-kernel avx2|avx512``
stubs ``qsimcirq.qsim_decide.detect_instructions`` before ``import qsimcirq``,
which is the only way to choose qsim's kernel (it is an import-time decision;
see benchmarks/spike_cpu_avx2/e2e_qsim.py).  Every result record carries
``threads`` (int) and ``isa`` (str, what actually ran: ``bluesv.cpu.engine.ISA``
for bluesv-cpu, the ``qsim_<isa>`` module suffix for qsim-cpu, ``"numpy"``
for bluesv-ref); a forced ISA that does not match is a hard failure.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import threading
import time

import numpy as np
import psutil

from benchmarks.randcirc_mem_bluesv_vs_qsim import (
    AMP_BYTES,
    build_random_circuit,
    count_ops,
    fork_run,
    gib,
    slice_depth,
)

NP_DTYPE = {"complex64": np.complex64, "complex128": np.complex128}

#: same fusion cap as CirqRunner's single-GPU default and qsim's default
FUSION_MAX_QUBITS = 4


# --------------------------------------------------------------------------
# host memory accounting (child side)
# --------------------------------------------------------------------------

class HostMemoryPeak:
    """Poll this process's RSS from a thread; report the peak.

    The CPU analogue of the GPU script's ``DeviceMemoryPeak``: process-wide
    rather than allocator-specific on purpose, so it sees NumPy's buffers,
    qsim's C++ ``new[]`` state, and glibc arena growth on one ruler.
    """

    def __init__(self, interval=0.001):
        self.interval = interval
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._thread = None
        self.baseline = 0
        self.peak = 0

    def _rss(self):
        return self._proc.memory_info().rss

    def _loop(self):
        while not self._stop.is_set():
            rss = self._rss()
            if rss > self.peak:
                self.peak = rss
            self._stop.wait(self.interval)

    def start(self):
        self.baseline = self._rss()
        self.peak = self.baseline
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.peak = max(self.peak, self._rss())
        return self.peak


def ru_maxrss_bytes():
    """The kernel's own high-water mark for this process (KiB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


# --------------------------------------------------------------------------
# ISA / thread pinning (child side, before the engine modules are imported)
# --------------------------------------------------------------------------

#: qsim_decide.detect_instructions() codes (qsimcirq/__init__.py)
_QSIM_DECIDE_CODE = {"avx512": 0, "avx2": 1}


def pin_child(threads, bluesv_isa="auto", qsim_kernel="auto"):
    """Pin the thread count and (optionally) the ISA for whichever engine
    this child goes on to import.  Must run before ``bluesv.cpu`` and
    ``qsimcirq`` are imported: both decide their kernel instance at import.
    """
    for mod in ("bluesv.cpu", "bluesv.cpu._native", "qsimcirq"):
        if mod in sys.modules:
            raise RuntimeError(f"pin_child: {mod} already imported in this "
                               "process; the ISA/thread pin would be a no-op")
    os.environ["BLUESV_CPU_THREADS"] = str(int(threads))
    if bluesv_isa != "auto":
        os.environ["BLUESV_CPU_ISA"] = bluesv_isa
    else:
        os.environ.pop("BLUESV_CPU_ISA", None)
    if qsim_kernel != "auto":
        import types
        stub = types.ModuleType("qsimcirq.qsim_decide")
        code = _QSIM_DECIDE_CODE[qsim_kernel]
        stub.detect_instructions = lambda: code   # 0=avx512 1=avx2 2=sse
        stub.detect_gpu = lambda: -1
        stub.detect_custatevec = lambda: -1
        sys.modules["qsimcirq.qsim_decide"] = stub


def qsim_isa():
    """The kernel instance qsimcirq bound at import, as ``"avx512"``,
    ``"avx2"``, ``"sse"`` or ``"basic"`` (from ``qsimcirq.qsim.__name__``,
    e.g. ``qsimcirq.qsim_avx2``)."""
    import qsimcirq
    import qsimcirq.qsim_simulator as _qs
    name = qsimcirq.qsim.__name__
    if _qs.qsim.__name__ != name:
        raise RuntimeError(f"qsim_simulator sees {_qs.qsim.__name__}, "
                           f"package sees {name}")
    return name.rsplit("qsim_", 1)[-1]


def assert_isa(backend, isa, bluesv_isa, qsim_kernel):
    want = {"bluesv-cpu": bluesv_isa, "qsim-cpu": qsim_kernel}.get(backend,
                                                                   "auto")
    if want != "auto" and isa != want:
        raise RuntimeError(f"{backend}: forced ISA {want!r} but the engine "
                           f"reports {isa!r}")


# --------------------------------------------------------------------------
# the two backends (child side)
# --------------------------------------------------------------------------

def state_vector_to_cirq(sv, nqubits):
    """Reorder a bluesv state vector into Cirq's big-endian qubit layout.

    Same function as ``bluesv.cirqsim.state_vector_to_cirq``, restated here
    because importing that module imports cupy.
    """
    return np.asarray(sv).reshape((2,) * nqubits).transpose(
        tuple(range(nqubits - 1, -1, -1))).reshape(-1)


def lower_circuit(circuit, nqubits, dtype):
    """``CirqRunner.compile``'s lowering (src/bluesv/cirqsim.py), minus the GPU.

    Same records, same conventions: LineQubit index = SV index bit,
    ``targets`` is ``op.qubits`` reversed (cirq puts qubit 0 in the most
    significant matrix index bit, bluesv puts ``targets[0]`` in the least),
    then :func:`bluesv.fusion.fuse` at the shared cap.  The sweep's circuits
    contain only 1q MatrixGates and CZ, so the controlled-operation and
    measurement branches of ``compile`` are not needed here.
    """
    import cirq
    from bluesv.fusion import fuse

    qubits = sorted(circuit.all_qubits())
    if all(isinstance(q, cirq.LineQubit) for q in qubits):
        qmap = {q: int(q.x) for q in qubits}
    else:
        qmap = {q: i for i, q in enumerate(qubits)}
    if qmap and max(qmap.values()) >= nqubits:
        raise ValueError("circuit has more qubits than the runner")

    ops = []
    for op in circuit.all_operations():
        if isinstance(op.gate, cirq.MeasurementGate):
            continue
        u = np.ascontiguousarray(cirq.unitary(op), dtype=dtype)
        targets = [qmap[q] for q in reversed(op.qubits)]
        ops.append((u.reshape(-1), targets, [], []))
    return fuse(ops, nqubits, FUSION_MAX_QUBITS, dtype=dtype)


def run_bluesv_ref(circuit, n, dtype, repeats, want_state=False,
                   threads=None):
    from bluesv import ref

    np_dtype = NP_DTYPE[dtype]
    mon = HostMemoryPeak()
    mon.start()

    t0 = time.perf_counter()
    ops = lower_circuit(circuit, n, np_dtype)
    compile_s = time.perf_counter() - t0

    sv = np.empty(1 << n, dtype=np_dtype)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        ref.initialize_state_vector(sv, n, ref.StateVectorType.ZERO)
        for matrix, targets, controls, values in ops:
            ref.apply_matrix(sv, n, matrix, layout=ref.MatrixLayout.ROW,
                             targets=targets, controls=controls,
                             control_bit_values=values or None)
        times.append(time.perf_counter() - t0)

    state = state_vector_to_cirq(sv, n).copy() if want_state else None
    peak = mon.stop()
    return dict(peak_rss_bytes=peak, baseline_rss_bytes=mon.baseline,
                ru_maxrss_bytes=ru_maxrss_bytes(), compile_s=compile_s,
                ncalls=len(ops), times_s=times, isa="numpy",
                threads=threads if threads is not None else os.cpu_count()
                ), state


def run_bluesv_cpu(circuit, n, dtype, repeats, want_state=False,
                   threads=None):
    """Same lowering+fusion as ``run_bluesv_ref``, but the fused records go
    through the C++ engine (``bluesv.cpu.CpuStateVec``, whichever ISA
    instance imported) instead of
    the reference model.  Runs strictly child-side, like the other backends;
    the extension is AOT-compiled, so nothing needs warming before the RSS
    baseline is taken.
    """
    from bluesv import ref
    from bluesv.cpu import CpuStateVec
    from bluesv.cpu import engine as cpu_engine

    native = cpu_engine.NATIVE
    if threads is None:
        threads = native.num_threads()     # BLUESV_CPU_THREADS or hw count
    else:
        native.set_num_threads(int(threads))
    if native.num_threads() != int(threads):
        raise RuntimeError(f"bluesv.cpu: asked for {threads} threads, pool "
                           f"reports {native.num_threads()}")
    isa = cpu_engine.ISA

    np_dtype = NP_DTYPE[dtype]
    engine = CpuStateVec()
    mon = HostMemoryPeak()
    mon.start()

    t0 = time.perf_counter()
    ops = lower_circuit(circuit, n, np_dtype)
    compile_s = time.perf_counter() - t0

    sv = np.empty(1 << n, dtype=np_dtype)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        engine.initialize_state_vector(sv, n, ref.StateVectorType.ZERO)
        engine.apply_records(sv, n, ops)
        times.append(time.perf_counter() - t0)

    state = state_vector_to_cirq(sv, n).copy() if want_state else None
    peak = mon.stop()
    return dict(peak_rss_bytes=peak, baseline_rss_bytes=mon.baseline,
                ru_maxrss_bytes=ru_maxrss_bytes(), compile_s=compile_s,
                ncalls=len(ops), times_s=times, isa=isa,
                threads=int(threads)), state


def run_qsim_cpu(circuit, n, dtype, repeats, want_state=False,
                 threads=None):
    if dtype != "complex64":
        raise RuntimeError(
            "qsimcirq is single-precision only: qsim_simulator.py hardcodes "
            "np.complex64 / np.float32 for state vectors")
    import qsimcirq

    if threads is None:
        threads = os.cpu_count()
    threads = int(threads)
    isa = qsim_isa()
    mon = HostMemoryPeak()
    mon.start()

    sim = qsimcirq.QSimSimulator(qsimcirq.QSimOptions(
        max_fused_gate_size=4, cpu_threads=threads))

    times = []
    state = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        # simulate_into_1d_array skips the StateVectorTrialResult wrapper,
        # leaving one bare complex64 host copy of the state (which, on CPU,
        # still counts on this ruler -- see the module docstring).
        out = sim.simulate_into_1d_array(circuit)
        times.append(time.perf_counter() - t0)
        sv = np.asarray(out[1])
        if want_state and state is None:
            state = sv.copy()
        del out, sv

    peak = mon.stop()
    return dict(peak_rss_bytes=peak, baseline_rss_bytes=mon.baseline,
                ru_maxrss_bytes=ru_maxrss_bytes(), compile_s=None,
                ncalls=None, times_s=times, qsim_cpu_threads=threads,
                isa=isa, threads=threads), state


RUNNERS = {"bluesv-ref": run_bluesv_ref, "bluesv-cpu": run_bluesv_cpu,
           "qsim-cpu": run_qsim_cpu}


def run_point(backend, dtype, n, depth, circuit, repeats,
              threads=None, bluesv_isa="auto", qsim_kernel="auto"):
    """Child-side body: one measured point, returned as a JSON-able dict."""
    if threads is None:
        threads = os.cpu_count()
    pin_child(threads, bluesv_isa, qsim_kernel)
    rec = dict(backend=backend, dtype=dtype, nqubits=n, depth=depth,
               nops=count_ops(circuit),
               theoretical_bytes=(1 << n) * AMP_BYTES[dtype])
    t0 = time.perf_counter()
    out, _ = RUNNERS[backend](circuit, n, dtype, repeats, threads=threads)
    rec.update(out)
    assert_isa(backend, rec["isa"], bluesv_isa, qsim_kernel)
    rec["status"] = "ok"
    rec["total_s"] = time.perf_counter() - t0
    rec["peak_alloc_bytes"] = rec["peak_rss_bytes"] - rec["baseline_rss_bytes"]
    rec["overhead_bytes"] = rec["peak_alloc_bytes"] - rec["theoretical_bytes"]
    rec["ratio"] = rec["peak_alloc_bytes"] / rec["theoretical_bytes"]
    rec["best_s"] = min(rec["times_s"])
    return rec


# --------------------------------------------------------------------------
# correctness check
# --------------------------------------------------------------------------

def correctness_child(n, depth, circuit, dtype, backend="bluesv-ref",
                      threads=None, bluesv_isa="auto", qsim_kernel="auto"):
    """Fidelity of a bluesv backend's state against qsim-cpu's, both in Cirq
    qubit order.  Same math as the GPU script's check."""
    if threads is None:
        threads = os.cpu_count()
    pin_child(threads, bluesv_isa, qsim_kernel)
    b_out, blue = RUNNERS[backend](circuit, n, dtype, 1, want_state=True,
                                   threads=threads)
    q_out, qs = RUNNERS["qsim-cpu"](circuit, n, "complex64", 1,
                                    want_state=True, threads=threads)
    assert_isa(backend, b_out["isa"], bluesv_isa, qsim_kernel)
    assert_isa("qsim-cpu", q_out["isa"], bluesv_isa, qsim_kernel)
    blue = np.asarray(blue, dtype=np.complex128)
    qs = np.asarray(qs, dtype=np.complex128)
    ov = np.vdot(qs, blue)
    fid = float(abs(ov) ** 2 / (np.vdot(blue, blue).real * np.vdot(qs, qs).real))
    phase = ov / abs(ov)
    aligned = blue * np.conj(phase)
    return dict(status="ok", nqubits=n, depth=depth, bluesv_dtype=dtype,
                bluesv_backend=backend, bluesv_isa=b_out["isa"],
                qsim_isa=q_out["isa"], threads=int(threads), fidelity=fid,
                max_abs_delta=float(np.abs(aligned - qs).max()),
                max_abs_amp=float(np.abs(qs).max()),
                bluesv_norm=float(np.vdot(blue, blue).real),
                qsim_norm=float(np.vdot(qs, qs).real),
                global_phase_rad=float(np.angle(phase)))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def preflight_child():
    """Report what this box will actually give the sweep."""
    import cirq
    import qsimcirq

    mem = {}
    with open("/proc/meminfo") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                mem[key] = int(rest.split()[0]) * 1024
    return dict(status="ok", cpu_count=os.cpu_count(),
                mem_total_bytes=mem.get("MemTotal"),
                mem_available_bytes=mem.get("MemAvailable"),
                numpy_version=np.__version__,
                cirq_version=cirq.__version__,
                qsimcirq_version=qsimcirq.__version__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nqubits", type=int, nargs="+",
                    default=[10, 14, 18, 22, 26, 28, 30])
    ap.add_argument("--depths", type=int, nargs="+", default=[10, 30])
    ap.add_argument("--backends", nargs="+",
                    default=["bluesv-ref", "bluesv-cpu", "qsim-cpu"])
    ap.add_argument("--dtypes", nargs="+", default=["complex64"])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--threads", type=int, nargs="+",
                    default=[os.cpu_count()],
                    help="thread counts to sweep (bluesv-cpu: "
                         "BLUESV_CPU_THREADS/_native.set_num_threads; "
                         "qsim-cpu: QSimOptions.cpu_threads)")
    ap.add_argument("--bluesv-isa", choices=["auto", "avx512", "avx2"],
                    default="auto",
                    help="force bluesv.cpu's kernel instance "
                         "(BLUESV_CPU_ISA in the child, ADR 0005)")
    ap.add_argument("--qsim-kernel", choices=["auto", "avx512", "avx2"],
                    default="auto",
                    help="force qsimcirq's kernel by stubbing "
                         "qsim_decide.detect_instructions before import")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--ref-max-nqubits", type=int, default=None,
                    help="skip bluesv-ref above this n (the reference model "
                         "is much slower than qsim; see module docstring)")
    ap.add_argument("--check-nqubits", type=int, default=10)
    ap.add_argument("--check-depth", type=int, default=10)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--out", default="benchmarks/data/randcirc_mem_cpu.json")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    t0 = time.perf_counter()
    import cirq                                    # noqa: F401
    print(f"[setup] import cirq: {time.perf_counter()-t0:.1f} s", flush=True)

    pre = fork_run(preflight_child, (), 300)
    if pre.get("status") != "ok":
        print(f"[preflight] {pre.get('error')}", file=sys.stderr, flush=True)
        return 2
    print(f"[preflight] {pre['cpu_count']} CPUs, "
          f"{gib(pre['mem_total_bytes']):.1f} GiB RAM "
          f"({gib(pre['mem_available_bytes']):.1f} available), "
          f"cirq {pre['cirq_version']}, qsimcirq {pre['qsimcirq_version']}; "
          f"threads {args.threads}, bluesv-isa {args.bluesv_isa}, "
          f"qsim-kernel {args.qsim_kernel}",
          flush=True)

    results, checks = [], []

    def flush():
        with open(args.out, "w") as fh:
            json.dump(dict(machine=pre, config=vars(args),
                           checks=checks, results=results), fh, indent=1)

    if not args.no_check:
        cn, cd = args.check_nqubits, args.check_depth
        circ = build_random_circuit(cn, cd, args.seed)
        for backend in [b for b in args.backends if b != "qsim-cpu"]:
            for dt in args.dtypes:
                rec = fork_run(correctness_child,
                               (cn, cd, circ, dt, backend, args.threads[0],
                                args.bluesv_isa, args.qsim_kernel),
                               args.timeout)
                checks.append(rec)
                print(f"[check] n={cn} d={cd} {backend}/{dt} "
                      f"({rec.get('bluesv_isa')}) vs qsim-cpu/complex64 "
                      f"({rec.get('qsim_isa')}): "
                      f"{rec.get('status')} fidelity="
                      f"{rec.get('fidelity', float('nan')):.12f} "
                      f"max|delta|={rec.get('max_abs_delta', float('nan')):.3e}",
                      flush=True)
        flush()

    for n in args.nqubits:
        t0 = time.perf_counter()
        deep = build_random_circuit(n, max(args.depths), args.seed)
        print(f"[build] n={n} depth={max(args.depths)}: "
              f"{time.perf_counter()-t0:.1f} s", flush=True)
        for depth in args.depths:
            circuit = slice_depth(deep, depth)
            for threads in args.threads:
              for backend in args.backends:
                for dtype in args.dtypes:
                    tag = f"{backend}/{dtype} n={n} d={depth} t={threads}"
                    if backend == "qsim-cpu" and dtype != "complex64":
                        rec = dict(backend=backend, dtype=dtype, nqubits=n,
                                   depth=depth, threads=threads, isa=None,
                                   status="skipped",
                                   reason="qsimcirq is single-precision only "
                                          "(np.complex64 hardcoded in "
                                          "qsim_simulator.py)")
                        results.append(rec)
                        print(f"[skip ] {tag}: {rec['reason'][:60]}...",
                              flush=True)
                        continue
                    if (backend == "bluesv-ref"
                            and args.ref_max_nqubits is not None
                            and n > args.ref_max_nqubits):
                        rec = dict(backend=backend, dtype=dtype, nqubits=n,
                                   depth=depth, threads=threads, isa=None,
                                   status="skipped",
                                   reason="above --ref-max-nqubits="
                                          f"{args.ref_max_nqubits}: the NumPy "
                                          "reference model's per-gate cost "
                                          "makes larger n impractical")
                        results.append(rec)
                        print(f"[skip ] {tag}: {rec['reason'][:60]}...",
                              flush=True)
                        continue
                    t0 = time.perf_counter()
                    rec = fork_run(run_point,
                                   (backend, dtype, n, depth, circuit,
                                    args.repeats, threads, args.bluesv_isa,
                                    args.qsim_kernel), args.timeout)
                    results.append(rec)
                    if rec.get("status") == "ok":
                        print(f"[ok   ] {tag} [{rec['isa']}]: peak "
                              f"{gib(rec['peak_alloc_bytes']):.3f} GiB "
                              f"(theory {gib(rec['theoretical_bytes']):.3f}, "
                              f"ratio {rec['ratio']:.4f}, "
                              f"ru_maxrss {gib(rec['ru_maxrss_bytes']):.3f}), "
                              f"best {rec['best_s']:.3f} s "
                              f"[{time.perf_counter()-t0:.0f} s wall]",
                              flush=True)
                    else:
                        print(f"[FAIL ] {tag}: {rec.get('status')} "
                              f"{str(rec.get('error'))[:200]}", flush=True)
                    flush()
        del deep

    flush()
    print(f"\n[done] {len(results)} points -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
