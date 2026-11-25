"""Peak-GPU-memory (and wall-clock) sweep: ``bluesv`` on 2 GPUs
(``CirqRunner(ngpus=2)``) vs qsim's NGC multi-GPU backend
(``QSimOptions(gpu_mode=2)``, i.e. cuStateVec across devices 0 and 1), on
random U3 + brickwork-CZ circuits.

    PYTHONPATH=src:. python benchmarks/randcirc_mem_bluesv_vs_qsim.py \
        --out benchmarks/data/randcirc_mem_2gpu.json

The question this answers is *not* speed -- it is whether a simulator holds
exactly **one** state vector across the devices.  ``2**n * 8`` bytes
(complex64) summed over both GPUs -- half per device -- is the floor; anything that ping-pongs between two buffers, keeps a
device-side copy of the result around, or stages whole sub-vectors during the
inter-GPU exchange shows up here as a 2x line on a log-log plot and as a
``ratio`` of ~2.0 in the JSON.  That is the property that decides the largest
circuit a box can run at all, so it is the headline metric and wall time is
the footnote.

**Measurement.**  Peak device memory is ``total - free`` from
``cudaMemGetInfo``, polled *on every GPU* by a thread every millisecond for
the whole run.  That is the *device-wide* number, so it sees every allocator:
CuPy's pools (what bluesv uses), plain ``cudaMalloc`` (what qsim's multi-GPU
backend uses), and the CUDA contexts themselves.  A per-device baseline is
taken right after context creation and subtracted; ``peak_alloc_bytes`` is
the sum over devices of what the simulation added on top of idle contexts,
with the per-device breakdown kept in ``peak_alloc_bytes_per_gpu``.  For
bluesv the CuPy pools' own totals are recorded as a cross-check.

**Isolation.**  Every (backend, dtype, n, depth) point runs in its own child
process, so one backend's allocator can never colour another's number.  The
children are ``fork()``ed from a parent that has imported cirq but has *not*
touched CUDA -- CUDA is initialized for the first time inside each child, on
both devices, which is what makes the baselines meaningful.  (The fork is
worth the care: ``import cirq`` costs ~185 s on this box, and paying it 80+
times would dominate the run.)  The circuit is built once per ``n`` in the
parent and inherited copy-on-write, so every backend sees bit-for-bit the
same gate list.  Every record carries the child's ``pid`` so the log and the
JSON can prove the points really were separate processes.

**Device selection.**  Neither backend takes a device list: both use CUDA
devices ``0..ngpus-1`` *as enumerated by the runtime*, so pick the physical
GPUs with ``CUDA_VISIBLE_DEVICES`` (e.g. ``CUDA_VISIBLE_DEVICES=0,1`` for the
NVLink pair on a 4-GPU box) and pin enumeration to ``nvidia-smi`` order with
``CUDA_DEVICE_ORDER=PCI_BUS_ID``.  The script never overrides either variable;
``machine.p2p`` / ``machine.nvidia_smi_topo`` in the JSON record what topology
the visible devices actually had.

**Precision.**  complex64 vs complex64: qsimcirq is single-precision only --
``qsim_simulator.py`` hardcodes ``np.complex64`` / ``np.float32`` -- so the
default sweep runs both backends at complex64.  bluesv also supports
complex128 (``CirqRunner(precision=)``; the multi-GPU path takes the same
dtype table); ask for it with ``--dtypes complex64 complex128``, and the qsim
complex128 points are then recorded with ``status="skipped"`` and the reason,
rather than silently omitted.

Both simulators fuse at their own default cap of 4 (bluesv's ``CirqRunner``
default, qsim's ``max_fused_gate_size``), i.e. this is the end-to-end
comparison, the same framing as ``benchmarks/qaoa_vs_qsim.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import signal
import sys
import tempfile
import threading
import time
import traceback

import numpy as np

#: both backends split the state vector over this many devices
NGPUS = 2

# --------------------------------------------------------------------------
# circuit
# --------------------------------------------------------------------------

#: one "depth unit" is a U3 layer plus an entangler layer, i.e. two moments
MOMENTS_PER_DEPTH = 2


def _u3(theta, phi, lam):
    """The QASM ``u3`` matrix -- an arbitrary SU(2) element with its phase."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -np.exp(1j * lam) * s],
                     [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]],
                    dtype=np.complex128)


def build_random_circuit(nqubits, depth, seed=1234):
    """``depth`` x (U3 on every qubit + a brickwork CZ layer).

    Returns a circuit whose moments are ``[u3, cz, u3, cz, ...]``, so the
    depth-d circuit is exactly the first ``2*d`` moments of a deeper one built
    with the same seed -- the sweep builds the deepest circuit per ``n`` once
    and slices it.

    Moments are packed by hand: ``cirq.Circuit(ops)`` uses EARLIEST insertion,
    which is O(nops * depth) and takes minutes at n=30, d=100.
    """
    import cirq

    rng = np.random.default_rng(seed)
    q = cirq.LineQubit.range(nqubits)
    moments = []
    for d in range(depth):
        angles = rng.uniform(0, 2 * np.pi, size=(nqubits, 3))
        moments.append(cirq.Moment(
            # unitary_check=False: these are u3 matrices by construction, and
            # cirq's check is a 2x2 matmul per gate over ~6e3 gates.
            cirq.MatrixGate(_u3(*angles[i]), unitary_check=False).on(q[i])
            for i in range(nqubits)))
        off = d % 2
        moments.append(cirq.Moment(
            cirq.CZ(q[i], q[i + 1])
            for i in range(off, nqubits - 1, 2)))
    return cirq.Circuit(moments)


def slice_depth(circuit, depth):
    import cirq
    return cirq.Circuit(circuit[:MOMENTS_PER_DEPTH * depth])


def count_ops(circuit):
    return sum(len(m.operations) for m in circuit)


# --------------------------------------------------------------------------
# device memory accounting (child side)
# --------------------------------------------------------------------------

class DeviceMemoryPeak:
    """Poll ``cudaMemGetInfo`` on every GPU from a thread; report per-device
    peak usage as lists indexed by device.

    Device-wide rather than allocator-specific on purpose: qsim's multi-GPU
    backend allocates with ``cudaMalloc`` behind C++, which no CuPy statistic
    can see, and the whole point of the experiment is to compare the two
    backends on one ruler.
    """

    def __init__(self, ndev=None, interval=0.001):
        ndev = NGPUS if ndev is None else ndev
        self.ndev = ndev
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.total = [0] * ndev
        self.baseline = [0] * ndev
        self.peak = [0] * ndev
        #: ``repr`` of the first exception ``memGetInfo`` raised (a poisoned
        #: context after an async CUDA error), or None; the loop stops on it
        #: instead of dying with a traceback that buries the primary error.
        self.error = None

    def _used(self):
        import cupy as cp
        used, total = [], []
        for d in range(self.ndev):
            with cp.cuda.Device(d):
                free, tot = cp.cuda.runtime.memGetInfo()
            used.append(tot - free)
            total.append(tot)
        return used, total

    def _loop(self):
        while not self._stop.is_set():
            try:
                used, _ = self._used()
            except Exception as exc:               # noqa: BLE001
                # cupy.cuda.runtime.CUDARuntimeError once the context is dead
                # (cudaErrorIllegalAddress is sticky), or anything else: keep
                # the peaks seen so far and get out quietly.
                self.error = repr(exc)
                return
            for d in range(self.ndev):
                if used[d] > self.peak[d]:
                    self.peak[d] = used[d]
            self._stop.wait(self.interval)

    def start(self):
        self.baseline, self.total = self._used()
        self.peak = list(self.baseline)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop polling and return the per-device peaks.  Never raises: a
        failing final ``memGetInfo`` is recorded in ``error`` instead, so a
        ``finally:`` that calls this cannot mask the exception in flight."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        try:
            used, _ = self._used()
        except Exception as exc:               # noqa: BLE001
            if self.error is None:
                self.error = repr(exc)
            return self.peak
        self.peak = [max(p, u) for p, u in zip(self.peak, used)]
        return self.peak


def _init_cuda():
    """Create a CUDA context on every device; return per-device (free, total)."""
    import cupy as cp
    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev < NGPUS:
        raise RuntimeError(f"need {NGPUS} CUDA devices, found {ndev}")
    info = []
    for d in range(NGPUS):
        with cp.cuda.Device(d):
            warm = cp.empty(1, dtype=cp.uint8)   # forces context + pool creation
            cp.cuda.Device(d).synchronize()
            del warm
            cp.get_default_memory_pool().free_all_blocks()
            info.append(cp.cuda.runtime.memGetInfo())
    return info


def capture_fd1(fn):
    """Call ``fn`` with fd 1 redirected; return ``(result, text)``.

    qsim prints its timings from C++, bypassing ``sys.stdout``.
    """
    sys.stdout.flush()
    saved = os.dup(1)
    with tempfile.TemporaryFile("w+b") as tmp:
        try:
            os.dup2(tmp.fileno(), 1)
            out = fn()
        finally:
            os.dup2(saved, 1)
            os.close(saved)
        tmp.seek(0)
        return out, tmp.read().decode("utf-8", "replace")


# --------------------------------------------------------------------------
# the two backends (child side)
# --------------------------------------------------------------------------

AMP_BYTES = {"complex64": 8, "complex128": 16}
BLUESV_PRECISION = {"complex64": "single", "complex128": "double"}

#: attribute-name prefixes of the multi-GPU engine's attribution counters
ENGINE_STAT_PREFIXES = ("swap_", "gate_")


def _jsonable(v):
    """Coerce a value to something ``json.dumps`` accepts, ``str()`` as a
    last resort (numpy scalars, enums, dtypes)."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return str(v)


def engine_stats(eng):
    """Every counter the multi-GPU engine exposes, copied generically.

    Recorded flat in the point record (``swap_calls``, ``swap_pairs``,
    ``swap_s``, ``gate_s``, ``swap_bytes``, ...): any public attribute
    whose name starts with a prefix in :data:`ENGINE_STAT_PREFIXES` -- so
    counters split by bit class (``swap_s_peer`` / ``swap_s_host`` and their
    byte counters) flow through without a harness edit -- plus the contents
    of a ``stats`` attribute if the engine grows one (dict or zero-arg
    callable), plus ``topology`` when the engine carries one.
    """
    out = {}
    for k, v in vars(eng).items():
        if k.startswith(ENGINE_STAT_PREFIXES):
            out[k] = _jsonable(v)
    st = getattr(eng, "stats", None)
    if callable(st):
        st = st()
    if isinstance(st, dict):
        out.update({str(k): _jsonable(v) for k, v in st.items()})
    topo = getattr(eng, "topology", None)
    if topo is not None:
        out["topology"] = _jsonable(topo)
    return out


def run_bluesv(circuit, n, dtype, repeats, want_state=False, warmup=1):
    import cupy as cp
    from bluesv.cirqsim import CirqRunner

    _init_cuda()
    mon = DeviceMemoryPeak()
    mon.start()
    runner = None
    try:
        runner = CirqRunner(n, precision=BLUESV_PRECISION[dtype], ngpus=NGPUS)
        t0 = time.perf_counter()
        runner.compile(circuit)
        compile_s = time.perf_counter() - t0
        ncalls = len(runner.ops)

        def sync_all():
            for d in range(NGPUS):
                cp.cuda.Device(d).synchronize()

        # Untimed warm-up applies: the first kernel use in a fresh process
        # pays the NVRTC build + per-device module load (~65 s on the 4x
        # box), which must not land in
        # times_s.  Their wall times are kept in warmup_s for the record.
        warmup_s = []
        for _ in range(warmup):
            sync_all()
            t0 = time.perf_counter()
            runner.apply_all()
            sync_all()
            warmup_s.append(time.perf_counter() - t0)

        times = []
        swap_stats = None
        for _ in range(repeats):
            sync_all()
            t0 = time.perf_counter()
            runner.apply_all()
            sync_all()
            times.append(time.perf_counter() - t0)
            # M5a attribution counters, kept from the best (fastest) repeat
            eng = getattr(runner, "_multi", None)
            if eng is not None and (swap_stats is None
                                    or times[-1] == min(times)):
                swap_stats = engine_stats(eng)

        # CuPy's default pool dispatches on the current device, so the
        # per-device numbers come from switching devices, not from separate
        # pool objects.
        pool = cp.get_default_memory_pool()
        pool_total, pool_used = [], []
        for d in range(NGPUS):
            with cp.cuda.Device(d):
                pool_total.append(pool.total_bytes())
                pool_used.append(pool.used_bytes())
        state = None
        if want_state:
            from bluesv.cirqsim import state_vector_to_cirq
            # ngpus>1: runner.sv is None; state_vector() gathers to the host
            state = state_vector_to_cirq(runner.state_vector(), n)
    finally:
        # always stop the poller (its thread would otherwise keep hitting a
        # poisoned context); neither call may replace the exception in flight
        peak = mon.stop()
        if runner is not None:
            try:
                runner.close()
            except Exception:                  # noqa: BLE001
                pass

    return dict(peak_used_bytes=peak, baseline_used_bytes=mon.baseline,
                total_device_bytes=mon.total, cupy_pool_total_bytes=pool_total,
                cupy_pool_used_bytes=pool_used, compile_s=compile_s,
                ncalls=ncalls, times_s=times, warmup_s=warmup_s,
                monitor_error=mon.error, **(swap_stats or {})), state


def run_qsim(circuit, n, dtype, repeats, want_state=False, warmup=1):
    if dtype != "complex64":
        raise RuntimeError(
            "qsimcirq is single-precision only: qsim_simulator.py hardcodes "
            "np.complex64 / np.float32 for state vectors, and the qsim/"
            "cuStateVec C++ backends are built for float only")
    import qsimcirq

    _init_cuda()
    mon = DeviceMemoryPeak()
    mon.start()
    try:
        # gpu_mode=N>1 selects the NGC multi-GPU backend on devices 0..N-1
        # (qsim_simulator.py expands the int to `tuple(range(N))`, n_subsvs=N)
        sim = qsimcirq.QSimSimulator(qsimcirq.QSimOptions(
            disable_gpu=False, gpu_mode=NGPUS, max_fused_gate_size=4,
            verbosity=2))

        warmup_s = []
        for _ in range(warmup):
            t0 = time.perf_counter()
            out, _ = capture_fd1(lambda: sim.simulate_into_1d_array(circuit))
            warmup_s.append(time.perf_counter() - t0)
            del out

        times, simu_times = [], []
        state = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            # simulate_into_1d_array skips the StateVectorTrialResult wrapper
            # (and the extra host copy it makes), leaving a bare complex64
            # host array.
            out, text = capture_fd1(
                lambda: sim.simulate_into_1d_array(circuit))
            times.append(time.perf_counter() - t0)
            m = re.search(r"simu time is ([0-9.e+-]+) seconds", text)
            simu_times.append(float(m.group(1)) if m else float("nan"))
            sv = np.asarray(out[1])
            if want_state and state is None:
                state = sv.copy()
            del out, sv
    finally:
        peak = mon.stop()

    return dict(peak_used_bytes=peak, baseline_used_bytes=mon.baseline,
                total_device_bytes=mon.total, cupy_pool_total_bytes=None,
                cupy_pool_used_bytes=None, compile_s=None,
                ncalls=None, times_s=times, warmup_s=warmup_s,
                qsim_simu_times_s=simu_times, monitor_error=mon.error), state


RUNNERS = {"bluesv": run_bluesv, "qsim-cusv": run_qsim}


def run_point(backend, dtype, n, depth, circuit, repeats, warmup=1):
    """Child-side body: one measured point, returned as a JSON-able dict."""
    rec = dict(backend=backend, dtype=dtype, nqubits=n, depth=depth,
               ngpus=NGPUS, nops=count_ops(circuit), repeats=repeats,
               warmup=warmup,
               theoretical_bytes=(1 << n) * AMP_BYTES[dtype])
    t0 = time.perf_counter()
    out, _ = RUNNERS[backend](circuit, n, dtype, repeats, warmup=warmup)
    rec.update(out)
    rec["status"] = "ok"
    rec["total_s"] = time.perf_counter() - t0
    # peak/baseline are per-device lists; the headline number is their sum,
    # compared against the whole-state theoretical (half of which lives on
    # each device, recorded as theoretical_bytes_per_gpu)
    rec["peak_alloc_bytes_per_gpu"] = [
        p - b for p, b in zip(rec["peak_used_bytes"],
                              rec["baseline_used_bytes"])]
    rec["peak_alloc_bytes"] = sum(rec["peak_alloc_bytes_per_gpu"])
    rec["theoretical_bytes_per_gpu"] = rec["theoretical_bytes"] // NGPUS
    rec["overhead_bytes"] = rec["peak_alloc_bytes"] - rec["theoretical_bytes"]
    rec["ratio"] = rec["peak_alloc_bytes"] / rec["theoretical_bytes"]
    rec["best_s"] = min(rec["times_s"])
    return rec


# --------------------------------------------------------------------------
# fork harness (parent side)
# --------------------------------------------------------------------------

def fork_run(fn, args, timeout, identity=None):
    """Run ``fn(*args)`` in a forked child; return its dict result.

    The parent must not have initialized CUDA; the child does, exclusively,
    which is what makes its ``cudaMemGetInfo`` baseline meaningful.

    ``identity`` (backend / dtype / nqubits / depth / ngpus ...) is merged
    into every record that does not come back from a successful ``fn`` --
    ``error``, ``timeout`` and ``crashed`` -- so failures are never anonymous.
    Every record also carries the child's ``pid``.
    """
    identity = dict(identity or {})
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:                                   # ---- child
        os.close(r)
        try:
            rec = fn(*args)
        except BaseException as exc:               # noqa: BLE001
            rec = dict(identity, status="error", error=repr(exc),
                       traceback=traceback.format_exc())
        rec["pid"] = os.getpid()
        try:
            os.write(w, json.dumps(rec).encode())
        finally:
            os.close(w)
            sys.stdout.flush()
            os._exit(0)

    os.close(w)                                    # ---- parent
    chunks, deadline = [], time.time() + timeout
    timed_out = False
    while True:
        left = deadline - time.time()
        if left <= 0:
            timed_out = True
            break
        ready, _, _ = select.select([r], [], [], min(left, 1.0))
        if not ready:
            continue
        buf = os.read(r, 1 << 20)
        if not buf:
            break
        chunks.append(buf)
    os.close(r)
    if timed_out:
        os.kill(pid, signal.SIGKILL)
    _, status = os.waitpid(pid, 0)
    blob = b"".join(chunks)
    if timed_out:
        return dict(identity, status="timeout", error=f"exceeded {timeout} s",
                    pid=pid)
    if not blob:
        return dict(identity, status="crashed", pid=pid,
                    error=f"child exit status {status} with no result "
                          f"(OOM kill?)")
    return json.loads(blob)


# --------------------------------------------------------------------------
# correctness check
# --------------------------------------------------------------------------

def correctness_child(n, depth, circuit, dtype):
    """Fidelity of bluesv's state against qsim's, both on 2 GPUs, both in
    Cirq qubit order."""
    _, blue = RUNNERS["bluesv"](circuit, n, dtype, 1, want_state=True,
                                warmup=0)
    _, qs = RUNNERS["qsim-cusv"](circuit, n, "complex64", 1, want_state=True,
                                 warmup=0)
    blue = np.asarray(blue, dtype=np.complex128)
    qs = np.asarray(qs, dtype=np.complex128)
    ov = np.vdot(qs, blue)
    fid = float(abs(ov) ** 2 / (np.vdot(blue, blue).real * np.vdot(qs, qs).real))
    # global phase is physically irrelevant but a matching one is evidence the
    # two op lists really are identical, not just equivalent up to phase
    phase = ov / abs(ov)
    aligned = blue * np.conj(phase)
    return dict(status="ok", nqubits=n, depth=depth, bluesv_dtype=dtype,
                ngpus=NGPUS, fidelity=fid,
                max_abs_delta=float(np.abs(aligned - qs).max()),
                max_abs_amp=float(np.abs(qs).max()),
                bluesv_norm=float(np.vdot(blue, blue).real),
                qsim_norm=float(np.vdot(qs, qs).real),
                global_phase_rad=float(np.angle(phase)))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def gib(x):
    return x / 2 ** 30


def _ngpus_type(s):
    v = int(s)
    if v < 2 or (v & (v - 1)) != 0:
        raise argparse.ArgumentTypeError(
            f"--ngpus must be a power of two >= 2, got {v}")
    return v


def p2p_matrix(ndev):
    """``cudaDeviceCanAccessPeer(i, j)`` for every ordered pair of visible
    devices, as a list of rows (``p2p[i][j]``); the diagonal is whatever the
    runtime says for a device and itself (False)."""
    import cupy as cp
    return [[bool(cp.cuda.runtime.deviceCanAccessPeer(i, j))
             for j in range(ndev)] for i in range(ndev)]


def nvidia_smi_topo():
    """``nvidia-smi topo -m`` as text, or None when it is unavailable."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True,
                             text=True, timeout=30)
    except Exception:                          # noqa: BLE001  (absent, hung)
        return None
    return out.stdout if out.returncode == 0 else None


def preflight_child():
    """Report the devices this box will actually give a CUDA process, and
    the topology among them (``p2p`` matrix, ``nvidia-smi topo -m``)."""
    import cupy as cp
    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev < NGPUS:
        return dict(status="error",
                    error=f"need {NGPUS} CUDA devices, found {ndev}")
    info = _init_cuda()
    gpus = []
    for d, (free, total) in enumerate(info):
        props = cp.cuda.runtime.getDeviceProperties(d)
        gpus.append(dict(device=d, name=props["name"].decode(),
                         total_bytes=total, free_bytes=free,
                         context_bytes=total - free,
                         sms=props["multiProcessorCount"],
                         compute_capability=str(
                             cp.cuda.Device(d).compute_capability)))
    try:
        p2p = p2p_matrix(ndev)
    except Exception as exc:                   # noqa: BLE001
        p2p = None
        p2p_error = repr(exc)
    else:
        p2p_error = None
    return dict(status="ok", ngpus=NGPUS, visible_devices=ndev, gpus=gpus,
                p2p=p2p, p2p_error=p2p_error,
                nvidia_smi_topo=nvidia_smi_topo(),
                env={k: os.environ.get(k) for k in
                     ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")})


def main():
    ap = argparse.ArgumentParser(
        description="Peak-GPU-memory sweep: bluesv vs qsim's cuStateVec "
                    "multi-GPU backend on random circuits.",
        epilog="Device selection: both backends use CUDA devices 0..ngpus-1 "
               "as the runtime enumerates them, so choose the physical GPUs "
               "with CUDA_VISIBLE_DEVICES (e.g. CUDA_VISIBLE_DEVICES=0,1 for "
               "the NVLink pair on a 4-GPU box) and pin the enumeration to "
               "nvidia-smi order with CUDA_DEVICE_ORDER=PCI_BUS_ID.  The "
               "script never overrides either; the P2P matrix and `nvidia-smi "
               "topo -m` of the visible devices are recorded under "
               "`machine` in the output JSON.")
    ap.add_argument("--nqubits", type=int, nargs="+",
                    default=[10, 14, 18, 22, 26, 28, 30])
    ap.add_argument("--depths", type=int, nargs="+", default=[10, 30, 50, 100])
    ap.add_argument("--backends", nargs="+",
                    default=["bluesv", "qsim-cusv"])
    ap.add_argument("--dtypes", nargs="+", default=["complex64"])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1,
                    help="untimed applies before the timed repeats, per "
                         "point; absorbs the first-launch NVRTC build / "
                         "module load (~65 s per process) so best_s and "
                         "times_s only see steady-state runs (default: 1)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--check-nqubits", type=int, default=10)
    ap.add_argument("--check-depth", type=int, default=10)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--ngpus", type=_ngpus_type, default=2,
                    help="devices to split the state vector over; must be a "
                         "power of two >= 2 (default: 2); these are visible "
                         "devices 0..ngpus-1, see CUDA_VISIBLE_DEVICES below")
    ap.add_argument("--out", default="benchmarks/data/randcirc_mem_2gpu.json")
    args = ap.parse_args()

    global NGPUS
    NGPUS = args.ngpus

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    t0 = time.perf_counter()
    import cirq                                    # noqa: F401  (~185 s here)
    print(f"[setup] import cirq: {time.perf_counter()-t0:.1f} s", flush=True)

    pre = fork_run(preflight_child, (), 300)
    if pre.get("status") != "ok":
        print(f"[preflight] fewer than {NGPUS} usable CUDA devices: "
              f"{pre.get('error')}\n"
              "            (on this box the usual cause is MIG mode left on "
              "with no GPU instances created -- `nvidia-smi -q | grep -i mig` "
              "and, as root on the host, `nvidia-smi -i 0 -mig 0`)",
              file=sys.stderr, flush=True)
        return 2
    for g in pre["gpus"]:
        print(f"[preflight] dev{g['device']}: {g['name']}, {g['sms']} SMs, "
              f"sm_{g['compute_capability']}, {gib(g['total_bytes']):.1f} GiB "
              f"total, empty CUDA context costs "
              f"{g['context_bytes']/2**20:.0f} MiB", flush=True)
    if pre.get("p2p") is not None:
        for i, row in enumerate(pre["p2p"]):
            print(f"[preflight] p2p dev{i} -> " + " ".join(
                f"dev{j}:{'y' if ok else 'n'}" for j, ok in enumerate(row)
                if j != i), flush=True)
    else:
        print(f"[preflight] p2p matrix unavailable: {pre.get('p2p_error')}",
              flush=True)

    results, checks = [], []

    def flush():
        with open(args.out, "w") as fh:
            json.dump(dict(machine=pre, config=vars(args),
                           checks=checks, results=results), fh, indent=1)

    if not args.no_check:
        cn, cd = args.check_nqubits, args.check_depth
        circ = build_random_circuit(cn, cd, args.seed)
        for dt in args.dtypes:
            rec = fork_run(correctness_child, (cn, cd, circ, dt), args.timeout,
                           identity=dict(nqubits=cn, depth=cd, bluesv_dtype=dt,
                                         ngpus=NGPUS))
            checks.append(rec)
            print(f"[check] n={cn} d={cd} bluesv/{dt} vs qsim-cusv/complex64: "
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
            for backend in args.backends:
                for dtype in args.dtypes:
                    tag = f"{backend}/{dtype} n={n} d={depth}"
                    if backend == "qsim-cusv" and dtype != "complex64":
                        rec = dict(backend=backend, dtype=dtype, nqubits=n,
                                   depth=depth, status="skipped",
                                   reason="qsimcirq is single-precision only "
                                          "(np.complex64 hardcoded in "
                                          "qsim_simulator.py; the qsim and "
                                          "cuStateVec C++ backends are built "
                                          "for float)")
                        results.append(rec)
                        print(f"[skip ] {tag}: {rec['reason'][:60]}...",
                              flush=True)
                        continue
                    t0 = time.perf_counter()
                    rec = fork_run(run_point,
                                   (backend, dtype, n, depth, circuit,
                                    args.repeats, args.warmup), args.timeout,
                                   identity=dict(backend=backend, dtype=dtype,
                                                 nqubits=n, depth=depth,
                                                 ngpus=NGPUS))
                    results.append(rec)
                    if rec.get("status") == "ok":
                        per = "/".join(f"{gib(b):.3f}"
                                       for b in rec["peak_alloc_bytes_per_gpu"])
                        print(f"[ok   ] {tag}: peak "
                              f"{gib(rec['peak_alloc_bytes']):.3f} GiB "
                              f"(per-gpu {per}, "
                              f"theory {gib(rec['theoretical_bytes']):.3f}, "
                              f"ratio {rec['ratio']:.4f}), "
                              f"best {rec['best_s']:.3f} s "
                              f"[{time.perf_counter()-t0:.0f} s wall, "
                              f"pid {rec.get('pid')}]", flush=True)
                    else:
                        print(f"[FAIL ] {tag} [pid {rec.get('pid')}]: "
                              f"{rec.get('status')} "
                              f"{str(rec.get('error'))[:200]}", flush=True)
                    flush()
        del deep

    flush()
    print(f"\n[done] {len(results)} points -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
