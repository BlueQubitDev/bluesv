"""Cross-pair (no-P2P) transfer bandwidth probe.

Measures, on a box whose GPU pairs lack peer access (e.g. 4x A100 PCIe with
two NV12 bridges 0-1 / 2-3 and SYS across), how fast bytes can move between
two non-peer devices:

* ``staged``    explicit D2H -> pinned host chunk -> H2D, pipelined over two
                streams (D2H on the source device, H2D on the destination),
                ``--nbuf`` pinned chunks in flight, events for dependencies;
* ``staged1s``  the same on a single stream (D2H and H2D serialize);
* ``memcpypeer`` ``cudaMemcpyPeerAsync`` on the non-peer pair, which the driver
                stages through host memory itself;
* ``peer``      reference: ``cudaMemcpyPeerAsync`` on the NVLink pair after
                ``cudaDeviceEnablePeerAccess``.

For every method: each direction alone, then full duplex; with ``--pairs``
naming two pairs also both pairs duplex at once (per-link and aggregate).
No kernel ever dereferences a remote pointer, so nothing here can raise a
sticky ``cudaErrorIllegalAddress``.  Every step is wrapped: a failure is
printed and the run continues.

Usage (on the box)::

    CUDA_DEVICE_ORDER=PCI_BUS_ID python src/bluesv/tools/probe_nonpeer_bw.py \
        --size-gib 4 --chunks-mib 256,1024,2048 --pairs 0,2 1,3 --nv-pair 0,1

(cudaHostAlloc refuses > ~2 GiB per allocation on the 4x A100 VM measured.)

Pinned host memory used = nbuf * chunk * (number of directions in flight);
device memory = 2 * size per device.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time

import numpy as np

import cupy as cp

rt = cp.cuda.runtime
GIB = 2 ** 30
MIB = 2 ** 20


def log(msg=""):
    print(msg, flush=True)


def sync_devices(devs):
    for d in devs:
        with cp.cuda.Device(d):
            rt.deviceSynchronize()


class Registered:
    """``cudaHostRegister``-ed NumPy memory, for sizes cudaHostAlloc refuses."""

    def __init__(self, nbytes):
        self.arr = np.empty(nbytes, dtype=np.uint8)
        self.arr[::4096] = 0  # fault the pages in before pinning
        rt.hostRegister(self.arr.ctypes.data, nbytes, 0)
        self.ptr = self.arr.ctypes.data
        self.nbytes = nbytes

    def __del__(self):
        try:
            rt.hostUnregister(self.ptr)
        except Exception:
            pass


class HostAlloc:
    """A raw ``cudaHostAlloc`` block (not CuPy's pinned pool, which recycles
    freed blocks and would defeat per-direction NUMA placement)."""

    def __init__(self, nbytes):
        self.ptr = rt.hostAlloc(nbytes, 0)
        self.nbytes = nbytes

    def __del__(self):
        try:
            rt.freeHost(self.ptr)
        except Exception:
            pass


def alloc_pinned(nbytes):
    """Pinned host buffer with ``.ptr``: raw cudaHostAlloc, or cudaHostRegister
    on NumPy memory when hostAlloc refuses the size (it does above 2 GiB on
    the 4x A100 VM; hostRegister refuses too, so > 2 GiB chunks fail)."""
    try:
        return HostAlloc(nbytes)
    except cp.cuda.runtime.CUDARuntimeError as e:
        log(f"  cudaHostAlloc({nbytes / MIB:.0f} MiB) failed ({e}); "
            f"falling back to cudaHostRegister")
        return Registered(nbytes)


class Buffers:
    """src/dst float64 arrays of ``nbytes`` on each device, src = arange + d."""

    def __init__(self, devs, nbytes):
        self.n = nbytes // 8
        self.nbytes = self.n * 8
        self.src, self.dst = {}, {}
        for d in devs:
            with cp.cuda.Device(d):
                self.src[d] = cp.arange(self.n, dtype=cp.float64) + d
                self.dst[d] = cp.zeros(self.n, dtype=cp.float64)
        sync_devices(devs)

    def clear(self, d):
        with cp.cuda.Device(d):
            self.dst[d].fill(0)
            rt.deviceSynchronize()

    def check(self, a, b):
        """Was src[a] copied to dst[b]?  Samples a few positions per chunk."""
        n = self.n
        idx = np.unique(np.concatenate([
            np.linspace(0, n - 1, 257).astype(np.int64), [0, 1, n - 2, n - 1]]))
        with cp.cuda.Device(b):
            got = cp.asnumpy(self.dst[b][idx])
        want = idx.astype(np.float64) + a
        return "ok" if np.array_equal(got, want) else "MISMATCH"


NUMA_MODE = None       # None | "src" | "dst" | int node
NUMA_NODE_OF = {}      # device -> NUMA node (from sysfs, default = device id)


def numa_node_of(dev):
    return NUMA_NODE_OF.get(dev, dev)


def numa_cpus(node):
    try:
        with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
            spec = f.read().strip()
        cpus = set()
        for part in spec.split(","):
            lo, _, hi = part.partition("-")
            cpus.update(range(int(lo), int(hi or lo) + 1))
        return cpus
    except OSError:
        return None


class pinned_on:
    """Run the enclosed pinned allocation with the thread bound to ``node``'s
    CPUs, so the pages cudaHostAlloc faults in land on that node (the
    container forbids set_mempolicy, so this stands in for --membind)."""

    def __init__(self, node):
        self.node = node
        self.saved = None

    def __enter__(self):
        if self.node is None:
            return self
        cpus = numa_cpus(self.node)
        if cpus:
            self.saved = os.sched_getaffinity(0)
            os.sched_setaffinity(0, cpus)
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            os.sched_setaffinity(0, self.saved)
        return False


class Direction:
    """One ordered transfer a->b, with its streams / events / pinned chunks."""

    def __init__(self, bufs, a, b, chunk, nbuf, serial=False, pinned=True):
        self.bufs, self.a, self.b = bufs, a, b
        self.node = (numa_node_of(a) if NUMA_MODE == "src" else
                     numa_node_of(b) if NUMA_MODE == "dst" else NUMA_MODE)
        self.chunk = min(chunk, bufs.nbytes)
        self.nchunks = -(-bufs.nbytes // self.chunk)
        self.nbuf = nbuf
        self.serial = serial
        with cp.cuda.Device(a):
            self.s_d2h = cp.cuda.Stream(non_blocking=True)
            self.ev_d2h = [cp.cuda.Event(block=False, disable_timing=True)
                           for _ in range(self.nchunks)]
        # events must live on the device of the stream they are recorded on
        with cp.cuda.Device(a if serial else b):
            self.s_h2d = (self.s_d2h if serial
                          else cp.cuda.Stream(non_blocking=True))
            self.ev_h2d = [cp.cuda.Event(block=False, disable_timing=True)
                           for _ in range(self.nchunks)]
        # pinned host chunks (nbuf in flight); page-touch them once
        self.host = []
        if pinned:
            with pinned_on(self.node):
                self.host = [alloc_pinned(self.chunk) for _ in range(nbuf)]
                for h in self.host:
                    a = np.ctypeslib.as_array(
                        ctypes.cast(h.ptr, ctypes.POINTER(ctypes.c_uint8)),
                        shape=(self.chunk,))
                    a[::4096] = 1
        self.s_peer = None  # created lazily for memcpyPeer paths

    @property
    def streams(self):
        return {self.s_d2h, self.s_h2d} | ({self.s_peer} if self.s_peer else set())

    def issue_staged(self):
        src = self.bufs.src[self.a].data.ptr
        dst = self.bufs.dst[self.b].data.ptr
        total = self.bufs.nbytes
        for i in range(self.nchunks):
            off = i * self.chunk
            nb = min(self.chunk, total - off)
            hbuf = self.host[i % self.nbuf].ptr
            if i >= self.nbuf:
                # this pinned chunk is free once H2D of chunk i-nbuf is done
                self.s_d2h.wait_event(self.ev_h2d[i - self.nbuf])
            rt.memcpyAsync(hbuf, src + off, nb, rt.memcpyDeviceToHost,
                           self.s_d2h.ptr)
            self.ev_d2h[i].record(self.s_d2h)
            if not self.serial:
                self.s_h2d.wait_event(self.ev_d2h[i])
            rt.memcpyAsync(dst + off, hbuf, nb, rt.memcpyHostToDevice,
                           self.s_h2d.ptr)
            self.ev_h2d[i].record(self.s_h2d)

    def issue_memcpypeer(self):
        if self.s_peer is None:
            with cp.cuda.Device(self.a):
                self.s_peer = cp.cuda.Stream(non_blocking=True)
        rt.memcpyPeerAsync(self.bufs.dst[self.b].data.ptr, self.b,
                           self.bufs.src[self.a].data.ptr, self.a,
                           self.bufs.nbytes, self.s_peer.ptr)

    def wait(self):
        for s in self.streams:
            s.synchronize()


def make_dirs(specs):
    """``[Direction(*spec) ...]`` or ``None`` (printed) when setup fails."""
    try:
        return [Direction(*sp) for sp in specs]
    except Exception as e:
        log(f"  setup FAILED {type(e).__name__}: {e}")
        return None


def measure(name, dirs, issue, repeats):
    """Best-of-``repeats`` wall time for issuing every direction at once."""
    if dirs is None:
        return None
    devs = sorted({d.a for d in dirs} | {d.b for d in dirs})
    bufs = dirs[0].bufs
    times = []
    verdict = None
    try:
        for r in range(repeats):
            for d in dirs:
                bufs.clear(d.b)
            sync_devices(devs)
            t0 = time.perf_counter()
            for d in dirs:
                issue(d)
            for d in dirs:
                d.wait()
            sync_devices(devs)
            times.append(time.perf_counter() - t0)
            if r == 0:
                verdict = ",".join(bufs.check(d.a, d.b) for d in dirs)
    except Exception as e:
        log(f"  {name}: FAILED {type(e).__name__}: {e}")
        return None
    t = min(times)
    per = bufs.nbytes / t / 1e9
    agg = per * len(dirs)
    links = " ".join(f"{d.a}->{d.b}" for d in dirs)
    log(f"  {name:<44s} [{links}] {t * 1e3:8.1f} ms  "
        f"{per:6.1f} GB/s per direction, {agg:6.1f} GB/s aggregate "
        f"(check {verdict}; reps {' '.join(f'{x * 1e3:.0f}' for x in times)} ms)")
    return t


def run_pair_methods(bufs, a, b, chunks, nbuf, repeats, methods, tag):
    for chunk in chunks:
        for meth in methods:
            if meth not in ("staged", "staged1s"):
                continue
            serial = meth == "staged1s"
            label = f"{meth} chunk={chunk // MIB}MiB nbuf={nbuf}"
            dirs = make_dirs([(bufs, a, b, chunk, nbuf, serial),
                              (bufs, b, a, chunk, nbuf, serial)])
            if dirs is None:
                log(f"  {tag} {label}: skipped")
                continue
            ab, ba = dirs
            measure(f"{tag} {label} one-way", [ab], Direction.issue_staged, repeats)
            measure(f"{tag} {label} one-way", [ba], Direction.issue_staged, repeats)
            measure(f"{tag} {label} duplex", [ab, ba], Direction.issue_staged, repeats)
            del ab, ba, dirs
    if "memcpypeer" in methods:
        ab = Direction(bufs, a, b, bufs.nbytes, 1, pinned=False)
        ba = Direction(bufs, b, a, bufs.nbytes, 1, pinned=False)
        label = "memcpyPeerAsync (driver-staged)"
        measure(f"{tag} {label} one-way", [ab], Direction.issue_memcpypeer, repeats)
        measure(f"{tag} {label} one-way", [ba], Direction.issue_memcpypeer, repeats)
        measure(f"{tag} {label} duplex", [ab, ba], Direction.issue_memcpypeer, repeats)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size-gib", type=float, default=4.0,
                    help="bytes per direction (default 4 GiB)")
    ap.add_argument("--chunks-mib", default="256,1024,2048",
                    help="staging chunk sizes in MiB, comma separated")
    ap.add_argument("--pairs", nargs="*", default=["0,2", "1,3"],
                    help="non-peer device pairs, e.g. 0,2 1,3")
    ap.add_argument("--nv-pair", default="0,1",
                    help="peer-connected reference pair ('none' to skip)")
    ap.add_argument("--nbuf", type=int, default=2,
                    help="pinned chunks in flight per direction")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--methods", default="staged,staged1s,memcpypeer,peer",
                    help="subset of staged,staged1s,memcpypeer,peer")
    ap.add_argument("--no-both", action="store_true",
                    help="skip the both-pairs-at-once section")
    ap.add_argument("--loopback", action="store_true",
                    help="also stage each device to itself (PCIe duplex test)")
    ap.add_argument("--numa", default=None,
                    help="place each direction's pinned chunks on the NUMA "
                         "node of its source GPU ('src'), destination GPU "
                         "('dst') or a fixed node number; default: wherever "
                         "the process happens to run")
    args = ap.parse_args(argv)

    nbytes = int(args.size_gib * GIB)
    chunks = [int(float(c) * MIB) for c in args.chunks_mib.split(",") if c]
    pairs = [tuple(int(x) for x in p.split(",")) for p in args.pairs]
    methods = [m for m in args.methods.split(",") if m]
    nv = (tuple(int(x) for x in args.nv_pair.split(","))
          if args.nv_pair not in ("", "''", "none") else None)

    ndev = rt.getDeviceCount()
    log(f"cupy {cp.__version__}, {ndev} devices, CUDA_DEVICE_ORDER="
        f"{os.environ.get('CUDA_DEVICE_ORDER')}, pid {os.getpid()}")
    global NUMA_MODE
    if args.numa is not None:
        NUMA_MODE = args.numa if args.numa in ("src", "dst") else int(args.numa)
    for i in range(ndev):
        p = rt.getDeviceProperties(i)
        bdf = (f"{p.get('pciDomainID', 0):04x}:{p.get('pciBusID', 0):02x}:"
               f"{p.get('pciDeviceID', 0):02x}.0")
        try:
            with open(f"/sys/bus/pci/devices/{bdf}/numa_node") as f:
                NUMA_NODE_OF[i] = int(f.read())
        except OSError:
            pass
    log(f"numa mode {NUMA_MODE}, device->node {NUMA_NODE_OF or 'unknown'}, "
        f"affinity {sorted(os.sched_getaffinity(0))[:3]}..")
    try:
        numa = subprocess.run(["numactl", "--show"], capture_output=True,
                              text=True, timeout=10).stdout.strip()
        log("numactl --show:\n  " + numa.replace("\n", "\n  "))
    except Exception as e:
        log(f"numactl --show unavailable: {e}")
    for i in range(ndev):
        p = rt.getDeviceProperties(i)
        log(f"  [{i}] {p['name'].decode()} pci bus {p.get('pciBusID')}")
    log("canAccessPeer: " + ", ".join(
        f"{i}->{j}={rt.deviceCanAccessPeer(i, j)}"
        for i in range(ndev) for j in range(ndev) if i != j))

    devs = sorted({d for p in pairs for d in p} | (set(nv) if nv else set()))
    log(f"payload {nbytes / GIB:.2f} GiB per direction, chunks "
        f"{[c // MIB for c in chunks]} MiB, nbuf {args.nbuf}, "
        f"repeats {args.repeats} (best reported), devices {devs}")
    t0 = time.perf_counter()
    bufs = Buffers(devs, nbytes)
    log(f"buffers allocated in {time.perf_counter() - t0:.1f} s")

    for (a, b) in pairs:
        peer = rt.deviceCanAccessPeer(a, b)
        log(f"\n== pair ({a},{b}) canAccessPeer={peer} ==")
        run_pair_methods(bufs, a, b, chunks, args.nbuf, args.repeats,
                         [m for m in methods if m != "peer"], f"({a},{b})")

    if args.loopback:
        # same-GPU D2H+H2D through the host: does one PCIe link run duplex?
        for d in devs:
            log(f"\n== loopback device {d}: staged {d}->{d} ==")
            for chunk in chunks:
                dd = make_dirs([(bufs, d, d, chunk, args.nbuf)])
                measure(f"loopback staged chunk={chunk // MIB}MiB", dd,
                        Direction.issue_staged, args.repeats)
                del dd
        log("\n== all four GPUs loopback at once ==")
        for chunk in chunks:
            dirs = make_dirs([(bufs, d, d, chunk, args.nbuf) for d in devs])
            measure(f"all-loopback staged chunk={chunk // MIB}MiB", dirs,
                    Direction.issue_staged, args.repeats)
            del dirs

    if len(pairs) >= 2 and not args.no_both:
        log(f"\n== all pairs at once: {pairs} duplex ==")
        for chunk in chunks:
            if "staged" not in methods:
                continue
            specs = []
            for (a, b) in pairs:
                specs += [(bufs, a, b, chunk, args.nbuf),
                          (bufs, b, a, chunk, args.nbuf)]
            dirs = make_dirs(specs)
            measure(f"all-pairs staged chunk={chunk // MIB}MiB duplex", dirs,
                    Direction.issue_staged, args.repeats)
            del dirs
        if "memcpypeer" in methods:
            dirs = []
            for (a, b) in pairs:
                dirs += [Direction(bufs, a, b, nbytes, 1, pinned=False),
                         Direction(bufs, b, a, nbytes, 1, pinned=False)]
            measure("all-pairs memcpyPeerAsync duplex", dirs,
                    Direction.issue_memcpypeer, args.repeats)
            del dirs

    if nv and "peer" in methods:
        a, b = nv
        log(f"\n== reference peer pair ({a},{b}) canAccessPeer="
            f"{rt.deviceCanAccessPeer(a, b)} ==")
        for (x, y) in ((a, b), (b, a)):
            try:
                with cp.cuda.Device(x):
                    rt.deviceEnablePeerAccess(y)
            except Exception as e:
                log(f"  enablePeerAccess {x}->{y}: {e}")
        ab = Direction(bufs, a, b, nbytes, 1, pinned=False)
        ba = Direction(bufs, b, a, nbytes, 1, pinned=False)
        measure(f"({a},{b}) peer memcpyPeerAsync one-way", [ab],
                Direction.issue_memcpypeer, args.repeats)
        measure(f"({a},{b}) peer memcpyPeerAsync one-way", [ba],
                Direction.issue_memcpypeer, args.repeats)
        measure(f"({a},{b}) peer memcpyPeerAsync duplex", [ab, ba],
                Direction.issue_memcpypeer, args.repeats)
    log("\ndone")
    return 0


if __name__ == "__main__":
    sys.exit(main())
