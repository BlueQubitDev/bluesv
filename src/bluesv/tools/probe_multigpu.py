"""Multi-GPU environment + semantics probe for milestone M4.

Reports, in order:

1. the box: GPU inventory, CuPy/NCCL versions, the P2P access matrix
   (``cudaDeviceCanAccessPeer``) and ``nvidia-smi topo -m``;
2. P2P bandwidth per device pair: ``memcpyPeerAsync`` and a kernel-based
   peer *read* (a copy kernel on the destination device dereferencing the
   source pointer), which is the access pattern an index-bit-swap kernel
   would use;
3. the real cuStateVec's ``multi_device_swap_index_bits`` differentially
   against a NumPy full-state-vector model, both network hints, with and
   without a mask -- this pins the sub-SV ordering and index-bit numbering
   conventions M4 must clone.

Single-GPU boxes get section 1 and a clear "needs >= 2 GPUs" for the rest,
so a run on the wrong machine cannot be mistaken for a pass.

Usage::

    python -m bluesv.tools.probe_multigpu            # everything
    python -m bluesv.tools.probe_multigpu --no-real  # skip cuStateVec (no cuquantum)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

import numpy as np

import cupy as cp


def report_environment():
    ndev = cp.cuda.runtime.getDeviceCount()
    print(f"cupy {cp.__version__}, {ndev} visible device(s)")
    try:
        from cupy.cuda import nccl
        print(f"nccl {nccl.get_version()}")
    except Exception as e:
        print(f"nccl unavailable: {e}")
    for i in range(ndev):
        with cp.cuda.Device(i):
            props = cp.cuda.runtime.getDeviceProperties(i)
            free, total = cp.cuda.runtime.memGetInfo()
        print(f"  [{i}] {props['name'].decode()}  "
              f"{total / 2**30:.0f} GiB total, {free / 2**30:.0f} free")
    if ndev > 1:
        print("P2P access matrix (cudaDeviceCanAccessPeer):")
        for i in range(ndev):
            row = [cp.cuda.runtime.deviceCanAccessPeer(i, j) if i != j else "-"
                   for j in range(ndev)]
            print(f"  {i}: {row}")
    try:
        topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True,
                              text=True, timeout=30).stdout
        print(topo)
    except Exception as e:
        print(f"nvidia-smi topo failed: {e}")
    return ndev


def enable_peer_access(ndev):
    """Enable every accessible peer pair; report the ones that refuse."""
    for i in range(ndev):
        with cp.cuda.Device(i):
            for j in range(ndev):
                if i == j or not cp.cuda.runtime.deviceCanAccessPeer(i, j):
                    continue
                try:
                    cp.cuda.runtime.deviceEnablePeerAccess(j)
                except cp.cuda.runtime.CUDARuntimeError as e:
                    if "PeerAccessAlreadyEnabled" not in str(e):
                        print(f"  enable {i}->{j} failed: {e}")


def _timed(fn, stream_dev, repeats=5):
    """Median wall time of ``fn()`` over ``repeats``, device-synchronized."""
    times = []
    for _ in range(repeats):
        with cp.cuda.Device(stream_dev):
            start = cp.cuda.Event(); stop = cp.cuda.Event()
            start.record()
            fn()
            stop.record()
            stop.synchronize()
            times.append(cp.cuda.get_elapsed_time(start, stop) / 1e3)
    return float(np.median(times))


def bench_p2p(ndev, nbytes=1 << 30):
    """Per-pair one-way bandwidth: memcpyPeer vs kernel peer-read."""
    if ndev < 2:
        print("P2P bandwidth: needs >= 2 GPUs, skipped")
        return
    n = nbytes // 8
    bufs = []
    for i in range(ndev):
        with cp.cuda.Device(i):
            bufs.append(cp.arange(n, dtype=cp.float64) + i)
    print(f"P2P one-way bandwidth, {nbytes / 2**30:.1f} GiB payload:")
    for i in range(ndev):
        for j in range(ndev):
            if i == j:
                continue
            if not cp.cuda.runtime.deviceCanAccessPeer(j, i):
                # a kernel peer-read over a non-peer pair is a sticky
                # cudaErrorIllegalAddress; see probe_nonpeer_bw.py instead
                print(f"  {i}->{j}: skipped: no peer access")
                continue
            t = _timed(lambda: cp.cuda.runtime.memcpyPeer(
                bufs[j].data.ptr, j, bufs[i].data.ptr, i, nbytes), j)
            bw_copy = nbytes / t / 1e9

            # kernel-based peer read: dst-device copy kernel dereferencing src
            mem = cp.cuda.UnownedMemory(bufs[i].data.ptr, nbytes, bufs[i],
                                        device_id=i)
            src_view = cp.ndarray((n,), dtype=cp.float64,
                                  memptr=cp.cuda.MemoryPointer(mem, 0))
            def kernel_read():
                with cp.cuda.Device(j):
                    cp.copyto(bufs[j], src_view)
            try:
                t = _timed(kernel_read, j)
                bw_kernel = f"{nbytes / t / 1e9:7.1f}"
            except Exception as e:
                bw_kernel = f"failed: {e}"
            print(f"  {i}->{j}: memcpyPeer {bw_copy:7.1f} GB/s, "
                  f"kernel peer-read {bw_kernel} GB/s")


def bench_duplex(ndev, nbytes=1 << 30, repeats=5):
    """Simultaneous bidirectional memcpyPeer per device pair (M5a).

    Two streams, one per device, each driving one link direction at once;
    wall-clock over both.  Full duplex should show ~2x the one-way aggregate
    on NVLink; the M5b duplex-exchange target scales with what this reports.
    """
    if ndev < 2:
        print("duplex P2P bandwidth: needs >= 2 GPUs, skipped")
        return
    rt = cp.cuda.runtime
    n = nbytes // 8
    print(f"P2P duplex bandwidth, {nbytes / 2**30:.1f} GiB payload "
          f"per direction:")
    for i in range(ndev):
        for j in range(i + 1, ndev):
            with cp.cuda.Device(i):
                src_i = cp.arange(n, dtype=cp.float64)
                dst_i = cp.empty(n, dtype=cp.float64)
                s_i = cp.cuda.Stream(non_blocking=True)
            with cp.cuda.Device(j):
                src_j = cp.arange(n, dtype=cp.float64) + 1
                dst_j = cp.empty(n, dtype=cp.float64)
                s_j = cp.cuda.Stream(non_blocking=True)

            def one_way(src, sdev, dst, ddev, stream):
                rt.memcpyPeerAsync(dst.data.ptr, ddev, src.data.ptr, sdev,
                                   nbytes, stream.ptr)

            def timed(fn):
                times = []
                for _ in range(repeats):
                    for d in (i, j):
                        with cp.cuda.Device(d):
                            cp.cuda.runtime.deviceSynchronize()
                    t0 = time.perf_counter()
                    fn()
                    for stream in (s_i, s_j):
                        stream.synchronize()
                    times.append(time.perf_counter() - t0)
                return float(np.median(times))

            t_ij = timed(lambda: one_way(src_i, i, dst_j, j, s_i))
            t_ji = timed(lambda: one_way(src_j, j, dst_i, i, s_j))

            def both():
                one_way(src_i, i, dst_j, j, s_i)
                one_way(src_j, j, dst_i, i, s_j)
            t_dup = timed(both)
            agg = 2 * nbytes / t_dup / 1e9
            one = max(nbytes / t_ij, nbytes / t_ji) / 1e9
            print(f"  {i}<->{j}: one-way {nbytes / t_ij / 1e9:7.1f} / "
                  f"{nbytes / t_ji / 1e9:7.1f} GB/s, duplex aggregate "
                  f"{agg:7.1f} GB/s ({agg / one:.2f}x one-way)")
            del src_i, dst_i, src_j, dst_j


def bench_msv_exchange(ndev, n_local=33, repeats=5, ngpus=2, transport=None,
                       chunk_mib=None, nbuf=None, numa=None, l_bits=None,
                       dtype=np.complex64):
    """Time full global<->local swaps through MultiSV, per global bit
    (M5b microbenchmark, extended to 4 devices).

    ``n_local=33`` is the 64 GiB C64 sub-SV per device (n=34 on 2 GPUs,
    n=35 on 4), 32 GiB moving each way per device pair.  With ``ngpus=4``
    global bit 0 pairs devices (0,1)/(2,3) and bit 1 pairs (0,2)/(1,3) --
    on the 4xA100 box the NVLink pairs and the host-staged cross pairs
    respectively (``transport="host"``); each bit is timed at the
    contiguous victim ``l = n_local-1`` and at strided ones (default
    ``n_local-2`` and 3), median of ``repeats``.  Reports the aggregate
    link traffic rate and the peak device memory over the sub-SV size (the
    Q7 ratio, must stay <= 1.05).  Targets:
    NV12 bit ~130-150 ms; host-staged bit within 20% of 1.81 s.
    """
    if ndev < ngpus:
        print(f"MultiSV exchange: needs >= {ngpus} GPUs, has {ndev}, skipped")
        return
    from bluesv.gpu.multisv import MultiSV

    rt = cp.cuda.runtime
    itemsize = np.dtype(dtype).itemsize
    need = (1 << n_local) * itemsize
    for d in range(ngpus):
        with cp.cuda.Device(d):
            free, _ = rt.memGetInfo()
        if free < need + (1 << 28):
            print(f"MultiSV exchange: needs {need / 2**30:.0f} GiB free on "
                  f"device {d}, has {free / 2**30:.0f}, skipped "
                  f"(use --exchange-nlocal)")
            return
    n_global = ngpus.bit_length() - 1
    kw = {}
    if chunk_mib is not None:
        kw["nonpeer_chunk_bytes"] = int(chunk_mib * 2**20)
    if nbuf is not None:
        kw["nonpeer_nbuf"] = int(nbuf)
    if numa is not None:
        kw["nonpeer_numa"] = bool(numa)
    t0 = time.perf_counter()
    m = MultiSV(n_global, n_local, dtype, devices=range(ngpus),
                nonpeer_transport=transport, **kw)
    t_init = time.perf_counter() - t0
    gib = (1 << n_local) / 2 * itemsize / 2**30
    npairs = ngpus // 2
    print(f"MultiSV global<->local exchange, ngpus={ngpus} n_local={n_local} "
          f"({gib:.1f} GiB each way per pair, {npairs} pair(s) per bit, "
          f"{np.dtype(dtype).name}), transport={transport!r} "
          f"stager={m.stager_info or '-'}, init {t_init:.1f} s")
    for k, prs in enumerate(m.topology):
        print(f"  global bit {k}: " + ", ".join(
            f"({a},{b}) {'peer' if ok else 'NON-PEER'}" for a, b, ok in prs))
    if l_bits is None:
        l_bits = [n_local - 1, n_local - 2, 3]
    peak = {d: 0 for d in range(ngpus)}

    def note_mem():
        for d in range(ngpus):
            with cp.cuda.Device(d):
                free, total = rt.memGetInfo()
            peak[d] = max(peak[d], total - free)

    note_mem()
    results = []
    try:
        for k in range(n_global):
            for l_bit in l_bits:
                name = ("contiguous" if l_bit == n_local - 1 else "strided  ")
                times = []
                for _ in range(repeats):
                    m._sync_devices()
                    t0 = time.perf_counter()
                    m.swap_index_bits([(l_bit, n_local + k)])
                    m._sync_devices()
                    times.append(time.perf_counter() - t0)
                    note_mem()
                t = float(np.median(times))
                agg = npairs * 2 * gib * 2**30 / t / 1e9
                print(f"  bit {k} {name} l={l_bit:2d}: {t * 1e3:8.1f} ms "
                      f"(min {min(times) * 1e3:.1f}, max {max(times) * 1e3:.1f})"
                      f", {agg:6.1f} GB/s aggregate over {npairs} pair(s)")
                results.append((k, l_bit, t, times))
        ratio = max(peak.values()) / need
        print(f"  peak device memory {max(peak.values()) / 2**30:.2f} GiB = "
              f"{ratio:.3f} x sub-SV ({need / 2**30:.0f} GiB); pinned "
              f"{m.stager_info.get('pinned_bytes', 0) / 2**30:.2f} GiB, "
              f"staged {m.stager_stats[1] / 2**30:.0f} GiB in "
              f"{m.stager_stats[0]} chunks")
    finally:
        m.close()
    return results


def np_swap(sv, n, pairs, mask_bit_string=(), mask_ordering=()):
    """The pinned SwapIndexBits model: ``new[i] = old[sigma(i)]`` for every
    index whose *source* ``sigma(i)`` matches the mask; others untouched.
    (For a mask disjoint from the swapped bits, source and destination masks
    coincide.)"""
    out = sv.copy()
    idx = np.arange(1 << n, dtype=np.int64)
    sig = idx.copy()
    for (a, b) in pairs:
        ba = (idx >> a) & 1
        bb = (idx >> b) & 1
        sig = sig & ~((1 << a) | (1 << b)) | (bb << a) | (ba << b)
    sel = np.ones(1 << n, dtype=bool)
    for v, m in zip(mask_bit_string, mask_ordering):
        sel &= ((sig >> m) & 1) == v
    out[sel] = sv[sig[sel]]
    return out


def diff_multi_device_swap(ndev, n=24, dtype=np.complex64):
    """Differential: real multi_device_swap_index_bits vs the NumPy model."""
    if ndev < 2:
        print("multi_device_swap_index_bits differential: needs >= 2 GPUs, skipped")
        return
    from cuquantum import custatevec as cusv

    n_global = ndev.bit_length() - 1           # floor(log2): sub-SV count 2^g
    nsub = 1 << n_global
    if nsub != ndev:
        print(f"  (non-power-of-2 device count, using {nsub} GPUs)")
    n_local = n - n_global
    rng = np.random.default_rng(11)
    v = rng.standard_normal(1 << n) + 1j * rng.standard_normal(1 << n)
    sv = (v / np.linalg.norm(v)).astype(dtype)
    code = 4 if np.dtype(dtype) == np.complex64 else 5

    handles, subs = [], []
    for i in range(nsub):
        with cp.cuda.Device(i):
            handles.append(cusv.create())
            subs.append(cp.asarray(sv[i << n_local:(i + 1) << n_local]))

    cases = [
        ("global<->local", [(0, n - 1)], (), ()),
        ("two pairs", [(2, n_local), (0, n - 1)], (), ()),
        ("local-only pair", [(1, 5)], (), ()),
        ("global<->global", [(n_local, n - 1)] if n_global >= 2 else None, (), ()),
        ("masked", [(0, n - 1)], (1,), (3,)),
    ]
    for net in ("SWITCH", "FULLMESH"):
        for name, pairs, mbs, mord in cases:
            if pairs is None:
                continue
            for i in range(nsub):
                with cp.cuda.Device(i):
                    subs[i][...] = cp.asarray(sv[i << n_local:(i + 1) << n_local])
                    cp.cuda.runtime.deviceSynchronize()
            try:
                cusv.multi_device_swap_index_bits(
                    handles, nsub, [int(s.data.ptr) for s in subs], code,
                    n_global, n_local, pairs, len(pairs),
                    list(mbs), list(mord), len(mord),
                    getattr(cusv.DeviceNetworkType, net))
                for i in range(nsub):
                    with cp.cuda.Device(i):
                        cp.cuda.runtime.deviceSynchronize()
                got = np.concatenate([cp.asnumpy(s) for s in subs])
                want = np_swap(sv, n, pairs, mbs, mord)
                verdict = "MATCH" if np.array_equal(got, want) else "MISMATCH"
            except Exception as e:
                verdict = f"REJECTED: {e}"
            print(f"  {net:8s} {name:16s} pairs={pairs} "
                  f"mask={list(zip(mbs, mord))}: {verdict}")

    for i, h in enumerate(handles):
        with cp.cuda.Device(i):
            cusv.destroy(h)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-real", action="store_true",
                    help="skip the cuStateVec differential (no cuquantum needed)")
    ap.add_argument("--nbytes", type=int, default=1 << 30,
                    help="P2P benchmark payload in bytes (default 1 GiB)")
    ap.add_argument("--exchange-nlocal", type=int, default=33,
                    help="n_local for the MultiSV exchange microbenchmark "
                         "(default 33 = the n=34-on-2-GPUs shape; 0 skips)")
    ap.add_argument("--exchange-only", action="store_true",
                    help="run only the MultiSV exchange microbenchmark")
    ap.add_argument("--ngpus", type=int, default=2,
                    help="devices for the exchange microbenchmark (2 or 4)")
    ap.add_argument("--transport", default=None,
                    choices=["none", "host", "host-all"],
                    help="MultiSV nonpeer_transport for the exchange bench")
    ap.add_argument("--chunk-mib", type=float, default=None,
                    help="nonpeer_chunk_bytes in MiB (default: MultiSV's)")
    ap.add_argument("--nbuf", type=int, default=None,
                    help="nonpeer_nbuf (default: MultiSV's)")
    ap.add_argument("--no-numa", action="store_true",
                    help="disable NUMA placement of the staging rings")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--l-bits", default=None,
                    help="comma-separated victim local bits (default: "
                         "n_local-1, n_local-2, 3)")
    args = ap.parse_args(argv)

    transport = None if args.transport in (None, "none") else args.transport
    l_bits = ([int(x) for x in args.l_bits.split(",")] if args.l_bits
              else None)
    if args.exchange_only:
        ndev = cp.cuda.runtime.getDeviceCount()
        bench_msv_exchange(ndev, args.exchange_nlocal, args.repeats,
                           ngpus=args.ngpus, transport=transport,
                           chunk_mib=args.chunk_mib, nbuf=args.nbuf,
                           numa=False if args.no_numa else None, l_bits=l_bits)
        return 0
    ndev = report_environment()
    enable_peer_access(ndev)
    bench_p2p(ndev, args.nbytes)
    bench_duplex(ndev, args.nbytes)
    if args.exchange_nlocal:
        bench_msv_exchange(ndev, args.exchange_nlocal, args.repeats,
                           ngpus=args.ngpus, transport=transport,
                           chunk_mib=args.chunk_mib, nbuf=args.nbuf,
                           numa=False if args.no_numa else None, l_bits=l_bits)
    if not args.no_real:
        diff_multi_device_swap(ndev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
