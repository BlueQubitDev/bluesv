"""Multi-device state vectors: the API-compatible
``multi_device_swap_index_bits`` and the bluesv-internal :class:`MultiSV`
container the M4c multi-GPU runner builds on.

Conventions, pinned differentially on 2xA100:
``sub_svs[p]`` holds global indices ``p * 2^n_local .. (p+1) *
2^n_local - 1``, so global bit ``j`` is full-SV index bit ``n_local + j``;
``swapped_bits`` and the mask use full-SV bit numbering; the mask constrains
the SOURCE index exactly as in :func:`bluesv.ref.swap_index_bits`; the
network-type argument is a topology hint with no observable effect (SWITCH
and FULLMESH are bit-identical), validated but ignored.

Decomposition per transposition (pairs are disjoint; after validation each
involves a global bit):

* **global<->local** ``(G, l)``: every device pair differing only in global
  bit ``G`` exchanges the halves selected by local bit ``l`` (the ``G=0``
  side's ``l=1`` half with the peer's ``l=0`` half).  Transport per pair:
  a *two-way* move runs the ``mdsib_swap`` kernel **on both devices
  concurrently**, each device owning half the element pairs on its own
  stream (M5b) -- in place, zero staging, each GPU driving one link
  direction at full rate, so a duplex-capable link runs at ~2x the one-way
  bandwidth (kernel peer access measured a wash with memcpyPeer on this
  box: 279 vs 281 GB/s over NVLink).  A *one-directional* masked copy uses
  ``memcpyPeerAsync`` when the moving half is contiguous (``l`` is the top
  local bit) and no residual local mask applies, else a single-device
  ``mdsib_swap`` launch.
* **global<->global**: whole-sub-SV exchange between the device pairs whose
  two global bit values differ.  The API entry point moves data (the caller
  owns the buffers) through the same two-sided kernel exchange;
  :class:`MultiSV` owns its buffers and just relabels them, which is free.

Masks: source-mask semantics make each direction of a pair an independent
copy, so global mask bits (and a mask on the swapped local bit) gate whole
transfer directions host-side, and only the residual local-bit mask reaches
the kernel.  Multiple pairs are applied sequentially, which equals the
simultaneous product because the pairs are bit-disjoint; with a mask this
reduction is only valid when the mask is disjoint from every swapped bit
(the mask-matching set is then invariant under each transposition, so the
per-pair masks never need rewriting).  A mask on a swapped bit with more
than one pair has no such reduction and raises ``NotImplementedError``
rather than shipping silently-wrong semantics.

Non-peer device pairs: the kernel transport needs P2P
access in both directions.  On a box where a device pair lacks it (the
4xA100 box is two NVLink pairs joined only by host PCIe), :class:`MultiSV`
either fails fast at construction, naming the pair and the global bit that
would cross it (``nonpeer_transport=None``, the default), or routes those
pairs through :class:`HostStagedTransport` (``nonpeer_transport="host"``): a
chunked, full-duplex exchange staged through NUMA-placed pinned host memory
(raw ``cudaHostAlloc`` on the writing device's node) -- each side
D2H-copies its moving region chunk by chunk into a ring of pinned slots and
the other side H2D-copies them crosswise on a second stream, so D2H of
chunk ``i`` overlaps H2D of chunk ``i-1`` on every device and both link
directions run at once.  Strided regions (``l < n_local-1`` or a residual
local mask) are gathered into a bounded device scratch chunk first and
scattered on arrival; the pipeline is fully asynchronous, so the device
pairs of one transposition run concurrently.  ``"host-all"`` forces the
staged path for every cross-device pair (a test / measurement aid).

Transports: every cross-device move goes through one of three
:class:`Transport` implementations, chosen by :meth:`_Xfer.transport_for`:

* :class:`PeerTransport` -- the ``mdsib_swap`` kernel: two-way on both
  devices (M5b), or a single p-side launch for a one-directional masked or
  strided copy.  Needs P2P in both directions, so it serves same-device
  pairs and peer-connected pairs (unless ``"host-all"``).
* :class:`DriverStagedCopy` -- one ``memcpyPeerAsync`` for the
  one-directional copy of a contiguous, unmasked half.  The driver moves
  it directly over P2P where enabled and stages it through host memory
  itself otherwise, so this shape of move takes it on *every* pair.
* :class:`HostStagedTransport` -- the chunked pinned-host pipeline above,
  for everything else on a non-peer pair (or any pair under ``"host-all"``).

The peer-or-host *route* of an ordered device pair is decided once per pair
(cached in :class:`_Xfer`) from the enabled peer pairs and the
``nonpeer_transport`` setting; the shape of the move (one-way, contiguous,
unmasked) then picks the kernel or the copy per call.  Which pairs a layout
needs and whether any of them is unreachable is settled once, at
construction, by :func:`plan_topology` (:class:`MultiGpuEngine` orders the
devices through it too); :meth:`MultiSV.swap_index_bits` does not re-check
it -- only a global<->global relabel, which changes the layout,
re-validates -- and the API entry point, which has no construction, checks
its pairs per call.
"""

from __future__ import annotations

import abc
import contextlib
import ctypes
import dataclasses
import os
import sys
import weakref

import numpy as np

import cupy as cp

from bluesv.ref.enums import DeviceNetworkType
from bluesv.ref.permute import (
    check_multi_device_swapped_bits,
    check_swapped_bits,
    swap_mask_and_value,
)

from ._helpers import grid_1d
from ._module import elem_type, kernel
from .api import _dtype
from .handle import get_handle

from . import api

__all__ = [
    "multi_device_swap_index_bits",
    "MultiSV",
    "enable_peer_access",
    "peer_matrix",
    "device_pairs_for_global_bit",
    "device_numa_cpus",
    "NONPEER_TRANSPORTS",
    "Transport",
    "PeerTransport",
    "DriverStagedCopy",
    "HostStagedTransport",
    "TopologyPlan",
    "plan_topology",
    "order_devices_by_topology",
]

#: accepted ``nonpeer_transport`` values: fail fast / stage non-peer pairs
#: through the host / stage *every* cross-device pair through the host
NONPEER_TRANSPORTS = (None, "host", "host-all")

_DEFAULT_CHUNK_MIB = 512
_DEFAULT_NBUF = 3
_MIN_CHUNK_BYTES = 32
#: cudaHostAlloc refuses single blocks above 2 GiB on the 4xA100 VM measured;
#: 1 GiB is the largest chunk worth measuring
_MAX_CHUNK_BYTES = 1 << 30
#: the effective staging chunk is also capped at ``sub_sv_bytes >>
#: _CHUNK_FRACTION_LOG2`` (1/32), but never below ``_CHUNK_FLOOR_BYTES``
#: unless the request or the sub-SV itself is smaller: the per-device
#: gather/scatter scratch (``chunk_bytes`` in total) then stays <= ~3 % of
#: the sub-SV at every n instead of a fixed 512 MiB that was 2x the sub-SV
#: at n=26; at n >= 34 total
#: (sub-SV >= 16 GiB at C64) the 512 MiB default is unaffected
_CHUNK_FRACTION_LOG2 = 5
_CHUNK_FLOOR_BYTES = 64 << 10
_HOST_ALLOC_PORTABLE = 1   # cudaHostAllocPortable


def _effective_chunk_bytes(chunk_bytes, sub_sv_bytes):
    """The staging chunk a :class:`MultiSV` actually hands its stager for
    a sub-SV of ``sub_sv_bytes``: the requested chunk clamped to the sub-SV
    (a moving region is at most a sub-SV) and to ``sub_sv_bytes // 32``
    (floor 64 KiB) -- an explicit tiny chunk (tests) is honoured as is.
    The stager floors the result to a power of two."""
    cap = max(int(sub_sv_bytes) >> _CHUNK_FRACTION_LOG2, _CHUNK_FLOOR_BYTES)
    return max(_MIN_CHUNK_BYTES, min(int(chunk_bytes), int(sub_sv_bytes), cap))


def peer_matrix(devices):
    """``{(i, j): bool}`` from ``cudaDeviceCanAccessPeer`` for every ordered
    pair of distinct devices (no side effects: nothing is enabled)."""
    devices = sorted({int(d) for d in devices})
    return {(i, j): bool(cp.cuda.runtime.deviceCanAccessPeer(i, j))
            for i in devices for j in devices if i != j}


def enable_peer_access(devices):
    """Enable P2P access for every accessible pair among ``devices``.

    Returns the set of ordered pairs ``(i, j)`` for which device ``i`` can
    now access device ``j``'s memory; pairs the driver refuses
    (``deviceCanAccessPeer`` false, or ``deviceEnablePeerAccess`` answering
    'unsupported') are simply absent, so callers can check both directions
    of a pair before touching peer memory.  Idempotent ('already enabled'
    counts as enabled); any other enable failure is re-raised.
    Required by the ``mdsib_swap`` kernel's peer loads/stores;
    ``memcpyPeerAsync`` works without it (the driver stages through host
    memory) but takes the same fast path once enabled.
    """
    devices = sorted({int(d) for d in devices})
    enabled = set()
    for i in devices:
        with cp.cuda.Device(i):
            for j in devices:
                if i == j or not cp.cuda.runtime.deviceCanAccessPeer(i, j):
                    continue
                try:
                    cp.cuda.runtime.deviceEnablePeerAccess(j)
                except cp.cuda.runtime.CUDARuntimeError as e:
                    if "PeerAccessAlreadyEnabled" not in str(e):
                        if "PeerAccessUnsupported" in str(e):
                            continue      # refused: recorded by absence
                        raise
                enabled.add((i, j))
    return enabled


def _peer_ok(enabled, i, j):
    """Both directions enabled (what the two-sided kernel needs)."""
    return i == j or ((i, j) in enabled and (j, i) in enabled)


def device_pairs_for_global_bit(sub_devices, g_bit):
    """Distinct ordered device pairs ``(dev(p), dev(p | 1<<g_bit))`` a
    global<->local transposition on ``g_bit`` exchanges over, in sub-SV
    order, same-device pairs excluded."""
    seen, out = set(), []
    for p, dp in enumerate(sub_devices):
        if (p >> g_bit) & 1:
            continue
        dq = sub_devices[p | (1 << g_bit)]
        if dp != dq and (dp, dq) not in seen:
            seen.add((dp, dq))
            out.append((dp, dq))
    return out


def _topology(sub_devices, n_global, enabled):
    """Per global bit, ``[(dp, dq, peer_ok), ...]`` over its device pairs."""
    return [[(dp, dq, _peer_ok(enabled, dp, dq))
             for dp, dq in device_pairs_for_global_bit(sub_devices, k)]
            for k in range(n_global)]


def _nonpeer_error(dp, dq, what):
    return RuntimeError(
        f"no peer access between devices {dp} and {dq} ({what}); the "
        f"mdsib_swap kernel needs P2P in both directions -- pass "
        f"nonpeer_transport=\"host\" to MultiSV (MultiGpuEngine does so "
        f"automatically) to stage this pair through pinned host memory, or "
        f"restrict the device set (CUDA_VISIBLE_DEVICES) to a peer-connected "
        f"group")


def _check_topology(topology, transport):
    """Fail fast, with ``transport`` ``None``, on a global bit that crosses
    a device pair without peer access."""
    if transport is None:
        for k, prs in enumerate(topology):
            for dp, dq, ok in prs:
                if not ok:
                    raise _nonpeer_error(dp, dq, f"global bit {k}")


def _host_global_bits(topology, transport):
    """Global bits whose exchange crosses at least one non-peer device pair
    (or every cross-device bit under ``"host-all"``)."""
    if transport == "host-all":
        return {k for k, prs in enumerate(topology) if prs}
    return {k for k, prs in enumerate(topology)
            if any(not ok for _, _, ok in prs)}


def order_devices_by_topology(devices, n_global, can_access):
    """Order ``2**n_global`` devices so the low global bits pair
    peer-connected devices.

    Sub-SV ``p`` lives on ``devices[p]`` and global bit ``k`` pairs ``p``
    with ``p ^ (1 << k)``, so the returned order decides which device pairs
    each bit exchanges over.  Greedy, level by level: at level ``k`` the
    groups of ``2**k`` devices built so far are paired, preferring a partner
    whose members are all mutually peer-accessible position by position
    (``can_access(a, b)`` in both directions); a group with no such partner
    takes the first free one.  For the 4xA100 box's ``{0-1, 2-3}`` this
    keeps ``[0, 1, 2, 3]`` (bit 0 over NVLink, bit 1 across the host); for
    ``{0-2, 1-3}`` it picks ``[0, 2, 1, 3]``; a fully connected box or a
    single pair is left in the given order.
    """
    devices = [int(d) for d in devices]
    n_global = int(n_global)
    if len(devices) != 1 << n_global:
        raise ValueError(f"expected {1 << n_global} devices, got {devices}")

    def linked(a, b):
        return a == b or (can_access(a, b) and can_access(b, a))

    groups = [[d] for d in devices]
    for _ in range(n_global):
        merged, used = [], set()
        for i, a in enumerate(groups):
            if i in used:
                continue
            used.add(i)
            free = [j for j in range(i + 1, len(groups)) if j not in used]
            partner = next(
                (j for j in free
                 if all(linked(x, y) for x, y in zip(a, groups[j]))),
                free[0])
            used.add(partner)
            merged.append(a + groups[partner])
        groups = merged
    return groups[0]


@dataclasses.dataclass(frozen=True)
class TopologyPlan:
    """What :func:`plan_topology` settled for a layout: ``devices_ordered``
    (sub-SV ``p`` lives on ``devices_ordered[p % len(devices_ordered)]``),
    ``topology`` -- per global bit ``[(dp, dq, peer_ok), ...]`` over the
    device pairs it exchanges over -- the ordered ``peer_pairs`` P2P is
    enabled for, the ``host_global_bits`` routed through the host, and the
    ``nonpeer_transport`` in effect."""
    devices_ordered: list
    topology: list
    peer_pairs: set
    host_global_bits: set
    nonpeer_transport: object


def plan_topology(devices, n_global, *, can_access=None, transport=None):
    """Settle, once, everything the transports need to know about a layout.

    Enables P2P among ``devices``; with ``can_access`` given first orders
    them so the low global bits pair peer-connected devices
    (:func:`order_devices_by_topology`, which needs exactly ``2**n_global``
    of them), otherwise keeps the given order (fewer devices than sub-SVs
    is allowed: sub-SVs go round-robin); maps every global bit to the
    device pairs it exchanges over and whether each has peer access; and
    decides the non-peer policy: ``transport`` is a ``nonpeer_transport``
    value, or ``"auto"`` for ``"host"`` when some global bit still crosses
    a non-peer pair and ``None`` otherwise.  With ``None`` in effect a
    global bit crossing a non-peer pair raises ``RuntimeError`` here,
    naming the pair and the bit -- never an asynchronous illegal address
    later.  This is the one place the peer-reachability of a layout is
    established; :class:`MultiSV` trusts the plan afterwards.
    """
    if transport != "auto" and transport not in NONPEER_TRANSPORTS:
        raise ValueError(
            f"nonpeer_transport must be one of {NONPEER_TRANSPORTS}, "
            f"got {transport!r}")
    n_global = int(n_global)
    devices = [int(d) for d in devices]
    if can_access is not None:
        devices = order_devices_by_topology(devices, n_global, can_access)
    peer_pairs = enable_peer_access(devices)
    sub_devices = [devices[p % len(devices)] for p in range(1 << n_global)]
    topology = _topology(sub_devices, n_global, peer_pairs)
    if transport == "auto":
        transport = ("host" if any(not ok for prs in topology
                                   for _, _, ok in prs) else None)
    _check_topology(topology, transport)
    return TopologyPlan(devices, topology, peer_pairs,
                        _host_global_bits(topology, transport), transport)


def _required_device_pairs(subs, n_local, pairs):
    """``[(dp, dq, description)]`` for every cross-device pair the given
    transpositions move data over (the API entry point's per-call check;
    :class:`MultiSV` settles this at construction instead)."""
    devs = [a.device.id for a in subs]
    out = []
    for a, b in (tuple(sorted(p)) for p in pairs):
        if b < n_local:
            continue
        if a >= n_local:
            g1, g2 = a - n_local, b - n_local
            flip = (1 << g1) | (1 << g2)
            for p, dp in enumerate(devs):
                if (p >> g1) & 1 or not (p >> g2) & 1:
                    continue
                dq = devs[p ^ flip]
                if dp != dq:
                    out.append((dp, dq, f"global bits {g1} and {g2}"))
        else:
            k = b - n_local
            out.extend((dp, dq, f"global bit {k}")
                       for dp, dq in device_pairs_for_global_bit(devs, k))
    return out


def _sub_sv_view(sv, n_local_index_bits, dtype):
    """Wrap a caller-owned sub-SV (device pointer or CuPy array) as a CuPy
    array with **correct device attribution**.

    Deliberately bypasses ``_helpers.device_sv``: its ``_SV_VIEWS`` cache
    wraps raw pointers as ``UnownedMemory(ptr, nbytes, None)`` with no
    ``device_id``, attributing the memory to the *current* device -- wrong
    attribution breaks peer copies, and going through
    it here would also poison the cache for single-device callers.
    """
    dtype = np.dtype(dtype)
    n = 1 << int(n_local_index_bits)
    if isinstance(sv, cp.ndarray):
        if sv.size != n:
            raise ValueError(
                "sub-state-vector size does not match n_local_index_bits")
        if sv.dtype != dtype:
            raise TypeError(f"sub-state-vector dtype {sv.dtype} != {dtype}")
        return sv.reshape(-1)
    ptr = int(sv)
    device = cp.cuda.runtime.pointerGetAttributes(ptr).device
    mem = cp.cuda.UnownedMemory(ptr, n * dtype.itemsize, None,
                                device_id=device)
    return cp.ndarray((n,), dtype=dtype, memptr=cp.cuda.MemoryPointer(mem, 0))


def _check_masked_multi_pair(pairs, mask):
    """Refuse the one masked case the sequential reduction cannot express.

    Sequential per-pair application equals the simultaneous product for
    disjoint pairs; with a mask that is disjoint from every swapped bit the
    matching set is invariant under each transposition, so applying the same
    mask per pair is still exact.  A mask *on* a swapped bit combined with
    more than one pair has no such reduction (the source mask refers to the
    original sigma) -- raise rather than ship silently-wrong semantics.
    """
    if len(pairs) > 1 and any(
            (mask >> a) & 1 or (mask >> b) & 1 for a, b in pairs):
        raise NotImplementedError(
            "masked multi-pair swap with the mask on a swapped bit is not "
            "supported: use a single pair, or a mask disjoint from the "
            "swapped bits")


# ------------------------------------------------------------------ transfers

def _stream_of(streams, dev):
    return streams.get(dev) if streams else None


def _fence_streams(devices, streams):
    """Every device's stream waits on every other's work recorded so far
    (event fence, no host synchronization) -- orders sequential swap pairs
    without a collective barrier, the M5b prerequisite for ever overlapping
    a swap with other work (M5e)."""
    events = []
    for d in devices:
        with cp.cuda.Device(d):
            e = cp.cuda.Event(block=False, disable_timing=True)
            s = _stream_of(streams, d)
            e.record(s if s is not None else cp.cuda.Stream.null)
            events.append((d, e))
    for d in devices:
        with cp.cuda.Device(d):
            s = _stream_of(streams, d)
            s = s if s is not None else cp.cuda.Stream.null
            for d2, e in events:
                if d2 != d:
                    s.wait_event(e)


class _Xfer:
    """Transport context shared by one call / one container: the per-device
    streams, the set of enabled peer pairs, the non-peer policy and the
    optional host stager -- and, derived from those once per ordered
    device pair, the transport each move takes (:meth:`transport_for`; see
    the module docstring)."""

    def __init__(self, streams, peer_pairs, transport=None, stager=None):
        if transport not in NONPEER_TRANSPORTS:
            raise ValueError(
                f"nonpeer_transport must be one of {NONPEER_TRANSPORTS}, "
                f"got {transport!r}")
        self.streams = streams
        self.peer_pairs = set(peer_pairs)
        self.transport = transport
        self.stager = stager
        self._peer = PeerTransport()
        self._copy = DriverStagedCopy()
        self._host = stager if stager is not None else _NoNonPeerTransport()
        self._routes = {}      # (dp, dq) -> self._peer | self._host

    def peer_ok(self, dp, dq):
        return _peer_ok(self.peer_pairs, dp, dq)

    def use_host(self, dp, dq):
        """Route this cross-device pair through the host stager?"""
        if dp == dq:
            return False
        if self.transport == "host-all":
            return True
        return not self.peer_ok(dp, dq)

    def route(self, dp, dq):
        """The pair's kernel-or-host transport, decided once per ordered
        pair from :meth:`use_host` and cached."""
        t = self._routes.get((dp, dq))
        if t is None:
            t = self._host if self.use_host(dp, dq) else self._peer
            self._routes[(dp, dq)] = t
        return t

    def transport_for(self, dp, dq, one_way, plain):
        """The transport for one move: a ``one_way`` copy of a ``plain``
        (contiguous, unmasked) half takes :class:`DriverStagedCopy` on every
        pair; everything else follows the pair's :meth:`route`."""
        if one_way and plain:
            return self._copy
        return self.route(dp, dq)


def _launch_swap(dev, sub_p, sub_q, l_bit, g0, g1, lmask, lvalue, write_p,
                 write_q, streams):
    """One ``mdsib_swap`` launch on ``dev`` owning element pairs [g0, g1)."""
    l = -1 if l_bit is None else l_bit
    ctype = elem_type(sub_p.dtype)
    if (sub_p.dtype == np.complex64 and l != 0 and not (lmask & 1)
            and not (g0 & 1 or g1 & 1)
            and not ((int(sub_p.data.ptr) | int(sub_q.data.ptr)) & 15)):
        # amplitude bit 0 is untouched by the transposition and the mask, so
        # this is the same exchange on 16-byte elements (adjacent C64 pairs
        # = one C128): half the link transactions per byte, which is worth
        # ~4% duplex bandwidth on NVLink -- a pure reinterpretation,
        # bit-exact
        ctype = elem_type(np.dtype(np.complex128))
        l, g0, g1 = l - 1 if l >= 0 else -1, g0 >> 1, g1 >> 1
        lmask, lvalue = lmask >> 1, lvalue >> 1
    with cp.cuda.Device(dev):
        fn = kernel(f"mdsib_swap<{ctype}>")
        blocks, threads = grid_1d(g1 - g0)
        stream = _stream_of(streams, dev)
        with (stream if stream is not None else contextlib.nullcontext()):
            fn((blocks,), (threads,),
               (np.uint64(sub_p.data.ptr), np.uint64(sub_q.data.ptr),
                np.int32(l), np.int64(g0), np.int64(g1), np.int64(lmask),
                np.int64(lvalue),
                np.int32(bool(write_p)), np.int32(bool(write_q))))


class Transport(abc.ABC):
    """One way of moving one device pair's data for one transposition.

    ``sub_p`` is the side whose swapped global bit is 0, ``sub_q`` its peer.
    With ``l_bit`` set the moving regions are p's ``l=1`` half and q's
    ``l=0`` half; with ``l_bit`` ``None`` (global<->global) the whole buffers
    move.  ``write_p`` / ``write_q`` are the host-side source-mask direction
    gates (at least one is set); ``lmask``/``lvalue`` the residual local
    mask (never containing ``l_bit``); ``pair_idx`` numbers the pairs of one
    transposition so concurrently in-flight host pipelines get disjoint
    staging rings.  Everything is issued on ``streams`` (per device);
    nothing here synchronizes the host -- the caller fences.
    """

    @abc.abstractmethod
    def exchange(self, streams, sub_p, sub_q, l_bit, n_local, write_p,
                 write_q, lmask, lvalue, pair_idx=0):
        raise NotImplementedError


class PeerTransport(Transport):
    """The ``mdsib_swap`` kernel over P2P.  A two-way move (both writes
    enabled) is the M5b full-duplex exchange: the kernel launched on *both*
    devices concurrently, each owning half the element pairs on its own
    stream -- in place, no staging, each GPU driving one link direction.
    A one-directional masked or strided copy is a single p-side launch.
    Needs peer access in both directions (same-device pairs qualify)."""

    def exchange(self, streams, sub_p, sub_q, l_bit, n_local, write_p,
                 write_q, lmask, lvalue, pair_idx=0):
        dp, dq = sub_p.device.id, sub_q.device.id
        count = 1 << (n_local - 1) if l_bit is not None else 1 << n_local
        if write_p and write_q:
            half = count >> 1
            if dp == dq or half == 0:
                _launch_swap(dp, sub_p, sub_q, l_bit, 0, count, lmask, lvalue,
                             True, True, streams)
            else:
                _launch_swap(dp, sub_p, sub_q, l_bit, 0, half, lmask, lvalue,
                             True, True, streams)
                _launch_swap(dq, sub_p, sub_q, l_bit, half, count, lmask,
                             lvalue, True, True, streams)
            return
        _launch_swap(dp, sub_p, sub_q, l_bit, 0, count, lmask, lvalue,
                     write_p, write_q, streams)


class DriverStagedCopy(Transport):
    """One ``memcpyPeerAsync`` for the one-directional copy of a contiguous,
    unmasked moving half (``l_bit`` the top local bit, or a whole-buffer
    global<->global move).  The driver copies directly over P2P where it is
    enabled and stages through host memory itself otherwise, so this shape
    of move takes it on every pair -- it is what keeps the one-way
    contiguous copy off the pinned-host pipeline on a non-peer pair."""

    def exchange(self, streams, sub_p, sub_q, l_bit, n_local, write_p,
                 write_q, lmask, lvalue, pair_idx=0):
        dp, dq = sub_p.device.id, sub_q.device.id
        count = 1 << (n_local - 1) if l_bit is not None else 1 << n_local
        itemsize = sub_p.dtype.itemsize
        nbytes = count * itemsize
        pp = int(sub_p.data.ptr) + (count * itemsize if l_bit is not None
                                    else 0)
        pq = int(sub_q.data.ptr)
        stream = _stream_of(streams, dp)
        with cp.cuda.Device(dp):
            sptr = stream.ptr if stream is not None else 0
            if write_p:
                cp.cuda.runtime.memcpyPeerAsync(pp, dp, pq, dq, nbytes, sptr)
            else:
                cp.cuda.runtime.memcpyPeerAsync(pq, dq, pp, dp, nbytes, sptr)


class _NoNonPeerTransport(Transport):
    """The host route when no stager was configured (``nonpeer_transport``
    ``None``).  :func:`plan_topology` makes it unreachable for every
    global<->local move; a masked global<->global physical move between
    devices differing in two global bits can still land here, and gets the
    same fail-fast error."""

    def exchange(self, streams, sub_p, sub_q, l_bit, n_local, write_p,
                 write_q, lmask, lvalue, pair_idx=0):
        raise _nonpeer_error(
            sub_p.device.id, sub_q.device.id,
            "global<->global pair" if l_bit is None else f"local bit {l_bit}")


def _transfer(xfer, sub_p, sub_q, l_bit, n_local, write_p, write_q, lmask,
              lvalue, pair_idx=0):
    """Move one device pair's data for one transposition through the
    transport :meth:`_Xfer.transport_for` picks for it (argument contract:
    :class:`Transport`; the three transports: module docstring).  A fully
    gated move (neither write enabled) is a no-op."""
    if not (write_p or write_q):
        return
    plain = lmask == 0 and (l_bit is None or l_bit == n_local - 1)
    xfer.transport_for(sub_p.device.id, sub_q.device.id, write_p != write_q,
                       plain).exchange(xfer.streams, sub_p, sub_q, l_bit,
                                       n_local, write_p, write_q, lmask,
                                       lvalue, pair_idx)


def _global_local_pair(xfer, subs, n_local, g_bit, l_bit, mask, value):
    """One (G, l) transposition across every device pair differing in G."""
    gm, gv = mask >> n_local, value >> n_local
    l_in_mask = (mask >> l_bit) & 1
    lv_at_l = (value >> l_bit) & 1
    lmask = mask & ((1 << n_local) - 1) & ~(1 << l_bit)
    lvalue = value & lmask
    pair_idx = 0
    for p in range(len(subs)):
        if (p >> g_bit) & 1:
            continue
        q = p | (1 << g_bit)
        # p-side destinations (l=1) have sources on q with l=0, and vice versa
        write_p = (q & gm) == gv and (not l_in_mask or lv_at_l == 0)
        write_q = (p & gm) == gv and (not l_in_mask or lv_at_l == 1)
        _transfer(xfer, subs[p], subs[q], l_bit, n_local, write_p, write_q,
                  lmask, lvalue, pair_idx)
        pair_idx += 1


def _global_global_pair(xfer, subs, n_local, g1, g2, mask, value):
    """One (G1, G2) transposition: whole-sub-SV moves (physical, not relabel)."""
    gm, gv = mask >> n_local, value >> n_local
    lmask = mask & ((1 << n_local) - 1)
    lvalue = value & lmask
    flip = (1 << g1) | (1 << g2)
    pair_idx = 0
    for p in range(len(subs)):
        if (p >> g1) & 1 or not (p >> g2) & 1:
            continue
        q = p ^ flip
        _transfer(xfer, subs[p], subs[q], None, n_local,
                  (q & gm) == gv, (p & gm) == gv, lmask, lvalue, pair_idx)
        pair_idx += 1


# ------------------------------------------------------ host-staged transport

def _region_bits(n_local, l_bit, side, lmask, lvalue):
    """Which local index bits are pinned (and to what) for one side's moving
    region, and the free bits in descending order.

    ``side`` is 1 for the ``sub_p`` side (its ``l=1`` half moves) and 0 for
    ``sub_q``; the residual mask pins its bits identically on both sides, so
    the free bits -- which enumerate the element pairs in the same order as
    the kernel's ``g`` -- coincide for the two sides.
    """
    fixed = {}
    if l_bit is not None:
        fixed[int(l_bit)] = int(side)
    for b in range(n_local):
        if (lmask >> b) & 1:
            fixed[b] = (lvalue >> b) & 1
    free = [b for b in range(n_local - 1, -1, -1) if b not in fixed]
    return fixed, free


def _strided_view(sub, fixed, free):
    """CuPy view of ``sub``'s elements whose ``fixed`` bits hold the given
    values, the ``free`` bits (descending) forming the C-order axes.
    Adjacent free bits merge into one axis, so a fully contiguous region is
    a 1-D contiguous view (``flags.c_contiguous``)."""
    itemsize = sub.dtype.itemsize
    offset = sum(v << b for b, v in fixed.items())
    shape, strides = [], []
    i = 0
    while i < len(free):
        hi = lo = free[i]
        while i + 1 < len(free) and free[i + 1] == lo - 1:
            i += 1
            lo -= 1
        shape.append(1 << (hi - lo + 1))
        strides.append((1 << lo) * itemsize)
        i += 1
    if not shape:
        shape, strides = [1], [itemsize]
    return cp.ndarray(tuple(shape), dtype=sub.dtype,
                      memptr=sub.data + offset * itemsize,
                      strides=tuple(strides))


def _chunk_views(sub, fixed, free, log2_chunk):
    """The region split into ``2**(len(free) - k)`` chunk views of
    ``2**k`` elements each (``k = min(log2_chunk, len(free))``), in flat
    order: chunk ``i`` pins the top free bits to the bits of ``i``."""
    nfree = len(free)
    k = min(int(log2_chunk), nfree)
    high, low = free[:nfree - k], free[nfree - k:]
    views = []
    for ci in range(1 << len(high)):
        f = dict(fixed)
        for j, b in enumerate(high):          # high[0] is the most significant
            f[b] = (ci >> (len(high) - 1 - j)) & 1
        views.append(_strided_view(sub, f, low))
    return views


def _trailing_contiguous(free):
    """How many of the lowest free bits form the run ``t-1, ..., 0`` -- a
    chunk of at most ``2**t`` elements is a contiguous slice."""
    t = 0
    while t < len(free) and free[len(free) - 1 - t] == t:
        t += 1
    return t


# ----------------------------------------------- NUMA-placed pinned memory

def _parse_cpulist(spec):
    cpus = set()
    for part in spec.strip().split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def device_numa_cpus(dev):
    """``(numa_node, cpus)`` of the CPUs local to CUDA device ``dev`` from
    sysfs (``/sys/bus/pci/devices/<bdf>/{numa_node,local_cpulist}``),
    restricted to this process's affinity mask; ``(None, None)`` when
    unavailable (non-Linux, no sysfs, a single node, or a mask that leaves
    no local CPU)."""
    try:
        p = cp.cuda.runtime.getDeviceProperties(int(dev))
        bdf = (f"{p.get('pciDomainID', 0):04x}:{p.get('pciBusID', 0):02x}:"
               f"{p.get('pciDeviceID', 0):02x}.0")
        base = f"/sys/bus/pci/devices/{bdf}"
        with open(f"{base}/numa_node") as f:
            node = int(f.read())
        if node < 0:
            return None, None
        with open(f"{base}/local_cpulist") as f:
            cpus = _parse_cpulist(f.read())
        cpus &= set(os.sched_getaffinity(0))
    except (OSError, ValueError, KeyError, AttributeError,
            cp.cuda.runtime.CUDARuntimeError):
        return None, None
    return (node, cpus) if cpus else (None, None)


@contextlib.contextmanager
def _cpu_affinity(cpus):
    """Bind the calling thread to ``cpus`` for the block (no-op when
    ``cpus`` is empty/None or affinity cannot be set); yields whether the
    binding took effect."""
    if not cpus or not hasattr(os, "sched_setaffinity"):
        yield False
        return
    try:
        saved = os.sched_getaffinity(0)
        os.sched_setaffinity(0, set(cpus))
    except OSError:
        yield False
        return
    try:
        yield True
    finally:
        os.sched_setaffinity(0, saved)


def _free_pinned(rt, device_cls, ptr, devices):
    """Finalizer body of :class:`_PinnedBlock`: synchronize every device
    that may still be copying into or out of the block, then
    ``cudaFreeHost`` it.  Never raises -- it runs from ``weakref.finalize``,
    possibly while a ``MultiSV`` dropped without ``close()`` still has
    copies in flight -- and does nothing once the interpreter is finalizing
    (the runtime may already be torn down; the OS reclaims the pages)."""
    if rt is None or device_cls is None or sys.is_finalizing():
        return
    for d in devices:
        try:
            with device_cls(d):
                rt.deviceSynchronize()
        except Exception:
            pass
    try:
        rt.freeHost(ptr)
    except Exception:
        pass


class _PinnedBlock:
    """One raw ``cudaHostAlloc`` block (portable), freed with
    ``cudaFreeHost`` when the object dies -- after synchronizing
    ``devices`` (every device that copies into or out of it), so a block
    is never released under an in-flight copy even when its owner was
    garbage-collected instead of closed.

    Deliberately not CuPy's pinned pool: the pool recycles freed blocks
    across allocations, which silently defeats per-buffer NUMA placement.
    With ``cpus`` given, the allocation *and* a first touch (memset) run with
    the thread bound to those CPUs, so the pages land on their node -- the
    only placement mechanism that works where ``set_mempolicy`` is blocked;
    ``placed`` records whether that happened.
    """

    def __init__(self, nbytes, cpus=None, devices=()):
        rt = cp.cuda.runtime
        self.nbytes = int(nbytes)
        self.devices = tuple(int(d) for d in devices)
        with _cpu_affinity(cpus) as bound:
            self.ptr = rt.hostAlloc(self.nbytes, _HOST_ALLOC_PORTABLE)
            ctypes.memset(self.ptr, 0, self.nbytes)     # first touch
        self.placed = bool(bound)
        self._finalizer = weakref.finalize(
            self, _free_pinned, rt, cp.cuda.Device, self.ptr, self.devices)
        self._finalizer.atexit = False   # the runtime may be gone by then

    def free(self):
        self._finalizer()


class HostStagedTransport(Transport):
    """Chunked, full-duplex exchange through pinned host memory for device
    pairs without peer access.

    Per pair ``(p on dp, q on dq)`` and chunk ``i`` of the moving regions
    (both sides' regions are enumerated by the same free-bit order, so chunk
    ``i`` of p pairs with chunk ``i`` of q):

    * ``S_p`` (the device's main stream) D2H-copies p's chunk into pinned
      slot ``A[i % nbuf]``; ``S_q`` does the same for q's chunk into
      ``B[i % nbuf]`` -- the *out* streams;
    * ``S_q2`` (the device's second stream) waits for both D2H copies of
      chunk ``i`` -- p's, whose bytes it needs, and q's, whose region it is
      about to overwrite in place -- then H2D-copies ``A[i % nbuf]`` into q's
      chunk; ``S_p2`` does the crosswise copy into p's chunk -- the *in*
      streams;
    * the D2H of chunk ``i + nbuf`` reuses a slot, so it waits for the H2D
      that read it (chunk ``i``).

    D2H of chunk ``i`` therefore overlaps H2D of chunk ``i-1`` on each
    device, both link directions run at once, the ring bounds pinned memory
    to ``2 * nbuf * chunk_bytes`` per pair in flight, and every step is
    asynchronous, so the device pairs of one transposition proceed
    concurrently until the caller's fence.  Each ring is a set of raw
    ``cudaHostAlloc`` blocks (:class:`_PinnedBlock`) allocated and
    first-touched with the thread bound to the CPUs local to the device
    that D2H-copies into it: on the 4xA100 box that "source" placement is
    what lets a GPU's D2H and H2D overlap (19 GB/s per direction duplex vs
    13 unplaced, and both cross pairs at full rate concurrently instead of
    sharing one ~38 GB/s ceiling).  Regions whose chunks are not
    contiguous (``l < n_local-1`` with rows shorter than a chunk, or a
    residual local mask) are gathered into a per-device scratch chunk on the
    out stream before the D2H and scattered from one on the in stream after
    the H2D (plain CuPy strided copies); the chunk halves for that case, so
    device scratch never exceeds ``chunk_bytes`` per device -- and
    :class:`MultiSV` caps the chunk at 1/32 of the sub-SV
    (:func:`_effective_chunk_bytes`), so that scratch is <= ~3 % of the
    sub-SV at every size.  Correctness:
    each region chunk is read out before anything lands in it, and pair
    ownership is exclusive, so the bytes are exactly those ``mdsib_swap``
    would exchange.
    """

    def __init__(self, devices, chunk_bytes, nbuf=_DEFAULT_NBUF, numa=True):
        chunk_bytes = int(chunk_bytes)
        if chunk_bytes < _MIN_CHUNK_BYTES:
            raise ValueError(
                f"nonpeer_chunk_bytes must be >= {_MIN_CHUNK_BYTES}, got "
                f"{chunk_bytes}")
        chunk_bytes = min(chunk_bytes, _MAX_CHUNK_BYTES)
        self.chunk_bytes = 1 << (chunk_bytes.bit_length() - 1)  # pow2 floor
        self.nbuf = max(1, int(nbuf))
        self.devices = [int(d) for d in devices]
        self.streams2 = {}
        for d in self.devices:
            with cp.cuda.Device(d):
                self.streams2[d] = cp.cuda.Stream(non_blocking=True)
        # NUMA placement: the ring a device D2H-copies into lives on that
        # device's node (the probe's "src" placement, the only one that lets
        # D2H and H2D overlap on a link); None -> no placement
        self.numa = {}        # device -> (node, cpus)
        if numa:
            self.numa = {d: device_numa_cpus(d) for d in self.devices}
        self._rings = {}      # (source device, pair idx) -> [_PinnedBlock]
        self._scratch = {}    # device -> (out, in) uint8 arrays
        self.chunks_staged = 0
        self.bytes_staged = 0

    @property
    def placement(self):
        """``{device: numa_node}`` of the rings actually placed so far."""
        return {d: self.numa[d][0] for (d, _), ring in self._rings.items()
                if ring and ring[0].placed}

    @property
    def pinned_bytes(self):
        return sum(b.nbytes for ring in self._rings.values() for b in ring)

    @property
    def scratch_bytes(self):
        """Device gather/scatter scratch allocated so far, summed over
        devices (``chunk_bytes`` per device that has staged a strided
        region, 0 for one that has not)."""
        return sum(a.nbytes + b.nbytes for a, b in self._scratch.values())

    def close(self):
        for d in self.devices:            # nothing may still read the rings
            with cp.cuda.Device(d):
                cp.cuda.runtime.deviceSynchronize()
        for ring in self._rings.values():
            for b in ring:
                b.free()
        self._rings = {}
        self._scratch = {}
        self.streams2 = {}

    def preallocate(self, sub_devices, xfer):
        """Allocate up front the rings every host-routed global<->local
        transposition will use (same enumeration as
        :func:`_global_local_pair`), so the pinning cost -- about 0.7 s per
        GiB on the 4xA100 box, 6 GiB at the defaults -- is paid at
        construction rather than inside the first timed swap."""
        n_sub = len(sub_devices)
        for k in range(n_sub.bit_length() - 1):
            pair_idx = 0
            for p in range(n_sub):
                if (p >> k) & 1:
                    continue
                dp, dq = sub_devices[p], sub_devices[p | (1 << k)]
                if xfer.use_host(dp, dq):
                    self._ring(dp, pair_idx)
                    self._ring(dq, pair_idx)
                pair_idx += 1

    def _ring(self, src_dev, pair_idx):
        """The ring device ``src_dev`` D2H-copies into for pair ``pair_idx``
        of a transposition (a device may drive several pairs at once under
        round-robin layouts, hence the pair index in the key)."""
        key = (src_dev, pair_idx)
        ring = self._rings.get(key)
        if ring is None:
            _, cpus = self.numa.get(src_dev, (None, None))
            ring = [_PinnedBlock(self.chunk_bytes, cpus, self.devices)
                    for _ in range(self.nbuf)]
            self._rings[key] = ring
        return ring

    def _scratch_for(self, dev, dtype, count):
        """(out, in) device scratch views of ``count`` elements on ``dev``.

        Allocated once per device at the fixed size ``chunk_bytes // 2``
        each (the strided chunk never exceeds that; ``chunk_bytes`` is at
        most 1/32 of the sub-SV under :class:`MultiSV`) and never
        reallocated: CuPy's pool is not stream-aware, so a freed-and-reused
        scratch could be handed out while an earlier pipeline's async
        copies still run.
        """
        nbytes = count * np.dtype(dtype).itemsize
        got = self._scratch.get(dev)
        if got is None:
            size = max(self.chunk_bytes // 2, nbytes)
            with cp.cuda.Device(dev):
                got = (cp.empty(size, cp.uint8), cp.empty(size, cp.uint8))
            self._scratch[dev] = got
        assert got[0].nbytes >= nbytes
        return tuple(a[:nbytes].view(dtype) for a in got)

    def exchange(self, streams, sub_p, sub_q, l_bit, n_local, write_p,
                 write_q, lmask, lvalue, pair_idx=0):
        rt = cp.cuda.runtime
        dp, dq = sub_p.device.id, sub_q.device.id
        dtype = sub_p.dtype
        itemsize = dtype.itemsize
        fixed_p, free = _region_bits(n_local, l_bit, 1, lmask, lvalue)
        fixed_q, _ = _region_bits(n_local, l_bit, 0, lmask, lvalue)
        log2c = max(0, (self.chunk_bytes // itemsize).bit_length() - 1)
        log2c = min(log2c, len(free))
        contiguous = log2c <= _trailing_contiguous(free)
        if not contiguous:
            # gather/scatter through device scratch: halve the chunk so the
            # two scratch buffers together stay within chunk_bytes (Q7)
            log2c = max(0, log2c - 1)
            contiguous = log2c <= _trailing_contiguous(free)
        count = 1 << log2c
        cbytes = count * itemsize
        views_p = _chunk_views(sub_p, fixed_p, free, log2c)
        views_q = _chunk_views(sub_q, fixed_q, free, log2c)
        nchunks = len(views_p)
        assert len(views_q) == nchunks
        assert all(v.size == count for v in views_p)

        S_p, S_q = streams[dp], streams[dq]
        S_p2, S_q2 = self.streams2[dp], self.streams2[dq]
        ring_a = self._ring(dp, pair_idx) if write_q else None  # p -> q
        ring_b = self._ring(dq, pair_idx) if write_p else None  # q -> p
        scr_p = scr_q = None
        if not contiguous:
            scr_p = self._scratch_for(dp, dtype, count)
            scr_q = self._scratch_for(dq, dtype, count)

        def ev(dev):
            with cp.cuda.Device(dev):
                return cp.cuda.Event(block=False, disable_timing=True)

        ev_out_p = [ev(dp) for _ in range(nchunks)]   # p's chunk read out
        ev_out_q = [ev(dq) for _ in range(nchunks)]   # q's chunk read out
        ev_in_p = [ev(dp) for _ in range(nchunks)]    # landed in p (slot free)
        ev_in_q = [ev(dq) for _ in range(nchunks)]    # landed in q (slot free)

        def read_out(dev, S_out, view, scratch, slot, ev_slot_free, ev_done):
            """D2H one chunk of ``view`` into pinned ``slot`` on ``S_out``."""
            with cp.cuda.Device(dev):
                if ev_slot_free is not None:
                    S_out.wait_event(ev_slot_free)
                src = view
                if scratch is not None:
                    with S_out:
                        src = scratch[0].reshape(view.shape)
                        src[...] = view          # strided gather, on-device
                rt.memcpyAsync(slot.ptr, src.data.ptr, cbytes,
                               rt.memcpyDeviceToHost, S_out.ptr)
                ev_done.record(S_out)

        def write_in(dev, S_in, view, scratch, slot, waits, ev_done):
            """H2D pinned ``slot`` into one chunk of ``view`` on ``S_in``."""
            with cp.cuda.Device(dev):
                for e in waits:
                    S_in.wait_event(e)
                dst = view
                if scratch is not None:
                    dst = scratch[1].reshape(view.shape)
                rt.memcpyAsync(dst.data.ptr, slot.ptr, cbytes,
                               rt.memcpyHostToDevice, S_in.ptr)
                if scratch is not None:
                    with S_in:
                        view[...] = dst          # strided scatter, on-device
                ev_done.record(S_in)

        for i in range(nchunks):
            j = i - self.nbuf   # the chunk whose H2D last used this slot
            # -- out: read both regions' chunk i before anything lands in it
            if write_q:
                read_out(dp, S_p, views_p[i], scr_p, ring_a[i % self.nbuf],
                         ev_in_q[j] if j >= 0 else None, ev_out_p[i])
            else:
                with cp.cuda.Device(dp):
                    ev_out_p[i].record(S_p)  # marker: p's prior work done
            if write_p:
                read_out(dq, S_q, views_q[i], scr_q, ring_b[i % self.nbuf],
                         ev_in_p[j] if j >= 0 else None, ev_out_q[i])
            else:
                with cp.cuda.Device(dq):
                    ev_out_q[i].record(S_q)
            # -- in: crosswise, once chunk i of BOTH sides is out
            if write_q:
                write_in(dq, S_q2, views_q[i], scr_q, ring_a[i % self.nbuf],
                         (ev_out_p[i], ev_out_q[i]), ev_in_q[i])
            if write_p:
                write_in(dp, S_p2, views_p[i], scr_p, ring_b[i % self.nbuf],
                         (ev_out_q[i], ev_out_p[i]), ev_in_p[i])
        # rejoin the main streams so the caller's fence covers the in-streams
        if write_p:
            with cp.cuda.Device(dp):
                S_p.wait_event(ev_in_p[-1])
        if write_q:
            with cp.cuda.Device(dq):
                S_q.wait_event(ev_in_q[-1])
        self.chunks_staged += nchunks * (int(write_p) + int(write_q))
        self.bytes_staged += nchunks * cbytes * (int(write_p) + int(write_q))


def _default_chunk_bytes():
    mib = os.environ.get("BLUESV_NONPEER_CHUNK_MIB")
    return int((float(mib) if mib else _DEFAULT_CHUNK_MIB) * (1 << 20))


def _default_nbuf():
    nbuf = os.environ.get("BLUESV_NONPEER_NBUF")
    return int(nbuf) if nbuf else _DEFAULT_NBUF


def _default_numa():
    return os.environ.get("BLUESV_NONPEER_NUMA", "1") not in ("0", "false",
                                                              "no")


# ============================================================ API-compatible

def multi_device_swap_index_bits(
    handles, n_handles, sub_svs, sv_data_type, n_global_index_bits,
    n_local_index_bits, swapped_bits, n_swapped_bits, mask_bit_string,
    mask_ordering, mask_len, device_network_type,
):
    """``custatevecMultiDeviceSwapIndexBits``: swap bits across sub-SVs in place.

    Mirrors the real binding's signature and semantics (see module docstring
    for the pinned conventions).  bluesv supports the square layout only --
    one handle and one caller-owned sub-SV per device,
    ``n_handles == 2**n_global_index_bits`` -- which is what the M4c runner
    needs; the real library's ``nDevices < 2^nGlobalIndexBits`` layouts are
    rejected.  Each handle must have been created with its device current;
    the transfers run on the handles' streams and the call returns with all
    involved devices synchronized (as in-place cross-device data movement,
    the op is a collective barrier anyway).  Like the real library, every
    device pair the call moves data over must have peer access; a non-peer
    pair raises ``RuntimeError`` before any transfer (use :class:`MultiSV`
    with ``nonpeer_transport="host"`` for such boxes).
    """
    n_global = int(n_global_index_bits)
    n_local = int(n_local_index_bits)
    dtype = _dtype(sv_data_type)
    DeviceNetworkType(int(device_network_type))  # hint only, validated+ignored
    pairs = check_multi_device_swapped_bits(
        list(swapped_bits)[: int(n_swapped_bits)], n_global, n_local)
    mask, value = swap_mask_and_value(
        list(mask_bit_string or ())[: int(mask_len)],
        list(mask_ordering or ())[: int(mask_len)], n_global + n_local)
    _check_masked_multi_pair(pairs, mask)

    n_sub = 1 << n_global
    handles = list(handles)
    if int(n_handles) != n_sub or len(handles) < n_sub:
        raise ValueError(
            f"bluesv supports the square layout only: n_handles "
            f"({n_handles}) must equal 2**n_global_index_bits ({n_sub})")
    sub_svs = list(sub_svs)
    if len(sub_svs) != n_sub:
        raise ValueError(
            f"expected {n_sub} sub-state-vectors, got {len(sub_svs)}")

    subs = [_sub_sv_view(s, n_local, dtype) for s in sub_svs]
    devices = sorted({a.device.id for a in subs})
    xfer = _Xfer({}, enable_peer_access(devices))
    for dp, dq, what in _required_device_pairs(subs, n_local, pairs):
        if not xfer.peer_ok(dp, dq):
            raise _nonpeer_error(dp, dq, what)
    for h, a in zip(handles[:n_sub], subs):
        xfer.streams.setdefault(a.device.id, get_handle(h)._stream)
    streams = xfer.streams

    def _sync_all():
        for d in devices:
            with cp.cuda.Device(d):
                cp.cuda.runtime.deviceSynchronize()

    _sync_all()          # order against the caller's pending work, any stream
    for k, (a, b) in enumerate(tuple(sorted(p)) for p in pairs):
        if a >= n_local:
            _global_global_pair(xfer, subs, n_local, a - n_local,
                                b - n_local, mask, value)
        else:
            _global_local_pair(xfer, subs, n_local, b - n_local, a,
                               mask, value)
        if k + 1 < len(pairs):
            _fence_streams(devices, streams)  # each pair sees the previous
        else:
            _sync_all()  # collective barrier at the API boundary, as before


# ==================================================================== MultiSV

class MultiSV:
    """``2**n_global`` sub-state-vectors spread over the visible devices, with
    one bluesv handle and one non-default stream per device -- the storage
    layer the M4c multi-GPU runner drives.

    Sub-SV ``p`` lives on ``devices[p % len(devices)]`` (round-robin, so a
    4-sub-SV layout is testable on 2 GPUs); with ``len(devices) == 2**
    n_global`` that is the standard one-per-device layout.  Because the
    container owns its buffers, a global<->global transposition is a pure
    relabel -- no data moves -- whenever the (masked) semantics amount to a
    full exchange; sub-SV devices are therefore always read off the arrays,
    never assumed from the index.

    ``nonpeer_transport``: ``None`` raises ``RuntimeError``
    at construction, naming the device pair and global bit, if any
    global<->local transposition would cross a device pair without P2P
    access; ``"host"`` stages such pairs through pinned host memory
    (:class:`HostStagedTransport`, chunk ``nonpeer_chunk_bytes`` -- default
    ``$BLUESV_NONPEER_CHUNK_MIB`` MiB or 512 MiB, clamped to 1 GiB, to the
    sub-SV size and to 1/32 of it (floor 64 KiB; the device gather/scatter
    scratch for strided victims is one chunk per device, so this keeps
    peak device memory <= ~1.03x the sub-SV at every n; unaffected at
    n >= 34 total) -- ring of ``nonpeer_nbuf`` slots per direction, default
    ``$BLUESV_NONPEER_NBUF`` or 3, the rings NUMA-placed on the writing
    device's node unless ``nonpeer_numa=False`` / ``BLUESV_NONPEER_NUMA=0``);
    ``"host-all"`` stages every cross-device pair that way.  ``topology``
    records, per global bit, the device pairs it exchanges over and whether
    each has peer access.

    The layout -- device order, peer pairs, topology, non-peer policy -- is
    settled once by :func:`plan_topology`: either computed here from
    ``devices`` / ``nonpeer_transport``, or handed in as ``plan`` (a
    :class:`TopologyPlan`; :class:`MultiGpuEngine` builds one that also
    orders the devices), in which case those two kwargs stay ``None``.
    """

    def __init__(self, n_global_index_bits, n_local_index_bits,
                 dtype=np.complex64, devices=None, nonpeer_transport=None,
                 nonpeer_chunk_bytes=None, nonpeer_nbuf=None,
                 nonpeer_numa=None, plan=None):
        self.n_global = int(n_global_index_bits)
        self.n_local = int(n_local_index_bits)
        self.dtype = np.dtype(dtype)
        n_sub = 1 << self.n_global
        if nonpeer_transport not in NONPEER_TRANSPORTS:
            raise ValueError(
                f"nonpeer_transport must be one of {NONPEER_TRANSPORTS}, "
                f"got {nonpeer_transport!r}")
        if plan is None:
            if devices is None:
                devices = range(min(n_sub, cp.cuda.runtime.getDeviceCount()))
            plan = plan_topology(devices, self.n_global,
                                 transport=nonpeer_transport)
        elif devices is not None or nonpeer_transport is not None:
            raise ValueError("pass either plan or devices/nonpeer_transport")
        elif len(plan.topology) != self.n_global:
            raise ValueError(
                f"plan is for {len(plan.topology)} global bits, not "
                f"{self.n_global}")
        self.devices = list(plan.devices_ordered)
        self.nonpeer_transport = nonpeer_transport = plan.nonpeer_transport
        self.peer_pairs = plan.peer_pairs
        self.topology = plan.topology
        sub_devices = [self.devices[p % len(self.devices)]
                       for p in range(n_sub)]
        # everything below is released by close(), which also runs on the
        # failure path so a stager that cannot pin its rings (or a sub-SV
        # that does not fit) leaks neither handles nor streams
        self._streams, self._handles = {}, {}
        self._stager = self._xfer = None
        self._requested_chunk_bytes = None
        self.sub_svs = []
        try:
            self._build(nonpeer_transport, sub_devices, nonpeer_chunk_bytes,
                        nonpeer_nbuf, nonpeer_numa)
        except BaseException:
            with contextlib.suppress(Exception):
                self.close()
            raise

    def _build(self, nonpeer_transport, sub_devices, nonpeer_chunk_bytes,
               nonpeer_nbuf, nonpeer_numa):
        n_sub = len(sub_devices)
        for d in self.devices:
            with cp.cuda.Device(d):
                self._streams[d] = cp.cuda.Stream(non_blocking=True)
                self._handles[d] = api.create()
                api.set_stream(self._handles[d], self._streams[d])
        if nonpeer_transport is not None:
            chunk = (nonpeer_chunk_bytes if nonpeer_chunk_bytes is not None
                     else _default_chunk_bytes())
            self._requested_chunk_bytes = int(chunk)
            # a moving region is at most a sub-SV (whole-buffer masked
            # global<->global moves), so never pin more than that per slot;
            # and cap at 1/32 of the sub-SV so the device scratch a strided
            # victim needs stays a few % of it (see _CHUNK_FRACTION_LOG2)
            chunk = _effective_chunk_bytes(chunk, self.sub_sv_bytes)
            nbuf = nonpeer_nbuf if nonpeer_nbuf is not None else _default_nbuf()
            numa = nonpeer_numa if nonpeer_numa is not None else _default_numa()
            self._stager = HostStagedTransport(self.devices, chunk, nbuf,
                                               numa)
        self._xfer = _Xfer(self._streams, self.peer_pairs, nonpeer_transport,
                           self._stager)
        if self._stager is not None:
            self._stager.preallocate(sub_devices, self._xfer)
        for p in range(n_sub):
            with cp.cuda.Device(sub_devices[p]):
                self.sub_svs.append(cp.zeros(1 << self.n_local, self.dtype))
        with self.sub_svs[0].device:
            self.sub_svs[0][0] = 1                       # |0...0>
        self._sync_devices()

    # ---------------------------------------------------------------- basics
    @property
    def n_index_bits(self):
        return self.n_global + self.n_local

    @property
    def sub_sv_bytes(self):
        return (1 << self.n_local) * self.dtype.itemsize

    @property
    def has_nonpeer(self):
        """Does any global<->local transposition cross a non-peer pair?"""
        return any(not ok for prs in self.topology for _, _, ok in prs)

    @property
    def host_global_bits(self):
        """Global bits whose exchange crosses at least one non-peer device
        pair (or every cross-device bit under ``"host-all"``)."""
        return _host_global_bits(self.topology, self.nonpeer_transport)

    @property
    def stager_stats(self):
        """``(chunks, bytes)`` staged through the host so far."""
        if self._stager is None:
            return 0, 0
        return self._stager.chunks_staged, self._stager.bytes_staged

    @property
    def stager_info(self):
        """Staging configuration actually in effect: ``chunk_bytes`` (the
        effective chunk, see :func:`_effective_chunk_bytes`) against
        ``requested_chunk_bytes`` (the kwarg / env / default before the
        clamp) and ``sub_sv_bytes``, ``nbuf``, ``pinned_bytes`` and device
        ``scratch_bytes`` allocated so far, and ``placement``
        (``{device: numa_node}`` of the rings placed on a node)."""
        st = self._stager
        if st is None:
            return {}
        return dict(chunk_bytes=st.chunk_bytes,
                    requested_chunk_bytes=self._requested_chunk_bytes,
                    sub_sv_bytes=self.sub_sv_bytes, nbuf=st.nbuf,
                    pinned_bytes=st.pinned_bytes,
                    scratch_bytes=st.scratch_bytes, placement=st.placement,
                    numa={d: n for d, (n, _) in st.numa.items()})

    def close(self):
        """Release everything.  Order matters: first quiesce every device
        (the stager's ``close`` synchronizes them before freeing its pinned
        rings and dropping its second streams), and only then destroy the
        handles and hand the sub-SVs back to CuPy's pool -- a buffer must
        never return to the pool while a staged copy may still be landing
        in it.  Idempotent, and safe on a partially constructed container
        (the ``__init__`` failure path)."""
        stager = getattr(self, "_stager", None)
        if stager is not None:
            stager.close()
            self._stager = None
        elif getattr(self, "_streams", None):
            self._sync_devices()
        for d, h in getattr(self, "_handles", {}).items():
            with cp.cuda.Device(d):
                api.destroy(h)
        self._handles = {}
        self.sub_svs = []
        self._xfer = None

    def _sync_devices(self):
        for d in self.devices:
            with cp.cuda.Device(d):
                cp.cuda.runtime.deviceSynchronize()

    def fence(self):
        """Make every device stream wait on every other's work recorded so
        far (event fence, no host synchronization) -- issued before and after
        every cross-device transfer and between sequential swap pairs."""
        _fence_streams(self.devices, self._streams)

    # ------------------------------------------------------------------- I/O
    def set_state(self, sv):
        """Scatter a full host state vector into the sub-SVs."""
        sv = np.asarray(sv).reshape(-1)
        if sv.size != 1 << self.n_index_bits:
            raise ValueError("state vector size does not match n_index_bits")
        if sv.dtype != self.dtype:
            sv = sv.astype(self.dtype)
        for p, sub in enumerate(self.sub_svs):
            with cp.cuda.Device(sub.device.id):
                sub.set(np.ascontiguousarray(
                    sv[p << self.n_local:(p + 1) << self.n_local]))
        self._sync_devices()   # H2D ran on null streams; order vs our streams
        return self

    def gather(self):
        """The full state vector in global-index order, as a host array."""
        self.fence()
        parts = []
        for sub in self.sub_svs:
            with cp.cuda.Device(sub.device.id):
                self._streams[sub.device.id].synchronize()
                parts.append(cp.asnumpy(sub))
        return np.concatenate(parts)

    # ------------------------------------------------------------ swap bits
    def swap_index_bits(self, swapped_bits, mask_bit_string=(),
                        mask_ordering=()):
        """Swap full-SV index bits, any pair category.

        local-local pairs run the per-device M4a kernel on every matching
        sub-SV concurrently; global-local pairs use the transfer machinery;
        global-global pairs relabel the owned buffers when the (masked)
        semantics are a full exchange, and fall back to physical moves for
        the one-directional masked copies.  Mask semantics and the masked
        multi-pair restriction are identical to the API entry point.  Which
        device pairs the global bits cross, and that each is reachable
        under ``nonpeer_transport``, was settled at construction
        (:func:`plan_topology`) and is not re-checked here; a
        global<->global relabel, which changes the layout, re-validates it.
        """
        n = self.n_index_bits
        pairs = check_swapped_bits(swapped_bits, n)
        mask, value = swap_mask_and_value(mask_bit_string, mask_ordering, n)
        _check_masked_multi_pair(pairs, mask)
        self.fence()
        for a, b in (tuple(sorted(p)) for p in pairs):
            if b < self.n_local:
                self._local_local(a, b, mask, value)
            elif a >= self.n_local:
                self._global_global(a - self.n_local, b - self.n_local,
                                    mask, value)
            else:
                _global_local_pair(self._xfer, self.sub_svs, self.n_local,
                                   b - self.n_local, a, mask, value)
            self.fence()
        return self

    def _local_local(self, a, b, mask, value):
        """Per-device M4a swap on every sub-SV whose global bits match the
        mask (sigma preserves global bits, so source == destination global);
        the local mask -- swapped bits included -- passes straight down."""
        gm, gv = mask >> self.n_local, value >> self.n_local
        lbits = [i for i in range(self.n_local) if (mask >> i) & 1]
        lvals = [(value >> i) & 1 for i in lbits]
        for p, sub in enumerate(self.sub_svs):
            if (p & gm) != gv:
                continue
            dev = sub.device.id
            with cp.cuda.Device(dev):
                api.swap_index_bits(self._handles[dev], sub, self.dtype,
                                    self.n_local, [(a, b)], 1, lvals, lbits,
                                    len(lbits))

    def _global_global(self, g1, g2, mask, value):
        """Relabel when both directions of a device pair move in full;
        physically copy for the masked one-directional cases.  A relabel
        changes which device pairs the global bits exchange over, so the
        resulting layout is re-validated (the construction-time check,
        before anything is touched) and ``topology`` updated."""
        gm, gv = mask >> self.n_local, value >> self.n_local
        lmask = mask & ((1 << self.n_local) - 1)
        flip = (1 << g1) | (1 << g2)
        devs = [a.device.id for a in self.sub_svs]
        moves = []            # (p, q, write_p, write_q)
        for p in range(len(self.sub_svs)):
            if (p >> g1) & 1 or not (p >> g2) & 1:
                continue
            q = p ^ flip
            write_p, write_q = (q & gm) == gv, (p & gm) == gv
            moves.append((p, q, write_p, write_q))
            if write_p and write_q and lmask == 0:
                devs[p], devs[q] = devs[q], devs[p]
        topology = _topology(devs, self.n_global, self.peer_pairs)
        _check_topology(topology, self.nonpeer_transport)
        for pair_idx, (p, q, write_p, write_q) in enumerate(moves):
            if write_p and write_q and lmask == 0:
                self.sub_svs[p], self.sub_svs[q] = (self.sub_svs[q],
                                                    self.sub_svs[p])
            else:
                _transfer(self._xfer, self.sub_svs[p], self.sub_svs[q], None,
                          self.n_local, write_p, write_q, lmask,
                          value & lmask, pair_idx)
        self.topology = topology
