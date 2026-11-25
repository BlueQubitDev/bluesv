"""Differential tests: multi_device_swap_index_bits + MultiSV.

Three-way: the :mod:`bluesv.ref` model (``swap_index_bits`` on the
concatenated SV -- the exact model ``src/bluesv/tools/probe_multigpu.py``
validated bit-exact against the real library) vs real cuStateVec MDSIB vs
``bluesv.gpu.multisv``, everything bit-exact.  The :class:`MultiSV` container
cases the real library cannot express on 2 GPUs (local-local pairs, the
global-global relabel, which needs 4 sub-SVs) are checked against the model
only.  Skipped entirely on single-GPU boxes.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from bluesv import ref
from bluesv.ref.permute import multi_device_swap_index_bits as ref_mdsib

from .conftest import DTYPES, random_state, rng_for

cp = pytest.importorskip("cupy", reason="multi-device tests need a GPU + CuPy")

NDEV = cp.cuda.runtime.getDeviceCount()
pytestmark = pytest.mark.skipif(
    NDEV < 2, reason="multi-device swap tests need >= 2 GPUs")


def _p2p(a, b):
    """Both directions of ``deviceCanAccessPeer`` (the kernel needs both)."""
    rt = cp.cuda.runtime
    return a == b or bool(rt.deviceCanAccessPeer(a, b)
                          and rt.deviceCanAccessPeer(b, a))


#: a device pair without P2P, if the box has one (the 4xA100 box: 0<->2),
#: and a peer-connected pair for the 2-GPU-semantics layouts
NONPEER_PAIR = next(((a, b) for a in range(NDEV) for b in range(a + 1, NDEV)
                     if not _p2p(a, b)), None)
PEER_PAIR = next(((a, b) for a in range(NDEV) for b in range(a + 1, NDEV)
                  if _p2p(a, b)), (0, 1))
QUAD = pytest.mark.skipif(NDEV < 4, reason="needs >= 4 GPUs")

#: full-SV sizes near the pinned n=24 probe (C128 trimmed: same code paths,
#: quarter the staging traffic)
N_FOR = {np.dtype(np.complex64): 24, np.dtype(np.complex128): 22}

#: network-type hints: SWITCH=1, FULLMESH=2 -- results must be identical
NETS = [1, 2]


def _ref_mdsib(sv, n_global, n_local, pairs, mbs=(), mord=()):
    """The NumPy model, run through the ref MDSIB entry point on views."""
    subs = [sv[p << n_local:(p + 1) << n_local] for p in range(1 << n_global)]
    ref_mdsib(subs, n_global, n_local, pairs, mbs, mord)
    return sv


def _check(real, sv, n_global, n_local, pairs, mbs=(), mord=(), net=1):
    got = _ref_mdsib(sv.copy(), n_global, n_local, pairs, mbs, mord)
    want = real.multi_device_swap_index_bits(
        sv.copy(), n_global, n_local, pairs, mbs, mord, net)
    np.testing.assert_array_equal(got, want)
    return got


# ===================================================== API-compatible MDSIB

@pytest.mark.parametrize("net", NETS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_mdsib_global_local_high_bit(real, dtype, net):
    """l = n_local-1: contiguous halves, both directions -> the M5b
    two-sided in-place kernel exchange (half the pairs per device)."""
    n = N_FOR[np.dtype(dtype)]
    nl = n - 1
    sv = random_state(rng_for("mdsib-high", dtype, net), n, dtype)
    _check(real, sv, 1, nl, [(nl - 1, n - 1)], net=net)


@pytest.mark.parametrize("net", NETS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_mdsib_global_local_low_bit(real, dtype, net):
    """l = 0: strided halves -> mdsib_swap peer-read/peer-write kernel."""
    n = N_FOR[np.dtype(dtype)]
    nl = n - 1
    sv = random_state(rng_for("mdsib-low", dtype, net), n, dtype)
    _check(real, sv, 1, nl, [(0, n - 1)], net=net)


@pytest.mark.parametrize("dtype", DTYPES)
def test_mdsib_masked_on_global_bit(real, dtype):
    """Source mask on the (swapped) global bit gates one whole direction;
    the strided pair keeps this on the kernel transport."""
    n = N_FOR[np.dtype(dtype)]
    nl = n - 1
    sv = random_state(rng_for("mdsib-mask-global", dtype), n, dtype)
    _check(real, sv, 1, nl, [(0, n - 1)], [1], [n - 1])


@pytest.mark.parametrize("dtype", DTYPES)
def test_mdsib_masked_single_direction_contiguous(real, dtype):
    """Global-bit mask with the contiguous pair: exactly one memcpyPeer."""
    n = N_FOR[np.dtype(dtype)]
    nl = n - 1
    sv = random_state(rng_for("mdsib-mask-copy", dtype), n, dtype)
    _check(real, sv, 1, nl, [(nl - 1, n - 1)], [0], [n - 1])


@pytest.mark.parametrize("dtype", DTYPES)
def test_mdsib_masked_on_local_bit(real, dtype):
    """Mask on an unswapped local bit: the per-element residual mask the
    kernel evaluates (source and destination masks coincide here)."""
    n = N_FOR[np.dtype(dtype)]
    nl = n - 1
    sv = random_state(rng_for("mdsib-mask-local", dtype), n, dtype)
    _check(real, sv, 1, nl, [(0, n - 1)], [1], [5])


@pytest.mark.parametrize("dtype", DTYPES)
def test_mdsib_masked_on_swapped_local_bit(real, dtype):
    """Mask on the swapped local bit -- the case that distinguishes source-
    from destination-mask semantics (only one direction transfers)."""
    n = N_FOR[np.dtype(dtype)]
    nl = n - 1
    sv = random_state(rng_for("mdsib-mask-swapped", dtype), n, dtype)
    _check(real, sv, 1, nl, [(3, n - 1)], [1], [3])


# --------------------------------------------------- pinned INVALID_VALUEs

#: quick size for the rejection tests -- validation fires before any transfer
_N_REJ = 16


def test_mdsib_rejects_local_only_pair(real):
    """Every pair must involve a global index bit (pinned 2026-08-21)."""
    sv = random_state(rng_for("mdsib-rej-local"), _N_REJ, np.complex64)
    with pytest.raises(Exception):
        real.multi_device_swap_index_bits(sv.copy(), 1, _N_REJ - 1, [(1, 5)])
    with pytest.raises(ValueError):
        _ref_mdsib(sv.copy(), 1, _N_REJ - 1, [(1, 5)])


def test_mdsib_rejects_repeated_bit_across_pairs(real):
    sv = random_state(rng_for("mdsib-rej-repeat"), _N_REJ, np.complex64)
    pairs = [(0, _N_REJ - 1), (5, _N_REJ - 1)]
    with pytest.raises(Exception):
        real.multi_device_swap_index_bits(sv.copy(), 1, _N_REJ - 1, pairs)
    with pytest.raises(ValueError):
        _ref_mdsib(sv.copy(), 1, _N_REJ - 1, pairs)


def test_mdsib_rejects_degenerate_pair(real):
    sv = random_state(rng_for("mdsib-rej-degenerate"), _N_REJ, np.complex64)
    pairs = [(_N_REJ - 1, _N_REJ - 1)]
    with pytest.raises(Exception):
        real.multi_device_swap_index_bits(sv.copy(), 1, _N_REJ - 1, pairs)
    with pytest.raises(ValueError):
        _ref_mdsib(sv.copy(), 1, _N_REJ - 1, pairs)


def test_mdsib_rejects_zero_global_bits(real):
    """n_global = 0 is INVALID_VALUE: the single-device case is
    swap_index_bits, not degenerate MDSIB."""
    sv = random_state(rng_for("mdsib-rej-global0"), _N_REJ, np.complex64)
    with pytest.raises(Exception):
        real.multi_device_swap_index_bits(sv.copy(), 0, _N_REJ, [(0, 5)])
    with pytest.raises(ValueError):
        _ref_mdsib(sv.copy(), 0, _N_REJ, [(0, 5)])


# ============================================================ MultiSV vs ref

#: container layout: 4 sub-SVs round-robin over the available devices, so
#: global-global pairs (and same-device "peer" transfers) exist on 2 GPUs
G, L = 2, 8

#: placements every container case runs under: (id, devices,
#: nonpeer_transport, nonpeer_chunk_bytes).  "pair" is the 2-GPU semantics
#: (4 sub-SVs round-robin on one peer pair, global bit 1 same-device);
#: "quad" one sub-SV per device, non-peer bits staged through the host (a
#: 1 MiB chunk: the same single-chunk path as the 1 GiB default at these
#: sizes, without pinning 8 GiB per container); "*-host-chunk" forces the
#: host-staged exchange for every cross-device pair with a 256-byte chunk,
#: so the multi-chunk staging ring is exercised at test scale on any box,
#: P2P or not.
MIB = 1 << 20
if NDEV >= 4:
    LAYOUTS = [("pair", PEER_PAIR, None, None),
               ("pair-host-chunk", PEER_PAIR, "host-all", 256),
               ("quad", (0, 1, 2, 3), "host", MIB),
               ("quad-host-chunk", (0, 1, 2, 3), "host-all", 256)]
else:
    LAYOUTS = [("default", None, None, None),
               ("host-chunk", None, "host-all", 256)]


@pytest.fixture(params=LAYOUTS, ids=[lay[0] for lay in LAYOUTS])
def layout(request):
    return request.param


def _make(g, ll, dtype, layout):
    from bluesv.gpu.multisv import MultiSV

    _, devices, transport, chunk = layout
    return MultiSV(g, ll, dtype, devices=devices,
                   nonpeer_transport=transport, nonpeer_chunk_bytes=chunk)


def _container_check(dtype, pairs, mbs=(), mord=(), seed="msv", g=G, ll=L,
                     layout=LAYOUTS[0]):
    n = g + ll
    sv = random_state(rng_for(seed, dtype), n, dtype)
    m = _make(g, ll, dtype, layout)
    try:
        m.set_state(sv)
        m.swap_index_bits(pairs, mbs, mord)
        got = m.gather()
    finally:
        m.close()
    want = ref.swap_index_bits(sv.copy(), n, pairs, mbs, mord)
    np.testing.assert_array_equal(got, want)


def test_multisv_init_zero_state(layout):
    m = _make(1, 4, np.complex64, layout)
    try:
        got = m.gather()
    finally:
        m.close()
    want = np.zeros(1 << 5, dtype=np.complex64)
    want[0] = 1
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_multisv_local_local(dtype, layout):
    """Routed to the per-device M4a kernel on all sub-SVs concurrently."""
    _container_check(dtype, [(1, 6)], seed="msv-ll", layout=layout)


@pytest.mark.parametrize("dtype", DTYPES)
def test_multisv_global_local_low_bit(dtype, layout):
    """Kernel transport; sub-SV pairs (0,1)/(2,3) are cross-device here."""
    _container_check(dtype, [(0, L)], seed="msv-gl-low", layout=layout)


@pytest.mark.parametrize("dtype", DTYPES)
def test_multisv_global_local_high_bit(dtype, layout):
    """Two-sided exchange on global bit 1: under the "pair" layouts its
    sub-SV pairs (0,2)/(1,3) share a device (the same-device single-launch
    path); under "quad" they are the cross-pair devices, host-staged where
    the box lacks P2P between them."""
    _container_check(dtype, [(L - 1, L + 1)], seed="msv-gl-high",
                     layout=layout)


@pytest.mark.parametrize("dtype", DTYPES)
def test_multisv_global_global_relabel(dtype, layout):
    """Owned buffers: the unmasked global-global pair moves no data."""
    _container_check(dtype, [(L, L + 1)], seed="msv-gg", layout=layout)


def test_multisv_global_global_masked_global_bit(layout):
    """Masked global-global is a one-directional whole-buffer copy, not a
    relabel (source-mask semantics duplicate an amplitude block)."""
    _container_check(np.complex64, [(L, L + 1)], [1], [L + 1],
                     seed="msv-gg-mg", layout=layout)


def test_multisv_global_global_masked_local_bit(layout):
    """Local residual mask forces the element-wise kernel path (l < 0)."""
    _container_check(np.complex64, [(L, L + 1)], [1], [2], seed="msv-gg-ml",
                     layout=layout)


def test_multisv_masked_on_swapped_local_bit(layout):
    _container_check(np.complex64, [(3, L)], [1], [3],
                     seed="msv-mask-swapped", layout=layout)


def test_multisv_masked_local_local_on_swapped_bit(layout):
    _container_check(np.complex64, [(1, 3)], [1], [1], seed="msv-ll-mask",
                     layout=layout)


def test_multisv_multi_pair_unmasked(layout):
    """Sequential application of disjoint pairs, one of each category."""
    _container_check(np.complex64, [(0, G + L - 1), (2, L), (3, 5)],
                     seed="msv-multi", layout=layout)


def test_multisv_multi_pair_with_relabel(layout):
    _container_check(np.complex64, [(L, L + 1), (0, 3)], seed="msv-multi-gg",
                     layout=layout)


def test_multisv_multi_pair_masked_disjoint(layout):
    """Mask disjoint from every swapped bit: the matching set is
    sigma-invariant, so the sequential reduction stays exact."""
    _container_check(np.complex64, [(0, G + L - 1), (2, L)], [1], [5],
                     seed="msv-multi-mask", layout=layout)


def test_multisv_multi_pair_masked_overlap_raises(layout):
    m = _make(G, L, np.complex64, layout)
    try:
        with pytest.raises(NotImplementedError):
            m.swap_index_bits([(0, G + L - 1), (2, L)], [1], [0])
    finally:
        m.close()


def test_multisv_exchange_multi_block(layout):
    """A cross-device exchange large enough that both devices' half-launches
    span many blocks (the M5b split path, no staging)."""
    _container_check(np.complex64, [(11, 12)], seed="msv-chunks", g=1, ll=12,
                     layout=layout)


@pytest.mark.parametrize("l_bit", range(L))
def test_multisv_exchange_all_l_bits(l_bit, layout):
    """M5b two-sided exchange vs the ref permutation model at every local
    bit position: contiguous (l = L-1) and every strided placement."""
    _container_check(np.complex64, [(l_bit, L)], seed="msv-duplex", g=1,
                     ll=L, layout=layout)


@pytest.mark.parametrize("l_bit", [0, 3, L - 1])
@pytest.mark.parametrize("direction", [0, 1])
def test_multisv_exchange_masked_directions(l_bit, direction, layout):
    """Source mask on the swapped global bit gates exactly one direction of
    the pair -- both one-directional transports, at strided and contiguous
    l_bit placements."""
    _container_check(np.complex64, [(l_bit, L)], [direction], [L],
                     seed="msv-duplex-mask", g=1, ll=L, layout=layout)


# ================================================ peer access / 4 devices

def test_enable_peer_access_reports_enabled_pairs():
    """The enabled set holds exactly the mutually accessible ordered pairs
    the driver reports; nothing is silently skipped."""
    from bluesv.gpu.multisv import enable_peer_access

    enabled = enable_peer_access(range(NDEV))
    rt = cp.cuda.runtime
    for i in range(NDEV):
        for j in range(NDEV):
            if i != j and rt.deviceCanAccessPeer(i, j):
                assert (i, j) in enabled
    for i, j in enabled:
        assert i != j and rt.deviceCanAccessPeer(i, j)
    assert enable_peer_access(range(NDEV)) == enabled   # idempotent


def test_multisv_topology_matches_driver(layout):
    from bluesv.gpu.multisv import device_pairs_for_global_bit

    m = _make(G, L, np.complex64, layout)
    try:
        subdev = [a.device.id for a in m.sub_svs]
        assert len(m.topology) == G
        for k, prs in enumerate(m.topology):
            assert [(a, b) for a, b, _ in prs] == \
                device_pairs_for_global_bit(subdev, k)
            for a, b, ok in prs:
                assert ok == _p2p(a, b)
        assert m.has_nonpeer == any(not ok for prs in m.topology
                                    for _, _, ok in prs)
    finally:
        m.close()


def test_multisv_rejects_unknown_transport():
    from bluesv.gpu.multisv import MultiSV

    with pytest.raises(ValueError):
        MultiSV(1, 4, nonpeer_transport="nccl")


def test_multisv_nonpeer_pair_fails_fast_at_construction():
    """A container whose global bit 0 would cross a device pair without
    P2P raises at construction, naming the pair and the bit -- never an
    asynchronous illegal address later."""
    from bluesv.gpu.multisv import MultiSV

    if NONPEER_PAIR is None:
        pytest.skip("every device pair on this box has P2P")
    a, b = NONPEER_PAIR
    with pytest.raises(RuntimeError, match=rf"no peer access between devices "
                       rf"{a} and {b} \(global bit 0\)"):
        MultiSV(1, 10, devices=[a, b])
    # 4 sub-SVs round-robin on the non-peer pair: bit 0 crosses it too
    with pytest.raises(RuntimeError, match="no peer access"):
        MultiSV(2, 8, devices=[a, b])


@pytest.mark.parametrize("chunk", [MIB, 4096], ids=["chunk-1MiB",
                                                    "chunk-4KiB"])
@pytest.mark.parametrize("pairs, mbs, mord", [
    ([(9, 10)], (), ()),          # contiguous two-way
    ([(0, 10)], (), ()),          # strided two-way (gather/scatter path)
    ([(4, 10)], (), ()),          # strided, 16-element rows: gathered
    ([(9, 10)], [1], [10]),       # one-way contiguous: memcpyPeerAsync
    ([(0, 10)], [0], [10]),       # one-way strided: host path, one ring
    ([(3, 10)], [1], [3]),        # mask on the swapped local bit
    ([(9, 10)], [1], [2]),        # two-way with a residual local mask
], ids=["contig", "strided-l0", "strided-l4", "oneway-contig",
        "oneway-strided", "mask-swapped", "mask-residual"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_multisv_nonpeer_pair_host_transport(dtype, pairs, mbs, mord, chunk):
    """The same non-peer pair with ``nonpeer_transport="host"`` is
    bit-exact against the ref model (2 KiB .. 8 KiB moving halves, so the
    4 KiB chunk gives a multi-chunk ring at the C128 sizes)."""
    if NONPEER_PAIR is None:
        pytest.skip("every device pair on this box has P2P")
    _container_check(dtype, pairs, mbs, mord, seed="msv-nonpeer", g=1,
                     ll=10, layout=("nonpeer", NONPEER_PAIR, "host", chunk))


#: 4-device container cases: the categories 2 GPUs
#: could never exercise -- two disjoint global<->local pairs in one call,
#: global bit 1 (the cross-pair bit) contiguous / strided / one-way, masked-
#: disjoint multi-pair, masked global<->global physical moves across the
#: cross pair -- all bit-exact against ``ref.swap_index_bits``
QUAD_CASES = [
    ("two-gl-contig", [(L - 1, L), (L - 2, L + 1)], (), ()),
    ("two-gl-strided", [(0, L), (3, L + 1)], (), ()),
    ("bit1-contig", [(L - 1, L + 1)], (), ()),
    ("bit1-strided-l0", [(0, L + 1)], (), ()),
    ("bit1-strided-l2", [(2, L + 1)], (), ()),
    ("bit1-strided-top-1", [(L - 2, L + 1)], (), ()),
    ("bit1-oneway-contig-0", [(L - 1, L + 1)], [0], [L + 1]),
    ("bit1-oneway-contig-1", [(L - 1, L + 1)], [1], [L + 1]),
    ("bit1-oneway-strided", [(0, L + 1)], [1], [L + 1]),
    ("bit1-mask-swapped-local", [(3, L + 1)], [1], [3]),
    ("bit1-mask-residual", [(L - 1, L + 1)], [1], [2]),
    ("bit1-mask-residual-strided", [(1, L + 1)], [0], [4]),
    ("masked-disjoint", [(0, L + 1), (2, L)], [1], [5]),
    ("masked-other-global-bit0", [(L - 1, L)], [1], [L + 1]),
    ("masked-other-global-bit1", [(0, L + 1)], [1], [L]),
    ("gg-masked-global", [(L, L + 1)], [1], [L + 1]),
    ("gg-masked-local", [(L, L + 1)], [1], [2]),
    ("gg-relabel-then-gl", [(L, L + 1), (0, 3)], (), ()),
    ("all-categories", [(0, L + 1), (2, L), (3, 5)], (), ()),
]


@QUAD
@pytest.mark.parametrize("transport, chunk", [("host", MIB),
                                              ("host-all", 256)],
                         ids=["host", "host-all-256B"])
@pytest.mark.parametrize("name, pairs, mbs, mord", QUAD_CASES,
                         ids=[c[0] for c in QUAD_CASES])
@pytest.mark.parametrize("dtype", DTYPES)
def test_multisv_quad(dtype, name, pairs, mbs, mord, transport, chunk):
    """One sub-SV per device on four devices.  ``"host"`` stages only the
    pairs the box lacks P2P for (on the 4xA100 box: global bit 1);
    ``"host-all"`` with a 256-byte chunk stages every cross-device pair
    through the multi-chunk ring, P2P or not."""
    _container_check(dtype, pairs, mbs, mord, seed=("msv-quad", name),
                     layout=("quad", (0, 1, 2, 3), transport, chunk))


@QUAD
@pytest.mark.parametrize("pairs", [
    [(13, 15)], [(0, 15)], [(13, 14), (12, 15)], [(5, 15), (13, 14)]],
    ids=["bit1-contig", "bit1-strided", "two-contig", "two-mixed"])
def test_multisv_quad_multi_chunk(pairs):
    """Larger sub-SVs (2**14 amplitudes, 64 KiB moving halves) with a 4 KiB
    chunk: 16 contiguous chunks per direction, 32 gathered ones for the
    strided victim -- the staging ring wraps many times, both cross pairs
    in flight at once."""
    _container_check(np.complex64, pairs, seed="msv-quad-chunks", g=2,
                     ll=14, layout=("quad", (0, 1, 2, 3), "host-all", 4096))


@QUAD
def test_multisv_quad_default_devices_fail_fast_or_work():
    """The default placement takes all four devices; without a transport it
    must either work (full P2P) or raise the named error at construction."""
    from bluesv.gpu.multisv import MultiSV

    if NONPEER_PAIR is None:
        m = MultiSV(G, L)
        try:
            assert not m.has_nonpeer
        finally:
            m.close()
        return
    with pytest.raises(RuntimeError, match="no peer access between devices"):
        MultiSV(G, L)


def test_multisv_stager_config_and_placement():
    """The stager clamps the chunk to the sub-SV, honours nbuf, allocates
    its rings lazily per (writing device, pair) with raw cudaHostAlloc and
    places them on the writing device's NUMA node where sysfs exposes one;
    the placement never changes the bytes moved."""
    from bluesv.gpu.multisv import MultiSV, device_numa_cpus

    devs = NONPEER_PAIR or PEER_PAIR
    m = MultiSV(1, 10, np.complex64, devices=devs, nonpeer_transport="host-all",
                nonpeer_chunk_bytes=1 << 40, nonpeer_nbuf=4)
    try:
        info = m.stager_info
        assert info["chunk_bytes"] == (1 << 10) * 8     # clamped to the sub-SV
        assert info["nbuf"] == 4
        # rings preallocated at construction: one per writing device
        assert info["pinned_bytes"] == 2 * 4 * info["chunk_bytes"]
        sv = random_state(rng_for("msv-stager-cfg"), 11, np.complex64)
        m.set_state(sv)
        m.swap_index_bits([(9, 10)])
        got = m.gather()
        info = m.stager_info
        # one ring per writing device, nbuf slots of chunk_bytes each
        assert info["pinned_bytes"] == 2 * 4 * info["chunk_bytes"]
        for d in devs:
            node, cpus = device_numa_cpus(d)
            assert info["numa"][d] == node
            if node is not None:
                assert info["placement"][d] == node
                assert cpus and set(cpus) <= set(os.sched_getaffinity(0))
    finally:
        m.close()
    np.testing.assert_array_equal(got, ref.swap_index_bits(sv.copy(), 11,
                                                           [(9, 10)]))
    # the affinity mask is restored after every placed allocation
    m = MultiSV(1, 10, np.complex64, devices=devs, nonpeer_transport="host-all",
                nonpeer_numa=False)
    try:
        m.swap_index_bits([(9, 10)])
        assert m.stager_info["placement"] == {}
    finally:
        m.close()


@QUAD
def test_multisv_quad_stager_counts_bytes():
    """Under "host" only the non-peer bits are staged; the stager's byte
    count is exactly the moving halves of those exchanges."""
    from bluesv.gpu.multisv import MultiSV

    m = MultiSV(G, L, np.complex64, devices=(0, 1, 2, 3),
                nonpeer_transport="host", nonpeer_chunk_bytes=MIB)
    try:
        m.swap_index_bits([(L - 1, L)])
        m.swap_index_bits([(L - 1, L + 1)])
        chunks, nbytes = m.stager_stats
        half = (1 << (L - 1)) * 8
        expect = sum(2 * half for prs in m.topology for _, _, ok in prs
                     if not ok)
        assert nbytes == expect
        assert (chunks > 0) == m.has_nonpeer
    finally:
        m.close()


def test_multisv_stager_chunk_clamped_to_sub_sv_fraction():
    """The effective chunk is capped at 1/32 of the sub-SV (floor 64 KiB),
    so the device gather/scatter scratch a strided victim allocates is a
    few % of the sub-SV rather than a fixed 512 MiB;
    an explicit tiny chunk is still honoured."""
    from bluesv.gpu.multisv import MultiSV, _effective_chunk_bytes

    assert _effective_chunk_bytes(512 << 20, 64 << 30) == 512 << 20  # n=35
    assert _effective_chunk_bytes(512 << 20, 128 << 20) == 4 << 20   # n=26
    assert _effective_chunk_bytes(1 << 30, 8 << 10) == 8 << 10       # tiny SV
    assert _effective_chunk_bytes(256, 8 << 10) == 256               # tiny chunk

    devs = NONPEER_PAIR or PEER_PAIR
    m = MultiSV(1, 20, np.complex64, devices=devs, nonpeer_transport="host-all",
                nonpeer_chunk_bytes=1 << 30)
    try:
        info = m.stager_info
        assert info["requested_chunk_bytes"] == 1 << 30
        assert info["sub_sv_bytes"] == 8 << 20
        assert info["chunk_bytes"] == (8 << 20) // 32
        assert info["scratch_bytes"] == 0
        sv = random_state(rng_for("msv-clamp"), 21, np.complex64)
        m.set_state(sv)
        m.swap_index_bits([(0, 20)])           # strided: needs the scratch
        got = m.gather()
        info = m.stager_info
        assert 0 < info["scratch_bytes"] <= len(devs) * info["chunk_bytes"]
    finally:
        m.close()
    np.testing.assert_array_equal(got, ref.swap_index_bits(sv.copy(), 21,
                                                           [(0, 20)]))
    m = MultiSV(1, 10, np.complex64, devices=devs, nonpeer_transport="host-all",
                nonpeer_chunk_bytes=4096)
    try:
        assert m.stager_info["chunk_bytes"] == 4096
    finally:
        m.close()


def test_multisv_init_failure_releases_handles(monkeypatch):
    """When the stager cannot set up (here: preallocate raises), the
    handles and streams created before it are released and the error
    propagates -- nothing leaks on the __init__ failure path."""
    from bluesv.gpu import api
    from bluesv.gpu.multisv import HostStagedTransport, MultiSV

    created, destroyed = [], []
    real_create, real_destroy = api.create, api.destroy
    monkeypatch.setattr(api, "create",
                        lambda *a, **k: created.append(real_create(*a, **k))
                        or created[-1])
    monkeypatch.setattr(api, "destroy",
                        lambda h, *a, **k: destroyed.append(h)
                        or real_destroy(h, *a, **k))

    def boom(self, *a, **k):
        raise RuntimeError("stager boom")

    monkeypatch.setattr(HostStagedTransport, "preallocate", boom)
    devs = NONPEER_PAIR or PEER_PAIR
    with pytest.raises(RuntimeError, match="stager boom"):
        MultiSV(1, 10, np.complex64, devices=devs, nonpeer_transport="host-all",
                nonpeer_chunk_bytes=4096)
    assert len(created) == len(devs)
    assert destroyed == created


def test_multisv_dropped_without_close_frees_pinned_safely():
    """A container garbage-collected with staged copies possibly in flight
    must synchronize the devices before its pinned rings are freed, and the
    finalizers must actually run (no reference cycle keeps the blocks)."""
    import gc

    from bluesv.gpu.multisv import MultiSV

    devs = NONPEER_PAIR or PEER_PAIR
    m = MultiSV(1, 16, np.complex64, devices=devs, nonpeer_transport="host-all",
                nonpeer_chunk_bytes=4096)
    fins = [b._finalizer for ring in m._stager._rings.values() for b in ring]
    assert fins and all(f.alive for f in fins)
    for _ in range(4):
        m.swap_index_bits([(15, 16)])          # 32 chunks per side, async
    handles = list(m._handles.items())
    del m
    gc.collect()
    assert all(not f.alive for f in fins)
    for d in devs:
        with cp.cuda.Device(d):
            cp.cuda.runtime.deviceSynchronize()  # the contexts are healthy
    from bluesv.gpu import api
    for d, h in handles:                       # not our subject; do not leak
        with cp.cuda.Device(d):
            api.destroy(h)
