"""Multi-GPU scheduling for :class:`bluesv.cirqsim.CirqRunner`:
sub-state-vector per device, index-bit swapping, nothing else.

The runner's ``compile()`` -- lowering and gate fusion included -- is shared
untouched; this module only *replays* the fused records across a
:class:`bluesv.gpu.MultiSV`.  The full state vector's index bits split into
``n_local = nqubits - g`` local bits (``g = log2(ngpus)``) and ``g`` global
bits selecting the device, and a permutation pi: logical qubit -> physical
index bit tracks where each qubit currently lives (identity at the start of
every ``apply_all``).

Per fused record:

* every TARGET whose physical bit is global is first swapped with a free
  local *victim* bit -- one not used by this record -- through
  ``MultiSV.swap_index_bits``.  Victims are taken from the *highest* local
  bits: the moving half is then contiguous, which is both the cheapest
  transport now (single ``memcpyPeerAsync``) and the cheapest bit to swap
  *out* again later.
* CONTROLS on global bits never force a swap: a global control bit means
  only the devices whose global-bit value matches participate, so the launch
  is simply skipped on the others (qsim/cusvaer do the same; it is why
  controlled-phase-heavy circuits like QFT distribute well).  Local controls
  pass through as ordinary controls.
* the record is then applied on every (participating) device with
  pi-remapped targets and ``n_index_bits = n_local``, on the per-device
  streams, so the devices run concurrently; ``MultiSV.swap_index_bits``
  event-fences all devices around every cross-device move.

``sample()`` mirrors ``custatevecSamplerApplySubSVOffset`` arithmetic in the
runner: per-device sampler + squared norm, the caller's shot randnums
partitioned by the cumulative per-device norms, each device sampling its
share with the *local* measured bits and the device's global-bit values OR-ed
into the output words.  Shot order follows the caller's randnum order exactly
(RANDNUM_ORDER per device + scatter back into the original positions).

TODO(M4c-v1): diagonal gates on global bits need no swap (per-device
diagonal); swap-aware fusion (fusion densifies diagonal chains, which can
*create* swap pressure); victim-choice lookahead (pick the victim the next
records want local).
"""

from __future__ import annotations

import time

import numpy as np

import cupy as cp

from bluesv import gpu
from bluesv.gpu.multisv import (MultiSV, order_devices_by_topology,
                                peer_matrix, plan_topology)

__all__ = ["MultiGpuEngine", "order_devices_by_topology"]

_ROW = 1  # custatevec.MatrixLayout.ROW


class MultiGpuEngine:
    """The multi-GPU half of ``CirqRunner``: owns a :class:`MultiSV` and
    replays the runner's fused records with index-bit swap scheduling.

    ``swap_calls`` / ``swap_pairs`` count the ``MultiSV.swap_index_bits``
    invocations and the total transpositions since the last ``apply_all`` --
    the one-line stat future swap-aware-fusion work needs.  ``swap_s`` /
    ``gate_s`` split the same window's wall time into transport vs gate
    work (M5a): a device sync just before the swap timer starts drains
    pending gate work so its wait bills to the gates that caused it, and the
    sync after the (M5b: fully asynchronous) exchange closes the swap span.
    ``swap_bytes`` is the link traffic those
    swaps implied, both directions summed (each global<->local transposition
    exchanges half a sub-SV each way across 2**(g-1) device pairs).

    Topology: the engine reads the P2P matrix of the first
    ``ngpus`` devices and has :func:`bluesv.gpu.multisv.plan_topology`
    order them so the low global bits pair peer-connected devices
    (:func:`order_devices_by_topology`) and pick ``nonpeer_transport="host"``
    when some global bit still crosses a non-peer pair; the ``MultiSV`` is
    built from that plan.  ``devices`` is that order,
    ``topology`` the per-global-bit ``[(dev_p, dev_q, peer_ok), ...]`` map
    and ``host_global_bits`` the bits routed through the host.  The
    ``swap_*`` counters split by bit class into ``swap_s_peer`` /
    ``swap_s_host``, ``swap_bytes_peer`` / ``swap_bytes_host`` and
    ``swap_pairs_peer`` / ``swap_pairs_host`` (a swap call touching both
    classes is issued as two ``swap_index_bits`` calls, one per class, so
    each is timed on its own; ``swap_calls`` still counts scheduler
    decisions, i.e. records that needed a swap).
    """

    def __init__(self, nqubits, ngpus, dtype, cuda_type, compute_type):
        ngpus = int(ngpus)
        if ngpus < 2 or ngpus & (ngpus - 1):
            raise ValueError(f"ngpus must be a power of two >= 2, got {ngpus}")
        visible = cp.cuda.runtime.getDeviceCount()
        if ngpus > visible:
            raise ValueError(f"ngpus ({ngpus}) exceeds the {visible} visible "
                             "CUDA devices")
        self.n_global = ngpus.bit_length() - 1
        self.n_local = int(nqubits) - self.n_global
        if self.n_local < 1:
            raise ValueError(
                f"{nqubits} qubits cannot be split over {ngpus} GPUs")
        self.nqubits = int(nqubits)
        self.dtype = np.dtype(dtype)
        self.cuda_type = cuda_type
        self.compute_type = compute_type
        can = peer_matrix(range(ngpus))

        def linked(a, b):
            return a == b or (can[(a, b)] and can[(b, a)])

        plan = plan_topology(range(ngpus), self.n_global, can_access=linked,
                             transport="auto")
        self.devices = list(plan.devices_ordered)
        self.msv = MultiSV(self.n_global, self.n_local, self.dtype, plan=plan)
        self.topology = self.msv.topology
        self.host_global_bits = self.msv.host_global_bits
        # link traffic one global<->local transposition implies, both
        # directions summed: half a sub-SV each way over 2**(g-1) pairs
        self._pair_bytes = ((1 << (self.n_global - 1))
                            * (1 << self.n_local) * self.dtype.itemsize)
        # pi: logical qubit -> physical index bit, and its inverse
        self.perm = list(range(self.nqubits))
        self._inv = list(range(self.nqubits))
        self._reset_counters()
        self._mark = 0.0        # start of the current gate_s span

    def _reset_counters(self):
        self.swap_calls = 0
        self.swap_pairs = 0
        self.swap_pairs_peer = 0
        self.swap_pairs_host = 0
        self.swap_s = 0.0
        self.swap_s_peer = 0.0
        self.swap_s_host = 0.0
        self.gate_s = 0.0
        self.swap_bytes = 0
        self.swap_bytes_peer = 0
        self.swap_bytes_host = 0

    def swap_stats(self):
        """The counters as a dict (what the benchmark JSON records)."""
        return dict(
            swap_calls=self.swap_calls, swap_pairs=self.swap_pairs,
            swap_pairs_peer=self.swap_pairs_peer,
            swap_pairs_host=self.swap_pairs_host,
            swap_s=self.swap_s, swap_s_peer=self.swap_s_peer,
            swap_s_host=self.swap_s_host, gate_s=self.gate_s,
            swap_bytes=self.swap_bytes, swap_bytes_peer=self.swap_bytes_peer,
            swap_bytes_host=self.swap_bytes_host)

    # ------------------------------------------------------------- lifecycle

    def close(self):
        self.msv.close()
        self.msv = None

    # ----------------------------------------------------------------- state

    def _reset(self, initial_state):
        """pi := identity and the sub-SVs := |0...0> or the given state."""
        self.perm = list(range(self.nqubits))
        self._inv = list(range(self.nqubits))
        self._reset_counters()
        if initial_state is None:
            for sub in self.msv.sub_svs:
                with cp.cuda.Device(sub.device.id):
                    sub.fill(0)
            with self.msv.sub_svs[0].device:
                self.msv.sub_svs[0][0] = 1
            self.msv._sync_devices()
            return
        if isinstance(initial_state, cp.ndarray):
            initial_state = cp.asnumpy(initial_state)
        initial_state = np.asarray(initial_state)
        if initial_state.shape != (1 << self.nqubits,):
            raise ValueError(
                f"initial_state must have shape ({1 << self.nqubits},), got"
                f" {initial_state.shape}")
        self.msv.set_state(initial_state.astype(self.dtype, copy=False))

    # ------------------------------------------------------------ scheduling

    def _swap_to_local(self, phys_targets, phys_controls):
        """Swap every global bit in ``phys_targets`` with a free local victim.

        Victims are local bits not used by this record (targets or controls),
        highest first, so the moving half stays contiguous and the bit is
        cheap to evict again.  Updates pi.
        """
        used = {b for b in phys_targets if b < self.n_local}
        used.update(b for b in phys_controls if b < self.n_local)
        pairs = []
        victim = self.n_local - 1
        for b in sorted({b for b in phys_targets if b >= self.n_local}):
            while victim in used:
                victim -= 1
            if victim < 0:
                raise ValueError(
                    "record uses more index bits than there are local bits")
            pairs.append((victim, b))
            used.add(victim)
        # attribution (M5a): drain pending gate work first so the swap timer
        # sees transport only; the sync after the swap closes the span (the
        # M5b exchange is fully asynchronous on the per-device streams).
        self.msv._sync_devices()
        t = time.perf_counter()
        self.gate_s += t - self._mark
        if not self.host_global_bits:
            t = self._timed_swap(pairs, "peer", t)
        else:
            # M6: peer-linked and host-staged bits are issued as separate
            # calls so their time splits by class (a mixed call is rare: it
            # needs a record touching both global bits)
            host = self.host_global_bits
            t = self._timed_swap([(a, b) for a, b in pairs
                                  if (b - self.n_local) not in host],
                                 "peer", t)
            t = self._timed_swap([(a, b) for a, b in pairs
                                  if (b - self.n_local) in host],
                                 "host", t)
        self._mark = time.perf_counter()
        self.swap_s = self.swap_s_peer + self.swap_s_host
        self.swap_calls += 1
        self.swap_pairs += len(pairs)
        self.swap_bytes = self.swap_bytes_peer + self.swap_bytes_host
        for a, b in pairs:
            qa, qb = self._inv[a], self._inv[b]
            self.perm[qa], self.perm[qb] = b, a
            self._inv[a], self._inv[b] = qb, qa

    def _timed_swap(self, pairs, cls, t_start):
        """Issue the transpositions of one bit class as one
        ``swap_index_bits`` call, drain it, and bill the span from
        ``t_start`` to that class's ``swap_s_*`` / ``swap_pairs_*`` /
        ``swap_bytes_*``; returns the end timestamp (the next class's
        start).  An empty ``pairs`` issues nothing and bills nothing."""
        if not pairs:
            return t_start
        self.msv.swap_index_bits(pairs)
        self.msv._sync_devices()
        t_end = time.perf_counter()
        n = len(pairs)
        if cls == "peer":
            self.swap_s_peer += t_end - t_start
            self.swap_pairs_peer += n
            self.swap_bytes_peer += n * self._pair_bytes
        else:
            self.swap_s_host += t_end - t_start
            self.swap_pairs_host += n
            self.swap_bytes_host += n * self._pair_bytes
        return t_end

    def apply_all(self, ops, initial_state=None):
        """Initialize and replay the runner's fused records across the sub-SVs."""
        self._reset(initial_state)
        self._mark = time.perf_counter()
        n_local = self.n_local
        for matrix, targets, controls, values in ops:
            phys_t = [self.perm[t] for t in targets]
            if any(b >= n_local for b in phys_t):
                # TODO(M4c-v1): a diagonal record could run in place on every
                # device (global bits only pick a diagonal sub-block) -- no
                # swap needed.  Fusion densifies diagonals today, so detecting
                # this needs swap-aware fusion first.
                self._swap_to_local(phys_t,
                                    [self.perm[c] for c in controls])
                phys_t = [self.perm[t] for t in targets]
            lctrl, lvals, gctrl = [], [], []
            for c, v in zip(controls, values):
                b = self.perm[c]
                if b < n_local:
                    lctrl.append(b)
                    lvals.append(v)
                else:
                    gctrl.append((b - n_local, v))
            for p, sub in enumerate(self.msv.sub_svs):
                if any(((p >> gb) & 1) != v for gb, v in gctrl):
                    continue  # global control: this device sits the gate out
                dev = sub.device.id
                with cp.cuda.Device(dev):
                    gpu.apply_matrix(
                        self.msv._handles[dev], sub, self.cuda_type, n_local,
                        matrix, self.cuda_type, _ROW, 0, phys_t, len(phys_t),
                        lctrl, lvals, len(lctrl), self.compute_type)
        # close the last gate_s span; consumers (gather/sample) sync anyway
        self.msv._sync_devices()
        self.gate_s += time.perf_counter() - self._mark
        return self.msv

    # -------------------------------------------------------------- sampling

    def sample(self, measured, randnums):
        """One packed int64 per randnum, in the caller's randnum order.

        Bit ``j`` of shot ``s`` is the value of ``measured[j]`` -- identical
        to the single-GPU sampler's contract.  The shot partition reproduces
        ``custatevecSamplerApplySubSVOffset``: device ``p`` (in global-index
        order) serves the randnums ``r`` with ``cum[p] <= r * total <
        cum[p+1]`` where ``cum`` is the cumulative per-device squared norm,
        and samples locally with ``(r * total - cum[p]) / norm[p]``.
        """
        randnums = np.ascontiguousarray(randnums, dtype=np.float64).reshape(-1)
        nshots = randnums.size
        out = np.zeros(nshots, dtype=np.int64)
        n_local = self.n_local
        local_bits = []   # (output bit j, local physical bit)
        global_bits = []  # (output bit j, global bit index)
        for j, q in enumerate(measured):
            b = self.perm[q]
            if b < n_local:
                local_bits.append((j, b))
            else:
                global_bits.append((j, b - n_local))
        bit_ordering = [b for _, b in local_bits]

        samplers, workspaces, norms = [], [], []
        try:
            for sub in self.msv.sub_svs:
                dev = sub.device.id
                with cp.cuda.Device(dev):
                    handle = self.msv._handles[dev]
                    sampler, ws_size = gpu.sampler_create(
                        handle, sub, self.cuda_type, n_local, nshots)
                    samplers.append((dev, handle, sampler))
                    ws = cp.cuda.alloc(ws_size) if ws_size > 0 else None
                    workspaces.append(ws)
                    gpu.sampler_preprocess(
                        handle, sampler, ws.ptr if ws is not None else 0,
                        ws_size)
                    norms.append(gpu.sampler_get_squared_norm(handle, sampler))

            cum = np.concatenate(([0.0], np.cumsum(norms)))
            scaled = randnums * cum[-1]
            # last p with cum[p] <= scaled; side='right' skips zero-norm
            # devices at the interval starts, the clip catches the one
            # rounding case scaled == total
            dev_idx = np.clip(np.searchsorted(cum, scaled, side="right") - 1,
                              0, len(norms) - 1)
            top = np.nextafter(1.0, 0.0)
            for p, (dev, handle, sampler) in enumerate(samplers):
                idx = np.nonzero(dev_idx == p)[0]
                if idx.size == 0:
                    continue
                local_r = np.clip((scaled[idx] - cum[p]) / norms[p], 0.0, top)
                with cp.cuda.Device(dev):
                    res = gpu.sampler_sample(
                        handle, sampler, None, bit_ordering,
                        len(bit_ordering), local_r, idx.size,
                        0)  # RANDNUM_ORDER: results follow local_r's order
                word = np.zeros(idx.size, dtype=np.int64)
                for k, (j, _) in enumerate(local_bits):
                    word |= ((res >> k) & 1) << j
                for j, gb in global_bits:
                    word |= np.int64(((p >> gb) & 1) << j)
                out[idx] = word
        finally:
            for dev, _, sampler in samplers:
                with cp.cuda.Device(dev):
                    gpu.sampler_destroy(sampler)
        return out

    # ---------------------------------------------------------- state vector

    def state_vector(self):
        """The full state vector in *logical* qubit order, as a host array.

        ``MultiSV.gather`` concatenates the sub-SVs in global-index order,
        which is the *physical* bit order; a host-side transpose undoes pi.
        (Bringing pi back to identity with device-side swaps would serve a
        future device-resident consumer; a host copy is being made anyway, so
        reordering on the host is free of extra transfers.)
        """
        full = self.msv.gather()
        if self.perm == list(range(self.nqubits)):
            return full
        n = self.nqubits
        # gathered axis a holds physical bit n-1-a; logical bit q must read
        # physical bit perm[q], i.e. output axis a' takes input axis
        # n-1-perm[n-1-a']
        axes = [n - 1 - self.perm[n - 1 - a] for a in range(n)]
        return full.reshape((2,) * n).transpose(axes).reshape(-1)
