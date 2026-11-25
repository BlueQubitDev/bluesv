"""Print the CUDA peer-access matrix and the exact error a cross-pair
``cudaDeviceEnablePeerAccess`` returns.

Usage::

    CUDA_DEVICE_ORDER=PCI_BUS_ID python src/bluesv/tools/probe_p2p_matrix.py [--enable I J ...]

Only queries and ``deviceEnablePeerAccess`` are issued -- no kernel ever
dereferences a peer pointer, so a refused pair cannot poison the context.
"""

from __future__ import annotations

import argparse
import sys

import cupy as cp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--enable", type=int, nargs="*", default=[0, 2, 0, 1],
                    help="ordered pairs (flat list) to try enablePeerAccess on; "
                         "default: 0 2 (cross pair) and 0 1 (NVLink pair)")
    args = ap.parse_args(argv)
    rt = cp.cuda.runtime
    ndev = rt.getDeviceCount()
    print(f"cupy {cp.__version__}, CUDA runtime {rt.runtimeGetVersion()}, "
          f"driver {rt.driverGetVersion()}, {ndev} device(s)")
    for i in range(ndev):
        p = rt.getDeviceProperties(i)
        bus = p.get("pciBusID", "?")
        dom = p.get("pciDomainID", "?")
        print(f"  [{i}] {p['name'].decode()} pci {dom}:{bus} "
              f"uva={p.get('unifiedAddressing', '?')} "
              f"mem={p['totalGlobalMem'] / 2**30:.1f} GiB")

    print("cudaDeviceCanAccessPeer(i, j) for all ordered pairs:")
    print("      " + "".join(f"{j:>4d}" for j in range(ndev)))
    for i in range(ndev):
        row = []
        for j in range(ndev):
            row.append("  - " if i == j
                       else f"{rt.deviceCanAccessPeer(i, j):>4d}")
        print(f"  {i:>2d}: " + "".join(row))
    for i in range(ndev):
        for j in range(ndev):
            if i != j:
                print(f"  canAccessPeer({i}, {j}) = {rt.deviceCanAccessPeer(i, j)}")

    pairs = list(zip(args.enable[0::2], args.enable[1::2]))
    for (i, j) in pairs:
        print(f"cudaDeviceEnablePeerAccess on device {i} for peer {j} "
              f"(canAccessPeer={rt.deviceCanAccessPeer(i, j)}):")
        try:
            with cp.cuda.Device(i):
                rt.deviceEnablePeerAccess(j)
            print("  -> OK (enabled)")
        except cp.cuda.runtime.CUDARuntimeError as e:
            code = getattr(e, "status", None)
            print(f"  -> CUDARuntimeError status={code}: {e}")
        except Exception as e:
            print(f"  -> {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
