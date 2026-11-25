import sys, time, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__)); sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', '..'))
import spike
from bluesv.cpu import CpuStateVec
from bluesv.ref import apply_matrix as ref_apply
rng = np.random.default_rng(0)
def haar2():
    q, r = np.linalg.qr(rng.normal(size=(2,2)) + 1j*rng.normal(size=(2,2)))
    return (q * (np.diag(r)/abs(np.diag(r)))).astype(np.complex64)
# correctness at n=14
n=14; m=haar2()
sv0 = (rng.normal(size=2**n)+1j*rng.normal(size=2**n)).astype(np.complex64); sv0/=np.linalg.norm(sv0)
for t in (3, 7, 13):
    a = sv0.copy(); spike.apply1(a, n, t, m, 4)
    b = sv0.copy(); b = ref_apply(b, n, m, [t]) if False else None
    # reference via reshape
    r = sv0.reshape([2]*n).copy()  # axis for qubit t (little-endian bit t) is n-1-t
    r = np.moveaxis(np.tensordot(m, r, axes=([1],[n-1-t])), 0, n-1-t).reshape(-1)
    print(f"correct t={t}: max|d|={np.abs(a-r).max():.2e}")
# timing at n=26
n=26; N=2**n
sv = (rng.normal(size=N)+1j*rng.normal(size=N)).astype(np.complex64)
def best(f, reps=5):
    ts=[]
    for _ in range(reps):
        t0=time.perf_counter(); f(); ts.append(time.perf_counter()-t0)
    return min(ts)*1e3
for nt in (10, 20):
    print(f"threads={nt}: scale pass {best(lambda: spike.scale(sv,n,1.0,nt)):.1f} ms | "
          f"apply1 t=5 {best(lambda: spike.apply1(sv,n,5,m,nt)):.1f} ms | "
          f"t=15 {best(lambda: spike.apply1(sv,n,15,m,nt)):.1f} ms | "
          f"t=25 {best(lambda: spike.apply1(sv,n,25,m,nt)):.1f} ms")
# bluesv.cpu engine signature probe (the Numba comparison arm, bench2.py, was
# removed with the Numba engine; ADR 0004)
e = CpuStateVec(n, dtype=np.complex64) if 'dtype' in CpuStateVec.__init__.__code__.co_varnames else CpuStateVec(n)
print("CpuStateVec sig:", CpuStateVec.__init__.__code__.co_varnames[:8], "apply_matrix:", CpuStateVec.apply_matrix.__code__.co_varnames[:8])
