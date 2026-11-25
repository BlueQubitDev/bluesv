"""CUDA C++ source for every bluesv GPU kernel.

Compiled once per process by :mod:`bluesv.gpu._module` into a single
``cupy.RawModule`` (NVRTC, ``--std=c++14``) with explicit ``name_expressions``
for the templated entry points.

Index machinery
---------------
Every "grouped" op (apply_matrix, generalized permutation, expectation,
abs2sum bins) enumerates only the indices it actually touches.  Given a set of
*fixed* index bits (targets + controls, or bins + mask), a linear group id
``g`` is expanded to a state-vector index by inserting a zero bit at each fixed
position, lowest first -- the ``pext``-inverse (``pdep``) of plan section 4,
precomputed host-side as a list of low masks ``(1 << p) - 1``.  The required
control values (or the bin/mask deposit) are then OR'ed in.  Non-matching
indices are never enumerated, so a control really does halve the touched
volume.
"""

CUDA_SOURCE = r"""
typedef long long i64;

#define MAXF 64          /* max number of fixed index bits                */
#define MAXD 64          /* max 2^k handled by the by-value offset struct */
#define SAMPLER_BLOCK 1024

struct Masks { i64 m[MAXF]; };
struct Offs  { i64 o[MAXD]; };
struct Ints  { int  v[MAXF]; };

extern __shared__ char bluesv_smem[];

/* ------------------------------------------------------------------ complex */

/* alignas gives float2/double2 semantics: the compiler emits vectorized
 * 8/16-byte loads and stores for state-vector traffic. */
template <typename T> struct alignas(2 * sizeof(T)) Cx { T x; T y; };

template <typename T> __device__ __forceinline__ Cx<T> cxmake(T a, T b) {
    Cx<T> r; r.x = a; r.y = b; return r;
}
template <typename T> __device__ __forceinline__ Cx<T> cadd(Cx<T> a, Cx<T> b) {
    return cxmake<T>(a.x + b.x, a.y + b.y);
}
template <typename T> __device__ __forceinline__ Cx<T> cmul(Cx<T> a, Cx<T> b) {
    return cxmake<T>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
template <typename T> __device__ __forceinline__ Cx<T> cscale(Cx<T> a, T s) {
    return cxmake<T>(a.x * s, a.y * s);
}

/* ``acc += m * v`` as exactly four FMAs.
 *
 * Spelling this out matters: ``cadd(acc, cmul(m, v))`` compiles to
 * mul + fma + add per component (the compiler may contract a*b+c but may not
 * *reassociate* acc + (a*b - c*d)), i.e. 6 instructions instead of 4.  Every
 * apply_matrix kernel is FMA-issue bound from k=4 up, where that difference is
 * worth ~1.4x of effective bandwidth. */
template <typename T> __device__ __forceinline__ T fmadd(T a, T b, T c);
template <> __device__ __forceinline__ float fmadd<float>(float a, float b,
                                                          float c) {
    return __fmaf_rn(a, b, c);
}
template <> __device__ __forceinline__ double fmadd<double>(double a, double b,
                                                            double c) {
    return __fma_rn(a, b, c);
}

template <typename T>
__device__ __forceinline__ void cfma(Cx<T> &acc, Cx<T> m, Cx<T> v) {
    acc.x = fmadd<T>(m.x, v.x, acc.x);
    acc.x = fmadd<T>(-m.y, v.y, acc.x);
    acc.y = fmadd<T>(m.x, v.y, acc.y);
    acc.y = fmadd<T>(m.y, v.x, acc.y);
}

/* ------------------------------------------------------------- index expand */

__device__ __forceinline__ i64 expand_index(i64 g, const Masks &mk, int nf,
                                            i64 base_value) {
    i64 idx = g;
    for (int i = 0; i < nf; ++i) {
        i64 lo = idx & mk.m[i];
        idx = ((idx ^ lo) << 1) | lo;
    }
    return idx | base_value;
}

/* -------------------------------------------------------- block reductions */

__device__ __forceinline__ double block_reduce_sum(double val, double *scratch,
                                                   int tid, int nthreads) {
    int lane = tid & 31;
    int wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(0xffffffffu, val, off);
    if (lane == 0) scratch[wid] = val;
    __syncthreads();
    int nw = (nthreads + 31) >> 5;
    val = (tid < nw) ? scratch[tid] : 0.0;
    if (wid == 0) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            val += __shfl_down_sync(0xffffffffu, val, off);
    }
    __syncthreads();
    return val;   /* meaningful in tid == 0 */
}

/* ==========================================================================
 * apply_matrix -- k = 1, 2 : one thread owns one 2^k amplitude group
 * ======================================================================= */

/* TODO(M3): when the targets are among the lowest ~5 index bits, adjacent
 * threads own groups whose amplitudes are interleaved, so each 32-byte
 * request uses only 1/2^k of its sectors (measured: 1620 -> 575 GB/s from
 * k=1 to k=4 on an A100).  Fix with a per-warp shuffle or a small shared
 * staging buffer that transposes the group/lane axes before the GEMV.
 * TODO(M3): a *low* control bit has the same effect (1605 -> 780 GB/s at
 * k=1) because the enumeration skips every other cache line. */
template <typename T, int K>
__global__ void apply_matrix_small(Cx<T> *sv, const Cx<T> *mat, Masks mk,
                                   int nf, i64 ctrl_value, Offs off,
                                   i64 n_groups) {
    const int DIM = 1 << K;
    __shared__ Cx<T> ms[1 << (2 * K)];
    for (int t = threadIdx.x; t < DIM * DIM; t += blockDim.x) ms[t] = mat[t];
    __syncthreads();

    i64 g = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    i64 base = expand_index(g, mk, nf, ctrl_value);

    Cx<T> v[DIM];
    #pragma unroll
    for (int s = 0; s < DIM; ++s) v[s] = sv[base + off.o[s]];
    if (K <= 2) {
        /* K <= 2 is bandwidth bound and, with low targets, a thread's 2^K
         * amplitudes are contiguous: buffering the results lets ptxas merge
         * the stores into one vector transaction, which interleaving the
         * GEMV with the stores prevents (measured: 1517 -> 996 GB/s). */
        Cx<T> out[DIM];
        #pragma unroll
        for (int r = 0; r < DIM; ++r) {
            Cx<T> acc = cmul<T>(ms[r * DIM + 0], v[0]);
            #pragma unroll
            for (int s = 1; s < DIM; ++s) cfma<T>(acc, ms[r * DIM + s], v[s]);
            out[r] = acc;
        }
        #pragma unroll
        for (int r = 0; r < DIM; ++r) sv[base + off.o[r]] = out[r];
    } else {
        #pragma unroll
        for (int r = 0; r < DIM; ++r) {
            Cx<T> acc = cmul<T>(ms[r * DIM + 0], v[0]);
            #pragma unroll
            for (int s = 1; s < DIM; ++s) cfma<T>(acc, ms[r * DIM + s], v[s]);
            sv[base + off.o[r]] = acc;
        }
    }
}

/* ==========================================================================
 * apply_matrix -- low target bits: contiguous-window staging.
 *
 * If every target sits in the low K + C index bits and no *control* does,
 * then the 2^C consecutive groups of a block occupy exactly one contiguous
 * run of 2^(K+C) amplitudes (the group id's low C bits land on the C lowest
 * free positions, and the target bits fill the rest of the window).  The
 * block can therefore stream that run in and out with perfectly coalesced
 * linear accesses and do the group/lane transpose in shared memory, instead
 * of each thread issuing 2^K requests strided by 2^target.
 *
 * ``amps`` is [2^K][NB + 1]: the pad keeps both the transposed staging store
 * and the lane-contiguous GEMV read bank-conflict free.  ``spos`` holds the
 * target positions in ascending order and ``srank`` the matrix-index bit each
 * one carries, so the (substate, group) decomposition of a linear offset is
 * one unrolled K-step loop.
 *
 * Tried and rejected: register blocking (one thread owning G groups, so each
 * shared read of a matrix element feeds G FMAs).  It costs more in occupancy
 * and spills than it saves in LDS issue at every K -- measured on an A100,
 * K=4 low targets: G=1 1173, G=2 980, G=3 546, G=4 731 GB/s.
 * ======================================================================= */

/* (substate, local group) of a linear offset inside the window.  CONTIG is
 * the common case ``targets == [0 .. K-1]``, where it is two instructions
 * instead of K unrolled insert/extract steps. */
/* Linear staged offset -> offset inside the block's window.  With control
 * bits *inside* the window the staged amplitudes are the matching subset of
 * it, so a zero bit is inserted at each low control position (the required
 * value is already in ``base``).  The block then reads runs of 2^p contiguous
 * amplitudes, p being the lowest control position -- one whole sector per run
 * as soon as p >= 2, where the one-thread-per-group kernel instead issues one
 * 8-byte request per 2^p amplitudes and leans on L1 to recover the rest. */
template <bool HASCTRL>
__device__ __forceinline__ int stage_woff(int i, Ints clomask, int ncl) {
    if (!HASCTRL) return i;
    for (int j = 0; j < ncl; ++j) {
        int lo = i & clomask.v[j];
        i = ((i ^ lo) << 1) | lo;
    }
    return i;
}

template <int K, bool CONTIG>
__device__ __forceinline__ int stage_split(int i, Ints spos, Ints srank,
                                           int &rem) {
    if (CONTIG) { rem = i >> K; return i & ((1 << K) - 1); }
    int s = 0;
    rem = i;
    #pragma unroll
    for (int j = K - 1; j >= 0; --j) {
        int p = spos.v[j];
        s |= ((rem >> p) & 1) << srank.v[j];
        int lo = rem & ((1 << p) - 1);
        rem = ((rem >> (p + 1)) << p) | lo;
    }
    return s;
}

template <typename T, int K, bool CONTIG, bool HASCTRL>
__global__ void apply_matrix_stage(Cx<T> *sv, const Cx<T> *mat, Masks mk,
                                   int nf, i64 ctrl_value, Ints spos,
                                   Ints srank, Ints clomask, int ncl,
                                   int lognb, i64 n_groups) {
    const int DIM = 1 << K;
    const int NB = 1 << lognb;              /* groups (= threads) per block */
    const int NT = NB;
    const int SPAN = NB + 1;
    Cx<T> *amps = reinterpret_cast<Cx<T> *>(bluesv_smem);   /* [DIM][SPAN] */
    Cx<T> *ms = amps + DIM * SPAN;

    for (int t = threadIdx.x; t < DIM * DIM; t += NT) ms[t] = mat[t];

    i64 base = expand_index((i64)blockIdx.x << lognb, mk, nf, ctrl_value);
    const int total = DIM << lognb;

    for (int i = threadIdx.x; i < total; i += NT) {
        Cx<T> a = sv[base + stage_woff<HASCTRL>(i, clomask, ncl)];
        int rem;
        int s = stage_split<K, CONTIG>(i, spos, srank, rem);
        amps[s * SPAN + rem] = a;
    }
    __syncthreads();

    /* thread threadIdx.x owns columns threadIdx.x + g*NT of ``amps`` and is
     * their only reader and only writer, so no barrier is needed in here. */
    Cx<T> v[DIM];
    #pragma unroll
    for (int s = 0; s < DIM; ++s) v[s] = amps[s * SPAN + threadIdx.x];
    #pragma unroll
    for (int r = 0; r < DIM; ++r) {
        Cx<T> acc = cmul<T>(ms[r * DIM + 0], v[0]);
        #pragma unroll
        for (int s = 1; s < DIM; ++s) cfma<T>(acc, ms[r * DIM + s], v[s]);
        amps[r * SPAN + threadIdx.x] = acc;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < total; i += NT) {
        int rem;
        int s = stage_split<K, CONTIG>(i, spos, srank, rem);
        sv[base + stage_woff<HASCTRL>(i, clomask, ncl)] = amps[s * SPAN + rem];
    }
}

/* ==========================================================================
 * apply_matrix -- k = 3..6 : block-cooperative.
 *
 * Thread mapping matters more than anything else here.  ``threadIdx.x``
 * indexes the *group* (32 of them, one warp wide) and ``threadIdx.y`` the
 * matrix row/lane, so a warp's 32 loads of ``sv[base_g + off[s]]`` walk
 * consecutive groups -- fully coalesced whenever the targets are high bits.
 * The staged amplitudes are therefore stored lane-major, ``amps[s][g]``,
 * which is also bank-conflict free.
 * ======================================================================= */

#define APPLY_GROUPS_PER_BLOCK 32

/* TODO(M3): at k=6 this is compute-bound, not bandwidth-bound -- 2^6 complex
 * FMAs per amplitude is ~48 flop/byte, i.e. >40 TFLOP/s would be needed to
 * saturate an A100's HBM.  Measured 271 GB/s.  Needs register blocking over
 * several groups per thread plus a tensor-core / fp32x2 path. */
template <typename T, int K, bool MAT_SHARED>
__global__ void apply_matrix_multi(Cx<T> *sv, const Cx<T> *mat, Masks mk,
                                   int nf, i64 ctrl_value, Offs off,
                                   i64 n_groups) {
    const int DIM = 1 << K;
    const int GPB = APPLY_GROUPS_PER_BLOCK;
    const int TY = blockDim.y;
    Cx<T> *amps = reinterpret_cast<Cx<T> *>(bluesv_smem);   /* [DIM][GPB] */
    Cx<T> *msh = amps + DIM * GPB;

    if (MAT_SHARED) {
        int tid = threadIdx.y * GPB + threadIdx.x;
        int nt = GPB * TY;
        for (int t = tid; t < DIM * DIM; t += nt) msh[t] = mat[t];
    }

    i64 grp = (i64)blockIdx.x * GPB + threadIdx.x;
    bool act = grp < n_groups;
    i64 base = act ? expand_index(grp, mk, nf, ctrl_value) : (i64)0;
    if (act)
        for (int s = threadIdx.y; s < DIM; s += TY)
            amps[s * GPB + threadIdx.x] = sv[base + off.o[s]];
    __syncthreads();

    if (act) {
        const Cx<T> *m = MAT_SHARED ? msh : mat;
        for (int r = threadIdx.y; r < DIM; r += TY) {
            Cx<T> acc = cmul<T>(m[r * DIM + 0], amps[0 * GPB + threadIdx.x]);
            #pragma unroll
            for (int s = 1; s < DIM; ++s)
                cfma<T>(acc, m[r * DIM + s], amps[s * GPB + threadIdx.x]);
            sv[base + off.o[r]] = acc;
        }
    }
}

/* ==========================================================================
 * apply_matrix -- k >= 7 (rare, fused gates): one block per group, runtime
 * dim, offsets and matrix in global memory.
 * ======================================================================= */

/* TODO(M3): one block per group serializes the inner GEMV over dim^2 global
 * matrix reads.  k >= 7 only arises from caller-side gate fusion, so this is
 * deliberately the simplest correct thing. */
template <typename T>
__global__ void apply_matrix_generic(Cx<T> *sv, const Cx<T> *mat,
                                     const i64 *toff, Masks mk, int nf,
                                     i64 ctrl_value, int dim, i64 n_groups) {
    Cx<T> *a = reinterpret_cast<Cx<T> *>(bluesv_smem);
    i64 grp = (i64)blockIdx.x;
    if (grp >= n_groups) return;
    i64 base = expand_index(grp, mk, nf, ctrl_value);
    for (int s = threadIdx.x; s < dim; s += blockDim.x)
        a[s] = sv[base + toff[s]];
    __syncthreads();
    for (int r = threadIdx.x; r < dim; r += blockDim.x) {
        Cx<T> acc = cxmake<T>((T)0, (T)0);
        for (int s = 0; s < dim; ++s) cfma<T>(acc, mat[(i64)r * dim + s], a[s]);
        sv[base + toff[r]] = acc;
    }
}

/* ==========================================================================
 * generalized permutation matrix A = D P
 * ======================================================================= */

/* Pure-diagonal fast path: elementwise multiply keyed by the target bits.
 * One thread per touched amplitude -- fully coalesced when no controls. */
template <typename T>
__global__ void apply_diagonal(Cx<T> *sv, const Cx<T> *diag, Masks mk, int nf,
                               i64 ctrl_value, Ints tbits, int nt,
                               i64 n_active) {
    i64 stride = (i64)gridDim.x * blockDim.x;
    for (i64 g = (i64)blockIdx.x * blockDim.x + threadIdx.x; g < n_active;
         g += stride) {
        i64 idx = expand_index(g, mk, nf, ctrl_value);
        int sub = 0;
        for (int j = 0; j < nt; ++j)
            sub |= (int)((idx >> tbits.v[j]) & (i64)1) << j;
        sv[idx] = cmul<T>(diag[sub], sv[idx]);
    }
}

/* Permutation (optionally with diagonal): block-cooperative gather.
 * TODO(M3): unlike apply_matrix_multi this still puts the lane on
 * threadIdx.x, so the loads are strided when the targets are high bits.
 * Transpose it the same way (groups on x, lanes on y). */
template <typename T>
__global__ void apply_genperm(Cx<T> *sv, const Cx<T> *diag, const i64 *perm,
                              const i64 *toff, Masks mk, int nf,
                              i64 ctrl_value, int dim, i64 n_groups,
                              int has_diag) {
    Cx<T> *amps = reinterpret_cast<Cx<T> *>(bluesv_smem);
    i64 grp = (i64)blockIdx.x * blockDim.y + threadIdx.y;
    bool act = grp < n_groups;
    i64 base = act ? expand_index(grp, mk, nf, ctrl_value) : (i64)0;
    Cx<T> *a = amps + threadIdx.y * dim;
    if (act)
        for (int s = threadIdx.x; s < dim; s += blockDim.x)
            a[s] = sv[base + toff[s]];
    __syncthreads();
    if (act)
        for (int r = threadIdx.x; r < dim; r += blockDim.x) {
            Cx<T> v = a[perm[r]];
            sv[base + toff[r]] = has_diag ? cmul<T>(diag[r], v) : v;
        }
}

/* ==========================================================================
 * apply_pauli_rotation:  exp(i theta P) = cos(theta) I + i sin(theta) P
 * ======================================================================= */

/* <i|P|j> coefficient for j = i ^ xor_mask, as (cr, ci) in {+-1, +-i}. */
__device__ __forceinline__ void pauli_coeff(i64 idx, i64 ymask, i64 zmask,
                                            int ny, double &cr, double &ci) {
    int n1 = __popcll(idx & ymask);
    int e = ((3 * ny - 2 * n1) % 4 + 4) % 4;    /* i^e */
    double sgn = (__popcll(idx & zmask) & 1) ? -1.0 : 1.0;
    cr = 0.0; ci = 0.0;
    if (e == 0)      cr = sgn;
    else if (e == 1) ci = sgn;
    else if (e == 2) cr = -sgn;
    else             ci = -sgn;
}

/* xor_mask == 0 (only I/Z factors): purely diagonal. */
template <typename T>
__global__ void pauli_diag(Cx<T> *sv, double cth, double sth, i64 zmask,
                           Masks mk, int nf, i64 ctrl_value, i64 n_active) {
    i64 stride = (i64)gridDim.x * blockDim.x;
    for (i64 g = (i64)blockIdx.x * blockDim.x + threadIdx.x; g < n_active;
         g += stride) {
        i64 idx = expand_index(g, mk, nf, ctrl_value);
        double cr, ci;
        pauli_coeff(idx, (i64)0, zmask, 0, cr, ci);
        /* factor = cos + i*sin*coeff */
        double fr = cth - sth * ci;
        double fi = sth * cr;
        Cx<T> a = sv[idx];
        sv[idx] = cxmake<T>((T)(fr * (double)a.x - fi * (double)a.y),
                            (T)(fr * (double)a.y + fi * (double)a.x));
    }
}

/* xor_mask != 0: one thread per {i, i ^ xor_mask} pair. */
template <typename T>
__global__ void pauli_pair(Cx<T> *sv, double cth, double sth, i64 xmask,
                           i64 ymask, i64 zmask, int ny, Masks mk, int nf,
                           i64 ctrl_value, i64 n_pairs) {
    i64 stride = (i64)gridDim.x * blockDim.x;
    for (i64 g = (i64)blockIdx.x * blockDim.x + threadIdx.x; g < n_pairs;
         g += stride) {
        i64 i0 = expand_index(g, mk, nf, ctrl_value);
        i64 i1 = i0 ^ xmask;
        double cr0, ci0, cr1, ci1;
        pauli_coeff(i0, ymask, zmask, ny, cr0, ci0);
        pauli_coeff(i1, ymask, zmask, ny, cr1, ci1);
        /* i*sin*coeff */
        double f0r = -sth * ci0, f0i = sth * cr0;
        double f1r = -sth * ci1, f1i = sth * cr1;
        Cx<T> a = sv[i0], b = sv[i1];
        double ar = (double)a.x, ai = (double)a.y;
        double br = (double)b.x, bi = (double)b.y;
        sv[i0] = cxmake<T>((T)(cth * ar + f0r * br - f0i * bi),
                           (T)(cth * ai + f0r * bi + f0i * br));
        sv[i1] = cxmake<T>((T)(cth * br + f1r * ar - f1i * ai),
                           (T)(cth * bi + f1r * ai + f1i * ar));
    }
}

/* ==========================================================================
 * abs2sum
 * ======================================================================= */

/* Two partial sums per block: parity 0 and parity 1 of popcount(idx & mask). */
template <typename T>
__global__ void abs2sum_z(const Cx<T> *sv, i64 n, i64 basis_mask,
                          double *partials) {
    double *scratch = reinterpret_cast<double *>(bluesv_smem);
    double s0 = 0.0, s1 = 0.0;
    i64 stride = (i64)gridDim.x * blockDim.x;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        Cx<T> a = sv[i];
        double p = (double)a.x * (double)a.x + (double)a.y * (double)a.y;
        if (__popcll(i & basis_mask) & 1) s1 += p; else s0 += p;
    }
    double t0 = block_reduce_sum(s0, scratch, threadIdx.x, blockDim.x);
    double t1 = block_reduce_sum(s1, scratch, threadIdx.x, blockDim.x);
    if (threadIdx.x == 0) {
        partials[2 * blockIdx.x + 0] = t0;
        partials[2 * blockIdx.x + 1] = t1;
    }
}

/* Masked marginal bins: grid.x = bin, grid.y = chunk of the free-bit range.
 * Deterministic (no atomics) -- the chunk partials are summed host-side. */
/* TODO(M3): the per-bin enumeration is coalesced only when bit_ordering and
 * mask_ordering are high index bits; low bins give a 2^len stride. */
template <typename T>
__global__ void abs2sum_bins(const Cx<T> *sv, double *partials, Masks mk,
                             int nf, Ints bo, int nbo, i64 mask_value,
                             i64 n_free, int n_chunks) {
    double *scratch = reinterpret_cast<double *>(bluesv_smem);
    i64 bin = (i64)blockIdx.x;
    i64 deposit = mask_value;
    for (int j = 0; j < nbo; ++j)
        deposit |= ((bin >> j) & (i64)1) << bo.v[j];

    double acc = 0.0;
    i64 stride = (i64)n_chunks * blockDim.x;
    for (i64 g = (i64)blockIdx.y * blockDim.x + threadIdx.x; g < n_free;
         g += stride) {
        i64 idx = expand_index(g, mk, nf, deposit);
        Cx<T> a = sv[idx];
        acc += (double)a.x * (double)a.x + (double)a.y * (double)a.y;
    }
    double tot = block_reduce_sum(acc, scratch, threadIdx.x, blockDim.x);
    if (threadIdx.x == 0) partials[bin * n_chunks + blockIdx.y] = tot;
}

/* |amp|^2 as an fp64 array (sampler / batch-measure helper). */
template <typename T>
__global__ void abs2_array(const Cx<T> *sv, double *out, i64 n) {
    i64 stride = (i64)gridDim.x * blockDim.x;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        Cx<T> a = sv[i];
        out[i] = (double)a.x * (double)a.x + (double)a.y * (double)a.y;
    }
}

/* ==========================================================================
 * collapse
 * ======================================================================= */

template <typename T>
__global__ void collapse_z(Cx<T> *sv, i64 n, i64 basis_mask, int parity,
                           double scale) {
    i64 stride = (i64)gridDim.x * blockDim.x;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int par = (int)(__popcll(i & basis_mask) & 1);
        if (par == parity) sv[i] = cscale<T>(sv[i], (T)scale);
        else sv[i] = cxmake<T>((T)0, (T)0);
    }
}

template <typename T>
__global__ void collapse_bs(Cx<T> *sv, i64 n, i64 mask, i64 value,
                            double scale) {
    i64 stride = (i64)gridDim.x * blockDim.x;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        if ((i & mask) == value) sv[i] = cscale<T>(sv[i], (T)scale);
        else sv[i] = cxmake<T>((T)0, (T)0);
    }
}

/* ==========================================================================
 * swap_index_bits -- new[i] = old[sigma(i)], sigma the simultaneous product
 * of disjoint bit transpositions (pairs (pa[j], pb[j])).
 *
 * sigma is an involution, so one thread owns one unordered pair
 * {i, sigma(i)}: it reads both amplitudes and writes each side iff its
 * *source* index matches the mask -- race-free in place, zero workspace, and
 * the masked copy-not-permutation semantics fall out naturally.
 *
 * Fixed points of sigma get no threads.  The host launches one grid per
 * "level" t = 0..npairs-1, enumerating the canonical members whose
 * transpositions 0..t-1 have equal bits and whose transposition t reads
 * (bit_pa, bit_pb) = (0, 1): expand_index fixes {pb[0..t-1], pa[t], pb[t]}
 * with base_value setting pb[t], and the loop below copies bit pa[j] into
 * pb[j] for j < t.  Summed over t, the levels enumerate every non-fixed
 * unordered pair exactly once (the owner of {i, sigma(i)} is the side whose
 * lowest differing transposition t reads (0, 1), at level t).
 * ======================================================================= */

template <typename T>
__global__ void swap_index_bits(Cx<T> *sv, Masks mk, int nf, i64 base_value,
                                Ints pa, Ints pb, int npairs, int level,
                                i64 mask_mask, i64 mask_value, i64 n_active) {
    i64 stride = (i64)gridDim.x * blockDim.x;
    for (i64 g = (i64)blockIdx.x * blockDim.x + threadIdx.x; g < n_active;
         g += stride) {
        i64 i0 = expand_index(g, mk, nf, base_value);
        for (int j = 0; j < level; ++j)         /* equal-bit transpositions */
            i0 |= ((i0 >> pa.v[j]) & (i64)1) << pb.v[j];
        i64 i1 = i0;
        for (int j = level; j < npairs; ++j) {  /* j < level: sigma no-ops  */
            i64 d = ((i0 >> pa.v[j]) ^ (i0 >> pb.v[j])) & (i64)1;
            i1 ^= (d << pa.v[j]) | (d << pb.v[j]);
        }
        Cx<T> a = sv[i0], b = sv[i1];
        if ((i1 & mask_mask) == mask_value) sv[i0] = b;
        if ((i0 & mask_mask) == mask_value) sv[i1] = a;
    }
}

/* ==========================================================================
 * mdsib_swap -- one global-involving transposition between two sub-SVs
 * (multi_device_swap_index_bits).
 *
 * loc is the sub-SV whose value of the swapped global bit is 0, peer the one
 * where it is 1; peer may live on another device (P2P reads and writes, peer
 * access enabled host-side).  One thread owns one unordered element pair: it
 * reads both amplitudes and writes each side iff its direction is enabled,
 * so the exchange is race-free in place with zero staging.  The source-mask
 * direction gating (global mask bits, and a mask on the swapped local bit)
 * is resolved host-side into write_loc / write_peer; lmask/lvalue carry the
 * residual local mask, which never contains the swapped local bit and is
 * therefore identical for both sides of a pair.
 *
 * l >= 0 (global<->local): thread g owns {loc[iq | 1<<l], peer[iq]} with iq
 * the local index formed by inserting a 0 at bit l; the full range is the
 * half size.  l < 0 (global<->global): thread g owns {loc[g], peer[g]};
 * the full range is the whole sub-SV.
 *
 * [g0, g1) bounds the pairs this launch owns: the M5b full-duplex exchange
 * launches the kernel on *both* devices concurrently, each on half the
 * range, so each drives one link direction at full rate with zero staging.
 * Pair ownership stays exclusive, so the split changes nothing about the
 * race-freedom argument.
 * ======================================================================= */

template <typename T>
__global__ void mdsib_swap(Cx<T> *loc, Cx<T> *peer, int l, i64 g0, i64 g1,
                           i64 lmask, i64 lvalue, int write_loc,
                           int write_peer) {
    i64 stride = (i64)gridDim.x * blockDim.x;
    for (i64 g = g0 + (i64)blockIdx.x * blockDim.x + threadIdx.x; g < g1;
         g += stride) {
        i64 ip = g, iq = g;
        if (l >= 0) {
            iq = ((g >> l) << (l + 1)) | (g & (((i64)1 << l) - 1));
            ip = iq | ((i64)1 << l);
        }
        if ((iq & lmask) != lvalue) continue;
        Cx<T> a = loc[ip], b = peer[iq];
        if (write_loc)  loc[ip] = b;
        if (write_peer) peer[iq] = a;
    }
}

/* ==========================================================================
 * expectation
 * ======================================================================= */

/* TODO(M3): same thread-mapping caveat as apply_genperm -- lanes on
 * threadIdx.x means strided state-vector reads for high basis bits. */
template <typename T>
__global__ void expect_dense(const Cx<T> *sv, const Cx<T> *mat,
                             const i64 *toff, Masks mk, int nf, int dim,
                             i64 n_groups, double *partials) {
    Cx<T> *amps = reinterpret_cast<Cx<T> *>(bluesv_smem);
    double *scratch = reinterpret_cast<double *>(amps + (int)blockDim.y * dim);

    i64 grp = (i64)blockIdx.x * blockDim.y + threadIdx.y;
    bool act = grp < n_groups;
    i64 base = act ? expand_index(grp, mk, nf, (i64)0) : (i64)0;
    Cx<T> *a = amps + threadIdx.y * dim;
    if (act)
        for (int s = threadIdx.x; s < dim; s += blockDim.x)
            a[s] = sv[base + toff[s]];
    __syncthreads();

    double ar = 0.0, ai = 0.0;
    if (act)
        for (int r = threadIdx.x; r < dim; r += blockDim.x) {
            double rr = 0.0, ri = 0.0;
            for (int s = 0; s < dim; ++s) {
                double mr = (double)mat[(i64)r * dim + s].x;
                double mi = (double)mat[(i64)r * dim + s].y;
                double vr = (double)a[s].x, vi = (double)a[s].y;
                rr += mr * vr - mi * vi;
                ri += mr * vi + mi * vr;
            }
            double cr = (double)a[r].x, ci = -(double)a[r].y;
            ar += cr * rr - ci * ri;
            ai += cr * ri + ci * rr;
        }
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int nth = blockDim.x * blockDim.y;
    double tr = block_reduce_sum(ar, scratch, tid, nth);
    double ti = block_reduce_sum(ai, scratch, tid, nth);
    if (tid == 0) {
        partials[2 * blockIdx.x + 0] = tr;
        partials[2 * blockIdx.x + 1] = ti;
    }
}

template <typename T>
__global__ void expect_pauli(const Cx<T> *sv, i64 n, i64 xmask, i64 ymask,
                             i64 zmask, int ny, double *partials) {
    double *scratch = reinterpret_cast<double *>(bluesv_smem);
    double acc = 0.0;
    i64 stride = (i64)gridDim.x * blockDim.x;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        double cr, ci;
        pauli_coeff(i, ymask, zmask, ny, cr, ci);
        Cx<T> a = sv[i];
        Cx<T> b = sv[i ^ xmask];
        double pr = cr * (double)b.x - ci * (double)b.y;
        double pi = cr * (double)b.y + ci * (double)b.x;
        acc += (double)a.x * pr + (double)a.y * pi;
    }
    double tot = block_reduce_sum(acc, scratch, threadIdx.x, blockDim.x);
    if (threadIdx.x == 0) partials[blockIdx.x] = tot;
}

/* ==========================================================================
 * sampler
 * ======================================================================= */

/* Per-1024-amplitude squared-norm sums: the n >= 18 blueprint's preprocess.
 *
 * One warp owns one SAMPLER_BLOCK of amplitudes, so the whole grid is a
 * single streaming pass over the state vector with 32 coalesced loads per
 * lane and a shuffle reduction -- no shared memory, no index arithmetic and
 * no per-block barrier.  (The general ``abs2sum_bins`` path can express this
 * as 2^(n-10) bins of 1024, but pays an n-10 step ``expand_index`` per
 * amplitude and a full block reduction per 1024 of them: 5.5x slower.)
 * Deterministic: the accumulation order is fixed by lane and by the reduction
 * tree, with no floating-point atomics. */
template <typename T>
__global__ void sampler_block_sums(const Cx<T> *sv, double *out, i64 nblocks) {
    const int lane = threadIdx.x & 31;
    i64 stride = ((i64)gridDim.x * blockDim.x) >> 5;
    for (i64 b = (((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
         b < nblocks; b += stride) {
        const Cx<T> *p = sv + b * SAMPLER_BLOCK;
        double acc = 0.0;
        #pragma unroll
        for (int j = 0; j < SAMPLER_BLOCK / 32; ++j) {
            Cx<T> a = p[j * 32 + lane];
            acc += (double)a.x * (double)a.x + (double)a.y * (double)a.y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) out[b] = acc;
    }
}

/* n < 18: full fp64 cumulative array in the extra workspace. */
__global__ void sample_full(const double *cum, i64 n, const double *rnd,
                            int nshots, Ints bo, int nbo, i64 *out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nshots) return;
    double r = rnd[t];
    i64 lo = 0, hi = n - 1;
    while (lo < hi) {
        i64 mid = (lo + hi) >> 1;
        if (cum[mid] > r) hi = mid; else lo = mid + 1;
    }
    i64 idx = lo;
    i64 packed = 0;
    for (int j = 0; j < nbo; ++j)
        packed |= ((idx >> bo.v[j]) & (i64)1) << j;
    out[t] = packed;
}

/* n >= 18: binary search the block prefix sums, then a *warp-cooperative*
 * fine scan inside the chosen 1024-amplitude block.
 *
 * One warp per shot: each pass reads 32 amplitudes (coalesced), inclusive-
 * scans them across the lanes and ballots for the first lane that crosses the
 * randnum.  That replaces a 1024-step serial walk whose loads could not
 * overlap -- with 1024 shots the kernel is pure latency, and the warp form is
 * ~20x faster (0.31 ms -> 0.016 ms at n=28). */
template <typename T>
__global__ void sample_block(const Cx<T> *sv, const double *bcum, i64 nblocks,
                             double total, const double *rnd, int nshots,
                             Ints bo, int nbo, i64 *out) {
    int shot = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (shot >= nshots) return;          /* uniform within the warp */
    double r = rnd[shot];
    i64 lo = 0, hi = nblocks - 1;
    while (lo < hi) {
        i64 mid = (lo + hi) >> 1;
        if (bcum[mid] > r) hi = mid; else lo = mid + 1;
    }
    i64 b = lo;
    double running = (b > 0) ? bcum[b - 1] : 0.0;
    i64 start = b * SAMPLER_BLOCK;
    i64 idx = start + SAMPLER_BLOCK - 1;
    for (int c = 0; c < SAMPLER_BLOCK; c += 32) {
        Cx<T> a = sv[start + c + lane];
        double x = ((double)a.x * (double)a.x
                    + (double)a.y * (double)a.y) / total;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            double y = __shfl_up_sync(0xffffffffu, x, off);
            if (lane >= off) x += y;
        }
        unsigned hitmask = __ballot_sync(0xffffffffu, running + x > r);
        if (hitmask) { idx = start + c + (i64)(__ffs(hitmask) - 1); break; }
        running += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) {
        i64 packed = 0;
        for (int j = 0; j < nbo; ++j)
            packed |= ((idx >> bo.v[j]) & (i64)1) << j;
        out[shot] = packed;
    }
}
"""
