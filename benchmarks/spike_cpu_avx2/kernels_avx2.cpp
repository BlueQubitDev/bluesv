// bluesv.cpu._native_avx2 -- AVX2+FMA port of kernels.cpp (the AVX-512
// bluesv.cpu._native): apply_matrix for k = 1..4 targets on an interleaved
// complex64 / complex128 state vector, plus apply_run (a list of records
// whose bits all lie below block_bits, applied chunk by chunk so each
// 2**block_bits chunk stays cache resident across the whole list).
// Same algorithm, threading and blocking as kernels.cpp; only the vector
// width differs (ymm instead of zmm), so the traits change and the rest is
// untouched.  AVX-512 -> AVX2 mapping:
//   __m512/__m512d               -> __m256/__m256d
//   _mm512_mask_storeu_p{s,d}    -> _mm256_maskstore_p{s,d} (int-vector mask)
//   __mmask16/8 store mask       -> __m256i lane mask (Tr::mask_from_bits)
//   _mm512_permutexvar_ps        -> _mm256_permutevar8x32_ps
//   _mm512_permutexvar_pd        -> _mm256_permutevar8x32_ps on the float view
//                                   (AVX2 has no variable cross-lane pd permute)
//   _mm512_mask_blend (ODD mask) -> _mm256_blend_p{s,d} with an immediate
//   _mm512_broadcast_f64x2       -> _mm256_broadcast_pd
//   _mm512_set1_pd (as ps)       -> _mm256_set1_pd (as ps)
//   _mm512_loadu_si512           -> _mm256_loadu_si256
// One generic scheme:
//
//   * vectorize over the LB lowest sv index bits (LB = 2 for complex64: 4
//     complex per ymm; LB = 1 for complex128: 2 complex per ymm) -- so the
//     in-register ("low") targets are qubits 0-1 (complex64) / qubit 0
//     (complex128) instead of 0-2 / 0-1 in the AVX-512 build;
//   * target / control bits >= LB ("high") are inserted into the block walk
//     exactly like the spike (zero-bit insertion per sorted bit);
//   * target bits < LB ("low") are handled in-register with lane
//     permutations (xor pattern p) and a per-lane coefficient table;
//   * with no low targets (NL == 0) the coefficients are scalar (re, im)
//     pairs, each broadcast once per (input, output) and shared by two
//     register FMAs (see run_range).  The per-lane-table form costs a
//     shuffle per FMA pair on port 5 and an embedded-broadcast form costs a
//     load per FMA; either caps k = 4 at ~70% of the FMA peak, which at n =
//     26 on 10 cores is the DRAM streaming time, so blocking gained nothing;
//   * control bits < LB become a store mask.
//
// Semantics (== bluesv.ref.apply_matrix on an already-adjointed matrix):
//   new[base + off[r]] = sum_s M[r, s] * old[base + off[s]],
//   off[x] = deposit_bits(x, targets)  (bit i of r / s <-> targets[i]).
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <immintrin.h>
#include <cpuid.h>
#include <algorithm>
#include <complex>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace py = pybind11;

#ifndef BLUESV_HB_MAX
#define BLUESV_HB_MAX 8
#endif

// ---------------------------------------------------------------- traits ---
// M is the store-mask type: an __m256i whose lanes have the sign bit set
// where the store is enabled (what _mm256_maskstore_p{s,d} takes).  The ODD
// (imaginary-lane) blend is an immediate-form blend; the original's generic
// blend(mask, a, b) was only ever called with ODD.
struct F32 {
    using T = float; using V = __m256; using M = __m256i;
    static constexpr int LB = 2, LANES = 4;                 // complex lanes
    static V load(const T* p) { return _mm256_loadu_ps(p); }
    static void store(T* p, V v) { _mm256_storeu_ps(p, v); }
    static void mstore(T* p, M m, V v) { _mm256_maskstore_ps(p, m, v); }
    static V zero() { return _mm256_setzero_ps(); }
    static V permute(V a, __m256i idx) { return _mm256_permutevar8x32_ps(a, idx); }
    static V swap_reim(V a) { return _mm256_permute_ps(a, 0xB1); }
    static V fmadd(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
    static V fmaddsub(V a, V b, V c) { return _mm256_fmaddsub_ps(a, b, c); }
    static V blend_odd(V a, V b) { return _mm256_blend_ps(a, b, 0xAA); }  // im lanes from b
    static V one() { return _mm256_set1_ps(1.0f); }
    // permute() index: idx[i] = source T lane of output T lane i (2 * LANES entries)
    static __m256i perm_idx(const int* idx) { return _mm256_loadu_si256((const __m256i*)idx); }
    // store mask from bit i of `bits` for T lane i (2 * LANES bits)
    static M mask_from_bits(unsigned bits) {
        alignas(32) int32_t m[8];
        for (int i = 0; i < 8; ++i) m[i] = (bits >> i) & 1 ? -1 : 0;
        return _mm256_load_si256((const __m256i*)m);
    }
    // broadcast one (re, im) pair p[0..1] to every complex lane: a pure load uop
    static V bcast_pair(const T* p) {
        double d; std::memcpy(&d, p, sizeof d);
        return _mm256_castpd_ps(_mm256_set1_pd(d));
    }
};
struct F64 {
    using T = double; using V = __m256d; using M = __m256i;
    static constexpr int LB = 1, LANES = 2;
    static V load(const T* p) { return _mm256_loadu_pd(p); }
    static void store(T* p, V v) { _mm256_storeu_pd(p, v); }
    static void mstore(T* p, M m, V v) { _mm256_maskstore_pd(p, m, v); }
    static V zero() { return _mm256_setzero_pd(); }
    // AVX2 has no variable cross-lane double permute (only the immediate
    // vpermpd); permute the float view with each double index expanded to
    // its two 32-bit halves (perm_idx below does the expansion).
    static V permute(V a, __m256i idx) {
        return _mm256_castps_pd(_mm256_permutevar8x32_ps(_mm256_castpd_ps(a), idx));
    }
    static V swap_reim(V a) { return _mm256_permute_pd(a, 0x5); }
    static V fmadd(V a, V b, V c) { return _mm256_fmadd_pd(a, b, c); }
    static V fmaddsub(V a, V b, V c) { return _mm256_fmaddsub_pd(a, b, c); }
    static V blend_odd(V a, V b) { return _mm256_blend_pd(a, b, 0xA); }
    static V one() { return _mm256_set1_pd(1.0); }
    static __m256i perm_idx(const int* idx) {
        alignas(32) int32_t e[8];
        for (int i = 0; i < 4; ++i) { e[2 * i] = 2 * idx[i]; e[2 * i + 1] = 2 * idx[i] + 1; }
        return _mm256_load_si256((const __m256i*)e);
    }
    static M mask_from_bits(unsigned bits) {
        alignas(32) int64_t m[4];
        for (int i = 0; i < 4; ++i) m[i] = (bits >> i) & 1 ? -1 : 0;
        return _mm256_load_si256((const __m256i*)m);
    }
    static V bcast_pair(const T* p) { return _mm256_broadcast_pd((const __m128d*)p); }
};

// acc += a * c for interleaved complex lanes, with c given as two real vectors:
//   cr = (re, re, ...)   ci = (-im, +im, -im, +im, ...)   (sign folded in)
// so that  acc + a*c = fmadd(swap(a), ci, fmadd(a, cr, acc))  -- two FMAs.
template <class Tr>
static inline typename Tr::V cmac(typename Tr::V acc, typename Tr::V a,
                                  typename Tr::V cr, typename Tr::V ci) {
    return Tr::fmadd(Tr::swap_reim(a), ci, Tr::fmadd(a, cr, acc));
}

// ------------------------------------------------------------------ plan ---
template <class Tr>
struct Plan {
    using V = typename Tr::V;
    std::vector<long> ins_lowmask;   // (1 << b) - 1 for each inserted high bit, ascending
    long ctrl_or = 0;                // high control bits at value 1
    long nblocks = 0;
    long hoff[16];                   // deposit(h, high_targets), complex units
    __m256i perm[8];                 // lane permutation for low xor pattern p
    typename Tr::M mask;             // store mask from low controls
    bool full_mask;
    std::vector<V> tab;              // [((p*H + h2)*H + h)*2 + {cr, ci}]  (NL > 0)
    std::vector<typename Tr::T> ptab;  // [(h2*H + h)*2 + {re, im}], scalar pairs  (NL == 0)
    int NH = 0, NL = 0;              // number of high / low targets
};

template <class Tr>
static Plan<Tr> make_plan(int n, const std::complex<typename Tr::T>* m,
                          const std::vector<int>& targets,
                          const std::vector<int>& controls,
                          const std::vector<int>& cvals) {
    using T = typename Tr::T; using V = typename Tr::V;
    constexpr int LB = Tr::LB, LANES = Tr::LANES;
    const int k = (int)targets.size(), dim = 1 << k;
    std::vector<int> low, high, pos(k);      // pos[i]: index of targets[i] in low/high
    for (int i = 0; i < k; ++i) {
        auto& l = targets[i] < LB ? low : high;
        pos[i] = (int)l.size(); l.push_back(targets[i]);
    }
    const int NL = (int)low.size(), NH = (int)high.size();
    const int H = 1 << NH, P = 1 << NL;
    Plan<Tr> pl;
    pl.NH = NH; pl.NL = NL;

    std::vector<int> ins(high);
    for (int c : controls) if (c >= LB) ins.push_back(c);
    std::sort(ins.begin(), ins.end());
    for (int b : ins) pl.ins_lowmask.push_back((1L << b) - 1);
    for (size_t i = 0; i < controls.size(); ++i)
        if (controls[i] >= LB && cvals[i]) pl.ctrl_or |= 1L << controls[i];
    pl.nblocks = 1L << (n - LB - (int)ins.size());

    auto deposit = [](int x, const std::vector<int>& bits) {
        long o = 0;
        for (size_t j = 0; j < bits.size(); ++j) o |= (long)((x >> j) & 1) << bits[j];
        return o;
    };
    for (int h = 0; h < H; ++h) pl.hoff[h] = deposit(h, high);

    // lane permutations: out lane j <- in lane (j ^ deposit(p, low)), both parts
    for (int p = 0; p < P; ++p) {
        int idx[2 * LANES];
        for (int j = 0; j < LANES; ++j)
            for (int q = 0; q < 2; ++q) idx[2 * j + q] = 2 * (j ^ (int)deposit(p, low)) + q;
        pl.perm[p] = Tr::perm_idx(idx);
    }
    // store mask from low controls
    unsigned mask = 0;
    for (int j = 0; j < LANES; ++j) {
        bool ok = true;
        for (size_t i = 0; i < controls.size(); ++i)
            if (controls[i] < LB && ((j >> controls[i]) & 1) != cvals[i]) ok = false;
        if (ok) mask |= 3u << (2 * j);
    }
    pl.mask = Tr::mask_from_bits(mask);
    pl.full_mask = mask == (1u << (2 * LANES)) - 1;

    // matrix row/col index from (high pattern, low pattern)
    auto mindex = [&](int h, int l) {
        int r = 0;
        for (int i = 0; i < k; ++i) {
            int bit = targets[i] < LB ? (l >> pos[i]) & 1 : (h >> pos[i]) & 1;
            r |= bit << i;
        }
        return r;
    };
    int lane_low[LANES];                    // low pattern of lane j
    for (int j = 0; j < LANES; ++j) {
        int l = 0;
        for (int q = 0; q < NL; ++q) l |= ((j >> low[q]) & 1) << q;
        lane_low[j] = l;
    }
    pl.tab.resize((size_t)2 * P * H * H);
    for (int p = 0; p < P; ++p)
        for (int h2 = 0; h2 < H; ++h2)
            for (int h = 0; h < H; ++h) {
                alignas(64) T cr[2 * LANES], ci[2 * LANES];
                for (int j = 0; j < LANES; ++j) {
                    std::complex<T> c = m[mindex(h, lane_low[j]) * dim + mindex(h2, lane_low[j] ^ p)];
                    cr[2 * j] = cr[2 * j + 1] = c.real();
                    ci[2 * j] = -c.imag(); ci[2 * j + 1] = c.imag();
                }
                V* e = &pl.tab[(size_t)2 * ((p * H + h2) * H + h)];
                e[0] = Tr::load(cr); e[1] = Tr::load(ci);
            }
    if (NL == 0) {
        pl.ptab.resize((size_t)2 * H * H);
        for (int h2 = 0; h2 < H; ++h2)
            for (int h = 0; h < H; ++h) {
                std::complex<T> c = m[mindex(h, 0) * dim + mindex(h2, 0)];
                pl.ptab[(size_t)2 * (h2 * H + h)] = c.real();
                pl.ptab[(size_t)2 * (h2 * H + h) + 1] = c.imag();
            }
    }
    return pl;
}

// ---------------------------------------------------------------- kernel ---
template <class Tr, int NH, int NL>
static void run_range(typename Tr::T* sv, const Plan<Tr>& pl, long g0, long g1) {
    using V = typename Tr::V;
    constexpr int H = 1 << NH, P = 1 << NL;
    const V* tab = pl.tab.data();
    const long* lm = pl.ins_lowmask.data();
    const int n_ins = (int)pl.ins_lowmask.size();
    for (long g = g0; g < g1; ++g) {
        long base = g << Tr::LB;
        for (int i = 0; i < n_ins; ++i) base = ((base & ~lm[i]) << 1) | (base & lm[i]);
        base |= pl.ctrl_or;
        typename Tr::T* ptr = sv + 2 * base;
        if constexpr (NL == 0) {
            // Coefficients as scalar (re, im) pairs, each broadcast once to
            // every lane (one 64-bit / 128-bit load) and reused by two FMAs:
            //   u[h] += a * (re, im)        = (ar*re, ai*im)
            //   v[h] += swap(a) * (re, im)  = (ai*re, ar*im)
            //   out[h] = (u.re - u.im, v.re + v.im)
            // so the inner loop is 2 register FMAs per broadcast load and no
            // shuffles (swap(a) is formed once per input).  Measured on Ice
            // Lake: one load per FMA (embedded broadcast) caps at ~70% of the
            // FMA peak, one load per two FMAs reaches it.
            // Accumulators for HB outputs at a time (2 * HB zmm); for NH = 4
            // that is two passes over the inputs, and pass-0 outputs are held
            // in registers because outputs alias inputs.
            // BLUESV_HB_MAX (default 8, as in the AVX-512 build) is the
            // number of outputs accumulated per pass.  AVX2 has 16 ymm rather
            // than 32 zmm, so HB = 8 (16 accumulators + a, sw, b) spills for
            // NH = 4; -DBLUESV_HB_MAX=4 is the register-count-matched variant.
            constexpr int HB = H > BLUESV_HB_MAX ? BLUESV_HB_MAX : H, NP = H / HB;
            const typename Tr::T* pt = pl.ptab.data();
            const V one = Tr::one();
            V out[H];
#pragma unroll
            for (int pass = 0; pass < NP; ++pass) {
                // Pass 1 must re-read the inputs from L1 rather than keep all
                // 16 a / swap(a) live across passes (that spills every one).
                if (pass) asm volatile("" ::: "memory");
                V u[HB], v[HB];
#pragma unroll
                for (int j = 0; j < HB; ++j) { u[j] = Tr::zero(); v[j] = Tr::zero(); }
                // Deliberately not fully unrolled: as straight-line code clang
                // reorders this output-major and spills all H inputs.
#pragma clang loop unroll_count(2)
                for (int h2 = 0; h2 < H; ++h2) {
                    const V a = Tr::load(ptr + 2 * pl.hoff[h2]), sw = Tr::swap_reim(a);
                    const typename Tr::T* e = pt + (size_t)2 * (h2 * H + pass * HB);
#pragma unroll
                    for (int j = 0; j < HB; ++j) {
                        const V b = Tr::bcast_pair(e + 2 * j);
                        u[j] = Tr::fmadd(a, b, u[j]);
                        v[j] = Tr::fmadd(sw, b, v[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < HB; ++j) {
                    // (u.re, v.im) -+ swap((v.re, u.im)) = (u.re - u.im, v.im + v.re)
                    const V m = Tr::blend_odd(u[j], v[j]);
                    const V t = Tr::swap_reim(Tr::blend_odd(v[j], u[j]));
                    out[pass * HB + j] = Tr::fmaddsub(m, one, t);
                }
            }
#pragma unroll
            for (int h = 0; h < H; ++h) {
                if (pl.full_mask) Tr::store(ptr + 2 * pl.hoff[h], out[h]);
                else Tr::mstore(ptr + 2 * pl.hoff[h], pl.mask, out[h]);
            }
            continue;
        }
        // Full unrolling matters: without it clang keeps acc[] on the stack
        // (measured 4x slower for NH = 4).
        V acc[H];
#pragma unroll
        for (int h = 0; h < H; ++h) acc[h] = Tr::zero();
#pragma unroll
        for (int p = 0; p < P; ++p)
#pragma unroll
            for (int h2 = 0; h2 < H; ++h2) {
                V a = Tr::load(ptr + 2 * pl.hoff[h2]);
                if (p) a = Tr::permute(a, pl.perm[p]);
                const V* e = tab + (size_t)2 * (p * H + h2) * H;
#pragma unroll
                for (int h = 0; h < H; ++h) acc[h] = cmac<Tr>(acc[h], a, e[2 * h], e[2 * h + 1]);
            }
#pragma unroll
        for (int h = 0; h < H; ++h) {          // outputs alias inputs: store last
            if (pl.full_mask) Tr::store(ptr + 2 * pl.hoff[h], acc[h]);
            else Tr::mstore(ptr + 2 * pl.hoff[h], pl.mask, acc[h]);
        }
    }
}

// ------------------------------------------------------------ thread pool ---
// Minimal persistent pool: workers wait on a generation counter, run
// fn(i) for i in [1, nparts), the caller runs fn(0).  Lazily created, leaked
// on purpose (threads are detached and block forever on the cv), so nothing
// has to be joined or destroyed at interpreter exit.
class Pool {
public:
    void run(int nparts, const std::function<void(int)>& fn) {
        ensure(nparts);
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = &fn; nparts_ = nparts; remaining_ = nparts - 1; ++gen_;
        }
        cv_.notify_all();
        fn(0);
        std::unique_lock<std::mutex> lk(mu_);
        done_.wait(lk, [&] { return remaining_ == 0; });
    }
private:
    void ensure(int nparts) {
        std::lock_guard<std::mutex> lk(mu_);
        while (nworkers_ + 1 < nparts) {
            int i = ++nworkers_;
            std::thread([this, i, seen = gen_]() mutable { worker(i, seen); }).detach();
        }
    }
    void worker(int i, long seen) {
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return gen_ != seen; });
            seen = gen_;
            const std::function<void(int)>* job = job_; bool mine = i < nparts_;
            lk.unlock();
            if (!mine) continue;
            (*job)(i);
            lk.lock();
            if (--remaining_ == 0) done_.notify_one();
        }
    }
    std::mutex mu_; std::condition_variable cv_, done_;
    const std::function<void(int)>* job_ = nullptr;
    int nparts_ = 0, remaining_ = 0, nworkers_ = 0; long gen_ = 0;
};

static Pool& pool() { static Pool* p = new Pool(); return *p; }
static int g_threads = 0;
static int num_threads() {
    if (g_threads == 0) {
        const char* e = std::getenv("BLUESV_CPU_THREADS");
        int v = e ? std::atoi(e) : 0;
        g_threads = v > 0 ? v : std::max(1u, std::thread::hardware_concurrency());
    }
    return g_threads;
}
static void set_num_threads(int n) {
    if (n < 1) throw std::invalid_argument("num_threads must be >= 1");
    g_threads = n;
}

// --------------------------------------------------------------- dispatch ---
static constexpr long SERIAL_BELOW_BLOCKS = 4096;

// Runtime (NH, NL) -> template dispatch; the one switch shared by apply_matrix
// and apply_run.  Runs blocks [g0, g1) of the plan on the calling thread.
template <class Tr>
static void run_dispatch(typename Tr::T* sv, const Plan<Tr>& pl, long g0, long g1) {
#define CASE(nh, nl)                                                             \
    case ((nh) << 3 | (nl)):                                                     \
        if constexpr ((nl) <= Tr::LB) run_range<Tr, nh, nl>(sv, pl, g0, g1);     \
        else throw std::logic_error("unreachable (NL > LB)");                    \
        break;
    switch (pl.NH << 3 | pl.NL) {
        CASE(1, 0) CASE(0, 1)
        CASE(2, 0) CASE(1, 1) CASE(0, 2)
        CASE(3, 0) CASE(2, 1) CASE(1, 2) CASE(0, 3)
        CASE(4, 0) CASE(3, 1) CASE(2, 2) CASE(1, 3)
        default: throw std::logic_error("bad (NH, NL) combination");
    }
#undef CASE
}

// The whole plan on one (chunk of a) state vector, on the calling thread.
template <class Tr>
static void run_full(typename Tr::T* sv, const Plan<Tr>& pl) {
    run_dispatch<Tr>(sv, pl, 0, pl.nblocks);
}

// Static contiguous partition of [0, total) into nparts shares over the pool;
// the calling thread takes share 0.
static void parallel_for(long total, int nparts, const std::function<void(long, long)>& fn) {
    const long share = (total + nparts - 1) / nparts;
    pool().run(nparts, [&](int i) {
        long a = i * share, b = std::min(total, a + share);
        if (a < b) fn(a, b);
    });
}

template <class Tr>
static void launch(typename Tr::T* sv, const Plan<Tr>& pl) {
    const long nb = pl.nblocks;
    const int nparts = (int)std::min<long>(num_threads(), nb);
    if (nb < SERIAL_BELOW_BLOCKS || nparts <= 1) { run_full<Tr>(sv, pl); return; }
    parallel_for(nb, nparts, [&](long g0, long g1) { run_dispatch<Tr>(sv, pl, g0, g1); });
}

// ------------------------------------------------------------- validation ---
template <class Tr>
using Arr = py::array_t<std::complex<typename Tr::T>, py::array::c_style>;

template <class Tr>
static void check_sv(const Arr<Tr>& sv_arr, int n) {
    if (n < 3 || n > 62) throw std::invalid_argument("n_index_bits must be in [3, 62]");
    if (sv_arr.ndim() != 1 || sv_arr.shape(0) != (1L << n))
        throw std::invalid_argument("sv must be 1-D with 2**n_index_bits entries");
}

// Validate one (matrix, targets, controls, control_values) record against an
// n-bit index space (n = n_index_bits for apply_matrix, block_bits for
// apply_run) and build its plan.
template <class Tr>
static Plan<Tr> checked_plan(int n, const Arr<Tr>& m_arr, const std::vector<int>& targets,
                             const std::vector<int>& controls, const std::vector<int>& cvals) {
    const int k = (int)targets.size(), dim = 1 << k;
    if (k < 1 || k > 4) throw std::invalid_argument("1 <= len(targets) <= 4 required");
    if (m_arr.ndim() != 2 || m_arr.shape(0) != dim || m_arr.shape(1) != dim)
        throw std::invalid_argument("matrix must be (2**k, 2**k)");
    if (controls.size() != cvals.size()) throw std::invalid_argument("controls / control_values length mismatch");
    const std::string range = "[0, " + std::to_string(n) + ")";
    long seen = 0;
    for (int t : targets) {
        if (t < 0 || t >= n || (seen >> t) & 1) throw std::invalid_argument("targets must be distinct and in " + range);
        seen |= 1L << t;
    }
    for (size_t i = 0; i < controls.size(); ++i) {
        int c = controls[i];
        if (c < 0 || c >= n || (seen >> c) & 1)
            throw std::invalid_argument("controls must be distinct, disjoint from targets, in " + range);
        if (cvals[i] != 0 && cvals[i] != 1) throw std::invalid_argument("control_values must be 0 or 1");
        seen |= 1L << c;
    }
    return make_plan<Tr>(n, m_arr.data(), targets, controls, cvals);
}

// --------------------------------------------------------------- bindings ---
template <class Tr>
static void apply_matrix(Arr<Tr> sv_arr, int n, Arr<Tr> m_arr, std::vector<int> targets,
                         std::vector<int> controls, std::vector<int> cvals) {
    check_sv<Tr>(sv_arr, n);
    Plan<Tr> pl = checked_plan<Tr>(n, m_arr, targets, controls, cvals);
    auto* sv = reinterpret_cast<typename Tr::T*>(sv_arr.mutable_data());
    py::gil_scoped_release nogil;
    launch<Tr>(sv, pl);
}

// apply_run(sv, n, block_bits, records): the sv is 2**(n - block_bits)
// contiguous chunks of 2**block_bits amplitudes; every record's bits are
// < block_bits, so applying the list to each chunk independently equals
// applying the records sequentially to the whole sv -- but each chunk is read
// from DRAM once per run instead of once per record.  Chunks are distributed
// over the pool; the only allocations are the per-record plans.
template <class Tr>
static void apply_run(Arr<Tr> sv_arr, int n, int block_bits, py::sequence records) {
    check_sv<Tr>(sv_arr, n);
    if (block_bits < Tr::LB || block_bits > n)
        throw std::invalid_argument("block_bits must be in [" + std::to_string(Tr::LB) + ", n_index_bits]");
    std::vector<Plan<Tr>> plans;
    plans.reserve(py::len(records));
    for (py::handle item : records) {
        if (!py::isinstance<py::sequence>(item))
            throw py::type_error("record must be a (matrix, targets, controls, control_values) tuple");
        py::sequence rec = py::reinterpret_borrow<py::sequence>(item);
        if (py::len(rec) != 4)
            throw std::invalid_argument("record must be (matrix, targets, controls, control_values)");
        py::object m = rec[0];
        if (!py::isinstance<Arr<Tr>>(m))
            throw py::type_error("record matrix must be a C-contiguous array with the sv's dtype");
        plans.push_back(checked_plan<Tr>(block_bits, m.cast<Arr<Tr>>(), rec[1].cast<std::vector<int>>(),
                                         rec[2].cast<std::vector<int>>(), rec[3].cast<std::vector<int>>()));
    }
    auto* sv = reinterpret_cast<typename Tr::T*>(sv_arr.mutable_data());
    py::gil_scoped_release nogil;
    if (plans.empty()) return;
    const long nchunks = 1L << (n - block_bits);
    const long stride = 2L << block_bits;                       // T elements per chunk
    auto chunks = [&](long c0, long c1) {
        for (long c = c0; c < c1; ++c)
            for (const Plan<Tr>& pl : plans) run_full<Tr>(sv + c * stride, pl);
    };
    const long work = (long)plans.size() << (n - Tr::LB);       // total vector blocks
    const int nparts = (int)std::min<long>(num_threads(), nchunks);
    if (work < SERIAL_BELOW_BLOCKS || nparts <= 1) { chunks(0, nchunks); return; }
    parallel_for(nchunks, nparts, chunks);
}

// Runtime checks via cpuid (zig's compiler-rt has no PIC __cpu_model, so
// __builtin_cpu_supports does not link).  has_avx512 is kept unchanged (it
// reports the CPU, not this build); has_avx2 is what this module needs:
// leaf 1 FMA/AVX/OSXSAVE, leaf 7 AVX2, OS xmm+ymm state.
static bool has_avx2() {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
    const unsigned need1 = (1u << 12) | (1u << 27) | (1u << 28);            // FMA OSXSAVE AVX
    if ((c & need1) != need1) return false;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(b & (1u << 5))) return false;  // AVX2
    unsigned long long xcr0 = _xgetbv(0);
    return (xcr0 & 0x6) == 0x6;                                             // SSE/AVX state
}
static bool has_avx512() {
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return false;
    const unsigned need = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);  // F DQ BW VL
    if ((b & need) != need) return false;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 27))) return false;  // OSXSAVE
    unsigned long long xcr0 = _xgetbv(0);
    return (xcr0 & 0xE6) == 0xE6;                                            // SSE/AVX/opmask/zmm
}

PYBIND11_MODULE(_native_avx2, mod) {
    mod.doc() = "bluesv AVX2+FMA CPU kernels (k <= 4 apply_matrix / apply_run, in place)";
    auto a = py::arg("sv").noconvert(), m = py::arg("matrix").noconvert();
    mod.def("apply_matrix", &apply_matrix<F32>, a, py::arg("n_index_bits"), m,
            py::arg("targets"), py::arg("controls"), py::arg("control_values"));
    mod.def("apply_matrix", &apply_matrix<F64>, a, py::arg("n_index_bits"), m,
            py::arg("targets"), py::arg("controls"), py::arg("control_values"));
    auto rec = py::arg("records");
    mod.def("apply_run", &apply_run<F32>, a, py::arg("n_index_bits"), py::arg("block_bits"), rec);
    mod.def("apply_run", &apply_run<F64>, a, py::arg("n_index_bits"), py::arg("block_bits"), rec);
    mod.def("num_threads", &num_threads);
    mod.def("set_num_threads", &set_num_threads, py::arg("n"));
    mod.def("has_avx512", &has_avx512);
    mod.def("has_avx2", &has_avx2);
    mod.attr("LOW_BITS_C64") = F32::LB;
    mod.attr("LOW_BITS_C128") = F64::LB;
}
