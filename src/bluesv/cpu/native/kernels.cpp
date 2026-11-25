// bluesv.cpu._native -- apply_matrix for k = 1..4 targets on an interleaved
// complex64 / complex128 state vector (milestone N1 of
// PLAN_cpu_native_kernels.md), plus apply_run (milestone N2: a list of
// records whose bits all lie below block_bits, applied chunk by chunk so
// each 2**block_bits chunk stays cache resident across the whole list).
//
// This file is ISA-parametric and is compiled twice (ADR 0005 Decision s.2):
// kernels_avx512.cpp and kernels_avx2.cpp each define BLUESV_ISA_AVX512,
// BLUESV_ISA_NS (the namespace the instance lives in) and optionally
// BLUESV_HB_MAX, then #include this file.  Only the trait structs F32 / F64
// below depend on the vector width; everything from the plan down is one
// source.
//
// This TU is deliberately pybind11-free and almost std-free.  It sees only
// raw pointers, fixed-size arrays and the plain structs of kernels.hpp, and
// exports one KernelInstance table; module.cpp (compiled for baseline
// x86-64) owns argument checking, numpy access, the GIL and the dispatch.
// The reason is COMDAT folding: any header-inline or template function that
// this TU and module.cpp both instantiate is a single weak symbol in the
// module, and the linker keeps whichever copy comes first -- with this TU's
// ISA flags baked in.  That is exactly what put AVX-512 code into pybind11's
// numpy glue in the 0.0.2 wheel (SIGILL on Zen 3; ADR 0005 changelog), so
// the rule here is: no std container, no std algorithm, no pybind11, and
// every function in namespace BLUESV_ISA_NS so its name says which ISA it
// was built for (src/bluesv/tools/check_isa_leak.py relies on that).
//
// One generic scheme:
//
//   * vectorize over the LB lowest sv index bits (AVX-512: LB = 3 for
//     complex64, 8 complex per zmm; LB = 2 for complex128, 4 complex per zmm.
//     AVX2: LB = 2 / 1, 4 / 2 complex per ymm, so the in-register "low"
//     targets are qubits 0-1 / qubit 0 instead of 0-2 / 0-1);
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
#if !defined(BLUESV_ISA_AVX512) || !defined(BLUESV_ISA_NS)
#error "kernels.cpp is compiled through kernels_avx512.cpp / kernels_avx2.cpp, which define BLUESV_ISA_AVX512 and BLUESV_ISA_NS"
#endif
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include "common.hpp"
#include "kernels.hpp"

// Outputs accumulated per pass in the NL == 0 kernel (see run_range): 8 for
// AVX-512 (32 zmm), 4 for AVX2 (16 ymm; 8 spills for NH = 4, ADR 0005).
#ifndef BLUESV_HB_MAX
#define BLUESV_HB_MAX 8
#endif

namespace BLUESV_ISA_NS {

using bluesv_cpu::KernelInstance;
using bluesv_cpu::KernelRecord;
using bluesv_cpu::num_threads;
using bluesv_cpu::parallel_for;
using bluesv_cpu::SERIAL_BELOW_BLOCKS;

// ---------------------------------------------------------------- traits ---
// Per width: T scalar, V vector, M store-mask type, PI permutation-index
// vector; LB in-register index bits, LANES = 1 << LB complex lanes.
//   perm_idx(idx)        idx[i] = source T lane of output T lane i (2 * LANES ints)
//   mask_from_bits(b)    store mask enabling T lane i where bit i of b is set
//   blend_odd(a, b)      real lanes from a, imaginary lanes from b
#if BLUESV_ISA_AVX512
struct F32 {
    using T = float; using V = __m512; using M = __mmask16; using PI = __m512i;
    static constexpr int LB = 3, LANES = 8;                 // complex lanes
    static V load(const T* p) { return _mm512_loadu_ps(p); }
    static void store(T* p, V v) { _mm512_storeu_ps(p, v); }
    static void mstore(T* p, M m, V v) { _mm512_mask_storeu_ps(p, m, v); }
    static V zero() { return _mm512_setzero_ps(); }
    static V permute(V a, PI idx) { return _mm512_permutexvar_ps(idx, a); }
    static V swap_reim(V a) { return _mm512_permute_ps(a, 0xB1); }
    static V fmadd(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
    static V fmaddsub(V a, V b, V c) { return _mm512_fmaddsub_ps(a, b, c); }
    static V blend_odd(V a, V b) { return _mm512_mask_blend_ps(0xAAAA, a, b); }  // im lanes from b
    static V one() { return _mm512_set1_ps(1.0f); }
    static PI perm_idx(const int* idx) { return _mm512_loadu_si512(idx); }
    static M mask_from_bits(unsigned bits) { return (M)bits; }
    // broadcast one (re, im) pair p[0..1] to every complex lane: a pure load uop
    static V bcast_pair(const T* p) {
        double d; std::memcpy(&d, p, sizeof d);
        return _mm512_castpd_ps(_mm512_set1_pd(d));
    }
};
struct F64 {
    using T = double; using V = __m512d; using M = __mmask8; using PI = __m512i;
    static constexpr int LB = 2, LANES = 4;
    static V load(const T* p) { return _mm512_loadu_pd(p); }
    static void store(T* p, V v) { _mm512_storeu_pd(p, v); }
    static void mstore(T* p, M m, V v) { _mm512_mask_storeu_pd(p, m, v); }
    static V zero() { return _mm512_setzero_pd(); }
    static V permute(V a, PI idx) { return _mm512_permutexvar_pd(idx, a); }
    static V swap_reim(V a) { return _mm512_permute_pd(a, 0x55); }
    static V fmadd(V a, V b, V c) { return _mm512_fmadd_pd(a, b, c); }
    static V fmaddsub(V a, V b, V c) { return _mm512_fmaddsub_pd(a, b, c); }
    static V blend_odd(V a, V b) { return _mm512_mask_blend_pd(0xAA, a, b); }
    static V one() { return _mm512_set1_pd(1.0); }
    static PI perm_idx(const int* idx) {                    // 64-bit lane indices
        alignas(64) int64_t e[8];
        for (int i = 0; i < 8; ++i) e[i] = idx[i];
        return _mm512_load_si512(e);
    }
    static M mask_from_bits(unsigned bits) { return (M)bits; }
    static V bcast_pair(const T* p) { return _mm512_broadcast_f64x2(_mm_loadu_pd(p)); }
};
#else
// AVX2+FMA (from benchmarks/spike_cpu_avx2/kernels_avx2.diff).  M is an
// __m256i whose lanes have the sign bit set where the store is enabled (what
// _mm256_maskstore_p{s,d} takes).  AVX-512 -> AVX2 mapping:
//   __m512/__m512d               -> __m256/__m256d
//   _mm512_mask_storeu_p{s,d}    -> _mm256_maskstore_p{s,d} (int-vector mask)
//   _mm512_permutexvar_ps        -> _mm256_permutevar8x32_ps
//   _mm512_permutexvar_pd        -> _mm256_permutevar8x32_ps on the float view
//                                   (AVX2 has no variable cross-lane pd permute)
//   _mm512_mask_blend (ODD mask) -> _mm256_blend_p{s,d} with an immediate
//   _mm512_broadcast_f64x2       -> _mm256_broadcast_pd
//   _mm512_set1_pd (as ps)       -> _mm256_set1_pd (as ps)
//   _mm512_loadu_si512           -> _mm256_loadu_si256
struct F32 {
    using T = float; using V = __m256; using M = __m256i; using PI = __m256i;
    static constexpr int LB = 2, LANES = 4;                 // complex lanes
    static V load(const T* p) { return _mm256_loadu_ps(p); }
    static void store(T* p, V v) { _mm256_storeu_ps(p, v); }
    static void mstore(T* p, M m, V v) { _mm256_maskstore_ps(p, m, v); }
    static V zero() { return _mm256_setzero_ps(); }
    static V permute(V a, PI idx) { return _mm256_permutevar8x32_ps(a, idx); }
    static V swap_reim(V a) { return _mm256_permute_ps(a, 0xB1); }
    static V fmadd(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
    static V fmaddsub(V a, V b, V c) { return _mm256_fmaddsub_ps(a, b, c); }
    static V blend_odd(V a, V b) { return _mm256_blend_ps(a, b, 0xAA); }  // im lanes from b
    static V one() { return _mm256_set1_ps(1.0f); }
    static PI perm_idx(const int* idx) { return _mm256_loadu_si256((const __m256i*)idx); }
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
    using T = double; using V = __m256d; using M = __m256i; using PI = __m256i;
    static constexpr int LB = 1, LANES = 2;
    static V load(const T* p) { return _mm256_loadu_pd(p); }
    static void store(T* p, V v) { _mm256_storeu_pd(p, v); }
    static void mstore(T* p, M m, V v) { _mm256_maskstore_pd(p, m, v); }
    static V zero() { return _mm256_setzero_pd(); }
    // AVX2 has no variable cross-lane double permute (only the immediate
    // vpermpd); permute the float view with each double index expanded to
    // its two 32-bit halves (perm_idx below does the expansion).
    static V permute(V a, PI idx) {
        return _mm256_castps_pd(_mm256_permutevar8x32_ps(_mm256_castpd_ps(a), idx));
    }
    static V swap_reim(V a) { return _mm256_permute_pd(a, 0x5); }
    static V fmadd(V a, V b, V c) { return _mm256_fmadd_pd(a, b, c); }
    static V fmaddsub(V a, V b, V c) { return _mm256_fmaddsub_pd(a, b, c); }
    static V blend_odd(V a, V b) { return _mm256_blend_pd(a, b, 0xA); }
    static V one() { return _mm256_set1_pd(1.0); }
    static PI perm_idx(const int* idx) {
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
#endif

// acc += a * c for interleaved complex lanes, with c given as two real vectors:
//   cr = (re, re, ...)   ci = (-im, +im, -im, +im, ...)   (sign folded in)
// so that  acc + a*c = fmadd(swap(a), ci, fmadd(a, cr, acc))  -- two FMAs.
template <class Tr>
static inline typename Tr::V cmac(typename Tr::V acc, typename Tr::V a,
                                  typename Tr::V cr, typename Tr::V ci) {
    return Tr::fmadd(Tr::swap_reim(a), ci, Tr::fmadd(a, cr, acc));
}

// ------------------------------------------------------------------ plan ---
// Fixed-size on purpose (no std::vector, see the header comment): k <= 4
// bounds H, P and the tables, n <= 62 bounds the inserted bits.
template <class Tr>
struct Plan {
    using V = typename Tr::V;
    static constexpr int MAX_INS = 64;          // high targets + high controls, < n <= 62
    static constexpr int MAX_TAB = 2 * 16 * 16; // 2 * P * H * H with P * H = 2**k <= 16, H <= 16
    long ins_lowmask[MAX_INS];       // (1 << b) - 1 for each inserted high bit, ascending
    int n_ins = 0;
    long ctrl_or = 0;                // high control bits at value 1
    long nblocks = 0;
    long hoff[16];                   // deposit(h, high_targets), complex units
    typename Tr::PI perm[8];         // lane permutation for low xor pattern p
    typename Tr::M mask;             // store mask from low controls
    bool full_mask = true;
    int NH = 0, NL = 0;              // number of high / low targets
    V tab[MAX_TAB];                  // [((p*H + h2)*H + h)*2 + {cr, ci}]  (NL > 0)
    typename Tr::T ptab[MAX_TAB];    // [(h2*H + h)*2 + {re, im}], scalar pairs  (NL == 0)
    // Tiled records (see "tiles" below; nF > 0): the fields above then
    // describe the record on the scratch tile, and these the walk over the sv.
    int nF = 0;                      // far targets, scratch bits TILE_BITS ..
    long far_off[16];                // deposit(f, far targets), complex units
    long out_lowmask[MAX_INS];       // far targets + far controls, ascending
    int n_out = 0;
    long out_ctrl_or = 0;            // far controls at value 1
    long ntiles = 0;
};

// ----------------------------------------------------------------- tiles ---
// A record whose high targets have large strides reads 2**NH streams that
// can alias in L1: on Zen, 16 streams >= 4 KiB apart share one 8-way set and
// the NH = 4 kernel's re-reads miss, and two streams 2**28 B apart share a
// linear-address utag and evict each other.
// The fix: split the targets at TILE_BITS (a 512 B segment).  Targets below
// it ("near") stay in place; the nF targets above it ("far") are gathered:
// the 2**nF segments of one tile are copied into a contiguous L1 scratch
// where the far targets become bits TILE_BITS .. TILE_BITS + nF - 1, the
// record runs there as an ordinary plan, and the segments are copied back.
// Far controls pick which tiles are visited; near controls stay in the plan.
template <class Tr>
constexpr int tile_bits() {                  // log2 of a 512 B segment, in complex elements
    return sizeof(typename Tr::T) == 4 ? 6 : 5;
}

// Whether to tile this record over an n-bit space (tile_mode(): 0 never,
// 1 when the pattern aliases on this CPU, 2 whenever a target is far).
// Mode 1 tiles on AMD Zen 1..4 only, with one rule per kernel instance
// (strides in bytes):
//   AVX2: four far targets with a stride >= 4 KiB (16 streams on one L1
//     set), or any stride >= 2**28 B (utag pairs).
//   AVX-512 (HB_MAX = 8 reads each input once): >= 3/4 of the targets at
//     >= 2**28 B, or k = 4 with all strides in [128 KiB, 1 MiB] (one L2
//     set).  Evidence: one SKU (EPYC 9V84), 4-31% on circuits at T = 1-4.
// Intel (tiling costs 18-25%) and Zen 5+ (unmeasured) never tile.
template <class Tr>
static bool want_tiles(int n, const KernelRecord& r) {
    const int mode = bluesv_cpu::tile_mode();
    constexpr int TB = tile_bits<Tr>();
    constexpr int ESZ = 2 * sizeof(typename Tr::T);
    if (mode == 0 || n < TB + 1) return false;
    if (mode == 1 && !bluesv_cpu::is_amd_zen1_4()) return false;
    int far = 0, set4k = 0, utag28 = 0, l2page = 0;
    for (int i = 0; i < r.k; ++i) {
        const int t = r.targets[i];
        if (t < TB) continue;
        ++far;
        const long stride = (long)ESZ << t;
        if (stride >= 4096) ++set4k;
        if (stride >= (1L << 28)) ++utag28;
        if (stride >= (1L << 17) && stride <= (1L << 20)) ++l2page;
    }
    if (far == 0) return false;
    if (mode == 2) return true;
    if (BLUESV_ISA_AVX512)
        return (utag28 > 0 && 4 * utag28 >= 3 * r.k) || (r.k == 4 && l2page == 4);
    return set4k >= 4 || utag28 > 0;
}

// Build the plan of one record against an n-bit index space (n =
// n_index_bits for apply_matrix, block_bits for apply_run).  The record is
// already validated by module.cpp: 1 <= k <= 4, bits distinct and < n,
// controls disjoint from targets, values in {0, 1}.
template <class Tr>
static void make_plan(Plan<Tr>& pl, int n, const KernelRecord& r) {
    using T = typename Tr::T; using V = typename Tr::V;
    constexpr int LB = Tr::LB, LANES = Tr::LANES;
    const T* m = static_cast<const T*>(r.matrix);   // dim x dim, row-major, (re, im) pairs
    const int k = r.k, dim = 1 << k;
    int low[4], high[4], pos[4];                    // pos[i]: index of targets[i] in low/high
    int NL = 0, NH = 0;
    for (int i = 0; i < k; ++i) {
        if (r.targets[i] < LB) { pos[i] = NL; low[NL++] = r.targets[i]; }
        else { pos[i] = NH; high[NH++] = r.targets[i]; }
    }
    const int H = 1 << NH, P = 1 << NL;
    pl.NH = NH; pl.NL = NL;

    // inserted bits: the high targets and the high controls, ascending
    int ins[Plan<Tr>::MAX_INS], n_ins = 0;
    for (int i = 0; i < NH; ++i) ins[n_ins++] = high[i];
    for (int i = 0; i < r.nc; ++i) if (r.controls[i] >= LB) ins[n_ins++] = r.controls[i];
    for (int i = 1; i < n_ins; ++i) {               // insertion sort: n_ins <= 62
        const int b = ins[i]; int j = i;
        while (j > 0 && ins[j - 1] > b) { ins[j] = ins[j - 1]; --j; }
        ins[j] = b;
    }
    pl.n_ins = n_ins;
    for (int i = 0; i < n_ins; ++i) pl.ins_lowmask[i] = (1L << ins[i]) - 1;
    pl.ctrl_or = 0;
    for (int i = 0; i < r.nc; ++i)
        if (r.controls[i] >= LB && r.cvals[i]) pl.ctrl_or |= 1L << r.controls[i];
    pl.nblocks = 1L << (n - LB - n_ins);

    auto deposit = [](int x, const int* bits, int nbits) {
        long o = 0;
        for (int j = 0; j < nbits; ++j) o |= (long)((x >> j) & 1) << bits[j];
        return o;
    };
    for (int h = 0; h < H; ++h) pl.hoff[h] = deposit(h, high, NH);

    // lane permutations: out lane j <- in lane (j ^ deposit(p, low)), both parts
    for (int p = 0; p < P; ++p) {
        int idx[2 * LANES];
        const int x = (int)deposit(p, low, NL);
        for (int j = 0; j < LANES; ++j)
            for (int q = 0; q < 2; ++q) idx[2 * j + q] = 2 * (j ^ x) + q;
        pl.perm[p] = Tr::perm_idx(idx);
    }
    // store mask from low controls
    unsigned mask = 0;
    for (int j = 0; j < LANES; ++j) {
        bool ok = true;
        for (int i = 0; i < r.nc; ++i)
            if (r.controls[i] < LB && ((j >> r.controls[i]) & 1) != r.cvals[i]) ok = false;
        if (ok) mask |= 3u << (2 * j);
    }
    pl.mask = Tr::mask_from_bits(mask);
    pl.full_mask = mask == (1u << (2 * LANES)) - 1;

    // matrix row/col index from (high pattern, low pattern)
    auto mindex = [&](int h, int l) {
        int row = 0;
        for (int i = 0; i < k; ++i) {
            const int bit = r.targets[i] < LB ? (l >> pos[i]) & 1 : (h >> pos[i]) & 1;
            row |= bit << i;
        }
        return row;
    };
    int lane_low[LANES];                    // low pattern of lane j
    for (int j = 0; j < LANES; ++j) {
        int l = 0;
        for (int q = 0; q < NL; ++q) l |= ((j >> low[q]) & 1) << q;
        lane_low[j] = l;
    }
    for (int p = 0; p < P; ++p)
        for (int h2 = 0; h2 < H; ++h2)
            for (int h = 0; h < H; ++h) {
                alignas(64) T cr[2 * LANES], ci[2 * LANES];
                for (int j = 0; j < LANES; ++j) {
                    const T* c = m + 2 * (mindex(h, lane_low[j]) * dim + mindex(h2, lane_low[j] ^ p));
                    cr[2 * j] = cr[2 * j + 1] = c[0];
                    ci[2 * j] = -c[1]; ci[2 * j + 1] = c[1];
                }
                V* e = &pl.tab[2 * ((p * H + h2) * H + h)];
                e[0] = Tr::load(cr); e[1] = Tr::load(ci);
            }
    if (NL == 0) {
        for (int h2 = 0; h2 < H; ++h2)
            for (int h = 0; h < H; ++h) {
                const T* c = m + 2 * (mindex(h, 0) * dim + mindex(h2, 0));
                pl.ptab[2 * (h2 * H + h)] = c[0];
                pl.ptab[2 * (h2 * H + h) + 1] = c[1];
            }
    }
}

// The plan of one record, tiled if want_tiles says so.
template <class Tr>
static void make_record_plan(Plan<Tr>& pl, int n, const KernelRecord& r) {
    if (!want_tiles<Tr>(n, r)) { make_plan<Tr>(pl, n, r); return; }
    constexpr int TB = tile_bits<Tr>();
    int far[4], nF = 0;
    for (int i = 0; i < r.k; ++i) if (r.targets[i] >= TB) far[nF++] = r.targets[i];
    // the record on the scratch: far target far[j] -> bit TB + j; near
    // controls kept, far controls dropped (they select tiles instead)
    int tg[4], ctl[64], cv[64], nc = 0;
    for (int i = 0; i < r.k; ++i) {
        tg[i] = r.targets[i];
        for (int j = 0; j < nF; ++j) if (far[j] == r.targets[i]) tg[i] = TB + j;
    }
    for (int i = 0; i < r.nc; ++i)
        if (r.controls[i] < TB) { ctl[nc] = r.controls[i]; cv[nc++] = r.cvals[i]; }
    KernelRecord local{r.matrix, r.k, nc, tg, ctl, cv};
    make_plan<Tr>(pl, TB + nF, local);
    pl.nF = nF;
    for (int f = 0; f < (1 << nF); ++f) {
        long o = 0;
        for (int j = 0; j < nF; ++j) o |= (long)((f >> j) & 1) << far[j];
        pl.far_off[f] = o;
    }
    int out[Plan<Tr>::MAX_INS], n_out = 0;
    for (int j = 0; j < nF; ++j) out[n_out++] = far[j];
    pl.out_ctrl_or = 0;
    for (int i = 0; i < r.nc; ++i)
        if (r.controls[i] >= TB) {
            out[n_out++] = r.controls[i];
            if (r.cvals[i]) pl.out_ctrl_or |= 1L << r.controls[i];
        }
    for (int i = 1; i < n_out; ++i) {
        const int b = out[i]; int j = i;
        while (j > 0 && out[j - 1] > b) { out[j] = out[j - 1]; --j; }
        out[j] = b;
    }
    pl.n_out = n_out;
    for (int i = 0; i < n_out; ++i) pl.out_lowmask[i] = (1L << out[i]) - 1;
    pl.ntiles = 1L << (n - TB - n_out);
}

// ---------------------------------------------------------------- kernel ---
template <class Tr, int NH, int NL>
static void run_range(typename Tr::T* sv, const Plan<Tr>& pl, long g0, long g1) {
    using V = typename Tr::V;
    constexpr int H = 1 << NH, P = 1 << NL;
    const V* tab = pl.tab;
    const long* lm = pl.ins_lowmask;
    const int n_ins = pl.n_ins;
    // Block bases: the first built bit by bit, each next one by adding 1 with
    // the carry run through the inserted and lane bits.
    long ins_bits = 0;
    for (int i = 0; i < n_ins; ++i) ins_bits |= lm[i] + 1;
    const long carry = ins_bits | ((1L << Tr::LB) - 1);
    long next = g0 << Tr::LB;
    for (int i = 0; i < n_ins; ++i) next = ((next & ~lm[i]) << 1) | (next & lm[i]);
    for (long g = g0; g < g1; ++g) {
        const long base = next | pl.ctrl_or;
        next = ((next | carry) + 1) & ~ins_bits;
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
            // Accumulators for HB outputs at a time (2 * HB vector registers);
            // for NH = 4 that is H / HB passes over the inputs, and earlier
            // passes' outputs are held in registers because outputs alias
            // inputs.  BLUESV_HB_MAX is 8 for AVX-512 (32 zmm) and 4 for AVX2
            // (16 ymm: HB = 8 spills there, ADR 0005).
            constexpr int HB = H > BLUESV_HB_MAX ? BLUESV_HB_MAX : H, NP = H / HB;
            const typename Tr::T* pt = pl.ptab;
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
                    const typename Tr::T* e = pt + 2 * (h2 * H + pass * HB);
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
                const V* e = tab + 2 * (p * H + h2) * H;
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

// --------------------------------------------------------------- dispatch ---
// (The thread pool, parallel_for, num_threads and SERIAL_BELOW_BLOCKS are
// shared by both instances and live in common.cpp.)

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

// Tiles [t0, t1) of a tiled plan: gather, run the plan on the scratch,
// scatter back.  The scratch (2**(TILE_BITS + 4) complex, 8 KiB) is on the
// calling thread's stack.
template <class Tr>
static void run_tiles(typename Tr::T* sv, const Plan<Tr>& pl, long t0, long t1) {
    using T = typename Tr::T;
    constexpr int TB = tile_bits<Tr>();
    constexpr long SEG = 2L << TB;                        // T elements per segment
    alignas(64) T scratch[SEG * 16];
    const int F = 1 << pl.nF;
    for (long t = t0; t < t1; ++t) {
        long base = t << TB;
        for (int i = 0; i < pl.n_out; ++i)
            base = ((base & ~pl.out_lowmask[i]) << 1) | (base & pl.out_lowmask[i]);
        base |= pl.out_ctrl_or;
        for (int f = 0; f < F; ++f)
            std::memcpy(scratch + f * SEG, sv + 2 * (base + pl.far_off[f]), SEG * sizeof(T));
        run_dispatch<Tr>(scratch, pl, 0, pl.nblocks);
        for (int f = 0; f < F; ++f)
            std::memcpy(sv + 2 * (base + pl.far_off[f]), scratch + f * SEG, SEG * sizeof(T));
    }
}

// Units [u0, u1) of a plan -- its tiles if tiled, else its blocks -- on the
// calling thread.
template <class Tr>
static void run_part(typename Tr::T* sv, const Plan<Tr>& pl, long u0, long u1) {
    if (pl.nF) run_tiles<Tr>(sv, pl, u0, u1);
    else run_dispatch<Tr>(sv, pl, u0, u1);
}

template <class Tr>
static long plan_units(const Plan<Tr>& pl) { return pl.nF ? pl.ntiles : pl.nblocks; }

static inline long min_long(long a, long b) { return a < b ? a : b; }

// parallel_for takes a plain function pointer plus a context (no
// std::function here, see the header comment); these are the contexts.
template <class Tr>
struct LaunchCtx { typename Tr::T* sv; const Plan<Tr>* pl; };

template <class Tr>
static void launch(typename Tr::T* sv, const Plan<Tr>& pl) {
    const long nu = plan_units(pl), nb = pl.nF ? nu * pl.nblocks : nu;
    const int nparts = (int)min_long(num_threads(), nu);
    if (nb < SERIAL_BELOW_BLOCKS || nparts <= 1) { run_part<Tr>(sv, pl, 0, nu); return; }
    LaunchCtx<Tr> ctx{sv, &pl};
    parallel_for(nu, nparts, [](void* c, long u0, long u1) {
        auto* x = static_cast<LaunchCtx<Tr>*>(c);
        run_part<Tr>(x->sv, *x->pl, u0, u1);
    }, &ctx);
}

// ----------------------------------------------------------- entry points ---
// apply_matrix(sv, n, rec): one record over the whole 2**n sv.
template <class Tr>
static void apply_matrix(typename Tr::T* sv, int n, const KernelRecord& rec) {
    Plan<Tr> pl;                       // ~35 KB (AVX-512 c64), on the caller's stack
    make_record_plan<Tr>(pl, n, rec);
    launch<Tr>(sv, pl);
}

// apply_run(sv, n, block_bits, recs, nrec): the sv is 2**(n - block_bits)
// contiguous chunks of 2**block_bits amplitudes; every record's bits are
// < block_bits, so applying the list to each chunk independently equals
// applying the records sequentially to the whole sv -- but each chunk is read
// from DRAM once per run instead of once per record.  Chunks are distributed
// over the pool; the only allocation is the array of per-record plans.
template <class Tr>
struct RunCtx {
    typename Tr::T* sv; const Plan<Tr>* plans; int nrec; long stride;
    void chunks(long c0, long c1) const {
        for (long c = c0; c < c1; ++c)
            for (int i = 0; i < nrec; ++i) run_part<Tr>(sv + c * stride, plans[i], 0, plan_units(plans[i]));
    }
};

template <class Tr>
struct PlanArray {                     // delete[] on every exit path
    Plan<Tr>* p;
    explicit PlanArray(int n) : p(new Plan<Tr>[n]) {}
    ~PlanArray() { delete[] p; }
    PlanArray(const PlanArray&) = delete;
    PlanArray& operator=(const PlanArray&) = delete;
};

template <class Tr>
static void apply_run(typename Tr::T* sv, int n, int block_bits, const KernelRecord* recs, int nrec) {
    if (nrec <= 0) return;
    PlanArray<Tr> plans(nrec);
    for (int i = 0; i < nrec; ++i) make_record_plan<Tr>(plans.p[i], block_bits, recs[i]);
    const long nchunks = 1L << (n - block_bits);
    const long stride = 2L << block_bits;                       // T elements per chunk
    RunCtx<Tr> ctx{sv, plans.p, nrec, stride};
    const long work = (long)nrec << (n - Tr::LB);               // total vector blocks
    const int nparts = (int)min_long(num_threads(), nchunks);
    if (work < SERIAL_BELOW_BLOCKS || nparts <= 1) { ctx.chunks(0, nchunks); return; }
    parallel_for(nchunks, nparts, [](void* c, long c0, long c1) {
        static_cast<const RunCtx<Tr>*>(c)->chunks(c0, c1);
    }, &ctx);
}

// The table module.cpp binds (kernels.hpp).
const KernelInstance& instance() {
    static const KernelInstance table = {
        BLUESV_ISA_AVX512 ? "avx512" : "avx2",
        F32::LB, F64::LB, (int)BLUESV_HB_MAX,
        &apply_matrix<F32>, &apply_matrix<F64>,
        &apply_run<F32>, &apply_run<F64>,
    };
    return table;
}

}  // namespace BLUESV_ISA_NS
