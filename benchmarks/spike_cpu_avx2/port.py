import sys, re
p = sys.argv[1]
s = open(p).read()
def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)

rep("""// bluesv.cpu._native -- AVX-512 apply_matrix for k = 1..4 targets on an
// interleaved complex64 / complex128 state vector (milestone N1 of
// PLAN_cpu_native_kernels.md), plus apply_run (milestone N2: a list of
// records whose bits all lie below block_bits, applied chunk by chunk so
// each 2**block_bits chunk stays cache resident across the whole list).
// One generic scheme:
//
//   * vectorize over the LB lowest sv index bits (LB = 3 for complex64: 8
//     complex per zmm; LB = 2 for complex128: 4 complex per zmm);""",
"""// bluesv.cpu._native_avx2 -- AVX2+FMA port of kernels.cpp (the AVX-512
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
//     (complex128) instead of 0-2 / 0-1 in the AVX-512 build;""")

rep("""struct F32 {
    using T = float; using V = __m512; using M = __mmask16; using Idx = int32_t;
    static constexpr int LB = 3, LANES = 8;                 // complex lanes
    static V load(const T* p) { return _mm512_loadu_ps(p); }
    static void store(T* p, V v) { _mm512_storeu_ps(p, v); }
    static void mstore(T* p, M m, V v) { _mm512_mask_storeu_ps(p, m, v); }
    static V zero() { return _mm512_setzero_ps(); }
    static V permute(V a, __m512i idx) { return _mm512_permutexvar_ps(idx, a); }
    static V swap_reim(V a) { return _mm512_permute_ps(a, 0xB1); }
    static V fmadd(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
    static V fmaddsub(V a, V b, V c) { return _mm512_fmaddsub_ps(a, b, c); }
    static V blend(M k, V a, V b) { return _mm512_mask_blend_ps(k, a, b); }
    static V one() { return _mm512_set1_ps(1.0f); }
    static constexpr M ODD = 0xAAAA;                        // imaginary lanes
    // broadcast one (re, im) pair p[0..1] to every complex lane: a pure load uop
    static V bcast_pair(const T* p) {
        double d; std::memcpy(&d, p, sizeof d);
        return _mm512_castpd_ps(_mm512_set1_pd(d));
    }
};
struct F64 {
    using T = double; using V = __m512d; using M = __mmask8; using Idx = int64_t;
    static constexpr int LB = 2, LANES = 4;
    static V load(const T* p) { return _mm512_loadu_pd(p); }
    static void store(T* p, V v) { _mm512_storeu_pd(p, v); }
    static void mstore(T* p, M m, V v) { _mm512_mask_storeu_pd(p, m, v); }
    static V zero() { return _mm512_setzero_pd(); }
    static V permute(V a, __m512i idx) { return _mm512_permutexvar_pd(idx, a); }
    static V swap_reim(V a) { return _mm512_permute_pd(a, 0x55); }
    static V fmadd(V a, V b, V c) { return _mm512_fmadd_pd(a, b, c); }
    static V fmaddsub(V a, V b, V c) { return _mm512_fmaddsub_pd(a, b, c); }
    static V blend(M k, V a, V b) { return _mm512_mask_blend_pd(k, a, b); }
    static V one() { return _mm512_set1_pd(1.0); }
    static constexpr M ODD = 0xAA;
    static V bcast_pair(const T* p) { return _mm512_broadcast_f64x2(_mm_loadu_pd(p)); }
};""",
"""// M is the store-mask type: an __m256i whose lanes have the sign bit set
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
};""")

rep("    __m512i perm[8];                 // lane permutation for low xor pattern p",
    "    __m256i perm[8];                 // lane permutation for low xor pattern p")
rep("""        typename Tr::Idx idx[2 * LANES];
        for (int j = 0; j < LANES; ++j)
            for (int q = 0; q < 2; ++q) idx[2 * j + q] = 2 * (j ^ (int)deposit(p, low)) + q;
        pl.perm[p] = _mm512_loadu_si512(idx);""",
"""        int idx[2 * LANES];
        for (int j = 0; j < LANES; ++j)
            for (int q = 0; q < 2; ++q) idx[2 * j + q] = 2 * (j ^ (int)deposit(p, low)) + q;
        pl.perm[p] = Tr::perm_idx(idx);""")
rep("    pl.mask = (typename Tr::M)mask;", "    pl.mask = Tr::mask_from_bits(mask);")
rep("""            constexpr int HB = H > 8 ? 8 : H, NP = H / HB;""",
"""            // BLUESV_HB_MAX (default 8, as in the AVX-512 build) is the
            // number of outputs accumulated per pass.  AVX2 has 16 ymm rather
            // than 32 zmm, so HB = 8 (16 accumulators + a, sw, b) spills for
            // NH = 4; -DBLUESV_HB_MAX=4 is the register-count-matched variant.
            constexpr int HB = H > BLUESV_HB_MAX ? BLUESV_HB_MAX : H, NP = H / HB;""")
rep("""                    const V m = Tr::blend(Tr::ODD, u[j], v[j]);
                    const V t = Tr::swap_reim(Tr::blend(Tr::ODD, v[j], u[j]));""",
"""                    const V m = Tr::blend_odd(u[j], v[j]);
                    const V t = Tr::swap_reim(Tr::blend_odd(v[j], u[j]));""")
rep("""namespace py = pybind11;
""", """namespace py = pybind11;

#ifndef BLUESV_HB_MAX
#define BLUESV_HB_MAX 8
#endif
""")
rep("""// Runtime check via cpuid (zig's compiler-rt has no PIC __cpu_model, so
// __builtin_cpu_supports does not link): leaf 7 F/DQ/BW/VL + OS zmm state.
static bool has_avx512() {""",
"""// Runtime checks via cpuid (zig's compiler-rt has no PIC __cpu_model, so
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
static bool has_avx512() {""")
rep("""PYBIND11_MODULE(_native, mod) {
    mod.doc() = "bluesv AVX-512 CPU kernels (k <= 4 apply_matrix / apply_run, in place)";""",
"""PYBIND11_MODULE(_native_avx2, mod) {
    mod.doc() = "bluesv AVX2+FMA CPU kernels (k <= 4 apply_matrix / apply_run, in place)";""")
rep("""    mod.def("has_avx512", &has_avx512);
}""", """    mod.def("has_avx512", &has_avx512);
    mod.def("has_avx2", &has_avx2);
    mod.attr("LOW_BITS_C64") = F32::LB;
    mod.attr("LOW_BITS_C128") = F64::LB;
}""")
code = [l for l in s.splitlines() if not l.lstrip().startswith("//")]; assert not [l for l in code if "_mm512" in l or "__m512" in l or "mmask" in l], [l for l in code if "512" in l and "avx512" not in l]
open(p, "w").write(s)
print("ok", len(s.splitlines()), "lines")
