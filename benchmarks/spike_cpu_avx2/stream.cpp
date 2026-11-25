// STREAM-style attainable-bandwidth probe (Copy and in-place Scale) with
// std::thread workers.  Loads/stores are AVX-512 intrinsics so clang cannot
// turn the copy loop into memcpy (whose non-temporal path would skip the
// read-for-ownership traffic the engine's regular stores incur).  An NT-store
// copy is reported too, as the upper reference.
//   usage: stream <GiB> <threads> [reps]
// GB/s counts read + write bytes (Copy: 2*bytes; Scale: 2*bytes), 1e9 basis.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <sys/mman.h>

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static float* alloc(size_t bytes) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    madvise(p, bytes, MADV_HUGEPAGE);
    return (float*)p;
}
template <class F>
static double run(int nt, size_t n, F fn) {   // returns seconds; static partition, 16-float aligned
    std::vector<std::thread> th;
    size_t share = ((n + nt - 1) / nt + 15) & ~size_t(15);
    double t0 = now();
    for (int i = 0; i < nt; ++i)
        th.emplace_back([=] { size_t a = i * share, b = std::min(n, a + share); if (a < b) fn(a, b); });
    for (auto& t : th) t.join();
    return now() - t0;
}
int main(int argc, char** argv) {
    double gib = argc > 1 ? atof(argv[1]) : 2.0;
    int nt = argc > 2 ? atoi(argv[2]) : 20;
    int reps = argc > 3 ? atoi(argv[3]) : 5;
    size_t n = (size_t)(gib * (1ull << 30)) / sizeof(float);
    size_t bytes = n * sizeof(float);
    float* a = alloc(bytes); float* b = alloc(bytes);
    // parallel first touch with the same partition the kernels use
    run(nt, n, [&](size_t lo, size_t hi) { for (size_t i = lo; i < hi; ++i) { a[i] = 1.0f + (i & 7); b[i] = 0.f; } });
    auto copy = [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; i += 16) _mm512_storeu_ps(b + i, _mm512_loadu_ps(a + i)); };
    auto copy_nt = [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; i += 16) _mm512_stream_ps(b + i, _mm512_loadu_ps(a + i)); _mm_sfence(); };
    const __m512 s = _mm512_set1_ps(1.0000001f);
    auto scale = [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; i += 16) _mm512_storeu_ps(a + i, _mm512_mul_ps(s, _mm512_loadu_ps(a + i))); };
    auto read_only = [&](size_t lo, size_t hi) {
        __m512 acc = _mm512_setzero_ps();
        for (size_t i = lo; i < hi; i += 16) acc = _mm512_add_ps(acc, _mm512_loadu_ps(a + i));
        float out[16]; _mm512_storeu_ps(out, acc); if (out[0] == 12345.f) puts("x"); };
    struct { const char* name; double traffic; } kinds[4] = {
        {"copy", 2.0 * bytes}, {"copy_nt", 2.0 * bytes}, {"scale", 2.0 * bytes}, {"read", 1.0 * bytes}};
    printf("buffer %.1f GiB, threads %d, reps %d (median)\n", gib, nt, reps);
    for (int k = 0; k < 4; ++k) {
        std::vector<double> ts;
        for (int r = 0; r < reps + 1; ++r) {
            double t = k == 0 ? run(nt, n, copy) : k == 1 ? run(nt, n, copy_nt) : k == 2 ? run(nt, n, scale) : run(nt, n, read_only);
            if (r) ts.push_back(t);
        }
        std::sort(ts.begin(), ts.end());
        double med = ts[ts.size() / 2];
        printf("%-8s threads=%2d GiB=%.1f  median %.4f s  %.1f GB/s  (best %.1f GB/s)\n",
               kinds[k].name, nt, gib, med, kinds[k].traffic / med / 1e9, kinds[k].traffic / ts[0] / 1e9);
    }
    return 0;
}
