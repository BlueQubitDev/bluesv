#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <immintrin.h>
#include <thread>
#include <vector>
#include <complex>
namespace py = pybind11;

// complex64 vector a (interleaved re,im; 8 complex per zmm) times scalar c
static inline __m512 cmul(__m512 a, __m512 cr, __m512 ci) {
    __m512 asw = _mm512_permute_ps(a, 0xB1);          // swap re/im in each pair
    return _mm512_fmaddsub_ps(a, cr, _mm512_mul_ps(asw, ci));
}

// apply 2x2 gate m (row-major) on target bit t (t>=3) to sv of 2^n complex64
static void apply1_range(float* sv, int t, const std::complex<float>* m,
                         long g0, long g1) {
    const long stride = 1L << t;                 // in complex units
    const __m512 m00r=_mm512_set1_ps(m[0].real()), m00i=_mm512_set1_ps(m[0].imag());
    const __m512 m01r=_mm512_set1_ps(m[1].real()), m01i=_mm512_set1_ps(m[1].imag());
    const __m512 m10r=_mm512_set1_ps(m[2].real()), m10i=_mm512_set1_ps(m[2].imag());
    const __m512 m11r=_mm512_set1_ps(m[3].real()), m11i=_mm512_set1_ps(m[3].imag());
    const long lowmask = stride - 1;
    for (long g = g0; g < g1; g += 8) {          // g indexes groups of 8 complex
        long base = ((g & ~lowmask) << 1) | (g & lowmask);
        float* pa = sv + 2 * base;
        float* pb = pa + 2 * stride;
        __m512 a = _mm512_loadu_ps(pa), b = _mm512_loadu_ps(pb);
        __m512 na = _mm512_add_ps(cmul(a, m00r, m00i), cmul(b, m01r, m01i));
        __m512 nb = _mm512_add_ps(cmul(a, m10r, m10i), cmul(b, m11r, m11i));
        _mm512_storeu_ps(pa, na); _mm512_storeu_ps(pb, nb);
    }
}

void apply1(py::array_t<std::complex<float>> sv_arr, int n, int t,
            py::array_t<std::complex<float>> m_arr, int nthreads) {
    float* sv = reinterpret_cast<float*>(sv_arr.mutable_data());
    const std::complex<float>* m = m_arr.data();
    long ngroups = 1L << (n - 1);
    long per = ((ngroups / nthreads) + 7) & ~7L;
    std::vector<std::thread> th;
    for (int i = 0; i < nthreads; ++i) {
        long g0 = i * per, g1 = std::min(ngroups, g0 + per);
        if (g0 >= g1) break;
        th.emplace_back(apply1_range, sv, t, m, g0, g1);
    }
    for (auto& x : th) x.join();
}

void scale(py::array_t<std::complex<float>> sv_arr, int n, float s, int nthreads) {
    float* sv = reinterpret_cast<float*>(sv_arr.mutable_data());
    long N = 2L << n; long per = ((N / nthreads) + 15) & ~15L;
    std::vector<std::thread> th;
    for (int i = 0; i < nthreads; ++i) {
        long a = i * per, b = std::min(N, a + per);
        th.emplace_back([=]{ __m512 vs=_mm512_set1_ps(s);
            for (long j=a;j<b;j+=16) _mm512_storeu_ps(sv+j,_mm512_mul_ps(_mm512_loadu_ps(sv+j),vs)); });
    }
    for (auto& x : th) x.join();
}

PYBIND11_MODULE(spike, mod) { mod.def("apply1", &apply1); mod.def("scale", &scale); }
