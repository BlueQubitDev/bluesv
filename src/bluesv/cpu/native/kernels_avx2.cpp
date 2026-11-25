// AVX2+FMA instance of kernels.cpp (namespace bluesv_avx2, HB_MAX 4: 16 ymm
// registers, so the k = 4 kernel accumulates 4 outputs per pass, ADR 0005
// Decision s.3).  Compile with -mavx2 -mfma only: this object must contain no
// AVX-512 instruction, it is what runs on CPUs without AVX-512.  Like the
// AVX-512 TU it includes no pybind11 header; the module glue is module.cpp.
#define BLUESV_ISA_AVX512 0
#define BLUESV_HB_MAX 4
#define BLUESV_ISA_NS bluesv_avx2
#include "kernels.cpp"
