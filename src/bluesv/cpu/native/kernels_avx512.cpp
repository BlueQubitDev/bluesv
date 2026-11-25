// AVX-512 instance of kernels.cpp (namespace bluesv_avx512, HB_MAX 8).
// Compile with -mavx512f -mavx512vl -mavx512dq -mavx512bw -mfma and nothing
// wider; see build.sh / CMakeLists.txt.  This TU includes no pybind11
// header (kernels.cpp is pybind11-free): every function it emits lives in
// bluesv_avx512, which is how src/bluesv/tools/check_isa_leak.py tells the code
// that may carry AVX-512 from the code that must not.
#define BLUESV_ISA_AVX512 1
#define BLUESV_ISA_NS bluesv_avx512
#include "kernels.cpp"
