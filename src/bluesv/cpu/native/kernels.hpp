// bluesv.cpu._native -- the plain C++ boundary between module.cpp (the
// pybind11 half, compiled for baseline x86-64) and the two ISA instances of
// kernels.cpp (compiled with their own vector flags).
//
// Nothing pybind11 and nothing inline crosses this boundary on purpose: a
// header-inline function that both a kernel TU and module.cpp instantiate is
// one COMDAT symbol, and the linker keeps whichever copy it meets first, so
// per-TU ISA flags cannot protect it.  That is how the 0.0.2 portable wheel
// came to run pybind11's numpy glue as AVX-512 code and SIGILL on Zen 3
// (docs/decisions/0005-cpu-avx2-second-build.md, changelog).  The kernel TUs
// therefore include no pybind11 header at all and export exactly the table
// below, filled with functions that live in their own namespace, so every
// AVX-512 function's name carries "avx512" and src/bluesv/tools/check_isa_leak.py
// can exempt exactly those.
#pragma once

namespace bluesv_cpu {

// One gate record in kernel form: module.cpp validates the Python arguments
// (ranges, distinctness, shapes, dtypes) and fills this; the kernels trust it.
struct KernelRecord {
    const void* matrix;    // (2**k, 2**k) row-major C-contiguous, complex in the
                           // sv's dtype (interleaved re, im), already adjointed
    int k;                 // number of targets, 1..4
    int nc;                // number of controls, 0..(n - k)
    const int* targets;    // k distinct bits in [0, n); bit i of a row/col index <-> targets[i]
    const int* controls;   // nc distinct bits in [0, n), disjoint from targets
    const int* cvals;      // nc control values, each 0 or 1
};

// What one ISA instance exports.  The state vector is 2**n interleaved
// (re, im) pairs; n is the record's index space for apply_matrix and the
// whole sv's size for apply_run, whose records all have bits < block_bits and
// are applied to each 2**block_bits chunk in turn (see kernels.cpp).  Entry
// points may be called with the GIL released; they touch no Python state.
struct KernelInstance {
    const char* isa;                    // "avx512" | "avx2"
    int low_bits_c64, low_bits_c128;    // LB per dtype: the in-register sv index bits
    int hb_max;                         // outputs accumulated per pass in the NL == 0 kernel
    void (*apply_matrix_c64)(float* sv, int n, const KernelRecord& rec);
    void (*apply_matrix_c128)(double* sv, int n, const KernelRecord& rec);
    void (*apply_run_c64)(float* sv, int n, int block_bits, const KernelRecord* recs, int nrec);
    void (*apply_run_c128)(double* sv, int n, int block_bits, const KernelRecord* recs, int nrec);
};

}  // namespace bluesv_cpu

// Each instance's table, defined in its own TU (kernels_avx512.cpp /
// kernels_avx2.cpp through kernels.cpp).
namespace bluesv_avx512 { const bluesv_cpu::KernelInstance& instance(); }
namespace bluesv_avx2 { const bluesv_cpu::KernelInstance& instance(); }
