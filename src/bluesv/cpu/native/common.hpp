// bluesv.cpu._native -- what the two ISA instances of kernels.cpp share and
// that must exist once per process: the thread pool behind parallel_for,
// the thread-count setting, the serial-below threshold and the CPUID probes.
// Defined in common.cpp; used by kernels_avx512.cpp, kernels_avx2.cpp (via
// kernels.cpp) and module.cpp.
//
// Nothing in this header is inline or a template on purpose: a function
// body that a kernel TU and module.cpp both instantiate would be one COMDAT
// symbol emitted with whichever TU's ISA flags the linker met first (the
// mechanism behind the 0.0.2 SIGILL, see kernels.hpp).  Declarations only;
// every definition is in common.cpp, compiled for baseline x86-64.
#pragma once

namespace bluesv_cpu {

// Plans with fewer vector blocks than this run on the calling thread.
constexpr long SERIAL_BELOW_BLOCKS = 4096;

// Thread count: BLUESV_CPU_THREADS, else the affinity mask's size capped by
// the cgroup CPU quota; settable.
int num_threads();
void set_num_threads(int n);

// Tile gather for records with far targets (kernels.cpp,
// "tiles"): 0 never, 1 auto (only the access patterns that alias in L1, some
// of them on AMD only), 2 whenever the record has a far target.
// BLUESV_CPU_TILE, else 1; settable.
int tile_mode();
void set_tile_mode(int m);

// Static contiguous partition of [0, total) into nparts shares over the
// pool; the calling thread takes share 0.  fn(ctx, a, b) runs the share
// [a, b).  A plain function pointer plus context rather than std::function
// so that the kernel TUs instantiate no std template that this TU also
// instantiates (see above).
void parallel_for(long total, int nparts, void (*fn)(void* ctx, long a, long b), void* ctx);

// Runtime ISA probes via cpuid (see common.cpp for why not
// __builtin_cpu_supports).  They report the CPU, not which instance imports.
bool has_avx512();
bool has_avx2();
// AMD family 17h / 19h (Zen 1..4): where kernels.cpp tiles in mode 1.
bool is_amd_zen1_4();

}  // namespace bluesv_cpu
