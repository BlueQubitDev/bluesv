// bluesv.cpu._native -- the ISA-independent half (see common.hpp): one
// thread pool shared by the AVX-512 and AVX2 instances of kernels.cpp, the
// thread-count setting, and the CPUID probes.  Compiled once, with no vector
// ISA flags (only -mxsave, for _xgetbv).  The std::function machinery of the
// pool is private to this TU; the kernel TUs reach it through the plain
// function-pointer parallel_for of common.hpp.
#include "common.hpp"
#include <immintrin.h>
#include <functional>
#include <cpuid.h>
#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <sched.h>
#include <stdexcept>
#include <thread>

namespace bluesv_cpu {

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
// The CPUs this process may actually use: the affinity mask, capped by a
// cgroup v2 CPU quota (cpu.max "quota period", rounded up; "max" is no cap;
// cgroup v1 is not read).  A container can show 4 CPUs under a 1-CPU
// quota, and 4 threads there run slower than 1.
static int usable_cpus() {
    int n = (int)std::max(1u, std::thread::hardware_concurrency());
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) n = std::max(1, CPU_COUNT(&set));
    if (FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {
        long q = 0, period = 0;
        if (std::fscanf(f, "%ld %ld", &q, &period) == 2 && q > 0 && period > 0)
            n = std::min(n, (int)((q + period - 1) / period));
        std::fclose(f);
    }
    return n;
}

static int g_threads = 0;
int num_threads() {
    if (g_threads == 0) {
        const char* e = std::getenv("BLUESV_CPU_THREADS");
        int v = e ? std::atoi(e) : 0;
        g_threads = v > 0 ? v : usable_cpus();
    }
    return g_threads;
}
void set_num_threads(int n) {
    if (n < 1) throw std::invalid_argument("num_threads must be >= 1");
    g_threads = n;
}

static int g_tile_mode = -1;
int tile_mode() {
    if (g_tile_mode < 0) {
        const char* e = std::getenv("BLUESV_CPU_TILE");
        g_tile_mode = e && *e ? std::min(2, std::max(0, std::atoi(e))) : 1;
    }
    return g_tile_mode;
}
void set_tile_mode(int m) {
    if (m < 0 || m > 2) throw std::invalid_argument("tile_mode must be 0, 1 or 2");
    g_tile_mode = m;
}

void parallel_for(long total, int nparts, void (*fn)(void*, long, long), void* ctx) {
    const long share = (total + nparts - 1) / nparts;
    pool().run(nparts, [&](int i) {
        long a = i * share, b = std::min(total, a + share);
        if (a < b) fn(ctx, a, b);
    });
}

// ------------------------------------------------------------ ISA probes ---
// Runtime checks via cpuid (zig's compiler-rt has no PIC __cpu_model, so
// __builtin_cpu_supports does not link).  Both report the CPU, not which
// instance the module chose; module.cpp does the choosing.
// has_avx512: leaf 7 F/DQ/BW/VL + OS zmm state.
bool has_avx512() {
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return false;
    const unsigned need = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);  // F DQ BW VL
    if ((b & need) != need) return false;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 27))) return false;  // OSXSAVE
    unsigned long long xcr0 = _xgetbv(0);
    return (xcr0 & 0xE6) == 0xE6;                                            // SSE/AVX/opmask/zmm
}
// has_avx2: leaf 1 FMA/OSXSAVE/AVX, leaf 7 AVX2, OS xmm+ymm state -- what
// the AVX2+FMA instance needs.
bool has_avx2() {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
    const unsigned need1 = (1u << 12) | (1u << 27) | (1u << 28);            // FMA OSXSAVE AVX
    if ((c & need1) != need1) return false;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(b & (1u << 5))) return false;  // AVX2
    unsigned long long xcr0 = _xgetbv(0);
    return (xcr0 & 0x6) == 0x6;                                             // SSE/AVX state
}

// AMD family 17h or 19h (Zen 1..4), for the tile rule in kernels.cpp
// (want_tiles).  Cached: the kernels ask once per record plan.
bool is_amd_zen1_4() {
    static const bool zen = [] {
        unsigned a, b, c, d;
        if (!__get_cpuid(0, &a, &b, &c, &d)) return false;
        if (b != 0x68747541 || d != 0x69746e65 || c != 0x444d4163) return false;   // "AuthenticAMD"
        if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
        unsigned fam = (a >> 8) & 0xF;
        if (fam == 0xF) fam += (a >> 20) & 0xFF;
        return fam == 0x17 || fam == 0x19;
    }();
    return zen;
}

}  // namespace bluesv_cpu
