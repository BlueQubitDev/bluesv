// bluesv.cpu._native -- the pybind11 module: the two ISA instances of
// kernels.cpp as submodules `avx512` and `avx2`, and one of them chosen at
// import (ADR 0005 Decision s.2 to s.4).
//
// This is the only TU that includes a pybind11 header.  Argument checking,
// numpy array access, the record lists, releasing the GIL and the dispatch
// into an instance all happen here, compiled for baseline x86-64; the kernel
// TUs see only the raw pointers and plain structs of kernels.hpp.  Keeping
// every pybind11 template instantiation in one TU is what guarantees that
// none of them is ever emitted with a kernel TU's vector flags (the COMDAT
// leak that made the 0.0.2 wheel SIGILL on AVX2-only CPUs; ADR 0005
// changelog and src/bluesv/tools/check_isa_leak.py).
//
// Layout:
//   has_avx512(), has_avx2(), num_threads(), set_num_threads(n),
//   tile_mode(), set_tile_mode(m)                                  (top level)
//   avx512.*, avx2.*     apply_matrix, apply_run, LOW_BITS_C64, LOW_BITS_C128,
//                        HB_MAX, ISA, plus aliases of the four functions above
//                        so a submodule is a drop-in for the old module object
//   ISA                  "avx512" | "avx2" | None (neither supported; the
//                        import still succeeds so the probes stay inspectable,
//                        engine.py raises the user-facing ImportError)
//   instance             the chosen submodule (or None)
//   apply_matrix, apply_run, LOW_BITS_C64, LOW_BITS_C128, HB_MAX
//                        aliases of the chosen instance's, for existing callers
//
// Choice: BLUESV_CPU_ISA unset/empty -> avx512 if the CPU has it, else avx2,
// else none.  BLUESV_CPU_ISA=avx512|avx2 (any case) forces that instance (an
// ImportError if the CPU lacks it); anything else is an ImportError.  The
// override is how the test suite exercises the AVX2 instance on an AVX-512 box.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cctype>
#include <complex>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "common.hpp"
#include "kernels.hpp"

namespace py = pybind11;
using bluesv_cpu::KernelInstance;
using bluesv_cpu::KernelRecord;

namespace {

template <class T>
using Arr = py::array_t<std::complex<T>, py::array::c_style>;

// dtype -> the matching entry points and constants of an instance
template <class T> struct Entry;
template <> struct Entry<float> {
    static auto matrix(const KernelInstance& k) { return k.apply_matrix_c64; }
    static auto run(const KernelInstance& k) { return k.apply_run_c64; }
    static int low_bits(const KernelInstance& k) { return k.low_bits_c64; }
};
template <> struct Entry<double> {
    static auto matrix(const KernelInstance& k) { return k.apply_matrix_c128; }
    static auto run(const KernelInstance& k) { return k.apply_run_c128; }
    static int low_bits(const KernelInstance& k) { return k.low_bits_c128; }
};

// ------------------------------------------------------------- validation ---
void check_sv(const py::array& sv_arr, int n) {
    if (n < 3 || n > 62) throw std::invalid_argument("n_index_bits must be in [3, 62]");
    if (sv_arr.ndim() != 1 || sv_arr.shape(0) != (1L << n))
        throw std::invalid_argument("sv must be 1-D with 2**n_index_bits entries");
}

// One validated (matrix, targets, controls, control_values) record.  It owns
// the matrix reference and the bit lists that its KernelRecord view points
// into, so they outlive the kernel call (GIL released or not).
template <class T>
struct Record {
    Arr<T> m;
    std::vector<int> targets, controls, cvals;
    KernelRecord view() const {
        return {m.data(), (int)targets.size(), (int)controls.size(),
                targets.data(), controls.data(), cvals.data()};
    }
};

// Validate one record against an n-bit index space (n = n_index_bits for
// apply_matrix, block_bits for apply_run).
template <class T>
Record<T> checked_record(int n, Arr<T> m_arr, std::vector<int> targets,
                         std::vector<int> controls, std::vector<int> cvals) {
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
    return Record<T>{std::move(m_arr), std::move(targets), std::move(controls), std::move(cvals)};
}

// --------------------------------------------------------------- bindings ---
template <class T>
void apply_matrix(const KernelInstance& k, Arr<T> sv_arr, int n, Arr<T> m_arr, std::vector<int> targets,
                  std::vector<int> controls, std::vector<int> cvals) {
    check_sv(sv_arr, n);
    const Record<T> rec = checked_record<T>(n, std::move(m_arr), std::move(targets),
                                            std::move(controls), std::move(cvals));
    const KernelRecord kr = rec.view();
    auto* sv = reinterpret_cast<T*>(sv_arr.mutable_data());
    py::gil_scoped_release nogil;
    Entry<T>::matrix(k)(sv, n, kr);
}

// apply_run(sv, n, block_bits, records): every record's bits are < block_bits;
// the instance applies the list to each 2**block_bits chunk in turn (see
// kernels.cpp).  The records are validated and unpacked here, with the GIL,
// into plain views the kernel reads without it.
template <class T>
void apply_run(const KernelInstance& k, Arr<T> sv_arr, int n, int block_bits, py::sequence records) {
    check_sv(sv_arr, n);
    const int lb = Entry<T>::low_bits(k);
    if (block_bits < lb || block_bits > n)
        throw std::invalid_argument("block_bits must be in [" + std::to_string(lb) + ", n_index_bits]");
    std::vector<Record<T>> recs;
    recs.reserve(py::len(records));
    for (py::handle item : records) {
        if (!py::isinstance<py::sequence>(item))
            throw py::type_error("record must be a (matrix, targets, controls, control_values) tuple");
        py::sequence rec = py::reinterpret_borrow<py::sequence>(item);
        if (py::len(rec) != 4)
            throw std::invalid_argument("record must be (matrix, targets, controls, control_values)");
        py::object m = rec[0];
        if (!py::isinstance<Arr<T>>(m))
            throw py::type_error("record matrix must be a C-contiguous array with the sv's dtype");
        recs.push_back(checked_record<T>(block_bits, m.cast<Arr<T>>(), rec[1].cast<std::vector<int>>(),
                                         rec[2].cast<std::vector<int>>(), rec[3].cast<std::vector<int>>()));
    }
    std::vector<KernelRecord> views;
    views.reserve(recs.size());
    for (const Record<T>& r : recs) views.push_back(r.view());
    auto* sv = reinterpret_cast<T*>(sv_arr.mutable_data());
    py::gil_scoped_release nogil;                    // recs outlives this: declared first
    Entry<T>::run(k)(sv, n, block_bits, views.data(), (int)views.size());
}

// Populate one instance's submodule from its table.
void register_instance(py::module_& m, const KernelInstance& inst) {
    const KernelInstance* k = &inst;
    auto a = py::arg("sv").noconvert(), mat = py::arg("matrix").noconvert();
    m.def("apply_matrix",
          [k](Arr<float> sv, int n, Arr<float> mtx, std::vector<int> t, std::vector<int> c, std::vector<int> v) {
              apply_matrix<float>(*k, std::move(sv), n, std::move(mtx), std::move(t), std::move(c), std::move(v));
          },
          a, py::arg("n_index_bits"), mat, py::arg("targets"), py::arg("controls"), py::arg("control_values"));
    m.def("apply_matrix",
          [k](Arr<double> sv, int n, Arr<double> mtx, std::vector<int> t, std::vector<int> c, std::vector<int> v) {
              apply_matrix<double>(*k, std::move(sv), n, std::move(mtx), std::move(t), std::move(c), std::move(v));
          },
          a, py::arg("n_index_bits"), mat, py::arg("targets"), py::arg("controls"), py::arg("control_values"));
    auto rec = py::arg("records");
    m.def("apply_run",
          [k](Arr<float> sv, int n, int block_bits, py::sequence records) {
              apply_run<float>(*k, std::move(sv), n, block_bits, std::move(records));
          },
          a, py::arg("n_index_bits"), py::arg("block_bits"), rec);
    m.def("apply_run",
          [k](Arr<double> sv, int n, int block_bits, py::sequence records) {
              apply_run<double>(*k, std::move(sv), n, block_bits, std::move(records));
          },
          a, py::arg("n_index_bits"), py::arg("block_bits"), rec);
    m.attr("LOW_BITS_C64") = inst.low_bits_c64;
    m.attr("LOW_BITS_C128") = inst.low_bits_c128;
    m.attr("HB_MAX") = inst.hb_max;
    m.attr("ISA") = inst.isa;
}

}  // namespace

PYBIND11_MODULE(_native, mod) {
    mod.doc() = "bluesv CPU kernels (k <= 4 apply_matrix / apply_run, in place): AVX-512 and "
                "AVX2+FMA instances of one source, one chosen at import (BLUESV_CPU_ISA overrides)";
    mod.def("has_avx512", &bluesv_cpu::has_avx512);
    mod.def("has_avx2", &bluesv_cpu::has_avx2);
    mod.def("num_threads", &bluesv_cpu::num_threads);
    mod.def("set_num_threads", &bluesv_cpu::set_num_threads, py::arg("n"));
    mod.def("tile_mode", &bluesv_cpu::tile_mode);
    mod.def("set_tile_mode", &bluesv_cpu::set_tile_mode, py::arg("mode"));

    py::module_ m512 = mod.def_submodule("avx512", "AVX-512 instance of the bluesv CPU kernels (LOW_BITS 3 / 2, HB_MAX 8)");
    register_instance(m512, bluesv_avx512::instance());
    py::module_ m2 = mod.def_submodule("avx2", "AVX2+FMA instance of the bluesv CPU kernels (LOW_BITS 2 / 1, HB_MAX 4)");
    register_instance(m2, bluesv_avx2::instance());
    for (py::module_* sub : {&m512, &m2})
        for (const char* name : {"num_threads", "set_num_threads", "tile_mode", "set_tile_mode", "has_avx512", "has_avx2"})
            sub->attr(name) = mod.attr(name);

    const bool cpu512 = bluesv_cpu::has_avx512(), cpu2 = bluesv_cpu::has_avx2();
    const char* env = std::getenv("BLUESV_CPU_ISA");
    std::string want = env ? env : "";
    for (char& ch : want) ch = (char)std::tolower((unsigned char)ch);
    std::string chosen;
    if (want.empty()) {
        chosen = cpu512 ? "avx512" : cpu2 ? "avx2" : "";
    } else if (want == "avx512") {
        if (!cpu512) throw py::import_error("BLUESV_CPU_ISA=avx512 requested but this CPU lacks AVX-512");
        chosen = "avx512";
    } else if (want == "avx2") {
        if (!cpu2) throw py::import_error("BLUESV_CPU_ISA=avx2 requested but this CPU lacks AVX2 with FMA");
        chosen = "avx2";
    } else {
        throw py::import_error("BLUESV_CPU_ISA=" + std::string(env) +
                               " is not a valid value; use avx512 or avx2 (or leave it unset)");
    }

    if (chosen.empty()) {
        mod.attr("ISA") = py::none();
        mod.attr("instance") = py::none();
        return;
    }
    py::module_ inst = chosen == "avx512" ? m512 : m2;
    mod.attr("ISA") = chosen;
    mod.attr("instance") = inst;
    for (const char* name : {"apply_matrix", "apply_run", "LOW_BITS_C64", "LOW_BITS_C128", "HB_MAX"})
        mod.attr(name) = inst.attr(name);
}
