# Builds src/bluesv/cpu/_native<EXT_SUFFIX> from src/bluesv/cpu/native/: one extension
# holding two instances of kernels.cpp, AVX-512 (kernels_avx512.cpp) and
# AVX2+FMA (kernels_avx2.cpp), plus the shared thread pool and CPUID probes
# (common.cpp) and the pybind11 module that checks arguments and picks one
# instance at import (module.cpp); see
# docs/decisions/0005-cpu-avx2-second-build.md.
# Driven by scikit-build-core (pyproject.toml); the flags mirror
# src/bluesv/cpu/native/build.sh: explicit ISA flags per source rather than
# -march=native so the build box and the run box may differ (and so the AVX2
# object carries no AVX-512 instruction), and no -ffast-math because the
# reductions must stay IEEE.
#
# Per-source flags only hold if no function body is shared between a kernel
# TU and the rest: the kernel TUs are therefore pybind11-free (kernels.hpp)
# and the link is a plain link -- no LTO, which would merge the TUs' IR and
# fold COMDATs across them, and no post-build strip, because the shipped
# .so must keep its .symtab for src/bluesv/tools/check_isa_leak.py (ADR 0005
# changelog: the 0.0.2 SIGILL).
cmake_minimum_required(VERSION 3.18...3.31)
project(bluesv LANGUAGES CXX)

option(BLUESV_BUILD_NATIVE "Build the CPU extension bluesv.cpu._native (AVX-512 and AVX2+FMA kernel instances)" ON)

if(NOT BLUESV_BUILD_NATIVE)
    message(STATUS "bluesv: native extension disabled (BLUESV_BUILD_NATIVE=OFF)")
    return()
endif()

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    message(STATUS "bluesv: ${CMAKE_SYSTEM_PROCESSOR} is not x86-64; skipping the x86 CPU extension")
    return()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)

set(BLUESV_NATIVE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/bluesv/cpu/native)
set(BLUESV_SRC_COMMON ${BLUESV_NATIVE_DIR}/common.cpp)
set(BLUESV_SRC_MODULE ${BLUESV_NATIVE_DIR}/module.cpp)
set(BLUESV_SRC_AVX512 ${BLUESV_NATIVE_DIR}/kernels_avx512.cpp)
set(BLUESV_SRC_AVX2 ${BLUESV_NATIVE_DIR}/kernels_avx2.cpp)

# NO_EXTRAS: no pybind11 LTO and no pybind11 post-build strip (see the
# header comment).  Hidden visibility is still applied (it precedes
# NO_EXTRAS in pybind11_add_module) and is repeated here to be explicit.
pybind11_add_module(_native MODULE NO_EXTRAS
    ${BLUESV_SRC_COMMON} ${BLUESV_SRC_MODULE} ${BLUESV_SRC_AVX512} ${BLUESV_SRC_AVX2})
set_target_properties(_native PROPERTIES CXX_VISIBILITY_PRESET hidden)
target_link_libraries(_native PRIVATE Threads::Threads)

# Per-source ISA flags: only the AVX-512 instance is compiled with the AVX-512
# flags and only the AVX2 instance with -mavx2 -mfma; common.cpp / module.cpp
# get neither (common.cpp needs -mxsave for _xgetbv in the CPUID probes).
if(MSVC)
    target_compile_options(_native PRIVATE /O2)
    set_source_files_properties(${BLUESV_SRC_AVX512} PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(${BLUESV_SRC_AVX2} PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
    # No DWARF from our own objects (-g0: it would carry the absolute source
    # and build paths of the build box).  What the zig-backed toolchain
    # brings in through its statically linked libc++, libc++abi and libunwind
    # (~3.7 MB, built with debug info) is dropped after linking by
    # strip_debug.py below, which keeps .symtab -- zig's `c++` turns
    # -Wl,--strip-debug into a full strip, and the leak check needs the
    # function names.
    target_compile_options(_native PRIVATE -O3 -g0)
    set_source_files_properties(${BLUESV_SRC_COMMON} ${BLUESV_SRC_MODULE}
        PROPERTIES COMPILE_OPTIONS "-mxsave")
    set_source_files_properties(${BLUESV_SRC_AVX512}
        PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512vl;-mavx512dq;-mavx512bw;-mfma")
    set_source_files_properties(${BLUESV_SRC_AVX2}
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    add_custom_command(TARGET _native POST_BUILD
        COMMAND ${Python_EXECUTABLE} ${BLUESV_NATIVE_DIR}/strip_debug.py $<TARGET_FILE:_native>
        COMMENT "bluesv: dropping .debug* sections from _native (keeping .symtab)"
        VERBATIM)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # zig/clang libc headers trip this warning in pybind11's headers.
        target_compile_options(_native PRIVATE -Wno-nullability-completeness)
    endif()
endif()

install(TARGETS _native LIBRARY DESTINATION bluesv/cpu)
