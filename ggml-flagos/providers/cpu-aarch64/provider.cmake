# ARM CPU provider: a ggml device over host memory that runs the Q4_0/Q8_0 batch products with ggml-cpu's i8mm
# GEMM on tiles interleaved per call (no repacked weight copy). The GEMM is resolved from the loaded ggml-cpu module.

set(FLAGOS_CPU_AARCH64_DIR "${CMAKE_CURRENT_LIST_DIR}")

list(APPEND FLAGOS_SOURCES
    "${FLAGOS_CPU_AARCH64_DIR}/core/flagos-cpu-aarch64.h"
    "${FLAGOS_CPU_AARCH64_DIR}/core/flagos-cpu-aarch64.cpp")
list(APPEND FLAGOS_PRIVATE_DEFINITIONS GGML_FLAGOS_HAVE_CPU_AARCH64)
list(APPEND FLAGOS_PRIVATE_LIBRARIES ${CMAKE_DL_LIBS} Threads::Threads)

# the products share ggml-cpu's OpenMP thread team when ggml-cpu uses OpenMP
find_package(OpenMP COMPONENTS CXX)
if (OpenMP_CXX_FOUND AND GGML_OPENMP)
    list(APPEND FLAGOS_PRIVATE_LIBRARIES OpenMP::OpenMP_CXX)
endif()
