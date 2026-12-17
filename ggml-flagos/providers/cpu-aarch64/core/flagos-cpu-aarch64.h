#pragma once

#include "flagos-provider.h"

// ARM CPU provider: a ggml device whose buffers are plain host memory. It runs the Q4_0/Q8_0 matrix products of a
// prefill batch (MUL_MAT, MUL_MAT_ID) with i8mm GEMM tiles built on the fly from the weights' rows, so the weights need
// no repacked copy; ggml-cpu runs every other op on the same buffers in place.
const flagos_provider_v1 * flagos_cpu_aarch64_provider();
