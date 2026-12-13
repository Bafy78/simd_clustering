#pragma once

/// K-Means++ benchmark case of the std::experimental::simd version with its kernels marked
/// [[gnu::flatten]], which removes the calls the compiler leaves to the operations of the library.

#define KMEANS_STDSIMD_FLATTEN

#include "stdsimd_pp_case.hpp"

using stdsimd_flat_pp_case = stdsimd_pp_case;
