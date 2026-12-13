#pragma once

/// Lloyd benchmark case of the std::experimental::simd version with its kernels marked
/// [[gnu::flatten]], which removes the calls the compiler leaves to the operations of the library.

#define KMEANS_STDSIMD_FLATTEN

#include "stdsimd_lloyd_case.hpp"

using stdsimd_flat_lloyd_case = stdsimd_lloyd_case;
