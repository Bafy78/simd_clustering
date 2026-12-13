#pragma once

/// Lloyd benchmark case of the std::experimental::simd version, with the micro-GEMM tile of the
/// EVE dynamic-D case.

#include <cstddef>
#include <string>

#include "../../include/k_means/std_simd/lloyd.hpp"
#include "runtime_lloyd_case.hpp"

#ifndef KMEANS_N_GROUP
#define KMEANS_N_GROUP 2
#endif

#ifndef KMEANS_K_TILE
#define KMEANS_K_TILE 5
#endif

#if defined(KMEANS_STDSIMD_FLATTEN)
inline const std::string stdsimd_lloyd_title_suffix = " flatten";
#else
inline const std::string stdsimd_lloyd_title_suffix;
#endif

struct stdsimd_lloyd_version {
    static std::string title(std::size_t D) {
        return "std::simd Micro-GEMM K-Means " + std::to_string(D) + "D K_TILE="
            + std::to_string(KMEANS_K_TILE) + " (Lloyd Algorithm)" + stdsimd_lloyd_title_suffix;
    }

    static aligned_int_vector fit(samples_soa_view samples, centroids_storage& centroids, int& iterations) {
        return std_simd_kmeans::k_means<KMEANS_N_GROUP, KMEANS_K_TILE>(samples, centroids, iterations);
    }

    static double total_inertia(
        samples_soa_view samples,
        const centroids_storage& centroids,
        const aligned_int_vector& assignments
    ) {
        return std_simd_kmeans::total_inertia(samples, centroids, assignments);
    }
};

using stdsimd_lloyd_case = runtime_lloyd_case<stdsimd_lloyd_version>;
