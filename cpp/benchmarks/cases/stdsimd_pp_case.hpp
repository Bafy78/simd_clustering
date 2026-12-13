#pragma once

/// K-Means++ benchmark case of the std::experimental::simd version, with the candidate tile of
/// the EVE dynamic-D case.

#include <cstddef>
#include <string>

#include "../../include/k_means/std_simd/greedy_pp.hpp"
#include "runtime_pp_case.hpp"

#ifndef KMEANS_PP_N_VECTORS
#define KMEANS_PP_N_VECTORS 2
#endif

#ifndef KMEANS_PP_LOCAL_TRIAL_TILE
#define KMEANS_PP_LOCAL_TRIAL_TILE 5
#endif

#if defined(KMEANS_STDSIMD_FLATTEN)
inline const std::string stdsimd_pp_title_suffix = " flatten";
#else
inline const std::string stdsimd_pp_title_suffix;
#endif

struct stdsimd_pp_version {
    static std::string title(std::size_t D) {
        return "std::simd K-Means " + std::to_string(D) + "D K-Means++ Init N_VECTORS="
            + std::to_string(KMEANS_PP_N_VECTORS) + ", LOCAL_TRIAL_TILE="
            + std::to_string(KMEANS_PP_LOCAL_TRIAL_TILE) + stdsimd_pp_title_suffix;
    }

    static centroids_storage seed(samples_soa_view samples, int K) {
        return std_simd_kmeans::greedy_kmeans_pp_init<KMEANS_PP_N_VECTORS, KMEANS_PP_LOCAL_TRIAL_TILE>(
            samples,
            K
        );
    }
};

using stdsimd_pp_case = runtime_pp_case<stdsimd_pp_version>;
