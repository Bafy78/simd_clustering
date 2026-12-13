#pragma once

/// K-Means++ benchmark case of the regular C++ version with the tiles of the EVE dynamic-D version.

#include <cstddef>
#include <string>

#include "../../include/k_means/tiled/greedy_pp.hpp"
#include "runtime_pp_case.hpp"

#ifndef KMEANS_PP_N_VECTORS
#define KMEANS_PP_N_VECTORS 2
#endif

#ifndef KMEANS_PP_LOCAL_TRIAL_TILE
#define KMEANS_PP_LOCAL_TRIAL_TILE 5
#endif

struct tiled_pp_version {
    static constexpr std::size_t group_samples = KMEANS_PP_N_VECTORS * simd_cardinal();

    static std::string title(std::size_t D) {
        return "Tiled C++ K-Means " + std::to_string(D) + "D K-Means++ Init LOCAL_TRIAL_TILE="
            + std::to_string(KMEANS_PP_LOCAL_TRIAL_TILE);
    }

    static centroids_storage seed(samples_soa_view samples, int K) {
        return greedy_kmeans_pp_init_tiled<group_samples, KMEANS_PP_LOCAL_TRIAL_TILE>(samples, K);
    }
};

using tiled_pp_case = runtime_pp_case<tiled_pp_version>;
