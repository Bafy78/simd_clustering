#pragma once

/// K-Means++ benchmark case of the regular C++ version.

#include <cstddef>
#include <string>

#include "../../include/k_means/scalar/greedy_pp.hpp"
#include "runtime_pp_case.hpp"

#ifndef KMEANS_PP_LOCAL_TRIAL_TILE
#define KMEANS_PP_LOCAL_TRIAL_TILE 5
#endif

struct scalar_pp_version {
    static std::string title(std::size_t D) {
        return "Scalar C++ K-Means " + std::to_string(D) + "D K-Means++ Init LOCAL_TRIAL_TILE="
            + std::to_string(KMEANS_PP_LOCAL_TRIAL_TILE);
    }

    static centroids_storage seed(samples_soa_view samples, int K) {
        return greedy_kmeans_pp_init_scalar<KMEANS_PP_LOCAL_TRIAL_TILE>(samples, K);
    }
};

using scalar_pp_case = runtime_pp_case<scalar_pp_version>;
