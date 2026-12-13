#pragma once

/// Lloyd benchmark case of the regular C++ version with the tiles of the EVE dynamic-D version.

#include <cstddef>
#include <string>

#include "../../include/k_means/tiled/lloyd.hpp"
#include "runtime_lloyd_case.hpp"

#ifndef KMEANS_N_GROUP
#define KMEANS_N_GROUP 2
#endif

#ifndef KMEANS_K_TILE
#define KMEANS_K_TILE 5
#endif

struct tiled_lloyd_version {
    static constexpr std::size_t group_samples = KMEANS_N_GROUP * simd_cardinal();

    static std::string title(std::size_t D) {
        return "Tiled C++ K-Means " + std::to_string(D) + "D K_TILE="
            + std::to_string(KMEANS_K_TILE) + " (Lloyd Algorithm)";
    }

    static aligned_int_vector fit(
        samples_soa_view samples,
        centroids_storage& centroids,
        int& iterations
    ) {
        return k_means_tiled<group_samples, KMEANS_K_TILE>(samples, centroids, iterations);
    }

    static double total_inertia(
        samples_soa_view samples,
        const centroids_storage& centroids,
        const aligned_int_vector& assignments
    ) {
        return compute_tiled_lloyd_total_inertia<group_samples>(samples, centroids, assignments);
    }
};

using tiled_lloyd_case = runtime_lloyd_case<tiled_lloyd_version>;
