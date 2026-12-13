#pragma once

/// Lloyd benchmark case of the regular C++ version with interchanged loops.

#include <cstddef>
#include <string>

#include "../../include/k_means/interchanged/lloyd.hpp"
#include "runtime_lloyd_case.hpp"

struct interchanged_lloyd_version {
    static std::string title(std::size_t D) {
        return "Interchanged C++ K-Means " + std::to_string(D) + "D (Lloyd Algorithm)";
    }

    static aligned_int_vector fit(samples_soa_view samples, centroids_storage& centroids, int& iterations) {
        return k_means_interchanged(samples, centroids, iterations);
    }

    static double total_inertia(
        samples_soa_view samples,
        const centroids_storage& centroids,
        const aligned_int_vector& assignments
    ) {
        return compute_scalar_lloyd_total_inertia(samples, centroids, assignments);
    }
};

using interchanged_lloyd_case = runtime_lloyd_case<interchanged_lloyd_version>;
