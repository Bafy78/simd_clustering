#pragma once

/// Lloyd benchmark case of the regular C++ version.

#include <cstddef>
#include <string>

#include "../../include/k_means/scalar/lloyd.hpp"
#include "runtime_lloyd_case.hpp"

struct scalar_lloyd_version {
    static std::string title(std::size_t D) {
        return "Scalar C++ K-Means " + std::to_string(D) + "D (Lloyd Algorithm)";
    }

    static aligned_int_vector fit(samples_soa_view samples, centroids_storage& centroids, int& iterations) {
        return k_means_scalar(samples, centroids, iterations);
    }

    static double total_inertia(
        samples_soa_view samples,
        const centroids_storage& centroids,
        const aligned_int_vector& assignments
    ) {
        return compute_scalar_lloyd_total_inertia(samples, centroids, assignments);
    }
};

using scalar_lloyd_case = runtime_lloyd_case<scalar_lloyd_version>;
