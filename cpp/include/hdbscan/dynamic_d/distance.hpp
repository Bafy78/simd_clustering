#pragma once

#include <cstddef>

#include <eve/module/core.hpp>

#include "../core_distance.hpp"
#include "types.hpp"

inline void fill_dynamic_hdbscan_squared_distance_row(
    hdbscan_dynamic_samples_view samples,
    std::size_t reference_row,
    double* row_out
) {
    constexpr std::size_t cardinal = hdbscan_wide::size();

    std::size_t n = 0;
    for (; n + cardinal <= samples.N; n += cardinal) {
        hdbscan_wide squared_distance = hdbscan_wide_zero;

        for (std::size_t d = 0; d < samples.D; ++d) {
            const double* const dimension = samples.dimension(d);
            const auto x = eve::load(eve::as_aligned(dimension + n));
            const hdbscan_wide reference(dimension[reference_row]);
            const auto difference = x - reference;
            squared_distance = eve::fma(difference, difference, squared_distance);
        }

        eve::store(eve::max(squared_distance, hdbscan_wide_zero), row_out + n);
    }

    if (n < samples.N) {
        const auto ignore = eve::ignore_last(cardinal - (samples.N - n));
        hdbscan_wide squared_distance = hdbscan_wide_zero;

        for (std::size_t d = 0; d < samples.D; ++d) {
            const double* const dimension = samples.dimension(d);
            const auto x = eve::load[ignore](eve::as_aligned(dimension + n));
            const hdbscan_wide reference(dimension[reference_row]);
            const auto difference = x - reference;
            squared_distance = eve::fma(difference, difference, squared_distance);
        }

        eve::store[ignore](
            eve::max(squared_distance, hdbscan_wide_zero),
            row_out + n
        );
    }
}

inline void squared_euclidean_distance_matrix_and_core_distances(
    hdbscan_dynamic_samples_view samples,
    hdbscan_aligned_real_vector& distances,
    hdbscan_aligned_real_vector& core,
    std::size_t min_samples
) {
    distance_matrix_and_core_distances_common(
        samples.N,
        distances,
        core,
        min_samples,
        [&](std::size_t row, double* row_out) {
            fill_dynamic_hdbscan_squared_distance_row(samples, row, row_out);
        }
    );
}
