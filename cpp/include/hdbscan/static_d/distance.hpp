#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

#include <eve/module/algo.hpp>
#include <eve/module/core.hpp>
#include <eve/module/math.hpp>

#include "../core_distance.hpp"
#include "types.hpp"

template<typename SimdSample, typename ScalarSample>
hdbscan_wide squared_euclidean_distance_to_sample(
    const SimdSample& samples,
    const ScalarSample& reference
) {
    auto squared_distance = hdbscan_wide_zero;

    kumi::for_each(
        [&](auto x, auto reference_x) {
            const auto diff = x - hdbscan_wide(reference_x);
            squared_distance = eve::fma(diff, diff, squared_distance);
        },
        samples,
        reference
    );

    return eve::max(squared_distance, hdbscan_wide_zero);
}

template<std::size_t Dim>
void check_hdbscan_aos_size(std::span<const double> aos, std::size_t rows, const char* label) {
    if (aos.size() != rows * Dim) {
        throw std::runtime_error(std::string(label) + " AoS buffer has unexpected size");
    }
}

template<std::size_t Dim>
void copy_aos_to_hdbscan_samples(
    std::span<const double> aos,
    std::size_t N,
    hdbscan_static_samples_soa_vector<Dim>& samples
) {
    check_hdbscan_aos_size<Dim>(aos, N, "HDBSCAN samples");

    for (std::size_t n = 0; n < N; ++n) {
        hdbscan_static_sample_type<Dim> sample;

        kumi::for_each_index(
            [&](auto index, auto& element) {
                element = aos[n * Dim + index];
            },
            sample
        );

        samples.set(n, sample);
    }
}

template<std::size_t Dim>
void squared_euclidean_distance_matrix(
    const hdbscan_static_samples_soa_vector<Dim>& samples,
    hdbscan_aligned_real_vector& distances
) {
    const std::size_t N = samples.size();
    const std::size_t matrix_size = N * N;
    if (distances.size() != matrix_size) {
        distances.resize(matrix_size);
    }

    for (std::size_t row = 0; row < N; ++row) {
        const auto reference = samples.get(row);
        auto* row_out = distances.data() + row * N;
        auto row_out_range = eve::algo::as_range(row_out, row_out + N);
        auto zipped = eve::views::zip(samples, row_out_range);

        eve::algo::for_each[eve::algo::force_cardinal<hdbscan_cardinal{}()>](
            zipped,
            [&](eve::algo::iterator auto it, eve::relative_conditional_expr auto ignore) {
                auto [sample_it, out_it] = it;
                const auto sample = eve::load[ignore](sample_it);
                const auto distance = squared_euclidean_distance_to_sample(sample, reference);
                eve::store[ignore](distance, out_it);
            }
        );

        // Keep the diagonal exactly zero even if fma details change later.
        row_out[row] = 0.0;
    }
}

template<std::size_t Dim>
void squared_euclidean_distance_matrix_and_core_distances(
    const hdbscan_static_samples_soa_vector<Dim>& samples,
    hdbscan_aligned_real_vector& distances,
    hdbscan_aligned_real_vector& core,
    std::size_t min_samples
) {
    const std::size_t N = samples.size();
    distance_matrix_and_core_distances_common(
        N,
        distances,
        core,
        min_samples,
        [&](std::size_t row, double* row_out) {
            const auto reference = samples.get(row);
            auto row_out_range = eve::algo::as_range(row_out, row_out + N);

            eve::algo::transform_to
            [eve::algo::force_cardinal<hdbscan_cardinal{}()>]
            [eve::algo::no_unrolling](
                samples,
                row_out_range,
                [reference](const auto& sample) {
                    return squared_euclidean_distance_to_sample(sample, reference);
                }
            );
        }
    );
}
