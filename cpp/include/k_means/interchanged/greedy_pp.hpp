#pragma once

/// Greedy K-Means++ seeding written as plain C++ loops whose distance computations run over the
/// samples in their innermost loop, block by block. A candidate cost has one partial sum for each
/// position in a block, so the compiler can vectorize it without reordering a sum of floats.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <span>

#include "../scalar/greedy_pp.hpp"
#include "lloyd.hpp"

template<std::size_t LOCAL_TRIAL_TILE = dynamic_kmeans_pp_default_local_trial_tile>
struct interchanged_kmeans_pp_backend : scalar_kmeans_pp_backend<LOCAL_TRIAL_TILE> {
    using base = scalar_kmeans_pp_backend<LOCAL_TRIAL_TILE>;
    using base::base;
    using base::candidate_pack;
    using base::samples;
    using typename base::centroids_type;

    static constexpr std::size_t block = interchanged_sample_block;

    void update_min_distances(
        std::span<float> min_sq_dist,
        const centroids_type& centroids,
        std::size_t centroid_k
    ) const {
        const float* centroid = centroids.row_major.data() + centroid_k * samples.D;

        for (std::size_t begin = 0; begin < samples.N; begin += block) {
            const std::size_t size = std::min(block, samples.N - begin);
            const std::array<float, block> dist_sq = squared_distances(begin, size, centroid, 1);

            for (std::size_t i = 0; i < size; ++i) {
                min_sq_dist[begin + i] = std::min(min_sq_dist[begin + i], dist_sq[i]);
            }
        }
    }

    void evaluate_candidate_costs(
        std::span<const float> min_sq_dist,
        std::span<const std::size_t> candidate_indices,
        std::span<float> trial_costs
    ) {
        pack_dynamic_kmeans_pp_candidate_tile<LOCAL_TRIAL_TILE>(
            samples,
            candidate_indices,
            candidate_pack
        );

        const std::size_t trial_count = candidate_indices.size();

        std::array<std::array<float, block>, LOCAL_TRIAL_TILE> partial_costs{};

        for (std::size_t begin = 0; begin < samples.N; begin += block) {
            const std::size_t size = std::min(block, samples.N - begin);

            for (std::size_t t = 0; t < trial_count; ++t) {
                const std::array<float, block> dist_sq =
                    squared_distances(begin, size, candidate_pack.data() + t, LOCAL_TRIAL_TILE);

                for (std::size_t i = 0; i < size; ++i) {
                    partial_costs[t][i] += std::min(min_sq_dist[begin + i], dist_sq[i]);
                }
            }
        }

        for (std::size_t t = 0; t < trial_count; ++t) {
            float cost = 0.0f;

            for (float partial_cost : partial_costs[t]) {
                cost += partial_cost;
            }

            trial_costs[t] = cost;
        }
    }

private:
    std::array<float, block> squared_distances(
        std::size_t begin,
        std::size_t size,
        const float* point,
        std::size_t stride
    ) const {
        std::array<float, block> dist_sq{};

        for (std::size_t d = 0; d < samples.D; ++d) {
            const float* x = samples.dimension(d) + begin;
            const float coordinate = point[d * stride];

            for (std::size_t i = 0; i < size; ++i) {
                const float diff = x[i] - coordinate;
                dist_sq[i] = std::fma(diff, diff, dist_sq[i]);
            }
        }

        return dist_sq;
    }
};

template<std::size_t LOCAL_TRIAL_TILE = dynamic_kmeans_pp_default_local_trial_tile>
centroids_storage greedy_kmeans_pp_init_interchanged(
    samples_soa_view samples,
    int K,
    int num_local_trials = 0,
    unsigned int seed = std::random_device{}()
) {
    interchanged_kmeans_pp_backend<LOCAL_TRIAL_TILE> backend{samples};

    return kmeans_pp::greedy_kmeans_pp_core(backend, K, num_local_trials, seed);
}
