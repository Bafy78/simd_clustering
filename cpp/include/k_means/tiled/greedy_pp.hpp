#pragma once

/// Greedy K-Means++ seeding written as plain C++ loops with the tiles and the memory traversal of
/// the EVE dynamic-D version: the distances of a group of samples to all the trial candidates are
/// computed together. A candidate cost has one partial sum for each position in a group, so the
/// compiler can vectorize it without reordering a sum of floats.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <span>

#include "../scalar/greedy_pp.hpp"
#include "lloyd.hpp"

template<std::size_t GROUP_SAMPLES, std::size_t LOCAL_TRIAL_TILE>
struct tiled_kmeans_pp_backend : scalar_kmeans_pp_backend<LOCAL_TRIAL_TILE> {
    using base = scalar_kmeans_pp_backend<LOCAL_TRIAL_TILE>;
    using base::base;
    using base::candidate_pack;
    using base::samples;
    using typename base::centroids_type;

    /// The update has a single point, and uses groups twice as long, as the EVE version does.
    static constexpr std::size_t update_group_samples = 2 * GROUP_SAMPLES;

    void update_min_distances(
        std::span<float> min_sq_dist,
        const centroids_type& centroids,
        std::size_t centroid_k
    ) const {
        const float* centroid = centroids.row_major.data() + centroid_k * samples.D;

        auto store_min = [&]<std::size_t GROUP>(
            std::size_t n,
            const std::array<std::array<float, GROUP>, 1>& dist_sq
        ) {
            float* min_dist = min_sq_dist.data() + n;

            for_each_in_group<GROUP>([&](std::size_t i) {
                min_dist[i] = std::min(min_dist[i], dist_sq[0][i]);
            });
        };

        const std::size_t end =
            visit_distances<1, 1, update_group_samples>(0, centroid, store_min);
        visit_distances<1, 1, 1>(end, centroid, store_min);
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

        evaluate_tile<LOCAL_TRIAL_TILE>(min_sq_dist, candidate_indices.size(), trial_costs);
    }

private:
    template<std::size_t K_COUNT>
    void evaluate_tile(
        std::span<const float> min_sq_dist,
        std::size_t trial_count,
        std::span<float> trial_costs
    ) const {
        if constexpr (K_COUNT > 1) {
            if (trial_count < K_COUNT) {
                evaluate_tile<K_COUNT - 1>(min_sq_dist, trial_count, trial_costs);
                return;
            }
        }

        std::array<std::array<float, GROUP_SAMPLES>, K_COUNT> partial_costs{};

        /// The minimum is a comparison, since std::min gives slower code with g++ 14.
        auto add_costs = [&]<std::size_t GROUP>(
            std::size_t n,
            const std::array<std::array<float, GROUP>, K_COUNT>& dist_sq
        ) {
            const float* min_dist = min_sq_dist.data() + n;

            for (std::size_t t = 0; t < K_COUNT; ++t) {
                for_each_in_group<GROUP>([&](std::size_t i) {
                    const float previous = min_dist[i];
                    const float candidate = dist_sq[t][i];
                    partial_costs[t][i] += previous < candidate ? previous : candidate;
                });
            }
        };

        const float* points = candidate_pack.data();
        const std::size_t end =
            visit_distances<K_COUNT, LOCAL_TRIAL_TILE, GROUP_SAMPLES>(0, points, add_costs);
        visit_distances<K_COUNT, LOCAL_TRIAL_TILE, 1>(end, points, add_costs);

        for (std::size_t t = 0; t < K_COUNT; ++t) {
            float cost = 0.0f;

            for (float partial_cost : partial_costs[t]) {
                cost += partial_cost;
            }

            trial_costs[t] = cost;
        }
    }

    /// Compute the squared distances of each group of GROUP samples from first on to the first
    /// K_COUNT points of a pack stored as points[d][t], with POINT_TILE points. finish(n, dist_sq)
    /// reads them, and the function returns the first sample after the full groups.
    template<std::size_t K_COUNT, std::size_t POINT_TILE, std::size_t GROUP, class Finish>
    std::size_t visit_distances(std::size_t first, const float* points, Finish finish) const {
        using distances = std::array<std::array<float, GROUP>, K_COUNT>;

        auto start = [](std::size_t, distances& dist_sq) {
            for (auto& point_dist_sq : dist_sq) {
                point_dist_sq.fill(0.0f);
            }
        };

        auto add_dimension = [&](std::size_t n, std::size_t d, distances& dist_sq) {
            const float* x = samples.dimension(d) + first + n;

            for (std::size_t t = 0; t < K_COUNT; ++t) {
                const float coordinate = points[d * POINT_TILE + t];

                for_each_in_group<GROUP>([&](std::size_t i) {
                    const float diff = x[i] - coordinate;
                    dist_sq[t][i] = std::fma(diff, diff, dist_sq[t][i]);
                });
            }
        };

        return first + visit_dynamic_sample_groups<GROUP, distances>(
            samples.N - first,
            samples.D,
            start,
            add_dimension,
            [&](std::size_t n, const distances& dist_sq) { finish(first + n, dist_sq); }
        );
    }
};

template<std::size_t GROUP_SAMPLES, std::size_t LOCAL_TRIAL_TILE>
centroids_storage greedy_kmeans_pp_init_tiled(
    samples_soa_view samples,
    int K,
    int num_local_trials = 0,
    unsigned int seed = std::random_device{}()
) {
    tiled_kmeans_pp_backend<GROUP_SAMPLES, LOCAL_TRIAL_TILE> backend{samples};

    return kmeans_pp::greedy_kmeans_pp_core(backend, K, num_local_trials, seed);
}
