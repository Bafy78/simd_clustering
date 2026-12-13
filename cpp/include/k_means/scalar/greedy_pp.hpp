#pragma once

/// Greedy K-Means++ seeding written as plain C++ loops over the runtime-D layout, without SIMD
/// types. Each sample is read once for a tile of trial candidates, as in the EVE dynamic-D
/// version, and is the regular baseline of the SIMD versions.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <span>
#include <stdexcept>

#include "../dynamic_d/greedy_pp.hpp"

template<std::size_t LOCAL_TRIAL_TILE = dynamic_kmeans_pp_default_local_trial_tile>
struct scalar_kmeans_pp_backend {
    using centroids_type = centroids_storage;

    static constexpr std::size_t local_trial_tile_size = LOCAL_TRIAL_TILE;

    samples_soa_view samples;
    aligned_float_vector candidate_pack;

    explicit scalar_kmeans_pp_backend(samples_soa_view samples_)
        : samples(samples_),
          candidate_pack(
              checked_size_product({samples_.D, LOCAL_TRIAL_TILE}, "K-Means++ candidate pack")
          ) {
        if (samples.D == 0) {
            throw std::runtime_error("Scalar K-Means++ dimension count must be positive");
        }
    }

    std::size_t N() const {
        return samples.N;
    }

    centroids_type make_centroids(std::size_t K) const {
        centroids_type centroids(samples.D);
        centroids.resize(K);
        return centroids;
    }

    void set_centroid_from_sample(centroids_type& centroids, std::size_t k, std::size_t n) const {
        write_dynamic_centroid_from_sample(samples, n, centroids, k);
    }

    void update_min_distances(
        std::span<float> min_sq_dist,
        const centroids_type& centroids,
        std::size_t centroid_k
    ) const {
        const float* centroid = centroids.row_major.data() + centroid_k * samples.D;

        for (std::size_t n = 0; n < samples.N; ++n) {
            float dist_sq = 0.0f;

            for (std::size_t d = 0; d < samples.D; ++d) {
                const float diff = samples.dimension(d)[n] - centroid[d];
                dist_sq = std::fma(diff, diff, dist_sq);
            }

            min_sq_dist[n] = std::min(min_sq_dist[n], dist_sq);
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

        std::array<float, LOCAL_TRIAL_TILE> costs{};

        for (std::size_t n = 0; n < samples.N; ++n) {
            for (std::size_t t = 0; t < trial_count; ++t) {
                float dist_sq = 0.0f;

                for (std::size_t d = 0; d < samples.D; ++d) {
                    const float diff =
                        samples.dimension(d)[n] - candidate_pack[d * LOCAL_TRIAL_TILE + t];
                    dist_sq = std::fma(diff, diff, dist_sq);
                }

                costs[t] += std::min(min_sq_dist[n], dist_sq);
            }
        }

        for (std::size_t t = 0; t < trial_count; ++t) {
            trial_costs[t] = costs[t];
        }
    }
};

template<std::size_t LOCAL_TRIAL_TILE = dynamic_kmeans_pp_default_local_trial_tile>
centroids_storage greedy_kmeans_pp_init_scalar(
    samples_soa_view samples,
    int K,
    int num_local_trials = 0,
    unsigned int seed = std::random_device{}()
) {
    scalar_kmeans_pp_backend<LOCAL_TRIAL_TILE> backend{samples};

    return kmeans_pp::greedy_kmeans_pp_core(backend, K, num_local_trials, seed);
}
