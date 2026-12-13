#pragma once

/// Greedy K-Means++ seeding with the tiled candidate scoring of the EVE dynamic-D version,
/// written with std::experimental::simd at the lane count of eve::wide<float>.

#include <array>
#include <cstddef>
#include <random>
#include <span>
#include <stdexcept>

#include "../dynamic_d/greedy_pp.hpp"
#include "lloyd.hpp"

namespace std_simd_kmeans {

template<std::size_t K_COUNT, std::size_t LOCAL_TRIAL_TILE, std::size_t N_VECTORS>
KMEANS_STDSIMD_KERNEL inline void evaluate_candidate_tile_full_vectors(
    samples_soa_view samples,
    std::span<const float> min_sq_dist,
    std::span<const float> candidate_pack,
    std::size_t n,
    std::array<simd_f, LOCAL_TRIAL_TILE>& cost_accumulators
) {
    std::array<std::array<simd_f, K_COUNT>, N_VECTORS> dist_sq;

    for (std::size_t v = 0; v < N_VECTORS; ++v) {
        for (std::size_t t = 0; t < K_COUNT; ++t) {
            dist_sq[v][t] = simd_f(0.0f);
        }
    }

    for (std::size_t d = 0; d < samples.D; ++d) {
        const float* sample_dimension = samples.dimension(d);

        std::array<simd_f, N_VECTORS> x;

        for (std::size_t v = 0; v < N_VECTORS; ++v) {
            x[v] = load_samples(sample_dimension + n + v * cardinal);
        }

        for (std::size_t t = 0; t < K_COUNT; ++t) {
            const simd_f c(candidate_pack[d * LOCAL_TRIAL_TILE + t]);

            for (std::size_t v = 0; v < N_VECTORS; ++v) {
                const simd_f diff = x[v] - c;
                dist_sq[v][t] = stdx::fma(diff, diff, dist_sq[v][t]);
            }
        }
    }

    std::array<simd_f, N_VECTORS> current_min_dist;

    for (std::size_t v = 0; v < N_VECTORS; ++v) {
        current_min_dist[v] = load_samples(min_sq_dist.data() + n + v * cardinal);
    }

    for (std::size_t t = 0; t < K_COUNT; ++t) {
        for (std::size_t v = 0; v < N_VECTORS; ++v) {
            cost_accumulators[t] += stdx::min(current_min_dist[v], dist_sq[v][t]);
        }
    }
}

template<std::size_t K_COUNT, std::size_t LOCAL_TRIAL_TILE>
KMEANS_STDSIMD_KERNEL inline void evaluate_candidate_tile_one_vector(
    samples_soa_view samples,
    std::span<const float> min_sq_dist,
    std::span<const float> candidate_pack,
    std::size_t n,
    std::size_t valid,
    std::array<simd_f, LOCAL_TRIAL_TILE>& cost_accumulators
) {
    const mask_f valid_lanes = first_lanes(valid);

    std::array<simd_f, K_COUNT> dist_sq;

    for (std::size_t t = 0; t < K_COUNT; ++t) {
        dist_sq[t] = simd_f(0.0f);
    }

    for (std::size_t d = 0; d < samples.D; ++d) {
        const simd_f x = load_samples(samples.dimension(d) + n, valid_lanes);

        for (std::size_t t = 0; t < K_COUNT; ++t) {
            const simd_f diff = x - simd_f(candidate_pack[d * LOCAL_TRIAL_TILE + t]);
            dist_sq[t] = stdx::fma(diff, diff, dist_sq[t]);
        }
    }

    const simd_f current_min_dist = load_samples(min_sq_dist.data() + n, valid_lanes);

    for (std::size_t t = 0; t < K_COUNT; ++t) {
        simd_f trial_min = stdx::min(current_min_dist, dist_sq[t]);
        stdx::where(!valid_lanes, trial_min) = 0.0f;
        cost_accumulators[t] += trial_min;
    }
}

template<std::size_t K_COUNT, std::size_t LOCAL_TRIAL_TILE, std::size_t N_VECTORS>
inline void evaluate_candidate_tile_costs(
    samples_soa_view samples,
    std::span<const float> min_sq_dist,
    std::span<const float> candidate_pack,
    std::span<float> trial_costs
) {
    static_assert(K_COUNT > 0);
    static_assert(K_COUNT <= LOCAL_TRIAL_TILE);

    constexpr std::size_t group_samples = N_VECTORS * cardinal;

    std::array<simd_f, LOCAL_TRIAL_TILE> cost_accumulators;

    for (std::size_t t = 0; t < K_COUNT; ++t) {
        cost_accumulators[t] = simd_f(0.0f);
    }

    const std::size_t N = samples.N;
    std::size_t n = 0;

    for (; n + group_samples <= N; n += group_samples) {
        evaluate_candidate_tile_full_vectors<K_COUNT, LOCAL_TRIAL_TILE, N_VECTORS>(
            samples, min_sq_dist, candidate_pack, n, cost_accumulators
        );
    }

    for (; n < N; n += cardinal) {
        evaluate_candidate_tile_one_vector<K_COUNT, LOCAL_TRIAL_TILE>(
            samples, min_sq_dist, candidate_pack, n, std::min(cardinal, N - n), cost_accumulators
        );
    }

    for (std::size_t t = 0; t < K_COUNT; ++t) {
        trial_costs[t] = stdx::reduce(cost_accumulators[t]);
    }
}

template<std::size_t TAIL, std::size_t LOCAL_TRIAL_TILE, std::size_t N_VECTORS>
inline void evaluate_candidate_tile_tail(
    samples_soa_view samples,
    std::span<const float> min_sq_dist,
    std::span<const float> candidate_pack,
    std::span<float> trial_costs,
    std::size_t remaining
) {
    if (remaining == TAIL) {
        evaluate_candidate_tile_costs<TAIL, LOCAL_TRIAL_TILE, N_VECTORS>(
            samples, min_sq_dist, candidate_pack, trial_costs
        );
    } else if constexpr (TAIL > 1) {
        evaluate_candidate_tile_tail<TAIL - 1, LOCAL_TRIAL_TILE, N_VECTORS>(
            samples, min_sq_dist, candidate_pack, trial_costs, remaining
        );
    }
}

KMEANS_STDSIMD_KERNEL inline void update_min_distances(
    samples_soa_view samples,
    std::span<float> min_sq_dist,
    const float* new_centroid
) {
    const std::size_t N = samples.N;

    for (std::size_t n = 0; n < N; n += cardinal) {
        const std::size_t valid = std::min(cardinal, N - n);
        const mask_f valid_lanes = first_lanes(valid);

        simd_f dist_sq(0.0f);

        for (std::size_t d = 0; d < samples.D; ++d) {
            const simd_f x = valid == cardinal
                ? load_samples(samples.dimension(d) + n)
                : load_samples(samples.dimension(d) + n, valid_lanes);
            const simd_f diff = x - simd_f(new_centroid[d]);
            dist_sq = stdx::fma(diff, diff, dist_sq);
        }

        float* min_ptr = min_sq_dist.data() + n;

        if (valid == cardinal) {
            const simd_f new_min = stdx::min(load_samples(min_ptr), dist_sq);
            new_min.copy_to(min_ptr, stdx::vector_aligned);
        } else {
            const simd_f new_min = stdx::min(load_samples(min_ptr, valid_lanes), dist_sq);
            stdx::where(valid_lanes, new_min).copy_to(min_ptr, stdx::vector_aligned);
        }
    }
}

template<
    std::size_t N_VECTORS = dynamic_kmeans_pp_default_n_vectors,
    std::size_t LOCAL_TRIAL_TILE = dynamic_kmeans_pp_default_local_trial_tile
>
struct kmeans_pp_backend {
    using centroids_type = centroids_storage;

    static constexpr std::size_t local_trial_tile_size = LOCAL_TRIAL_TILE;

    samples_soa_view samples;
    aligned_float_vector candidate_pack;

    explicit kmeans_pp_backend(samples_soa_view samples_)
        : samples(samples_),
          candidate_pack(
              checked_size_product({samples_.D, LOCAL_TRIAL_TILE}, "K-Means++ candidate pack")
          ) {
        if (samples.D == 0) {
            throw std::runtime_error("std::simd K-Means++ dimension count must be positive");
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
        std_simd_kmeans::update_min_distances(
            samples,
            min_sq_dist,
            centroids.row_major.data() + centroid_k * samples.D
        );
    }

    void evaluate_candidate_costs(
        std::span<const float> min_sq_dist,
        std::span<const std::size_t> candidate_indices,
        std::span<float> trial_costs
    ) {
        static_assert(N_VECTORS > 0);
        static_assert(LOCAL_TRIAL_TILE > 0);

        pack_dynamic_kmeans_pp_candidate_tile<LOCAL_TRIAL_TILE>(
            samples,
            candidate_indices,
            candidate_pack
        );

        if (candidate_indices.size() == LOCAL_TRIAL_TILE) {
            evaluate_candidate_tile_costs<LOCAL_TRIAL_TILE, LOCAL_TRIAL_TILE, N_VECTORS>(
                samples, min_sq_dist, candidate_pack, trial_costs
            );
        } else if constexpr (LOCAL_TRIAL_TILE > 1) {
            evaluate_candidate_tile_tail<LOCAL_TRIAL_TILE - 1, LOCAL_TRIAL_TILE, N_VECTORS>(
                samples, min_sq_dist, candidate_pack, trial_costs, candidate_indices.size()
            );
        }
    }
};

template<
    std::size_t N_VECTORS = dynamic_kmeans_pp_default_n_vectors,
    std::size_t LOCAL_TRIAL_TILE = dynamic_kmeans_pp_default_local_trial_tile
>
centroids_storage greedy_kmeans_pp_init(
    samples_soa_view samples,
    int K,
    int num_local_trials = 0,
    unsigned int seed = std::random_device{}()
) {
    kmeans_pp_backend<N_VECTORS, LOCAL_TRIAL_TILE> backend{samples};

    return kmeans_pp::greedy_kmeans_pp_core(backend, K, num_local_trials, seed);
}

} // namespace std_simd_kmeans
