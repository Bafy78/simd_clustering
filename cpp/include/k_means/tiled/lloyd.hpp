#pragma once

/// Lloyd's K-Means written as plain C++ loops with the tiles of the EVE dynamic-D version: a group
/// of samples is scored against K_TILE centroids before the next ones. Every loop over a group has
/// a constant length and no sum across it, so the compiler can vectorize the whole fit, except the
/// centroid update, which all the runtime-D versions share.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

#include "../dynamic_d/backend.hpp"

/// Call f(i) for each position i in a group. g++ 14 unrolls a loop of at most 16 iterations before
/// it tries to vectorize it, and leaves scalar code. The pragma prevents this. On a longer loop, it
/// would leave the sums in memory between two dimensions.
template<std::size_t GROUP_SAMPLES, class F>
inline void for_each_in_group(F f) {
    if constexpr (GROUP_SAMPLES <= 16) {
#pragma GCC unroll 1
        for (std::size_t i = 0; i < GROUP_SAMPLES; ++i) {
            f(i);
        }
    } else {
        for (std::size_t i = 0; i < GROUP_SAMPLES; ++i) {
            f(i);
        }
    }
}

template<std::size_t K_COUNT, std::size_t GROUP_SAMPLES, std::size_t K_TILE>
inline void score_centroid_tile(
    samples_soa_view samples,
    const micro_gemm_assignment_layout<K_TILE>& layout,
    std::size_t n,
    std::size_t k0,
    std::array<float, GROUP_SAMPLES>& best_dist,
    std::array<int, GROUP_SAMPLES>& best_k
) {
    std::array<std::array<float, GROUP_SAMPLES>, K_COUNT> scores;

    for (std::size_t t = 0; t < K_COUNT; ++t) {
        scores[t].fill(layout.centroid_norm_sq[k0 + t]);
    }

    for (std::size_t d = 0; d < samples.D; ++d) {
        const float* x = samples.dimension(d) + n;
        const float* coefficients = layout.tile_dimension_for_k0(k0, d);

        for (std::size_t t = 0; t < K_COUNT; ++t) {
            const float coefficient = coefficients[t];

            for_each_in_group<GROUP_SAMPLES>([&](std::size_t i) {
                scores[t][i] = std::fma(x[i], coefficient, scores[t][i]);
            });
        }
    }

    for (std::size_t t = 0; t < K_COUNT; ++t) {
        const int label = static_cast<int>(k0 + t);

        for_each_in_group<GROUP_SAMPLES>([&](std::size_t i) {
            const bool closer = scores[t][i] < best_dist[i];
            best_k[i] = closer ? label : best_k[i];
            best_dist[i] = closer ? scores[t][i] : best_dist[i];
        });
    }
}

template<std::size_t TAIL, std::size_t GROUP_SAMPLES, std::size_t K_TILE>
inline void score_centroid_tail(
    samples_soa_view samples,
    const micro_gemm_assignment_layout<K_TILE>& layout,
    std::size_t n,
    std::size_t k0,
    std::array<float, GROUP_SAMPLES>& best_dist,
    std::array<int, GROUP_SAMPLES>& best_k
) {
    if constexpr (TAIL > 0) {
        if (layout.K - k0 == TAIL) {
            score_centroid_tile<TAIL>(samples, layout, n, k0, best_dist, best_k);
        } else {
            score_centroid_tail<TAIL - 1>(samples, layout, n, k0, best_dist, best_k);
        }
    }
}

/// Assign the GROUP_SAMPLES samples that start at n, and return whether a label has changed.
template<std::size_t GROUP_SAMPLES, std::size_t K_TILE>
inline bool assign_tiled_sample_group(
    samples_soa_view samples,
    const micro_gemm_assignment_layout<K_TILE>& layout,
    std::size_t n,
    int* labels
) {
    std::array<float, GROUP_SAMPLES> best_dist;
    std::array<int, GROUP_SAMPLES> best_k;

    best_dist.fill(std::numeric_limits<float>::max());
    best_k.fill(0);

    std::size_t k0 = 0;

    for (; k0 + K_TILE <= layout.K; k0 += K_TILE) {
        score_centroid_tile<K_TILE>(samples, layout, n, k0, best_dist, best_k);
    }

    score_centroid_tail<K_TILE - 1>(samples, layout, n, k0, best_dist, best_k);

    int changed = 0;

    for_each_in_group<GROUP_SAMPLES>([&](std::size_t i) {
        changed |= labels[i] ^ best_k[i];
        labels[i] = best_k[i];
    });

    return changed != 0;
}

template<std::size_t GROUP_SAMPLES, std::size_t K_TILE>
bool assign_samples_to_centroids_tiled(
    samples_soa_view samples,
    const micro_gemm_assignment_layout<K_TILE>& layout,
    std::span<int> assignments
) {
    const std::size_t N = samples.N;

    bool changed = false;
    std::size_t n = 0;

    if (samples.D <= dynamic_max_streams) {
        for (; n + GROUP_SAMPLES <= N; n += GROUP_SAMPLES) {
            changed |= assign_tiled_sample_group<GROUP_SAMPLES>(
                samples, layout, n, assignments.data() + n);
        }
    } else {
        packed_sample_block<GROUP_SAMPLES> block(samples.D);

        while (n + GROUP_SAMPLES <= N) {
            const std::size_t groups = block.pack(samples, n);

            for (std::size_t g = 0; g < groups; ++g, n += GROUP_SAMPLES) {
                changed |= assign_tiled_sample_group<GROUP_SAMPLES>(
                    block.group(g), layout, 0, assignments.data() + n);
            }
        }
    }

    for (; n < N; ++n) {
        changed |= assign_tiled_sample_group<1>(samples, layout, n, assignments.data() + n);
    }

    return changed;
}

template<std::size_t GROUP_SAMPLES, std::size_t K_TILE>
struct tiled_assignment_backend : micro_gemm_assignment_backend<1, K_TILE> {
    using micro_gemm_assignment_backend<1, K_TILE>::layout;

    void assign(samples_soa_view samples, std::span<int> assignments) const {
        (void)assign_samples_to_centroids_tiled<GROUP_SAMPLES>(samples, layout, assignments);
    }

    bool assign_and_check_changed(samples_soa_view samples, std::span<int> assignments) const {
        return assign_samples_to_centroids_tiled<GROUP_SAMPLES>(samples, layout, assignments);
    }
};

/// Sum of term(n) for n in [0, N), with one partial sum for each position in a group.
template<std::size_t GROUP_SAMPLES, class Term>
inline float sum_by_groups(std::size_t N, Term term) {
    std::array<float, GROUP_SAMPLES> partial_sums{};
    std::size_t n = 0;

    for (; n + GROUP_SAMPLES <= N; n += GROUP_SAMPLES) {
        for (std::size_t i = 0; i < GROUP_SAMPLES; ++i) {
            partial_sums[i] += term(n + i);
        }
    }

    float sum = 0.0f;

    for (float partial_sum : partial_sums) {
        sum += partial_sum;
    }

    for (; n < N; ++n) {
        sum += term(n);
    }

    return sum;
}

template<std::size_t GROUP_SAMPLES, std::size_t K_TILE>
struct tiled_kmeans_backend
    : dynamic_kmeans_backend<tiled_assignment_backend<GROUP_SAMPLES, K_TILE>> {
    using base = dynamic_kmeans_backend<tiled_assignment_backend<GROUP_SAMPLES, K_TILE>>;
    using base::base;
    using base::assignment_backend;
    using base::centroids;
    using base::dimension_mean;
    using base::original_samples;
    using base::samples;

    float center_samples_and_compute_scaled_tolerance(float tol) {
        const std::size_t N = samples.N;
        const std::size_t D = samples.D;

        float total_variance = 0.0f;

        for (std::size_t d = 0; d < D; ++d) {
            const float* src = original_samples.dimension(d);
            float* dst = samples.dimension(d);

            const float sum = sum_by_groups<GROUP_SAMPLES>(N, [=](std::size_t n) {
                return src[n];
            });
            const float mean = sum * (1.0f / static_cast<float>(N));

            dimension_mean[d] = mean;

            const float variance = sum_by_groups<GROUP_SAMPLES>(N, [=](std::size_t n) {
                const float centered = src[n] - mean;
                dst[n] = centered;
                return centered * centered;
            });

            total_variance += variance / static_cast<float>(N);
        }

        return tol * (total_variance / static_cast<float>(D));
    }

    float prepare_data_for_fit(float tol) {
        const float scaled_tol = center_samples_and_compute_scaled_tolerance(tol);

        this->subtract_dimension_mean_from_centroids();
        assignment_backend.on_centroids_changed(centroids);

        return scaled_tol;
    }
};

template<std::size_t GROUP_SAMPLES, std::size_t K_TILE>
aligned_int_vector k_means_tiled(
    samples_soa_view samples,
    centroids_storage& centroids,
    int& out_algorithm_iterations,
    int max_iterations = 300,
    float tol = 1e-4f
) {
    tiled_kmeans_backend<GROUP_SAMPLES, K_TILE> backend{samples, centroids, {}};

    return kmeans::k_means_core(backend, out_algorithm_iterations, max_iterations, tol);
}

template<std::size_t GROUP_SAMPLES, class Assignments>
double compute_tiled_lloyd_total_inertia(
    samples_soa_view samples,
    const centroids_storage& centroids,
    const Assignments& assignments
) {
    const float* rows = centroids.row_major.data();
    const int* labels = assignments.data();

    double total_inertia = 0.0;

    auto add_group = [&]<std::size_t GROUP>(std::size_t n, std::array<float, GROUP> dist) {
        std::array<const float*, GROUP> centroid;
        std::array<float, GROUP> coordinate;

        for (std::size_t i = 0; i < GROUP; ++i) {
            centroid[i] = rows + static_cast<std::size_t>(labels[n + i]) * samples.D;
        }

        for (std::size_t d = 0; d < samples.D; ++d) {
            const float* x = samples.dimension(d) + n;

            for (std::size_t i = 0; i < GROUP; ++i) {
                coordinate[i] = centroid[i][d];
            }

            for_each_in_group<GROUP>([&](std::size_t i) {
                const float diff = x[i] - coordinate[i];
                dist[i] = std::fma(diff, diff, dist[i]);
            });
        }

        for (float d : dist) {
            total_inertia += static_cast<double>(d);
        }
    };

    std::size_t n = 0;

    for (; n + GROUP_SAMPLES <= samples.N; n += GROUP_SAMPLES) {
        add_group(n, std::array<float, GROUP_SAMPLES>{});
    }

    for (; n < samples.N; ++n) {
        add_group(n, std::array<float, 1>{});
    }

    return total_inertia;
}
