#pragma once

/// Lloyd's K-Means written as plain C++ loops whose assignment step runs over the samples in its
/// innermost loop, block by block. The compiler can vectorize this order without reordering a sum
/// of floats. The rest of the fit is that of the regular version.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

#include "../scalar/lloyd.hpp"

inline constexpr std::size_t interchanged_sample_block = 256;

template<bool TrackChanges>
bool assign_samples_to_centroids_interchanged(
    samples_soa_view samples,
    const scalar_assignment_layout& layout,
    std::span<int> assignments
) {
    constexpr std::size_t block = interchanged_sample_block;

    const std::size_t N = samples.N;
    const std::size_t D = samples.D;
    const std::size_t K = layout.K;

    std::array<float, block> score;
    std::array<float, block> best_dist;
    std::array<int, block> best_k;

    int changed = 0;

    for (std::size_t begin = 0; begin < N; begin += block) {
        const std::size_t size = std::min(block, N - begin);

        best_dist.fill(std::numeric_limits<float>::max());
        best_k.fill(0);

        for (std::size_t k = 0; k < K; ++k) {
            const float* coefficients = layout.neg_two_c.data() + k * D;

            score.fill(layout.centroid_norm_sq[k]);

            for (std::size_t d = 0; d < D; ++d) {
                const float* x = samples.dimension(d) + begin;
                const float coefficient = coefficients[d];

                for (std::size_t i = 0; i < size; ++i) {
                    score[i] = std::fma(x[i], coefficient, score[i]);
                }
            }

            const int label = static_cast<int>(k);

            for (std::size_t i = 0; i < size; ++i) {
                const bool closer = score[i] < best_dist[i];
                best_k[i] = closer ? label : best_k[i];
                best_dist[i] = closer ? score[i] : best_dist[i];
            }
        }

        int* labels = assignments.data() + begin;

        for (std::size_t i = 0; i < size; ++i) {
            if constexpr (TrackChanges) {
                changed |= labels[i] ^ best_k[i];
            }

            labels[i] = best_k[i];
        }
    }

    return changed != 0;
}

struct interchanged_assignment_backend : scalar_assignment_backend {
    void assign(samples_soa_view samples, std::span<int> assignments) const {
        (void)assign_samples_to_centroids_interchanged<false>(samples, layout, assignments);
    }

    bool assign_and_check_changed(samples_soa_view samples, std::span<int> assignments) const {
        return assign_samples_to_centroids_interchanged<true>(samples, layout, assignments);
    }
};

inline aligned_int_vector k_means_interchanged(
    samples_soa_view samples,
    centroids_storage& centroids,
    int& out_algorithm_iterations,
    int max_iterations = 300,
    float tol = 1e-4f
) {
    scalar_kmeans_backend<interchanged_assignment_backend> backend{samples, centroids, {}};

    return kmeans::k_means_core(backend, out_algorithm_iterations, max_iterations, tol);
}
