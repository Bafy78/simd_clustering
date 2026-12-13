#pragma once

/// Lloyd's K-Means written as plain C++ loops over the runtime-D layout, without SIMD types.
/// It computes the score, the centroid update, and the stopping rule of the EVE dynamic-D
/// version, and is the regular baseline the SIMD versions are measured against.

#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

#include "../dynamic_d/backend.hpp"

struct scalar_assignment_layout {
    aligned_float_vector neg_two_c;
    aligned_float_vector centroid_norm_sq;

    std::size_t K = 0;
    std::size_t D = 0;

    void sync_from_row_major(const centroids_storage& centroids) {
        K = centroids.K;
        D = centroids.D;

        neg_two_c.resize(checked_size_product({K, D}, "Scalar centroid coefficients"));
        centroid_norm_sq.resize(K);

        for (std::size_t k = 0; k < K; ++k) {
            update_cluster_from_row_major(centroids, k);
        }
    }

    void update_cluster_from_row_major(const centroids_storage& centroids, std::size_t k) {
        const float c0 = centroids.row_major[k * D];
        neg_two_c[k * D] = -2.0f * c0;
        float norm = c0 * c0;

        for (std::size_t d = 1; d < D; ++d) {
            const float c = centroids.row_major[k * D + d];
            neg_two_c[k * D + d] = -2.0f * c;
            norm += c * c;
        }

        centroid_norm_sq[k] = norm;
    }
};

template<bool TrackChanges>
bool assign_samples_to_centroids_scalar(
    samples_soa_view samples,
    const scalar_assignment_layout& layout,
    std::span<int> assignments
) {
    const std::size_t N = samples.N;
    const std::size_t D = samples.D;
    const std::size_t K = layout.K;

    bool changed = false;

    for (std::size_t n = 0; n < N; ++n) {
        float best_dist = std::numeric_limits<float>::max();
        int best_k = 0;

        for (std::size_t k = 0; k < K; ++k) {
            const float* coefficients = layout.neg_two_c.data() + k * D;
            float score = layout.centroid_norm_sq[k];

            for (std::size_t d = 0; d < D; ++d) {
                score = std::fma(samples.dimension(d)[n], coefficients[d], score);
            }

            if (score < best_dist) {
                best_dist = score;
                best_k = static_cast<int>(k);
            }
        }

        if constexpr (TrackChanges) {
            changed = changed || assignments[n] != best_k;
        }

        assignments[n] = best_k;
    }

    return changed;
}

struct scalar_assignment_backend {
    scalar_assignment_layout layout;

    void on_centroids_changed(const centroids_storage& centroids) {
        layout.sync_from_row_major(centroids);
    }

    void on_centroids_changed_for_clusters(
        const centroids_storage& centroids,
        std::span<const int> dirty_clusters
    ) {
        if (dirty_clusters.size() * 2 > centroids.K) {
            on_centroids_changed(centroids);
            return;
        }

        for (int k : dirty_clusters) {
            layout.update_cluster_from_row_major(centroids, static_cast<std::size_t>(k));
        }
    }

    void assign(samples_soa_view samples, std::span<int> assignments) const {
        (void)assign_samples_to_centroids_scalar<false>(samples, layout, assignments);
    }

    bool assign_and_check_changed(samples_soa_view samples, std::span<int> assignments) const {
        return assign_samples_to_centroids_scalar<true>(samples, layout, assignments);
    }
};

template<class AssignmentBackend = scalar_assignment_backend>
struct scalar_kmeans_backend : dynamic_kmeans_backend<AssignmentBackend> {
    using base = dynamic_kmeans_backend<AssignmentBackend>;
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

            float sum = 0.0f;
            for (std::size_t n = 0; n < N; ++n) {
                sum += src[n];
            }

            const float mean = N == 0 ? 0.0f : sum * (1.0f / static_cast<float>(N));
            dimension_mean[d] = mean;

            float variance = 0.0f;
            for (std::size_t n = 0; n < N; ++n) {
                const float centered = src[n] - mean;
                dst[n] = centered;
                variance = std::fma(centered, centered, variance);
            }

            if (N != 0) {
                total_variance += variance / static_cast<float>(N);
            }
        }

        if (tol == 0.0f) return 0.0f;

        return tol * (total_variance / static_cast<float>(D));
    }

    float prepare_data_for_fit(float tol) {
        const float scaled_tol = center_samples_and_compute_scaled_tolerance(tol);

        this->subtract_dimension_mean_from_centroids();
        assignment_backend.on_centroids_changed(centroids);

        return scaled_tol;
    }
};

inline aligned_int_vector k_means_scalar(
    samples_soa_view samples,
    centroids_storage& centroids,
    int& out_algorithm_iterations,
    int max_iterations = 300,
    float tol = 1e-4f
) {
    scalar_kmeans_backend<> backend{samples, centroids, {}};

    return kmeans::k_means_core(backend, out_algorithm_iterations, max_iterations, tol);
}

template<class Assignments>
double compute_scalar_lloyd_total_inertia(
    samples_soa_view samples,
    const centroids_storage& centroids,
    const Assignments& assignments
) {
    double total_inertia = 0.0;

    for (std::size_t n = 0; n < samples.N; ++n) {
        const std::size_t k = static_cast<std::size_t>(assignments[n]);
        float dist = 0.0f;

        for (std::size_t d = 0; d < samples.D; ++d) {
            const float diff = samples.dimension(d)[n] - centroids.row(k, d);
            dist = std::fma(diff, diff, dist);
        }

        total_inertia += static_cast<double>(dist);
    }

    return total_inertia;
}
