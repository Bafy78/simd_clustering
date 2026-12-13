#pragma once

/// Lloyd's K-Means with the micro-GEMM assignment of the EVE dynamic-D version, written with
/// the SIMD types of the C++ Parallelism TS v2 (std::experimental::simd). The vectors have the
/// lane count of eve::wide<float>, so both libraries run at the same width on the same layout.
/// Defining KMEANS_STDSIMD_FLATTEN marks the kernels [[gnu::flatten]], which inlines every call
/// they make, the operations of std::experimental::simd included.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

#include <experimental/simd>

#include "../dynamic_d/backend.hpp"

#if defined(KMEANS_STDSIMD_FLATTEN)
#define KMEANS_STDSIMD_KERNEL [[gnu::flatten]]
#else
#define KMEANS_STDSIMD_KERNEL
#endif

namespace std_simd_kmeans {

namespace stdx = std::experimental;

using simd_f = stdx::simd<float, stdx::simd_abi::deduce_t<float, simd_cardinal()>>;
using simd_i = stdx::rebind_simd_t<int, simd_f>;
using mask_f = typename simd_f::mask_type;

inline constexpr std::size_t cardinal = simd_f::size();

static_assert(cardinal == simd_cardinal());

inline mask_f first_lanes(std::size_t valid) {
    const simd_f lane([](auto i) { return static_cast<float>(i); });
    return lane < static_cast<float>(valid);
}

inline simd_f load_samples(const float* p) {
    return simd_f(p, stdx::vector_aligned);
}

inline simd_f load_samples(const float* p, mask_f valid) {
    simd_f x(0.0f);
    stdx::where(valid, x).copy_from(p, stdx::vector_aligned);
    return x;
}

inline void update_best_centroid(simd_f dist, std::size_t k, simd_f& best_dist, simd_f& best_k) {
    const mask_f closer = dist < best_dist;
    best_dist = stdx::min(best_dist, dist);
    stdx::where(closer, best_k) = static_cast<float>(k);
}

template<std::size_t K_COUNT, std::size_t K_TILE, std::size_t N_VECTORS>
KMEANS_STDSIMD_KERNEL inline void process_centroid_tile_full_vectors(
    samples_soa_view samples,
    const micro_gemm_assignment_layout<K_TILE>& layout,
    std::size_t n,
    std::size_t k0,
    std::array<simd_f, N_VECTORS>& best_dist,
    std::array<simd_f, N_VECTORS>& best_k
) {
    std::array<std::array<simd_f, K_COUNT>, N_VECTORS> scores;

    for (std::size_t v = 0; v < N_VECTORS; ++v) {
        for (std::size_t t = 0; t < K_COUNT; ++t) {
            scores[v][t] = simd_f(layout.centroid_norm_sq[k0 + t]);
        }
    }

    for (std::size_t d = 0; d < samples.D; ++d) {
        const float* sample_dimension = samples.dimension(d);
        const float* centroid_tile_dimension = layout.tile_dimension_for_k0(k0, d);

        std::array<simd_f, N_VECTORS> x;

        for (std::size_t v = 0; v < N_VECTORS; ++v) {
            x[v] = load_samples(sample_dimension + n + v * cardinal);
        }

        for (std::size_t t = 0; t < K_COUNT; ++t) {
            const simd_f neg_two_c(centroid_tile_dimension[t]);

            for (std::size_t v = 0; v < N_VECTORS; ++v) {
                scores[v][t] = stdx::fma(x[v], neg_two_c, scores[v][t]);
            }
        }
    }

    for (std::size_t t = 0; t < K_COUNT; ++t) {
        for (std::size_t v = 0; v < N_VECTORS; ++v) {
            update_best_centroid(scores[v][t], k0 + t, best_dist[v], best_k[v]);
        }
    }
}

template<std::size_t TAIL, std::size_t K_TILE, std::size_t N_VECTORS>
inline void process_centroid_tail_full_vectors(
    samples_soa_view samples,
    const micro_gemm_assignment_layout<K_TILE>& layout,
    std::size_t n,
    std::size_t k0,
    std::size_t remaining,
    std::array<simd_f, N_VECTORS>& best_dist,
    std::array<simd_f, N_VECTORS>& best_k
) {
    if (remaining == TAIL) {
        process_centroid_tile_full_vectors<TAIL>(samples, layout, n, k0, best_dist, best_k);
    } else if constexpr (TAIL > 1) {
        process_centroid_tail_full_vectors<TAIL - 1>(
            samples, layout, n, k0, remaining, best_dist, best_k
        );
    }
}

template<std::size_t K_COUNT, std::size_t K_TILE>
KMEANS_STDSIMD_KERNEL inline void process_centroid_tile_one_vector(
    samples_soa_view samples,
    const micro_gemm_assignment_layout<K_TILE>& layout,
    std::size_t n,
    std::size_t k0,
    mask_f valid,
    simd_f& best_dist,
    simd_f& best_k
) {
    std::array<simd_f, K_COUNT> scores;

    for (std::size_t t = 0; t < K_COUNT; ++t) {
        scores[t] = simd_f(layout.centroid_norm_sq[k0 + t]);
    }

    for (std::size_t d = 0; d < samples.D; ++d) {
        const simd_f x = load_samples(samples.dimension(d) + n, valid);
        const float* centroid_tile_dimension = layout.tile_dimension_for_k0(k0, d);

        for (std::size_t t = 0; t < K_COUNT; ++t) {
            scores[t] = stdx::fma(x, simd_f(centroid_tile_dimension[t]), scores[t]);
        }
    }

    for (std::size_t t = 0; t < K_COUNT; ++t) {
        update_best_centroid(scores[t], k0 + t, best_dist, best_k);
    }
}

template<std::size_t TAIL, std::size_t K_TILE>
inline void process_centroid_tail_one_vector(
    samples_soa_view samples,
    const micro_gemm_assignment_layout<K_TILE>& layout,
    std::size_t n,
    std::size_t k0,
    std::size_t remaining,
    mask_f valid,
    simd_f& best_dist,
    simd_f& best_k
) {
    if (remaining == TAIL) {
        process_centroid_tile_one_vector<TAIL>(samples, layout, n, k0, valid, best_dist, best_k);
    } else if constexpr (TAIL > 1) {
        process_centroid_tail_one_vector<TAIL - 1>(
            samples, layout, n, k0, remaining, valid, best_dist, best_k
        );
    }
}

template<bool TrackChanges>
inline bool store_labels(simd_f best_k, int* assignments) {
    const simd_i labels = stdx::static_simd_cast<simd_i>(best_k);
    bool changed = false;

    if constexpr (TrackChanges) {
        const simd_i previous(assignments, stdx::vector_aligned);
        changed = stdx::any_of(labels != previous);
    }

    labels.copy_to(assignments, stdx::vector_aligned);
    return changed;
}

template<bool TrackChanges>
inline bool store_labels(simd_f best_k, int* assignments, std::size_t valid) {
    const simd_i labels = stdx::static_simd_cast<simd_i>(best_k);
    const simd_i lane([](auto i) { return static_cast<int>(i); });
    const auto valid_lanes = lane < static_cast<int>(valid);
    bool changed = false;

    if constexpr (TrackChanges) {
        simd_i previous(0);
        stdx::where(valid_lanes, previous).copy_from(assignments, stdx::vector_aligned);
        changed = stdx::any_of(valid_lanes && labels != previous);
    }

    stdx::where(valid_lanes, labels).copy_to(assignments, stdx::vector_aligned);
    return changed;
}

template<std::size_t N_VECTORS, bool TrackChanges, std::size_t K_TILE>
inline bool assign_full_sample_group(
    samples_soa_view samples,
    const micro_gemm_assignment_layout<K_TILE>& layout,
    std::size_t n,
    int* assignments
) {
    const std::size_t K = layout.K;

    std::array<simd_f, N_VECTORS> best_dist;
    std::array<simd_f, N_VECTORS> best_k;

    for (std::size_t v = 0; v < N_VECTORS; ++v) {
        best_dist[v] = simd_f(std::numeric_limits<float>::max());
        best_k[v] = simd_f(0.0f);
    }

    std::size_t k0 = 0;

    for (; k0 + K_TILE <= K; k0 += K_TILE) {
        process_centroid_tile_full_vectors<K_TILE>(samples, layout, n, k0, best_dist, best_k);
    }

    if constexpr (K_TILE > 1) {
        if (K != k0) {
            process_centroid_tail_full_vectors<K_TILE - 1>(
                samples, layout, n, k0, K - k0, best_dist, best_k
            );
        }
    }

    bool changed = false;

    for (std::size_t v = 0; v < N_VECTORS; ++v) {
        const bool vector_changed = store_labels<TrackChanges>(
            best_k[v],
            assignments + n + v * cardinal
        );
        changed = changed || vector_changed;
    }

    return changed;
}

template<bool TrackChanges, std::size_t K_TILE>
inline bool assign_one_sample_vector(
    samples_soa_view samples,
    const micro_gemm_assignment_layout<K_TILE>& layout,
    std::size_t n,
    std::size_t valid,
    int* assignments
) {
    const std::size_t K = layout.K;
    const mask_f valid_lanes = first_lanes(valid);

    simd_f best_dist(std::numeric_limits<float>::max());
    simd_f best_k(0.0f);

    std::size_t k0 = 0;

    for (; k0 + K_TILE <= K; k0 += K_TILE) {
        process_centroid_tile_one_vector<K_TILE>(
            samples, layout, n, k0, valid_lanes, best_dist, best_k
        );
    }

    if constexpr (K_TILE > 1) {
        if (K != k0) {
            process_centroid_tail_one_vector<K_TILE - 1>(
                samples, layout, n, k0, K - k0, valid_lanes, best_dist, best_k
            );
        }
    }

    if (valid == cardinal) {
        return store_labels<TrackChanges>(best_k, assignments + n);
    }

    return store_labels<TrackChanges>(best_k, assignments + n, valid);
}

template<std::size_t N_VECTORS, bool TrackChanges, std::size_t K_TILE>
bool assign_samples_to_centroids(
    samples_soa_view samples,
    const micro_gemm_assignment_layout<K_TILE>& layout,
    std::span<int> assignments
) {
    constexpr std::size_t group_samples = N_VECTORS * cardinal;

    const std::size_t N = samples.N;
    bool any_changed = false;
    std::size_t n = 0;

    for (; n + group_samples <= N; n += group_samples) {
        if (TrackChanges && !any_changed) {
            any_changed = assign_full_sample_group<N_VECTORS, true>(
                samples, layout, n, assignments.data()
            );
        } else {
            (void)assign_full_sample_group<N_VECTORS, false>(
                samples, layout, n, assignments.data()
            );
        }
    }

    for (; n < N; n += cardinal) {
        const std::size_t valid = std::min(cardinal, N - n);

        if (TrackChanges && !any_changed) {
            any_changed = assign_one_sample_vector<true>(
                samples, layout, n, valid, assignments.data()
            );
        } else {
            (void)assign_one_sample_vector<false>(
                samples, layout, n, valid, assignments.data()
            );
        }
    }

    return any_changed;
}

template<std::size_t N_VECTORS, std::size_t K_TILE>
struct assignment_backend {
    micro_gemm_assignment_layout<K_TILE> layout;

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
        (void)assign_samples_to_centroids<N_VECTORS, false>(samples, layout, assignments);
    }

    bool assign_and_check_changed(samples_soa_view samples, std::span<int> assignments) const {
        return assign_samples_to_centroids<N_VECTORS, true>(samples, layout, assignments);
    }
};

template<std::size_t N_VECTORS, std::size_t K_TILE>
struct kmeans_backend : dynamic_kmeans_backend<assignment_backend<N_VECTORS, K_TILE>> {
    using base = dynamic_kmeans_backend<assignment_backend<N_VECTORS, K_TILE>>;
    using base::base;

    KMEANS_STDSIMD_KERNEL float center_samples_and_compute_scaled_tolerance(float tol) {
        const std::size_t N = this->samples.N;
        const std::size_t D = this->samples.D;

        float total_variance = 0.0f;

        for (std::size_t d = 0; d < D; ++d) {
            const float* src = this->original_samples.dimension(d);
            float* dst = this->samples.dimension(d);

            simd_f sum_v(0.0f);
            std::size_t n = 0;

            for (; n + cardinal <= N; n += cardinal) {
                sum_v += load_samples(src + n);
            }

            float sum = stdx::reduce(sum_v);

            for (; n < N; ++n) {
                sum += src[n];
            }

            const float mean = N == 0 ? 0.0f : sum * (1.0f / static_cast<float>(N));
            this->dimension_mean[d] = mean;

            const simd_f mean_v(mean);
            simd_f variance_v(0.0f);
            n = 0;

            for (; n + cardinal <= N; n += cardinal) {
                const simd_f centered = load_samples(src + n) - mean_v;
                centered.copy_to(dst + n, stdx::vector_aligned);
                variance_v = stdx::fma(centered, centered, variance_v);
            }

            float variance = stdx::reduce(variance_v);

            for (; n < N; ++n) {
                const float centered = src[n] - mean;
                dst[n] = centered;
                variance += centered * centered;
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
        this->assignment_backend.on_centroids_changed(this->centroids);

        return scaled_tol;
    }
};

template<std::size_t N_VECTORS, std::size_t K_TILE>
aligned_int_vector k_means(
    samples_soa_view samples,
    centroids_storage& centroids,
    int& out_algorithm_iterations,
    int max_iterations = 300,
    float tol = 1e-4f
) {
    static_assert(N_VECTORS > 0);
    static_assert(K_TILE > 0);

    kmeans_backend<N_VECTORS, K_TILE> backend{
        samples,
        centroids,
        assignment_backend<N_VECTORS, K_TILE>{}
    };

    return kmeans::k_means_core(backend, out_algorithm_iterations, max_iterations, tol);
}

template<class Assignments>
KMEANS_STDSIMD_KERNEL double total_inertia(
    samples_soa_view samples,
    const centroids_storage& centroids,
    const Assignments& assignments
) {
    alignas(64) std::array<float, cardinal> centroid_lanes{};
    alignas(64) std::array<float, cardinal> dist_lanes{};

    double total = 0.0;

    std::size_t n = 0;

    for (; n + cardinal <= samples.N; n += cardinal) {
        simd_f dist(0.0f);

        for (std::size_t d = 0; d < samples.D; ++d) {
            for (std::size_t lane = 0; lane < cardinal; ++lane) {
                const auto k = static_cast<std::size_t>(assignments[n + lane]);
                centroid_lanes[lane] = centroids.row(k, d);
            }

            const simd_f c(centroid_lanes.data(), stdx::vector_aligned);
            const simd_f diff = load_samples(samples.dimension(d) + n) - c;
            dist = stdx::fma(diff, diff, dist);
        }

        dist.copy_to(dist_lanes.data(), stdx::vector_aligned);

        for (std::size_t lane = 0; lane < cardinal; ++lane) {
            total += static_cast<double>(dist_lanes[lane]);
        }
    }

    if (n < samples.N) {
        const std::size_t valid = samples.N - n;
        const mask_f valid_lanes = first_lanes(valid);

        simd_f dist(0.0f);

        for (std::size_t d = 0; d < samples.D; ++d) {
            for (std::size_t lane = 0; lane < valid; ++lane) {
                const auto k = static_cast<std::size_t>(assignments[n + lane]);
                centroid_lanes[lane] = centroids.row(k, d);
            }

            const simd_f x = load_samples(samples.dimension(d) + n, valid_lanes);
            const simd_f c(centroid_lanes.data(), stdx::element_aligned);
            const simd_f diff = x - c;
            dist = stdx::fma(diff, diff, dist);
        }

        stdx::where(!valid_lanes, dist) = 0.0f;
        dist.copy_to(dist_lanes.data(), stdx::element_aligned);

        for (std::size_t lane = 0; lane < cardinal; ++lane) {
            total += static_cast<double>(dist_lanes[lane]);
        }
    }

    return total;
}

} // namespace std_simd_kmeans
