#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

#include "types.hpp"

inline std::uint64_t float64_ordered_bits(double value) {
    return std::bit_cast<std::uint64_t>(value);
}

inline double bits_to_float64(std::uint64_t bits) {
    return std::bit_cast<double>(bits);
}

inline double find_unique_prefix_value(
    const double* row,
    std::uint32_t N,
    std::uint64_t prefix,
    std::uint64_t prefix_mask
) {
    for (std::uint32_t i = 0; i < N; ++i) {
        const std::uint64_t bits = float64_ordered_bits(row[i]);
        if ((bits & prefix_mask) == prefix) {
            return bits_to_float64(bits);
        }
    }

    throw std::runtime_error("Could not find unique HDBSCAN radix-selection prefix");
}

template<std::uint32_t Width>
inline std::uint32_t select_radix_group(
    const double* row,
    std::uint32_t N,
    unsigned shift,
    std::uint64_t& prefix,
    std::uint64_t& prefix_mask,
    std::uint32_t& rank
) {
    static_assert(Width > 0 && Width <= 12);
    constexpr std::uint32_t bucket_count = 1u << Width;
    constexpr std::uint32_t bucket_mask = bucket_count - 1u;

    std::array<std::uint32_t, bucket_count> counts{};

    if (prefix_mask == 0u) {
        for (std::uint32_t i = 0; i < N; ++i) {
            const std::uint64_t bits = float64_ordered_bits(row[i]);
            ++counts[static_cast<std::size_t>((bits >> shift) & bucket_mask)];
        }
    } else {
        for (std::uint32_t i = 0; i < N; ++i) {
            const std::uint64_t bits = float64_ordered_bits(row[i]);
            if ((bits & prefix_mask) == prefix) {
                ++counts[static_cast<std::size_t>((bits >> shift) & bucket_mask)];
            }
        }
    }

    std::uint32_t before = 0u;
    std::uint32_t selected = 0u;
    for (; selected < bucket_count; ++selected) {
        const std::uint32_t count = counts[selected];
        if (rank < before + count) {
            rank -= before;
            break;
        }
        before += count;
    }

    if (selected == bucket_count) {
        throw std::runtime_error("Could not find HDBSCAN radix-selection bucket");
    }

    prefix |= static_cast<std::uint64_t>(selected) << shift;
    prefix_mask |= static_cast<std::uint64_t>(bucket_mask) << shift;
    return counts[selected];
}

inline double kth_smallest_value_radix_float64(
    const double* row,
    std::size_t N,
    std::size_t k_zero_based
) {
    if (N == 0) {
        throw std::runtime_error("Cannot compute HDBSCAN core distances for an empty row");
    }
    if (k_zero_based >= N) {
        throw std::runtime_error("HDBSCAN core-distance order statistic is out of range");
    }
    if (N > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::runtime_error("HDBSCAN radix selection expects N <= UINT32_MAX");
    }

    const auto N_u32 = static_cast<std::uint32_t>(N);
    std::uint32_t rank = static_cast<std::uint32_t>(k_zero_based);
    std::uint64_t prefix = 0u;
    std::uint64_t prefix_mask = 0u;

    if (select_radix_group<12>(row, N_u32, 52, prefix, prefix_mask, rank) == 1u) {
        return find_unique_prefix_value(row, N_u32, prefix, prefix_mask);
    }
    if (select_radix_group<12>(row, N_u32, 40, prefix, prefix_mask, rank) == 1u) {
        return find_unique_prefix_value(row, N_u32, prefix, prefix_mask);
    }
    if (select_radix_group<12>(row, N_u32, 28, prefix, prefix_mask, rank) == 1u) {
        return find_unique_prefix_value(row, N_u32, prefix, prefix_mask);
    }
    if (select_radix_group<12>(row, N_u32, 16, prefix, prefix_mask, rank) == 1u) {
        return find_unique_prefix_value(row, N_u32, prefix, prefix_mask);
    }
    if (select_radix_group<12>(row, N_u32, 4, prefix, prefix_mask, rank) == 1u) {
        return find_unique_prefix_value(row, N_u32, prefix, prefix_mask);
    }
    (void)select_radix_group<4>(row, N_u32, 0, prefix, prefix_mask, rank);

    return bits_to_float64(prefix);
}

inline void core_distances(
    std::span<const double> distance_matrix,
    std::size_t N,
    std::size_t min_samples,
    hdbscan_aligned_real_vector& core
) {
    if (distance_matrix.size() != N * N) {
        throw std::runtime_error("HDBSCAN core stage expected a dense N x N squared-distance matrix");
    }
    if (min_samples < 2 || min_samples > N) {
        throw std::runtime_error("HDBSCAN min_samples must be in [2, N]");
    }

    if (core.size() != N) {
        core.resize(N);
    }

    const std::size_t k_zero_based = min_samples - 1;
    for (std::size_t row = 0; row < N; ++row) {
        core[row] = kth_smallest_value_radix_float64(
            distance_matrix.data() + row * N,
            N,
            k_zero_based
        );
    }
}

template<class FillDistanceRow>
void distance_matrix_and_core_distances_common(
    std::size_t N,
    hdbscan_aligned_real_vector& distances,
    hdbscan_aligned_real_vector& core,
    std::size_t min_samples,
    FillDistanceRow&& fill_distance_row
) {
    if (min_samples < 2 || min_samples > N) {
        throw std::runtime_error("HDBSCAN min_samples must be in [2, N]");
    }
    if (N != 0 && N > std::numeric_limits<std::size_t>::max() / N) {
        throw std::length_error("HDBSCAN distance matrix size overflow");
    }

    const std::size_t matrix_size = N * N;
    if (distances.size() != matrix_size) {
        distances.resize(matrix_size);
    }
    if (core.size() != N) {
        core.resize(N);
    }

    const std::size_t k_zero_based = min_samples - 1;
    for (std::size_t row = 0; row < N; ++row) {
        double* const row_out = distances.data() + row * N;
        std::forward<FillDistanceRow>(fill_distance_row)(row, row_out);

        // Keep the diagonal exactly zero even if FMA details change later.
        row_out[row] = 0.0;
        core[row] = kth_smallest_value_radix_float64(row_out, N, k_zero_based);
    }
}
