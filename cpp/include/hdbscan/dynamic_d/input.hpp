#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

#include "types.hpp"

inline void check_dynamic_hdbscan_aos_size(
    std::span<const double> aos,
    std::size_t rows,
    std::size_t D,
    const char* label
) {
    if (D == 0) {
        throw std::runtime_error(std::string(label) + " dimension count must be positive");
    }
    if (aos.size() != hdbscan_checked_size_product(rows, D, label)) {
        throw std::runtime_error(std::string(label) + " AoS buffer has unexpected size");
    }
}

inline void copy_aos_to_dynamic_hdbscan_samples(
    std::span<const double> aos,
    std::size_t N,
    std::size_t D,
    hdbscan_dynamic_samples_storage& samples
) {
    check_dynamic_hdbscan_aos_size(aos, N, D, "HDBSCAN samples");

    if (samples.D != D) {
        throw std::runtime_error("HDBSCAN dynamic sample storage dimension mismatch");
    }
    if (samples.N != N) {
        samples.resize(N);
    }

    for (std::size_t n = 0; n < N; ++n) {
        for (std::size_t d = 0; d < D; ++d) {
            samples(n, d) = aos[n * D + d];
        }
    }
}

inline hdbscan_dynamic_samples_storage make_dynamic_hdbscan_samples_from_aos(
    std::span<const double> aos,
    std::size_t N,
    std::size_t D
) {
    hdbscan_dynamic_samples_storage samples(N, D);
    copy_aos_to_dynamic_hdbscan_samples(aos, N, D, samples);
    return samples;
}
