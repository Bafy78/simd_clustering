#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "./layout.hpp"
#include "../../io/binary.hpp"

inline void check_dynamic_aos_size(
    std::span<const float> aos,
    std::size_t rows,
    std::size_t D,
    const char* label
) {
    if (D == 0) {
        throw std::runtime_error(std::string(label) + " dimension count must be positive");
    }

    if (aos.size() != checked_size_product({rows, D}, label)) {
        throw std::runtime_error(std::string(label) + " AoS buffer has unexpected size");
    }
}

inline void copy_aos_to_dynamic_samples(
    std::span<const float> aos,
    std::size_t N,
    std::size_t D,
    samples_soa_storage& samples
) {
    check_dynamic_aos_size(aos, N, D, "samples");

    if (samples.D != D) {
        throw std::runtime_error("Sample storage dimension mismatch");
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

inline samples_soa_storage make_dynamic_samples_from_aos(
    std::span<const float> aos,
    std::size_t N,
    std::size_t D
) {
    samples_soa_storage out(N, D);
    copy_aos_to_dynamic_samples(aos, N, D, out);
    return out;
}

inline centroids_storage make_dynamic_centroids_from_aos(
    std::span<const float> aos,
    std::size_t K,
    std::size_t D
) {
    check_dynamic_aos_size(aos, K, D, "centroids");

    centroids_storage out(D);
    out.resize(K);

    for (std::size_t k = 0; k < K; ++k) {
        for (std::size_t d = 0; d < D; ++d) {
            out.row(k, d) = aos[k * D + d];
        }
    }

    return out;
}
