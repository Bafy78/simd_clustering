#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../io/binary.hpp"
#include "../../layout/dynamic_soa.hpp"

// GMM-specific input helpers for the dynamic-D kernels.
//
// The dynamic GMM backend consumes samples as dimension-major SoA and means as
// row-major [component][dimension] scalars.

inline void check_dynamic_gmm_aos_size(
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

inline void copy_aos_to_dynamic_gmm_samples(
    std::span<const float> aos,
    std::size_t N,
    std::size_t D,
    samples_soa_storage& samples
) {
    check_dynamic_gmm_aos_size(aos, N, D, "samples");

    if (samples.D != D) {
        throw std::runtime_error("Dynamic GMM sample storage dimension mismatch");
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

inline samples_soa_storage make_dynamic_gmm_samples_from_aos(
    std::span<const float> aos,
    std::size_t N,
    std::size_t D
) {
    samples_soa_storage out(N, D);
    copy_aos_to_dynamic_gmm_samples(aos, N, D, out);
    return out;
}

inline aligned_float_vector make_dynamic_gmm_means_from_aos(
    std::span<const float> aos,
    std::size_t K,
    std::size_t D
) {
    check_dynamic_gmm_aos_size(aos, K, D, "means");

    aligned_float_vector out(
        checked_size_product({K, D}, "Dynamic GMM means")
    );

    for (std::size_t k = 0; k < K; ++k) {
        for (std::size_t d = 0; d < D; ++d) {
            out[k * D + d] = aos[k * D + d];
        }
    }

    return out;
}

inline samples_soa_storage read_dynamic_gmm_samples_binary(
    const std::string& filename,
    std::size_t N,
    std::size_t D
) {
    auto raw_samples = read_aos_f32(filename, N, D);
    return make_dynamic_gmm_samples_from_aos(raw_samples, N, D);
}

inline aligned_float_vector read_dynamic_gmm_means_binary(
    const std::string& filename,
    int K,
    std::size_t D
) {
    if (K <= 0) {
        throw std::runtime_error("Invalid number of GMM clusters");
    }

    auto raw_means = read_aos_f32(
        filename,
        static_cast<std::size_t>(K),
        D
    );

    return make_dynamic_gmm_means_from_aos(
        raw_means,
        static_cast<std::size_t>(K),
        D
    );
}
