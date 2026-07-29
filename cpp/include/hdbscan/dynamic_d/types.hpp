#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

#include "../types.hpp"

inline std::size_t hdbscan_checked_size_product(
    std::size_t left,
    std::size_t right,
    const char* label
) {
    if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
        throw std::length_error(std::string(label) + " size overflow");
    }
    return left * right;
}

inline std::size_t hdbscan_round_up_to_cardinal(std::size_t n) {
    constexpr std::size_t cardinal = hdbscan_wide::size();
    if (n > std::numeric_limits<std::size_t>::max() - (cardinal - 1)) {
        throw std::length_error("HDBSCAN dynamic SoA stride overflow");
    }
    return ((n + cardinal - 1) / cardinal) * cardinal;
}

struct hdbscan_dynamic_samples_view {
    const double* data = nullptr;
    std::size_t N = 0;
    std::size_t D = 0;
    std::size_t stride = 0;

    const double* dimension(std::size_t d) const {
        return data + d * stride;
    }
};

struct hdbscan_dynamic_samples_storage {
    hdbscan_aligned_real_vector data;
    std::size_t N = 0;
    std::size_t D = 0;
    std::size_t stride = 0;

    hdbscan_dynamic_samples_storage() = default;

    hdbscan_dynamic_samples_storage(std::size_t N_, std::size_t D_)
        : D(D_) {
        if (D == 0) {
            throw std::invalid_argument("HDBSCAN dynamic dimension count must be positive");
        }
        resize(N_);
    }

    void resize(std::size_t new_N) {
        N = new_N;
        stride = hdbscan_round_up_to_cardinal(N);
        data.resize(hdbscan_checked_size_product(D, stride, "HDBSCAN dynamic SoA"));
    }

    double& operator()(std::size_t n, std::size_t d) {
        return data[d * stride + n];
    }

    double operator()(std::size_t n, std::size_t d) const {
        return data[d * stride + n];
    }

    hdbscan_dynamic_samples_view view() const {
        return hdbscan_dynamic_samples_view{
            .data = data.data(),
            .N = N,
            .D = D,
            .stride = stride,
        };
    }
};
