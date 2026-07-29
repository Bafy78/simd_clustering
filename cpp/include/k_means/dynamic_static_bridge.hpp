#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "dynamic_d/layout.hpp"
#include "../layout/static_soa.hpp"

// Interoperability for the compile-time-D half of auto Lloyd only. Pure
// runtime-D cases intentionally do not include this header.
template<std::size_t StaticD>
std::vector<static_sample_type<StaticD>> make_static_centroids_from_dynamic(
    const centroids_storage& dynamic_centroids
) {
    if (dynamic_centroids.D != StaticD) {
        throw std::runtime_error(
            "Cannot convert runtime centroids to a different static dimension"
        );
    }

    std::vector<static_sample_type<StaticD>> out(dynamic_centroids.K);

    for (std::size_t k = 0; k < dynamic_centroids.K; ++k) {
        static_sample_type<StaticD> sample{};

        kumi::for_each_index(
            [&](auto index, auto& value) {
                constexpr std::size_t d = decltype(index)::value;
                value = dynamic_centroids.row(k, d);
            },
            sample
        );

        out[k] = sample;
    }

    return out;
}
