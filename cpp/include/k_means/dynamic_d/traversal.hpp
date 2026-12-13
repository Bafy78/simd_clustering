#pragma once

/// Memory access of the dynamic-D kernels in large dimensions. Reading every dimension of a few
/// samples before the next ones follows D arrays at once, which is slow when D is large and the
/// samples are outside the cache. Both traversals below read a longer run of each array instead.
/// K-Means++ adds a few dimensions at a time to the distances of a block of samples. Lloyd copies
/// a block of samples into a contiguous buffer, which all the centroids reuse.

#include <algorithm>
#include <array>
#include <cstddef>

#include "../../layout/dynamic_soa.hpp"

/// Largest dimension for which the kernels read every array at once.
inline constexpr std::size_t dynamic_max_streams = 32;

inline constexpr std::size_t dynamic_dimension_block = 16;
inline constexpr std::size_t dynamic_sample_block = 512;
inline constexpr std::size_t dynamic_packed_samples = 256;

/// Visit the full groups of GROUP_SAMPLES samples, and return the first sample after them.
/// Each group has a State, which start(n, state) sets, add_dimension(n, d, state) updates for
/// every dimension in order, and finish(n, state) reads.
template<
    std::size_t GROUP_SAMPLES,
    typename State,
    typename Start,
    typename AddDimension,
    typename Finish
>
inline std::size_t visit_dynamic_sample_groups(
    std::size_t N,
    std::size_t D,
    Start start,
    AddDimension add_dimension,
    Finish finish
) {
    constexpr std::size_t groups_per_block = dynamic_sample_block / GROUP_SAMPLES;
    static_assert(groups_per_block > 0);

    const std::size_t end = N - N % GROUP_SAMPLES;

    if (D <= dynamic_max_streams) {
        for (std::size_t n = 0; n < end; n += GROUP_SAMPLES) {
            State state;
            start(n, state);

            for (std::size_t d = 0; d < D; ++d) {
                add_dimension(n, d, state);
            }

            finish(n, state);
        }

        return end;
    }

    std::array<State, groups_per_block> states;

    for (std::size_t first = 0; first < end; first += groups_per_block * GROUP_SAMPLES) {
        const std::size_t groups = std::min(groups_per_block, (end - first) / GROUP_SAMPLES);

        for (std::size_t g = 0; g < groups; ++g) {
            start(first + g * GROUP_SAMPLES, states[g]);
        }

        for (std::size_t d0 = 0; d0 < D; d0 += dynamic_dimension_block) {
            const std::size_t d1 = std::min(D, d0 + dynamic_dimension_block);

            for (std::size_t g = 0; g < groups; ++g) {
                State state = states[g];

                for (std::size_t d = d0; d < d1; ++d) {
                    add_dimension(first + g * GROUP_SAMPLES, d, state);
                }

                states[g] = state;
            }
        }

        for (std::size_t g = 0; g < groups; ++g) {
            finish(first + g * GROUP_SAMPLES, states[g]);
        }
    }

    return end;
}

/// Copy of a block of samples in which each group of GROUP_SAMPLES samples is contiguous, stored
/// as packed[group][d][sample].
template<std::size_t GROUP_SAMPLES>
class packed_sample_block {
public:
    static constexpr std::size_t groups_per_block = dynamic_packed_samples / GROUP_SAMPLES;
    static_assert(groups_per_block > 0);

    explicit packed_sample_block(std::size_t dimensions)
        : D(dimensions),
          packed(checked_size_product(
              {groups_per_block, D, GROUP_SAMPLES},
              "Packed sample block"
          )) {}

    /// Copy the full groups that start at sample first, and return their number.
    std::size_t pack(samples_soa_view samples, std::size_t first) {
        const std::size_t groups =
            std::min(groups_per_block, (samples.N - first) / GROUP_SAMPLES);

        for (std::size_t d = 0; d < D; ++d) {
            const float* src = samples.dimension(d) + first;

            for (std::size_t g = 0; g < groups; ++g) {
                std::copy_n(
                    src + g * GROUP_SAMPLES,
                    GROUP_SAMPLES,
                    packed.data() + (g * D + d) * GROUP_SAMPLES
                );
            }
        }

        return groups;
    }

    samples_soa_view group(std::size_t g) {
        return samples_soa_view{
            .data = packed.data() + g * D * GROUP_SAMPLES,
            .N = GROUP_SAMPLES,
            .D = D,
            .stride = GROUP_SAMPLES,
        };
    }

private:
    std::size_t D;
    aligned_float_vector packed;
};
