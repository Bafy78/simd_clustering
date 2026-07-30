#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>

#include <eve/module/core.hpp>

#include "../core_distance.hpp"
#include "types.hpp"

template<typename Wide, std::size_t Cardinal>
inline void dynamic_hdbscan_mirror_transpose(
    const std::array<Wide, Cardinal>& rows,
    std::size_t matrix_stride,
    std::size_t row_base,
    std::size_t column_base,
    double* distances
) {
    static_assert(Cardinal == Wide::size());

    const auto arguments = kumi::push_front(rows, eve::fixed<1>{});
    const auto columns = kumi::apply(eve::deinterleave_groups, arguments);

    kumi::for_each_index(
        [&](auto index, const auto& column) {
            eve::store(
                column,
                distances
                    + (column_base + static_cast<std::size_t>(index)) * matrix_stride
                    + row_base
            );
        },
        columns
    );
}

inline hdbscan_aligned_real_vector dynamic_hdbscan_sample_norms(
    hdbscan_dynamic_samples_view samples
) {
    constexpr std::size_t cardinal = hdbscan_wide::size();

    hdbscan_aligned_real_vector norms(samples.N);

    auto compute_block = [&](std::size_t n, auto ignore) {
        hdbscan_wide norm = hdbscan_wide_zero;

        for (std::size_t d = 0; d < samples.D; ++d) {
            const auto x = eve::load[ignore](eve::as_aligned(samples.dimension(d) + n));
            norm = eve::fma(x, x, norm);
        }

        eve::store[ignore](norm, eve::as_aligned(norms.data() + n));
    };

    std::size_t n = 0;
    for (; n + cardinal <= samples.N; n += cardinal) {
        compute_block(n, eve::ignore_none);
    }

    if (n < samples.N) {
        compute_block(n, eve::ignore_last(cardinal - (samples.N - n)));
    }

    return norms;
}

template<std::size_t Rows, std::size_t ColumnVectors, typename Ignore>
inline void dynamic_hdbscan_dot_norm_tile(
    hdbscan_dynamic_samples_view samples,
    std::span<const double> norms,
    std::size_t row_base,
    std::size_t column_base,
    std::size_t last_column_count,
    Ignore ignore,
    double* distances
) {
    constexpr std::size_t cardinal = hdbscan_wide::size();
    static_assert(Rows > 0);
    static_assert(Rows <= cardinal);
    static_assert(ColumnVectors > 0);

    std::array<std::array<hdbscan_wide, Rows>, ColumnVectors> dots;
    for (auto& column_dots : dots) {
        column_dots.fill(hdbscan_wide_zero);
    }

    for (std::size_t d = 0; d < samples.D; ++d) {
        const double* const dimension = samples.dimension(d);
        std::array<hdbscan_wide, ColumnVectors> columns;

        for (std::size_t column_vector = 0;
             column_vector < ColumnVectors;
             ++column_vector) {
            columns[column_vector] = eve::load[ignore](
                eve::as_aligned(dimension + column_base + column_vector * cardinal)
            );
        }

        for (std::size_t row = 0; row < Rows; ++row) {
            const hdbscan_wide row_value(dimension[row_base + row]);

            for (std::size_t column_vector = 0; column_vector < ColumnVectors; ++column_vector) {
                dots[column_vector][row] = eve::fma(
                    columns[column_vector],
                    row_value,
                    dots[column_vector][row]
                );
            }
        }
    }

    std::array<hdbscan_wide, ColumnVectors> column_norms;
    for (std::size_t column_vector = 0; column_vector < ColumnVectors; ++column_vector) {
        column_norms[column_vector] = eve::load[ignore](
            eve::as_aligned(norms.data() + column_base + column_vector * cardinal)
        );
    }

    const hdbscan_wide negative_two(-2.0);

    for (std::size_t column_vector = 0; column_vector < ColumnVectors; ++column_vector) {
        const std::size_t vector_column_base = column_base + column_vector * cardinal;
        const std::size_t column_count = column_vector + 1 == ColumnVectors
                                            ? last_column_count
                                            : cardinal;

        std::array<hdbscan_wide, Rows> squared_distances;

        for (std::size_t row = 0; row < Rows; ++row) {
            squared_distances[row] = eve::max(
                eve::fma(
                    negative_two,
                    dots[column_vector][row],
                    column_norms[column_vector] + hdbscan_wide(norms[row_base + row])
                ),
                hdbscan_wide_zero
            );

            double* const output_row = distances + (row_base + row) * samples.N + vector_column_base;
            eve::store[ignore](squared_distances[row], output_row);
        }

        if (row_base != vector_column_base) {
            if constexpr (Rows == cardinal) {
                if (column_count == cardinal) {
                    dynamic_hdbscan_mirror_transpose(
                        squared_distances,
                        samples.N,
                        row_base,
                        vector_column_base,
                        distances
                    );
                    continue;
                }
            }

            for (std::size_t row = 0; row < Rows; ++row) {
                std::array<double, cardinal> lanes;
                eve::store(squared_distances[row], lanes.data());

                for (std::size_t column = 0; column < column_count; ++column) {
                    distances[
                        (vector_column_base + column) * samples.N
                        + row_base + row
                    ] = lanes[column];
                }
            }
        }

        if (row_base == vector_column_base) {
            for (std::size_t row = 0; row < Rows; ++row) {
                for (std::size_t column = row + 1; column < column_count; ++column) {
                    distances[
                        (vector_column_base + column) * samples.N
                        + row_base + row
                    ] = distances[
                        (row_base + row) * samples.N
                        + vector_column_base + column
                    ];
                }
            }
        }
    }
}

template<std::size_t ColumnVectors, typename Ignore>
inline void dynamic_hdbscan_dot_norm_tail_row_tile(
    hdbscan_dynamic_samples_view samples,
    std::span<const double> norms,
    std::size_t row_base,
    std::size_t row_count,
    std::size_t column_base,
    std::size_t last_column_count,
    Ignore ignore,
    double* distances
) {
    constexpr std::size_t cardinal = hdbscan_wide::size();
    static_assert(ColumnVectors > 0);

    std::array<std::array<hdbscan_wide, cardinal>, ColumnVectors> dots;
    for (auto& column_dots : dots) {
        column_dots.fill(hdbscan_wide_zero);
    }

    for (std::size_t d = 0; d < samples.D; ++d) {
        const double* const dimension = samples.dimension(d);
        std::array<hdbscan_wide, ColumnVectors> columns;

        for (std::size_t column_vector = 0; column_vector < ColumnVectors; ++column_vector) {
            columns[column_vector] = eve::load[ignore](
                eve::as_aligned(dimension + column_base + column_vector * cardinal)
            );
        }

        for (std::size_t row = 0; row < row_count; ++row) {
            const hdbscan_wide row_value(dimension[row_base + row]);

            for (std::size_t column_vector = 0; column_vector < ColumnVectors; ++column_vector) {
                dots[column_vector][row] = eve::fma(
                    columns[column_vector],
                    row_value,
                    dots[column_vector][row]
                );
            }
        }
    }

    std::array<hdbscan_wide, ColumnVectors> column_norms;
    for (std::size_t column_vector = 0; column_vector < ColumnVectors; ++column_vector) {
        column_norms[column_vector] = eve::load[ignore](
            eve::as_aligned(norms.data() + column_base + column_vector * cardinal)
        );
    }

    const hdbscan_wide negative_two(-2.0);

    for (std::size_t column_vector = 0; column_vector < ColumnVectors; ++column_vector) {
        const std::size_t vector_column_base = column_base + column_vector * cardinal;
        const std::size_t column_count = column_vector + 1 == ColumnVectors
                                            ? last_column_count
                                            : cardinal;

        for (std::size_t row = 0; row < row_count; ++row) {
            const auto squared_distance = eve::max(
                eve::fma(
                    negative_two,
                    dots[column_vector][row],
                    column_norms[column_vector] + hdbscan_wide(norms[row_base + row])
                ),
                hdbscan_wide_zero
            );

            double* const output_row =
                distances + (row_base + row) * samples.N
                + vector_column_base;
            eve::store[ignore](squared_distance, output_row);

            if (row_base != vector_column_base) {
                std::array<double, cardinal> lanes;
                eve::store(squared_distance, lanes.data());

                for (std::size_t column = 0; column < column_count; ++column) {
                    distances[
                        (vector_column_base + column) * samples.N
                        + row_base + row
                    ] = lanes[column];
                }
            }
        }

        if (row_base == vector_column_base) {
            for (std::size_t row = 0; row < row_count; ++row) {
                for (std::size_t column = row + 1; column < column_count; ++column) {
                    distances[
                        (vector_column_base + column) * samples.N
                        + row_base + row
                    ] = distances[
                        (row_base + row) * samples.N
                        + vector_column_base + column
                    ];
                }
            }
        }
    }
}

inline void squared_euclidean_distance_matrix_dynamic_dot_norm(
    hdbscan_dynamic_samples_view samples,
    std::span<const double> norms,
    hdbscan_aligned_real_vector& distances
) {
    constexpr std::size_t cardinal = hdbscan_wide::size();
    constexpr std::size_t column_vectors = 2;
    constexpr std::size_t sample_tile = 8 * cardinal;

    const std::size_t matrix_size = hdbscan_checked_size_product(
        samples.N,
        samples.N,
        "HDBSCAN distance matrix"
    );
    if (distances.size() != matrix_size) {
        distances.resize(matrix_size);
    }

    for (std::size_t row_tile = 0; row_tile < samples.N; row_tile += sample_tile) {
        const std::size_t row_tile_end = std::min(samples.N, row_tile + sample_tile);

        for (std::size_t column_tile = row_tile; column_tile < samples.N; column_tile += sample_tile) {
            const std::size_t column_tile_end = std::min(samples.N, column_tile + sample_tile);

            for (std::size_t row_base = row_tile; row_base < row_tile_end; row_base += cardinal) {
                const std::size_t row_count = std::min(cardinal, row_tile_end - row_base);
                std::size_t column_base = row_tile == column_tile ? row_base : column_tile;

                auto compute_columns = [&]<std::size_t ColumnVectors>(auto ignore, std::size_t last_count) {
                        if (row_count == cardinal) {
                            dynamic_hdbscan_dot_norm_tile<cardinal, ColumnVectors>(
                                samples,
                                norms,
                                row_base,
                                column_base,
                                last_count,
                                ignore,
                                distances.data()
                            );
                        } else {
                            dynamic_hdbscan_dot_norm_tail_row_tile<ColumnVectors>(
                                samples,
                                norms,
                                row_base,
                                row_count,
                                column_base,
                                last_count,
                                ignore,
                                distances.data()
                            );
                        }
                    };

                for (;
                     column_base + column_vectors * cardinal <= column_tile_end;
                     column_base += column_vectors * cardinal) {
                    compute_columns.template operator()<column_vectors>(eve::ignore_none, cardinal);
                }

                if (column_base + cardinal <= column_tile_end) {
                    compute_columns.template operator()<1>(eve::ignore_none, cardinal);
                    column_base += cardinal;
                }

                if (column_base < column_tile_end) {
                    const std::size_t column_count = column_tile_end - column_base;
                    compute_columns.template operator()<1>(
                        eve::ignore_last(cardinal - column_count),
                        column_count
                    );
                }
            }
        }
    }

    for (std::size_t row = 0; row < samples.N; ++row) {
        distances[row * samples.N + row] = 0.0;
    }
}

inline void squared_euclidean_distance_matrix_and_core_distances(
    hdbscan_dynamic_samples_view samples,
    hdbscan_aligned_real_vector& distances,
    hdbscan_aligned_real_vector& core,
    std::size_t min_samples
) {
    if (min_samples < 2 || min_samples > samples.N) {
        throw std::runtime_error("HDBSCAN min_samples must be in [2, N]");
    }

    const auto norms = dynamic_hdbscan_sample_norms(samples);
    squared_euclidean_distance_matrix_dynamic_dot_norm(
        samples,
        norms,
        distances
    );
    core_distances(
        std::span<const double>(distances.data(), distances.size()),
        samples.N,
        min_samples,
        core
    );
}
