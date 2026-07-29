#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmm {

inline float log_2pi() {
    return std::log(2.0f * std::numbers::pi_v<float>);
}

inline float weighted_gaussian_score_constant(
    float weight,
    float log_precision_det,
    std::size_t dimensions,
    float mean_precision_mean,
    float log_2_pi
) {
    return std::log(weight)
        + 0.5f * log_precision_det
        - 0.5f * static_cast<float>(dimensions) * log_2_pi
        - 0.5f * mean_precision_mean;
}

inline float weighted_gaussian_score_constant(
    float weight,
    float log_precision_det,
    std::size_t dimensions,
    float mean_precision_mean
) {
    return weighted_gaussian_score_constant(
        weight,
        log_precision_det,
        dimensions,
        mean_precision_mean,
        log_2pi()
    );
}

inline float diagonal_score_quadratic(float precision) {
    return -0.5f * precision;
}

inline float diagonal_score_linear(float mean, float precision) {
    return mean * precision;
}

inline float spherical_score_linear(float mean, float precision) {
    return mean * precision;
}

inline float diagonal_covariance_from_raw_second_moment(
    float avg_x2,
    float mean,
    float reg_covar
) {
    return avg_x2 - mean * mean + reg_covar;
}

inline float spherical_covariance_from_raw_norm_moment(
    float avg_norm_x2,
    float mean_norm,
    std::size_t dimensions,
    float reg_covar
) {
    return (avg_norm_x2 - mean_norm) / static_cast<float>(dimensions) + reg_covar;
}

inline float checked_precision_from_covariance(float covariance, const char* error_message) {
    if (!(covariance > 0.0f)) {
        throw std::runtime_error(error_message);
    }

    return 1.0f / covariance;
}

template<class Precisions>
std::vector<float> materialize_reciprocal_covariances(const Precisions& precisions) {
    std::vector<float> out(precisions.size());

    for (std::size_t i = 0; i < precisions.size(); ++i) {
        out[i] = 1.0f / precisions[i];
    }

    return out;
}


constexpr std::size_t full_covariance_triangle_size(std::size_t dimensions) {
    return dimensions * (dimensions + 1) / 2;
}

inline std::size_t checked_full_covariance_triangle_size(
    std::size_t dimensions
) {
    if (dimensions == 0) {
        throw std::invalid_argument(
            "Full covariance dimension count must be positive"
        );
    }

    if (dimensions == std::numeric_limits<std::size_t>::max()) {
        throw std::length_error("Full covariance triangle size overflow");
    }

    const std::size_t lhs =
        dimensions % 2 == 0 ? dimensions / 2 : dimensions;
    const std::size_t rhs =
        dimensions % 2 == 0 ? dimensions + 1 : (dimensions + 1) / 2;

    if (lhs > std::numeric_limits<std::size_t>::max() / rhs) {
        throw std::length_error("Full covariance triangle size overflow");
    }

    return lhs * rhs;
}

constexpr std::size_t full_covariance_triangle_offset(std::size_t row, std::size_t col) {
    const std::size_t row_base = row % 2 == 0
        ? (row / 2) * (row + 1)
        : row * ((row + 1) / 2);
    return row_base + col;
}

inline float full_covariance_score_quadratic_coefficient(
    std::size_t row,
    std::size_t col,
    float precision_value
) {
    return (row == col) ? -0.5f * precision_value : -precision_value;
}

inline bool full_covariance_entries_are_close(float lhs, float rhs) {
    if (!std::isfinite(lhs) || !std::isfinite(rhs)) {
        return false;
    }

    constexpr float symmetry_rtol = 1e-5f;
    constexpr float symmetry_atol = 1e-8f;

    // sklearn checks all(isclose(P, P.T)). Because both (i, j) and (j, i)
    // are present in that full-matrix comparison, an off-diagonal pair must be
    // close in both directions. This is equivalent to using the smaller
    // magnitude as the relative-tolerance scale for the unordered pair.
    const float scale = std::min(std::abs(lhs), std::abs(rhs));
    return std::abs(lhs - rhs) <= symmetry_atol + symmetry_rtol * scale;
}

inline std::size_t checked_full_covariance_square_size(std::size_t D) {
    if (D == 0) {
        throw std::invalid_argument(
            "Full covariance dimension count must be positive"
        );
    }

    if (D > std::numeric_limits<std::size_t>::max() / D) {
        throw std::length_error("Full covariance matrix size overflow");
    }

    return D * D;
}

inline void validate_symmetric_full_precision_matrix(
    std::span<const float> precision,
    std::size_t D,
    std::size_t cluster,
    const char* label
) {
    if (precision.size() != checked_full_covariance_square_size(D)) {
        throw std::runtime_error(
            std::string(label) + " matrix has unexpected size"
        );
    }

    for (std::size_t row = 0; row < D; ++row) {
        for (std::size_t col = 0; col < row; ++col) {
            const float lower = precision[row * D + col];
            const float upper = precision[col * D + row];

            if (!full_covariance_entries_are_close(lower, upper)) {
                throw std::runtime_error(
                    std::string(label)
                    + " must be symmetric; cluster "
                    + std::to_string(cluster)
                    + ", entries ("
                    + std::to_string(row)
                    + ", "
                    + std::to_string(col)
                    + ") and ("
                    + std::to_string(col)
                    + ", "
                    + std::to_string(row)
                    + ") differ: "
                    + std::to_string(lower)
                    + " vs "
                    + std::to_string(upper)
                );
            }
        }
    }
}

template<std::size_t D>
void validate_symmetric_full_precision_matrix(
    std::span<const float, D * D> precision,
    std::size_t cluster,
    const char* label
) {
    for (std::size_t row = 0; row < D; ++row) {
        for (std::size_t col = 0; col < row; ++col) {
            const float lower = precision[row * D + col];
            const float upper = precision[col * D + row];

            if (!full_covariance_entries_are_close(lower, upper)) {
                throw std::runtime_error(
                    std::string(label)
                    + " must be symmetric; cluster "
                    + std::to_string(cluster)
                    + ", entries ("
                    + std::to_string(row)
                    + ", "
                    + std::to_string(col)
                    + ") and ("
                    + std::to_string(col)
                    + ", "
                    + std::to_string(row)
                    + ") differ: "
                    + std::to_string(lower)
                    + " vs "
                    + std::to_string(upper)
                );
            }
        }
    }
}

inline bool full_covariance_diagonal_variance_is_suspicious(
    float avg_xx,
    float mean_square,
    float raw_variance
) {
    if (
        !std::isfinite(avg_xx)
        || !std::isfinite(mean_square)
        || !std::isfinite(raw_variance)
    ) {
        return true;
    }

    if (!(raw_variance > 0.0f)) {
        return true;
    }

    const float cancellation_scale = std::max(std::abs(avg_xx), std::abs(mean_square));

    if (!(cancellation_scale > 1.0f)) {
        return false;
    }

    constexpr float raw_moment_error_factor = 64.0f;
    constexpr float tolerated_covariance_relative_error = 1e-2f;

    constexpr float cancellation_threshold =
        raw_moment_error_factor * std::numeric_limits<float>::epsilon()
        / tolerated_covariance_relative_error;

    return std::abs(raw_variance) / cancellation_scale < cancellation_threshold;
}

inline float cholesky_decompose_spd_matrix(
    std::span<const float> matrix,
    std::size_t D,
    std::span<float> cholesky,
    const char* label
) {
    const std::size_t matrix_size = checked_full_covariance_square_size(D);
    if (matrix.size() != matrix_size || cholesky.size() != matrix_size) {
        throw std::runtime_error(
            std::string(label) + " matrix or Cholesky workspace has unexpected size"
        );
    }

    std::fill(cholesky.begin(), cholesky.end(), 0.0f);

    float logdet = 0.0f;

    for (std::size_t row = 0; row < D; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            float sum = matrix[row * D + col];

            for (std::size_t m = 0; m < col; ++m) {
                sum -= cholesky[row * D + m] * cholesky[col * D + m];
            }

            if (row == col) {
                if (!(sum > 0.0f) || !std::isfinite(sum)) {
                    throw std::runtime_error(
                        std::string(label)
                        + " is not positive definite while computing Cholesky pivot at index "
                        + std::to_string(row)
                        + "; pivot value = "
                        + std::to_string(sum)
                        + "; try increasing reg_covar"
                    );
                }

                cholesky[row * D + col] = std::sqrt(sum);
                logdet += 2.0f * std::log(cholesky[row * D + col]);
            } else {
                cholesky[row * D + col] =
                    sum / cholesky[col * D + col];
            }
        }
    }

    return logdet;
}

inline float logdet_spd_matrix(
    std::span<const float> matrix,
    std::size_t D,
    std::span<float> cholesky_workspace,
    const char* label
) {
    return cholesky_decompose_spd_matrix(
        matrix,
        D,
        cholesky_workspace,
        label
    );
}

inline float invert_spd_matrix(
    std::span<const float> matrix,
    std::size_t D,
    std::span<float> inverse,
    std::span<float> cholesky_workspace,
    std::span<float> inverse_cholesky_workspace,
    const char* label
) {
    const std::size_t matrix_size = checked_full_covariance_square_size(D);
    if (
        matrix.size() != matrix_size
        || inverse.size() != matrix_size
        || cholesky_workspace.size() != matrix_size
        || inverse_cholesky_workspace.size() != matrix_size
    ) {
        throw std::runtime_error(
            std::string(label) + " matrix or inversion workspace has unexpected size"
        );
    }

    std::fill(
        inverse_cholesky_workspace.begin(),
        inverse_cholesky_workspace.end(),
        0.0f
    );

    const float logdet = cholesky_decompose_spd_matrix(
        matrix,
        D,
        cholesky_workspace,
        label
    );

    for (std::size_t i = 0; i < D; ++i) {
        inverse_cholesky_workspace[i * D + i] =
            1.0f / cholesky_workspace[i * D + i];

        for (std::size_t j = 0; j < i; ++j) {
            float sum = 0.0f;

            for (std::size_t m = j; m < i; ++m) {
                sum += cholesky_workspace[i * D + m]
                    * inverse_cholesky_workspace[m * D + j];
            }

            inverse_cholesky_workspace[i * D + j] =
                -sum / cholesky_workspace[i * D + i];
        }
    }

    for (std::size_t row = 0; row < D; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            float value = 0.0f;

            for (std::size_t m = row; m < D; ++m) {
                value += inverse_cholesky_workspace[m * D + row]
                    * inverse_cholesky_workspace[m * D + col];
            }

            inverse[row * D + col] = value;
            inverse[col * D + row] = value;
        }
    }

    return logdet;
}

inline float invert_spd_matrix(
    std::span<float> matrix,
    std::size_t D,
    std::span<float> inverse,
    std::span<float> cholesky_workspace,
    std::span<float> inverse_cholesky_workspace,
    const char* label
) {
    return invert_spd_matrix(
        std::span<const float>(matrix.data(), matrix.size()),
        D,
        inverse,
        cholesky_workspace,
        inverse_cholesky_workspace,
        label
    );
}

template<std::size_t D>
float cholesky_decompose_spd_matrix(
    std::span<const float, D * D> matrix,
    std::array<float, D * D>& cholesky,
    const char* label
) {
    cholesky.fill(0.0f);

    float logdet = 0.0f;

    for (std::size_t row = 0; row < D; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            float sum = matrix[row * D + col];

            for (std::size_t m = 0; m < col; ++m) {
                sum -= cholesky[row * D + m] * cholesky[col * D + m];
            }

            if (row == col) {
                if (!(sum > 0.0f) || !std::isfinite(sum)) {
                    throw std::runtime_error(
                        std::string(label)
                        + " is not positive definite while computing Cholesky pivot at index "
                        + std::to_string(row)
                        + "; pivot value = "
                        + std::to_string(sum)
                        + "; try increasing reg_covar"
                    );
                }

                cholesky[row * D + col] = std::sqrt(sum);
                logdet += 2.0f * std::log(cholesky[row * D + col]);
            } else {
                cholesky[row * D + col] = sum / cholesky[col * D + col];
            }
        }
    }

    return logdet;
}

template<std::size_t D>
float logdet_spd_matrix(std::span<const float, D * D> matrix, const char* label) {
    std::array<float, D * D> cholesky{};
    return cholesky_decompose_spd_matrix<D>(matrix, cholesky, label);
}

template<std::size_t D>
float invert_spd_matrix(
    std::span<const float, D * D> matrix,
    std::span<float, D * D> inverse,
    const char* label
) {
    std::array<float, D * D> cholesky{};
    std::array<float, D * D> inverse_cholesky{};

    const float logdet = cholesky_decompose_spd_matrix<D>(matrix, cholesky, label);

    for (std::size_t i = 0; i < D; ++i) {
        inverse_cholesky[i * D + i] = 1.0f / cholesky[i * D + i];

        for (std::size_t j = 0; j < i; ++j) {
            float sum = 0.0f;

            for (std::size_t m = j; m < i; ++m) {
                sum += cholesky[i * D + m] * inverse_cholesky[m * D + j];
            }

            inverse_cholesky[i * D + j] = -sum / cholesky[i * D + i];
        }
    }

    for (std::size_t row = 0; row < D; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            float value = 0.0f;

            for (std::size_t m = row; m < D; ++m) {
                value += inverse_cholesky[m * D + row] * inverse_cholesky[m * D + col];
            }

            inverse[row * D + col] = value;
            inverse[col * D + row] = value;
        }
    }

    return logdet;
}

template<std::size_t D>
float invert_spd_matrix(
    std::span<float, D * D> matrix,
    std::span<float, D * D> inverse,
    const char* label
) {
    return invert_spd_matrix<D>(std::span<const float, D * D>(matrix.data(), matrix.size()), inverse, label);
}

} // namespace gmm
