#pragma once

#include <cstddef>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

inline std::streamsize checked_binary_byte_count(
    std::size_t value_count,
    std::size_t value_size,
    const char* label
) {
    constexpr auto streamsize_max =
        static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max());
    if (
        value_size != 0
        && (
            value_count > std::numeric_limits<std::size_t>::max() / value_size
            || value_count * value_size > streamsize_max
        )
    ) {
        throw std::length_error(std::string(label) + " byte count overflow");
    }
    return static_cast<std::streamsize>(value_count * value_size);
}

inline std::vector<float> read_binary_f32(
    const std::string& filename,
    std::size_t value_count
) {
    std::vector<float> values(value_count);

    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Error: Could not open file " + filename);
    }

    file.read(
        reinterpret_cast<char*>(values.data()),
        checked_binary_byte_count(
            values.size(),
            sizeof(float),
            "Float binary input"
        )
    );

    if (!file) {
        throw std::runtime_error("Error: Could not read expected float data from " + filename);
    }

    return values;
}

inline std::vector<float> read_aos_f32(
    const std::string& filename,
    std::size_t rows,
    std::size_t cols
) {
    if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw std::length_error("AoS float input size overflow");
    }
    return read_binary_f32(filename, rows * cols);
}

inline std::vector<double> read_binary_f64(
    const std::string& filename,
    std::size_t value_count
) {
    std::vector<double> values(value_count);

    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Error: Could not open file " + filename);
    }

    file.read(
        reinterpret_cast<char*>(values.data()),
        checked_binary_byte_count(
            values.size(),
            sizeof(double),
            "Double binary input"
        )
    );

    if (!file) {
        throw std::runtime_error("Error: Could not read expected double data from " + filename);
    }

    return values;
}

inline std::vector<double> read_aos_f64(
    const std::string& filename,
    std::size_t rows,
    std::size_t cols
) {
    if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw std::length_error("AoS double input size overflow");
    }
    return read_binary_f64(filename, rows * cols);
}
