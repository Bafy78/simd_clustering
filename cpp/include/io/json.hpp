#pragma once

#include <cstddef>
#include <iomanip>
#include <limits>
#include <ostream>
#include <span>
#include <utility>

#include <eve/module/core.hpp>

template <eve::product_type SampleT>
void write_sample_json(std::ostream& out, const SampleT& sample) {
    out << "[";

    bool first = true;

    kumi::for_each(
        [&](auto const& value) {
            out << (first ? "" : ", ")
                << std::setprecision(std::numeric_limits<float>::max_digits10)
                << static_cast<float>(value);

            first = false;
        },
        sample
    );

    out << "]";
}

inline void write_float_span_json(
    std::ostream& out,
    std::span<const float> values
) {
    out << "[";

    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out << ", ";
        }

        out << std::setprecision(std::numeric_limits<float>::max_digits10)
            << values[i];
    }

    out << "]";
}
