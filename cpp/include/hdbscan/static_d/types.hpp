#pragma once

#include <cstddef>

#include <eve/module/algo.hpp>

#include "../types.hpp"

template<std::size_t Dim>
using hdbscan_static_sample_type = kumi::result::fill_t<Dim, hdbscan_real>;

template<std::size_t Dim>
using hdbscan_static_samples_soa_vector = eve::algo::soa_vector<hdbscan_static_sample_type<Dim>>;
