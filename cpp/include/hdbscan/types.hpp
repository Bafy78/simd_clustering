#pragma once

#include <eve/module/core.hpp>
#include <eve/memory/aligned_allocator.hpp>
#include <eve/wide.hpp>

#include <vector>

using hdbscan_real = double;
using hdbscan_wide = eve::wide<hdbscan_real>;
inline const hdbscan_wide hdbscan_wide_zero = eve::zero(eve::as<hdbscan_wide>{});

using hdbscan_cardinal = typename hdbscan_wide::cardinal_type;
using hdbscan_wide_i = eve::wide<int, hdbscan_cardinal>;
inline const hdbscan_wide_i hdbscan_wide_zero_i = eve::zero(eve::as<hdbscan_wide_i>{});

using hdbscan_aligned_real_vector =
    std::vector<hdbscan_real, eve::aligned_allocator<hdbscan_real>>;
