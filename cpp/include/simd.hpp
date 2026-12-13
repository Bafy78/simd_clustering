#pragma once

#include <eve/wide.hpp>

using wide_f = eve::wide<float>;
inline const wide_f wide_zero_f = eve::zero(eve::as<wide_f>{});

using cardinal = eve::lanes_t<wide_f::size()>;

using wide_i = eve::wide<int, wide_f::size()>;
inline const wide_i wide_zero_i = eve::zero(eve::as<wide_i>{});