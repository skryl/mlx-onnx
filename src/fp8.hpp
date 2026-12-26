#pragma once

#include <cmath>
#include <limits>

namespace mlx::onnx::detail {

// The E4M3 format uses exponent 15 for finite values up to 448 and
// reserves only the last code of each sign for NaN.
inline float fp8_value(int code) {
  const auto magnitude = code & 127;
  const auto exponent = magnitude >> 3;
  const auto fraction = magnitude & 7;
  const float value = magnitude == 127 ? std::numeric_limits<float>::quiet_NaN()
      : exponent                       ? std::ldexp(8 + fraction, exponent - 10)
                                       : std::ldexp(fraction, -9);
  return code & 128 ? -value : value;
}

} // namespace mlx::onnx::detail
