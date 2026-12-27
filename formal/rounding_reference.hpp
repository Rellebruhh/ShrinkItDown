#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace sid {
// Exact integer arithmetic: nearest multiple of step, ties toward +infinity.
// Returns the code, clamped to [lo, hi]. All int64_t inputs are supported
// when step > 0 and lo <= hi; no multiplication or doubling can overflow.
inline std::int64_t rounding_code(std::int64_t x, std::int64_t step,
                                  std::int64_t lo, std::int64_t hi) {
  if (step <= 0 || lo > hi) throw std::invalid_argument("invalid quantizer bounds or step");
  auto q = x / step;
  const auto r = x % step;
  if (r > 0 && r >= step - r) ++q;
  if (r < 0) {
    const auto magnitude = -r; // |r| < step <= INT64_MAX
    if (magnitude > step - magnitude) --q;
  }
  return std::clamp(q, lo, hi);
}
} // namespace sid
