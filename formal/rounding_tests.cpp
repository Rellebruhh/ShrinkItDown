#include "rounding_reference.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

static void check(bool ok, const char* message) {
  if (!ok) { std::cerr << message << '\n'; std::exit(1); }
}

int main() {
  using sid::rounding_code;
  check(rounding_code(-3, 2, -8, 7) == -1, "negative tie");
  check(rounding_code(3, 2, -8, 7) == 2, "positive tie");
  check(rounding_code(-1, 2, -8, 7) == 0, "tie across zero");
  check(rounding_code(-16, 2, -8, 7) == -8, "lower endpoint");
  check(rounding_code(14, 2, -8, 7) == 7, "upper endpoint");
  check(rounding_code(-100, 2, -8, 7) == -8, "lower clipping");
  check(rounding_code(19, 2, -8, 7) == 7, "upper clipping");
  const auto min = std::numeric_limits<std::int64_t>::min();
  const auto max = std::numeric_limits<std::int64_t>::max();
  check(rounding_code(min, 1, min, max) == min, "minimum integer");
  check(rounding_code(max, 1, min, max) == max, "maximum integer");
  check(rounding_code(min, max, min, max) == -1, "minimum with large step");
  check(rounding_code(max / 2 + 1, max, min, max) == 1, "large positive step");
  for (std::int64_t step = 1; step <= 20; ++step) {
    for (std::int64_t x = -200; x <= 200; ++x) {
      // Independent bounded oracle: find the lowest code whose upper
      // half-step boundary is strictly greater than x.
      std::int64_t expected = -8;
      while (expected < 7 && 2 * x >= (2 * expected + 1) * step) ++expected;
      const auto actual = rounding_code(x, step, -8, 7);
      check(actual == expected, "exhaustive oracle mismatch");
      if (x >= -8 * step && x <= 7 * step) {
        auto error = x - step * actual;
        if (error < 0) error = -error;
        check(2 * error <= step, "half-step bound");
      }
    }
  }
  bool rejected = false;
  try { (void)rounding_code(0, 0, -1, 1); } catch (const std::invalid_argument&) { rejected = true; }
  check(rejected, "zero step must be rejected");
  rejected = false;
  try { (void)rounding_code(0, 1, 1, -1); } catch (const std::invalid_argument&) { rejected = true; }
  check(rejected, "inverted bounds must be rejected");
  std::cout << "rounding reference tests passed\n";
}
