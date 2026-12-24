#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
namespace hbr::detail {
// The exact range check, unchanged from the version the split probe session timed. It walks the
// selected values in order and keeps an upper bound of their absolute sum, rounded up whenever an
// addition rounded down, and it throws as soon as the sum or the bound leaves the binary64 range.
inline void reduction_range_loop(std::span<const double> values, std::span<const std::uint8_t> mask) {
    double upper = 0;
    for (std::size_t i = 0; i < values.size(); ++i) if (mask[i]) {
        const double value = std::abs(values[i]);
        const double sum = upper + value;
        if (!std::isfinite(sum)) throw std::overflow_error("selected absolute sum exceeds binary64 range");
        // TwoSum recovers the rounding residual without relying on extended precision.
        const double recovered = sum - upper;
        const double residual = (upper - (sum - recovered)) + (value - recovered);
        upper = residual > 0 ? std::nextafter(sum, std::numeric_limits<double>::infinity()) : sum;
        if (!std::isfinite(upper)) throw std::overflow_error("selected absolute sum exceeds conservative binary64 bound");
    }
}
// True only when reduction_range_loop cannot throw for these inputs. Every selected absolute value
// must be at most L = DBL_MAX / 8 / n, where n is the number of values. L is computed in binary64,
// which can round it up by a factor of at most 1 + u. With u = 2^-53 and the smallest subnormal e,
// one step of the loop leaves a bound of at most (b + v)(1 + 2u) + e, where b is the bound before
// the step and v the absolute value it adds. After k <= n steps the bound is at most
// k (1 + 2u)^k (L + e), and for n <= 2^50 that stays under DBL_MAX / 4 even with L rounded up, so
// neither the sum nor the bound of any step can leave the range. A selected NaN or infinity fails
// the comparison and gives false. The pass reads every value and mask byte with no addition carried
// from one element to the next, and it stops at the end of the first block of 4096 that holds a
// selected value over L, NaN or infinity.
inline bool reduction_range_bounded(std::span<const double> values, std::span<const std::uint8_t> mask) noexcept {
    const std::size_t n = values.size();
    if (n == 0) return true;
    if (static_cast<std::uint64_t>(n) > (std::uint64_t{1} << 50)) return false;
    const double limit = std::numeric_limits<double>::max() / 8 / static_cast<double>(n);
    constexpr std::size_t block = 4096;
    for (std::size_t first = 0; first < n; first += block) {
        const std::size_t last = n - first < block ? n : first + block;
        unsigned outside = 0;
        for (std::size_t i = first; i < last; ++i) outside |= (mask[i] != 0) & !(std::abs(values[i]) <= limit);
        if (outside) return false;
    }
    return true;
}
// Raises exactly what reduction_range_loop raises, on exactly the same inputs, because it either
// proves the loop cannot throw or runs the loop.
inline void reduction_range(std::span<const double> values, std::span<const std::uint8_t> mask) {
    if (!reduction_range_bounded(values, mask)) reduction_range_loop(values, mask);
}
}
