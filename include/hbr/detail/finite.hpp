#pragma once
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
namespace hbr::detail {
// Throws when a value is NaN or infinity and for no other input. A binary64 value is NaN or infinity
// exactly when all 11 of its exponent bits are ones. With the sign bit cleared, adding one to the
// exponent field then carries into bit 63, and no finite value reaches it. The sums of up to 4096
// values are ORed together and tested once. Nothing inside a group branches, and the ORs give the same
// result in any order, so a compiler can take several values at once. The check leaves only between
// groups, which no caller can see, because every value that is not finite raises the same error. It
// reads the bits as integers, so it sets no floating point status flag, and a compiler option that
// assumes finite arithmetic cannot remove it.
inline void finite(std::span<const double> values) {
    constexpr std::uint64_t magnitude = 0x7fffffffffffffff, one_exponent = 0x0010000000000000;
    constexpr std::size_t group = 4096;
    const std::size_t n = values.size();
    for (std::size_t first = 0; first < n; first += group) {
        const std::size_t last = n - first < group ? n : first + group;
        std::uint64_t sums = 0;
        for (std::size_t i = first; i < last; ++i) sums |= (std::bit_cast<std::uint64_t>(values[i]) & magnitude) + one_exponent;
        if (sums >> 63) throw std::invalid_argument("input values must be finite");
    }
}
}
