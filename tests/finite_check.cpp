// detail::finite must raise exactly what the loop below raises, with the same type and message, on every
// input. The loop is the check the CPU, CUDA and SYCL paths ran before detail::finite replaced it.
#include "hbr/detail/finite.hpp"
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
int failures = 0, cases = 0, thrown = 0;
void loop(std::span<const double> data) {
    for (double value : data) if (!std::isfinite(value)) throw std::invalid_argument("input values must be finite");
}
std::string outcome(void (*check)(std::span<const double>), std::span<const double> values) {
    try { check(values); return "none"; }
    catch (const std::invalid_argument& e) { return std::string("invalid_argument: ") + e.what(); }
    catch (const std::exception& e) { return std::string("other: ") + e.what(); }
}
void check(bool condition, const char* message) { if (!condition) { ++failures; std::cerr << message << '\n'; } }
void compare(std::span<const double> values, bool rejects, const char* label) {
    ++cases;
    const auto expected = outcome(loop, values), actual = outcome(hbr::detail::finite, values);
    thrown += expected != "none";
    if (actual != expected || (actual != "none") != rejects) {
        ++failures;
        std::cerr << label << " n=" << values.size() << " expected [" << expected << "] got [" << actual << "]\n";
    }
}
double from_bits(std::uint64_t bits) { return std::bit_cast<double>(bits); }
bool all_ones_exponent(std::uint64_t bits) { return (bits >> 52 & 0x7ff) == 0x7ff; }
}
int main() {
    const double maximum = std::numeric_limits<double>::max();
    const double infinity = std::numeric_limits<double>::infinity();
    const double signaling = from_bits(0x7ff0000000000001), quiet = from_bits(0x7ff8000000000000);
    const std::vector<double> bad{infinity, -infinity, quiet, from_bits(0xfff8000000000000), signaling, from_bits(0xffffffffffffffff)};
    const std::vector<double> good{maximum, -maximum, 0.0, -0.0, std::numeric_limits<double>::denorm_min(),
                                   std::numeric_limits<double>::min()};
    std::mt19937_64 random(20261224);

    // Lengths around the group of 4096, with every kind of value in turn at both ends of the input, in its
    // middle and on both sides of the first group's edge.
    for (std::size_t n : {0u, 1u, 2u, 3u, 4u, 5u, 7u, 4095u, 4096u, 4097u, 8191u, 8192u, 8193u, 12289u}) {
        std::vector<double> values(n);
        for (std::size_t i = 0; i < n; ++i) values[i] = static_cast<double>(i % 1009) / 1009 - 0.5;
        compare(values, false, "benchmark input");
        for (std::size_t at : {std::size_t{0}, n / 2, n - 1, std::size_t{4095}, std::size_t{4096}}) {
            if (at >= n) continue;
            const double kept = values[at];
            for (double odd : bad) { values[at] = odd; compare(values, true, "one bad value"); }
            for (double odd : good) { values[at] = odd; compare(values, false, "one extreme value"); }
            values[at] = kept;
        }
        // A bad value right after the span is not part of the input.
        values.push_back(quiet);
        compare(std::span<const double>(values).first(n), false, "bad value past the end");
    }

    // One extreme value throughout, so the sums ORed together all come from the same edge of the range.
    for (double value : good) compare(std::vector<double>(4097, value), false, "one value throughout");

    // Every exponent with both signs and the smallest, a middle and the largest fraction.
    for (std::uint64_t exponent = 0; exponent < 2048; ++exponent)
        for (std::uint64_t sign : {std::uint64_t{0}, std::uint64_t{1}})
            for (std::uint64_t fraction : {std::uint64_t{0}, std::uint64_t{1} << 51, (std::uint64_t{1} << 52) - 1}) {
                const double value = from_bits(sign << 63 | exponent << 52 | fraction);
                compare({&value, 1}, exponent == 2047, "every exponent");
            }

    // Random bit patterns one at a time, and whole random inputs with none, one or several bad values.
    for (int round = 0; round < 200000; ++round) {
        const std::uint64_t bits = random();
        const double value = from_bits(bits);
        compare({&value, 1}, all_ones_exponent(bits), "random bits");
    }
    std::uniform_int_distribution<int> length(1, 9000), count(0, 3);
    for (int round = 0; round < 2000; ++round) {
        std::vector<double> values(static_cast<std::size_t>(length(random)));
        for (auto& value : values) {
            const std::uint64_t bits = random();
            value = from_bits(all_ones_exponent(bits) ? bits & ~(std::uint64_t{1} << 62) : bits);
        }
        const int placed = count(random);
        for (int i = 0; i < placed; ++i) values[random() % values.size()] = bad[random() % bad.size()];
        compare(values, placed > 0, "random input");
    }

    // An ordered comparison with a NaN sets the invalid flag. The check works on integers and must set none.
    for (double odd : {quiet, signaling, infinity, maximum}) {
        const std::vector<double> values(5000, odd);
        std::feclearexcept(FE_ALL_EXCEPT);
        try { hbr::detail::finite(values); } catch (const std::invalid_argument&) {}
        check(std::fetestexcept(FE_ALL_EXCEPT) == 0, "the check set a floating point status flag");
    }

    std::cout << cases << " cases, " << thrown << " where the loop throws, " << failures << " failures\n";
    check(thrown > 1000 && cases - thrown > 1000, "the cases do not cover both outcomes");
    return failures == 0 ? 0 : 1;
}
