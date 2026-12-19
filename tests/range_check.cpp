// detail::reduction_range must raise exactly what detail::reduction_range_loop raises, the loop the
// split probe session timed, with the same type and message, on every input below.
#include "hbr/detail/validation.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
int failures = 0, cases = 0, thrown = 0, proved = 0;
std::string outcome(void (*check)(std::span<const double>, std::span<const std::uint8_t>),
                    const std::vector<double>& values, const std::vector<std::uint8_t>& mask) {
    try { check(values, mask); return "none"; }
    catch (const std::overflow_error& e) { return std::string("overflow_error: ") + e.what(); }
    catch (const std::exception& e) { return std::string("other: ") + e.what(); }
}
void compare(const std::vector<double>& values, const std::vector<std::uint8_t>& mask, const char* label) {
    ++cases;
    const auto expected = outcome(hbr::detail::reduction_range_loop, values, mask);
    const auto actual = outcome(hbr::detail::reduction_range, values, mask);
    const bool bounded = hbr::detail::reduction_range_bounded(values, mask);
    thrown += expected != "none";
    proved += bounded;
    if (actual != expected || (bounded && expected != "none")) {
        ++failures;
        std::cerr << label << " n=" << values.size() << " expected [" << expected << "] got [" << actual
                  << "] bounded=" << bounded << '\n';
    }
}
void check(bool condition, const char* message) { if (!condition) { ++failures; std::cerr << message << '\n'; } }
}
int main() {
    const double maximum = std::numeric_limits<double>::max();
    const double infinity = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double tiny = std::numeric_limits<double>::denorm_min();
    std::mt19937_64 random(20261219);

    // Twelve sizes from 0 to 12289 around the block length of 4096.
    for (std::size_t n : {0u, 1u, 2u, 3u, 7u, 4095u, 4096u, 4097u, 8191u, 8192u, 8193u, 12289u}) {
        std::vector<double> values(n);
        std::vector<std::uint8_t> mask(n);
        for (std::size_t i = 0; i < n; ++i) { values[i] = static_cast<double>(i % 1009) / 1009 - 0.5; mask[i] = i % 3 != 0; }
        compare(values, mask, "benchmark input");
        if (n == 0) continue;
        const double limit = maximum / 8 / static_cast<double>(n);
        for (std::size_t at : {std::size_t{0}, n / 2, n - 1}) {
            for (double odd : {limit, std::nextafter(limit, infinity), 1e306, maximum, -maximum, infinity, -infinity, nan, tiny, -0.0}) {
                auto changed = values;
                changed[at] = odd;
                auto all = mask;
                all[at] = 1;
                compare(changed, all, "one value selected");
                all[at] = 0;
                compare(changed, all, "one value not selected");
            }
        }
    }

    // Every value at the bound, all selected: the pass proves the loop safe, and the loop agrees.
    for (std::size_t n : {1u, 2u, 4096u, 100000u}) {
        const double limit = maximum / 8 / static_cast<double>(n);
        std::vector<double> values(n, limit);
        std::vector<std::uint8_t> mask(n, 1);
        check(hbr::detail::reduction_range_bounded(values, mask), "values at the bound were not proved safe");
        compare(values, mask, "every value at the bound");
        values.back() = std::nextafter(limit, infinity);
        check(!hbr::detail::reduction_range_bounded(values, mask), "a value over the bound was proved safe");
        compare(values, mask, "last value just over the bound");
    }

    // Every value at DBL_MAX / n, all selected: for n of 3 and more the loop throws, so a pass whose
    // bound were eight times looser would prove a throwing input safe and fail here.
    for (std::size_t n : {2u, 3u, 7u, 100u, 4097u}) {
        std::vector<double> values(n, maximum / static_cast<double>(n));
        compare(values, std::vector<std::uint8_t>(n, 1), "every value at DBL_MAX / n");
    }

    // The Python contract case: the bound rounds up past DBL_MAX only because small terms are kept.
    {
        std::vector<double> values{std::nextafter(maximum, 0.0)};
        values.insert(values.end(), 12, std::ldexp(1.0, 969));
        compare(values, std::vector<std::uint8_t>(values.size(), 1), "contract case");
        compare({maximum}, {1}, "maximum alone");
        compare({maximum, maximum}, {1, 0}, "maximum and an unselected maximum");
        compare({maximum, maximum}, {1, 1}, "two maxima");
    }

    // Mask byte i is i, so all 256 byte values select or skip in each of two inputs, one safe and one throwing.
    for (double value : {1.0, maximum / 100}) {
        std::vector<double> values(256, value);
        std::vector<std::uint8_t> mask(256);
        for (std::size_t i = 0; i < mask.size(); ++i) mask[i] = static_cast<std::uint8_t>(i);
        compare(values, mask, "every mask byte value");
    }

    // Random lengths from 1 to 9000 with sums on both sides of the range and every mask byte value.
    std::uniform_int_distribution<int> byte(0, 255), choice(0, 9), length(1, 9000);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    for (int round = 0; round < 3000; ++round) {
        const auto n = static_cast<std::size_t>(length(random));
        const double scale = std::ldexp(1.0, 1023 - static_cast<int>(unit(random) * 40));
        std::vector<double> values(n);
        std::vector<std::uint8_t> mask(n);
        for (std::size_t i = 0; i < n; ++i) {
            const int kind = choice(random);
            values[i] = kind == 0 ? scale * unit(random) : kind == 1 ? -scale * unit(random) : kind == 2 ? tiny * byte(random)
                      : unit(random) - 0.5;
            // Half the bytes are 0 and the rest take any of the 256 values, so every byte value occurs.
            mask[i] = static_cast<std::uint8_t>(byte(random) < 128 ? 0 : byte(random));
        }
        if (round % 97 == 0) values[static_cast<std::size_t>(byte(random)) % n] = round % 2 ? nan : -infinity;
        compare(values, mask, "random");
    }

    std::cout << cases << " cases, " << thrown << " where the loop throws, " << proved
              << " proved safe by the pass, " << failures << " failures\n";
    check(thrown > 100 && proved > 100, "the cases do not cover both outcomes");
    return failures == 0 ? 0 : 1;
}
