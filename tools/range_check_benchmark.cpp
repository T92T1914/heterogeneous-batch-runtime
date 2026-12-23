// Times the two host checks that open cuda_masked_reduce, check finite and the range check
// detail::reduction_range, on the input tools/cuda_benchmark.cpp gives masked reduce, with the clock
// read where the wait build of docs/cuda-split-protocol.json reads it. docs/range-check-protocol.json
// fixes the plan. The same file builds against the header before and after a change to the range check.
#include "hbr/detail/validation.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
using Clock = std::chrono::steady_clock;
// The finite check of src/cuda.cu, copied as it stands there.
void finite(std::span<const double> data) {
    for (double value : data) if (!std::isfinite(value)) throw std::invalid_argument("input values must be finite");
}
long long ns(Clock::duration d) { return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count(); }
double* volatile escape = nullptr;
std::uint8_t* volatile escape_mask = nullptr;
}
int main(int argc, char** argv) {
    try {
        if (argc != 2 || std::string(argv[1]) != "--run") return 2;
        {
            // The cost of one clock read and the smallest step the clock shows, as the probe builds report them.
            constexpr int reads = 100000;
            const auto first = Clock::now();
            auto last = first;
            auto finest = Clock::duration::max();
            for (int i = 0; i < reads; ++i) {
                const auto now = Clock::now();
                if (now > last && now - last < finest) finest = now - last;
                last = now;
            }
            std::cerr << "clock read ns " << std::chrono::duration<double, std::nano>(last - first).count() / reads << '\n';
            std::cerr << "clock step ns " << ns(finest) << '\n';
        }
        std::cout << "condition,side,iteration,selected,finite_ns,range_ns\n";
        for (unsigned side : {32u, 256u, 1024u}) {
            std::vector<double> values(static_cast<std::size_t>(side) * side);
            std::vector<std::uint8_t> mask(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) { values[i] = static_cast<double>(i%1009)/1009 - 0.5; mask[i] = i%3 != 0; }
            std::size_t selected = 0, last_selected = 0;
            for (std::size_t i = 0; i < mask.size(); ++i) if (mask[i]) { ++selected; last_selected = i; }
            for (const char* condition : {"plain", "fallback"}) {
                // The fallback input puts 1e306 at the last selected index. The loop still finds the sum finite,
                // and the value is over DBL_MAX / 8 / n at every side, so a check that tries a bound first must
                // read every block before it runs the loop.
                std::vector<double> input = values;
                if (std::string(condition) == "fallback") input[last_selected] = 1e306;
                for (int iteration = 0; iteration < 21; ++iteration) {
                    // Publishing the buffers' addresses through a volatile pointer keeps the compiler from
                    // assuming the clock call leaves them unchanged, so no check is moved out of the loop.
                    escape = input.data();
                    escape_mask = mask.data();
                    const auto start = Clock::now();
                    finite(input);
                    const auto checked = Clock::now();
                    hbr::detail::reduction_range(input, mask);
                    const auto ranged = Clock::now();
                    std::cout << condition << ',' << side << ',' << iteration << ',' << selected << ','
                              << ns(checked - start) << ',' << ns(ranged - checked) << '\n';
                }
            }
        }
        std::cout.flush();
        if (!std::cout) throw std::runtime_error("the samples could not be written");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
