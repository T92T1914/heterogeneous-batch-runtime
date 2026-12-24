// Times check finite, the test for NaN and infinity that opens masked reduce and the stencil, and the
// range check that follows it in masked reduce, on the input tools/cuda_benchmark.cpp gives masked
// reduce. docs/finite-check-protocol.json fixes the plan. The same file builds in both trees. Where
// include/hbr/detail/finite.hpp exists it times that header's check, and where it does not it times
// the loop below.
#include "hbr/detail/validation.hpp"
#if __has_include("hbr/detail/finite.hpp")
#include "hbr/detail/finite.hpp"
#define HBR_FINITE_HEADER 1
#endif
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
using Clock = std::chrono::steady_clock;
#ifdef HBR_FINITE_HEADER
using hbr::detail::finite;
constexpr const char* timed = "header";
#else
// The finite check of src/cuda.cu before the change, copied as it stands there.
void finite(std::span<const double> data) {
    for (double value : data) if (!std::isfinite(value)) throw std::invalid_argument("input values must be finite");
}
constexpr const char* timed = "loop";
#endif
long long ns(Clock::duration d) { return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count(); }
double* volatile escape = nullptr;
std::uint8_t* volatile escape_mask = nullptr;
}
int main(int argc, char** argv) {
    try {
        // With --name the program says which check it was built with and times nothing.
        if (argc == 2 && std::string(argv[1]) == "--name") { std::cout << timed << '\n'; return 0; }
        if (argc != 2 || std::string(argv[1]) != "--run") return 2;
        std::cerr << "check finite " << timed << '\n';
        {
            // The cost of one clock read and the smallest step the clock shows, as the range check benchmark reports them.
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
        std::cout << "condition,side,iteration,finite_ns,range_ns\n";
        for (unsigned side : {32u, 256u, 1024u}) {
            std::vector<double> values(static_cast<std::size_t>(side) * side);
            std::vector<std::uint8_t> mask(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) { values[i] = static_cast<double>(i%1009)/1009 - 0.5; mask[i] = i%3 != 0; }
            for (const char* condition : {"plain", "rejected"}) {
                // The rejected input is NaN at index 0. The loop throws after one value, and a check that leaves
                // only between groups reads its whole first group before it throws.
                const bool expect = std::string(condition) == "rejected";
                std::vector<double> input = values;
                if (expect) input[0] = std::numeric_limits<double>::quiet_NaN();
                for (int iteration = 0; iteration < 21; ++iteration) {
                    // Publishing the buffers' addresses through a volatile pointer keeps the compiler from
                    // assuming the clock call leaves them unchanged, so no check is moved out of the loop.
                    escape = input.data();
                    escape_mask = mask.data();
                    bool rejected = false;
                    const auto start = Clock::now();
                    try { finite(input); } catch (const std::invalid_argument&) { rejected = true; }
                    const auto checked = Clock::now();
                    if (!rejected) hbr::detail::reduction_range(input, mask);
                    const auto ranged = Clock::now();
                    if (rejected != expect) throw std::runtime_error("check finite gave the wrong answer");
                    // The range check never runs on a rejected input, as in cuda_masked_reduce, so its field stays empty.
                    std::cout << condition << ',' << side << ',' << iteration << ',' << ns(checked - start) << ',';
                    if (!rejected) std::cout << ns(ranged - checked);
                    std::cout << '\n';
                }
            }
        }
        std::cout.flush();
        if (!std::cout) throw std::runtime_error("the samples could not be written");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
