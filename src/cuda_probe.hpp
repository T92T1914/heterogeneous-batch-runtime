#pragma once
// Host clock points inside one complete CUDA call, compiled only into hbr_cuda_probe_bench.
// Each point marks the end of one step. A step lasts from the point before it, or from the
// benchmark's own start of the call, to its point. The library build defines none of this.
#include <chrono>
#include <cstddef>

namespace hbr::probe {
using Clock = std::chrono::steady_clock;
struct Point {
    const char* step;
    Clock::time_point at;
};
// More than the 32 points of the largest call, so a full buffer means the call changed.
constexpr std::size_t capacity = 64;
void begin(Clock::time_point at) noexcept;
void point(const char* step) noexcept;
Clock::time_point started() noexcept;
std::size_t size() noexcept;
const Point* points() noexcept;
bool overflowed() noexcept;
}
