#include "hbr/cuda.hpp"
#include "hbr/kernels.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef HBR_PROBE_STEPS
#include "../src/cuda_probe.hpp"
#include <fstream>
#endif
int main(int argc, char** argv) {
    try {
#ifdef HBR_PROBE_STEPS
        // The probe build takes a steps file after --run, then runs the calls hbr_cuda_bench --run runs.
        if (argc != 3 || std::string(argv[1]) != "--run") return 2;
        std::ofstream steps(argv[2], std::ios::binary);
        if (!steps) return 2;
        steps << "workload,side,distribution,backend,iteration,position,step,ns\n";
        {
            // The cost of one clock read, the smallest step the clock shows, and the cost of one probe point.
            constexpr int reads = 100000;
            const auto first = std::chrono::steady_clock::now();
            auto last = first;
            auto finest = std::chrono::steady_clock::duration::max();
            for (int i = 0; i < reads; ++i) {
                const auto now = std::chrono::steady_clock::now();
                if (now > last && now - last < finest) finest = now - last;
                last = now;
            }
            std::cerr << "probe clock read ns " << std::chrono::duration<double, std::nano>(last - first).count() / reads << '\n';
            std::cerr << "probe clock step ns " << std::chrono::duration_cast<std::chrono::nanoseconds>(finest).count() << '\n';
            constexpr int rounds = 1000, points = 32;
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < rounds; ++i) { hbr::probe::begin(start); for (int j = 0; j < points; ++j) hbr::probe::point("calibration"); }
            std::cerr << "probe point ns " << std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / (rounds * points) << '\n';
        }
        argc = 2;
#endif
        if (argc != 2 || (std::string(argv[1]) != "--run" && std::string(argv[1]) != "--profile-case")) return 2;
        const bool profile = std::string(argv[1]) == "--profile-case";
        const auto device = hbr::cuda_device();
        std::cerr << device.name << " SM " << device.major << '.' << device.minor << '\n';
        std::cout << "workload,side,distribution,backend,iteration,upload_ms,kernel_ms,download_ms,host_total_ms,checksum\n" << std::setprecision(17);
        for (auto side : (profile ? std::vector<unsigned>{256} : std::vector<unsigned>{32,256,1024})) {
            std::vector<double> values(static_cast<std::size_t>(side)*side);
            std::vector<std::uint8_t> image(values.size()), mask(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) { values[i] = static_cast<double>(i%1009)/1009 - 0.5; mask[i] = i%3 != 0; }
            for (auto distribution : {"uniform", "single_bin"}) {
                for (std::size_t i = 0; i < image.size(); ++i) image[i] = std::string(distribution)=="uniform" ? static_cast<std::uint8_t>(i*13) : 7;
                for (auto workload : {"masked_reduce", "tile_histogram", "stencil3x3"}) {
                    if (std::string(distribution)=="single_bin" && std::string(workload)!="tile_histogram") continue;
                    for (auto backend : {"cpu_optimized_2", "cuda_baseline", "cuda_shared"}) {
                        if (std::string(backend)=="cuda_shared" && std::string(workload)!="tile_histogram") continue;
#ifdef HBR_PROBE_CONTEXT
                        // The context build sends every CUDA histogram call through one CudaHistogramContext for each
                        // backend, side and distribution, made before its first call and closed after its last, outside
                        // every call's timing. Its probe points then go out with the next call's begin.
                        std::unique_ptr<hbr::CudaHistogramContext> context;
                        if (std::string(workload)=="tile_histogram" && std::string(backend)!="cpu_optimized_2")
                            context=std::make_unique<hbr::CudaHistogramContext>(side,side,64,64,std::string(backend)=="cuda_shared");
#endif
                        for (int iteration=0; iteration<(profile?1:6); ++iteration) {
                            hbr::CudaTiming timing{}; double checksum=0;
                            const auto begin=std::chrono::steady_clock::now();
#ifdef HBR_PROBE_STEPS
                            hbr::probe::begin(begin);
#endif
                            if (std::string(backend)=="cpu_optimized_2") {
                                if (std::string(workload)=="masked_reduce") checksum=hbr::masked_reduce(values,mask);
                                else if(std::string(workload)=="tile_histogram") { auto r=hbr::tile_histogram(image,side,side,64,64); checksum=static_cast<double>(r[7]); }
                                else { auto r=hbr::stencil3x3(values,side,side); checksum=r[r.size()/2]; }
                            } else if (std::string(workload)=="masked_reduce") {
                                auto r=hbr::cuda_masked_reduce(values,mask); checksum=r.value; timing=r.timing;
#ifdef HBR_PROBE_CONTEXT
                            } else if (context) {
                                auto r=context->run(image); checksum=static_cast<double>(r.value[7]); timing=r.timing;
#endif
                            } else if (std::string(workload)=="tile_histogram") {
                                auto r=hbr::cuda_tile_histogram(image,side,side,64,64,std::string(backend)=="cuda_shared"); checksum=static_cast<double>(r.value[7]); timing=r.timing;
                            } else { auto r=hbr::cuda_stencil3x3(values,side,side); checksum=r.value[r.value.size()/2]; timing=r.timing; }
#ifdef HBR_PROBE_STEPS
                            hbr::probe::point("return and release result");
#endif
                            // Same completed-call boundary for every backend, including host result destruction.
                            timing.host_total_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
                            std::cout<<workload<<','<<side<<','<<distribution<<','<<backend<<','<<iteration<<','<<timing.upload_ms<<','<<timing.kernel_ms<<','<<timing.download_ms<<','<<timing.host_total_ms<<','<<checksum<<'\n';
#ifdef HBR_PROBE_STEPS
                            if (std::string(backend)!="cpu_optimized_2") {
                                if (hbr::probe::overflowed()) throw std::runtime_error("more probe points than the buffer holds");
                                auto previous=hbr::probe::started();
                                for (std::size_t i=0;i<hbr::probe::size();++i) {
                                    const auto& p=hbr::probe::points()[i];
                                    steps<<workload<<','<<side<<','<<distribution<<','<<backend<<','<<iteration<<','<<i<<','<<p.step<<','
                                         <<std::chrono::duration_cast<std::chrono::nanoseconds>(p.at-previous).count()<<'\n';
                                    previous=p.at;
                                }
                            }
#endif
                        }
#ifdef HBR_PROBE_CONTEXT
                        if (context) context->close();
#endif
                    }
                }
            }
        }
#ifdef HBR_PROBE_STEPS
        steps.flush();
        if (!steps) throw std::runtime_error("the steps file could not be written");
#endif
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
