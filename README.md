# Heterogeneous Batch Runtime

Heterogeneous Batch Runtime is a small native runtime for comparing three numerical workloads across CPU and GPU execution. The first implementation provides C++20 scalar references, optimized CPU paths and a narrow Python interface. The workloads expose different costs: masked reduction, tiled histogram counts and a 3 by 3 image stencil.

The runtime keeps submitted work alive until it actually finishes. Cancelling a running operation records a request. It does not pretend that the operation stopped or that its storage can already be reused.

[Explore the project and its retained measurements](https://t92t1914.github.io/heterogeneous-batch-runtime/). The browser page compares the saved CPU and CUDA results, including cases where an optimized path was slower. It explains what each timing includes and keeps the complete call separate from kernel time.

Reading in another language? [Translation help](https://github.com/T92T1914/T92T1914/blob/main/TRANSLATION.md).

<a href="https://t92t1914.github.io/heterogeneous-batch-runtime/#ownership">
  <picture>
    <source media="(max-width: 680px)" srcset="docs/runtime-ownership-obscur-narrow.png">
    <img src="docs/runtime-ownership-obscur.png" alt="Conceptual example of owned work: values 2, minus 3 and 5 with mask 1, 0, 1 select 2 plus 5 and return 7. Cancellation intent does not mean running work has returned or its storage can be reused." width="900">
  </picture>
</a>

The ordinary masked sum selects `2 + 5` and returns `7.0`. The separate lifecycle
rule is that running work retains its storage until physical return. Requesting
cancellation alone does not prove that return. This [conceptual explanation](docs/ownership-explainer.md)
is not a new execution or timing result. The [original page preview](docs/runtime-project-page.jpg)
remains available with its original bytes.

## Results

The table gives the median time of one complete call at 1024 by 1024, in milliseconds. A complete call starts and ends with its data in host memory, so the CUDA times of the December rows include the copies, the synchronization and the cleanup. The processor was an AMD Ryzen 7 7800X3D with up to two threads, and the card was an NVIDIA GeForce RTX 4090.

| Workload | CPU, ms | CUDA, ms | Measured (UTC) | Revision |
| --- | ---: | ---: | --- | --- |
| Masked reduction | 0.872 | 1.843 | December 26, 2026 | `cec03dd` |
| Masked reduction, before faster host checks | 5.071 | 5.953 | December 26, 2026 | `0d1e7d6` |
| Stencil | 3.688 | 3.129 | December 26, 2026 | `cec03dd` |
| Stencil, before a faster host check | 5.111 | 4.573 | December 26, 2026 | `0d1e7d6` |
| Histogram of uniform bytes, global bins | 0.323 | 0.611 | December 26, 2026 | `cec03dd` |
| Histogram of uniform bytes, shared bins, reused CUDA context | 0.318 | 0.272 | September 29, 2026 | `caa7391` |

At 1024 by 1024 the CPU is ahead for masked reduction and the plain histogram call, and CUDA for the stencil. At 32 by 32 and 256 by 256 the CPU is ahead for all three. The [complete call page](docs/complete-call-results.md) gives every size with the spread of its samples. Both sessions ran on a working desktop. Before the first block of December calls and after each one, the processor load read 8 to 51 percent and the graphics card 3 to 17 percent.

The last row comes from the [reuse experiment](docs/reuse-results.md) and has a different boundary. Its CUDA time leaves out the setup and the release of the context, which the caller keeps between calls, and its clock stops before the host result is released. In that session the same call without the context took 0.653 ms. The two sessions used different drivers and CUDA compilers, so the last row is not compared with the rows above it.

## Build and inspect

Use CMake 3.24 or later and a C++20 compiler. Build with a conservative parallel limit on a shared machine.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 2
ctest --test-dir build -C Release --output-on-failure
```

On GCC or Clang, configure a separate Debug build with `-DHBR_SANITIZERS=ON` for AddressSanitizer and UndefinedBehaviorSanitizer. Do not treat a configured job as executed evidence.

The optional Python package uses pybind11 and NumPy:

```sh
python -m pip install .
python -m pytest tests/python
```

```python
import numpy as np
from heterogeneous_batch_runtime import masked_reduce

values = np.array([2.0, -3.0, 5.0], dtype=np.float64)
mask = np.array([1, 0, 1], dtype=np.uint8)
print(masked_reduce(values, mask))  # 7.0
```

`tile_histogram` accepts a uint8 array with two dimensions and tile height and width. `stencil3x3` accepts a float64 array with two dimensions and copies its outer border. Every operation accepts `backend="scalar"` or `backend="optimized"` and a thread count. Python inputs are snapshotted before native work releases the GIL. No implicit dtype conversion occurs.

## What the implementation compares

The CPU path uses AVX2 selected at runtime for reduction and stencil work, with a portable fallback. Histogram workers own separate tiles and use private bin banks. Parallelism is bounded by the requested thread count. The [contracts](docs/contracts.md) define layout, edge behavior, cancellation and numerical tolerances.

The [CPU protocol](docs/cpu-protocol.json) fixes the initial measurement conditions. It retains the first invocation and every warm sample, including slower optimized cases. Native operation time includes validation and allocation. It excludes Python conversion, queueing and GPU transfers. Those require separate measurements.

The optional CUDA backend uses a completed synchronous C++ interface. Configure with `-DHBR_CUDA=ON` and the CUDA architecture for the actual device. Its tests execute on a compatible GPU. The hosted [`CUDA compile`](.github/workflows/cuda-compile.yml) workflow builds this backend with nvcc 13.4 under GCC on Linux and under MSVC on Windows. It runs no CUDA work, so it shows that the source compiles and not how it behaves on a device.

The [GPU protocol](docs/cuda-protocol.json) compares global and shared histogram atomics and retains transfer, kernel and completed host timings separately. A [pinned input comparison](docs/pinned-results.md) on the RTX 4090, measured on a working desktop with its load stated, found no consistent difference in the complete call. The median of the 120 back to back pinned to pageable ratios was between 0.963 and 1.045 in all nine conditions.

The first pinned input run had the card's link at PCIe generation 3, and a [second run at generation 4](docs/pinned-gen4-results.md) again found no consistent difference, with the medians of its pinned to pageable ratios between 0.969 and 1.020, while the largest uploads moved at about 22.8 to 24.6 GB/s against 12.5 to 12.8 GB/s in the first run.

The default Python wheel remains a CPU interface. An [explicit optional Python build](docs/python-cuda.md) exposes the existing reusable histogram through owned snapshots and a dedicated resource owner.

Native installation exports `hbr::hbr` and, when enabled, `hbr::hbr_cuda` and `hbr::hbr_sycl`. Configure `tests/consumer` against the installed prefix to check a separate application. CUDA consumers also need a compatible CUDA toolkit. No toolkit is bundled.

An optional [SYCL backend](docs/sycl.md) is configured with `-DHBR_SYCL=ON` and the DPC++ compiler on Linux. It is built for the RTX 4090 and runs there through the oneAPI CUDA backend. It runs all three workloads, through `hbr::sycl_tile_histogram`, `hbr::sycl_masked_reduce` and `hbr::sycl_stencil3x3`, checked against the scalar reference on that card. Its tests measure no time. A [timing comparison](docs/sycl-cuda-results.md) on that card, measured on a working desktop with its load stated, found the SYCL complete call's median 0.7 to 11.3 percent below the CUDA call's in all nine conditions of two runs, while 34 to 60 of the 120 back to back pairs in each condition had SYCL slower. The hosted [`SYCL compile`](.github/workflows/sycl-compile.yml) workflow builds it and executes nothing on a device.

CMake consumers can require `COMPONENTS cpu`, `COMPONENTS cpu cuda` or `COMPONENTS cpu sycl`. A required GPU component rejects an installation built without it during configuration. `OPTIONAL_COMPONENTS cuda sycl` reports the compiled capabilities through `hbr_cuda_FOUND` and `hbr_sycl_FOUND`. This does not probe a driver or execute a device. The installed consumer runs CPU work by default. Use `-DHBR_CONSUMER_CUDA=ON` or `-DHBR_CONSUMER_SYCL=ON` only for a separately authorized GPU check. The [backend discovery contract](docs/backend-discovery.md) records supported requests and the boundary that further HIP or SYCL work must keep.

## Measurement records

Executed results are recorded separately from source capabilities. Comparisons across vendors are not established by one CUDA implementation. No speedup independent of hardware is claimed.

The [September execution report](docs/results-2026-09-29.md) includes Windows and WSL verification, fresh package consumers, actual RTX 4090 execution, a CUDA trace and the original slower GPU results. It also records a measured correction to CPU stencil dispatch. Hardware counter profiling and Windows GPU sanitizer initialization remain restricted in that environment. The [open gates and limits page](docs/limits.md) gathers every gate the reports leave open, with the reason each one stays open. The [retained evidence check](tools/validate_evidence.py) validates the published sample groups and file identities.

A [transfer and fixed cost model](docs/cost-model.md) fits the CUDA samples of the September run on two image sizes and tests each fit on the third. It predicts the large uploads within 14%, but misses most of the smallest copies by 40% or more and overshoots the large stencil download by 84%. One fixed cost and one rate per byte cannot describe the complete calls of all three workloads, and its worst complete call miss is 50%. Every miss is kept, and `python tools/cost_model.py --check` recomputes the page from the retained CSV.

The card's PCIe link generation was not read during the September run, the reuse experiment, the SYCL comparison or the classifier's CUDA requests, and on November 25, 2026 the motherboard setting for the card's slot was found at generation 3 and set to automatic, and the link has read generation 4 with 16 lanes since.

A [forecast committed before a second CUDA run at generation 4](docs/cuda-gen4-results.md) predicted the uploads better with its terms per byte scaled by the ratio the pinned runs measured, and 53 of its 108 predictions missed by more than 25%. The same page times each step of one complete call with the host clock, and the fixed costs of the steps add up to within 2.6% of the fitted fixed cost of the same session's unprobed calls, with 50% of it in the copy back to the host, a step that also holds the wait for the kernels.

A [later session that split the copy back to the host](docs/cuda-split-results.md) found that the step held 160.3 to 181.8 us of waiting for the kernels and 9.9 to 16.6 us of copying at 32 by 32, where the histogram calls took 34.3 to 58.5 us through the reuse context `CudaHistogramContext` against 358.9 to 368.5 us without it in the probe build.

The host range check of masked reduce took 66.5% to 69.4% of its input checks at every size, before a [first pass](docs/range-check-results.md), measured on a working desktop with its load stated, made it faster on the benchmark's input and slower on an input the pass cannot clear, and 76 of the session's 192 predictions fell within 25%.

The check for NaN and infinity, which masked reduce and the stencil share, [was also made faster later](docs/finite-check-results.md). In one session on a working desktop its median at 1024 by 1024 fell from 1,461.15 to 149.20 us on the benchmark's own input. Across the three sizes, the median time to reject an input with NaN at index 0 rose by 17 to 33%, which is 0.30 to 0.60 us. That session timed the check alone and not the complete call, in a build made by MSVC on Windows.

Both checks were [timed with GCC and Clang beside MSVC](docs/host-check-compilers-results.md) on December 26, 2026 (UTC), on a working desktop with its load stated. At 1024 by 1024 the change to the range check saved 56.7% as much time with GCC as with MSVC, and the same with Clang. The change to the check for NaN and infinity saved 12.8% as much with GCC and 16.8% as much with Clang. The GCC and Clang builds ran on Linux in a virtual machine and the MSVC build on Windows, so the system and the C library can be part of the difference.

Both changes cost time on other inputs. In the same session an input with NaN at index 0 took 38 to 116% longer to reject with GCC and 23 to 89% longer with Clang, at most 0.65 us. On an input that needs both passes the new range check was 12 to 33% slower with GCC.

The [complete calls](docs/complete-call-results.md) were timed again on December 26, 2026 (UTC), on the working desktop whose load stands under the results table, in a build from before both faster checks and a build with them. Of the 12 calls that make a check, 8 came out faster and none slower. One was not clearly apart, and three at 32 by 32 could not be told from the histogram, which makes no check and was the control. The side that is ahead, CPU or CUDA, stayed the same in all 18 comparisons. A forecast was committed first, and 10 of its 12 predictions about the changed calls fell within 25%.

Repeated histograms with a fixed shape can optionally use `CudaHistogramContext`. It retains a bounded set of device buffers, a stream and events, but every call still uploads current input and returns a completed, independently owned host result. The [reuse contract](docs/reuse-contract.md) specifies ownership, failure retirement and thread/device requirements. The [bounded reuse experiment](docs/reuse-results.md) preserves setup costs, complete calls, variability and smaller cases that favor the CPU. The simple API and Python interface with only CPU support remain available.

```cpp
std::vector<std::uint8_t> image(256 * 256, 7);
hbr::CudaHistogramContext histogram(256, 256, 64, 64);
auto first = histogram.run(image);
image[0] = 19;
auto second = histogram.run(image); // first still owns its original counts
histogram.close();
```

## Optional applications

An [optional image classifier](examples/image_classifier/README.md) now runs a pinned public ONNX digit model through a C++20 session and Adaptive Timing's existing completion owner. It accepts bounded images, retains owned inputs and outputs, and returns completed host predictions. The [CPU inference record](docs/inference-results.md) includes reference checks of entire outputs, actual operator placement, a comparison of session reuse and a separate observation of process memory. The separately installed [required CUDA consumer](docs/inference-cuda-results.md) also executed, with complete outputs, actual placement and lifecycle checks. The earlier serial reports retain their original measurements.

The classifier also supports [explicit model batching](docs/model-batching.md), with one invocation for a nonempty request of up to eight images while serial remains the default. In the [completed request comparison](docs/batching-results.md), batching reduced request cost for two and eight images within each provider, but CPU remained faster in every tested batch and the one image CPU result was inconclusive. A later [cost investigation](docs/request-cost-analysis.md) justified no further Runtime optimization. Installing the default numerical runtime does not install inference dependencies or download a model.

The [Adaptive CUDA application](https://github.com/T92T1914/adaptive-timing-engine/blob/main/examples/cuda_histogram.py) uses bounded submission, physical completion and generation reconciliation. Its host asynchronous admission is separate from GPU concurrency. The [Python application verification](docs/python-cuda-results.md) separates actual RTX 4090 output checks, fresh installs, hosted Clang/TSan results and the local WSL initialization restriction. The optional interface documentation defines input mutation, explicit close and diagnostic limitations.

## Source and dependencies

This runtime is independently authored for these numerical examples. It contains no source from private applications. C++ standard library facilities provide the runtime. pybind11, scikit-build-core and NumPy are optional packaging/interface dependencies with their own licenses. No toolkit, driver, font or third party binary is vendored.
