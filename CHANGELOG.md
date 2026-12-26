# Changelog

## 0.2.2, December 26, 2026

Changes since [0.2.1](https://github.com/T92T1914/heterogeneous-batch-runtime/releases/tag/v0.2.1), which is tagged at `6f88fe2`. This version adds measurements and changes documents. The source of the library is the same as in 0.2.1.

### Measurements

Each run has a protocol committed before its first sample, and every sample is kept.

- The [complete calls](docs/complete-call-results.md) were timed in a build from before the two faster host checks and a build with them (#96, #97), on a working desktop with processor readings of 8 to 51 percent and graphics card readings of 3 to 17 percent. At 1024 by 1024 the median masked reduction fell from 5,071.15 to 872.35 us on the CPU and from 5,952.90 to 1,842.65 us on CUDA. The stencil fell by 27.9 and 31.6 percent. Of the 12 calls that make a check, 8 came out faster and none slower. 10 of the 12 predictions about those calls fell within 25 percent.
- Both host checks were [timed with GCC and Clang beside MSVC](docs/host-check-compilers-results.md) (#99, #101). At 1024 by 1024 GCC saved 56.7 percent of what MSVC saved on the range check, and Clang saved the same as MSVC. On the check for NaN and infinity GCC saved 12.8 percent and Clang 16.8 percent. An input with NaN at index 0 took 38 to 116 percent longer to reject with GCC and 23 to 89 percent longer with Clang, at most 0.65 us. GCC and Clang ran on Linux in a virtual machine and MSVC on Windows, so the system and the C library can be part of the difference.

### Documents

- The README opens its results with one table that gives the date and the revision of each number (#98).
- The [project page](https://t92t1914.github.io/heterogeneous-batch-runtime/) shows the complete calls of December 26 (#100).

## 0.2.1, December 24, 2026

Changes since [0.2.0](https://github.com/T92T1914/heterogeneous-batch-runtime/releases/tag/v0.2.0), which is tagged at `094fa41`.

### Runtime

- The check of masked reduction and the stencil for NaN and infinity reads the values as integers in groups of 4096 and tests once for each group (#93). The CPU, CUDA and SYCL paths share it. It raises the same error on the same inputs. In [one session](docs/finite-check-results.md) its median at 1024 by 1024 fell from 1,461.15 to 149.20 us. Across the three sizes, the median time to reject an input with NaN at index 0 rose by 17 to 33 percent, which is 0.30 to 0.60 us, with the throw and the catch included. The session timed the check alone and not the complete call, in a build made by MSVC on Windows. GCC, Clang and the SYCL path were not timed.
- The library now uses `std::bit_cast`, so building it needs a C++20 standard library that has it.

### Measurements

- The protocol and the forecast of the finite check session were committed before its first sample (#92). 9 of its 12 predictions fell within 25 percent, and the three misses are at 32 by 32.

## 0.2.0, December 24, 2026

Changes since [0.1.0](https://github.com/T92T1914/heterogeneous-batch-runtime/releases/tag/v0.1.0), which is tagged at `aa7fcaf`.

### Runtime

- An optional SYCL backend runs the masked reduction, the tiled histogram and the 3 by 3 stencil through `hbr::hbr_sycl` (#49 to #52). It is configured with `-DHBR_SYCL=ON`, built with DPC++ on Linux and tested under WSL2 on the RTX 4090 against the scalar reference. That is the same card CUDA runs on, so it is not evidence from a second GPU vendor or of Linux GPU execution. The [SYCL page](docs/sycl.md) has the build steps.
- A CMake consumer can ask for the `sycl` component. An installation built without it is rejected during configuration.
- The range check of masked reduction compares every selected value with one bound first and runs its old loop only when a value is over that bound (#85). It raises the same errors on the same inputs. In [one session](docs/range-check-results.md) its median at 1024 by 1024 fell from 3,465.75 to 459.50 us. On an input that needs both passes the median rose by 9 to 28 percent. The session timed the check alone and not the complete call.
- The signatures of the CPU and CUDA calls and the Python interface are unchanged since 0.1.0.

### Measurements

Each new run has a protocol committed before its first sample, and every sample is kept.

- Pinned input made no consistent difference to the complete CUDA call at PCIe [generation 3](docs/pinned-results.md) or [generation 4](docs/pinned-gen4-results.md) (#64, #66).
- [SYCL against CUDA](docs/sycl-cuda-results.md) on one card (#59). The SYCL median was 0.7 to 11.3 percent lower in all nine conditions of two runs, and in each condition SYCL was slower in 34 to 60 of the 120 paired calls.
- A forecast of the September CUDA calls [at PCIe generation 4](docs/cuda-gen4-results.md), written before they were timed again (#70 to #72). 53 of its 108 predictions missed by more than 25 percent.
- The [fixed cost](docs/cuda-gen4-results.md#what-the-fixed-cost-is-made-of) of one complete CUDA call, timed step by step with the host clock (#73, #74). A [later session](docs/cuda-split-results.md) split the copy back to the host into the wait for the kernels and the copy (#77 to #79, #82). 116 of that session's 192 predictions missed by more than 25 percent.
- The pages of earlier CUDA runs say what is known of the PCIe link they ran on (#67, #69).

### Fixes

- The evidence checks give the same answer on Python 3.13 as on 3.11 (#88).
- The ONNX Runtime headers of the classifier example come from an archive when GitHub fails, times out or cuts the response short (#54, #62, #63).
- The pinned results page states the timer step its samples show (#68).
- The figures of the README and of two results pages keep their shape on a phone (#86).
- The [project page](https://t92t1914.github.io/heterogeneous-batch-runtime/) opens with its name and one sentence on what it is (#81), and it has an icon (#90).

### Checks

- Hosted jobs compile the CUDA backend with GCC and with MSVC, and the SYCL backend with DPC++ (#42, #43, #49). They run nothing on a GPU.

### License

- The copyright line of both license files names Trinidy Farris in place of T92T1914 (#80). The MIT terms are unchanged.

### Limits

Every measurement comes from one Windows workstation with one RTX 4090, in ordinary desktop use during the runs. [The limits page](docs/limits.md) lists what is not verified, with the reason for each: Linux GPU execution, a second GPU vendor, hardware counters, GPU sanitizer acceptance and a device loss test.
