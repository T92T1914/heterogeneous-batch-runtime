# The two host checks with GCC, Clang and MSVC

The range check at 1024 by 1024 went from 2,884.75 to 426.55 us with MSVC, 2,458.20 us less. It went from 1,640.24 to 245.26 us with GCC, 1,394.97 us less. That is 56.7% of the MSVC saving, and the other 43.3% does not appear with GCC. It went from 2,885.09 to 427.57 us with Clang, 2,457.52 us less, the same saving as with MSVC to a tenth of a percent.

The check for NaN and infinity at 1024 by 1024 went from 1,460.00 to 141.45 us with MSVC, 1,318.55 us less. It went from 349.29 to 180.42 us with GCC, 168.86 us less. That is 12.8% of the MSVC saving, and the other 87.2% does not appear with GCC. It went from 368.65 to 147.71 us with Clang, 220.94 us less. That is 16.8% of the MSVC saving, and the other 83.2% does not appear with Clang.

The two checks were made faster in December 2026 and timed with MSVC alone. One session on December 26, 2026 (UTC) built the same source with GCC, with Clang and again with MSVC, and timed all twelve programs in one run. Its [protocol](host-check-compilers-protocol.json) was committed before the first sample. The GCC and Clang programs ran on Linux in a virtual machine on the same computer, so a difference from MSVC can come from the compiler, from the C library or from the system.

## What was timed

The range check rejects an input whose selected absolute sum could leave the binary64 range. The check for NaN and infinity, named check finite in the tables, rejects an input that holds either. The [range check page](range-check-results.md) and the [finite check page](finite-check-results.md) describe both changes and give the MSVC times published first. The old form of each check calls `std::isfinite`. In check finite MSVC compiles that to a call of the C runtime function `_dclass`, as its assembly shows. Its assembly of the range check was not read, and the same call there is an inference. GCC and Clang test the value with instructions inside the loop.

Each check has a program from before its change and one from after it. The range check programs come from commits `b67c769b7d938ef38c189a867482883442b80829` and `c225153bccad9eb439da27dd89a29b1e1792fa27`, and the check finite programs from `93a3c74bdfff4e8708d43d988b63d4bafa4680ae` and `7bde1db0710d26f4bb6464f0a25d2652d28bc44e`. These are the commits of the two published measurements.

The compilers were GCC 13.3.0 from Ubuntu 24.04, the `clang++` of the DPC++ 7.2.0 release, which reports Clang 23.1.1 as its base and compiled these programs as ordinary C++, and MSVC 19.44.35228.0. CMake built every program in Release with the project's own flags, `-O3 -DNDEBUG` for GCC and Clang and `/O2 /Ob2 /DNDEBUG` for MSVC. The tests of both checks passed in the build of every compiler right before the session.

## How the session ran

The session ran from 14:44:29 to 14:45:47 UTC, after processor readings of 9, 9 and 16 percent in a row. 48 blocks ran, four of each program. Two of the four rounds ran backward, so a steady drift falls on all programs alike. Each block is one process that times both checks 21 times for each of two inputs at each size. Iteration 0 is kept and left out of every result, which leaves 80 warm samples in each set.

The processor was an AMD Ryzen 7 7800X3D 8-Core Processor, on a working desktop with no game open. Before the first block and after each one, its load read 1 to 32 percent, and the load average inside WSL read 0.35 to 0.98. The clock moved in steps of 100 ns on Windows and 10 ns in WSL. The [samples](evidence/host-check-compilers.csv) are the 6,048 rows the programs wrote, and the [receipt](evidence/host-check-compilers-execution.json) records the SHA-256 of all twelve programs.

## How much of the MSVC saving appears with GCC and Clang

The table gives medians at 1024 by 1024 on the plain input, which is the one the CUDA benchmark gives masked reduction. A check counts as faster when its median is lower at all three sizes and, at 1024 by 1024, its upper quartile after the change is below the lower quartile before it. The share is the time a compiler saves over the time MSVC saves in this session. The column Other check gives the change in the median of the check that the benchmark times beside the one that changed. Its source is the same in both programs, but a compiler may compile it differently in each.

| Check | Compiler | Before, us | After, us | Before over after | Saved, us | Share of the MSVC saving | Other check | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| range check | GCC | 1,640.24 | 245.26 | 6.69 | 1,394.97 | 56.7% | -0.8% | faster |
| range check | Clang | 2,885.09 | 427.57 | 6.75 | 2,457.52 | 100.0% | +2.1% | faster |
| range check | MSVC | 2,884.75 | 426.55 | 6.76 | 2,458.20 | 100.0% | +0.2% | faster |
| check finite | GCC | 349.29 | 180.42 | 1.94 | 168.86 | 12.8% | -0.7% | faster |
| check finite | Clang | 368.65 | 147.71 | 2.50 | 220.94 | 16.8% | +7.7% | faster |
| check finite | MSVC | 1,460.00 | 141.45 | 10.32 | 1,318.55 | 100.0% | +1.0% | faster |

## Every size

Every value is a median in microseconds with the middle half of its samples. A size of 32 means 32 by 32 values. The ratios on this page come from the medians before rounding.

| Check | Compiler | Size | Before, us | Middle half | After, us | Middle half | Before over after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| range check | GCC | 32 | 1.551 | 1.521 to 1.582 | 0.255 | 0.245 to 0.372 | 6.08 |
| range check | GCC | 256 | 110.547 | 104.472 to 170.462 | 14.719 | 14.676 to 23.097 | 7.51 |
| range check | GCC | 1024 | 1,640.238 | 1,581.540 to 1,775.222 | 245.264 | 237.715 to 261.495 | 6.69 |
| range check | Clang | 32 | 2.781 | 2.683 to 3.014 | 0.429 | 0.426 to 0.429 | 6.48 |
| range check | Clang | 256 | 181.247 | 178.683 to 188.371 | 26.244 | 26.128 to 26.768 | 6.91 |
| range check | Clang | 1024 | 2,885.089 | 2,838.979 to 3,060.528 | 427.572 | 420.758 to 443.288 | 6.75 |
| range check | MSVC | 32 | 2.800 | 2.700 to 2.800 | 0.400 | 0.400 to 0.500 | 7.00 |
| range check | MSVC | 256 | 177.900 | 177.175 to 181.425 | 26.500 | 26.200 to 26.600 | 6.71 |
| range check | MSVC | 1024 | 2,884.750 | 2,869.550 to 2,918.925 | 426.550 | 418.975 to 440.050 | 6.76 |
| check finite | GCC | 32 | 0.337 | 0.327 to 0.337 | 0.174 | 0.173 to 0.225 | 1.93 |
| check finite | GCC | 256 | 21.203 | 20.983 to 23.037 | 11.294 | 11.239 to 11.431 | 1.88 |
| check finite | GCC | 1024 | 349.287 | 312.482 to 363.804 | 180.422 | 167.112 to 200.415 | 1.94 |
| check finite | Clang | 32 | 0.388 | 0.388 to 0.398 | 0.143 | 0.133 to 0.214 | 2.71 |
| check finite | Clang | 256 | 23.813 | 23.754 to 23.984 | 8.533 | 8.131 to 9.016 | 2.79 |
| check finite | Clang | 1024 | 368.649 | 356.167 to 383.207 | 147.714 | 136.618 to 181.197 | 2.50 |
| check finite | MSVC | 32 | 1.400 | 1.400 to 1.425 | 0.100 | 0.100 to 0.200 | 14.00 |
| check finite | MSVC | 256 | 90.900 | 90.900 to 92.300 | 8.600 | 8.300 to 8.800 | 10.57 |
| check finite | MSVC | 1024 | 1,460.000 | 1,457.875 to 1,487.425 | 141.450 | 130.600 to 154.100 | 10.32 |

The second input decides nothing. For the range check it has one value over the bound at the end, so the new check runs its first pass and then the old loop. For check finite it has NaN at index 0, and the time includes the throw and the catch. By the medians at all three sizes, the new range check is slower with GCC and MSVC and faster with Clang, and the new check finite is slower with GCC, Clang and MSVC.

| Check | Compiler | Size | Before, us | Middle half | After, us | Middle half | Before over after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| range check | GCC | 32 | 1.490 | 1.480 to 1.521 | 1.986 | 1.743 to 2.951 | 0.75 |
| range check | GCC | 256 | 105.588 | 102.425 to 119.580 | 117.802 | 114.445 to 126.045 | 0.90 |
| range check | GCC | 1024 | 1,643.399 | 1,591.278 to 1,728.905 | 1,853.414 | 1,838.492 to 1,905.208 | 0.89 |
| range check | Clang | 32 | 2.694 | 2.671 to 2.866 | 1.908 | 1.898 to 1.970 | 1.41 |
| range check | Clang | 256 | 189.001 | 178.711 to 203.917 | 125.525 | 123.458 to 130.946 | 1.51 |
| range check | Clang | 1024 | 2,854.811 | 2,829.095 to 2,903.476 | 2,029.808 | 2,006.149 to 2,080.898 | 1.41 |
| range check | MSVC | 32 | 2.700 | 2.700 to 2.800 | 3.200 | 3.200 to 3.925 | 0.84 |
| range check | MSVC | 256 | 177.700 | 177.000 to 179.700 | 206.650 | 204.200 to 211.250 | 0.86 |
| range check | MSVC | 1024 | 2,898.100 | 2,877.325 to 2,973.250 | 3,325.750 | 3,296.800 to 3,448.275 | 0.87 |
| check finite | GCC | 32 | 0.572 | 0.561 to 0.603 | 0.787 | 0.674 to 1.276 | 0.73 |
| check finite | GCC | 256 | 0.588 | 0.562 to 1.103 | 1.226 | 1.222 to 1.237 | 0.48 |
| check finite | GCC | 1024 | 0.561 | 0.551 to 0.572 | 1.214 | 1.164 to 1.702 | 0.46 |
| check finite | Clang | 32 | 0.694 | 0.684 to 0.725 | 0.857 | 0.835 to 1.491 | 0.81 |
| check finite | Clang | 256 | 0.724 | 0.674 to 1.159 | 1.328 | 1.255 to 1.840 | 0.55 |
| check finite | Clang | 1024 | 0.663 | 0.644 to 0.667 | 1.256 | 1.202 to 2.003 | 0.53 |
| check finite | MSVC | 32 | 1.800 | 1.800 to 1.900 | 2.000 | 1.900 to 2.000 | 0.90 |
| check finite | MSVC | 256 | 1.800 | 1.800 to 1.900 | 2.400 | 2.400 to 2.400 | 0.75 |
| check finite | MSVC | 1024 | 1.800 | 1.800 to 1.900 | 2.400 | 2.400 to 2.900 | 0.75 |

The next table gives the change in the median of the other check at each size, on the plain input.

| Benchmark | Other check | Compiler | 32 | 256 | 1024 |
| --- | --- | --- | ---: | ---: | ---: |
| range check | check finite | GCC | +2.3% | -4.6% | -0.8% |
| range check | check finite | Clang | -31.8% | +10.7% | +2.1% |
| range check | check finite | MSVC | 0.0% | 0.0% | +0.2% |
| check finite | range check | GCC | +4.1% | -0.6% | -0.7% |
| check finite | range check | Clang | 0.0% | 0.0% | +7.7% |
| check finite | range check | MSVC | 0.0% | -0.4% | +1.0% |

A move there does not come from a change in the source of that check, so it shows how far two programs of one compiler can differ for the same source in this session.

## The expectations

The protocol states four expectations with 15 parts. Every part holds.

No median was predicted for GCC or Clang, because no published session had timed these checks with either. For MSVC the published medians were expected to repeat within 25 percent at the two larger sizes.

| Check | Build | Size | Published, us | This session, us | Difference | Within 25% |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| range check | before | 256 | 187.20 | 177.90 | -5.0% | yes |
| range check | after | 256 | 27.10 | 26.50 | -2.2% | yes |
| range check | before | 1024 | 3,465.75 | 2,884.75 | -16.8% | yes |
| range check | after | 1024 | 459.50 | 426.55 | -7.2% | yes |
| check finite | before | 256 | 91.20 | 90.90 | -0.3% | yes |
| check finite | after | 256 | 8.30 | 8.60 | +3.6% | yes |
| check finite | before | 1024 | 1,461.15 | 1,460.00 | -0.1% | yes |
| check finite | after | 1024 | 149.20 | 141.45 | -5.2% | yes |

## Limits

This is one session on one processor with one version of each compiler. The Clang is the one of the DPC++ release and not a build of the LLVM project. The page cannot separate the compiler from the C library or from the virtual machine. With MSVC the medians at 32 by 32 are a few steps of the clock, so the ratios there say little. The session times the checks alone. The [complete call page](complete-call-results.md) gives what they did to a whole call, with MSVC. A separate CPU test suite ran on the computer for about 10 seconds while the twelve programs were being built. Its noted start and length put its end before the first block, and the runner waited for three quiet readings after the builds. There are no hardware counters, so the page names no cause for any time.

## Reproduce

`python tools/write_host_check_compilers_page.py --check` checks the samples against the receipt and the protocol, recomputes this page and fails if it differs. `--write` writes it again, and with no argument the script prints the answers. `python tools/validate_evidence.py` runs the same check. None of them runs a workload.
