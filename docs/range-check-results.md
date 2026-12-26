# The range check session

Masked reduction rejects an input whose selected absolute sum could leave the binary64 range. That check, `detail::reduction_range` in [`include/hbr/detail/validation.hpp`](../include/hbr/detail/validation.hpp), used to walk every selected value in one loop. It now makes a faster first pass, and the loop runs only when that pass finds a value too large for its bound. One session on December 24, 2026 (UTC) timed the check with and without the first pass under a [protocol](range-check-protocol.json) committed before its first sample, on a working desktop with processor load readings of 33 to 62 percent. At 1024 by 1024 the median fell from 3,465.75 to 459.50 us on the benchmark's own input, and over the three sizes the old median is 4.8 to 7.5 times the new one. With one value over the bound at the last selected index, the first pass reads everything before the loop runs, and the new median is 1.09 to 1.28 times the old one.

## What changed

The loop walks the selected values in order and keeps an upper estimate of their absolute sum, so each addition needs the one before it. The first pass compares every selected absolute value with DBL_MAX / 8 / n, where n is the number of values, and carries no addition from one value to the next. It reads 4096 values at a time and stops after the first group that holds a selected absolute value over that bound, NaN or infinity. If every selected absolute value is at or under the bound, no partial sum can leave the binary64 range, so the loop could not have thrown and does not run. Otherwise the loop runs with its body unchanged. The function therefore raises the same errors with the same messages on the same inputs. The header states why the bound is enough.

[`tests/range_check.cpp`](../tests/range_check.cpp) compares what the function and the loop raise on inputs at the bound and one step over it, on both sides of the range and at lengths around 4096. The contract tests are the same at both timed commits. They and that test, which was one of the two in the CPU build, passed at `c225153bccad9eb439da27dd89a29b1e1792fa27` on the same computer right before the session. The message of commit `17076f2de7f4afdd28a55c34ed3c9e6216cd7d26` gives the counts.

## How the session ran

The protocol and its [forecast](evidence/range-check-forecast.json) were committed at `b67c769b7d938ef38c189a867482883442b80829`. The session ran from 02:56:52 to 02:57:06 UTC. The build before the change is commit `b67c769b7d938ef38c189a867482883442b80829` and the build after it is commit `c225153bccad9eb439da27dd89a29b1e1792fa27`, both made by MSVC 19.44.35228.0 in Release with the same settings from the same benchmark source, so the two programs differ by that header alone. Eight blocks ran in the order before, after, after, before, before, after, after, before. Each block is one process that times check finite, which rejects NaN and infinity, and then the range check, 21 times for each input and size. Iteration 0 is kept and left out of every result, which leaves 80 warm samples in each set.

The plain input is the one the CUDA benchmark gives masked reduce. The fallback input puts 1e306 at its last selected index, so the first pass reads every value before it fails, and the loop then accepts the input. The [samples](evidence/range-check.csv) are kept as the session wrote them, and the [receipt](evidence/range-check-execution.json) names both binaries by SHA-256. The processor was an AMD Ryzen 7 7800X3D 8-Core Processor, on a working desktop with no game open. The processor's load read 33 to 62 percent before the first block and after each one. The clock moved in steps of 100 ns.

## Results

Every value is a median in microseconds with the middle half of its samples, measured on a working desktop with load readings of 33 to 62 percent. A size of 32 means 32 by 32 values. Check finite is the same code in both builds, and its median still moved by up to 20 percent. The old loop does the same work on both inputs, and its two medians lie 26, 5 and 13 percent apart at the three sizes. At each size, a difference smaller than that gap is within what the session moves by itself.

The protocol counts the change as faster only if the range check's median on the plain input is lower at all three sizes and, at 1024 by 1024, its upper quartile after the change lies below the lower quartile before it. Both hold. The protocol also asks that the contract tests are unchanged and pass after the change, together with `tests/range_check.cpp`. That holds too, so the change stays in the code.

On the plain input:

| Step | Size | Before, us | Middle half | After, us | Middle half | Before over after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| range check | 32 | 2.90 | 2.800 to 5.100 | 0.60 | 0.500 to 0.800 | 4.83 |
| range check | 256 | 187.20 | 182.975 to 309.600 | 27.10 | 26.900 to 29.075 | 6.91 |
| range check | 1024 | 3,465.75 | 3,051.150 to 4,746.550 | 459.50 | 437.125 to 610.150 | 7.54 |
| check finite | 32 | 1.50 | 1.500 to 1.925 | 1.80 | 1.500 to 2.000 | 0.83 |
| check finite | 256 | 94.35 | 93.275 to 120.825 | 94.20 | 93.700 to 99.050 | 1.00 |
| check finite | 1024 | 1,654.10 | 1,515.425 to 1,906.275 | 1,621.00 | 1,532.700 to 1,876.650 | 1.02 |

On the fallback input, which decides nothing:

| Step | Size | Before, us | Middle half | After, us | Middle half | Before over after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| range check | 32 | 3.65 | 2.800 to 5.100 | 4.10 | 3.300 to 5.725 | 0.89 |
| range check | 256 | 196.35 | 182.975 to 343.950 | 215.00 | 210.975 to 254.975 | 0.91 |
| range check | 1024 | 3,062.30 | 2,954.275 to 3,747.925 | 3,919.05 | 3,466.650 to 6,091.575 | 0.78 |
| check finite | 32 | 1.80 | 1.500 to 2.100 | 1.80 | 1.500 to 1.925 | 1.00 |
| check finite | 256 | 96.50 | 93.600 to 128.875 | 94.20 | 93.050 to 104.025 | 1.02 |
| check finite | 1024 | 1,579.25 | 1,505.400 to 1,917.550 | 1,601.50 | 1,530.250 to 2,024.725 | 0.99 |

The range check's median is higher after the change at every size there, and the middle halves of the two builds overlap at every size. At 32 the rise is smaller than the gap between the old loop's own two medians.

## The predictions

The forecast came from the [split probe session](cuda-split-results.md#check-input-of-masked-reduce). It expected the first pass to cost what check finite costs, and the fallback input to cost check finite and the loop together. A prediction misses when the measured median lies more than 25 percent of the prediction from it. The rules for the reasons were committed before the first sample. The one reason they allow is that the whole session moved, shown by the build before the change, and a miss they do not cover is not explained. Every prediction is in the [check table](evidence/range-check-forecast-check.csv).

21 of the 24 predictions fell within 25 percent. The 3 misses are the range check of the plain input after the change, where the first pass runs alone. It took 29 to 35 percent of the time the forecast gave it. The session did not move that far, so all 3 are not explained.

| Build | Input | Size | Step | Predicted, us | Measured, us | Error | Reason |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| after | plain | 32 | range check | 1.70 | 0.60 | -64.7% | not explained |
| after | plain | 256 | range check | 93.00 | 27.10 | -70.9% | not explained |
| after | plain | 1024 | range check | 1,489.30 | 459.50 | -69.1% | not explained |

## Limits

This is one session with one compiler on one processor, on a working desktop whose load moved while it ran. The new median at 32 by 32 on the plain input is 6 steps of the clock, so its ratio is rough. The fallback input is one case, with its large value last. An input whose large value lies in an earlier group of 4096 makes a shorter first pass and was not timed. The session times the two checks alone, and nothing here is a claim about the complete call of masked reduction on the CPU, CUDA or SYCL path. The split page's check input times come from before the change and stay as they are. Check finite was still a loop over single values here, and the [finite check session](finite-check-results.md) timed the function that replaced it. The builds here are made by MSVC, and a [later session](host-check-compilers-results.md) timed the check with GCC and Clang on December 26, 2026 (UTC). There are no hardware counters, so the page names no cause for any time.

## Reproduce

`python tools/report_range_check.py --check` checks the samples, the protocol and the forecast against the receipt, recomputes this page and the check table, and fails if either differs. `--write` regenerates both, and with no argument it prints the answers. `python tools/validate_evidence.py` runs the same check. None of them runs a workload.
