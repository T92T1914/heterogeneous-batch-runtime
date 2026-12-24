# The range check session

Masked reduction rejects an input whose selected absolute sum could leave the binary64 range. That check, `detail::reduction_range` in [`include/hbr/detail/validation.hpp`](../include/hbr/detail/validation.hpp), now compares every selected value with one bound before it runs its loop. One session on December 24, 2026 (UTC) timed the check with and without the bound under a [protocol](range-check-protocol.json) committed before its first sample. At 1024 by 1024 the median fell from 3,465.8 to 459.5 us on the benchmark's own input, and over the three sizes the old median is 4.8 to 7.5 times the new one. When one selected value is too large for the bound, the loop still runs after the first pass, and the new median is then 1.09 to 1.28 times the old one.

## What changed

The loop walks the selected values in order and keeps an upper bound of their absolute sum, so each addition needs the one before it. The new first pass compares every selected absolute value with DBL_MAX / 8 / n, where n is the number of values. If none is larger, no partial sum can reach the limit, so the loop could not have thrown and does not run. If one is larger, the loop runs with its body unchanged. The function therefore raises the same errors with the same messages on the same inputs. [`tests/range_check.cpp`](../tests/range_check.cpp) compares the two on inputs at and one step over the bound, on both sides of the range and at lengths around the block of 4096 values the pass reads at a time, and the header states why the bound is enough.

## How the session ran

The protocol and its [forecast](evidence/range-check-forecast.json) were committed at `b67c769b7d938ef38c189a867482883442b80829`. The session ran from 02:56:52 to 02:57:06 UTC. The build before the change is commit `b67c769b7d938ef38c189a867482883442b80829` and the build after it is commit `c225153bccad9eb439da27dd89a29b1e1792fa27`, both made by MSVC 19.44.35228.0 in Release with the same settings from the same benchmark source, so the two programs differ by that header alone. Eight blocks ran in the order before, after, after, before, before, after, after, before. Each block is one process that times check finite and then the range check, 21 times for each input and size. Iteration 0 is kept and left out of every result, which leaves 80 warm samples in each set.

The plain input is the one the CUDA benchmark gives masked reduce. The fallback input puts 1e306 at its last selected index, which the bound rejects in its last block and the loop accepts. The [samples](evidence/range-check.csv) are kept as the session wrote them, and the [receipt](evidence/range-check-execution.json) names both binaries by SHA-256. The session ran on an AMD Ryzen 7 7800X3D 8-Core Processor in a working desktop with no game open. The processor's load read 33 to 62 percent before the first block and after each one. The clock moved in steps of 100 ns.

## Results

Every value is a median in microseconds with the middle half of its samples. Check finite is the same code in both builds, so its rows show how far this session moves a step that did not change. The old loop does the same work on both inputs, and at 1024 by 1024 its median is 3,465.75 us on the plain input and 3,062.30 us on the fallback input, 13 percent apart. The protocol counts the change as faster only if the range check's median on the plain input is lower at all three sizes and, at 1024 by 1024, its upper quartile after the change lies below the lower quartile before it. Both hold.

On the plain input:

| Step | Size | Before, us | Middle half | After, us | Middle half | Before over after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| range check | 32 | 2.90 | 2.80 to 5.10 | 0.60 | 0.50 to 0.80 | 4.83 |
| range check | 256 | 187.20 | 182.97 to 309.60 | 27.10 | 26.90 to 29.07 | 6.91 |
| range check | 1024 | 3,465.75 | 3,051.15 to 4,746.55 | 459.50 | 437.12 to 610.15 | 7.54 |
| check finite | 32 | 1.50 | 1.50 to 1.93 | 1.80 | 1.50 to 2.00 | 0.83 |
| check finite | 256 | 94.35 | 93.28 to 120.83 | 94.20 | 93.70 to 99.05 | 1.00 |
| check finite | 1024 | 1,654.10 | 1,515.42 to 1,906.28 | 1,621.00 | 1,532.70 to 1,876.65 | 1.02 |

On the fallback input, which decides nothing:

| Step | Size | Before, us | Middle half | After, us | Middle half | Before over after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| range check | 32 | 3.65 | 2.80 to 5.10 | 4.10 | 3.30 to 5.72 | 0.89 |
| range check | 256 | 196.35 | 182.97 to 343.95 | 215.00 | 210.97 to 254.97 | 0.91 |
| range check | 1024 | 3,062.30 | 2,954.28 to 3,747.93 | 3,919.05 | 3,466.65 to 6,091.57 | 0.78 |
| check finite | 32 | 1.80 | 1.50 to 2.10 | 1.80 | 1.50 to 1.93 | 1.00 |
| check finite | 256 | 96.50 | 93.60 to 128.88 | 94.20 | 93.05 to 104.03 | 1.02 |
| check finite | 1024 | 1,579.25 | 1,505.40 to 1,917.55 | 1,601.50 | 1,530.25 to 2,024.72 | 0.99 |

The range check's median is higher after the change at every size there, and the middle halves of the two builds overlap at every size.

## The predictions

The forecast came from the [split probe session](cuda-split-results.md#check-input-of-masked-reduce). It expected the first pass to cost what check finite costs, and the fallback input to cost check finite and the loop together. A prediction misses when the measured median lies more than 25 percent of the prediction from it. The rules for the reasons were committed before the first sample. The one reason they allow is that the whole session moved, shown by the build before the change, and a miss they do not cover is not explained. Every prediction is in the [check table](evidence/range-check-forecast-check.csv).

21 of the 24 predictions fell within 25 percent. The 3 misses are the range check of the plain input after the change, where the first pass runs alone. It took 29 to 35 percent of the time the forecast gave it. The session did not move that far, so all 3 are not explained.

| Build | Input | Size | Step | Predicted, us | Measured, us | Error | Reason |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| after | plain | 32 | range check | 1.70 | 0.60 | -64.7% | not explained |
| after | plain | 256 | range check | 93.00 | 27.10 | -70.9% | not explained |
| after | plain | 1024 | range check | 1,489.30 | 459.50 | -69.1% | not explained |

## Limits

This is one session with one compiler on one processor, in a working desktop whose load moved while it ran. It times the two checks alone, and nothing here is a claim about the complete call of masked reduction on the CPU, CUDA or SYCL path. The split page's check input times come from before the change and stay as they are. There are no hardware counters, so the page names no cause for any time.

## Reproduce

`python tools/report_range_check.py --check` checks the samples, the protocol and the forecast against the receipt, recomputes this page and the check table, and fails if either differs. `--write` regenerates both, and with no argument it prints the answers. `python tools/validate_evidence.py` runs the same check. None of them runs a workload.
