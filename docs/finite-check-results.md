# The finite check session

Masked reduction and the stencil reject an input that holds NaN or infinity. That check used to be a loop that asked `std::isfinite` about one value at a time. It is now `detail::finite` in [`include/hbr/detail/finite.hpp`](../include/hbr/detail/finite.hpp), which reads the values as integers in groups of 4096 and makes one test for each group. One session on December 24, 2026 (UTC) timed both forms under a [protocol](finite-check-protocol.json) committed before its first sample, on a working desktop with processor load readings of 4 to 21 percent. At 1024 by 1024 the median fell from 1,461.15 to 149.20 us on the benchmark's own input, and at 256 by 256 from 91.20 to 8.30 us. The old medians are 9.8 and 11.0 times the new ones. At 32 by 32 the new median is one step of the clock, too short for a ratio that says much. An input with NaN at index 0 takes 17 to 33 percent longer to reject than before, which is 0.30 to 0.60 us. There the new check reads its whole first group, and the old loop stopped after one value.

## What changed

A binary64 value is NaN or infinity exactly when all 11 bits of its exponent field are ones. The check clears the sign bit, adds one to the exponent field and ORs the results of a group together. The exponent field of 1.0 holds 1023 and becomes 1024. The field of infinity holds 2047, the largest number 11 bits can hold, so adding one carries into bit 63. No finite value reaches that bit, and one test of it after the group answers for all 4096 values.

The loop could stop at the first bad value. The new check stops at the end of the group that holds it. A caller sees no difference, because every value that is not finite raises the same `std::invalid_argument` with the same message. The CPU, CUDA and SYCL paths each held a copy of the loop, and all three now call the one function.

The assembly of the two programs shows how they differ. MSVC compiles `std::isfinite` to a call of the C runtime function `_dclass`, so for each value the old loop makes that call, tests its answer and may leave. The new loop holds no call and takes 13 instructions for four values, with two values in each register, and it tests once for each group. That is a reading of the compiled code. The session does not say how much of the time any of these differences carries.

[`tests/finite_check.cpp`](../tests/finite_check.cpp) compares what the function and the old loop raise: at lengths around 4096 with each kind of bad value in five places, for every exponent with both signs, and on random bit patterns. It also checks that the function sets no floating point status flag. The contract tests are the same at both timed commits. They and that test passed at `7bde1db0710d26f4bb6464f0a25d2652d28bc44e` on the same computer before the session. The message of commit `0a3c08253671ba233a0c6750169af36133bcf7b8` gives the counts.

## How the session ran

The protocol and its [forecast](evidence/finite-check-forecast.json) were committed at `93a3c74bdfff4e8708d43d988b63d4bafa4680ae`. The session ran from 16:20:10 to 16:20:22 UTC, after load readings of 12, 9 and 20 percent in a row. The build before the change is commit `93a3c74bdfff4e8708d43d988b63d4bafa4680ae` and the build after it is commit `7bde1db0710d26f4bb6464f0a25d2652d28bc44e`, both made by MSVC 19.44.35228.0 in Release with the same settings from the same benchmark source, so the two programs differ by the new header alone. Eight blocks ran in the order before, after, after, before, before, after, after, before. Each block is one process that times check finite and then the range check, 21 times for each input and size. Iteration 0 is kept and left out of every result, which leaves 80 warm samples in each set.

The plain input is the one the CUDA benchmark gives masked reduce. The rejected input is the same with NaN at index 0, and its time includes the throw and the catch. The [samples](evidence/finite-check.csv) are kept as the session wrote them, and the [receipt](evidence/finite-check-execution.json) names both binaries by SHA-256. The processor was an AMD Ryzen 7 7800X3D 8-Core Processor, on a working desktop with no game open. The processor's load read 4 to 21 percent before the first block and after each one. The clock moved in steps of 100 ns.

## Results

Every value is a median in microseconds with the middle half of its samples, measured on a working desktop with load readings of 4 to 21 percent. A size of 32 means 32 by 32 values. The range check is the same code in both builds, and its median was still up to 2 percent higher after the change.

The protocol counts the change as faster only if the median of check finite on the plain input is lower at all three sizes and, at 1024 by 1024, its upper quartile after the change lies below the lower quartile before it. Both hold. The protocol also asks that the contract tests are unchanged and pass after the change, together with `tests/finite_check.cpp`. That holds too, so the change stays in the code.

On the plain input:

| Step | Size | Before, us | Middle half | After, us | Middle half | Before over after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| check finite | 32 | 1.50 | 1.400 to 1.500 | 0.10 | 0.100 to 0.200 | 15.00 |
| check finite | 256 | 91.20 | 90.900 to 92.325 | 8.30 | 8.075 to 11.050 | 10.99 |
| check finite | 1024 | 1,461.15 | 1,458.600 to 1,491.250 | 149.20 | 148.250 to 157.625 | 9.79 |
| range check | 32 | 0.40 | 0.400 to 0.500 | 0.40 | 0.400 to 0.500 | 1.00 |
| range check | 256 | 26.20 | 26.100 to 26.500 | 26.70 | 26.275 to 33.000 | 0.98 |
| range check | 1024 | 421.05 | 418.500 to 432.725 | 429.55 | 426.075 to 440.525 | 0.98 |

On the rejected input, which decides nothing and on which the range check never runs:

| Step | Size | Before, us | Middle half | After, us | Middle half | Before over after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| check finite | 32 | 1.80 | 1.800 to 1.925 | 2.10 | 2.000 to 2.400 | 0.86 |
| check finite | 256 | 1.80 | 1.800 to 1.900 | 2.40 | 2.400 to 2.500 | 0.75 |
| check finite | 1024 | 1.90 | 1.800 to 3.100 | 2.40 | 2.400 to 3.700 | 0.79 |

## The predictions

The forecast came from the [range check session](range-check-results.md). It expected the old loop and the range check to repeat their published medians. For the new check it scaled the published range check by 13 over 44, the instructions the two loops run for four values. A prediction misses when the measured median lies more than 25 percent of the prediction from it. The rules for the reasons were committed with the protocol, before the first sample, and the first one that applies counts. A miss smaller than one step of the clock is given to the clock. The next rule feeds this session's own medians of the build before the change into the forecast. The miss is given to the session if the measurement lies within 25 percent of the value this rule gives, and that value lies closer to the measurement than half the distance of the prediction. A miss of the build before the change therefore goes to the session unless the clock takes it. Any other miss is not explained.

9 of the 12 predictions fell within 25 percent. All three misses are at 32 by 32. The new check was predicted at 177 ns and measured at 100 ns, which is closer than one step of the clock. The range check was predicted at 0.60 us and measured at 0.40 us in both builds, so the rule gives both of those misses to the session.

| Build | Size | Step | Predicted, us | Measured, us | Error | Reason for a miss |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| before | 32 | check finite | 1.80 | 1.50 | -16.7% | within 25% |
| before | 32 | range check | 0.60 | 0.40 | -33.3% | session |
| before | 256 | check finite | 94.20 | 91.20 | -3.2% | within 25% |
| before | 256 | range check | 27.10 | 26.20 | -3.3% | within 25% |
| before | 1024 | check finite | 1,621.00 | 1,461.15 | -9.9% | within 25% |
| before | 1024 | range check | 459.50 | 421.05 | -8.4% | within 25% |
| after | 32 | check finite | 0.18 | 0.10 | -43.6% | clock step |
| after | 32 | range check | 0.60 | 0.40 | -33.3% | session |
| after | 256 | check finite | 8.01 | 8.30 | +3.7% | within 25% |
| after | 256 | range check | 27.10 | 26.70 | -1.5% | within 25% |
| after | 1024 | check finite | 135.76 | 149.20 | +9.9% | within 25% |
| after | 1024 | range check | 459.50 | 429.55 | -6.5% | within 25% |

## Limits

This is one session with one compiler on one processor, on a working desktop whose load moved while it ran. The new median at 32 by 32 on the plain input is one step of the clock, so its ratio of 15.00 in the table is rough. A median of two steps would halve it. This session did not time GCC or Clang, which compile both forms in their own way. A [later session](host-check-compilers-results.md) timed them on December 26, 2026 (UTC). Nothing here is a claim about the SYCL path or about Linux. The session times the check alone, and nothing here is a claim about the complete call of masked reduction or the stencil. The check input times of masked reduce and the stencil on the [generation 4 page](cuda-gen4-results.md) and the [split page](cuda-split-results.md) and the check finite times on the [range check page](range-check-results.md) come from the old loop and stay as they are. There are no hardware counters, so the page names no cause for any time.

## Reproduce

`python tools/report_finite_check.py --check` checks the samples, the protocol and the forecast against the receipt, recomputes this page and the check table, and fails if either differs. `--write` regenerates both, and with no argument it prints the answers. `python tools/validate_evidence.py` runs the same check. None of them runs a workload.
