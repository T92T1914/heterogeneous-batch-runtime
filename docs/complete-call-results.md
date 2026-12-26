# Complete calls before and after the faster host checks

A complete masked reduction at 1024 by 1024 fell from 5,071.15 to 872.35 us on the CPU and from 5,952.90 to 1,842.65 us on CUDA after its two host checks were made faster. The cuts are 82.8 and 69.0 percent of the median call. The stencil makes one of the two checks, and its calls at that size fell by 27.9 percent on the CPU and 31.6 percent on CUDA. At 32 by 32 only the masked reduction on the CPU came out faster. The other three medians there rose by 2.9 to 5.8 percent. On each side, CPU or CUDA, at least one histogram call moved by more, and the histogram makes no check.

Which side is faster did not change at any size. CUDA is ahead for the stencil at 1024 by 1024, and the CPU is ahead everywhere else. For masked reduction at 1024 by 1024 the CPU is further ahead than before. Both calls lost about the same time, 4,198.80 and 4,110.25 us, so the CUDA call went from 1.17 to 2.11 times the CPU call.

One session on December 26, 2026 (UTC) timed a build from before both changes beside a build of `main` with them. Its protocol and its forecast were committed before the first sample. 12 of the 60 predictions are about calls the changes reach, and 10 of those fell within 25 percent. The other 48 expect a published median to repeat, and 44 of them did within 25 percent. The computer was a working desktop, with processor readings of 8 to 51 percent and graphics card readings of 3 to 17 percent.

## What was timed

A complete call starts with the input in host memory and ends with the result in host memory. Its time is one interval of the host clock, from before the call until its result is released. It covers the checks of the input, the allocations, the work itself and that release. On CUDA that includes the copies, the synchronization and the cleanup. The CPU calls run on up to two threads.

Masked reduction makes two host checks before its work. The check for NaN and infinity rejects an input that has either, and the range check rejects one whose selected absolute sum could leave the binary64 range. The stencil makes the first check alone. The histogram counts bytes and makes neither, so its calls are the control. The change in their medians shows how far a median moves between the two builds when no check is involved.

Pull request [#85](https://github.com/T92T1914/heterogeneous-batch-runtime/pull/85) changed the range check and [#93](https://github.com/T92T1914/heterogeneous-batch-runtime/pull/93) the check for NaN and infinity. The [range check page](range-check-results.md) and the [finite check page](finite-check-results.md) give each change and its time alone. The CPU and CUDA paths call the same two functions, so both paths changed. Between the two timed commits, `src` and `include` differ in the two checks and their callers alone.

## How the session ran

The [protocol](complete-call-protocol.json) and the [forecast](evidence/complete-call-forecast.json) were committed at `88b29b6698d55bce793fc2bdf44c07dea901cbeb`, and the rules that decide every answer below were committed with them in [`tools/report_complete_call.py`](../tools/report_complete_call.py). The session ran from 04:53:45 to 04:54:42 UTC. The build before the changes is commit `0d1e7d66ad3fcaa15878968289d19b77bc000d0b`, and the build after them is commit `cec03dd05f57c0f0c66ada12a76d789d5ed09e63`. Both were made by MSVC 19.44.35228.0 and nvcc 13.2.86 with the same settings, and every contract test of each build passed right before the session. The complete calls of both builds come from one benchmark source. The checks alone come from two programs. The one in the build before the changes has a copy of the old loop for NaN and infinity, and the one in the build after them calls the library's own check.

32 blocks ran, 16 of each build, in the order before, after, after, before, repeated 8 times. Each block is one process that makes every complete call 6 times and one that times the host checks alone, 21 times for each of two inputs at each size. Before the changes the second input is one that would send the new range check to its old loop. After them it is one the check for NaN and infinity rejects. The rows of the second input are kept and not used here. Iteration 0 of every process is kept and left out of every result. That leaves 80 warm samples of each call and 320 of each check in each build.

The processor was an AMD Ryzen 7 7800X3D 8-Core Processor, and the card was an NVIDIA GeForce RTX 4090 with driver 621.47. No game was open. The session waited for three readings in a row with the processor and the card under 30 percent. They were 17, 13 and 17 percent for the processor and 17, 14 and 15 percent for the card. Before the first block and after each one, the processor read 8 to 51 percent and the card 3 to 17 percent. 7 of the 33 processor readings were over 30 percent, 3 of them after a block of the build before the changes and 4 after a block of the build after them. The PCIe link read generation 4 with 16 lanes during the calls of every block, 4 to 6 times in each. The clock moved in steps of 100 ns.

The [calls](evidence/complete-call-calls.csv), the [host checks](evidence/complete-call-checks.csv) and the [link readings](evidence/complete-call-link.csv) are kept as the session wrote them. The [receipt](evidence/complete-call-execution.json) records the SHA-256 of all four programs and of the three files.

## Before and after

Every value is a median in microseconds with the middle half of its samples, from the lower to the upper quartile. A size of 32 means 32 by 32 values. A call is faster after the changes when its median is lower and its middle half lies wholly below the one before them. The control is the largest move among the histogram calls of the same size on the same side, CPU or CUDA. Where the control moved as much as the call or more, the session cannot tell.

8 of the 12 calls that make a check came out faster, and none came out slower. The stencil on CUDA at 256 by 256 has a median 13.6 percent lower, but its middle halves meet, so the rule does not count it as faster. The other 3 are at 32 by 32. Their medians rose by 2.9 to 5.8 percent and the control moved by more, so the session cannot tell.

| Workload | Path | Size | Before, us | Middle half | After, us | Middle half | Move | Control | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| masked reduction | CPU | 32 | 6.50 | 6.400 to 7.200 | 2.40 | 2.375 to 2.500 | -63.1% | 16.7% | faster |
| masked reduction | CPU | 256 | 418.25 | 404.450 to 442.625 | 157.55 | 145.925 to 175.900 | -62.3% | 6.1% | faster |
| masked reduction | CPU | 1024 | 5,071.15 | 4,988.350 to 5,231.650 | 872.35 | 841.350 to 980.975 | -82.8% | 5.3% | faster |
| masked reduction | CUDA | 32 | 432.10 | 404.200 to 477.675 | 444.70 | 417.450 to 488.725 | +2.9% | 3.6% | cannot tell |
| masked reduction | CUDA | 256 | 824.45 | 779.400 to 880.750 | 542.55 | 497.850 to 585.650 | -34.2% | 3.7% | faster |
| masked reduction | CUDA | 1024 | 5,952.90 | 5,789.350 to 6,237.400 | 1,842.65 | 1,775.775 to 2,045.275 | -69.0% | 3.6% | faster |
| stencil | CPU | 32 | 91.80 | 75.875 to 110.725 | 97.10 | 73.075 to 114.375 | +5.8% | 16.7% | cannot tell |
| stencil | CPU | 256 | 285.50 | 264.050 to 311.150 | 201.05 | 171.800 to 221.975 | -29.6% | 6.1% | faster |
| stencil | CPU | 1024 | 5,111.35 | 4,847.425 to 5,447.975 | 3,687.50 | 3,529.125 to 3,931.125 | -27.9% | 5.3% | faster |
| stencil | CUDA | 32 | 413.00 | 385.525 to 444.000 | 426.10 | 398.600 to 468.675 | +3.2% | 3.6% | cannot tell |
| stencil | CUDA | 256 | 665.30 | 634.000 to 713.550 | 574.95 | 549.625 to 636.075 | -13.6% | 3.7% | not apart |
| stencil | CUDA | 1024 | 4,572.95 | 4,426.200 to 4,745.100 | 3,129.35 | 2,991.325 to 3,303.175 | -31.6% | 3.6% | faster |

### The control

None of the 18 histogram calls came out faster or slower by the same rule. 15 of their medians rose and 3 fell, and the median of the 18 moves is a rise of 2.7 percent. The session does not explain it. The two largest moves are 16.7 percent, on the CPU at 32 by 32, where the median went from 0.60 to 0.70 us. That is one step of the clock. The others moved by 0.3 to 6.1 percent.

| Workload | Path | Size | Before, us | Middle half | After, us | Middle half | Move | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| histogram, uniform | CPU | 32 | 0.60 | 0.600 to 0.700 | 0.70 | 0.600 to 0.800 | +16.7% | not apart |
| histogram, uniform | CPU | 256 | 101.45 | 89.900 to 117.875 | 107.60 | 91.350 to 124.300 | +6.1% | not apart |
| histogram, uniform | CPU | 1024 | 318.70 | 301.725 to 364.150 | 323.00 | 296.175 to 378.925 | +1.3% | not apart |
| histogram, uniform | CUDA, global bins | 32 | 399.05 | 373.475 to 447.925 | 413.35 | 391.525 to 458.950 | +3.6% | not apart |
| histogram, uniform | CUDA, global bins | 256 | 418.80 | 385.925 to 454.650 | 427.00 | 393.800 to 467.650 | +2.0% | not apart |
| histogram, uniform | CUDA, global bins | 1024 | 603.05 | 572.350 to 658.050 | 610.65 | 587.925 to 665.725 | +1.3% | not apart |
| histogram, uniform | CUDA, shared bins | 32 | 407.90 | 375.550 to 441.325 | 406.65 | 384.250 to 447.575 | -0.3% | not apart |
| histogram, uniform | CUDA, shared bins | 256 | 404.60 | 380.400 to 449.825 | 419.70 | 393.375 to 450.325 | +3.7% | not apart |
| histogram, uniform | CUDA, shared bins | 1024 | 591.20 | 551.700 to 653.275 | 612.40 | 563.825 to 655.300 | +3.6% | not apart |
| histogram, one bin | CPU | 32 | 0.60 | 0.600 to 0.700 | 0.70 | 0.600 to 0.700 | +16.7% | not apart |
| histogram, one bin | CPU | 256 | 113.80 | 84.500 to 131.200 | 113.35 | 90.375 to 132.000 | -0.4% | not apart |
| histogram, one bin | CPU | 1024 | 338.15 | 304.775 to 387.175 | 356.05 | 311.550 to 428.550 | +5.3% | not apart |
| histogram, one bin | CUDA, global bins | 32 | 396.45 | 370.850 to 426.750 | 407.85 | 378.525 to 439.200 | +2.9% | not apart |
| histogram, one bin | CUDA, global bins | 256 | 411.05 | 383.650 to 456.350 | 413.35 | 387.800 to 458.275 | +0.6% | not apart |
| histogram, one bin | CUDA, global bins | 1024 | 611.00 | 571.350 to 684.800 | 627.05 | 588.400 to 685.375 | +2.6% | not apart |
| histogram, one bin | CUDA, shared bins | 32 | 417.50 | 397.700 to 454.425 | 422.05 | 400.800 to 461.150 | +1.1% | not apart |
| histogram, one bin | CUDA, shared bins | 256 | 504.70 | 476.175 to 564.300 | 503.30 | 482.625 to 552.175 | -0.3% | not apart |
| histogram, one bin | CUDA, shared bins | 1024 | 682.75 | 654.250 to 742.375 | 701.75 | 668.500 to 774.625 | +2.8% | not apart |

## The share of the checks

The share is the median time of the checks a workload makes over its median complete call in the same build. The checks were timed alone beside the calls, and a check timed alone can take longer than inside a call, so each share is an estimate.

At 1024 by 1024 the checks of masked reduction were 91.3 percent of the CPU call and 77.8 percent of the CUDA call. They are 66.6 and 31.5 percent now, so by this estimate the checks are still more than half of the CPU call. For the stencil the share fell from 30.1 to 3.7 percent on the CPU and from 33.7 to 4.4 percent on CUDA. At 32 by 32 the old checks were about 1.0 percent of a CUDA call or less. The new check of the stencil is one step of the clock there, so its share at that size is rough.

What the calls lost at 1024 by 1024 is close to what the checks lost alone. The checks of masked reduction took 4,050.15 us less, against 4,198.80 us for the CPU call and 4,110.25 us for the CUDA call. The check of the stencil took 1,403.05 us less, against 1,423.85 and 1,443.60 us.

| Workload | Path | Size | Checks before, us | Share before | Checks after, us | Share after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| masked reduction | CPU | 32 | 4.40 | 67.7% | 0.60 | 25.0% |
| masked reduction | CPU | 256 | 283.05 | 67.7% | 34.90 | 22.2% |
| masked reduction | CPU | 1024 | 4,631.15 | 91.3% | 581.00 | 66.6% |
| masked reduction | CUDA | 32 | 4.40 | 1.0% | 0.60 | 0.1% |
| masked reduction | CUDA | 256 | 283.05 | 34.3% | 34.90 | 6.4% |
| masked reduction | CUDA | 1024 | 4,631.15 | 77.8% | 581.00 | 31.5% |
| stencil | CPU | 32 | 1.50 | 1.6% | 0.10 | 0.1% |
| stencil | CPU | 256 | 95.10 | 33.3% | 7.80 | 3.9% |
| stencil | CPU | 1024 | 1,540.45 | 30.1% | 137.40 | 3.7% |
| stencil | CUDA | 32 | 1.50 | 0.4% | 0.10 | under 0.1% |
| stencil | CUDA | 256 | 95.10 | 14.3% | 7.80 | 1.4% |
| stencil | CUDA | 1024 | 1,540.45 | 33.7% | 137.40 | 4.4% |

## CPU against CUDA

On one input, the CPU or CUDA is ahead in a build when the middle halves of the two calls lie apart. The two are level otherwise. One side was ahead in both builds in all 18 comparisons, and it was the same side each time. The last two columns give the side the forecast expected ahead, and it was right about every one. The forecast takes the same time off both calls, so it could not have predicted a change.

The [report of September 29, 2026](results-2026-09-29.md) has the CPU ahead for the stencil at 1024 by 1024, at 4.6808 against 5.2319 ms. This session has CUDA ahead there before the changes as well as after them, so the checks did not turn that order. Nothing here explains the difference between the two sessions.

| Workload | CUDA path | Size | Ahead before | Ahead after | Order | Expected before | Expected after |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| masked reduction | CUDA | 32 | CPU | CPU | held | CPU, right | CPU, right |
| masked reduction | CUDA | 256 | CPU | CPU | held | CPU, right | CPU, right |
| masked reduction | CUDA | 1024 | CPU | CPU | held | CPU, right | CPU, right |
| stencil | CUDA | 32 | CPU | CPU | held | CPU, right | CPU, right |
| stencil | CUDA | 256 | CPU | CPU | held | CPU, right | CPU, right |
| stencil | CUDA | 1024 | CUDA | CUDA | held | CUDA, right | CUDA, right |
| histogram, uniform | CUDA, global bins | 32 | CPU | CPU | held | CPU, right | CPU, right |
| histogram, uniform | CUDA, global bins | 256 | CPU | CPU | held | CPU, right | CPU, right |
| histogram, uniform | CUDA, global bins | 1024 | CPU | CPU | held | CPU, right | CPU, right |
| histogram, uniform | CUDA, shared bins | 32 | CPU | CPU | held | CPU, right | CPU, right |
| histogram, uniform | CUDA, shared bins | 256 | CPU | CPU | held | CPU, right | CPU, right |
| histogram, uniform | CUDA, shared bins | 1024 | CPU | CPU | held | CPU, right | CPU, right |
| histogram, one bin | CUDA, global bins | 32 | CPU | CPU | held | CPU, right | CPU, right |
| histogram, one bin | CUDA, global bins | 256 | CPU | CPU | held | CPU, right | CPU, right |
| histogram, one bin | CUDA, global bins | 1024 | CPU | CPU | held | CPU, right | CPU, right |
| histogram, one bin | CUDA, shared bins | 32 | CPU | CPU | held | CPU, right | CPU, right |
| histogram, one bin | CUDA, shared bins | 256 | CPU | CPU | held | CPU, right | CPU, right |
| histogram, one bin | CUDA, shared bins | 1024 | CPU | CPU | held | CPU, right | CPU, right |

## The predictions

The forecast took the complete calls of the [split session](cuda-split-results.md) of December 16, 2026 as the calls before the changes. For the calls after them it subtracted the check input step of that session and added the new checks as the [finite check session](finite-check-results.md) timed them. The CPU calls have no published steps, so they lose the same time in the forecast as the CUDA calls. The step was timed inside a CUDA call and the new checks alone in a loop, so the two were not timed alike.

A prediction misses when the measured median lies more than 25 percent of the prediction from it. The rules for the reasons were committed before the first sample, and the first one that applies counts. A miss smaller than one step of the clock gets the reason "clock step". The next rule feeds this session's own calls and checks into the forecast. The miss gets the reason "session" if the measurement lies within 25 percent of the value this rule gives, and that value is less than half as far from the measurement as the prediction is. Any other miss is not explained. The reason "session" means that this session's own times predict the measurement better than the published ones do. It does not say why the times differ.

For the build before the changes the rule gives back this session's own median, so a miss there gets the reason "session" unless it is smaller than one step of the clock. For a histogram call after the changes it gives the median before them, so there the reason "session" means only that the two builds agree.

12 of the 60 predictions are about calls the changes reach, and 10 of those fell within 25 percent. The other 48 expect a published median to repeat, and 44 of them did within 25 percent. All 6 misses are CPU calls, and each of them gets the reason "session". 4 of them are of the two kinds above. All 36 predictions of a CUDA call fell within 25 percent.

Masked reduction on the CPU at 1024 by 1024 was predicted at 1,454.60 us after the changes and measured at 872.35 us, 40.0 percent less. The forecast took 4,239.00 us off for the old checks, the step as it was timed inside a CUDA call. Timed alone in this session they took 4,631.15 us, and with this session's own times the rule gives 1,021.00 us. The call took 148.65 us less than that, which is not explained.

The stencil on the CPU at 32 by 32 was predicted at 73.40 us after the changes and measured at 97.10 us. Its median before the changes was already 91.80 us in this session.

The other four misses are histogram calls on the CPU, which make neither check. With every byte in one bin at 256 by 256 they took 40.7 to 41.3 percent longer than in the split session. With uniform bytes at 1024 by 1024 they took 30.7 to 31.6 percent less. Both builds missed alike, so the changes do not explain those four.

| Workload | Path | Size | Predicted before, us | Measured, us | Error | Predicted after, us | Measured, us | Error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| masked reduction | CPU | 32 | 7.30 | 6.50 | -11.0% | 3.00 | 2.40 | -20.0% |
| masked reduction | CPU | 256 | 408.75 | 418.25 | +2.3% | 175.80 | 157.55 | -10.4% |
| masked reduction | CPU | 1024 | 5,113.05 | 5,071.15 | -0.8% | 1,454.60 | 872.35 | -40.0%, session |
| masked reduction | CUDA | 32 | 413.50 | 432.10 | +4.5% | 409.20 | 444.70 | +8.7% |
| masked reduction | CUDA | 256 | 760.55 | 824.45 | +8.4% | 527.60 | 542.55 | +2.8% |
| masked reduction | CUDA | 1024 | 5,889.05 | 5,952.90 | +1.1% | 2,230.60 | 1,842.65 | -17.4% |
| stencil | CPU | 32 | 74.90 | 91.80 | +22.6% | 73.40 | 97.10 | +32.3%, session |
| stencil | CPU | 256 | 300.15 | 285.50 | -4.9% | 215.40 | 201.05 | -6.7% |
| stencil | CPU | 1024 | 5,282.00 | 5,111.35 | -3.2% | 3,921.10 | 3,687.50 | -6.0% |
| stencil | CUDA | 32 | 389.15 | 413.00 | +6.1% | 387.65 | 426.10 | +9.9% |
| stencil | CUDA | 256 | 644.20 | 665.30 | +3.3% | 559.45 | 574.95 | +2.8% |
| stencil | CUDA | 1024 | 4,807.00 | 4,572.95 | -4.9% | 3,446.10 | 3,129.35 | -9.2% |
| histogram, uniform | CPU | 32 | 0.60 | 0.60 | +0.0% | 0.60 | 0.70 | +16.7% |
| histogram, uniform | CPU | 256 | 92.50 | 101.45 | +9.7% | 92.50 | 107.60 | +16.3% |
| histogram, uniform | CPU | 1024 | 465.90 | 318.70 | -31.6%, session | 465.90 | 323.00 | -30.7%, session |
| histogram, uniform | CUDA, global bins | 32 | 339.70 | 399.05 | +17.5% | 339.70 | 413.35 | +21.7% |
| histogram, uniform | CUDA, global bins | 256 | 436.60 | 418.80 | -4.1% | 436.60 | 427.00 | -2.2% |
| histogram, uniform | CUDA, global bins | 1024 | 616.25 | 603.05 | -2.1% | 616.25 | 610.65 | -0.9% |
| histogram, uniform | CUDA, shared bins | 32 | 360.10 | 407.90 | +13.3% | 360.10 | 406.65 | +12.9% |
| histogram, uniform | CUDA, shared bins | 256 | 387.85 | 404.60 | +4.3% | 387.85 | 419.70 | +8.2% |
| histogram, uniform | CUDA, shared bins | 1024 | 566.80 | 591.20 | +4.3% | 566.80 | 612.40 | +8.0% |
| histogram, one bin | CPU | 32 | 0.60 | 0.60 | +0.0% | 0.60 | 0.70 | +16.7% |
| histogram, one bin | CPU | 256 | 80.55 | 113.80 | +41.3%, session | 80.55 | 113.35 | +40.7%, session |
| histogram, one bin | CPU | 1024 | 407.55 | 338.15 | -17.0% | 407.55 | 356.05 | -12.6% |
| histogram, one bin | CUDA, global bins | 32 | 368.85 | 396.45 | +7.5% | 368.85 | 407.85 | +10.6% |
| histogram, one bin | CUDA, global bins | 256 | 378.50 | 411.05 | +8.6% | 378.50 | 413.35 | +9.2% |
| histogram, one bin | CUDA, global bins | 1024 | 606.75 | 611.00 | +0.7% | 606.75 | 627.05 | +3.3% |
| histogram, one bin | CUDA, shared bins | 32 | 409.80 | 417.50 | +1.9% | 409.80 | 422.05 | +3.0% |
| histogram, one bin | CUDA, shared bins | 256 | 449.20 | 504.70 | +12.4% | 449.20 | 503.30 | +12.0% |
| histogram, one bin | CUDA, shared bins | 1024 | 647.65 | 682.75 | +5.4% | 647.65 | 701.75 | +8.4% |

## Limits

This is one session on one computer with one processor, one card, one compiler and one driver. It ran on a working desktop whose load moved. The clocks of the processor and the card were not locked. There was no profiler trace and there are no hardware counters, so this page gives no cause for the time outside the checks or for a difference from an earlier session.

Three square sizes were timed and nothing between, above or below them. No complete call was timed on an input the checks reject, or on one that sends the range check to its old loop. The SYCL path makes the same two checks and was not timed. The results of [September 29, 2026](results-2026-09-29.md) and the [generation 4 page](cuda-gen4-results.md) come from builds before both changes and keep their numbers.

## Reproduce

`python tools/write_complete_call_page.py --check` checks the samples, the protocol, the forecast and the rules against the receipt, recomputes this page and the [table of the predictions](evidence/complete-call-forecast-check.csv), and fails if either differs. `--write` regenerates both, and with no argument it prints the answers. `python tools/validate_evidence.py` runs the same check. None of them runs a workload.
