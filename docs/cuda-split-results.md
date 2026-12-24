# The split probe session

This page answers the three questions of the [split probe protocol](cuda-split-protocol.json): what the copy back step of one complete CUDA call is made of, what the reuse context `CudaHistogramContext` saves, and which part of check input takes the time for masked reduce. Each answer comes from one session on December 16, 2026, set beside 192 predictions that were committed before its first sample. It follows the [fixed cost section](cuda-gen4-results.md#what-the-fixed-cost-is-made-of) of the generation 4 page, and its predictions start from that section's probe session.

At 32 by 32 the copy back step is mostly the wait for the kernels, 160.3 to 181.8 us of it, while the copy that follows takes 9.9 to 16.6 us. Through the reuse context the histogram calls at 32 by 32 take 34.3 to 58.5 us, against 358.9 to 368.5 us for the same calls without the context in the probe build, and beyond the steps a context call does not take, most of what it saves is in the copy to the host. The range check takes 66.5% to 69.4% of check input for masked reduce at every size. Of the 192 predictions, 116 missed, 12 of them because the measured median is zero, and 102 of the misses are in the context build, whose forecast expected it to save the steps it does not take and nothing more.

<picture>
  <source media="(max-width: 680px)" srcset="cuda-split-steps-obscur-narrow.png">
  <img src="cuda-split-steps-obscur.png" alt="Two bar charts at 32 by 32 on one scale in microseconds. The first splits the copy back step of each of the six conditions into the wait for the kernels, a filled bar, and the copy to the host that follows, an open bar. The second sets each histogram condition's probe build call, an open bar, beside its forecast, a dashed bar, and its call through the reuse context, a filled bar. The tables below hold every value." width="900">
</picture>

## How the session ran

The protocol and the forecast were committed together at `b2e5eef94ba7f8851aa901837d09b43a3757b0ba`, 51 hours before the session started at 07:19:51 UTC from source `1e2e61f502ff98be2a7e33fb6375a6f4001fa3ce`. Sixteen blocks ran in the order call, probe, wait, context, context, wait, probe, call, call, probe, wait, context, context, wait, probe, call. Each block is one process that runs the 180 rows of the September protocol, so each build has 20 warm samples of every condition and size, and iteration 0 is left out as on every earlier page. The four builds are the complete call with no probe point, the probe build of the [fixed cost probe](cuda-probe-protocol.json), a wait build that calls `cudaEventSynchronize` on the event after the last kernel and reads the clock before the copy to the host, and a context build that sends every CUDA histogram call through one `CudaHistogramContext` for each backend, side and distribution. The wait and context builds also read the clock after the finite check of masked reduce. All sixteen blocks exited 0 and the session passed.

The [execution receipt](evidence/cuda-split-execution.json) names the four binaries by SHA-256, MSVC 19.44.35228.0 and the CUDA compiler NVIDIA 13.2.86, the driver 621.47, and hardware accelerated GPU scheduling as the registry holds it, value 2, which reads on. The runner read that value once, before the first block, so every sample of the session ran after a reading of on, and it never wrote the value. nvidia-smi read the link every 50 ms, and all 107 readings gave generation 4 with 16 lanes. The session ran on a working desktop with no game, at 4 to 19 percent GPU utilization and 5581 to 5940 MiB in use, from the 139 readings nvidia-smi took beside the session and before and after each block. By their own calibration the probe blocks read the clock in 16.7 to 20.4 ns, in steps of 100 ns, and spent 17.0 to 28.4 ns on a probe point. The [calls](evidence/cuda-split-calls.csv) and the [steps](evidence/cuda-split-steps.csv) are kept as the session wrote them.

## How the predictions are scored

[`tools/forecast_cuda_split.py`](../tools/forecast_cuda_split.py) wrote the [forecast](evidence/cuda-split-forecast.json) from the published probe session alone. Each prediction is the median of 20 warm samples of one step, one sum of steps or the complete call, for one build, condition and size. The error is the prediction over the measured median, less one, and a prediction misses when the error lies beyond 25 percent either way or the measured median is zero. Every prediction, its measurement, its error and the reason for each miss are in the [check table](evidence/cuda-split-forecast-check.csv).

The reasons were written after the session and before this page. Each names what carries a miss and none names a cause. Under 1 us means the prediction and the measurement both lie under 1 us, fewer than ten steps of the clock. Session means that the forecast's own rule, fed with the medians of this session's probe build in place of the published ones, lands within 25 percent of the measurement, so the change between the two sessions carries the miss. Not explained is everything else. A miss takes the first of these that fits, in this order.

| Question | Predictions | Within 25% | Under 1 us | Session | Not explained |
| --- | ---: | ---: | ---: | ---: | ---: |
| The copy back step | 54 | 40 | 0 | 4 | 10 |
| Check input of masked reduce | 18 | 18 | 0 | 0 | 0 |
| The reuse context | 120 | 18 | 40 | 4 | 58 |

76 predictions fell within 25 percent. Of the 116 misses, 40 are under 1 us, 8 are carried by the session and 68 are not explained.

## The copy back step

In the plain call the copy to the host goes to pageable memory and returns only once the copy is done, so its step also holds the wait for the kernels and for the copy to the device before them. The wait build splits that step in two. At 32 by 32 the wait holds 91% to 95% of the two, between 160.3 and 181.8 us, and the copy that follows takes 9.9 to 16.6 us. The copy outweighs the wait only for the stencil at 1024 by 1024, which brings 8 MiB back to the host. Every value is in microseconds, the median of 20 warm samples.

| Condition | Size | Wait for kernels, predicted | Measured | Copy to host, predicted | Measured | Sum, predicted | Measured | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| masked reduce | 32 | 133.6 | 172.3 | 17.9 | 16.6 | 151.5 | 188.3 | none |
| masked reduce | 256 | 292.8 | 227.9 | 21.0 | 10.4 | 313.8 | 238.4 | wait +28.5% (session), copy +101.8% (not explained), sum +31.6% (session) |
| masked reduce | 1024 | 69.6 | 75.3 | 9.3 | 8.1 | 78.9 | 83.5 | none |
| stencil | 32 | 149.6 | 171.3 | 29.2 | 11.1 | 178.8 | 182.2 | copy +162.8% (not explained) |
| stencil | 256 | 211.2 | 232.0 | 70.7 | 46.8 | 281.9 | 277.6 | copy +51.0% (not explained) |
| stencil | 1024 | 202.6 | 201.1 | 465.1 | 435.0 | 667.7 | 652.4 | none |
| histogram, uniform, global bins | 32 | 130.0 | 167.1 | 20.6 | 10.7 | 150.6 | 178.3 | copy +92.6% (session) |
| histogram, uniform, global bins | 256 | 145.8 | 170.9 | 17.9 | 14.3 | 163.8 | 188.9 | copy +25.3% (not explained) |
| histogram, uniform, global bins | 1024 | 234.6 | 278.1 | 70.2 | 47.4 | 304.8 | 327.6 | copy +48.2% (not explained) |
| histogram, uniform, shared bins | 32 | 142.8 | 162.1 | 19.6 | 10.4 | 162.4 | 173.8 | copy +88.5% (session) |
| histogram, uniform, shared bins | 256 | 158.4 | 170.9 | 19.6 | 14.5 | 178.1 | 184.8 | copy +35.4% (not explained) |
| histogram, uniform, shared bins | 1024 | 237.7 | 239.6 | 69.4 | 48.0 | 307.1 | 290.7 | copy +44.5% (not explained) |
| histogram, one bin, global bins | 32 | 184.8 | 160.3 | 14.8 | 11.6 | 199.6 | 176.2 | copy +28.0% (not explained) |
| histogram, one bin, global bins | 256 | 159.2 | 158.3 | 18.0 | 20.4 | 177.2 | 179.0 | none |
| histogram, one bin, global bins | 1024 | 230.1 | 253.5 | 71.8 | 44.8 | 301.9 | 297.8 | copy +60.4% (not explained) |
| histogram, one bin, shared bins | 32 | 200.0 | 181.8 | 11.3 | 9.9 | 211.3 | 192.2 | none |
| histogram, one bin, shared bins | 256 | 266.5 | 250.2 | 13.3 | 12.1 | 279.8 | 262.7 | none |
| histogram, one bin, shared bins | 1024 | 324.8 | 337.6 | 70.5 | 44.4 | 395.2 | 382.8 | copy +58.7% (not explained) |

The sum of the two steps lands within 25 percent of its prediction, the published copy to the host step, in 17 of 18 conditions and sizes, and the wait alone within 25 percent of its own prediction in 17 of 18. The copy alone misses in 12 of 18, each time with the prediction over the measurement. The forecast took the copy from the probe session's download interval on the device clock, which runs from the event after the last kernel to the event after the copy. In this session the host step of the copy after the wait is shorter than the probe build's download interval in 17 of 18 conditions and sizes, and shorter than the wait build's own interval in all 18, so the device interval the forecast used and the host step it predicted do not time the same span. The protocol notes that the wait build's interval also holds the host's wake from the wait. The page names no cause for the rest of the gap.

## The reuse context

The protocol counts the allocation share as avoided as measured when the context build's median call lies below the probe build's by at least 75 percent of the probe build's medians of `cudaMalloc` and `cudaFree` together. It is avoided in 12 of 12 histogram conditions and sizes. Every value is in microseconds, and the probe build call is this session's.

| Condition | Size | Predicted call | Context call | Probe build call | Saving | 75% of cudaMalloc and cudaFree | Allocation share avoided as measured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| histogram, uniform, global bins | 32 | 210.4 | 40.2 | 368.5 | 328.2 | 107.3 | yes |
| histogram, uniform, global bins | 256 | 227.8 | 56.4 | 434.2 | 377.8 | 113.6 | yes |
| histogram, uniform, global bins | 1024 | 404.9 | 225.5 | 598.6 | 373.1 | 111.7 | yes |
| histogram, uniform, shared bins | 32 | 222.8 | 34.3 | 364.9 | 330.6 | 104.0 | yes |
| histogram, uniform, shared bins | 256 | 241.7 | 41.9 | 380.1 | 338.2 | 103.0 | yes |
| histogram, uniform, shared bins | 1024 | 402.4 | 219.9 | 550.2 | 330.3 | 109.6 | yes |
| histogram, one bin, global bins | 32 | 315.1 | 36.5 | 365.1 | 328.6 | 105.3 | yes |
| histogram, one bin, global bins | 256 | 242.7 | 44.2 | 379.6 | 335.4 | 105.0 | yes |
| histogram, one bin, global bins | 1024 | 411.0 | 218.4 | 601.1 | 382.6 | 115.5 | yes |
| histogram, one bin, shared bins | 32 | 243.4 | 58.5 | 358.9 | 300.5 | 98.2 | yes |
| histogram, one bin, shared bins | 256 | 338.2 | 141.8 | 529.8 | 388.0 | 126.4 | yes |
| histogram, one bin, shared bins | 1024 | 499.7 | 308.7 | 655.2 | 346.5 | 107.7 | yes |

The forecast predicted the context call as the published probe call less the published medians of the steps a context call does not take: the stream, the events, the device buffers and the drain in cleanup. Every context call missed, with the prediction more than 25 percent over the measurement. In all 12 conditions and sizes the context call saves more than this session's probe build spends in those steps, by 163.1 to 220.5 us, and the drop in the copy to the host step accounts for 77% to 95% of that excess. The context call's copy to the host step is shorter than the probe build's in all 12. It lands within 25 percent of the wait build's copy alone in 5 of the 8 conditions and sizes at 32 and 256 and in none of the 4 at 1024. The 3 at 32 and 256 that do not are all histograms of one bin, with global bins at 256 and with shared bins at 32 and 256. At 1024 the context's copy step takes 129.8 to 232.1 us against 44.4 to 48.0 us for the copy alone. Why the context's copy step is shorter than the probe build's, and why it matches the copy alone in some conditions and sizes and not in others, is not explained. There is no profiler trace, and the page claims nothing about what the driver does inside any call.

Each step the context call shares with the plain call was predicted as the published median of that step. The table gives each step's range over the 12 conditions and sizes, and the check table gives each one.

| Step | Measured, us | Predicted, us | Within 25% | Under 1 us | Session | Not explained |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| check input | 0.00 to 0.00 | 0.20 to 0.30 | 0 | 12 | 0 | 0 |
| allocate host result | 0.20 to 11.85 | 0.40 to 10.40 | 5 | 4 | 0 | 3 |
| cudaEventRecord | 13.10 to 19.35 | 20.85 to 31.00 | 0 | 0 | 1 | 11 |
| cudaMemcpyAsync to device | 3.40 to 42.70 | 6.50 to 44.60 | 4 | 0 | 0 | 8 |
| kernel launch | 3.85 to 6.75 | 7.80 to 10.10 | 0 | 0 | 0 | 12 |
| cudaMemcpyAsync to host | 9.35 to 232.10 | 150.60 to 395.25 | 0 | 0 | 0 | 12 |
| cudaStreamSynchronize | 2.65 to 3.40 | 2.40 to 2.70 | 9 | 0 | 3 | 0 |
| cudaEventElapsedTime | 0.30 to 0.50 | 0.60 to 0.70 | 0 | 12 | 0 | 0 |
| return and release result | 0.10 to 0.40 | 0.80 to 0.90 | 0 | 12 | 0 | 0 |

Check owner, the context's check of the calling thread and device, has no published counterpart and no prediction. Its median is 0.10 to 0.30 us.

## Check input of masked reduce

The wait and context builds read the clock after the finite check, so check input splits into check finite, which also holds the comparison of the two shapes, and the range check. The range check has the larger median at every size in both builds. At 1024 by 1024 in the wait build it takes 2963 us against 1489 us for check finite, 66.5% of the two medians together, and 69.1% in the context build. All 18 check input predictions fell within 25 percent. Every value is in microseconds.

| Build | Size | Check finite, predicted | Measured | Range check, predicted | Measured | Both, predicted | Measured | Larger part | Its share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| wait | 32 | 1.70 | 1.70 | 3.50 | 3.50 | 5.20 | 5.20 | range check | 67.3% |
| context | 32 | 1.70 | 1.70 | 3.50 | 3.85 | 5.20 | 5.55 | range check | 69.4% |
| wait | 256 | 93.65 | 93.00 | 173.25 | 187.75 | 266.90 | 280.95 | range check | 66.9% |
| context | 256 | 93.65 | 94.25 | 173.25 | 213.50 | 266.90 | 307.65 | range check | 69.4% |
| wait | 1024 | 1501.95 | 1489.30 | 2717.20 | 2962.90 | 4219.15 | 4473.55 | range check | 66.5% |
| context | 1024 | 1501.95 | 1510.25 | 2717.20 | 3377.45 | 4219.15 | 4947.10 | range check | 69.1% |

### What the range check is

The range check step is the call to `detail::reduction_range` in [`include/hbr/detail/validation.hpp`](../include/hbr/detail/validation.hpp) and part of one probe point's own cost, at most 28.4 ns by the calibration given above. In `cuda_masked_reduce` in [`src/cuda.cu`](../src/cuda.cu) the wait and context builds read the clock right after `finite` and again right after that call. The function walks the values in order. For each element the mask selects, it adds the absolute value to a running upper bound with a TwoSum step, rounds the bound up with `std::nextafter` when the rounding residual is positive, and throws if the sum or the bound is no longer finite. Each addition needs the bound the one before it left. The benchmark's mask selects every element whose index is not a multiple of three, which at 1024 by 1024 is 699,050 of 1,048,576 elements. In the wait build that comes to about 4.2 ns for each selected element in the range check and 1.4 ns for each element in check finite. These are medians divided by counts and not timings of single elements. That the chain of dependent additions takes the time is a reading of the code. The samples do not split the step any further, and no code changed for this page. The header changed after the session, which ran from source `1e2e61f502ff98be2a7e33fb6375a6f4001fa3ce`. `detail::reduction_range` now runs a first pass, `detail::reduction_range_bounded`, that compares the selected absolute values with DBL_MAX / 8 / n, where n is the number of values, one block at a time, and it runs the loop described above, renamed `detail::reduction_range_loop` with its body unchanged, only when that pass cannot show that the loop stays in range. The session timed the loop alone, and a [later session](range-check-results.md) timed the function before and after that change. Check finite was a loop that asked `std::isfinite` about one value at a time when the session ran. `detail::finite` has replaced it, and the [finite check session](finite-check-results.md) timed both.

## Limits

This is one session on one RTX 4090 in one Windows desktop, under the Windows display driver model with the desktop on the card, clocks not locked, and hardware accelerated GPU scheduling on, at the desktop load given above. Each build has 20 warm samples of each condition and size. There is no profiler trace and no hardware counter reading, because the counter permission is not granted on this computer and the project does not change that setting. The host clock moves in steps of 100 ns, so a step shorter than that can read as zero. The wait build makes one more CUDA call than the others, so its complete call answers nothing here. The reasons for the misses were written after the session, and they say what carries a miss, never why. The published probe session, its page and the forecast file stay as they are.

## Reproduce

`python tools/report_cuda_split.py --check` checks the samples, the protocol and the forecast against the receipt, recomputes every number on this page and in the check table, and fails if either differs. `--write` regenerates both, and with no argument it prints the answers. `python tools/validate_evidence.py` runs the same check as part of the evidence checks. None of them runs a workload.
