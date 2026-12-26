# The cost model forecast against the generation 4 CUDA run

Before I ran the [September CUDA protocol](cuda-protocol.json) again with the card's link at PCIe generation 4 and 16 lanes, I committed a forecast of what that run would measure. `tools/cost_model.py --forecast` fitted the three models of the [cost model page](cost-model.md) on all 18 September medians and predicted every condition twice. The unscaled forecast keeps the fitted terms as they are. The scaled forecast divides every term per byte by 1.8187, the ratio of the upload rates that the [generation 3](pinned-results.md) and [generation 4](pinned-gen4-results.md) pinned input runs measured with one binary. This page sets each of the 108 predictions beside the median the run measured, on a working desktop at 1 to 21 percent GPU utilization and 4165 to 4501 MiB in use, from the 7 readings nvidia-smi took before, during and after the run.

December 26, 2026: the [complete calls were timed again](complete-call-results.md) after the host checks of masked reduction and the stencil were made faster. The numbers on this page are from before that change.

<picture>
  <source media="(max-width: 680px)" srcset="cuda-gen4-forecast-obscur-narrow.png">
  <img src="cuda-gen4-forecast-obscur.png" alt="Each forecast against its measured median, on log scales, for the upload, the download and the complete call of the six CUDA conditions at three sizes. Filled dots are the scaled forecast and open rings the unscaled one. The solid line is where the forecast equals the measurement and the dashed lines are 25 percent over and under it. The tables below hold every value." width="900">
</picture>

The uploads fit the scaled forecast better by all three measures I used. The scaled forecast came closer in 11 of the 18 conditions and the unscaled one in 7. The median absolute error was 12% scaled and 33% unscaled. The scaled forecast missed by more than 25% in 2 conditions and the unscaled one in 11. That does not say what the link was in September. The ratio came from two runs at known links, and this run differs from the September run in more than the link, as [the two runs](#the-two-runs) lists.

The downloads fit the unscaled forecast better by all three measures. The scaled forecast came closer in 8 of the 18 conditions and the unscaled one in 10. In 3 of those conditions the two forecasts differ by less than 0.000001 ms, so without them the count is 7 to 8. The median absolute error was 26% scaled and 22% unscaled. The scaled forecast missed by more than 25% in 10 conditions and the unscaled one in 8. The complete calls fit the scaled forecast better by all three measures. The scaled forecast came closer in 14 of the 18 conditions and the unscaled one in 4. The median absolute error was 25% scaled and 27% unscaled. The scaled forecast missed by more than 25% in 10 conditions and the unscaled one in 12. In all, 53 of the 108 predictions missed by more than 25%, 22 scaled and 31 unscaled. The reasons below put 19 of those misses on the fit, give 15 a fall no larger than the byte part and leave 19 not explained. By the spread test, the samples separate the two runs in every miss.

The largest relative errors are the unscaled uploads of masked reduce and the stencil at 1024, +119% and +116%, where the measured upload fell to 0.52 and 0.53 of September's and the unscaled forecast assumes no change in the time per byte. The largest miss in time is the complete call of masked reduce at 1024, measured at 5.86340 ms against 1.85909 scaled and 3.05049 unscaled. The fit had already missed that condition's September median by -56%, because one fixed cost and one rate per byte cannot follow masked reduce and the stencil at the same time, as the cost model page found. Scaling made it worse. The scaled forecast divides the complete call's term per byte too, although that term also holds host work that grows with the image.

In the fit, every complete call at 32 by 32 is mostly fixed cost. The measured medians at that size changed from September by -0.233 to +0.034 ms, while the fit gives all the bytes those calls move at most 0.0046 ms. In this model a change of link speed moves only the bytes, so neither forecast could follow those changes, and 6 of the 6 misses at that size are not explained. A later probe of each step of one call, in [what the fixed cost is made of](#what-the-fixed-cost-is-made-of), breaks that fixed cost down. It does not explain the changes between the two runs.

## How the comparison works

The forecast file says what it predicts: for each of the six CUDA conditions at each of the three sizes, the median of the five warm samples of the upload interval, the download interval and the complete call on the host clock. The first call of each condition is left out, as it is on the September pages. A prediction more than 25% from the measured median counts as a miss, the line the cost model page uses. The file does not say how the two forecasts would be compared, and on November 27, 2026, before this page existed, I had already counted from the same two files which forecast came closer on the uploads. So the three measures above were chosen after that count, and the page reports all three for every model.

Every miss gets a reason by one rule that the script applies the same way to every row. I wrote the rule for this page after the run, so it sorts the misses and is not a test committed beforehand. The forecast divided by the measurement splits exactly into two factors. The first is how far the fit missed this condition's own September median, the Fit to September column. The second is how far the change from September that the forecast assumed differs from the change the run measured. The reason is the first of these that holds.

1. Fit. The fit's miss in September is the larger of the two factors, compared by the size of their logarithms. The miss then comes more from the fit than from the change between the runs, even where the fit's own error is under 25%.
2. Spread. Each run's median lies within the range of the other run's five warm samples, so the samples do not separate the two runs. In 13 more misses the two ranges overlap but a median lies outside the other run's range, and this test does not count them.
3. Byte part. The median fell from September by no more than the part of the fit that grows with bytes, so a change in the time per byte alone could give it, by another factor than the forecast assumed, which is 1 for the unscaled forecast and 1 over 1.8187 for the scaled one. The test cannot tell that from a change in the fixed part, and the 32 by 32 rows show the fixed part moving between the runs too.
4. Not explained. The median rose from September, or fell by more than all of its bytes could account for. In this model a change of link speed moves only the term per byte, so it can do neither, and the page names no cause.

The rule names where in the model a miss sits. It does not say why the hardware behaved that way. [The full check table](evidence/cuda-gen4-forecast-check.csv) holds both factors, the sample ranges of both runs and the reason for each of the 108 predictions.

## Forecast beside measurement

All durations are milliseconds. September is the median of the five warm samples of the September run, and Measured is the median of the five warm samples of this run. Fit to September is how far the fitted model at the September point lies from the September median, which is the same for both forecasts. The fitted terms are a latency of 0.003513 ms per copy and 0.095478 ms per MiB for the upload, 0.014899 ms per copy and 0.129877 ms per MiB for the download, and a fixed cost of 0.403932 ms with 0.294062 ms per MiB moved for the complete call. Scaled, the terms per MiB are 0.052497, 0.071410 and 0.161684 ms.

| Model | Forecast | Closer | Median absolute error | Misses | Fit | Spread | Byte part | Not explained |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upload | scaled | 11 of 18 | 12% | 2 | 2 | 0 | 0 | 0 |
| Upload | unscaled | 7 of 18 | 33% | 11 | 2 | 0 | 9 | 0 |
| Download | scaled | 8 of 18 | 26% | 10 | 5 | 0 | 0 | 5 |
| Download | unscaled | 10 of 18 | 22% | 8 | 2 | 0 | 1 | 5 |
| Complete call | scaled | 14 of 18 | 25% | 10 | 5 | 0 | 1 | 4 |
| Complete call | unscaled | 4 of 18 | 27% | 12 | 3 | 0 | 4 | 5 |

Closer counts the conditions where that forecast's error was the smaller of the two. The reason columns count the misses.

### Upload

| Condition | Side | September | Measured | Fit to September | Scaled | Error | Unscaled | Error |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| masked reduce | 32 | 0.00605 | 0.00614 | +30% | 0.00749 | +22% | 0.00786 | +28% miss, fit |
| masked reduce | 256 | 0.09933 | 0.07258 | -39% | 0.03655 | -50% miss, fit | 0.06073 | -16% |
| masked reduce | 1024 | 0.76918 | 0.39645 | +13% | 0.47950 | +21% | 0.86633 | +119% miss, byte part |
| stencil | 32 | 0.00509 | 0.00410 | -16% | 0.00392 | -4% | 0.00426 | +4% |
| stencil | 256 | 0.06774 | 0.04374 | -24% | 0.02976 | -32% miss, fit | 0.05125 | +17% |
| stencil | 1024 | 0.67309 | 0.35510 | +14% | 0.42349 | +19% | 0.76734 | +116% miss, byte part |
| histogram, uniform, global bins | 32 | 0.00410 | 0.00410 | -12% | 0.00356 | -13% | 0.00361 | -12% |
| histogram, uniform, global bins | 256 | 0.00899 | 0.00707 | +5% | 0.00679 | -4% | 0.00948 | +34% miss, byte part |
| histogram, uniform, global bins | 1024 | 0.11382 | 0.06182 | -13% | 0.05601 | -9% | 0.09899 | +60% miss, byte part |
| histogram, uniform, shared bins | 32 | 0.00410 | 0.00410 | -12% | 0.00356 | -13% | 0.00361 | -12% |
| histogram, uniform, shared bins | 256 | 0.00819 | 0.00717 | +16% | 0.00679 | -5% | 0.00948 | +32% miss, fit |
| histogram, uniform, shared bins | 1024 | 0.10480 | 0.06368 | -6% | 0.05601 | -12% | 0.09899 | +55% miss, byte part |
| histogram, one bin, global bins | 32 | 0.00410 | 0.00381 | -12% | 0.00356 | -6% | 0.00361 | -5% |
| histogram, one bin, global bins | 256 | 0.00819 | 0.00691 | +16% | 0.00679 | -2% | 0.00948 | +37% miss, byte part |
| histogram, one bin, global bins | 1024 | 0.10768 | 0.06173 | -8% | 0.05601 | -9% | 0.09899 | +60% miss, byte part |
| histogram, one bin, shared bins | 32 | 0.00410 | 0.00410 | -12% | 0.00356 | -13% | 0.00361 | -12% |
| histogram, one bin, shared bins | 256 | 0.00819 | 0.00614 | +16% | 0.00679 | +11% | 0.00948 | +54% miss, byte part |
| histogram, one bin, shared bins | 1024 | 0.10797 | 0.06304 | -8% | 0.05601 | -11% | 0.09899 | +57% miss, byte part |

### Download

| Condition | Side | September | Measured | Fit to September | Scaled | Error | Unscaled | Error |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| masked reduce | 32 | 0.02067 | 0.01741 | -28% | 0.01490 | -14% | 0.01490 | -14% |
| masked reduce | 256 | 0.02048 | 0.02048 | -27% | 0.01490 | -27% miss, fit | 0.01490 | -27% miss, fit |
| masked reduce | 1024 | 0.02566 | 0.00925 | -42% | 0.01490 | +61% miss, not explained | 0.01490 | +61% miss, not explained |
| stencil | 32 | 0.01331 | 0.01946 | +20% | 0.01546 | -21% | 0.01591 | -18% |
| stencil | 256 | 0.09546 | 0.06502 | -16% | 0.05060 | -22% | 0.07984 | +23% |
| stencil | 1024 | 0.73354 | 0.50394 | +44% | 0.58618 | +16% | 1.05391 | +109% miss, byte part |
| histogram, uniform, global bins | 32 | 0.01331 | 0.02048 | +14% | 0.01504 | -27% miss, not explained | 0.01515 | -26% miss, not explained |
| histogram, uniform, global bins | 256 | 0.02259 | 0.01872 | -16% | 0.01713 | -8% | 0.01896 | +1% |
| histogram, uniform, global bins | 1024 | 0.10509 | 0.07110 | -24% | 0.05060 | -29% miss, fit | 0.07984 | +12% |
| histogram, uniform, shared bins | 32 | 0.01258 | 0.01645 | +20% | 0.01504 | -9% | 0.01515 | -8% |
| histogram, uniform, shared bins | 256 | 0.02560 | 0.01264 | -26% | 0.01713 | +36% miss, not explained | 0.01896 | +50% miss, not explained |
| histogram, uniform, shared bins | 1024 | 0.09773 | 0.06982 | -18% | 0.05060 | -28% miss, fit | 0.07984 | +14% |
| histogram, one bin, global bins | 32 | 0.01331 | 0.01126 | +14% | 0.01504 | +34% miss, not explained | 0.01515 | +35% miss, not explained |
| histogram, one bin, global bins | 256 | 0.02355 | 0.01654 | -20% | 0.01713 | +4% | 0.01896 | +15% |
| histogram, one bin, global bins | 1024 | 0.09683 | 0.07053 | -18% | 0.05060 | -28% miss, fit | 0.07984 | +13% |
| histogram, one bin, shared bins | 32 | 0.01331 | 0.01024 | +14% | 0.01504 | +47% miss, not explained | 0.01515 | +48% miss, not explained |
| histogram, one bin, shared bins | 256 | 0.01536 | 0.01357 | +23% | 0.01713 | +26% miss, fit | 0.01896 | +40% miss, fit |
| histogram, one bin, shared bins | 1024 | 0.09411 | 0.06547 | -15% | 0.05060 | -23% | 0.07984 | +22% |

### Complete call

| Condition | Side | September | Measured | Fit to September | Scaled | Error | Unscaled | Error |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| masked reduce | 32 | 0.51200 | 0.34600 | -21% | 0.40535 | +17% | 0.40652 | +17% |
| masked reduce | 256 | 0.76210 | 0.76780 | -25% | 0.49488 | -36% miss, fit | 0.56934 | -26% miss, fit |
| masked reduce | 1024 | 6.92920 | 5.86340 | -56% | 1.85909 | -68% miss, fit | 3.05049 | -48% miss, fit |
| stencil | 32 | 0.36820 | 0.40250 | +11% | 0.40646 | +1% | 0.40853 | +1% |
| stencil | 256 | 0.73960 | 0.55990 | -6% | 0.56562 | +1% | 0.69799 | +25% |
| stencil | 1024 | 5.23190 | 4.52590 | -2% | 2.99087 | -34% miss, byte part | 5.10893 | +13% |
| histogram, uniform, global bins | 32 | 0.52980 | 0.29690 | -24% | 0.40441 | +36% miss, not explained | 0.40479 | +36% miss, not explained |
| histogram, uniform, global bins | 256 | 0.45430 | 0.34050 | -5% | 0.41909 | +23% | 0.43150 | +27% miss, not explained |
| histogram, uniform, global bins | 1024 | 0.85240 | 0.52950 | -1% | 0.64646 | +22% | 0.84503 | +60% miss, byte part |
| histogram, uniform, shared bins | 32 | 0.39580 | 0.32300 | +2% | 0.40441 | +25% miss, not explained | 0.40479 | +25% miss, not explained |
| histogram, uniform, shared bins | 256 | 0.34730 | 0.31860 | +24% | 0.41909 | +32% miss, fit | 0.43150 | +35% miss, fit |
| histogram, uniform, shared bins | 1024 | 0.65620 | 0.50860 | +29% | 0.64646 | +27% miss, fit | 0.84503 | +66% miss, byte part |
| histogram, one bin, global bins | 32 | 0.36600 | 0.31700 | +11% | 0.40441 | +28% miss, not explained | 0.40479 | +28% miss, not explained |
| histogram, one bin, global bins | 256 | 0.50880 | 0.33380 | -15% | 0.41909 | +26% miss, not explained | 0.43150 | +29% miss, not explained |
| histogram, one bin, global bins | 1024 | 0.71980 | 0.48110 | +17% | 0.64646 | +34% miss, fit | 0.84503 | +76% miss, byte part |
| histogram, one bin, shared bins | 32 | 0.43040 | 0.33510 | -6% | 0.40441 | +21% | 0.40479 | +21% |
| histogram, one bin, shared bins | 256 | 0.46460 | 0.44940 | -7% | 0.41909 | -7% | 0.43150 | -4% |
| histogram, one bin, shared bins | 1024 | 0.82530 | 0.58390 | +2% | 0.64646 | +11% | 0.84503 | +45% miss, byte part |

## The two runs

The run started at 20:58:31 UTC on November 27, 2026, from source `7f3cda9bcda272c368ae10188e1c99d8363cbba7`, and passed. Its [execution receipt](evidence/cuda-gen4-execution.json) names the protocol commit `563c7d266d53d7ba9e2a9f3aec69c889293af551` and the forecast commit `35a54c415557e0e66991937f08c36128021aeeba`, both in the history of that source, which the runner checks before the first sample, the forecast file's SHA-256 `fa26f7c3b8a8ed492ca3858b5278ecbf6f30c77847682cda78ffcb3d01473497`, the binary, the compilers and every link reading. Its [samples](evidence/cuda-gen4.csv) hold all 180 rows, with SHA-256 `24c6d42a4fbd03658ecde59a82bbb3fae4e93e537cf265712ebcd8b10e83b260`. The benchmark ran for 0.30 s. nvidia-smi read the link every 50 ms, and all 7 readings gave generation 4 with 16 lanes, both as the current link and as its maximum.

The two runs differ in more than the link. [The protocol](cuda-gen4-protocol.json) keeps the benchmark, its sizes, inputs, iterations and timing boundaries, and the rest is in this table. Between the two source revisions `CMakeLists.txt`, `src/cuda.cu`, `src/cuda_faults.hpp`, `src/kernels.cpp` and `include/hbr/cuda.hpp` changed, among the files the CUDA benchmark is built from, while `tools/cuda_benchmark.cpp` did not. So this page claims no cause for any difference between the two runs, the link included.

| | September run | Generation 4 run |
| --- | --- | --- |
| Date | September 29, 2026 | November 27, 2026 |
| Source | `675bd82ad9f2ed25cda41835835a1074ebc88ace` | `7f3cda9bcda272c368ae10188e1c99d8363cbba7` |
| Binary SHA-256 | `88c8bcec11adaa233014b70145f89a735440ee55b4541224aa4f5465b88fa89f` | `f0238dd7977ee9ecbad0d9dd42b6f28285a0844d7a6f5d15a3f33a09c5edfb65` |
| CUDA toolkit | nvcc 13.4.59 | nvcc 13.2.86 |
| Driver | 617.14 | 621.40 |
| Host compiler | MSVC 19.44.35228.0 | MSVC 19.44.35228.0 |
| Windows | build 26200 | build 26300 |
| GPU before the run | 21 %, 5510 MiB | 1 %, 4165 MiB |
| GPU after the run | 12 %, 5518 MiB | 21 %, 4165 MiB |
| Link readings | none | 7, every one generation 4 with 16 lanes |
| nvidia-smi polling beside the benchmark | no | every 50 ms |

The GPU rows give the utilization and the memory in use that each receipt records. At 1024 by 1024 the masked reduce upload median went from 0.76918 to 0.39645 ms, 1.940 times faster, and the stencil upload from 0.67309 to 0.35510 ms, 1.895 times faster, where the pinned runs gave a ratio of 1.8187. These two runs differ in more than the link, as the table shows, so neither ratio says what generation the link was at in September.

## What the fixed cost is made of

The September fit gives every complete call a fixed cost of 0.403932 ms, which is most of every call at 32 by 32. To find what that cost is made of I timed each step of one complete call with the host clock, under a [probe protocol](cuda-probe-protocol.json) committed at `66ebed61d6fff81a6c450f488240e41c31cd5b83` 37 seconds before the session started. A probe build of the benchmark and the library reads `std::chrono::steady_clock` after every CUDA call and every host step of each call, and writes those points out only after the call's own timing has ended. With its probe points taken out, its `src/cuda.cu` and `tools/cuda_benchmark.cpp` are byte for byte the files this run was built from, which a test checks by SHA-256. The call build is the complete call with no probe point, the measurement the September run and this run took. Eight blocks ran in the order call, probe, probe, call, call, probe, probe, call, each one the 180 rows of the September protocol, so each build has 20 warm samples of every condition and size. The session started at 00:27:08 UTC on November 29, 2026, from source `66ebed61d6fff81a6c450f488240e41c31cd5b83`, and passed. nvidia-smi read the link every 50 ms, and every reading during the session gave generation 4 with 16 lanes. It ran on a working desktop at 5 to 33 percent GPU utilization and 5961 to 6314 MiB in use, from the 70 readings nvidia-smi took beside the session and before and after each block. The [calls](evidence/cuda-probe-calls.csv), the [steps](evidence/cuda-probe-steps.csv) and the [receipt](evidence/cuda-probe-execution.json) are kept as the session wrote them.

A step lasts from one clock point to the next, so its time is not the cost of the API call it is named after alone. The copy to the host goes to pageable memory and returns only once the copy is done, so its step also holds the wait for the kernels and for the copy to the device before it, and `cudaStreamSynchronize` then has little left to wait for. Inside the probe build the steps of all 432 calls add up to each call's own complete time within 0.10 us.

### Do the steps add up to the fitted fixed term

Yes. Fitted the way the cost model fits the September run, the call build's 18 warm medians give a fixed cost of 0.377235 ms with 0.231973 ms per MiB moved. The same two terms fitted to each step, every step with the weights of the fit to the sum of the step medians, give step fixed costs that add up to 0.367444 ms, 2.6% under the call build's and inside the 25% line of the cost model page. The probe build's own calls fit to 0.383573 ms, 1.7% over the call build. Its clock points cost at most about 0.6 us a call by its own calibration, so they do not account for that difference, and the page names no cause for it. The sum of the step medians fits 4.2% under the probe build's calls. Inside the probe build every call's steps add up to the call, so that gap comes from taking the median of each step apart and not from time outside the steps.

| Step | Fixed cost, us | Per MiB, us | Share of the fixed cost | Fit to its own medians |
| --- | ---: | ---: | ---: | --- |
| cudaMemcpyAsync to host | 185.41 | 69.52 | 50.5% | misses by 929% at masked reduce 1024 |
| cudaFree | 94.97 | 5.15 | 25.8% | misses by 37% at masked reduce 1024 |
| cudaMalloc | 52.16 | 1.61 | 14.2% | within 25% |
| cudaEventRecord | 25.98 | -1.73 | 7.1% | misses by 107% at stencil 1024 |
| kernel launch | 9.15 | 0.32 | 2.5% | misses by 52% at masked reduce 32 |
| cudaMemcpyAsync to device | 2.93 | 40.29 | 0.8% | misses by 75% at masked reduce 32 |
| cudaStreamSynchronize | 2.57 | -0.02 | 0.7% | within 25% |
| cudaStreamCreateWithFlags | 1.96 | 0.12 | 0.5% | within 25% |
| cudaStreamDestroy | 1.77 | 0.01 | 0.5% | within 25% |
| cudaEventDestroy | 1.75 | -0.01 | 0.5% | within 25% |
| cudaEventCreate | 1.45 | 0.04 | 0.4% | within 25% |
| cudaEventElapsedTime | 0.63 | 0.03 | 0.2% | misses by 32% at masked reduce 1024 |
| cudaStreamSynchronize in cleanup | 0.22 | 0.00 | 0.1% | misses by 40% at stencil 1024 |
| return and release result | -0.11 | 3.22 | 0.0% | negative fixed cost, misses by 7112% at masked reduce 1024 |
| allocate host result | -3.30 | 20.47 | -0.9% | negative fixed cost, misses by 911% at histogram, uniform, shared bins 32 |
| check input | -10.10 | 69.03 | -2.7% | negative fixed cost, misses by 46625% at histogram, one bin, global bins 1024 |
| All steps | 367.44 | 208.05 | 100.0% | |

Four steps hold 97.6% of the fixed cost. The copy to the host holds 50.5%, with the wait for the kernels inside it. `cudaFree` holds 25.8%, `cudaMalloc` 14.2% and `cudaEventRecord` 7.1%. No other step holds more than 3% of it either way. A step named more than once in a call, such as the four `cudaMalloc` of masked reduce, counts once with the time of all its points.

### Do the steps add up to the call

Not by the protocol's line, and the line could not tell. The protocol counts the steps as adding up to the call in a condition and size when the probe build's median complete call lies within 5% of the call build's. It does in 7 of the 18 conditions and sizes, with ratios from 0.888 to 1.328. The same line between the later and the earlier blocks of one build is missed in 11 of 18 by the call build, with ratios from 0.846 to 1.343, and in 8 of 18 by the probe build, from 0.749 to 1.119. The protocol takes each of those halves from two blocks, so each half median comes from 10 warm samples where each build's whole median comes from 20, which leaves the halves noisier. So the blocks of the call build cross the line against each other at least as often as the probe build crosses it against the call build, and at these sample counts the probe cannot be told apart from the spread between blocks.

### At 32 by 32

The smallest calls are the ones the fixed cost decides. Every value is the median of 20 warm samples in microseconds. Steps summed is the sum of the step medians, which is not the median of the probe build's calls.

| Condition | Call build | Probe build | Steps summed | Copy to host | cudaFree | cudaMalloc | cudaEventRecord | Other steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| masked reduce | 390.6 | 405.5 | 387.0 | 151.5 | 96.5 | 58.3 | 32.4 | 48.2 |
| stencil | 376.0 | 394.2 | 380.2 | 178.8 | 93.0 | 51.0 | 29.6 | 27.8 |
| histogram, uniform, global bins | 386.8 | 361.0 | 351.2 | 150.6 | 92.2 | 51.1 | 31.0 | 26.3 |
| histogram, uniform, shared bins | 413.2 | 377.4 | 360.5 | 162.4 | 96.5 | 51.1 | 24.2 | 26.2 |
| histogram, one bin, global bins | 361.9 | 480.7 | 409.2 | 199.6 | 104.5 | 53.3 | 24.6 | 27.2 |
| histogram, one bin, shared bins | 378.1 | 400.6 | 409.5 | 211.3 | 95.2 | 54.4 | 21.7 | 26.8 |

The copy to the host holds 39% to 52% of the summed steps at this size.

### What does not add up

The fit is a fixed cost and a cost per byte moved, and 10 of the 16 steps miss their own medians by more than 25% at some size. The largest miss among the steps with a positive fixed cost is the copy to the host at masked reduce 1024 by 1024, where its fit gives 811.13 us against a median of 78.85 us, 10.3 times over. Its median there is also lower than the 313.75 us of masked reduce at 256 by 256. The page names no cause for either. Check input, allocate host result and return and release result have a negative fixed cost. Check input shows how far apart the workloads lie. It takes 4219.15 us for masked reduce at 1024 by 1024 and 1501.95 us for the stencil, while in every histogram it stays between 0.20 and 0.30 us at every size. One line through workloads that far apart can cross zero below the smallest calls, so a negative fixed cost is a property of this fit and not a time any step took. The page does not say what the driver does inside any call. With no profiler trace, what happens inside a step below the API call it is named after is not explained. The masked reduce and stencil times of check input come from host checks that faster forms have since replaced, timed in the [range check session](range-check-results.md) and the [finite check session](finite-check-results.md).

A [second probe session on December 16, 2026](cuda-split-results.md) splits the copy to the host into the wait for the kernels and the copy, times the steps of the histogram call through the reuse context and splits check input of masked reduce, each beside predictions committed before its first sample.

## Limits

This is one RTX 4090 in one Windows desktop, with one run on each date and five warm samples per condition, at the desktop load each run recorded. Of the two runs this page compares, only the generation 4 run had nvidia-smi polling beside the benchmark, and the probe session polled the same way. There is no profiler trace and no hardware counter reading, because the counter permission is not granted on this computer and I do not change that setting. The forecast predicts medians, so this page says nothing about the spread of the samples or the first call beyond the spread test above. The September files, the cost model page and the forecast file stay as they are.

The probe session ran once, with 20 warm samples of each build per condition and size, at the desktop load its section gives. It times steps on the host clock, which took 17.5 ns or less to read and moved in steps of 100 ns by its calibration, so a step shorter than that can read as zero. Its two builds are other binaries from another source revision than this run's, so its fixed costs belong to that session and not to this run or the September one.

## Reproduce

`python tools/report_cuda_gen4.py --check` checks the samples, the protocol and the forecast against the receipt, checks the forecast against `tools/cost_model.py`, recomputes every comparison and fails if this page or the check table differs. `--write` regenerates both. `python tools/render_forecast_figure.py --check` checks the figure against the same comparison. `python tools/report_cuda_probe.py` prints the answers of the probe section from its retained files, which the page check repeats. `python tools/validate_evidence.py` runs the first check as part of the evidence checks and checks the two README sentences that cite this page. None of them runs a workload.
