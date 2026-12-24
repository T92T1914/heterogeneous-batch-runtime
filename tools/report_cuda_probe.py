"""Answer the two questions of docs/cuda-probe-protocol.json from the retained probe session.

Do the steps add up to the call: inside the probe build, each call's steps against its own
host_total_ms, and the probe build's median call against the call build's for every
condition and size. Do the steps add up to the fitted fixed term: the complete call model
of tools/cost_model.py fitted to the call build, against the same two terms fitted to every
step, with the weights of the fit to the sum of the step medians, so the step fixed costs
add up exactly to the fixed cost of that sum.

Run with no argument to print the answers. Nothing here measures anything.
"""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cost_model  # noqa: E402
import run_cuda_probe  # noqa: E402

# The lines the protocol draws for each question.
INSIDE_MS = 0.01
CALL_RATIO = 0.05
FIXED_MISS = cost_model.MISS


def require(condition, message):
    """Fail even under python -O, which strips assert statements."""
    if not condition:
        raise SystemExit(message)


def add(values):
    """Add floats from left to right, rounding after each one.

    sum() did this up to Python 3.11 and compensates for the rounding since 3.12. Some values of
    the page lie exactly halfway between two printed tenths, so the two sums print differently.
    """
    total = 0.0
    for value in values:
        total += value
    return total


def load(root=ROOT):
    evidence = root / "docs" / "evidence"
    receipt = json.loads((evidence / "cuda-probe-execution.json").read_text(encoding="utf-8"))
    protocol_bytes = (root / "docs" / "cuda-probe-protocol.json").read_bytes()
    calls_bytes = (evidence / "cuda-probe-calls.csv").read_bytes()
    steps_bytes = (evidence / "cuda-probe-steps.csv").read_bytes()
    require(hashlib.sha256(protocol_bytes).hexdigest() == receipt["protocol_sha256"], "the probe protocol changed after its run")
    require(hashlib.sha256(calls_bytes).hexdigest() == receipt["calls_sha256"], "retained samples changed: cuda-probe-calls.csv")
    require(hashlib.sha256(steps_bytes).hexdigest() == receipt["steps_sha256"], "retained samples changed: cuda-probe-steps.csv")
    require(receipt["status"] == "passed", "the probe session did not pass")
    protocol = json.loads(protocol_bytes)
    calls = list(csv.DictReader(calls_bytes.decode("utf-8").splitlines()))
    steps = list(csv.DictReader(steps_bytes.decode("utf-8").splitlines()))
    try:
        run_cuda_probe.validate_session(calls, steps, protocol)
    except ValueError as error:
        raise SystemExit(f"the probe session is not the protocol's output: {error}")
    return {"receipt": receipt, "protocol": protocol, "calls": calls, "steps": steps}


def weighted_fit(samples, weights):
    """The two-term fit y = a*x0 + b*x1 of cost_model.fit, with weights given instead of 1/y^2.

    With the same weights the fit is linear in y, so fits of several series add up to the fit of their sum.
    """
    s00 = s01 = s11 = r0 = r1 = 0.0
    for (x0, x1, y), w in zip(samples, weights):
        s00 += w * x0 * x0
        s01 += w * x0 * x1
        s11 += w * x1 * x1
        r0 += w * x0 * y
        r1 += w * x1 * y
    det = s00 * s11 - s01 * s01
    require(det > 0, "singular fit")
    return (r0 * s11 - r1 * s01) / det, (s00 * r1 - s01 * r0) / det


def cell_key(row):
    return (row["workload"], row["distribution"], row["backend"], int(row["side"]))


def bytes_moved(key):
    moved = cost_model.transfers(key[0], key[3])
    return moved["upload"][1] + moved["download"][1]


def analyse(data):
    """Every number the answers use, as plain values."""
    protocol, calls, steps = data["protocol"], data["calls"], data["steps"]
    cells = [(*condition, side) for condition in cost_model.CONDITIONS for side in cost_model.SIDES]
    warm = [r for r in calls if r["backend"] != "cpu_optimized_2" and int(r["iteration"]) > 0]
    totals = defaultdict(list)
    for r in warm:
        totals[(r["build"], cell_key(r))].append(float(r["host_total_ms"]))
    require(all(len(totals[(b, c)]) == 20 for b in run_cuda_probe.BUILDS for c in cells),
            "expected 20 warm calls of each build for every condition and size")
    medians = {key: statistics.median(values) for key, values in totals.items()}
    # The reference for the 5 percent line: later blocks of one build against its earlier blocks.
    halves = defaultdict(list)
    early = {"call": ("0", "3"), "probe": ("1", "2")}
    for r in warm:
        halves[(r["build"], r["block"] in early[r["build"]], cell_key(r))].append(float(r["host_total_ms"]))
    reference = {(b, c): statistics.median(halves[(b, False, c)]) / statistics.median(halves[(b, True, c)])
                 for b in run_cuda_probe.BUILDS for c in cells}

    # Each probe call: the time of every named step, a name met twice counting once with both times.
    per_call = defaultdict(lambda: defaultdict(int))
    for r in steps:
        call = (r["block"], cell_key(r), int(r["iteration"]))
        per_call[call][r["step"]] += int(r["ns"])
    host = {(r["block"], cell_key(r), int(r["iteration"])): float(r["host_total_ms"])
            for r in calls if r["build"] == "probe" and r["backend"] != "cpu_optimized_2"}
    require(set(per_call) == set(host), "the probe calls and their steps do not match")
    gaps = {call: host[call] - sum(named.values()) / 1e6 for call, named in per_call.items()}

    names = list(dict.fromkeys(s for workload in ("masked_reduce", "tile_histogram", "stencil3x3")
                               for s in protocol["steps"][workload]))
    step_medians = {}
    for cell in cells:
        chosen = [named for (block, key, iteration), named in per_call.items() if key == cell and iteration > 0]
        require(len(chosen) == 20, f"expected 20 warm probe calls for {cell}")
        for name in names:
            step_medians[(cell, name)] = statistics.median(named.get(name, 0) for named in chosen) / 1e6

    call_fit = cost_model.fit([(1, bytes_moved(c), medians[("call", c)]) for c in cells])
    probe_fit = cost_model.fit([(1, bytes_moved(c), medians[("probe", c)]) for c in cells])
    step_sum = {c: add(step_medians[(c, n)] for n in names) for c in cells}
    weights = [1 / step_sum[c] ** 2 for c in cells]
    step_fits = {n: weighted_fit([(1, bytes_moved(c), step_medians[(c, n)]) for c in cells], weights) for n in names}
    sum_fit = cost_model.fit([(1, bytes_moved(c), step_sum[c]) for c in cells])
    misfits = {}
    for n in names:
        a, b = step_fits[n]
        worst = max((abs((a + b * bytes_moved(c)) / step_medians[(c, n)] - 1), c)
                    for c in cells if step_medians[(c, n)] > 0)
        misfits[n] = worst
    return {"cells": cells, "medians": medians, "reference": reference, "gaps": gaps, "names": names,
            "step_medians": step_medians, "call_fit": call_fit, "probe_fit": probe_fit, "step_fits": step_fits,
            "sum_fit": sum_fit, "step_sum": step_sum, "misfits": misfits,
            "calibration": run_cuda_probe.calibration(data["receipt"])}


def answers(data, numbers):
    lines = []
    gaps = numbers["gaps"]
    outside = [call for call, gap in gaps.items() if abs(gap) > INSIDE_MS]
    calibration = numbers["calibration"]
    lines.append("Clock, over the probe blocks: one read "
                 + ", ".join(f"{c['probe clock read ns']:.1f}" for c in calibration) + " ns, smallest step "
                 + ", ".join(f"{c['probe clock step ns']:.0f}" for c in calibration) + " ns, one probe point "
                 + ", ".join(f"{c['probe point ns']:.1f}" for c in calibration) + " ns.")
    lines.append(f"Check of the files: {len(gaps)} probe calls, the steps sum to the call's own host_total_ms within "
                 f"{max(abs(g) for g in gaps.values()) * 1000:.2f} us, and {len(outside)} calls lie outside {INSIDE_MS} ms.")
    ratios = {c: numbers["medians"][("probe", c)] / numbers["medians"][("call", c)] for c in numbers["cells"]}
    far = [c for c, r in ratios.items() if abs(r - 1) > CALL_RATIO]
    lines.append(f"Probe build against call build: median ratios {min(ratios.values()):.3f} to {max(ratios.values()):.3f}, "
                 f"{len(far)} of {len(ratios)} conditions and sizes outside 5 percent: "
                 + (", ".join(f"{c[0]} {c[1]} {c[2]} {c[3]} at {ratios[c]:.3f}" for c in far) or "none") + ".")
    for build in run_cuda_probe.BUILDS:
        values = [numbers["reference"][(build, c)] for c in numbers["cells"]]
        wide = sum(abs(v - 1) > CALL_RATIO for v in values)
        lines.append(f"Reference, {build} build later blocks against earlier: ratios {min(values):.3f} to {max(values):.3f}, "
                     f"{wide} of {len(values)} outside 5 percent.")
    a_call, b_call = numbers["call_fit"]
    a_probe, b_probe = numbers["probe_fit"]
    a_sum, b_sum = numbers["sum_fit"]
    a_steps = add(a for a, _ in numbers["step_fits"].values())
    lines.append(f"Fitted fixed cost: call build {a_call:.6f} ms with {b_call * 2 ** 20:.6f} ms per MiB, probe build "
                 f"{a_probe:.6f} ms with {b_probe * 2 ** 20:.6f} ms per MiB, sum of step medians "
                 f"{a_sum:.6f} ms with {b_sum * 2 ** 20:.6f} ms per MiB, step fixed costs summed {a_steps:.6f} ms, "
                 f"{a_steps / a_call - 1:+.1%} from the call build, within 25 percent: {abs(a_steps / a_call - 1) <= FIXED_MISS}.")
    lines.append(f"The September fit of the cost model gave {cost_model.fit([cost_model.MODELS['complete'](p) for p in cost_model.load()[1]])[0]:.6f} ms.")
    order = sorted(numbers["names"], key=lambda n: -numbers["step_fits"][n][0])
    for n in order:
        a, b = numbers["step_fits"][n]
        worst, cell = numbers["misfits"][n]
        flag = " negative fixed cost" if a < 0 else ""
        flag += f" misses its own median by {worst:.0%} at {cell[0]} {cell[1]} {cell[2]} {cell[3]}" if worst > FIXED_MISS else ""
        lines.append(f"  {n}: {a * 1000:.2f} us fixed, {b * 2 ** 20 * 1000:.2f} us per MiB, {a / a_steps:.1%} of the fixed cost.{flag}")
    lines.append("At 32 by 32, step medians in us:")
    for condition in cost_model.CONDITIONS:
        cell = (*condition, 32)
        parts = [(n, numbers["step_medians"][(cell, n)]) for n in numbers["names"] if numbers["step_medians"][(cell, n)] > 0]
        lines.append(f"  {cost_model.LABELS[condition]}: call build {numbers['medians'][('call', cell)] * 1000:.1f}, "
                     f"probe build {numbers['medians'][('probe', cell)] * 1000:.1f}, steps "
                     + ", ".join(f"{n} {v * 1000:.1f}" for n, v in parts))
    return "\n".join(lines)


# The four steps the page names, in the order of their fixed cost. Every other step stays under
# this share of the fixed cost either way, which the page says.
NAMED_STEPS = ("cudaMemcpyAsync to host", "cudaFree", "cudaMalloc", "cudaEventRecord")
OTHER_SHARE = 0.03
STEP_TITLES = {"cudaMemcpyAsync to host": "Copy to host", "cudaFree": "cudaFree", "cudaMalloc": "cudaMalloc",
               "cudaEventRecord": "cudaEventRecord"}


def gpu_load(receipt):
    """The lowest and highest utilization and memory in use over every reading the session took."""
    busy = [r["utilization_percent"] for r in receipt["pcie_link_readings"]]
    memory = [r["memory_used_mib"] for r in receipt["pcie_link_readings"]]
    for block in receipt["blocks"]:
        for state in (block["gpu_before"], block["gpu_after"]):
            fields = state.split(", ")
            require(fields[3].endswith(" %") and fields[4].endswith(" MiB"), f"unexpected GPU state: {state}")
            busy.append(int(fields[3][:-2]))
            memory.append(int(fields[4][:-4]))
    return (min(busy), max(busy)), (min(memory), max(memory)), len(receipt["pcie_link_readings"]) + 2 * len(receipt["blocks"])


def utc(stamp):
    import datetime
    return datetime.datetime.fromisoformat(stamp).astimezone(datetime.timezone.utc)


def section(data, numbers):
    """The page section that breaks the fixed cost into its steps. Every sentence that names a result is checked here."""
    receipt, protocol = data["receipt"], data["protocol"]
    cells, medians, names = numbers["cells"], numbers["medians"], numbers["names"]
    a_call, b_call = numbers["call_fit"]
    a_probe, _ = numbers["probe_fit"]
    a_sum, _ = numbers["sum_fit"]
    fits = numbers["step_fits"]
    a_steps = add(a for a, _ in fits.values())
    order = sorted(names, key=lambda n: -fits[n][0])
    shares = {n: fits[n][0] / a_steps for n in names}
    require(tuple(order[:4]) == NAMED_STEPS, "the four largest fixed costs are no longer the steps the page names")
    require(all(abs(shares[n]) < OTHER_SHARE for n in order[4:]), "another step holds more of the fixed cost than the page says")
    fixed_holds = abs(a_steps / a_call - 1) <= FIXED_MISS
    require(fixed_holds, "the step fixed costs no longer add up to the fitted fixed term, which the page says they do")

    ratios = {c: medians[("probe", c)] / medians[("call", c)] for c in cells}
    near = sum(abs(r - 1) <= CALL_RATIO for r in ratios.values())
    reference = {b: [numbers["reference"][(b, c)] for c in cells] for b in run_cuda_probe.BUILDS}
    wide = {b: sum(abs(v - 1) > CALL_RATIO for v in values) for b, values in reference.items()}
    require(near < len(cells) and wide["call"] >= len(cells) - near,
            "the call question no longer falls the way the page describes it")
    calibration = numbers["calibration"]
    points = max(len(steps) for steps in protocol["steps"].values())
    point_us = points * max(c["probe point ns"] for c in calibration) / 1000
    require(point_us < (a_probe - a_call) * 1000, "the probe points could now account for the probe build's higher fixed cost")
    gaps = numbers["gaps"]
    worst_gap_us = max(abs(g) for g in gaps.values()) * 1000
    require(worst_gap_us <= INSIDE_MS * 1000, "the steps of a probe call no longer add up to its own complete time")
    require(a_sum < a_probe, "the sum of the step medians no longer fits under the probe build's calls")

    misfit = [n for n in names if numbers["misfits"][n][0] > FIXED_MISS]
    negative = [n for n in names if fits[n][0] < 0]
    require(set(negative) == {"check input", "allocate host result", "return and release result"},
            "the steps with a negative fixed cost are no longer the host steps the page names")
    copy_worst, copy_cell = numbers["misfits"]["cudaMemcpyAsync to host"]
    require(copy_cell[0] == "masked_reduce" and copy_cell[3] == 1024 and copy_worst == max(
        numbers["misfits"][n][0] for n in names if n not in negative),
        "the copy to the host is no longer the step whose fit misses most at masked reduce 1024")
    step = numbers["step_medians"]
    copy_a, copy_b = fits[NAMED_STEPS[0]]
    copy_fitted = copy_a + copy_b * bytes_moved(copy_cell)
    copy_median = step[(copy_cell, NAMED_STEPS[0])]
    copy_before = step[((*copy_cell[:3], 256), NAMED_STEPS[0])]
    require(copy_fitted > copy_median < copy_before,
            "the copy to the host at masked reduce 1024 no longer lies under its fit and under its own median at 256")
    check = {c: step[(c, "check input")] for c in cells}
    histogram_check = [v for c, v in check.items() if c[0] == "tile_histogram"]
    masked_check, stencil_check = check[(*cost_model.CONDITIONS[0], 1024)], check[(*cost_model.CONDITIONS[1], 1024)]
    require(cost_model.CONDITIONS[0][0] == "masked_reduce" and cost_model.CONDITIONS[1][0] == "stencil3x3"
            and max(histogram_check) < 0.001 < min(masked_check, stencil_check),
            "check input no longer stays under 1 us in every histogram and over 1 ms for masked reduce and the stencil at 1024")

    (busy_low, busy_high), (memory_low, memory_high), reading_count = gpu_load(receipt)
    started, committed = utc(receipt["started_utc"]), utc(receipt["protocol_committed_utc"])
    lead = (started - committed).total_seconds()
    require(0 < lead, "the probe protocol was not committed before the session")
    link_readings = receipt["pcie_link_readings"]
    require(any(r["phase"] == "during" for r in link_readings) and all((r["gen_current"], r["width_current"]) == (4, 16) for r in link_readings if r["phase"] == "during"),
            "a reading during the probe session gave another link than generation 4 with 16 lanes")

    def us(value_ms):
        text = f"{value_ms * 1000:.2f}"
        return "0.00" if text == "-0.00" else text

    def share(value):
        text = f"{value:.1%}"
        return "0.0%" if text == "-0.0%" else text

    def fit_note(n):
        worst, cell = numbers["misfits"][n]
        notes = []
        if fits[n][0] < 0:
            notes.append("negative fixed cost")
        if worst > FIXED_MISS:
            notes.append(f"misses by {worst:.0%} at {cost_model.LABELS[cell[:3]]} {cell[3]}")
        return ", ".join(notes) or "within 25%"

    step_rows = ["| Step | Fixed cost, us | Per MiB, us | Share of the fixed cost | Fit to its own medians |",
                 "| --- | ---: | ---: | ---: | --- |"]
    for n in order:
        a, b = fits[n]
        step_rows.append(f"| {n} | {us(a)} | {us(b * 2 ** 20)} | {share(shares[n])} | {fit_note(n)} |")
    step_rows.append(f"| All steps | {us(a_steps)} | {us(add(b for _, b in fits.values()) * 2 ** 20)} | 100.0% | |")

    small_rows = ["| Condition | Call build | Probe build | Steps summed | "
                  + " | ".join(STEP_TITLES[n] for n in NAMED_STEPS) + " | Other steps |",
                  "| --- | ---: | ---: | ---: | " + " | ".join("---:" for _ in NAMED_STEPS) + " | ---: |"]
    for condition in cost_model.CONDITIONS:
        cell = (*condition, 32)
        named = [numbers["step_medians"][(cell, n)] for n in NAMED_STEPS]
        total = numbers["step_sum"][cell]
        small_rows.append(f"| {cost_model.LABELS[condition]} | {medians[('call', cell)] * 1000:.1f} | "
                          f"{medians[('probe', cell)] * 1000:.1f} | {total * 1000:.1f} | "
                          + " | ".join(f"{v * 1000:.1f}" for v in named) + f" | {(total - add(named)) * 1000:.1f} |")
    small_shares = [numbers["step_medians"][((*c, 32), NAMED_STEPS[0])] / numbers["step_sum"][(*c, 32)]
                    for c in cost_model.CONDITIONS]

    blocks = ", ".join(protocol["blocks"])
    september_fixed, september_byte = cost_model.fit([cost_model.MODELS["complete"](p) for p in cost_model.load()[1]])
    require(all(september_fixed > september_byte * bytes_moved((*c, 32)) for c in cost_model.CONDITIONS),
            "the fixed cost is no longer most of the fitted call at 32 by 32")
    return f"""## What the fixed cost is made of

The September fit gives every complete call a fixed cost of {september_fixed:.6f} ms, which is most of every call at 32 by 32. To find what that cost is made of I timed each step of one complete call with the host clock, under a [probe protocol](cuda-probe-protocol.json) committed at `{receipt['protocol_commit']}` {lead:.0f} seconds before the session started. A probe build of the benchmark and the library reads `std::chrono::steady_clock` after every CUDA call and every host step of each call, and writes those points out only after the call's own timing has ended. With its probe points taken out, its `src/cuda.cu` and `tools/cuda_benchmark.cpp` are byte for byte the files this run was built from, which a test checks by SHA-256. The call build is the complete call with no probe point, the measurement the September run and this run took. Eight blocks ran in the order {blocks}, each one the {protocol['run_rows']} rows of the September protocol, so each build has 20 warm samples of every condition and size. The session started at {started:%H:%M:%S} UTC on {started:%B} {started.day}, {started.year}, from source `{receipt['source']}`, and passed. nvidia-smi read the link every {protocol['pcie_link']['interval_milliseconds']} ms, and every reading during the session gave generation 4 with 16 lanes. It ran on a working desktop at {busy_low} to {busy_high} percent GPU utilization and {memory_low} to {memory_high} MiB in use, from the {reading_count} readings nvidia-smi took beside the session and before and after each block. The [calls](evidence/cuda-probe-calls.csv), the [steps](evidence/cuda-probe-steps.csv) and the [receipt](evidence/cuda-probe-execution.json) are kept as the session wrote them.

A step lasts from one clock point to the next, so its time is not the cost of the API call it is named after alone. The copy to the host goes to pageable memory and returns only once the copy is done, so its step also holds the wait for the kernels and for the copy to the device before it, and `cudaStreamSynchronize` then has little left to wait for. Inside the probe build the steps of all {len(gaps)} calls add up to each call's own complete time within {worst_gap_us:.2f} us.

### Do the steps add up to the fitted fixed term

Yes. Fitted the way the cost model fits the September run, the call build's 18 warm medians give a fixed cost of {a_call:.6f} ms with {b_call * 2 ** 20:.6f} ms per MiB moved. The same two terms fitted to each step, every step with the weights of the fit to the sum of the step medians, give step fixed costs that add up to {a_steps:.6f} ms, {abs(a_steps / a_call - 1):.1%} {'under' if a_steps < a_call else 'over'} the call build's and inside the 25% line of the cost model page. The probe build's own calls fit to {a_probe:.6f} ms, {a_probe / a_call - 1:.1%} over the call build. Its clock points cost at most about {point_us:.1f} us a call by its own calibration, so they do not account for that difference, and the page names no cause for it. The sum of the step medians fits {(1 - a_sum / a_probe):.1%} under the probe build's calls. Inside the probe build every call's steps add up to the call, so that gap comes from taking the median of each step apart and not from time outside the steps.

{chr(10).join(step_rows)}

Four steps hold {add(shares[n] for n in NAMED_STEPS):.1%} of the fixed cost. The copy to the host holds {shares[NAMED_STEPS[0]]:.1%}, with the wait for the kernels inside it. `cudaFree` holds {shares['cudaFree']:.1%}, `cudaMalloc` {shares['cudaMalloc']:.1%} and `cudaEventRecord` {shares['cudaEventRecord']:.1%}. No other step holds more than {OTHER_SHARE:.0%} of it either way. A step named more than once in a call, such as the four `cudaMalloc` of masked reduce, counts once with the time of all its points.

### Do the steps add up to the call

Not by the protocol's line, and the line could not tell. The protocol counts the steps as adding up to the call in a condition and size when the probe build's median complete call lies within 5% of the call build's. It does in {near} of the {len(cells)} conditions and sizes, with ratios from {min(ratios.values()):.3f} to {max(ratios.values()):.3f}. The same line between the later and the earlier blocks of one build is missed in {wide['call']} of {len(cells)} by the call build, with ratios from {min(reference['call']):.3f} to {max(reference['call']):.3f}, and in {wide['probe']} of {len(cells)} by the probe build, from {min(reference['probe']):.3f} to {max(reference['probe']):.3f}. The protocol takes each of those halves from two blocks, so each half median comes from 10 warm samples where each build's whole median comes from 20, which leaves the halves noisier. So the blocks of the call build cross the line against each other at least as often as the probe build crosses it against the call build, and at these sample counts the probe cannot be told apart from the spread between blocks.

### At 32 by 32

The smallest calls are the ones the fixed cost decides. Every value is the median of 20 warm samples in microseconds. Steps summed is the sum of the step medians, which is not the median of the probe build's calls.

{chr(10).join(small_rows)}

The copy to the host holds {min(small_shares):.0%} to {max(small_shares):.0%} of the summed steps at this size.

### What does not add up

The fit is a fixed cost and a cost per byte moved, and {len(misfit)} of the {len(names)} steps miss their own medians by more than 25% at some size. The largest miss among the steps with a positive fixed cost is the copy to the host at masked reduce 1024 by 1024, where its fit gives {copy_fitted * 1000:.2f} us against a median of {copy_median * 1000:.2f} us, {copy_fitted / copy_median:.1f} times over. Its median there is also lower than the {copy_before * 1000:.2f} us of masked reduce at 256 by 256. The page names no cause for either. Check input, allocate host result and return and release result have a negative fixed cost. Check input shows how far apart the workloads lie. It takes {masked_check * 1000:.2f} us for masked reduce at 1024 by 1024 and {stencil_check * 1000:.2f} us for the stencil, while in every histogram it stays between {min(histogram_check) * 1000:.2f} and {max(histogram_check) * 1000:.2f} us at every size. One line through workloads that far apart can cross zero below the smallest calls, so a negative fixed cost is a property of this fit and not a time any step took. The page does not say what the driver does inside any call. With no profiler trace, what happens inside a step below the API call it is named after is not explained. The masked reduce and stencil times of check input come from host checks that faster forms have since replaced, timed in the [range check session](range-check-results.md) and the [finite check session](finite-check-results.md).
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    data = load()
    print(answers(data, analyse(data)))


if __name__ == "__main__":
    main()
