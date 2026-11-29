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
    step_sum = {c: sum(step_medians[(c, n)] for n in names) for c in cells}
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
    a_steps = sum(a for a, _ in numbers["step_fits"].values())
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    data = load()
    print(answers(data, analyse(data)))


if __name__ == "__main__":
    main()
