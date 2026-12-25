"""Write the predictions of docs/complete-call-protocol.json from two published sessions.

Every prediction is the median of the warm samples of one complete call in milliseconds, for one
build, condition and size. The protocol counts it as a miss when the measured median lies more than
25 percent of the prediction from it.

The split session of December 16, 2026 gives the complete calls. It is the last session that timed
them with no probe point, and its src, include and benchmark are those of the build before the
change. Its probe build gives check input, the step at the front of each CUDA call that holds the
host checks. Masked reduce checks for NaN and infinity and then checks the range of the selected
sum. The stencil makes the first check alone.

The finite check session of December 24, 2026 gives the checks as they are now. Its build after the
change is the only published one that holds both new forms.

The build before the change is predicted to repeat the published calls. So is the histogram in the
build after it, because the histogram calls neither check. Masked reduce and the stencil after the
change are predicted as the published call less the published check input plus the new checks. The CPU
calls have no published steps. They run the same checks on the same values as the CUDA calls, so they
lose the same time in the forecast.

The old and the new checks were not timed alike. The published step was timed inside a CUDA call and
the new checks alone in a loop. The range check session, whose processor load read 33 to 62 percent,
timed the old checks of masked reduce alone as well, at 5,299.6 us for 1024 by 1024 against 4,239.0 us
for the step. A check timed alone can take longer than in a call.

The forecast also names the backend it expects to be faster, for each CUDA condition against the CPU
call on the same input. The rule takes the same time off both backends, so it can never expect that
order to change. A changed order in the session would show where the rule fails.

Run with --write to write the file and with no argument to check it. Nothing here measures anything.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import report_cuda_split  # noqa: E402
import report_finite_check  # noqa: E402
from report_range_check import require  # noqa: E402
import run_cuda_gen4  # noqa: E402

FORECAST = ROOT / "docs" / "evidence" / "complete-call-forecast.json"
BUILDS = ("before", "after")
CPU = "cpu_optimized_2"
SIDES = (32, 256, 1024)
# The published checks each workload makes on the host before its work.
CHECKS = {"masked_reduce": ("finite", "range"), "stencil3x3": ("finite",), "tile_histogram": ()}
REPEATED, FASTER_CHECKS = "published call", "published call less the old checks plus the new checks"


def whole_ns(text):
    """A duration the benchmark wrote in milliseconds, as the whole nanoseconds it came from."""
    exact = Fraction(text) * 10 ** 6
    found = round(exact)
    if found < 0 or abs(exact - found) > Fraction(1, 1000):
        raise ValueError(f"{text!r} ms is not a whole number of nanoseconds")
    return found


def median_ms(samples):
    """The exact median of whole nanoseconds, in milliseconds."""
    return statistics.median([Fraction(value) for value in samples]) / 10 ** 6


def rule(workload, build):
    return FASTER_CHECKS if build == "after" and CHECKS[workload] else REPEATED


def predicted(name, call, old_checks, new_checks):
    """One prediction from a call and the checks it holds, all in the same unit."""
    return call if name == REPEATED else call - old_checks + new_checks


def order(cpu, cuda):
    return "CPU" if cpu < cuda else "CUDA" if cuda < cpu else "equal"


def comparisons():
    """Each CUDA condition as (workload, side, distribution, backend), in the benchmark's order."""
    return [condition for condition in run_cuda_gen4.conditions() if condition[3] != CPU]


def published(root=ROOT):
    """The two receipts and every published median a prediction uses, exact, in milliseconds."""
    split, finite = report_cuda_split.load(root), report_finite_check.load(root)
    calls, steps, checks = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in split["calls"]:
        if row["build"] == "call" and int(row["iteration"]) > 0:
            calls[(row["workload"], int(row["side"]), row["distribution"], row["backend"])].append(whole_ns(row["host_total_ms"]))
    blocks = split["protocol"]["blocks"]
    for row in split["steps"]:
        if blocks[int(row["block"])] == "probe" and row["step"] == "check input" and CHECKS[row["workload"]] \
                and int(row["iteration"]) > 0:
            steps[(row["workload"], int(row["side"]))].append(int(row["ns"]))
    for row in finite["rows"]:
        if row["build"] == "after" and row["condition"] == "plain" and int(row["iteration"]) > 0:
            for workload, parts in CHECKS.items():
                if parts:
                    checks[(workload, int(row["side"]))].append(sum(int(row[f"{part}_ns"]) for part in parts))
    checked = {(workload, side) for workload, parts in CHECKS.items() if parts for side in SIDES}
    require(set(calls) == set(run_cuda_gen4.conditions()) and all(len(v) == 20 for v in calls.values()),
            "expected 20 warm calls of every condition in the split session")
    require(set(steps) == checked and all(len(v) == 20 for v in steps.values()),
            "expected 20 warm check input steps for each checked workload and size in the split session")
    require(set(checks) == checked and all(len(v) == 80 for v in checks.values()),
            "expected 80 warm samples of the new checks at each size in the finite check session")
    return {"split": split["receipt"], "finite": finite["receipt"],
            "calls": {key: median_ms(value) for key, value in calls.items()},
            "old_checks": {key: median_ms(value) for key, value in steps.items()},
            "new_checks": {key: median_ms(value) for key, value in checks.items()}}


def exact_float(value):
    """Seven decimals of a millisecond are tenths of a nanosecond, which hold every median here exactly."""
    found = round(float(value), 7)
    require(Fraction(str(found)) == value, f"{value} ms does not fit seven decimals")
    return found


def predictions(numbers):
    found = []
    for build in BUILDS:
        for workload, side, distribution, backend in run_cuda_gen4.conditions():
            name = rule(workload, build)
            call = numbers["calls"][(workload, side, distribution, backend)]
            old, new = (numbers[key].get((workload, side), 0) for key in ("old_checks", "new_checks"))
            value = predicted(name, call, old, new)
            require(value > 0, f"the forecast of {workload} at {side} is not above zero")
            entry = {"build": build, "workload": workload, "side": side, "distribution": distribution, "backend": backend,
                     "predicted_ms": exact_float(value), "from": name}
            if name == FASTER_CHECKS:
                entry["basis_ms"] = {"published call": exact_float(call), "published check input": exact_float(old),
                                     "published new checks": exact_float(new)}
            found.append(entry)
    return found


def orders(entries):
    """The backend the forecast expects to be faster, before and after, for each CUDA condition."""
    value = {(e["build"], e["workload"], e["side"], e["distribution"], e["backend"]): e["predicted_ms"] for e in entries}
    found = []
    for workload, side, distribution, backend in comparisons():
        faster = {build: order(value[(build, workload, side, distribution, CPU)],
                               value[(build, workload, side, distribution, backend)]) for build in BUILDS}
        found.append({"workload": workload, "side": side, "distribution": distribution, "backend": backend, **faster,
                      "changes": faster["before"] != faster["after"]})
    return found


def forecast(root=ROOT):
    numbers = published(root)
    entries = predictions(numbers)
    split, finite = numbers["split"], numbers["finite"]
    document = {
        "schema_version": 1,
        "target": "docs/complete-call-protocol.json",
        "written_before": "the first sample of that session. The commit that adds this file is older than the session, "
                          "which the session's receipt records by revision",
        "predicts": "the median of the warm samples of one complete call on the host clock, for one build, condition and "
                    "size, in milliseconds",
        "miss_line": 0.25,
        "source_sessions": {
            "calls and check input": {"page": "docs/cuda-split-results.md", "receipt": "docs/evidence/cuda-split-execution.json",
                                      "source": split["source"], "calls_sha256": split["calls_sha256"],
                                      "steps_sha256": split["steps_sha256"]},
            "new checks": {"page": "docs/finite-check-results.md", "receipt": "docs/evidence/finite-check-execution.json",
                           "source": finite["builds"]["after"]["commit"], "csv_sha256": finite["csv_sha256"]},
        },
        "rules": {
            REPEATED: "the median of the 20 warm calls the split session made with no probe point, in the same condition and size",
            FASTER_CHECKS: "that median less the median check input step of the split session's probe build at the same size, "
                           "plus the median time the finite check session gives the checks this workload makes, in its build "
                           "after the change. Masked reduce makes both checks and the stencil the first alone. The step was timed "
                           "inside a CUDA call and the new checks alone in a loop",
        },
        "order_rule": "the backend with the lower prediction is expected to be faster. The rules take the same time off the CPU "
                      "call and the CUDA call on one input, so this forecast can never expect their order to change",
        "predictions": entries,
        "faster_backend": orders(entries),
    }
    return json.dumps(document, indent=2) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write the forecast file instead of checking it")
    args = parser.parse_args(argv)
    expected = forecast()
    name = FORECAST.relative_to(ROOT).as_posix()
    if args.write:
        FORECAST.write_text(expected, encoding="utf-8", newline="\n")
        print(f"wrote {name}")
        return 0
    if not FORECAST.exists() or FORECAST.read_text(encoding="utf-8") != expected:
        print(f"{name} differs from the published sessions", file=sys.stderr)
        return 1
    print(f"{name} matches the published sessions: {len(json.loads(expected)['predictions'])} predictions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
