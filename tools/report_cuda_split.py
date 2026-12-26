"""Answer the three questions of docs/cuda-split-protocol.json from the retained split session.

The copy back question: the wait build's wait for kernels and its copy to the host beside their
predictions, and their sum beside the published copy to the host step. The context question:
the context build's complete call and every step of it beside their predictions for every
histogram condition and size, its complete call beside this session's probe build, and the
protocol's rule for whether the allocation share is avoided as measured. The check input
question: check finite and the range check of masked reduce in the wait and context builds
beside their predictions, and the part with the larger median.

Every prediction of docs/evidence/cuda-split-forecast.json is set beside its measurement in
docs/evidence/cuda-split-forecast-check.csv. A prediction misses when it lies more than 25
percent from the measured median, or when the measured median is zero. Each miss gets one
reason. The reasons were written after the session and before this report, and each names
what carries a miss, never a cause:

under 1 us: the prediction and the measurement both lie under 1 us, fewer than ten steps of the
clock's 100 ns, so one step of the clock is more than a tenth of the value.
session: the forecast's own rule, fed with this session's probe build medians in place of the
published ones, lies within 25 percent of the measurement. The miss is then carried by a change
between the two sessions, and the report names no cause for that change.
not explained: anything else.

A miss takes the first of these that fits, in this order.

Every comparison with the 25 percent line and the 1 us line is made in exact fractions of the
decimals the files hold, so a value that lies exactly on a line is not moved off it by binary
rounding. The page and the check table show the same values as floating point numbers.

Run with --write to write the page and the check table, with --check to check both, and with no
argument to print the answers. Nothing here measures anything.
"""
import argparse
import csv
from collections import Counter, defaultdict
import datetime
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cost_model  # noqa: E402
import forecast_cuda_split  # noqa: E402
import report_cuda_probe  # noqa: E402
import run_cuda_probe  # noqa: E402

PAGE = "docs/cuda-split-results.md"
TABLE = "docs/evidence/cuda-split-forecast-check.csv"
# tools/render_split_figure.py draws the figure from analyse() and records its layouts here.
FIGURE_RECORD = "docs/cuda-split-steps-figure.json"
FIGURE = "cuda-split-steps-obscur"
MISS = forecast_cuda_split.MISS
UNDER_MS = 0.001
# The same lines as exact fractions, for every comparison that decides a miss or a reason.
MISS_EXACT = Fraction(str(MISS))
UNDER_MS_EXACT = Fraction(str(UNDER_MS))
CLOCK_STEP_NS = 100
STEPPED = ("probe", "wait", "context")
COPY = "cudaMemcpyAsync to host"
WAIT = "wait for kernels"
SUM = "wait for kernels and cudaMemcpyAsync to host"
HISTOGRAM = [c for c in cost_model.CONDITIONS if c[0] == "tile_histogram"]
# The steps each measure of the forecast sums, in the build it names.
MEASURES = {SUM: (WAIT, COPY), "check input, the range check alone": ("check input",),
            "check finite and check input": ("check finite", "check input")}
CHECK_MEASURES = ("check finite", "check input, the range check alone", "check finite and check input")
REASONS = ("under 1 us", "session", "not explained")
QUESTIONS = {"copy back": "The copy back step", "check input": "Check input of masked reduce",
             "context": "The reuse context"}
TABLE_HEADER = ["question", "build", "workload", "distribution", "backend", "side", "measure", "predicted_ms",
                "measured_ms", "error", "miss", "reason", "session_rule_ms"]


def require(condition, message):
    """Fail even under python -O, which strips assert statements."""
    if not condition:
        raise SystemExit(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def within(value, measured):
    """True when value lies within 25 percent of measured either way. Both are exact fractions."""
    return measured > 0 and abs(value / measured - 1) <= MISS_EXACT


def load(root=ROOT):
    evidence = root / "docs" / "evidence"
    receipt_bytes = (evidence / "cuda-split-execution.json").read_bytes().replace(b"\r\n", b"\n")
    receipt = json.loads(receipt_bytes.decode("utf-8"))
    protocol_bytes = (root / "docs" / "cuda-split-protocol.json").read_bytes()
    forecast_bytes = (evidence / "cuda-split-forecast.json").read_bytes()
    calls_bytes = (evidence / "cuda-split-calls.csv").read_bytes()
    steps_bytes = (evidence / "cuda-split-steps.csv").read_bytes()
    require(sha256(protocol_bytes) == receipt["protocol_sha256"], "the split protocol changed after its run")
    require(sha256(forecast_bytes) == receipt["forecast_sha256"], "the split forecast changed after its run")
    require(sha256(calls_bytes) == receipt["calls_sha256"], "retained samples changed: cuda-split-calls.csv")
    require(sha256(steps_bytes) == receipt["steps_sha256"], "retained samples changed: cuda-split-steps.csv")
    require(receipt["status"] == "passed", "the split session did not pass")
    protocol = json.loads(protocol_bytes)
    calls = list(csv.DictReader(calls_bytes.decode("utf-8").splitlines()))
    steps = list(csv.DictReader(steps_bytes.decode("utf-8").splitlines()))
    try:
        run_cuda_probe.validate_session(calls, steps, protocol)
    except ValueError as error:
        raise SystemExit(f"the split session is not the protocol's output: {error}")
    # The forecast once more with every number as the exact decimal the file holds.
    exact = json.loads(forecast_bytes, parse_float=Fraction)
    return {"receipt": receipt, "protocol": protocol, "forecast": json.loads(forecast_bytes), "calls": calls,
            "steps": steps, "predicted_exact": [p.get("predicted_ms") for p in exact["predictions"]]}


def cell_key(row):
    return (row["workload"], row["distribution"], row["backend"], int(row["side"]))


def question(entry):
    if entry["build"] == "wait" and entry["measure"] in (WAIT, COPY, SUM):
        return "copy back"
    if entry["workload"] == "masked_reduce" and entry["measure"] in CHECK_MEASURES:
        return "check input"
    return "context"


def analyse(data):
    """Every number the answers use, as plain values."""
    protocol = data["protocol"]
    cells = [(*condition, side) for condition in cost_model.CONDITIONS for side in cost_model.SIDES]
    builds = {str(i): b for i, b in enumerate(protocol["blocks"])}
    totals, downloads = defaultdict(list), defaultdict(list)
    totals_exact, downloads_exact = defaultdict(list), defaultdict(list)
    for row in data["calls"]:
        if row["backend"] != "cpu_optimized_2" and int(row["iteration"]) > 0:
            totals[(row["build"], cell_key(row))].append(float(row["host_total_ms"]))
            downloads[(row["build"], cell_key(row))].append(float(row["download_ms"]))
            totals_exact[(row["build"], cell_key(row))].append(Fraction(row["host_total_ms"]))
            downloads_exact[(row["build"], cell_key(row))].append(Fraction(row["download_ms"]))
    require(all(len(totals[(b, c)]) == 20 for b in run_cuda_probe.builds_of(protocol) for c in cells),
            "expected 20 warm calls of each build for every condition and size")
    calls = {key: statistics.median(values) for key, values in totals.items()}
    download = {key: statistics.median(values) for key, values in downloads.items()}
    calls_exact = {key: statistics.median(values) for key, values in totals_exact.items()}
    download_exact = {key: statistics.median(values) for key, values in downloads_exact.items()}

    # Each probe call's named steps, a name met more than once counting once with all its times.
    per_call = defaultdict(lambda: defaultdict(int))
    for row in data["steps"]:
        per_call[(builds[row["block"]], cell_key(row), row["block"], int(row["iteration"]))][row["step"]] += int(row["ns"])
    samples = defaultdict(list)
    for (build, cell, _, iteration), named in per_call.items():
        if iteration > 0:
            samples[(build, cell)].append(named)
    require(all(len(samples[(b, c)]) == 20 for b in STEPPED for c in cells),
            "expected 20 warm probe calls of each probe build for every condition and size")
    known = {b: {s for steps in protocol["steps"][b].values() for s in steps} for b in STEPPED}

    def step_exact(build, cell, *names):
        """The median over the warm calls of the sum of the named steps, in milliseconds, as a fraction."""
        require(all(n in known[build] for n in names), f"the {build} build has no step {names}")
        sums = [sum(named.get(n, 0) for n in names) for named in samples[(build, cell)]]
        return statistics.median([Fraction(n) for n in sums]) / 10 ** 6

    def step(build, cell, *names):
        """The median over the warm calls of the sum of the named steps, in milliseconds."""
        return float(step_exact(build, cell, *names))

    def probe(cell, *names):
        return step("probe", cell, *names)

    def rules(step, calls, download):
        """The measurement and the session rule for each entry, read through one step function."""
        def probe(cell, *names):
            return step("probe", cell, *names)

        def measured(entry, cell):
            if entry["measure"] == "complete call":
                return calls[(entry["build"], cell)]
            return step(entry["build"], cell, *MEASURES.get(entry["measure"], (entry["measure"],)))

        def session_rule(entry, cell):
            """The forecast's rule for this entry, fed with this session's probe build medians."""
            measure, build = entry["measure"], entry["build"]
            if build == "wait" and measure == WAIT:
                return probe(cell, COPY) - download[("probe", cell)]
            if build == "wait" and measure == COPY:
                return download[("probe", cell)]
            if build == "wait" and measure == SUM:
                return probe(cell, COPY)
            if measure in CHECK_MEASURES:
                finite = probe(("stencil3x3", "uniform", "cuda_baseline", cell[3]), "check input")
                whole = probe(cell, "check input")
                return {"check finite": finite, "check input, the range check alone": whole - finite,
                        "check finite and check input": whole}[measure]
            if measure == "complete call":
                return calls[("probe", cell)] - report_cuda_probe.add(probe(cell, n) for n in forecast_cuda_split.CONTEXT_DROPPED)
            return probe(cell, measure)
        return measured, session_rule

    measured, session_rule = rules(step, calls, download)
    measured_exact, session_rule_exact = rules(step_exact, calls_exact, download_exact)

    entries = []
    for prediction, predicted_exact in zip(data["forecast"]["predictions"], data["predicted_exact"], strict=True):
        cell = (prediction["workload"], prediction["distribution"], prediction["backend"], prediction["side"])
        value, predicted, alternative = measured(prediction, cell), prediction.get("predicted_ms"), session_rule(prediction, cell)
        value_exact = measured_exact(prediction, cell)
        entry = {"question": question(prediction), "build": prediction["build"], "cell": cell,
                 "measure": prediction["measure"], "predicted": predicted, "measured": value,
                 "session_rule": alternative, "error": None, "miss": None, "reason": ""}
        if predicted is not None:
            entry["error"] = predicted / value - 1 if value > 0 else None
            entry["miss"] = not within(predicted_exact, value_exact)
            if entry["miss"]:
                if predicted_exact < UNDER_MS_EXACT and value_exact < UNDER_MS_EXACT:
                    entry["reason"] = "under 1 us"
                elif within(session_rule_exact(prediction, cell), value_exact):
                    entry["reason"] = "session"
                else:
                    entry["reason"] = "not explained"
        else:
            entry["reason"] = "not predicted"
        entries.append(entry)
    require(len(entries) == len(data["forecast"]["predictions"]) == 192, "expected the 192 predictions of the forecast")

    context = {}
    for condition in HISTOGRAM:
        for side in cost_model.SIDES:
            cell = (*condition, side)
            context[cell] = {"probe": calls[("probe", cell)], "context": calls[("context", cell)],
                             "allocation": probe(cell, "cudaMalloc") + probe(cell, "cudaFree"),
                             "dropped": report_cuda_probe.add(probe(cell, n) for n in forecast_cuda_split.CONTEXT_DROPPED),
                             "probe_copy": probe(cell, COPY), "context_copy": step("context", cell, COPY),
                             "wait_copy": step("wait", cell, COPY), "wait": step("wait", cell, WAIT),
                             "near_copy": within(step_exact("context", cell, COPY), step_exact("wait", cell, COPY)),
                             "avoided": (calls_exact[("probe", cell)] - calls_exact[("context", cell)]
                                         >= (1 - MISS_EXACT) * (step_exact("probe", cell, "cudaMalloc")
                                                                + step_exact("probe", cell, "cudaFree")))}
    copy_back = {cell: {"wait": step("wait", cell, WAIT), "copy": step("wait", cell, COPY),
                        "device": download[("wait", cell)]} for cell in cells}
    check = {}
    for side in cost_model.SIDES:
        cell = ("masked_reduce", "uniform", "cuda_baseline", side)
        for build in ("wait", "context"):
            check[(build, side)] = {"finite": step(build, cell, "check finite"), "range": step(build, cell, "check input")}
    return {"cells": cells, "calls": calls, "download": download, "entries": entries, "context": context,
            "copy_back": copy_back, "check": check,
            "calibration": run_cuda_probe.calibration(data["receipt"], STEPPED)}


def find(numbers, build, cell, measure):
    found = [e for e in numbers["entries"] if (e["build"], e["cell"], e["measure"]) == (build, cell, measure)]
    require(len(found) == 1, f"no single prediction for {build} {cell} {measure}")
    return found[0]


def check_table(numbers):
    def ms(value):
        return "" if value is None else f"{value:.9f}"

    lines = [",".join(TABLE_HEADER)]
    for e in numbers["entries"]:
        workload, distribution, backend, side = e["cell"]
        error = "" if e["error"] is None else f"{e['error']:+.4f}"
        miss = "" if e["miss"] is None else ("yes" if e["miss"] else "no")
        measure = f'"{e["measure"]}"' if "," in e["measure"] else e["measure"]
        lines.append(",".join([e["question"], e["build"], workload, distribution, backend, str(side), measure,
                               ms(e["predicted"]), ms(e["measured"]), error, miss, e["reason"], ms(e["session_rule"])]))
    return "\n".join(lines) + "\n"


def counts(numbers):
    """For each question, how many predictions hit and how many misses each reason holds."""
    found = {q: Counter() for q in QUESTIONS}
    for e in numbers["entries"]:
        found[e["question"]]["hit" if not e["miss"] else e["reason"]] += 1
    return found


def answers(numbers):
    lines = []
    for q, tally in counts(numbers).items():
        lines.append(f"{QUESTIONS[q]}: {sum(tally.values())} predictions, {tally['hit']} within 25%, "
                     + ", ".join(f"{tally[r]} {r}" for r in REASONS) + ".")
    for cell, values in numbers["context"].items():
        saving = values["probe"] - values["context"]
        lines.append(f"  context {cost_model.LABELS[cell[:3]]} {cell[3]}: probe {values['probe'] * 1000:.1f} us, context "
                     f"{values['context'] * 1000:.1f} us, saving {saving * 1000:.1f} us, dropped steps "
                     f"{values['dropped'] * 1000:.1f} us, allocation {values['allocation'] * 1000:.1f} us, copy step "
                     f"{values['probe_copy'] * 1000:.1f} against {values['context_copy'] * 1000:.1f} us")
    for (build, side), values in numbers["check"].items():
        total = values["finite"] + values["range"]
        lines.append(f"  check input {build} {side}: finite {values['finite'] * 1000:.2f} us, range "
                     f"{values['range'] * 1000:.2f} us, range share {values['range'] / total:.1%}")
    return "\n".join(lines)


# The SHA-256 of the range check loop's body as the split session ran it, from its opening brace to the
# line before its closing one, with LF line ends. The paragraph describes that body, so it must still be there.
LOOP_BODY_SHA256 = "55101fab7887872c3d160fd183aa91a10c9d006fd4484ff07a6f46ed15dbc413"
FIRST_PASS_CALL = "if (!reduction_range_bounded(values, mask)) reduction_range_loop(values, mask);"
FIRST_PASS_BOUND = "const double limit = std::numeric_limits<double>::max() / 8 / static_cast<double>(n);"


def function_body(header, name, returns="void"):
    """The text of one function of the header, from its name to the line before its closing brace."""
    body = header[header.index(f"inline {returns} {name}("):]
    return body[:body.index("\n}\n")]


def range_check_reading(root):
    """The source lines the range check paragraph reads, each required to say what the page says."""
    reading = {"header": "include/hbr/detail/validation.hpp", "source": "src/cuda.cu", "benchmark": "tools/cuda_benchmark.cpp",
               "build": "CMakeLists.txt"}
    text = {k: (root / v).read_text(encoding="utf-8") for k, v in reading.items()}
    require('detail::finite(values); HBR_PROBE_CHECK("check finite");\n    detail::reduction_range(values, mask); HBR_PROBE("check input");'
            in text["source"], "the check input probe points no longer bracket detail::reduction_range alone")
    # The session timed the loop with its body in reduction_range. A later header may keep that loop, renamed
    # reduction_range_loop, behind a first pass, and then the paragraph says so.
    reading["renamed"] = "inline void reduction_range_loop(" in text["header"]
    loop = "reduction_range_loop" if reading["renamed"] else "reduction_range"
    if reading["renamed"]:
        require(FIRST_PASS_CALL in function_body(text["header"], "reduction_range")
                and FIRST_PASS_BOUND in function_body(text["header"], "reduction_range_bounded", "bool"),
                "detail::reduction_range no longer does what the page says")
    body = function_body(text["header"], loop)
    require(sha256(body[body.index("{"):].encode("utf-8")) == LOOP_BODY_SHA256, f"detail::{loop} no longer does what the page says")
    require("mask[i] = i%3 != 0;" in text["benchmark"], "the benchmark mask no longer selects indexes that are not multiples of three")
    require(all(f"target_compile_definitions(hbr_cuda_probe_{build}_bench PRIVATE HBR_PROBE_STEPS=1 HBR_PROBE_CHECKS=1" in text["build"]
                for build in ("wait", "context")), "the wait and context builds no longer read the clock after the finite check")
    return reading


def utc(stamp):
    return datetime.datetime.fromisoformat(stamp).astimezone(datetime.timezone.utc)


def label(cell):
    return f"{cost_model.LABELS[cell[:3]]}"


def report(data, numbers):
    """The results page. Every sentence that names a result is checked here."""
    receipt, protocol = data["receipt"], data["protocol"]
    entries, cells = numbers["entries"], numbers["cells"]
    tally = counts(numbers)
    misses = sum(1 for e in entries if e["miss"])
    reasons = Counter(e["reason"] for e in entries if e["miss"])
    require(all(e["miss"] is not None for e in entries), "a prediction was not made, which the page does not say")

    started, committed = utc(receipt["started_utc"]), utc(receipt["protocol_committed_utc"])
    lead_hours = (started - committed).total_seconds() / 3600
    require(lead_hours > 0 and receipt["forecast_commit"] == receipt["protocol_commit"],
            "the protocol and forecast were not committed before the session")
    (busy_low, busy_high), (memory_low, memory_high), reading_count = report_cuda_probe.gpu_load(receipt)
    readings = receipt["pcie_link_readings"]
    require(all((r["gen_current"], r["width_current"], r["gen_max"]) == (4, 16, 4) for r in readings),
            "a link reading gave another link than generation 4 with 16 lanes")
    calibration = numbers["calibration"]
    reads = [c["probe clock read ns"] for c in calibration]
    points = [c["probe point ns"] for c in calibration]
    require(all(c["probe clock step ns"] == CLOCK_STEP_NS for c in calibration), "the clock step is no longer 100 ns")
    scheduling = receipt["gpu_scheduling"]

    def us(value_ms, places=1):
        return f"{value_ms * 1000:.{places}f}"

    def mark(e):
        if not e["miss"]:
            return ""
        error = "measured zero" if e["error"] is None else f"{e['error']:+.1%}"
        return f"{error} ({e['reason']})"

    # The copy back step.
    copy_rows = ["| Condition | Size | Wait for kernels, predicted | Measured | Copy to host, predicted | Measured | "
                 "Sum, predicted | Measured | Misses |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for cell in cells:
        parts = [find(numbers, "wait", cell, m) for m in (WAIT, COPY, SUM)]
        missed = ", ".join(f"{name} {mark(e)}" for name, e in zip(("wait", "copy", "sum"), parts) if e["miss"])
        copy_rows.append(f"| {label(cell)} | {cell[3]} | "
                         + " | ".join(f"{us(e['predicted'])} | {us(e['measured'])}" for e in parts)
                         + f" | {missed or 'none'} |")
    copy_back = numbers["copy_back"]
    small = [cell for cell in cells if cell[3] == 32]
    wait_share = [copy_back[c]["wait"] / (copy_back[c]["wait"] + copy_back[c]["copy"]) for c in small]
    require(min(wait_share) > 0.8, "the wait no longer holds most of the copy back step at 32 by 32")
    sums = [find(numbers, "wait", c, SUM) for c in cells]
    copies = [find(numbers, "wait", c, COPY) for c in cells]
    waits = [find(numbers, "wait", c, WAIT) for c in cells]
    copy_misses = [e for e in copies if e["miss"]]
    require(all(e["error"] is not None and e["error"] > 0 for e in copy_misses),
            "a missed copy prediction now lies under its measurement, which the page does not say")
    under_probe = [c for c in cells if copy_back[c]["copy"] < numbers["download"][("probe", c)]]
    require(all(c["copy"] < c["device"] for c in copy_back.values()),
            "the wait build's copy on the host clock is no longer shorter than its download interval in every cell")
    big = ("stencil3x3", "uniform", "cuda_baseline", 1024)
    require(copy_back[big]["copy"] > copy_back[big]["wait"]
            and all(copy_back[c]["copy"] < copy_back[c]["wait"] for c in cells if c != big),
            "the copy no longer outweighs the wait in the stencil at 1024 by 1024 alone")

    # The reuse context.
    context = numbers["context"]
    context_rows = ["| Condition | Size | Predicted call | Context call | Probe build call | Saving | "
                    "75% of cudaMalloc and cudaFree | Allocation share avoided as measured |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    avoided = []
    for cell, values in context.items():
        e = find(numbers, "context", cell, "complete call")
        saving = values["probe"] - values["context"]
        line = 0.75 * values["allocation"]
        avoided.append(values["avoided"])
        context_rows.append(f"| {label(cell)} | {cell[3]} | {us(e['predicted'])} | {us(values['context'])} | "
                            f"{us(values['probe'])} | {us(saving)} | {us(line)} | {'yes' if values['avoided'] else 'no'} |")
    require(all(avoided), "the allocation share is no longer avoided as measured in every histogram condition and size")
    beyond = {cell: (v["probe"] - v["context"]) - v["dropped"] for cell, v in context.items()}
    copy_part = {cell: (v["probe_copy"] - v["context_copy"]) / beyond[cell] for cell, v in context.items()}
    require(all(b > 0 for b in beyond.values()), "the context call no longer saves more than the steps it does not take")
    require(all(p > 0.5 for p in copy_part.values()),
            "the copy to the host no longer carries most of the saving beyond the steps the context does not take")
    smaller = [c for c in context if c[3] < 1024]
    largest = [c for c in context if c[3] == 1024]
    near = {c for c in context if context[c]["near_copy"]}
    near_copy = [c for c in smaller if c in near]
    far_copy = [c for c in smaller if c not in near]
    require(far_copy, "every context copy at 32 and 256 lands near the wait build's copy, which the page does not say")
    require(near_copy, "no context copy at 32 and 256 lands near the wait build's copy, which the page does not say")
    require({c[1] for c in far_copy} == {"single_bin"}, "a context copy far from the copy alone is no longer a one bin histogram")
    bins = {"cuda_baseline": "global bins", "cuda_shared": "shared bins"}
    far_text = " and ".join(f"with {bins[b]} at {' and '.join(str(c[3]) for c in far_copy if c[2] == b)}"
                            for b in bins if any(c[2] == b for c in far_copy))
    require(all(v["context_copy"] < v["probe_copy"] for v in context.values()),
            "a context copy step is no longer shorter than the probe build's")
    calls_predicted = [find(numbers, "context", c, "complete call") for c in context]
    require(all(e["miss"] and e["error"] > 0 for e in calls_predicted),
            "a context call no longer lies more than 25% under its prediction")
    step_names = [s for s in protocol["steps"]["context"]["tile_histogram"]]
    step_rows = ["| Step | Measured, us | Predicted, us | Within 25% | Under 1 us | Session | Not explained |",
                 "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for name in dict.fromkeys(step_names):
        if name == "check owner":
            continue
        found = [find(numbers, "context", c, name) for c in context]
        tally_step = Counter("hit" if not e["miss"] else e["reason"] for e in found)
        measured_range = f"{min(e['measured'] for e in found) * 1000:.2f} to {max(e['measured'] for e in found) * 1000:.2f}"
        predicted_range = f"{min(e['predicted'] for e in found) * 1000:.2f} to {max(e['predicted'] for e in found) * 1000:.2f}"
        step_rows.append(f"| {name} | {measured_range} | {predicted_range} | {tally_step['hit']} | "
                         f"{tally_step['under 1 us']} | {tally_step['session']} | {tally_step['not explained']} |")
    # Check owner has no prediction. Its medians are read straight from the steps.
    owner_values = sorted(check_owner_medians(data))
    context_misses = sum(1 for e in entries if e["miss"] and e["build"] == "context")
    zero_misses = sum(1 for e in entries if e["miss"] and e["error"] is None)

    # Check input.
    check = numbers["check"]
    check_rows = ["| Build | Size | Check finite, predicted | Measured | Range check, predicted | Measured | "
                  "Both, predicted | Measured | Larger part | Its share |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    shares = {}
    for side in cost_model.SIDES:
        cell = ("masked_reduce", "uniform", "cuda_baseline", side)
        for build in ("wait", "context"):
            parts = [find(numbers, build, cell, m) for m in CHECK_MEASURES]
            values = check[(build, side)]
            larger = "range check" if values["range"] > values["finite"] else "check finite"
            share = max(values.values()) / (values["finite"] + values["range"])
            shares[(build, side)] = (larger, share)
            check_rows.append(f"| {build} | {side} | "
                              + " | ".join(f"{us(e['predicted'], 2)} | {us(e['measured'], 2)}" for e in parts)
                              + f" | {larger} | {share:.1%} |")
    require(all(larger == "range check" for larger, _ in shares.values()),
            "the range check no longer has the larger median at every size in both builds")
    check_entries = [e for e in entries if e["question"] == "check input"]
    require(not any(e["miss"] for e in check_entries), "a check input prediction now misses, which the page does not say")
    big_check = check[("wait", 1024)]
    share_values = [share for _, share in shares.values()]
    range_check = range_check_reading(ROOT)
    renamed_note = (f" The header changed after the session, which ran from source `{receipt['source']}`. "
                    "`detail::reduction_range` now runs a first pass, `detail::reduction_range_bounded`, that compares the "
                    "selected absolute values with DBL_MAX / 8 / n, where n is the number of values, one block at a time, "
                    "and it runs the loop described above, renamed "
                    "`detail::reduction_range_loop` with its body unchanged, only when that pass cannot show that the loop "
                    "stays in range. The session timed the loop alone, and a [later session](range-check-results.md) timed the "
                    "function before and after that change." if range_check["renamed"] else "")
    finite_note = (" Check finite was a loop that asked `std::isfinite` about one value at a time when the session ran. "
                   "`detail::finite` has replaced it, and the [finite check session](finite-check-results.md) timed both.")
    pixels = 1024 * 1024
    selected = sum(1 for i in range(pixels) if i % 3 != 0)
    per_range_ns, per_finite_ns = big_check["range"] * 1e6 / selected, big_check["finite"] * 1e6 / pixels
    require(per_range_ns > per_finite_ns, "a selected element no longer costs the range check more than check finite spends on one element")

    question_rows = ["| Question | Predictions | Within 25% | Under 1 us | Session | Not explained |",
                     "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for q, name in QUESTIONS.items():
        t = tally[q]
        question_rows.append(f"| {name} | {sum(t.values())} | {t['hit']} | {t['under 1 us']} | {t['session']} | {t['not explained']} |")
    total_hits = sum(t["hit"] for t in tally.values())

    blocks = ", ".join(protocol["blocks"])
    return f"""# The split probe session

This page answers the three questions of the [split probe protocol](cuda-split-protocol.json): what the copy back step of one complete CUDA call is made of, what the reuse context `CudaHistogramContext` saves, and which part of check input takes the time for masked reduce. Each answer comes from one session on {started:%B} {started.day}, {started.year}, set beside {len(entries)} predictions that were committed before its first sample. It follows the [fixed cost section](cuda-gen4-results.md#what-the-fixed-cost-is-made-of) of the generation 4 page, and its predictions start from that section's probe session.

At 32 by 32 the copy back step is mostly the wait for the kernels, {min(copy_back[c]['wait'] for c in small) * 1000:.1f} to {max(copy_back[c]['wait'] for c in small) * 1000:.1f} us of it, while the copy that follows takes {min(copy_back[c]['copy'] for c in small) * 1000:.1f} to {max(copy_back[c]['copy'] for c in small) * 1000:.1f} us. Through the reuse context the histogram calls at 32 by 32 take {min(context[c]['context'] for c in context if c[3] == 32) * 1000:.1f} to {max(context[c]['context'] for c in context if c[3] == 32) * 1000:.1f} us, against {min(context[c]['probe'] for c in context if c[3] == 32) * 1000:.1f} to {max(context[c]['probe'] for c in context if c[3] == 32) * 1000:.1f} us for the same calls without the context in the probe build, and beyond the steps a context call does not take, most of what it saves is in the copy to the host. The range check takes {min(share_values):.1%} to {max(share_values):.1%} of check input for masked reduce at every size. Of the {len(entries)} predictions, {misses} missed, {zero_misses} of them because the measured median is zero, and {context_misses} of the misses are in the context build, whose forecast expected it to save the steps it does not take and nothing more.

<picture>
  <source media="(max-width: 680px)" srcset="{FIGURE}-narrow.png">
  <img src="{FIGURE}.png" alt="Two bar charts at 32 by 32 on one scale in microseconds. The first splits the copy back step of each of the six conditions into the wait for the kernels, a filled bar, and the copy to the host that follows, an open bar. The second sets each histogram condition's probe build call, an open bar, beside its forecast, a dashed bar, and its call through the reuse context, a filled bar. The tables below hold every value." width="900">
</picture>

## How the session ran

The protocol and the forecast were committed together at `{receipt['protocol_commit']}`, {lead_hours:.0f} hours before the session started at {started:%H:%M:%S} UTC from source `{receipt['source']}`. Sixteen blocks ran in the order {blocks}. Each block is one process that runs the {protocol['run_rows']} rows of the September protocol, so each build has 20 warm samples of every condition and size, and iteration 0 is left out as on every earlier page. The four builds are the complete call with no probe point, the probe build of the [fixed cost probe](cuda-probe-protocol.json), a wait build that calls `cudaEventSynchronize` on the event after the last kernel and reads the clock before the copy to the host, and a context build that sends every CUDA histogram call through one `CudaHistogramContext` for each backend, side and distribution. The wait and context builds also read the clock after the finite check of masked reduce. All sixteen blocks exited 0 and the session passed.

The [execution receipt](evidence/cuda-split-execution.json) names the four binaries by SHA-256, {receipt['compilers']['cxx']} and the CUDA compiler {receipt['compilers']['cuda']}, the driver {receipt['driver_version']}, and hardware accelerated GPU scheduling as the registry holds it, value {scheduling['registry_value']}, which reads {scheduling['reading']}. The runner read that value once, before the first block, so every sample of the session ran after a reading of {scheduling['reading']}, and it never wrote the value. nvidia-smi read the link every {protocol['pcie_link']['interval_milliseconds']} ms, and all {len(readings)} readings gave generation 4 with 16 lanes. The session ran on a working desktop with no game, at {busy_low} to {busy_high} percent GPU utilization and {memory_low} to {memory_high} MiB in use, from the {reading_count} readings nvidia-smi took beside the session and before and after each block. By their own calibration the probe blocks read the clock in {min(reads):.1f} to {max(reads):.1f} ns, in steps of {CLOCK_STEP_NS} ns, and spent {min(points):.1f} to {max(points):.1f} ns on a probe point. The [calls](evidence/cuda-split-calls.csv) and the [steps](evidence/cuda-split-steps.csv) are kept as the session wrote them.

## How the predictions are scored

[`tools/forecast_cuda_split.py`](../tools/forecast_cuda_split.py) wrote the [forecast](evidence/cuda-split-forecast.json) from the published probe session alone. Each prediction is the median of 20 warm samples of one step, one sum of steps or the complete call, for one build, condition and size. The error is the prediction over the measured median, less one, and a prediction misses when the error lies beyond 25 percent either way or the measured median is zero. Every prediction, its measurement, its error and the reason for each miss are in the [check table](evidence/cuda-split-forecast-check.csv).

The reasons were written after the session and before this page. Each names what carries a miss and none names a cause. Under 1 us means the prediction and the measurement both lie under 1 us, fewer than ten steps of the clock. Session means that the forecast's own rule, fed with the medians of this session's probe build in place of the published ones, lands within 25 percent of the measurement, so the change between the two sessions carries the miss. Not explained is everything else. A miss takes the first of these that fits, in this order.

{chr(10).join(question_rows)}

{total_hits} predictions fell within 25 percent. Of the {misses} misses, {reasons['under 1 us']} are under 1 us, {reasons['session']} are carried by the session and {reasons['not explained']} are not explained.

## The copy back step

In the plain call the copy to the host goes to pageable memory and returns only once the copy is done, so its step also holds the wait for the kernels and for the copy to the device before them. The wait build splits that step in two. At 32 by 32 the wait holds {min(wait_share):.0%} to {max(wait_share):.0%} of the two, between {min(copy_back[c]['wait'] for c in small) * 1000:.1f} and {max(copy_back[c]['wait'] for c in small) * 1000:.1f} us, and the copy that follows takes {min(copy_back[c]['copy'] for c in small) * 1000:.1f} to {max(copy_back[c]['copy'] for c in small) * 1000:.1f} us. The copy outweighs the wait only for the stencil at 1024 by 1024, which brings 8 MiB back to the host. Every value is in microseconds, the median of 20 warm samples.

{chr(10).join(copy_rows)}

The sum of the two steps lands within 25 percent of its prediction, the published copy to the host step, in {sum(not e['miss'] for e in sums)} of {len(sums)} conditions and sizes, and the wait alone within 25 percent of its own prediction in {sum(not e['miss'] for e in waits)} of {len(waits)}. The copy alone misses in {len(copy_misses)} of {len(copies)}, each time with the prediction over the measurement. The forecast took the copy from the probe session's download interval on the device clock, which runs from the event after the last kernel to the event after the copy. In this session the host step of the copy after the wait is shorter than the probe build's download interval in {len(under_probe)} of {len(cells)} conditions and sizes, and shorter than the wait build's own interval in all {len(copy_back)}, so the device interval the forecast used and the host step it predicted do not time the same span. The protocol notes that the wait build's interval also holds the host's wake from the wait. The page names no cause for the rest of the gap.

## The reuse context

The protocol counts the allocation share as avoided as measured when the context build's median call lies below the probe build's by at least 75 percent of the probe build's medians of `cudaMalloc` and `cudaFree` together. It is avoided in {sum(avoided)} of {len(avoided)} histogram conditions and sizes. Every value is in microseconds, and the probe build call is this session's.

{chr(10).join(context_rows)}

The forecast predicted the context call as the published probe call less the published medians of the steps a context call does not take: the stream, the events, the device buffers and the drain in cleanup. Every context call missed, with the prediction more than 25 percent over the measurement. In all {len(context)} conditions and sizes the context call saves more than this session's probe build spends in those steps, by {min(beyond.values()) * 1000:.1f} to {max(beyond.values()) * 1000:.1f} us, and the drop in the copy to the host step accounts for {min(copy_part.values()):.0%} to {max(copy_part.values()):.0%} of that excess. The context call's copy to the host step is shorter than the probe build's in all {len(context)}. It lands within 25 percent of the wait build's copy alone in {len(near_copy)} of the {len(smaller)} conditions and sizes at 32 and 256 and in {sum(c in near for c in largest) or 'none'} of the {len(largest)} at 1024. The {len(far_copy)} at 32 and 256 that do not are all histograms of one bin, {far_text}. At 1024 the context's copy step takes {min(context[c]['context_copy'] for c in largest) * 1000:.1f} to {max(context[c]['context_copy'] for c in largest) * 1000:.1f} us against {min(context[c]['wait_copy'] for c in largest) * 1000:.1f} to {max(context[c]['wait_copy'] for c in largest) * 1000:.1f} us for the copy alone. Why the context's copy step is shorter than the probe build's, and why it matches the copy alone in some conditions and sizes and not in others, is not explained. There is no profiler trace, and the page claims nothing about what the driver does inside any call.

Each step the context call shares with the plain call was predicted as the published median of that step. The table gives each step's range over the {len(context)} conditions and sizes, and the check table gives each one.

{chr(10).join(step_rows)}

Check owner, the context's check of the calling thread and device, has no published counterpart and no prediction. Its median is {owner_values[0] * 1000:.2f} to {owner_values[-1] * 1000:.2f} us.

## Check input of masked reduce

The wait and context builds read the clock after the finite check, so check input splits into check finite, which also holds the comparison of the two shapes, and the range check. The range check has the larger median at every size in both builds. At 1024 by 1024 in the wait build it takes {big_check['range'] * 1000:.0f} us against {big_check['finite'] * 1000:.0f} us for check finite, {shares[('wait', 1024)][1]:.1%} of the two medians together, and {shares[('context', 1024)][1]:.1%} in the context build. All {len(check_entries)} check input predictions fell within 25 percent. Every value is in microseconds.

{chr(10).join(check_rows)}

### What the range check is

The range check step is the call to `detail::reduction_range` in [`{range_check['header']}`](../{range_check['header']}) and part of one probe point's own cost, at most {max(points):.1f} ns by the calibration given above. In `cuda_masked_reduce` in [`{range_check['source']}`](../{range_check['source']}) the wait and context builds read the clock right after `finite` and again right after that call. The function walks the values in order. For each element the mask selects, it adds the absolute value to a running upper bound with a TwoSum step, rounds the bound up with `std::nextafter` when the rounding residual is positive, and throws if the sum or the bound is no longer finite. Each addition needs the bound the one before it left. The benchmark's mask selects every element whose index is not a multiple of three, which at 1024 by 1024 is {selected:,} of {pixels:,} elements. In the wait build that comes to about {per_range_ns:.1f} ns for each selected element in the range check and {per_finite_ns:.1f} ns for each element in check finite. These are medians divided by counts and not timings of single elements. That the chain of dependent additions takes the time is a reading of the code. The samples do not split the step any further, and no code changed for this page.{renamed_note}{finite_note}

## Limits

This is one session on one RTX 4090 in one Windows desktop, under the Windows display driver model with the desktop on the card, clocks not locked, and hardware accelerated GPU scheduling {scheduling['reading']}, at the desktop load given above. Each build has 20 warm samples of each condition and size. There is no profiler trace and no hardware counter reading, because the counter permission is not granted on this computer and the project does not change that setting. The host clock moves in steps of {CLOCK_STEP_NS} ns, so a step shorter than that can read as zero. The wait build makes one more CUDA call than the others, so its complete call answers nothing here. The reasons for the misses were written after the session, and they say what carries a miss, never why. The published probe session, its page and the forecast file stay as they are.

## Reproduce

`python tools/report_cuda_split.py --check` checks the samples, the protocol and the forecast against the receipt, recomputes every number on this page and in the check table, and fails if either differs. `--write` regenerates both, and with no argument it prints the answers. `python tools/validate_evidence.py` runs the same check as part of the evidence checks. None of them runs a workload.
"""


def check_owner_medians(data):
    """The medians of check owner over the context build's histogram calls, in milliseconds."""
    builds = {str(i): b for i, b in enumerate(data["protocol"]["blocks"])}
    found = defaultdict(list)
    for row in data["steps"]:
        if builds[row["block"]] == "context" and row["step"] == "check owner" and int(row["iteration"]) > 0:
            found[cell_key(row)].append(int(row["ns"]) / 1e6)
    require(len(found) == 12 and all(len(v) == 20 for v in found.values()), "expected 20 warm check owner steps per cell")
    return [statistics.median(v) for v in found.values()]


def readme_sentences(numbers):
    """The two README sentences that cite the split page, each number from the same values as the page."""
    copy_back, context, entries = numbers["copy_back"], numbers["context"], numbers["entries"]
    small = [cell for cell in numbers["cells"] if cell[3] == 32]
    contexts = [cell for cell in context if cell[3] == 32]
    shares = [v["range"] / (v["range"] + v["finite"]) for v in numbers["check"].values()]
    require(all(v["range"] > v["finite"] for v in numbers["check"].values()),
            "the range check no longer has the larger median at every size in both builds")
    require(all(context[c]["context"] < context[c]["probe"] for c in contexts),
            "a context call at 32 by 32 is no longer shorter than the same call without the context")

    def us(values):
        return f"{min(values) * 1000:.1f} to {max(values) * 1000:.1f} us"

    within = sum(1 for e in entries if e["miss"] is False)
    return (f"A [later session that split the copy back to the host](docs/cuda-split-results.md) found that the step held {us([copy_back[c]['wait'] for c in small])} "
            f"of waiting for the kernels and {us([copy_back[c]['copy'] for c in small])} of copying at 32 by 32, where the histogram "
            f"calls took {us([context[c]['context'] for c in contexts])} through the reuse context "
            f"`CudaHistogramContext` against {us([context[c]['probe'] for c in contexts])} without it in the probe build.",
            f"The host range check of masked reduce took {min(shares):.1%} to {max(shares):.1%} of its input checks at every "
            f"size, before a [first pass](docs/range-check-results.md), measured on a working desktop with "
            f"its load stated, made it faster on the benchmark's input and slower on an input the pass cannot clear, and "
            f"{within} of the session's {len(entries)} predictions fell within 25%.")


def outputs(root=ROOT):
    data = load(root)
    numbers = analyse(data)
    return report(data, numbers), check_table(numbers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if not (args.write or args.check):
        data = load()
        print(answers(analyse(data)))
        return 0
    page, table = outputs()
    for name, expected in ((PAGE, page), (TABLE, table)):
        path = ROOT / name
        if args.write:
            path.write_text(expected, encoding="utf-8", newline="\n")
        else:
            require(path.exists() and path.read_text(encoding="utf-8") == expected, f"stale generated output: {name}")
    print("192 split predictions beside their measurements: inputs, page and check table passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
