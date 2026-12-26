"""Write docs/complete-call-results.md and its check table from the retained complete call session.

Every rule that decides an answer is in tools/report_complete_call.py, which was committed with
docs/complete-call-protocol.json before the first sample. That file stays as the session's receipt
records it, so the page and its tables are made here and decide nothing.

Run with --write to write both files and with --check to compare them with the session. With no
argument the script prints the answers of tools/report_complete_call.py. Nothing here runs a workload.
"""
import argparse
from collections import Counter
import datetime
from fractions import Fraction
import hashlib
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import report_complete_call as report  # noqa: E402

forecasts, runner, require = report.forecasts, report.runner, report.require
PAGE = "docs/complete-call-results.md"
TABLE = "docs/evidence/complete-call-forecast-check.csv"
TABLE_HEADER = ["build", "workload", "side", "distribution", "backend", "from", "predicted_ms", "measured_ms", "error", "miss",
                "reason", "session_rule_ms"]
WORKLOADS = {"masked_reduce": "masked reduction", "stencil3x3": "stencil", "tile_histogram": "histogram"}
PATHS = {"cpu_optimized_2": "CPU", "cuda_baseline": "CUDA", "cuda_shared": "CUDA, shared bins"}
# The files that were fixed before the first sample, written out here so that no file in the list can shorten it.
HELD = {"protocol_blob": "docs/complete-call-protocol.json", "forecast_blob": "docs/evidence/complete-call-forecast.json",
        "runner_blob": "tools/run_complete_call.py", "analysis_blob": "tools/report_complete_call.py",
        "forecast_script_blob": "tools/forecast_complete_call.py"}
# The complete stencil calls at 1024 by 1024 in docs/results-2026-09-29.md, CPU and then CUDA, in ms as that page prints them.
SEPTEMBER_STENCIL = ("4.6808", "5.2319")
INPUTS = {"uniform": "uniform", "single_bin": "one bin"}


def git_blob(data):
    """The id git gives a file with these bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def rules_problem(receipt, root=ROOT):
    """Why the rules in this tree are not the ones the session was started with, or None when they are."""
    if receipt["held"].keys() != HELD.keys():
        return "the receipt does not record the five files that were fixed before the session"
    for key, path in HELD.items():
        if git_blob(report.common.lf_bytes(root / path)) != receipt["held"][key]:
            return f"{path} is no longer the file the session's receipt records"
    return None


def output_problem(data):
    """The first program whose retained rows are not what it printed, or None. The receipt holds a hash of each output.

    Each program ran on Windows, so its lines end with CR LF. The check program of the build before the changes also
    prints how many values the mask selects, which the retained rows leave out and its own plan gives."""
    selected = {(condition, str(side), str(iteration)): str(count) for condition, side, iteration, count in runner.run_range_check.plan(
        runner.run_range_check.protocol_document())}
    rows = {key: {} for key in ("calls", "checks")}
    for key, blocks in rows.items():
        for row in data[key]:
            blocks.setdefault(int(row["block"]), []).append(row)
    for block in data["receipt"]["blocks"]:
        index, build = block["block"], block["build"]
        calls = [[row[column] for column in runner.run_cuda_gen4.HEADER] for row in rows["calls"][index]]
        checks = []
        for row in rows["checks"][index]:
            head = [row[column] for column in ("condition", "side", "iteration")]
            checks.append([*head, *([selected[tuple(head)]] if build == "before" else []), row["finite_ns"], row["range_ns"]])
        columns = ["condition", "side", "iteration", *(["selected"] if build == "before" else []), "finite_ns", "range_ns"]
        for part, header, lines in (("call", runner.run_cuda_gen4.HEADER, calls), ("check", columns, checks)):
            text = "".join(",".join(line) + "\r\n" for line in [header, *lines])
            if report.common.sha256(text.encode("utf-8")) != block[part]["stdout_sha256"]:
                return f"the {part} rows of block {index} are not what its program printed"
    return None


def us(value_ms, places=2):
    """Microseconds. The places have to hold the value exactly, so no cell depends on how a tie is rounded."""
    exact = Fraction(value_ms) * 1000
    require(exact * 10 ** places == int(exact * 10 ** places), f"{float(exact)} us does not fit {places} decimals")
    return f"{float(exact):,.{places}f}"


def half(value):
    """The middle half of one set. Quartiles of 80 samples fall on quarters of a clock step, which need three decimals."""
    return f"{us(value['lower'], 3)} to {us(value['upper'], 3)}"


def signed(value, places=1):
    return f"{float(value):+.{places}%}"


def percent(value, places=1):
    return f"{float(value):.{places}%}"


def label(condition):
    """The workload with its input, where it has more than one, and the path as two cells."""
    workload, _, distribution, backend = condition
    if workload != "tile_histogram":
        return WORKLOADS[workload], PATHS[backend]
    return f"{WORKLOADS[workload]}, {INPUTS[distribution]}", "CUDA, global bins" if backend == "cuda_baseline" else PATHS[backend]


def key_of(entry):
    return tuple(entry[key] for key in ("workload", "side", "distribution", "backend"))


def by_workload(items, condition=lambda item: item):
    """The items in the order of the workloads, then of the inputs, the paths and the sizes."""
    names = [tuple(order) for order in (WORKLOADS, INPUTS, PATHS)]

    def place(item):
        workload, side, distribution, backend = condition(item)
        return names[0].index(workload), names[1].index(distribution), names[2].index(backend), side
    return sorted(items, key=place)


def calls_table(numbers, checked):
    """Before and after beside each other, for the calls that make a host check or for the control."""
    last = "| Control | Verdict |" if checked else "| Verdict |"
    rows = [f"| Workload | Path | Size | Before, us | Middle half | After, us | Middle half | Move {last}",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: " + ("| ---: | --- |" if checked else "| --- |")]
    for c in by_workload([c for c in numbers["conditions"] if ("verdict" in c) == checked], key_of):
        before, after = c["before"], c["after"]
        end = f"{percent(c['control_move'])} | {c['verdict']}" if checked else c["direction"]
        rows.append(f"| {' | '.join(label(key_of(c)))} | {c['side']} | {us(before['median'])} | {half(before)} | "
                    f"{us(after['median'])} | {half(after)} | "
                    f"{signed(after['median'] / before['median'] - 1)} | {end} |")
    return "\n".join(rows)


def shares_table(numbers):
    rows = ["| Workload | Path | Size | Checks before, us | Share before | Checks after, us | Share after |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    conditions = [(w, side, "uniform", b) for build, w, side, b in numbers["shares"] if build == "before"]
    for condition in by_workload(conditions):
        workload, side, _, backend = condition
        cells = []
        for build in forecasts.BUILDS:
            share = numbers["shares"][(build, workload, side, backend)]
            cells += [us(numbers["checks"][(build, workload, side)]["median"]), "cannot be given" if share >= 1 else percent(share) if share >= Fraction(1, 2000) else "under 0.1%"]
        rows.append(f"| {' | '.join(label(condition))} | {side} | {' | '.join(cells)} |")
    return "\n".join(rows)


def orders_table(numbers):
    rows = ["| Workload | CUDA path | Size | Ahead before | Ahead after | Order | Expected before | Expected after |",
            "| --- | --- | ---: | --- | --- | --- | --- | --- |"]
    for o in by_workload(numbers["orders"], lambda o: o["condition"]):
        expected = [f"{o['expected'][build]}, {o['forecast'][build]}" for build in forecasts.BUILDS]
        rows.append(f"| {' | '.join(label(o['condition']))} | {o['condition'][1]} | {o['before']} | {o['after']} | {o['verdict']} | "
                    f"{' | '.join(expected)} |")
    return "\n".join(rows)


def predictions_table(numbers):
    found = {(e["build"], e["condition"]): e for e in numbers["entries"]}
    rows = ["| Workload | Path | Size | Predicted before, us | Measured, us | Error | Predicted after, us | Measured, us | Error |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for condition in by_workload(runner.run_cuda_gen4.conditions()):
        cells = []
        for build in forecasts.BUILDS:
            e = found[(build, condition)]
            cells += [us(e["predicted"]), us(e["measured"]), signed(e["error"]) + (f", {e['reason']}" if e["miss"] else "")]
        rows.append(f"| {' | '.join(label(condition))} | {condition[1]} | {' | '.join(cells)} |")
    return "\n".join(rows)


def check_table(numbers):
    lines = [",".join(TABLE_HEADER)]
    for e in numbers["entries"]:
        lines.append(",".join([e["build"], *map(str, e["condition"]), e["from"], f"{float(e['predicted']):.9f}",
                               f"{float(e['measured']):.9f}", f"{float(e['error']):+.4f}", "yes" if e["miss"] else "no", e["reason"],
                               f"{float(e['session_rule']):.9f}"]))
    return "\n".join(lines) + "\n"


def spread(values, end=" percent"):
    low, high = min(values), max(values)
    return f"{low}{end}" if low == high else f"{low} to {high}{end}"


def session_facts(data):
    """What the page says about how the session ran, read from the receipt and required where the page states it flatly."""
    receipt, protocol = data["receipt"], data["protocol"]
    loads = receipt["loads"]
    require([next(iter(item.items())) for item in loads] == [("before_block", 0)] + [("after_block", i) for i in range(len(receipt["blocks"]))]
            and all(type(item[key]) is int for item in loads for key in ("load_percent", "gpu_percent")), "a load reading is missing")
    limits = protocol["limits"]
    last = receipt["quiet_readings"][-limits["quiet_readings"]:]
    require(len(last) == limits["quiet_readings"] and all(
        type(item[key]) is int and item[key] < limits[limit] for item in last
        for key, limit in (("load_percent", "quiet_percent"), ("gpu_percent", "quiet_gpu_percent"))),
        "the session did not wait for the quiet readings the protocol asks for")
    started, finished = (datetime.datetime.fromisoformat(receipt[key]).astimezone(datetime.timezone.utc)
                         for key in ("started_utc", "finished_utc"))
    require(started.date() == finished.date(), "the session crossed midnight UTC")
    require(started > datetime.datetime.fromisoformat(receipt["protocol_committed_utc"])
            and started > datetime.datetime.fromisoformat(receipt["forecast_committed_utc"]),
            "the protocol or the forecast is not older than the session")
    require(receipt["protocol_commit"] == receipt["forecast_commit"], "the protocol and the forecast are no longer from one commit")
    require(all(type(b["contract_tests_passed"]) is int and b["contract_tests_passed"] > 0 for b in receipt["builds"].values()),
            "a build has no passed contract tests")
    link = protocol["pcie_link"]
    # A reading on a slower link is allowed beside the ones that qualify a block, so only those are counted.
    during = Counter(r["block"] for r in report.link_readings(data["link"]) if r["block"] is not None
                     and (r["gen_current"], r["width_current"]) == (link["generation"], link["width"]))
    return {"started": started, "finished": finished, "processor": [item["load_percent"] for item in loads],
            "gpu": [item["gpu_percent"] for item in loads], "clock_step": report.clock_step_ms(receipt) * 10 ** 6,
            "during": during}


def outputs(root=ROOT):
    data = report.load(root)
    for problem in (rules_problem(data["receipt"], root), output_problem(data)):
        require(problem is None, problem)
    numbers = report.analyse(data["protocol"], data["forecast"], data["calls"], data["checks"], report.clock_step_ms(data["receipt"]))
    return page(data, numbers), check_table(numbers)


def points(value, places=1):
    """A share or a move in words, without its sign."""
    return f"{abs(float(value)) * 100:.{places}f}"


def listed(readings, key):
    values = [str(reading[key]) for reading in readings]
    return f"{', '.join(values[:-1])} and {values[-1]}"


def move_of(condition):
    return condition["after"]["median"] / condition["before"]["median"] - 1


def held_sentence(numbers):
    """How many predictions held, with the ones about the changes apart from the ones that repeat a published median."""
    about, repeats = ([e for e in numbers["entries"] if (e["from"] == name)] for name in (forecasts.FASTER_CHECKS, forecasts.REPEATED))
    require(len(about) + len(repeats) == len(numbers["entries"]), "a prediction follows neither rule of the forecast")
    held = [sum(not e["miss"] for e in entries) for entries in (about, repeats)]
    return (f"{len(about)} of the {len(numbers['entries'])} predictions are about calls the changes reach, and {held[0]} of those fell "
            f"within 25 percent. The other {len(repeats)} expect a published median to repeat, and {held[1]} of them did within 25 percent.")


def lead(numbers, day, load):
    calls = {key_of(c): c for c in numbers["conditions"]}
    cpu, cuda, stencil_cpu, stencil_cuda = (calls[(w, 1024, "uniform", b)] for w in ("masked_reduce", "stencil3x3")
                                            for b in (forecasts.CPU, "cuda_baseline"))
    require(all(c["verdict"] == "faster" for c in (cpu, cuda, stencil_cpu, stencil_cuda)),
            "a call at 1024 by 1024 is no longer faster by the rule")
    require({o["verdict"] for o in numbers["orders"]} == {"held"}, "the CPU against CUDA order did not hold everywhere")
    ahead = {o["condition"][:2]: o["after"] for o in numbers["orders"] if o["condition"][0] != "tile_histogram"}
    require([key for key, side in ahead.items() if side == "CUDA"] == [("stencil3x3", 1024)]
            and all(o["after"] == "CPU" for o in numbers["orders"] if o["condition"][0] == "tile_histogram"),
            "CUDA is no longer ahead for the stencil at 1024 by 1024 alone")
    ratio = {build: cuda[build]["median"] / cpu[build]["median"] for build in forecasts.BUILDS}
    require(ratio["after"] > ratio["before"] > 1, "the CPU is no longer further ahead after the changes")
    small = [calls[(w, 32, "uniform", b)] for w in ("masked_reduce", "stencil3x3") for b in (forecasts.CPU, "cuda_baseline")]
    require([c["verdict"] for c in small] == ["faster", *["cannot tell"] * 3], "the calls at 32 by 32 no longer read as the page tells")
    rises = [move_of(c) for c in small[1:]]
    require(all(0 < rise < c["control_move"] for rise, c in zip(rises, small[1:])), "a median at 32 by 32 did not rise by less than the control")
    saved = [c["before"]["median"] - c["after"]["median"] for c in (cpu, cuda)]
    return f"""# Complete calls before and after the faster host checks

A complete masked reduction at 1024 by 1024 fell from {us(cpu['before']['median'])} to {us(cpu['after']['median'])} us on the CPU and from {us(cuda['before']['median'])} to {us(cuda['after']['median'])} us on CUDA after its two host checks were made faster. The cuts are {points(move_of(cpu))} and {points(move_of(cuda))} percent of the median call. The stencil makes one of the two checks, and its calls at that size fell by {points(move_of(stencil_cpu))} percent on the CPU and {points(move_of(stencil_cuda))} percent on CUDA. At 32 by 32 only the masked reduction on the CPU came out faster. The other three medians there rose by {points(min(rises))} to {points(max(rises))} percent. On each side, CPU or CUDA, at least one histogram call moved by more, and the histogram makes no check.

Which side is faster did not change at any size. CUDA is ahead for the stencil at 1024 by 1024, and the CPU is ahead everywhere else. For masked reduction at 1024 by 1024 the CPU is further ahead than before. Both calls lost about the same time, {us(saved[0])} and {us(saved[1])} us, so the CUDA call went from {float(ratio['before']):.2f} to {float(ratio['after']):.2f} times the CPU call.

One session on {day} timed a build from before both changes beside a build of `main` with them. Its protocol and its forecast were committed before the first sample. {held_sentence(numbers)} The computer was a working desktop, with {load}."""


def results(numbers, clock_step):
    """The four answers with their tables. Each sentence about a result is computed, or required to hold."""
    checked = {key_of(c): c for c in numbers["conditions"] if "verdict" in c}
    control = [c for c in numbers["conditions"] if "verdict" not in c]
    verdicts = Counter(c["verdict"] for c in checked.values())
    met = [key for key, c in checked.items() if c["verdict"] == "not apart"]
    open_calls = {key: c for key, c in checked.items() if c["verdict"] == "cannot tell"}
    require(verdicts["slower"] == 0 and met == [("stencil3x3", 256, "uniform", "cuda_baseline")],
            "the calls the rule leaves out are no longer the ones the page tells")
    require(move_of(checked[met[0]]) < 0, "the median of the stencil on CUDA at 256 by 256 is no longer lower")
    require(set(open_calls) == {("masked_reduce", 32, "uniform", "cuda_baseline"), ("stencil3x3", 32, "uniform", forecasts.CPU),
                                ("stencil3x3", 32, "uniform", "cuda_baseline")}
            and all(0 < move_of(c) < c["control_move"] for c in open_calls.values()), "the calls the session cannot tell are no longer the ones the page tells")
    require(all(c["direction"] == "not apart" for c in control), "a histogram call came out apart from itself")
    largest = [c for c in control if c["move"] == max(c["move"] for c in control)]
    step = {(c["side"], c["backend"], c["before"]["median"] * 10 ** 6, c["after"]["median"] * 10 ** 6) for c in largest}
    require(len(largest) == 2 and step == {(32, forecasts.CPU, 600, 600 + clock_step)},
            "the largest moves of the control are no longer two of one clock step at 32 by 32")
    others = [c["move"] for c in control if c not in largest]
    rose = sum(move_of(c) > 0 for c in control)
    drift = statistics.median(move_of(c) for c in control)
    require(drift > 0 and rose > len(control) - rose and all(c["move"] > 0 for c in control), "the control no longer drifted upward")
    share = {(build, w, b): numbers["shares"][(build, w, 1024, b)] for build in forecasts.BUILDS for w in ("masked_reduce", "stencil3x3")
             for b in (forecasts.CPU, "cuda_baseline")}
    require(all(value < 1 for value in numbers["shares"].values()), "a share came out at 100 percent or more")
    require(numbers["checks"][("after", "stencil3x3", 32)]["median"] * 10 ** 6 == clock_step, "the new check at 32 by 32 is no longer one clock step")
    small = max(numbers["shares"][("before", w, 32, "cuda_baseline")] for w in ("masked_reduce", "stencil3x3"))
    require(all(set(o["forecast"].values()) == {"right"} for o in numbers["orders"]), "the forecast was not right about every order")
    require(all(share[("after", *key)] < share[("before", *key)] for build, *key in share if build == "before"), "a share did not fall")
    require(share[("after", "masked_reduce", forecasts.CPU)] > Fraction(1, 2), "the checks are no longer more than half of the CPU call")
    lost = {}
    for w in ("masked_reduce", "stencil3x3"):
        pairs = [(checked[(w, 1024, "uniform", b)]["before"], checked[(w, 1024, "uniform", b)]["after"]) for b in (forecasts.CPU, "cuda_baseline")]
        pairs.append(tuple(numbers["checks"][(build, w, 1024)] for build in forecasts.BUILDS))
        lost[w] = [before["median"] - after["median"] for before, after in pairs]
        require(all(abs(value / lost[w][2] - 1) < Fraction(1, 20) for value in lost[w][:2]),
                "a call no longer lost about the time its checks lost")
    rises = [move_of(c) for c in open_calls.values()]
    return f"""## Before and after

Every value is a median in microseconds with the middle half of its samples, from the lower to the upper quartile. A size of 32 means 32 by 32 values. A call is faster after the changes when its median is lower and its middle half lies wholly below the one before them. The control is the largest move among the histogram calls of the same size on the same side, CPU or CUDA. Where the control moved as much as the call or more, the session cannot tell.

{verdicts['faster']} of the {len(checked)} calls that make a check came out faster, and none came out slower. The stencil on CUDA at 256 by 256 has a median {points(move_of(checked[met[0]]))} percent lower, but its middle halves meet, so the rule does not count it as faster. The other {len(open_calls)} are at 32 by 32. Their medians rose by {points(min(rises))} to {points(max(rises))} percent and the control moved by more, so the session cannot tell.

{calls_table(numbers, True)}

### The control

None of the {len(control)} histogram calls came out faster or slower by the same rule. {rose} of their medians rose and {len(control) - rose} fell, and the median of the {len(control)} moves is a rise of {points(drift)} percent. The session does not explain it. The two largest moves are {points(largest[0]['move'])} percent, on the CPU at 32 by 32, where the median went from {us(largest[0]['before']['median'])} to {us(largest[0]['after']['median'])} us. That is one step of the clock. The others moved by {points(min(others))} to {points(max(others))} percent.

{calls_table(numbers, False)}

## The share of the checks

The share is the median time of the checks a workload makes over its median complete call in the same build. The checks were timed alone beside the calls, and a check timed alone can take longer than inside a call, so each share is an estimate.

At 1024 by 1024 the checks of masked reduction were {points(share[('before', 'masked_reduce', forecasts.CPU)])} percent of the CPU call and {points(share[('before', 'masked_reduce', 'cuda_baseline')])} percent of the CUDA call. They are {points(share[('after', 'masked_reduce', forecasts.CPU)])} and {points(share[('after', 'masked_reduce', 'cuda_baseline')])} percent now, so by this estimate the checks are still more than half of the CPU call. For the stencil the share fell from {points(share[('before', 'stencil3x3', forecasts.CPU)])} to {points(share[('after', 'stencil3x3', forecasts.CPU)])} percent on the CPU and from {points(share[('before', 'stencil3x3', 'cuda_baseline')])} to {points(share[('after', 'stencil3x3', 'cuda_baseline')])} percent on CUDA. At 32 by 32 the old checks were about {points(small)} percent of a CUDA call or less. The new check of the stencil is one step of the clock there, so its share at that size is rough.

What the calls lost at 1024 by 1024 is close to what the checks lost alone. The checks of masked reduction took {us(lost['masked_reduce'][2])} us less, against {us(lost['masked_reduce'][0])} us for the CPU call and {us(lost['masked_reduce'][1])} us for the CUDA call. The check of the stencil took {us(lost['stencil3x3'][2])} us less, against {us(lost['stencil3x3'][0])} and {us(lost['stencil3x3'][1])} us.

{shares_table(numbers)}

## CPU against CUDA

On one input, the CPU or CUDA is ahead in a build when the middle halves of the two calls lie apart. The two are level otherwise. One side was ahead in both builds in all {len(numbers['orders'])} comparisons, and it was the same side each time. The last two columns give the side the forecast expected ahead, and it was right about every one. The forecast takes the same time off both calls, so it could not have predicted a change.

The [report of September 29, 2026](results-2026-09-29.md) has the CPU ahead for the stencil at 1024 by 1024, at {SEPTEMBER_STENCIL[0]} against {SEPTEMBER_STENCIL[1]} ms. This session has CUDA ahead there before the changes as well as after them, so the checks did not turn that order. Nothing here explains the difference between the two sessions.

{orders_table(numbers)}"""


def predictions(numbers, forecast):
    missed = {(e["build"], *e["condition"]): e for e in numbers["entries"] if e["miss"]}
    histogram = [(build, "tile_histogram", side, distribution, forecasts.CPU) for build in forecasts.BUILDS
                 for side, distribution in ((256, "single_bin"), (1024, "uniform"))]
    reduce_key, stencil_key = (("after", w, side, "uniform", forecasts.CPU) for w, side in (("masked_reduce", 1024), ("stencil3x3", 32)))
    require(set(missed) == {*histogram, reduce_key, stencil_key} and {e["reason"] for e in missed.values()} == {"session"},
            "the misses are no longer the six the page tells")
    reduced, stencil = missed[reduce_key], missed[stencil_key]
    automatic = [key for key in missed if key[0] == "before" or key[1] == "tile_histogram"]
    left = reduced["session_rule"] - reduced["measured"]
    require(left > 0, "the masked reduction no longer took less than the rule gives")
    one_bin, uniform = ([missed[key]["error"] for key in histogram if key[2] == side] for side in (256, 1024))
    require(min(one_bin) > 0 > max(uniform) and reduced["error"] < 0 < stencil["error"], "a miss no longer has the sign the page tells")
    before = next(c["before"]["median"] for c in numbers["conditions"] if key_of(c) == stencil_key[1:])
    old = numbers["checks"][("before", "masked_reduce", 1024)]["median"]
    basis = next(p["basis_ms"]["published check input"] for p in forecast["predictions"] if "basis_ms" in p
                 and (p["build"], p["workload"], p["side"], p["backend"]) == ("after", "masked_reduce", 1024, forecasts.CPU))
    require(old > basis, "the old checks timed alone no longer take longer than the published step")
    return f"""{held_sentence(numbers)} All {len(missed)} misses are CPU calls, and each of them gets the reason "session". {len(automatic)} of them are of the two kinds above. All {sum(e['condition'][3] != forecasts.CPU for e in numbers['entries'])} predictions of a CUDA call fell within 25 percent.

Masked reduction on the CPU at 1024 by 1024 was predicted at {us(reduced['predicted'])} us after the changes and measured at {us(reduced['measured'])} us, {points(reduced['error'])} percent less. The forecast took {us(basis)} us off for the old checks, the step as it was timed inside a CUDA call. Timed alone in this session they took {us(old)} us, and with this session's own times the rule gives {us(reduced['session_rule'])} us. The call took {us(left)} us less than that, which is not explained.

The stencil on the CPU at 32 by 32 was predicted at {us(stencil['predicted'])} us after the changes and measured at {us(stencil['measured'])} us. Its median before the changes was already {us(before)} us in this session.

The other four misses are histogram calls on the CPU, which make neither check. With every byte in one bin at 256 by 256 they took {points(min(one_bin))} to {points(max(one_bin))} percent longer than in the split session. With uniform bytes at 1024 by 1024 they took {points(max(uniform))} to {points(min(uniform))} percent less. Both builds missed alike, so the changes do not explain those four."""


def limits():
    return """This is one session on one computer with one processor, one card, one compiler and one driver. It ran on a working desktop whose load moved. The clocks of the processor and the card were not locked. There was no profiler trace and there are no hardware counters, so this page gives no cause for the time outside the checks or for a difference from an earlier session.

Three square sizes were timed and nothing between, above or below them. No complete call was timed on an input the checks reject, or on one that sends the range check to its old loop. The SYCL path makes the same two checks and was not timed. The results of [September 29, 2026](results-2026-09-29.md) and the [generation 4 page](cuda-gen4-results.md) come from builds before both changes and keep their numbers."""


def page(data, numbers):
    """The results page. Every sentence that gives a result is computed or required here."""
    receipt, protocol = data["receipt"], data["protocol"]
    facts = session_facts(data)
    before, after = (receipt["builds"][build] for build in forecasts.BUILDS)
    blocks, warm = protocol["blocks"], numbers["conditions"][0]["before"]["count"]
    checks_warm = numbers["checks"][("before", "masked_reduce", 1024)]["count"]
    day = f"{facts['started']:%B} {facts['started'].day}, {facts['started'].year} (UTC)"
    load = f"processor readings of {spread(facts['processor'])} and graphics card readings of {spread(facts['gpu'])}"
    quiet = receipt["quiet_readings"][-protocol["limits"]["quiet_readings"]:]
    during = facts["during"]
    require(facts["processor"][0] <= protocol["limits"]["quiet_percent"], "the first block started on a busy processor")
    busy = [build for build, value in zip(blocks, facts["processor"][1:]) if value > protocol["limits"]["quiet_percent"]]
    return f"""{lead(numbers, day, load)}

## What was timed

A complete call starts with the input in host memory and ends with the result in host memory. Its time is one interval of the host clock, from before the call until its result is released. It covers the checks of the input, the allocations, the work itself and that release. On CUDA that includes the copies, the synchronization and the cleanup. The CPU calls run on up to two threads.

Masked reduction makes two host checks before its work. The check for NaN and infinity rejects an input that has either, and the range check rejects one whose selected absolute sum could leave the binary64 range. The stencil makes the first check alone. The histogram counts bytes and makes neither, so its calls are the control. The change in their medians shows how far a median moves between the two builds when no check is involved.

Pull request [#85](https://github.com/T92T1914/heterogeneous-batch-runtime/pull/85) changed the range check and [#93](https://github.com/T92T1914/heterogeneous-batch-runtime/pull/93) the check for NaN and infinity. The [range check page](range-check-results.md) and the [finite check page](finite-check-results.md) give each change and its time alone. The CPU and CUDA paths call the same two functions, so both paths changed. Between the two timed commits, `src` and `include` differ in the two checks and their callers alone.

## How the session ran

The [protocol](complete-call-protocol.json) and the [forecast](evidence/complete-call-forecast.json) were committed at `{receipt['protocol_commit']}`, and the rules that decide every answer below were committed with them in [`tools/report_complete_call.py`](../tools/report_complete_call.py). The session ran from {facts['started']:%H:%M:%S} to {facts['finished']:%H:%M:%S} UTC. The build before the changes is commit `{before['commit']}`, and the build after them is commit `{after['commit']}`. Both were made by {receipt['compilers']['cxx']} and nvcc {receipt['compilers']['cuda'].split()[-1]} with the same settings, and every contract test of each build passed right before the session. The complete calls of both builds come from one benchmark source. The checks alone come from two programs. The one in the build before the changes has a copy of the old loop for NaN and infinity, and the one in the build after them calls the library's own check.

{len(blocks)} blocks ran, {blocks.count('before')} of each build, in the order before, after, after, before, repeated {len(blocks) // 4} times. Each block is one process that makes every complete call {protocol['iterations']} times and one that times the host checks alone, {protocol['check_iterations']} times for each of two inputs at each size. Before the changes the second input is one that would send the new range check to its old loop. After them it is one the check for NaN and infinity rejects. The rows of the second input are kept and not used here. Iteration 0 of every process is kept and left out of every result. That leaves {warm} warm samples of each call and {checks_warm} of each check in each build.

The processor was an {receipt['processor']}, and the card was an {receipt['gpu'].split(',')[0]} with driver {receipt['driver_version']}. No game was open. The session waited for three readings in a row with the processor and the card under 30 percent. They were {listed(quiet, 'load_percent')} percent for the processor and {listed(quiet, 'gpu_percent')} percent for the card. Before the first block and after each one, the processor read {spread(facts['processor'])} and the card {spread(facts['gpu'])}. {len(busy)} of the {len(facts['processor'])} processor readings were over {protocol['limits']['quiet_percent']} percent, {busy.count('before')} of them after a block of the build before the changes and {busy.count('after')} after a block of the build after them. The PCIe link read generation 4 with 16 lanes during the calls of every block, {spread(list(during.values()), '')} times in each. The clock moved in steps of {float(facts['clock_step']):.0f} ns.

The [calls](evidence/complete-call-calls.csv), the [host checks](evidence/complete-call-checks.csv) and the [link readings](evidence/complete-call-link.csv) are kept as the session wrote them. The [receipt](evidence/complete-call-execution.json) records the SHA-256 of all four programs and of the three files.

{results(numbers, facts['clock_step'])}

## The predictions

The forecast took the complete calls of the [split session](cuda-split-results.md) of December 16, 2026 as the calls before the changes. For the calls after them it subtracted the check input step of that session and added the new checks as the [finite check session](finite-check-results.md) timed them. The CPU calls have no published steps, so they lose the same time in the forecast as the CUDA calls. The step was timed inside a CUDA call and the new checks alone in a loop, so the two were not timed alike.

A prediction misses when the measured median lies more than 25 percent of the prediction from it. The rules for the reasons were committed before the first sample, and the first one that applies counts. A miss smaller than one step of the clock gets the reason "clock step". The next rule feeds this session's own calls and checks into the forecast. The miss gets the reason "session" if the measurement lies within 25 percent of the value this rule gives, and that value is less than half as far from the measurement as the prediction is. Any other miss is not explained. The reason "session" means that this session's own times predict the measurement better than the published ones do. It does not say why the times differ.

For the build before the changes the rule gives back this session's own median, so a miss there gets the reason "session" unless it is smaller than one step of the clock. For a histogram call after the changes it gives the median before them, so there the reason "session" means only that the two builds agree.

{predictions(numbers, data['forecast'])}

{predictions_table(numbers)}

## Limits

{limits()}

## Reproduce

`python tools/write_complete_call_page.py --check` checks the samples, the protocol, the forecast and the rules against the receipt, recomputes this page and the [table of the predictions](evidence/complete-call-forecast-check.csv), and fails if either differs. `--write` regenerates both, and with no argument it prints the answers. `python tools/validate_evidence.py` runs the same check. None of them runs a workload.
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if not (args.write or args.check):
        return report.main([])
    texts = dict(zip((PAGE, TABLE), outputs()))
    for name, expected in texts.items():
        path = ROOT / name
        if args.write:
            path.write_text(expected, encoding="utf-8", newline="\n")
        else:
            require(path.exists() and path.read_text(encoding="utf-8") == expected, f"stale generated output: {name}")
    print("60 complete call predictions beside their measurements: the session, the rules, the page and the check table passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
