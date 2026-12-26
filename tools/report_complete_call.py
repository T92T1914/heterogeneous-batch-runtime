"""Answer the questions of docs/complete-call-protocol.json from its retained session.

The rules below were committed with the protocol, before the first sample. Every comparison is made in
exact fractions of the nanoseconds the files hold, over the warm samples, iterations 1 and up.

Faster. A condition is faster after the change when its median is lower and its upper quartile lies
below the lower quartile before the change. It is slower when the same holds the other way round.
Otherwise the middle halves meet and the two builds are not apart.

Control. The histogram calls neither check, so what its medians move by is what the session and the
rebuild move by themselves. For masked reduce and the stencil, the control is the largest relative move among the histogram
conditions of the same size on the same side of the comparison, CPU or CUDA. When the control moved by
as much as the condition or more, the session cannot tell, whatever the rule above says.

Share. The host checks of a workload, timed alone beside the calls, over the complete call of the same
build and size. Masked reduce makes both checks and the stencil the first alone. A check timed alone can
take longer than inside a call. At 100 percent or more the session cannot give the share.

Order. The CPU or CUDA is ahead in one build when the middle halves of the two calls on the same input
lie apart, and level otherwise. The order changed when each build has one ahead and they differ, and it
held when they agree. When either build is level the session cannot tell. The backend the forecast
expects is right in a build when it is ahead, wrong when the other one is, and open when they are level.

Miss. A prediction misses when the measured median lies more than 25 percent of the prediction from it.
Each miss gets the first of these reasons that applies. A reason names what carries a miss, never a
cause.

clock step: the measured median lies less than one step of the session's clock from the prediction. The
step is the largest any block saw.
session: the forecast's own rule is fed with this session's medians, the call and the old checks of the
build before the change and the new checks of the build after it. The measurement lies within 25 percent
of the value the rule then gives, and that value lies closer to it than half the distance of the
prediction. For the build before the change, and for the histogram in both builds, the rule gives this
session's own call before the change.
not explained: anything else.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import forecast_complete_call as forecasts  # noqa: E402
import report_pinned  # noqa: E402
from report_range_check import missed, require  # noqa: E402
import run_complete_call as runner  # noqa: E402
import run_cuda_gen4  # noqa: E402
import run_cuda_probe  # noqa: E402

common = runner.common
CHECKED = tuple(workload for workload, parts in forecasts.CHECKS.items() if parts)
REASONS = ("clock step", "session", "not explained")


def quartiles_ms(samples):
    """The count and the exact quartiles of whole nanoseconds, in milliseconds."""
    lower, median, upper = statistics.quantiles([Fraction(value) for value in samples], n=4, method="inclusive")
    return {"count": len(samples), "lower": lower / 10 ** 6, "median": median / 10 ** 6, "upper": upper / 10 ** 6}


def summarize(calls, checks):
    """The warm calls by build and condition, and the warm checks of the plain input by build, workload and size."""
    call_samples, check_samples = {}, {}
    for row in calls:
        if int(row["iteration"]) > 0:
            key = (row["build"], row["workload"], int(row["side"]), row["distribution"], row["backend"])
            call_samples.setdefault(key, []).append(forecasts.whole_ns(row["host_total_ms"]))
    for row in checks:
        if row["condition"] == "plain" and int(row["iteration"]) > 0:
            for workload in CHECKED:
                value = sum(int(row[f"{part}_ns"]) for part in forecasts.CHECKS[workload])
                check_samples.setdefault((row["build"], workload, int(row["side"])), []).append(value)
    return ({key: quartiles_ms(value) for key, value in call_samples.items()},
            {key: quartiles_ms(value) for key, value in check_samples.items()})


def direction(before, after):
    if after["median"] < before["median"] and after["upper"] < before["lower"]:
        return "faster"
    if after["median"] > before["median"] and after["lower"] > before["upper"]:
        return "slower"
    return "not apart"


def move(before, after):
    """The relative change of the median, without its sign."""
    return abs(after["median"] / before["median"] - 1)


def ahead(cpu, cuda):
    if cpu["upper"] < cuda["lower"]:
        return "CPU"
    return "CUDA" if cuda["upper"] < cpu["lower"] else "level"


def order_verdict(before, after):
    if "level" in (before, after):
        return "cannot tell"
    return "held" if before == after else "changed"


def expectation(expected, found):
    """Whether the backend the forecast expects to be faster in one build is ahead there."""
    return "open" if found == "level" else "right" if found == expected else "wrong"


def conditions(calls):
    """Every condition with its two builds, the control's move beside it and the verdict the rules give."""
    found = []
    for workload, side, distribution, backend in run_cuda_gen4.conditions():
        before, after = (calls[(build, workload, side, distribution, backend)] for build in forecasts.BUILDS)
        entry = {"workload": workload, "side": side, "distribution": distribution, "backend": backend, "before": before,
                 "after": after, "direction": direction(before, after), "move": move(before, after)}
        if workload in CHECKED:
            on_cpu = backend == forecasts.CPU
            entry["control_move"] = max(move(*(calls[(build, w, s, d, b)] for build in forecasts.BUILDS))
                                        for w, s, d, b in run_cuda_gen4.conditions()
                                        if w == "tile_histogram" and s == side and (b == forecasts.CPU) == on_cpu)
            entry["verdict"] = "cannot tell" if entry["control_move"] >= entry["move"] else entry["direction"]
        found.append(entry)
    return found


def miss_reason(measured, predicted, session_rule, step_ms):
    """The first reason that applies to one prediction, or nothing when it did not miss."""
    if not missed(measured, predicted):
        return ""
    if abs(measured - predicted) < step_ms:
        return "clock step"
    closer = abs(measured - session_rule) < abs(measured - predicted) / 2
    return "session" if closer and not missed(measured, session_rule) else "not explained"


def analyse(protocol, forecast, calls, checks, step_ms):
    """Every number the answers use. The forecast's numbers must be exact, as load gives them."""
    calls, checks = summarize(calls, checks)
    blocks = protocol["blocks"].count("before")
    require(set(calls) == {(build, *c) for build in forecasts.BUILDS for c in run_cuda_gen4.conditions()}
            and all(v["count"] == blocks * (protocol["iterations"] - 1) for v in calls.values()),
            "a condition does not hold the warm calls the protocol gives it")
    require(set(checks) == {(build, w, side) for build in forecasts.BUILDS for w in CHECKED for side in protocol["square_sides"]}
            and all(v["count"] == blocks * (protocol["check_iterations"] - 1) for v in checks.values()),
            "a host check does not hold the warm samples the protocol gives it")
    shares = {(build, w, side, backend): checks[(build, w, side)]["median"] / calls[(build, w, side, "uniform", backend)]["median"]
              for build, w, side in checks for backend in (forecasts.CPU, "cuda_baseline")}
    entries = []
    for prediction in forecast["predictions"]:
        condition = tuple(prediction[key] for key in ("workload", "side", "distribution", "backend"))
        build, workload, side = prediction["build"], condition[0], condition[1]
        measured, expected = calls[(build, *condition)]["median"], Fraction(prediction["predicted_ms"])
        old, new = (checks[(b, workload, side)]["median"] if workload in CHECKED else 0 for b in forecasts.BUILDS)
        session_rule = forecasts.predicted(prediction["from"], calls[("before", *condition)]["median"], old, new)
        reason = miss_reason(measured, expected, session_rule, step_ms)
        entries.append({"build": build, "condition": condition, "from": prediction["from"], "predicted": expected,
                        "measured": measured, "error": measured / expected - 1, "miss": bool(reason), "reason": reason,
                        "session_rule": session_rule})
    require(len({(e["build"], e["condition"]) for e in entries}) == len(entries) == len(calls),
            "the forecast does not hold one prediction for every build and condition")
    orders = []
    for expected in forecast["faster_backend"]:
        condition = tuple(expected[key] for key in ("workload", "side", "distribution", "backend"))
        found = {build: ahead(calls[(build, *condition[:3], forecasts.CPU)], calls[(build, *condition)]) for build in forecasts.BUILDS}
        orders.append({"condition": condition, **found, "verdict": order_verdict(found["before"], found["after"]),
                       "expected": {build: expected[build] for build in forecasts.BUILDS},
                       "forecast": {build: expectation(expected[build], found[build]) for build in forecasts.BUILDS}})
    require([o["condition"] for o in orders] == forecasts.comparisons(), "the forecast does not name every comparison once")
    return {"calls": calls, "checks": checks, "conditions": conditions(calls), "shares": shares, "entries": entries,
            "orders": orders}


def clock_step_ms(receipt):
    """The largest clock step a host check run saw, in milliseconds."""
    return Fraction(max(block["check"]["clock_step_ns"] for block in receipt["blocks"])) / 10 ** 6


def link_readings(rows):
    """The retained link file as the readings the runner judged."""
    return [{**row, **{key: int(row[key]) for key in report_pinned.LINK_KEYS}, "block": int(row["block"]) if row["block"] else None}
            for row in rows]


def load(root=ROOT):
    """The session's files, refused unless the receipt vouches for them and every block follows the plan."""
    protocol = runner.protocol_document(root)
    name = protocol["evidence_name"]
    evidence = root / "docs" / "evidence"
    receipt = json.loads((evidence / f"{name}-execution.json").read_text(encoding="utf-8"))
    require(receipt["status"] == "passed" and not receipt["problems"] and "interrupted" not in receipt
            and "link_problem" not in receipt and receipt["desktop_load_confirmed"] is True, "the session did not pass")
    texts = {key: common.lf_bytes(evidence / f"{name}-{key}.csv") for key in ("calls", "checks", "link")}
    for key, data in {**texts, "protocol": common.lf_bytes(root / runner.PROTOCOL),
                      "forecast": common.lf_bytes(root / runner.FORECAST)}.items():
        require(common.sha256(data) == receipt[f"{key}_sha256"], f"the {key} file changed after the session")
    for build in forecasts.BUILDS:
        require(receipt["builds"][build]["sources"] == protocol["builds"][build]["sources"],
                f"the {build} build was made from other sources than the protocol names")
    require(receipt["builds"]["before"]["commit"] == protocol["builds"]["before"]["commit"],
            "the before build is not at the commit the protocol names")
    blocks = receipt["blocks"]
    require([(b["block"], b["build"]) for b in blocks] == list(enumerate(protocol["blocks"]))
            and all(b[part]["exit_code"] == 0 and "problem" not in b[part] for b in blocks for part in ("call", "check")),
            "a block of the session did not pass")
    rows = {key: list(csv.DictReader(data.decode("utf-8").splitlines())) for key, data in texts.items()}
    require([r["block"] for r in rows["calls"]] == [str(i) for i in range(len(blocks)) for _ in range(protocol["run_rows"])]
            and all(r["build"] == protocol["blocks"][int(r["block"])] for r in rows["calls"]),
            "the call rows are not the protocol's blocks in order")
    for index, build in enumerate(protocol["blocks"]):
        try:
            run_cuda_gen4.validate(run_cuda_probe.split_block(rows["calls"], index, build), protocol)
        except ValueError as error:
            raise SystemExit(f"block {index} is not the benchmark's output: {error}") from None
    plan = [(str(index), build, condition, str(side), str(iteration)) for index, build in enumerate(protocol["blocks"])
            for side in protocol["square_sides"] for condition in protocol["builds"][build]["check_inputs"]
            for iteration in range(protocol["check_iterations"])]
    require([(r["block"], r["build"], r["condition"], r["side"], r["iteration"]) for r in rows["checks"]] == plan,
            "the check rows are not the protocol's plan")
    require(all(r["finite_ns"].isdigit() and (r["range_ns"].isdigit() or (r["range_ns"] == "" and r["condition"] == "rejected"))
                for r in rows["checks"]), "a retained check is not a whole number of nanoseconds")
    problem = runner.link_problem(link_readings(rows["link"]), len(blocks), protocol["pcie_link"])
    require(problem is None, f"the link readings do not qualify the session: {problem}")
    forecast = json.loads((root / runner.FORECAST).read_text(encoding="utf-8"), parse_float=Fraction)
    return {"protocol": protocol, "forecast": forecast, "receipt": receipt, **rows}


def us(value_ms):
    return f"{float(value_ms * 1000):,.1f} us"


def named(condition):
    workload, side, distribution, backend = condition
    return f"{workload} {side} {distribution} {backend}"


def answers(numbers):
    lines = ["complete calls, before and after, the move of the median and the control beside it"]
    for c in numbers["conditions"]:
        beside = f", control {float(c['control_move']):.1%}, {c['verdict']}" if "verdict" in c else f", {c['direction']}, control"
        lines.append(f"  {named([c[k] for k in ('workload', 'side', 'distribution', 'backend')])}: {us(c['before']['median'])} to "
                     f"{us(c['after']['median'])}, {float(c['after']['median'] / c['before']['median'] - 1):+.1%}{beside}")
    lines.append("share of the call the host checks held")
    for (build, workload, side, backend), share in numbers["shares"].items():
        times = (f"{us(numbers['checks'][(build, workload, side)]['median'])} of checks beside a call of "
                 f"{us(numbers['calls'][(build, workload, side, 'uniform', backend)]['median'])}")
        lines.append(f"  {build} {workload} {side} {backend}: "
                     + (f"{float(share):.1%}, {times}" if share < 1 else f"the session cannot give it, {times}"))
    lines.append("CPU against CUDA")
    for o in numbers["orders"]:
        lines.append(f"  {named(o['condition'])}: {o['before']} ahead before, {o['after']} after, {o['verdict']}, "
                     f"the forecast is {o['forecast']['before']} before and {o['forecast']['after']} after")
    tally = Counter(e["reason"] or "within 25%" for e in numbers["entries"])
    lines.append(f"{len(numbers['entries'])} predictions: " + ", ".join(f"{tally[r]} {r}" for r in ("within 25%", *REASONS)))
    for e in numbers["entries"]:
        if e["miss"]:
            lines.append(f"  missed {e['build']} {named(e['condition'])}: predicted {us(e['predicted'])}, measured "
                         f"{us(e['measured'])}, {float(e['error']):+.1%}, {e['reason']}")
    return "\n".join(lines)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    data = load()
    print(answers(analyse(data["protocol"], data["forecast"], data["calls"], data["checks"], clock_step_ms(data["receipt"]))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
