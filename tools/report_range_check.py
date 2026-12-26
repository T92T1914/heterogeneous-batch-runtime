"""Answer the question of docs/range-check-protocol.json from its retained session.

The question is whether detail::reduction_range runs faster behind its first pass. The
protocol's own rule answers it, on the plain input alone: a lower median after the change
at all three sizes, and at 1024 by 1024 an upper quartile after the change below the lower
quartile before it. The fallback input is reported with every number and decides nothing.

Every prediction of docs/evidence/range-check-forecast.json is set beside its measurement.
A prediction misses when the measured median lies more than 25 percent of the prediction
from it. Each miss gets one reason, by rules committed before the first sample. A reason
names what carries a miss, never a cause:

session: the forecast's own rule is fed with this session's plain medians of the build
before the change in place of the published ones. The reason applies when the measured
median lies within 25 percent of the value the rule then gives, and that value lies closer
to the measurement than half the distance of the prediction. Most of the miss then comes
with the change from the split session to this one, which is also a different program. For
the plain input before the change the rule gives the measurement itself, so a miss there
always takes this reason.
not explained: anything else.

Every comparison that decides a miss or a reason is made in exact fractions of the decimals
the files hold.
"""
import argparse
import csv
from collections import Counter
import datetime
from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_range_check  # noqa: E402

MISS = Fraction(1, 4)
REASONS = ("session", "not explained")
RECEIPT = "docs/evidence/range-check-execution.json"
SAMPLES = "docs/evidence/range-check.csv"
PAGE = "docs/range-check-results.md"
TABLE = "docs/evidence/range-check-forecast-check.csv"
TABLE_HEADER = ["build", "condition", "side", "step", "from", "predicted_ms", "measured_ms", "error", "miss", "reason",
                "session_rule_ms"]
# The commit that added the samples. Its message records the contract tests that ran right before the session.
SAMPLES_COMMIT = "17076f2de7f4afdd28a55c34ed3c9e6216cd7d26"
STEP_NAMES = {"finite": "check finite", "range": "range check"}


def require(condition, message):
    """Fail even under python -O, which strips assert statements."""
    if not condition:
        raise SystemExit(message)


def load(root=ROOT):
    """The session's files, refused unless the receipt vouches for them and every block follows the plan."""
    receipt = json.loads((root / RECEIPT).read_text(encoding="utf-8"))
    protocol_path = root / "docs" / "range-check-protocol.json"
    forecast_path = root / "docs" / "evidence" / "range-check-forecast.json"
    samples = run_range_check.lf_bytes(root / SAMPLES)
    require(run_range_check.sha256(run_range_check.lf_bytes(protocol_path)) == receipt["protocol_sha256"],
            "the range check protocol changed after its run")
    require(run_range_check.sha256(run_range_check.lf_bytes(forecast_path)) == receipt["forecast_sha256"],
            "the range check forecast changed after its run")
    require(run_range_check.sha256(samples) == receipt["csv_sha256"], "retained samples changed: range-check.csv")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    require(receipt["status"] == "passed" and "interrupted" not in receipt and receipt["desktop_load_confirmed"] is True,
            "the range check session did not pass")
    require(receipt["evidence_name"] == protocol["evidence_name"], "the receipt belongs to another session")
    for name in ("before", "after"):
        require(receipt["builds"][name]["header_blob"] == protocol["builds"][name]["header_blob"],
                f"the {name} build ran another header than the protocol names")
    blocks = receipt["blocks"]
    require([(b.get("block"), b.get("build")) for b in blocks] == list(enumerate(protocol["blocks"]))
            and all(type(b["exit_code"]) is int and b["exit_code"] == 0 and "problem" not in b for b in blocks),
            "a block of the range check session did not pass")
    rows = list(csv.DictReader(samples.decode("utf-8").splitlines()))
    plan = run_range_check.plan(protocol)
    expected = [(str(index), build, condition, str(side), str(iteration), str(selected))
                for index, build in enumerate(protocol["blocks"]) for condition, side, iteration, selected in plan]
    found = [(r["block"], r["build"], r["condition"], r["side"], r["iteration"], r["selected"]) for r in rows]
    require(found == expected, "the retained samples do not follow the protocol's plan")
    require(all(int(r["finite_ns"]) >= 0 and int(r["range_ns"]) >= 0 for r in rows), "a retained sample is negative")
    forecast = json.loads(forecast_path.read_text(encoding="utf-8"), parse_float=Fraction)
    return {"receipt": receipt, "protocol": protocol, "forecast": forecast, "rows": rows}


def missed(measured, predicted):
    """The protocol's miss: more than 25 percent of the prediction from the measured median. Exact fractions."""
    return abs(measured - predicted) > MISS * predicted


def analyse(data):
    """Every number the answer uses. Medians and quartiles are exact fractions of a millisecond."""
    protocol = data["protocol"]
    warm = len([b for b in protocol["blocks"] if b == "before"]) * (protocol["iterations"] - 1)
    raw = run_range_check.summarize(data["rows"])
    # The quartiles of whole nanoseconds are whole quarters of one, which a float holds exactly.
    summary = {key: {name: value[name] if name == "count" else Fraction(value[name]) / 10 ** 6 for name in value}
               for key, value in raw.items()}
    require(all(value["count"] == warm for value in summary.values()), f"expected {warm} warm samples in every set")

    def own(side, step):
        return summary[("before", "plain", side, step)]["median"]

    rules = {"check finite": lambda side: own(side, "finite"), "range check": lambda side: own(side, "range"),
             "check finite plus range check": lambda side: own(side, "finite") + own(side, "range")}
    entries = []
    for prediction in data["forecast"]["predictions"]:
        build, condition, side, step = (prediction[k] for k in ("build", "condition", "side", "step"))
        predicted = Fraction(prediction["predicted_ms"])
        measured = summary[(build, condition, side, step)]["median"]
        session_rule = rules[prediction["from"]](side)
        reason = ""
        if missed(measured, predicted):
            closer = abs(measured - session_rule) < abs(measured - predicted) / 2
            reason = "session" if closer and not missed(measured, session_rule) else "not explained"
        entries.append({"build": build, "condition": condition, "side": side, "step": step, "from": prediction["from"],
                        "predicted": predicted, "measured": measured, "error": measured / predicted - 1,
                        "miss": bool(reason), "reason": reason, "session_rule": session_rule})
    require(len(entries) == 24 and len({(e["build"], e["condition"], e["side"], e["step"]) for e in entries}) == 24,
            "expected the 24 predictions of the forecast")
    return {"summary": summary, "entries": entries, "faster": run_range_check.faster(raw, protocol)}


def check_table(numbers):
    lines = [",".join(TABLE_HEADER)]
    for e in numbers["entries"]:
        lines.append(",".join([e["build"], e["condition"], str(e["side"]), STEP_NAMES[e["step"]], e["from"],
                               f"{float(e['predicted']):.9f}", f"{float(e['measured']):.9f}", f"{float(e['error']):+.4f}",
                               "yes" if e["miss"] else "no", e["reason"], f"{float(e['session_rule']):.9f}"]))
    return "\n".join(lines) + "\n"


def us(value_ms, places=2):
    return f"{float(value_ms * 1000):,.{places}f}"


def medians_table(numbers, condition, sides):
    """The two builds beside each other for both steps, each a median with its middle half."""
    rows = ["| Step | Size | Before, us | Middle half | After, us | Middle half | Before over after |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for step in ("range", "finite"):
        for side in sides:
            before, after = (numbers["summary"][(b, condition, side, step)] for b in ("before", "after"))
            ratio = f"{float(before['median'] / after['median']):.2f}" if after["median"] else "none"
            rows.append(f"| {STEP_NAMES[step]} | {side} | {us(before['median'])} | {us(before['lower'], 3)} to {us(before['upper'], 3)} | "
                        f"{us(after['median'])} | {us(after['lower'], 3)} to {us(after['upper'], 3)} | {ratio} |")
    return "\n".join(rows)


def utc(stamp):
    return datetime.datetime.fromisoformat(stamp).astimezone(datetime.timezone.utc)


def session_facts(data):
    """What the page says about the session, each read from the receipt and required to be as the page states it."""
    receipt, protocol = data["receipt"], data["protocol"]
    blocks = receipt["blocks"]
    loads = receipt["loads"]
    require([next(iter(item.items())) for item in loads] == [("before_block", 0)] + [("after_block", i) for i in range(len(blocks))]
            and all(type(item["load_percent"]) is int for item in loads), "a processor load reading is missing")
    steps = {b["clock_step_ns"] for b in blocks}
    require(len(steps) == 1, "the blocks saw different clock steps, which the page does not say")
    return {"started": utc(receipt["started_utc"]), "finished": utc(receipt["finished_utc"]),
            "loads": [item["load_percent"] for item in loads], "clock_step": steps.pop()}


def misses_table(numbers):
    rows = ["| Build | Input | Size | Step | Predicted, us | Measured, us | Error | Reason |",
            "| --- | --- | ---: | --- | ---: | ---: | ---: | --- |"]
    for e in numbers["entries"]:
        if e["miss"]:
            rows.append(f"| {e['build']} | {e['condition']} | {e['side']} | {STEP_NAMES[e['step']]} | {us(e['predicted'])} | "
                        f"{us(e['measured'])} | {float(e['error']):+.1%} | {e['reason']} |")
    return "\n".join(rows)


def report(data, numbers):
    """The results page. Every sentence that names a result is computed or required here."""
    receipt, protocol, summary = data["receipt"], data["protocol"], numbers["summary"]
    facts = session_facts(data)
    sides = protocol["square_sides"]
    largest = max(sides)
    require(numbers["faster"], "the candidate is not faster by the protocol's rule, which this page does not say")

    def median(build, condition, side, step="range"):
        return summary[(build, condition, side, step)]["median"]

    slower = [median("after", "fallback", side) / median("before", "fallback", side) for side in sides]
    require(all(ratio > 1 for ratio in slower), "the fallback input is no longer slower after the change at every size")
    ratios = [median("before", "plain", side) / median("after", "plain", side) for side in sides]
    tally = Counter(e["reason"] or "within" for e in numbers["entries"])
    misses = len(numbers["entries"]) - tally["within"]
    day = f"{facts['started']:%B} {facts['started'].day}, {facts['started'].year} (UTC)"
    require(facts["started"].date() == facts["finished"].date(), "the session crossed midnight UTC")
    before, after = receipt["builds"]["before"], receipt["builds"]["after"]
    warm = summary[("before", "plain", largest, "range")]["count"]
    missed_sets = [e for e in numbers["entries"] if e["miss"]]
    require([(e["build"], e["condition"], e["side"], e["step"]) for e in missed_sets]
            == [("after", "plain", side, "range") for side in sides] and tally["not explained"] == misses,
            "the misses are no longer the range check of the plain input after the change, all not explained")
    parts = [e["measured"] / e["predicted"] for e in missed_sets]
    halves_overlap = all(summary[("after", "fallback", side, "range")]["lower"] < summary[("before", "fallback", side, "range")]["upper"]
                         for side in sides)
    require(halves_overlap, "the middle halves of the fallback input no longer overlap at every size")
    # Two readings of what this session moves by itself: the old loop on two inputs it does the same work on, and
    # check finite, whose code did not change.
    gaps = {}
    for side in sides:
        two = [median("before", condition, side) for condition in ("plain", "fallback")]
        gaps[side] = max(two) / min(two) - 1
    unchanged = [[median(build, condition, side, "finite") for build in ("before", "after")]
                 for condition in protocol["conditions"] for side in sides]
    finite_moved = max(max(pair) / min(pair) - 1 for pair in unchanged)
    under_gap = [side for side, ratio in zip(sides, slower) if ratio - 1 < gaps[side]]
    require(under_gap == [min(sides)], "the sizes whose fallback rise is smaller than the old loop's own gap changed")
    load = f"{min(facts['loads'])} to {max(facts['loads'])} percent"
    steps_at_smallest = median("after", "plain", min(sides)) * 10 ** 6 / Fraction(facts["clock_step"])

    def percent(value):
        return f"{float(value) * 100:.0f}"
    return f"""# The range check session

Masked reduction rejects an input whose selected absolute sum could leave the binary64 range. That check, `detail::reduction_range` in [`{run_range_check.HEADER}`](../{run_range_check.HEADER}), used to walk every selected value in one loop. It now makes a faster first pass, and the loop runs only when that pass finds a value too large for its bound. One session on {day} timed the check with and without the first pass under a [protocol](range-check-protocol.json) committed before its first sample, on a working desktop with processor load readings of {load}. At 1024 by 1024 the median fell from {us(median('before', 'plain', largest))} to {us(median('after', 'plain', largest))} us on the benchmark's own input, and over the three sizes the old median is {float(min(ratios)):.1f} to {float(max(ratios)):.1f} times the new one. With one value over the bound at the last selected index, the first pass reads everything before the loop runs, and the new median is {float(min(slower)):.2f} to {float(max(slower)):.2f} times the old one.

## What changed

The loop walks the selected values in order and keeps an upper estimate of their absolute sum, so each addition needs the one before it. The first pass compares every selected absolute value with DBL_MAX / 8 / n, where n is the number of values, and carries no addition from one value to the next. It reads 4096 values at a time and stops after the first group that holds a selected absolute value over that bound, NaN or infinity. If every selected absolute value is at or under the bound, no partial sum can leave the binary64 range, so the loop could not have thrown and does not run. Otherwise the loop runs with its body unchanged. The function therefore raises the same errors with the same messages on the same inputs. The header states why the bound is enough.

[`tests/range_check.cpp`](../tests/range_check.cpp) compares what the function and the loop raise on inputs at the bound and one step over it, on both sides of the range and at lengths around 4096. The contract tests are the same at both timed commits. They and that test, which was one of the two in the CPU build, passed at `{after['commit']}` on the same computer right before the session. The message of commit `{SAMPLES_COMMIT}` gives the counts.

## How the session ran

The protocol and its [forecast](evidence/range-check-forecast.json) were committed at `{receipt['protocol_commit']}`. The session ran from {facts['started']:%H:%M:%S} to {facts['finished']:%H:%M:%S} UTC. The build before the change is commit `{before['commit']}` and the build after it is commit `{after['commit']}`, both made by {receipt['compiler']} in Release with the same settings from the same benchmark source, so the two programs differ by that header alone. Eight blocks ran in the order {', '.join(protocol['blocks'])}. Each block is one process that times check finite, which rejects NaN and infinity, and then the range check, {protocol['iterations']} times for each input and size. Iteration 0 is kept and left out of every result, which leaves {warm} warm samples in each set.

The plain input is the one the CUDA benchmark gives masked reduce. The fallback input puts 1e306 at its last selected index, so the first pass reads every value before it fails, and the loop then accepts the input. The [samples](evidence/range-check.csv) are kept as the session wrote them, and the [receipt](evidence/range-check-execution.json) names both binaries by SHA-256. The processor was an {receipt['processor']}, on a working desktop with no game open. The processor's load read {load} before the first block and after each one. The clock moved in steps of {facts['clock_step']:.0f} ns.

## Results

Every value is a median in microseconds with the middle half of its samples, measured on a working desktop with load readings of {load}. A size of 32 means 32 by 32 values. Check finite is the same code in both builds, and its median still moved by up to {percent(finite_moved)} percent. The old loop does the same work on both inputs, and its two medians lie {', '.join(percent(gaps[side]) for side in sides[:-1])} and {percent(gaps[largest])} percent apart at the three sizes. At each size, a difference smaller than that gap is within what the session moves by itself.\n\nThe protocol counts the change as faster only if the range check's median on the plain input is lower at all three sizes and, at 1024 by 1024, its upper quartile after the change lies below the lower quartile before it. Both hold. The protocol also asks that the contract tests are unchanged and pass after the change, together with `tests/range_check.cpp`. That holds too, so the change stays in the code.

On the plain input:

{medians_table(numbers, 'plain', sides)}

On the fallback input, which decides nothing:

{medians_table(numbers, 'fallback', sides)}

The range check's median is higher after the change at every size there, and the middle halves of the two builds overlap at every size. At {under_gap[0]} the rise is smaller than the gap between the old loop's own two medians.

## The predictions

The forecast came from the [split probe session](cuda-split-results.md#check-input-of-masked-reduce). It expected the first pass to cost what check finite costs, and the fallback input to cost check finite and the loop together. A prediction misses when the measured median lies more than 25 percent of the prediction from it. The rules for the reasons were committed before the first sample. The one reason they allow is that the whole session moved, shown by the build before the change, and a miss they do not cover is not explained. Every prediction is in the [check table](evidence/range-check-forecast-check.csv).

{tally['within']} of the {len(numbers['entries'])} predictions fell within 25 percent. The {misses} misses are the range check of the plain input after the change, where the first pass runs alone. It took {percent(min(parts))} to {percent(max(parts))} percent of the time the forecast gave it. The session did not move that far, so all {misses} are not explained.

{misses_table(numbers)}

## Limits

This is one session with one compiler on one processor, on a working desktop whose load moved while it ran. The new median at {min(sides)} by {min(sides)} on the plain input is {float(steps_at_smallest):.0f} steps of the clock, so its ratio is rough. The fallback input is one case, with its large value last. An input whose large value lies in an earlier group of 4096 makes a shorter first pass and was not timed. The session times the two checks alone, and nothing here is a claim about the complete call of masked reduction on the CPU, CUDA or SYCL path. The split page's check input times come from before the change and stay as they are. Check finite was still a loop over single values here, and the [finite check session](finite-check-results.md) timed the function that replaced it. The builds here are made by MSVC, and a [later session](host-check-compilers-results.md) timed the check with GCC and Clang on December 26, 2026 (UTC). There are no hardware counters, so the page names no cause for any time.

## Reproduce

`python tools/report_range_check.py --check` checks the samples, the protocol and the forecast against the receipt, recomputes this page and the check table, and fails if either differs. `--write` regenerates both, and with no argument it prints the answers. `python tools/validate_evidence.py` runs the same check. None of them runs a workload.
"""


def outputs(root=ROOT):
    data = load(root)
    numbers = analyse(data)
    return report(data, numbers), check_table(numbers)


def answers(numbers):
    lines = [f"faster by the protocol's rule: {'yes' if numbers['faster'] else 'no'}"]
    for (build, condition, side, step), v in numbers["summary"].items():
        lines.append(f"  {build} {condition} {side} {step}: median {float(v['median'] * 1000):.2f} us, middle half "
                     f"{float(v['lower'] * 1000):.2f} to {float(v['upper'] * 1000):.2f} us")
    tally = Counter(e["reason"] or "within 25%" for e in numbers["entries"])
    lines.append(f"{len(numbers['entries'])} predictions: " + ", ".join(f"{tally[r]} {r}" for r in ("within 25%", *REASONS)))
    for e in numbers["entries"]:
        if e["miss"]:
            lines.append(f"  missed {e['build']} {e['condition']} {e['side']} {e['step']}: predicted "
                         f"{float(e['predicted'] * 1000):.2f} us, measured {float(e['measured'] * 1000):.2f} us, "
                         f"{float(e['error']):+.1%}, {e['reason']}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if not (args.write or args.check):
        print(answers(analyse(load())))
        return 0
    page, table = outputs()
    for name, expected in ((PAGE, page), (TABLE, table)):
        path = ROOT / name
        if args.write:
            path.write_text(expected, encoding="utf-8", newline="\n")
        else:
            require(path.exists() and path.read_text(encoding="utf-8") == expected, f"stale generated output: {name}")
    print("24 range check predictions beside their measurements: inputs, page and check table passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
