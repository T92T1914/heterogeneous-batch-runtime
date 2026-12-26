"""Answer the question of docs/finite-check-protocol.json from its retained session.

The question is whether check finite runs faster in groups. The protocol's own rule answers it,
on the plain input alone: a lower median after the change at all three sizes, and at 1024 by 1024
an upper quartile after the change below the lower quartile before it. The rejected input is
reported with every number and decides nothing.

Every prediction of docs/evidence/finite-check-forecast.json is set beside its measurement. A
prediction misses when the measured median lies more than 25 percent of the prediction from it.
Each miss gets one reason, by these rules, which were committed with the protocol before the first
sample. They are tried in this order. A reason names what carries a miss, never a cause:

clock step: the measured median lies less than one step of the session's clock from the
prediction, so the clock cannot tell the two apart.
session: the forecast's own rule is fed with this session's plain medians of the build before the
change in place of the published ones. The reason applies when the measured median lies within 25
percent of the value the rule then gives, and that value lies closer to the measurement than half
the distance of the prediction. Most of the miss then comes with the change from the range check
session to this one. For the build before the change the rule gives the measurement itself, so a
miss there always takes this reason unless the clock step carries it.
not explained: anything else.

Every comparison that decides a miss or a reason is made in exact fractions of the decimals the
files hold.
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
import forecast_finite_check  # noqa: E402
from report_range_check import missed, require  # noqa: E402
import run_finite_check  # noqa: E402

common = run_finite_check.common
REASONS = ("clock step", "session", "not explained")
NAME = run_finite_check.protocol_document()["evidence_name"]
RECEIPT = f"docs/evidence/{NAME}-execution.json"
SAMPLES = f"docs/evidence/{NAME}.csv"
PAGE = "docs/finite-check-results.md"
TABLE = "docs/evidence/finite-check-forecast-check.csv"
TABLE_HEADER = ["build", "side", "step", "from", "predicted_ms", "measured_ms", "error", "miss", "reason", "session_rule_ms"]
STEP_NAMES = {"finite": "check finite", "range": "range check"}
# The commit that put the samples and the receipt under docs/evidence.
SAMPLES_COMMIT = "0a3c08253671ba233a0c6750169af36133bcf7b8"


def load(root=ROOT):
    """The session's files, refused unless the receipt vouches for them and every block follows the plan."""
    receipt = json.loads((root / RECEIPT).read_text(encoding="utf-8"))
    protocol_path, forecast_path = (root / run_finite_check.SHARED[key] for key in ("protocol_blob", "forecast_blob"))
    samples = common.lf_bytes(root / SAMPLES)
    require(common.sha256(common.lf_bytes(protocol_path)) == receipt["protocol_sha256"],
            "the finite check protocol changed after its run")
    require(common.sha256(common.lf_bytes(forecast_path)) == receipt["forecast_sha256"],
            "the finite check forecast changed after its run")
    require(common.sha256(samples) == receipt["csv_sha256"], f"retained samples changed: {NAME}.csv")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    require(receipt["status"] == "passed" and "interrupted" not in receipt and receipt["desktop_load_confirmed"] is True,
            "the finite check session did not pass")
    require(receipt["evidence_name"] == protocol["evidence_name"], "the receipt belongs to another session")
    for name in ("before", "after"):
        require(receipt["builds"][name]["header_blob"] == protocol["builds"][name]["header_blob"],
                f"the {name} build ran another header than the protocol names")
    blocks = receipt["blocks"]
    require([(b.get("block"), b.get("build")) for b in blocks] == list(enumerate(protocol["blocks"]))
            and all(type(b["exit_code"]) is int and b["exit_code"] == 0 and "problem" not in b for b in blocks)
            and all(b["timed"] == run_finite_check.TIMED[b["build"]] for b in blocks),
            "a block of the finite check session did not pass")
    rows = list(csv.DictReader(samples.decode("utf-8").splitlines()))
    expected = [(str(index), build, condition, str(side), str(iteration)) for index, build in enumerate(protocol["blocks"])
                for condition, side, iteration in run_finite_check.plan(protocol)]
    require([(r["block"], r["build"], r["condition"], r["side"], r["iteration"]) for r in rows] == expected,
            "the retained samples do not follow the protocol's plan")
    require(all(r["finite_ns"].isdigit() and (r["range_ns"] == "" if r["condition"] == "rejected" else r["range_ns"].isdigit())
                for r in rows), "a retained sample is not a whole number of nanoseconds")
    forecast = json.loads(forecast_path.read_text(encoding="utf-8"), parse_float=Fraction)
    return {"receipt": receipt, "protocol": protocol, "forecast": forecast, "rows": rows}


def clock_step_ms(receipt):
    """The one clock step every block saw, in milliseconds."""
    steps = {b["clock_step_ns"] for b in receipt["blocks"]}
    require(len(steps) == 1, "the blocks saw different clock steps, which no rule covers")
    return Fraction(steps.pop()) / 10 ** 6


def analyse(data):
    """Every number the answer uses. Medians and quartiles are exact fractions of a millisecond."""
    protocol = data["protocol"]
    step_ms = clock_step_ms(data["receipt"])
    counts = protocol["instructions_for_four_values"]
    factor = Fraction(counts["check finite after the change"], counts["first pass of the range check"])
    warm = protocol["blocks"].count("before") * (protocol["iterations"] - 1)
    raw = run_finite_check.summarize(data["rows"])
    # The quartiles of whole nanoseconds are whole quarters of one, which a float holds exactly.
    summary = {key: {name: value[name] if name == "count" else Fraction(value[name]) / 10 ** 6 for name in value}
               for key, value in raw.items()}
    require(all(value["count"] == warm for value in summary.values()), f"expected {warm} warm samples in every set")
    entries = []
    for prediction in data["forecast"]["predictions"]:
        build, side, step = (prediction[k] for k in ("build", "side", "step"))
        predicted = Fraction(prediction["predicted_ms"])
        measured = summary[(build, "plain", side, step)]["median"]
        own = {name: summary[("before", "plain", side, name)]["median"] for name in run_finite_check.STEPS}
        session_rule = forecast_finite_check.predicted(prediction["from"], own, factor)
        reason = ""
        if missed(measured, predicted):
            closer = abs(measured - session_rule) < abs(measured - predicted) / 2
            reason = ("clock step" if abs(measured - predicted) < step_ms
                      else "session" if closer and not missed(measured, session_rule) else "not explained")
        entries.append({"build": build, "side": side, "step": step, "from": prediction["from"], "predicted": predicted,
                        "measured": measured, "error": measured / predicted - 1, "miss": bool(reason), "reason": reason,
                        "session_rule": session_rule})
    require(len(entries) == 12 and len({(e["build"], e["side"], e["step"]) for e in entries}) == 12,
            "expected the 12 predictions of the forecast")
    return {"summary": summary, "entries": entries, "faster": run_finite_check.faster(raw, protocol)}


def answers(numbers):
    lines = [f"faster by the protocol's rule: {'yes' if numbers['faster'] else 'no'}"]
    for (build, condition, side, step), v in numbers["summary"].items():
        lines.append(f"  {build} {condition} {side} {step}: median {float(v['median'] * 1000):.2f} us, middle half "
                     f"{float(v['lower'] * 1000):.2f} to {float(v['upper'] * 1000):.2f} us")
    tally = Counter(e["reason"] or "within 25%" for e in numbers["entries"])
    lines.append(f"{len(numbers['entries'])} predictions: " + ", ".join(f"{tally[r]} {r}" for r in ("within 25%", *REASONS)))
    for e in numbers["entries"]:
        if e["miss"]:
            lines.append(f"  missed {e['build']} {e['side']} {e['step']}: predicted {float(e['predicted'] * 1000):.2f} us, "
                         f"measured {float(e['measured'] * 1000):.2f} us, {float(e['error']):+.1%}, {e['reason']}")
    return "\n".join(lines)


def check_table(numbers):
    lines = [",".join(TABLE_HEADER)]
    for e in numbers["entries"]:
        lines.append(",".join([e["build"], str(e["side"]), STEP_NAMES[e["step"]], e["from"], f"{float(e['predicted']):.9f}",
                               f"{float(e['measured']):.9f}", f"{float(e['error']):+.4f}", "yes" if e["miss"] else "no",
                               e["reason"], f"{float(e['session_rule']):.9f}"]))
    return "\n".join(lines) + "\n"


def us(value_ms, places=2):
    return f"{float(value_ms * 1000):,.{places}f}"


def percent(value):
    return f"{float(value) * 100:.0f}"


def medians_table(numbers, condition, steps, sides):
    """The two builds beside each other, each a median with its middle half."""
    rows = ["| Step | Size | Before, us | Middle half | After, us | Middle half | Before over after |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for step in steps:
        for side in sides:
            before, after = (numbers["summary"][(b, condition, side, step)] for b in ("before", "after"))
            ratio = f"{float(before['median'] / after['median']):.2f}" if after["median"] else "none"
            rows.append(f"| {STEP_NAMES[step]} | {side} | {us(before['median'])} | {us(before['lower'], 3)} to {us(before['upper'], 3)} | "
                        f"{us(after['median'])} | {us(after['lower'], 3)} to {us(after['upper'], 3)} | {ratio} |")
    return "\n".join(rows)


def predictions_table(numbers):
    rows = ["| Build | Size | Step | Predicted, us | Measured, us | Error | Reason for a miss |",
            "| --- | ---: | --- | ---: | ---: | ---: | --- |"]
    for e in numbers["entries"]:
        rows.append(f"| {e['build']} | {e['side']} | {STEP_NAMES[e['step']]} | {us(e['predicted'])} | {us(e['measured'])} | "
                    f"{float(e['error']):+.1%} | {e['reason'] or 'within 25%'} |")
    return "\n".join(rows)


def session_facts(data):
    """What the page says about the session, each read from the receipt and required to be as the page states it."""
    receipt = data["receipt"]
    loads = receipt["loads"]
    require([next(iter(item.items())) for item in loads] == [("before_block", 0)] + [("after_block", i) for i in range(len(receipt["blocks"]))]
            and all(type(item["load_percent"]) is int for item in loads), "a processor load reading is missing")
    limits = data["protocol"]["limits"]
    quiet = [item["load_percent"] for item in receipt["quiet_readings"]]
    last = quiet[-limits["quiet_readings"]:]
    require(len(last) == limits["quiet_readings"] and all(type(v) is int and v < limits["quiet_percent"] for v in last),
            "the session did not wait for the quiet readings the protocol asks for")
    started, finished = (datetime.datetime.fromisoformat(receipt[key]).astimezone(datetime.timezone.utc)
                         for key in ("started_utc", "finished_utc"))
    require(started.date() == finished.date(), "the session crossed midnight UTC")
    return {"started": started, "finished": finished, "loads": [item["load_percent"] for item in loads], "quiet": last,
            "clock_step": clock_step_ms(receipt) * 10 ** 6}


def report(data, numbers):
    """The results page. Every sentence that names a result is computed or required here."""
    receipt, protocol, summary = data["receipt"], data["protocol"], numbers["summary"]
    facts = session_facts(data)
    sides = protocol["square_sides"]
    smallest, middle, largest = sorted(sides)
    require(numbers["faster"], "the candidate is not faster by the protocol's rule, which this page does not say")

    def median(build, condition, side, step="finite"):
        return summary[(build, condition, side, step)]["median"]

    ratio = {side: median("before", "plain", side) / median("after", "plain", side) for side in sides}
    rejected = {side: median("after", "rejected", side) - median("before", "rejected", side) for side in sides}
    # The range check is the same code in both builds, so its two medians show what the session moves by itself.
    moves = [median("after", "plain", side, "range") / median("before", "plain", side, "range") - 1 for side in sides]
    require(min(moves) >= 0, "the range check is no longer level or slower after the change at every size")
    tally = Counter(e["reason"] or "within" for e in numbers["entries"])
    before, after = receipt["builds"]["before"], receipt["builds"]["after"]
    warm = summary[("before", "plain", largest, "finite")]["count"]
    counts = protocol["instructions_for_four_values"]
    day = f"{facts['started']:%B} {facts['started'].day}, {facts['started'].year} (UTC)"
    load = f"{min(facts['loads'])} to {max(facts['loads'])} percent"
    require(median("after", "plain", smallest) * 10 ** 6 == facts["clock_step"],
            f"the new median at {smallest} by {smallest} is no longer one step of the clock")
    # The page tells each miss in words, so the misses must be the three it tells.
    missed_entries = {(e["build"], e["side"], e["step"]): e for e in numbers["entries"] if e["miss"]}
    require({key: e["reason"] for key, e in missed_entries.items()}
            == {("after", smallest, "finite"): "clock step", ("before", smallest, "range"): "session",
                ("after", smallest, "range"): "session"}, "the misses are no longer the three the page tells")
    by_clock, shared = missed_entries[("after", smallest, "finite")], missed_entries[("before", smallest, "range")]
    require(shared["measured"] == missed_entries[("after", smallest, "range")]["measured"],
            "the range check no longer has one median in both builds at the smallest size")
    quiet = ", ".join(str(v) for v in facts["quiet"][:-1]) + f" and {facts['quiet'][-1]}"
    low, high = us(min(rejected.values())), us(max(rejected.values()))
    later = low if low == high else f"{low} to {high}"
    longer = [value / median("before", "rejected", side) for side, value in rejected.items()]
    slower = f"{percent(min(longer))} to {percent(max(longer))}"
    require(all(value > 0 for value in rejected.values()), "the rejected input is no longer slower after the change at every size")
    return f"""# The finite check session

Masked reduction and the stencil reject an input that holds NaN or infinity. That check used to be a loop that asked `std::isfinite` about one value at a time. It is now `detail::finite` in [`{run_finite_check.HEADER}`](../{run_finite_check.HEADER}), which reads the values as integers in groups of 4096 and makes one test for each group. One session on {day} timed both forms under a [protocol](finite-check-protocol.json) committed before its first sample, on a working desktop with processor load readings of {load}. At 1024 by 1024 the median fell from {us(median('before', 'plain', largest))} to {us(median('after', 'plain', largest))} us on the benchmark's own input, and at {middle} by {middle} from {us(median('before', 'plain', middle))} to {us(median('after', 'plain', middle))} us. The old medians are {float(ratio[largest]):.1f} and {float(ratio[middle]):.1f} times the new ones. At {smallest} by {smallest} the new median is one step of the clock, too short for a ratio that says much. An input with NaN at index 0 takes {slower} percent longer to reject than before, which is {later} us. There the new check reads its whole first group, and the old loop stopped after one value.

## What changed

A binary64 value is NaN or infinity exactly when all 11 bits of its exponent field are ones. The check clears the sign bit, adds one to the exponent field and ORs the results of a group together. The exponent field of 1.0 holds 1023 and becomes 1024. The field of infinity holds 2047, the largest number 11 bits can hold, so adding one carries into bit 63. No finite value reaches that bit, and one test of it after the group answers for all 4096 values.

The loop could stop at the first bad value. The new check stops at the end of the group that holds it. A caller sees no difference, because every value that is not finite raises the same `std::invalid_argument` with the same message. The CPU, CUDA and SYCL paths each held a copy of the loop, and all three now call the one function.

The assembly of the two programs shows how they differ. MSVC compiles `std::isfinite` to a call of the C runtime function `_dclass`, so for each value the old loop makes that call, tests its answer and may leave. The new loop holds no call and takes {counts['check finite after the change']} instructions for four values, with two values in each register, and it tests once for each group. That is a reading of the compiled code. The session does not say how much of the time any of these differences carries.

[`tests/finite_check.cpp`](../tests/finite_check.cpp) compares what the function and the old loop raise: at lengths around 4096 with each kind of bad value in five places, for every exponent with both signs, and on random bit patterns. It also checks that the function sets no floating point status flag. The contract tests are the same at both timed commits. They and that test passed at `{after['commit']}` on the same computer before the session. The message of commit `{SAMPLES_COMMIT}` gives the counts.

## How the session ran

The protocol and its [forecast](evidence/finite-check-forecast.json) were committed at `{receipt['protocol_commit']}`. The session ran from {facts['started']:%H:%M:%S} to {facts['finished']:%H:%M:%S} UTC, after load readings of {quiet} percent in a row. The build before the change is commit `{before['commit']}` and the build after it is commit `{after['commit']}`, both made by {receipt['compiler']} in Release with the same settings from the same benchmark source, so the two programs differ by the new header alone. Eight blocks ran in the order {', '.join(protocol['blocks'])}. Each block is one process that times check finite and then the range check, {protocol['iterations']} times for each input and size. Iteration 0 is kept and left out of every result, which leaves {warm} warm samples in each set.

The plain input is the one the CUDA benchmark gives masked reduce. The rejected input is the same with NaN at index 0, and its time includes the throw and the catch. The [samples](evidence/{NAME}.csv) are kept as the session wrote them, and the [receipt](evidence/{NAME}-execution.json) names both binaries by SHA-256. The processor was an {receipt['processor']}, on a working desktop with no game open. The processor's load read {load} before the first block and after each one. The clock moved in steps of {float(facts['clock_step']):.0f} ns.

## Results

Every value is a median in microseconds with the middle half of its samples, measured on a working desktop with load readings of {load}. A size of 32 means 32 by 32 values. The range check is the same code in both builds, and its median was still up to {percent(max(moves))} percent higher after the change.

The protocol counts the change as faster only if the median of check finite on the plain input is lower at all three sizes and, at 1024 by 1024, its upper quartile after the change lies below the lower quartile before it. Both hold. The protocol also asks that the contract tests are unchanged and pass after the change, together with `tests/finite_check.cpp`. That holds too, so the change stays in the code.

On the plain input:

{medians_table(numbers, 'plain', ('finite', 'range'), sides)}

On the rejected input, which decides nothing and on which the range check never runs:

{medians_table(numbers, 'rejected', ('finite',), sides)}

## The predictions

The forecast came from the [range check session](range-check-results.md). It expected the old loop and the range check to repeat their published medians. For the new check it scaled the published range check by {counts['check finite after the change']} over {counts['first pass of the range check']}, the instructions the two loops run for four values. A prediction misses when the measured median lies more than 25 percent of the prediction from it. The rules for the reasons were committed with the protocol, before the first sample, and the first one that applies counts. A miss smaller than one step of the clock is given to the clock. The next rule feeds this session's own medians of the build before the change into the forecast. The miss is given to the session if the measurement lies within 25 percent of the value this rule gives, and that value lies closer to the measurement than half the distance of the prediction. A miss of the build before the change therefore goes to the session unless the clock takes it. Any other miss is not explained.

{tally['within']} of the {len(numbers['entries'])} predictions fell within 25 percent. All three misses are at {smallest} by {smallest}. The new check was predicted at {float(by_clock['predicted'] * 10 ** 6):.0f} ns and measured at {float(by_clock['measured'] * 10 ** 6):.0f} ns, which is closer than one step of the clock. The range check was predicted at {us(shared['predicted'])} us and measured at {us(shared['measured'])} us in both builds, so the rule gives both of those misses to the session.

{predictions_table(numbers)}

## Limits

This is one session with one compiler on one processor, on a working desktop whose load moved while it ran. The new median at {smallest} by {smallest} on the plain input is one step of the clock, so its ratio of {float(ratio[smallest]):.2f} in the table is rough. A median of two steps would halve it. This session did not time GCC or Clang, which compile both forms in their own way. A [later session](host-check-compilers-results.md) timed them on December 26, 2026 (UTC). Nothing here is a claim about the SYCL path or about Linux. The session times the check alone, and nothing here is a claim about the complete call of masked reduction or the stencil. The check input times of masked reduce and the stencil on the [generation 4 page](cuda-gen4-results.md) and the [split page](cuda-split-results.md) and the check finite times on the [range check page](range-check-results.md) come from the old loop and stay as they are. There are no hardware counters, so the page names no cause for any time.

## Reproduce

`python tools/report_finite_check.py --check` checks the samples, the protocol and the forecast against the receipt, recomputes this page and the check table, and fails if either differs. `--write` regenerates both, and with no argument it prints the answers. `python tools/validate_evidence.py` runs the same check. None of them runs a workload.
"""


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
        print(answers(analyse(load())))
        return 0
    page, table = outputs()
    for name, expected in ((PAGE, page), (TABLE, table)):
        path = ROOT / name
        if args.write:
            path.write_text(expected, encoding="utf-8", newline="\n")
        else:
            require(path.exists() and path.read_text(encoding="utf-8") == expected, f"stale generated output: {name}")
    print("12 finite check predictions beside their measurements: inputs, page and check table passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
