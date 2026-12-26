"""The rules that answer docs/host-check-compilers-protocol.json from its retained session.

The question is how much of the time the two faster host checks save belongs to MSVC. The rules
were committed with the protocol before the first sample:

faster: for one check and compiler on the plain input, a lower median after the change at all three
sizes, and at 1024 by 1024 an upper quartile after it below the lower quartile before it.
saved: the median before the change minus the median after it, at 1024 by 1024 on the plain input.
share: the time GCC or Clang saves over the time MSVC saves in the same session. It is given only
when the check counts as faster with that compiler and with MSVC, and it can be over 100 percent.
expectations: the four statements of the protocol, each judged part by part. A median repeats the
published one when it lies within 25 percent of it, and a value on that line is within.
control: the change of the plain median of the check a benchmark does not change, between its two
builds, at each size. A size whose median before is zero has none.

Medians and quartiles are exact fractions, and so is every comparison. This script prints the
answers. It writes nothing and runs no workload.
"""
import csv
from fractions import Fraction
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import report_finite_check  # noqa: E402
import report_range_check  # noqa: E402
import run_host_check_compilers as runner  # noqa: E402

common = runner.common
require = report_range_check.require
NAME = "host-check-compilers"
RECEIPT = f"docs/evidence/{NAME}-execution.json"
SAMPLES = f"docs/evidence/{NAME}.csv"
WARM = 80
LINE = Fraction(1, 4)
PUBLISHED = {"range check": report_range_check, "check finite": report_finite_check}


def load(root=ROOT):
    """The session's files, refused unless the receipt vouches for them and every block follows the plan."""
    receipt = json.loads((root / RECEIPT).read_text(encoding="utf-8"))
    samples = common.lf_bytes(root / SAMPLES)
    protocol_bytes = common.lf_bytes(root / runner.PROTOCOL)
    require(common.sha256(protocol_bytes) == receipt["protocol_sha256"], "the compiler protocol changed after its run")
    require(common.sha256(samples) == receipt["csv_sha256"], f"retained samples changed: {NAME}.csv")
    for key, path in runner.WATCHED_BLOBS.items():
        require(runner.git_blob(common.lf_bytes(root / path)) == receipt[key], f"{path} changed after the session")
    protocol = json.loads(protocol_bytes)
    require(receipt["status"] == "passed" and "interrupted" not in receipt and "changed" not in receipt
            and receipt["desktop_load_confirmed"] is True and receipt["tests_passed"] is True, "the compiler session did not pass")
    require(receipt["evidence_name"] == protocol["evidence_name"] == NAME, "the receipt belongs to another session")
    require({name: found["id"] for name, found in receipt["compilers"].items()}
            == {name: named["id"] for name, named in protocol["compilers"].items()}, "a build used another compiler than the protocol names")
    require(sorted((p["check"], p["compiler"], p["build"], p["commit"]) for p in receipt["programs"])
            == sorted((c, k, b, protocol["checks"][c]["builds"][b]["commit"]) for c, k, b in protocol["round"]),
            "the receipt does not name the twelve programs of the protocol")
    order = runner.session_order(protocol)
    blocks = receipt["blocks"]
    require([(b["block"], b["check"], b["compiler"], b["build"]) for b in blocks] == [(i, *entry) for i, entry in enumerate(order)]
            and all(type(b["exit_code"]) is int and b["exit_code"] == 0 and "problem" not in b for b in blocks),
            "a block of the compiler session did not pass")
    require(all(b.get("timed") == runner.run_finite_check.TIMED[b["build"]] for b in blocks if b["check"] == "check finite"),
            "a program of the finite check benchmark does not name the check of its build")
    rows = list(csv.DictReader(samples.decode("utf-8").splitlines()))
    plans = {check: PUBLISHED[check].load(root)["protocol"] for check in protocol["checks"]}
    places = {"range check": lambda plan: [(c, s, i) for c, s, i, *_ in common.plan(plan)],
              "check finite": runner.run_finite_check.plan}
    expected = [(str(index), *entry, condition, str(side), str(iteration)) for index, entry in enumerate(order)
                for condition, side, iteration in places[entry[0]](plans[entry[0]])]
    require([tuple(r[key] for key in runner.EVIDENCE_COLUMNS[:7]) for r in rows] == expected,
            "the retained samples do not follow the protocol's plan")
    require(all(r["finite_ns"].isdigit() and (r["range_ns"] == "" if r["condition"] == "rejected" else r["range_ns"].isdigit())
                for r in rows), "a retained sample is not a whole number of nanoseconds")
    return {"receipt": receipt, "protocol": protocol, "rows": rows}


def summarize(rows):
    """Median and quartiles in nanoseconds of the warm samples, by check, compiler, build, input, side and step."""
    groups = {}
    for row in rows:
        if int(row["iteration"]) == 0:
            continue
        for step in runner.STEPS:
            if row[f"{step}_ns"] not in (None, ""):
                key = (row["check"], row["compiler"], row["build"], row["condition"], int(row["side"]), step)
                groups.setdefault(key, []).append(int(row[f"{step}_ns"]))
    summary = {}
    for key, samples in groups.items():
        require(len(samples) == WARM, f"expected {WARM} warm samples in every set")
        # The quartiles of whole nanoseconds are whole quarters of one, which a float holds exactly.
        lower, median, upper = (Fraction(value) for value in statistics.quantiles(samples, n=4, method="inclusive"))
        summary[key] = {"lower": lower, "median": median, "upper": upper}
    return summary


def published_medians(root=ROOT):
    """The plain medians both published sessions gave for the check they were about, in nanoseconds."""
    found = {}
    for check, module in PUBLISHED.items():
        step = "range" if check == "range check" else "finite"
        for (build, condition, side, name), value in module.analyse(module.load(root))["summary"].items():
            if condition == "plain" and name == step:
                found[(check, build, side)] = Fraction(value["median"]) * 10 ** 6
    return found


def analyse(rows, protocol, published):
    """Every number the answer uses, in exact fractions of a nanosecond."""
    summary = summarize(rows)
    sides = sorted({key[4] for key in summary})
    large = sides[-1]
    compilers = list(protocol["compilers"])

    def value(check, compiler, build, side, name="median", step=None):
        return summary[(check, compiler, build, "plain", side, step or protocol["checks"][check]["step"])][name]

    results = {}
    for check in protocol["checks"]:
        for compiler in compilers:
            lower = all(value(check, compiler, "after", side) < value(check, compiler, "before", side) for side in sides)
            results[(check, compiler)] = {
                "faster": lower and value(check, compiler, "after", large, "upper") < value(check, compiler, "before", large, "lower"),
                "ratio": {side: value(check, compiler, "before", side) / value(check, compiler, "after", side)
                          if value(check, compiler, "after", side) else None for side in sides},
                "saved": value(check, compiler, "before", large) - value(check, compiler, "after", large)}
    for (check, compiler), result in results.items():
        base = results[(check, "msvc")]
        result["share"] = result["saved"] / base["saved"] if result["faster"] and base["faster"] else None
    others = [compiler for compiler in compilers if compiler != "msvc"]
    expectations = {
        "faster everywhere": {(check, c): results[(check, c)]["faster"] for check in protocol["checks"] for c in others},
        "smaller ratio for check finite": {("check finite", c): results[("check finite", c)]["ratio"][large]
                                           < results[("check finite", "msvc")]["ratio"][large] for c in others},
        "smaller ratio for the range check with GCC": {("range check", "gcc"): results[("range check", "gcc")]["ratio"][large]
                                                       < results[("range check", "msvc")]["ratio"][large]},
        "MSVC repeats": {key: abs(value(key[0], "msvc", key[1], key[2]) - median) <= median * LINE
                         for key, median in sorted(published.items()) if key[2] != sides[0]}}
    control = {}
    for check in protocol["checks"]:
        step = "finite" if protocol["checks"][check]["step"] == "range" else "range"
        for compiler in compilers:
            control[(check, compiler)] = {
                side: value(check, compiler, "after", side, step=step) / value(check, compiler, "before", side, step=step) - 1
                if value(check, compiler, "before", side, step=step) else None for side in sides}
    require(list(expectations) == [entry["name"] for entry in protocol["expectations"]], "the protocol states other expectations")
    return {"summary": summary, "sides": sides, "results": results, "expectations": expectations, "control": control,
            "published": published}


def answers(numbers):
    lines = []
    large = numbers["sides"][-1]
    for (check, compiler), result in numbers["results"].items():
        share = "none" if result["share"] is None else f"{float(result['share']):.1%}"
        control = ", ".join(f"{'none' if move is None else format(float(move), '+.1%')} at {side}"
                            for side, move in numbers["control"][(check, compiler)].items())
        ratio = "none" if result["ratio"][large] is None else f"{float(result['ratio'][large]):.2f}"
        lines.append(f"{check} {compiler}: {'faster' if result['faster'] else 'not faster'}, ratio at {large} "
                     f"{ratio}, saved {float(result['saved']) / 1000:.2f} us, share of MSVC {share}, "
                     f"control {control}")
    for name, parts in numbers["expectations"].items():
        lines.append(f"{name}: {sum(parts.values())} of {len(parts)} hold")
        lines += [f"  does not hold: {' '.join(map(str, key))}" for key, held in parts.items() if not held]
    return "\n".join(lines)


def main():
    data = load()
    print(answers(analyse(data["rows"], data["protocol"], published_medians())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
