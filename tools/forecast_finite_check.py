"""Write the predictions of docs/finite-check-protocol.json from the published range check session.

Every prediction comes from the retained session of December 24, 2026, which
tools/report_range_check.py checks against its receipt before anything is read. Its build after
the change holds the finite check and the range check of the code this protocol starts from, so the
plain medians of that build are the published values here. Each prediction is a median of warm
samples in milliseconds, and the protocol counts it as a miss when it lies more than 25 percent of
the prediction from the measured median.

Check finite before the change and the range check in both builds are the same code as in that
session and are predicted as published. Check finite after the change has the shape of the first
pass of the range check, which reads 4096 values at a time and leaves only between groups. MSVC
compiles the two loops differently, so the prediction is the published range check scaled by the
instructions each loop runs for four values: 13 in the new check and 44 in the first pass. The
counts were read from the assembly of the benchmark before any sample, and the protocol gives them.
The scaling assumes that both loops run the same number of instructions in a second.

The rejected input has no prediction, because no published session timed a check that throws.

Run with --write to write the file and with no argument to check it. Nothing here measures
anything.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import report_range_check  # noqa: E402

FORECAST = ROOT / "docs" / "evidence" / "finite-check-forecast.json"
PROTOCOL = ROOT / "docs" / "finite-check-protocol.json"
SIDES = (32, 256, 1024)
BUILDS = ("before", "after")
STEPS = ("finite", "range")
FINITE, RANGE, SCALED = "check finite", "range check", "range check scaled by instructions"
RULES = {
    ("before", "finite"): FINITE,
    ("before", "range"): RANGE,
    ("after", "finite"): SCALED,
    ("after", "range"): RANGE,
}


def published(root=ROOT):
    """The receipt of the range check session and its plain medians after the change, exact, in milliseconds."""
    data = report_range_check.load(root)
    summary = report_range_check.analyse(data)["summary"]
    return data["receipt"], {side: {step: summary[("after", "plain", side, step)]["median"] for step in STEPS} for side in SIDES}


def scale(root=ROOT):
    counts = json.loads((root / PROTOCOL.relative_to(ROOT)).read_text(encoding="utf-8"))["instructions_for_four_values"]
    return Fraction(counts["check finite after the change"], counts["first pass of the range check"])


def predicted(rule, medians, factor):
    """One prediction in milliseconds, as an exact fraction."""
    return {FINITE: medians["finite"], RANGE: medians["range"], SCALED: medians["range"] * factor}[rule]


def forecast(root=ROOT):
    receipt, medians = published(root)
    factor = scale(root)
    # Seven decimals of a millisecond are tenths of a nanosecond, which hold every published median exactly.
    predictions = [{"build": build, "condition": "plain", "side": side, "step": step,
                    "predicted_ms": round(float(predicted(RULES[(build, step)], medians[side], factor)), 7),
                    "from": RULES[(build, step)]}
                   for build in BUILDS for side in SIDES for step in STEPS]
    document = {
        "schema_version": 1,
        "target": "docs/finite-check-protocol.json",
        "written_before": "the first sample of that session. The commit that adds this file is older than the session, "
                          "which the session's receipt records by revision",
        "predicts": "the median of the warm samples of check finite or the range check on the host clock, for one build and "
                    "size of the plain input, in milliseconds",
        "miss_line": 0.25,
        "source_session": {
            "page": "docs/range-check-results.md",
            "build": "after",
            "input": "plain",
            "receipt": "docs/evidence/range-check-execution.json",
            "commit": receipt["builds"]["after"]["commit"],
            "csv_sha256": receipt["csv_sha256"],
        },
        "published_ms": {str(side): {FINITE: float(medians[side]["finite"]), RANGE: float(medians[side]["range"])}
                         for side in SIDES},
        "rules": {
            FINITE: "the published check finite after the range check change at the same size, the same loop over the same values",
            RANGE: "the published range check after its change at the same size, the same code over the same values",
            SCALED: f"the published range check times {factor.numerator} over {factor.denominator}, the instructions the new "
                    "check runs for four values over those the first pass runs, as the protocol gives them",
        },
        "predictions": predictions,
    }
    return json.dumps(document, indent=2) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write the forecast file instead of checking it")
    args = parser.parse_args(argv)
    expected = forecast()
    if args.write:
        FORECAST.write_text(expected, encoding="utf-8", newline="\n")
        print(f"wrote {FORECAST.relative_to(ROOT)}")
        return 0
    if not FORECAST.exists() or FORECAST.read_text(encoding="utf-8") != expected:
        print(f"{FORECAST.relative_to(ROOT)} differs from the published range check session", file=sys.stderr)
        return 1
    print(f"{FORECAST.relative_to(ROOT)} matches the published range check session: 12 predictions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
