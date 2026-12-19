"""Write the predictions of docs/range-check-protocol.json from the published split session.

Every prediction comes from the retained split probe session of December 16, 2026, which
tools/report_cuda_split.py checks against its receipt before anything is read. Its wait
build read the clock after the finite check of masked reduce and again after the range
check, so docs/cuda-split-results.md gives both steps at every size. Each prediction is a
median of warm samples in milliseconds, and the protocol counts it as a miss when it lies
more than 25 percent of the prediction from the measured median.

Check finite is the same code in both builds and is predicted as the published check
finite. The range check before the change, on either input, is the loop the split session
timed and is predicted as the published range check. After the change the plain input
passes the bound, so only the first pass runs. It reads the same values as check finite
and the mask beside them, with one comparison each and no addition carried from one
element to the next, so it is predicted to cost what check finite costs. The fallback
input fails the bound in its last block, so the pass reads everything and the loop runs
after it, and the prediction is check finite plus the range check.

Run with --write to write the file and with no argument to check it. Nothing here
measures anything.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import report_cuda_split  # noqa: E402

FORECAST = ROOT / "docs" / "evidence" / "range-check-forecast.json"
SIDES = (32, 256, 1024)
BUILDS = ("before", "after")
CONDITIONS = ("plain", "fallback")
STEPS = ("finite", "range")
RULES = {
    ("before", "plain", "finite"): "check finite",
    ("before", "fallback", "finite"): "check finite",
    ("after", "plain", "finite"): "check finite",
    ("after", "fallback", "finite"): "check finite",
    ("before", "plain", "range"): "range check",
    ("before", "fallback", "range"): "range check",
    ("after", "plain", "range"): "check finite",
    ("after", "fallback", "range"): "check finite plus range check",
}


def published(root=ROOT):
    """The wait build's check finite and range check medians in milliseconds, by side."""
    data = report_cuda_split.load(root)
    check = report_cuda_split.analyse(data)["check"]
    return data["receipt"], {side: check[("wait", side)] for side in SIDES}


def predicted(rule, medians):
    if rule == "check finite":
        return medians["finite"]
    if rule == "range check":
        return medians["range"]
    # Both medians are whole nanoseconds or halves of one, so seven decimals of a millisecond hold the sum exactly.
    return round(medians["finite"] + medians["range"], 7)


def forecast(root=ROOT):
    receipt, medians = published(root)
    predictions = [{"build": build, "condition": condition, "side": side, "step": step,
                    "predicted_ms": predicted(RULES[(build, condition, step)], medians[side]),
                    "from": RULES[(build, condition, step)]}
                   for build in BUILDS for condition in CONDITIONS for side in SIDES for step in STEPS]
    document = {
        "schema_version": 1,
        "target": "docs/range-check-protocol.json",
        "written_before": "the first sample of that session. The commit that adds this file is older than the session, "
                          "which the session's receipt records by revision",
        "predicts": "the median of the warm samples of check finite or the range check on the host clock, for one build, "
                    "input and size, in milliseconds",
        "miss_line": 0.25,
        "source_session": {
            "page": "docs/cuda-split-results.md",
            "build": "wait",
            "receipt": "docs/evidence/cuda-split-execution.json",
            "source": receipt["source"],
            "protocol_commit": receipt["protocol_commit"],
            "steps_sha256": receipt["steps_sha256"],
        },
        "published_ms": {str(side): {"check finite": medians[side]["finite"], "range check": medians[side]["range"]}
                         for side in SIDES},
        "rules": {
            "check finite": "the published check finite of the wait build at the same size, the same loop over the same values",
            "range check": "the published range check of the wait build at the same size, the loop the split session timed",
            "check finite plus range check": "the sum of those two, because the first pass reads every block and the loop "
                                             "then runs as before",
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
        print(f"{FORECAST.relative_to(ROOT)} differs from the published split session", file=sys.stderr)
        return 1
    print(f"{FORECAST.relative_to(ROOT)} matches the published split session: 24 predictions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
