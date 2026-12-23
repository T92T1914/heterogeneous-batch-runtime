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
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    print(answers(analyse(load())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
