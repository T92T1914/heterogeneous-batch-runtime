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
import csv
from collections import Counter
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


def main():
    if not (ROOT / RECEIPT).exists():
        print("no finite check session is retained yet")
        return 0
    print(answers(analyse(load())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
