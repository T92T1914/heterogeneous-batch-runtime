"""tools/report_range_check.py: the miss rule, the reason rule and the refusal of changed samples, on
sessions these tests build from the protocol's own plan. No number here is a measurement."""
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = load("report_range_check", ROOT / "tools" / "report_range_check.py")
runner = report.run_range_check
PROTOCOL = runner.protocol_document()
FORECAST = json.loads(runner.FORECAST.read_text(encoding="utf-8"), parse_float=Fraction)


def predicted_ns(build, condition, side, step):
    found = [p["predicted_ms"] for p in FORECAST["predictions"]
             if (p["build"], p["condition"], p["side"], p["step"]) == (build, condition, side, step)]
    assert len(found) == 1
    return int(found[0] * 10 ** 6)


def session_rows(times=predicted_ns):
    """One whole session whose every sample of a set takes the same time, given by times."""
    return [{"block": str(block), "build": build, "condition": condition, "side": str(side), "iteration": str(iteration),
             "selected": str(selected), "finite_ns": str(times(build, condition, side, "finite")),
             "range_ns": str(times(build, condition, side, "range"))}
            for block, build in enumerate(PROTOCOL["blocks"])
            for condition, side, iteration, selected in runner.plan(PROTOCOL)]


def analyse(times=predicted_ns):
    return report.analyse({"receipt": {}, "protocol": PROTOCOL, "forecast": FORECAST, "rows": session_rows(times)})


def reasons(numbers):
    return {(e["build"], e["condition"], e["side"], e["step"]): e["reason"] for e in numbers["entries"] if e["miss"]}


def test_a_session_equal_to_its_forecast_misses_nothing_and_is_faster():
    numbers = analyse()
    assert reasons(numbers) == {} and numbers["faster"] is True
    assert all(e["error"] == 0 for e in numbers["entries"])


def test_the_miss_line_is_a_quarter_of_the_prediction_and_a_value_on_it_is_within():
    assert not report.missed(Fraction(125), Fraction(100)) and not report.missed(Fraction(75), Fraction(100))
    assert report.missed(Fraction(126), Fraction(100)) and report.missed(Fraction(74), Fraction(100))


def test_a_miss_the_build_before_the_change_shares_is_the_session():
    # Everything at 1024 takes twice its prediction, so the forecast's rule on this session's own medians holds.
    numbers = analyse(lambda b, c, side, step: predicted_ns(b, c, side, step) * (2 if side == 1024 else 1))
    found = reasons(numbers)
    assert len(found) == 8 and set(found.values()) == {"session"} and {key[2] for key in found} == {1024}


def test_a_miss_of_the_change_alone_is_not_explained():
    def times(build, condition, side, step):
        return predicted_ns(build, condition, side, step) // (4 if (build, step) == ("after", "range") and side == 256 else 1)
    assert reasons(analyse(times)) == {("after", "plain", 256, "range"): "not explained",
                                       ("after", "fallback", 256, "range"): "not explained"}


def test_a_miss_with_both_values_under_a_microsecond_says_so():
    small = json.loads(json.dumps(FORECAST, default=str))
    for p in small["predictions"]:
        p["predicted_ms"] = Fraction(p["predicted_ms"])
        if (p["build"], p["condition"], p["side"], p["step"]) == ("after", "plain", 32, "range"):
            p["predicted_ms"] = Fraction("0.0009")

    def times(build, condition, side, step):
        return 200 if (build, condition, side, step) == ("after", "plain", 32, "range") else predicted_ns(build, condition, side, step)
    numbers = report.analyse({"receipt": {}, "protocol": PROTOCOL, "forecast": small, "rows": session_rows(times)})
    assert reasons(numbers) == {("after", "plain", 32, "range"): "under 1 us"}


def test_one_size_that_is_not_faster_makes_the_answer_no():
    def times(build, condition, side, step):
        return predicted_ns("before" if side == 32 else build, condition, side, step)
    assert analyse(times)["faster"] is False


def test_the_first_iteration_of_every_block_is_left_out():
    rows = session_rows()
    for row in rows:
        if row["iteration"] == "0":
            row["range_ns"] = "999999999"
    numbers = report.analyse({"receipt": {}, "protocol": PROTOCOL, "forecast": FORECAST, "rows": rows})
    assert reasons(numbers) == {}


@pytest.fixture
def kept(tmp_path):
    """A copy of the protocol and forecast beside a session these tests made, with a receipt that vouches for it."""
    evidence = tmp_path / "docs" / "evidence"
    evidence.mkdir(parents=True)
    shutil.copy(runner.PROTOCOL, tmp_path / "docs")
    shutil.copy(runner.FORECAST, evidence)
    lines = [",".join(runner.EVIDENCE_COLUMNS)] + [",".join(r[c] for c in runner.EVIDENCE_COLUMNS) for r in session_rows()]
    data = ("\n".join(lines) + "\n").encode("utf-8")
    (tmp_path / report.SAMPLES).write_bytes(data)
    receipt = {"status": "passed", "protocol_sha256": runner.sha256(runner.lf_bytes(runner.PROTOCOL)),
               "forecast_sha256": runner.sha256(runner.lf_bytes(runner.FORECAST)), "csv_sha256": runner.sha256(data)}
    (tmp_path / report.RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")
    return tmp_path


def rewrite(root, change, vouch):
    """Change the samples, and with vouch give the receipt their new hash, so only the later checks can refuse."""
    data = change((root / report.SAMPLES).read_bytes())
    (root / report.SAMPLES).write_bytes(data)
    if vouch:
        receipt = json.loads((root / report.RECEIPT).read_text(encoding="utf-8"))
        receipt["csv_sha256"] = runner.sha256(data)
        (root / report.RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")


def test_the_copy_loads_with_either_line_ending(kept):
    assert len(report.load(kept)["rows"]) == 1008
    rewrite(kept, lambda data: data.replace(b"\n", b"\r\n"), vouch=False)
    assert len(report.load(kept)["rows"]) == 1008


@pytest.mark.parametrize("change, vouch, message", [
    (lambda d: d.replace(b",1700,", b",1600,", 1), False, "retained samples changed"),
    (lambda d: b"\n".join(d.split(b"\n")[:-2]) + b"\n", True, "do not follow the protocol's plan"),
    (lambda d: d.replace(b"\n0,before,", b"\n0,after,", 1), True, "do not follow the protocol's plan"),
    (lambda d: d.replace(b",1700,", b",-1700,", 1), True, "negative"),
])
def test_changed_samples_are_refused(kept, change, vouch, message):
    before = (kept / report.SAMPLES).read_bytes()
    rewrite(kept, change, vouch)
    assert (kept / report.SAMPLES).read_bytes() != before
    with pytest.raises(SystemExit, match=message):
        report.load(kept)


@pytest.mark.parametrize("name, message", [("docs/range-check-protocol.json", "protocol changed"),
                                           ("docs/evidence/range-check-forecast.json", "forecast changed")])
def test_a_changed_protocol_or_forecast_is_refused(kept, name, message):
    path = kept / name
    path.write_text(path.read_text(encoding="utf-8").replace("0.25", "0.26").replace("21,", "22,"), encoding="utf-8")
    with pytest.raises(SystemExit, match=message):
        report.load(kept)


def test_a_failed_session_is_refused(kept):
    receipt = json.loads((kept / report.RECEIPT).read_text(encoding="utf-8"))
    receipt["status"] = "failed"
    (kept / report.RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(SystemExit, match="did not pass"):
        report.load(kept)
