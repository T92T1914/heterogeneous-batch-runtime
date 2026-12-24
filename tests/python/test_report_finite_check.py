"""tools/report_finite_check.py: the miss rule, the reason rules and the refusal of changed samples, on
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


report = load("report_finite_check", ROOT / "tools" / "report_finite_check.py")
runner = report.run_finite_check
PROTOCOL = runner.protocol_document()
FORECAST = json.loads(runner.FORECAST.read_text(encoding="utf-8"), parse_float=Fraction)
PREDICTED = {(p["build"], p["side"], p["step"]): int(p["predicted_ms"] * 10 ** 6) for p in FORECAST["predictions"]}


def predicted_ns(build, side, step):
    """The prediction in whole nanoseconds. Only the scaled ones lose a fraction of one, far under any limit here."""
    return PREDICTED[(build, side, step)]


def session_rows(times=predicted_ns):
    """One whole session whose every sample of a set takes the same time. A rejected check takes 2000 ns."""
    return [{"block": str(block), "build": build, "condition": condition, "side": str(side), "iteration": str(iteration),
             "finite_ns": str(times(build, side, "finite") if condition == "plain" else 2000),
             "range_ns": str(times(build, side, "range")) if condition == "plain" else ""}
            for block, build in enumerate(PROTOCOL["blocks"]) for condition, side, iteration in runner.plan(PROTOCOL)]


def analyse(times=predicted_ns, step=100, rows=None):
    receipt = {"blocks": [{"clock_step_ns": float(step)} for _ in PROTOCOL["blocks"]]}
    return report.analyse({"receipt": receipt, "protocol": PROTOCOL, "forecast": FORECAST, "rows": rows or session_rows(times)})


def reasons(numbers):
    return {(e["build"], e["side"], e["step"]): e["reason"] for e in numbers["entries"] if e["miss"]}


def scaled(factors):
    return lambda build, side, step: int(predicted_ns(build, side, step) * factors.get((build, side, step), 1))


def test_a_session_equal_to_its_forecast_misses_nothing_and_is_faster():
    numbers = analyse()
    assert reasons(numbers) == {} and numbers["faster"] is True
    assert len(numbers["summary"]) == 2 * 3 * 3


def test_a_miss_the_build_before_the_change_shares_is_the_session():
    numbers = analyse(lambda b, side, step: predicted_ns(b, side, step) * (2 if side == 1024 else 1))
    assert reasons(numbers) == {(b, 1024, step): "session" for b in ("before", "after") for step in ("finite", "range")}


def test_a_miss_of_the_change_alone_is_not_explained():
    found = reasons(analyse(scaled({("after", 1024, "finite"): Fraction(13, 10), ("after", 256, "finite"): Fraction(1, 2)})))
    assert found == {("after", 1024, "finite"): "not explained", ("after", 256, "finite"): "not explained"}


def test_a_miss_under_one_step_of_the_clock_is_the_clock():
    # The prediction at 32 is about 177 ns. A reading of 100 ns is 77 ns away, and 300 ns is more than a step away.
    def at_32(value):
        return lambda b, side, step: value if (b, side, step) == ("after", 32, "finite") else predicted_ns(b, side, step)
    assert reasons(analyse(at_32(100))) == {("after", 32, "finite"): "clock step"}
    assert reasons(analyse(at_32(300))) == {("after", 32, "finite"): "not explained"}
    assert reasons(analyse(at_32(100), step=50)) == {("after", 32, "finite"): "not explained"}


def test_a_miss_of_exactly_one_step_is_not_the_clock():
    # 600 ns are predicted for the range check at 32, so 400 ns is two steps of 100 ns away and one of 200 ns.
    times = scaled({("after", 32, "range"): Fraction(2, 3)})
    assert reasons(analyse(times, step=200)) == {("after", 32, "range"): "not explained"}
    assert reasons(analyse(times, step=201)) == {("after", 32, "range"): "clock step"}


def test_a_small_shift_of_the_build_before_the_change_does_not_carry_a_miss():
    # The range check before the change moved by 1 percent, so the rule lands within 25 percent of a miss of 26.
    times = scaled({("before", 1024, "range"): Fraction(101, 100), ("after", 1024, "finite"): Fraction(126, 100)})
    numbers = analyse(times)
    entry = next(e for e in numbers["entries"] if e["miss"])
    assert not report.missed(entry["measured"], entry["session_rule"])
    assert reasons(numbers) == {("after", 1024, "finite"): "not explained"}


def test_the_miss_line_is_exact_and_a_value_on_it_is_within():
    assert reasons(analyse(scaled({("after", 1024, "range"): Fraction(5, 4)}))) == {}
    over = analyse(lambda b, side, step: predicted_ns(b, side, step) * 5 // 4 + 1
                   if (b, side, step) == ("after", 1024, "range") else predicted_ns(b, side, step))
    assert reasons(over) == {("after", 1024, "range"): "not explained"}


def test_one_size_that_is_not_faster_makes_the_answer_no():
    numbers = analyse(lambda b, side, step: predicted_ns("before" if side == 32 else b, side, step))
    assert numbers["faster"] is False and report.answers(numbers).startswith("faster by the protocol's rule: no")


def test_blocks_with_different_clock_steps_are_refused():
    receipt = {"blocks": [{"clock_step_ns": 100.0}, {"clock_step_ns": 200.0}]}
    with pytest.raises(SystemExit, match="different clock steps"):
        report.analyse({"receipt": receipt, "protocol": PROTOCOL, "forecast": FORECAST, "rows": session_rows()})


def test_a_missing_warm_sample_is_refused():
    rows = [r for r in session_rows() if (r["block"], r["condition"], r["side"], r["iteration"]) != ("0", "rejected", "32", "20")]
    with pytest.raises(SystemExit, match="expected 80 warm samples"):
        analyse(rows=rows)


def test_the_answers_give_the_verdict_and_every_miss():
    text = report.answers(analyse())
    assert text.startswith("faster by the protocol's rule: yes") and "12 predictions: 12 within 25%" in text and "missed" not in text
    text = report.answers(analyse(scaled({("after", 1024, "finite"): 2})))
    assert text.count("  missed after 1024 finite") == 1 and "11 within 25%, 0 clock step, 0 session, 1 not explained" in text


@pytest.fixture
def kept(tmp_path):
    """A copy of the protocol and forecast beside a session these tests made, with a receipt that vouches for it."""
    (tmp_path / "docs" / "evidence").mkdir(parents=True)
    for key in ("protocol_blob", "forecast_blob"):
        shutil.copy(ROOT / runner.SHARED[key], tmp_path / runner.SHARED[key])
    lines = [",".join(runner.EVIDENCE_COLUMNS)] + [",".join(r[c] for c in runner.EVIDENCE_COLUMNS) for r in session_rows()]
    data = ("\n".join(lines) + "\n").encode("utf-8")
    (tmp_path / report.SAMPLES).write_bytes(data)
    receipt = {"status": "passed", "evidence_name": "finite-check", "desktop_load_confirmed": True,
               "builds": {name: {"header_blob": PROTOCOL["builds"][name]["header_blob"]} for name in ("before", "after")},
               "blocks": [{"block": i, "build": b, "exit_code": 0, "timed": runner.TIMED[b], "clock_step_ns": 100.0}
                          for i, b in enumerate(PROTOCOL["blocks"])],
               "protocol_sha256": runner.common.sha256(runner.common.lf_bytes(runner.PROTOCOL)),
               "forecast_sha256": runner.common.sha256(runner.common.lf_bytes(runner.FORECAST)),
               "csv_sha256": runner.common.sha256(data)}
    (tmp_path / report.RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")
    return tmp_path


def change_receipt(root, change):
    receipt = json.loads((root / report.RECEIPT).read_text(encoding="utf-8"))
    change(receipt)
    (root / report.RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")


def test_the_copy_loads_with_either_line_ending(kept):
    assert len(report.load(kept)["rows"]) == 1008 and reasons(report.analyse(report.load(kept))) == {}
    path = kept / report.SAMPLES
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert len(report.load(kept)["rows"]) == 1008


@pytest.mark.parametrize("change, vouch, message", [
    (lambda d: d.replace(b",1800,", b",1700,", 1), False, "retained samples changed"),
    (lambda d: b"\n".join(d.split(b"\n")[:-2]) + b"\n", True, "do not follow the protocol's plan"),
    (lambda d: d.replace(b"\n0,before,", b"\n0,after,", 1), True, "do not follow the protocol's plan"),
    (lambda d: d.replace(b",1800,", b",-1800,", 1), True, "not a whole number"),
    (lambda d: d.replace(b",2000,\n", b",2000,1\n", 1), True, "not a whole number"),
])
def test_changed_samples_are_refused(kept, change, vouch, message):
    before = (kept / report.SAMPLES).read_bytes()
    after = change(before)
    assert after != before
    (kept / report.SAMPLES).write_bytes(after)
    if vouch:
        change_receipt(kept, lambda r: r.update(csv_sha256=runner.common.sha256(after)))
    with pytest.raises(SystemExit, match=message):
        report.load(kept)


@pytest.mark.parametrize("key, message", [("protocol_blob", "protocol changed"), ("forecast_blob", "forecast changed")])
def test_a_changed_protocol_or_forecast_is_refused(kept, key, message):
    path = kept / runner.SHARED[key]
    path.write_text(path.read_text(encoding="utf-8").replace('"schema_version": 1', '"schema_version": 2'), encoding="utf-8")
    with pytest.raises(SystemExit, match=message):
        report.load(kept)


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(status="failed"), "did not pass"),
    (lambda r: r.update(interrupted="KeyboardInterrupt"), "did not pass"),
    (lambda r: r.update(desktop_load_confirmed=False), "did not pass"),
    (lambda r: r.update(evidence_name="another"), "another session"),
    (lambda r: r["builds"]["after"].update(header_blob=None), "another header"),
    (lambda r: r["blocks"].pop(), "a block"),
    (lambda r: r["blocks"][3].update(exit_code=1), "a block"),
    (lambda r: r["blocks"][3].update(problem="exit code 1"), "a block"),
    (lambda r: r["blocks"][3].update(timed="header"), "a block"),
])
def test_a_receipt_that_does_not_vouch_for_a_whole_session_is_refused(kept, change, message):
    change_receipt(kept, change)
    with pytest.raises(SystemExit, match=message):
        report.load(kept)
