"""The rules of tools/report_complete_call.py on made up sessions whose answers are known beforehand."""
from fractions import Fraction
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = load("report_complete_call", ROOT / "tools" / "report_complete_call.py")
runner, forecasts = report.runner, report.forecasts
PROTOCOL = runner.protocol_document()
FORECAST = json.loads((ROOT / runner.FORECAST).read_text(encoding="utf-8"), parse_float=Fraction)
STEP = Fraction(1, 10000)
CONDITIONS = runner.run_cuda_gen4.conditions()
MASKED = ("masked_reduce", 1024, "uniform", "cuda_baseline")
UPLOADS = "0.001,0.001,0.001"


def forecast_ns(build, condition):
    return next(int(p["predicted_ms"] * 10 ** 6) for p in FORECAST["predictions"] if p["build"] == build
                and (p["workload"], p["side"], p["distribution"], p["backend"]) == condition)


def basis_ns(condition, name):
    return next(int(p["basis_ms"][name] * 10 ** 6) for p in FORECAST["predictions"] if "basis_ms" in p
                and (p["workload"], p["side"]) == condition[:2])


def call_rows(change=lambda build, condition, ns: ns, spread=0):
    """Every call of a session at the forecast's own medians, changed by one function, in the benchmark's order."""
    rows = []
    for index, build in enumerate(PROTOCOL["blocks"]):
        for condition in CONDITIONS:
            middle = change(build, condition, forecast_ns(build, condition))
            for iteration in range(PROTOCOL["iterations"]):
                # Iteration 0 is far off, so a rule that counted it would show. The rest lie around the middle.
                ns = 10 ** 9 if iteration == 0 else middle + spread * (iteration - 3)
                rows.append(dict(zip(runner.CALL_COLUMNS, [str(index), build, *map(str, condition), str(iteration), *UPLOADS.split(","),
                                                           repr(ns / 10 ** 6), "1.0"])))
    return rows


def check_rows(factor=1):
    """The host checks of a session, at the medians the forecast took them from."""
    rows = []
    for index, build in enumerate(PROTOCOL["blocks"]):
        name = "published check input" if build == "before" else "published new checks"
        for side in PROTOCOL["square_sides"]:
            both = basis_ns(("masked_reduce", side), name)
            finite = basis_ns(("stencil3x3", side), name)
            for condition in PROTOCOL["builds"][build]["check_inputs"]:
                for iteration in range(PROTOCOL["check_iterations"]):
                    value = 10 ** 9 if iteration == 0 or condition != "plain" else None
                    rows.append({"block": str(index), "build": build, "condition": condition, "side": str(side), "iteration": str(iteration),
                                 "finite_ns": str(value or finite * factor),
                                 "range_ns": "" if condition == "rejected" else str(value or (both - finite) * factor)})
    return rows


def analyse(calls=None, checks=None):
    return report.analyse(PROTOCOL, FORECAST, call_rows() if calls is None else calls, check_rows() if checks is None else checks, STEP)


def condition_of(numbers, condition):
    return next(c for c in numbers["conditions"] if (c["workload"], c["side"], c["distribution"], c["backend"]) == condition)


def entry_of(numbers, build, condition):
    return next(e for e in numbers["entries"] if e["build"] == build and e["condition"] == condition)


def values(lower, median, upper):
    return {"count": 80, "lower": Fraction(lower), "median": Fraction(median), "upper": Fraction(upper)}


def test_a_session_at_the_forecast_misses_nothing_and_every_checked_call_is_faster():
    numbers = analyse()
    assert len(numbers["entries"]) == 60 and not any(e["miss"] for e in numbers["entries"])
    assert {c["verdict"] for c in numbers["conditions"] if "verdict" in c} == {"faster"}
    assert all("verdict" not in c and c["move"] == 0 for c in numbers["conditions"] if c["workload"] == "tile_histogram")
    assert all(c["before"]["count"] == c["after"]["count"] == 80 for c in numbers["conditions"])
    assert {o["verdict"] for o in numbers["orders"]} == {"held"}
    assert all({b: o[b] for b in ("before", "after")} == o["expected"] for o in numbers["orders"])


def test_the_share_is_the_check_time_over_the_call():
    shares = analyse()["shares"]
    for build, name in (("before", "published check input"), ("after", "published new checks")):
        assert shares[(build, "masked_reduce", 1024, "cuda_baseline")] == Fraction(basis_ns(MASKED, name), forecast_ns(build, MASKED))
    assert len(shares) == 2 * 2 * 3 * 2 and not any("tile_histogram" in key for key in shares)


def test_a_share_of_100_percent_or_more_is_not_given():
    def change(build, condition, ns):
        return basis_ns(MASKED, "published check input") if (build, condition) == ("before", MASKED) else ns
    numbers = analyse(call_rows(change))
    assert numbers["shares"][("before", "masked_reduce", 1024, "cuda_baseline")] == 1
    text = report.answers(numbers)
    assert ("before masked_reduce 1024 cuda_baseline: the session cannot give it, "
            "4,239.0 us of checks beside a call of 4,239.0 us") in text
    assert text.count("cannot give it") == 1


@pytest.mark.parametrize("before, after, expected", [
    ((9, 10, 11), (5, 6, 7), "faster"), ((5, 6, 7), (9, 10, 11), "slower"),
    ((9, 10, 11), (7, 8, 9), "not apart"), ((9, 10, 11), (5, 8, 10), "not apart"), ((9, 10, 11), (9, 10, 11), "not apart"),
])
def test_faster_needs_middle_halves_that_do_not_meet(before, after, expected):
    assert report.direction(values(*before), values(*after)) == expected


def test_a_control_that_moves_as_much_leaves_the_condition_open():
    faster = condition_of(analyse(), MASKED)["move"]
    control = ("tile_histogram", 1024, "single_bin", "cuda_shared")

    def moved(share):
        def change(build, condition, ns):
            return round(ns * (1 - share)) if (build, condition) == ("after", control) else ns
        return analyse(call_rows(change))
    less, more = moved(float(faster) - 0.05), moved(float(faster) + 0.05)
    assert condition_of(less, MASKED)["verdict"] == "faster"
    assert condition_of(more, MASKED)["direction"] == "faster" and condition_of(more, MASKED)["verdict"] == "cannot tell"
    # The control of a CPU call is the CPU histogram, and the control of one size says nothing about another.
    assert condition_of(more, (*MASKED[:3], "cpu_optimized_2"))["verdict"] == "faster"
    assert condition_of(more, ("masked_reduce", 256, "uniform", "cuda_baseline"))["verdict"] == "faster"


def test_a_control_that_moves_exactly_as_much_leaves_the_condition_open():
    calls = {(build, *c): values(1, 1, 1) for build in ("before", "after") for c in CONDITIONS}
    for condition in (MASKED, ("tile_histogram", 1024, "uniform", "cuda_baseline")):
        calls[("before", *condition)], calls[("after", *condition)] = values(100, 100, 100), values(75, 75, 75)
    found = next(c for c in report.conditions(calls) if (c["workload"], c["side"], c["backend"]) == ("masked_reduce", 1024, "cuda_baseline"))
    assert found["move"] == found["control_move"] == Fraction(1, 4) and found["verdict"] == "cannot tell"


@pytest.mark.parametrize("cpu, cuda, expected", [((1, 2, 3), (4, 5, 6), "CPU"), ((4, 5, 6), (1, 2, 3), "CUDA"),
                                                 ((1, 2, 3), (3, 4, 5), "level"), ((1, 9, 10), (2, 3, 4), "level")])
def test_one_side_is_ahead_only_when_the_middle_halves_lie_apart(cpu, cuda, expected):
    assert report.ahead(values(*cpu), values(*cuda)) == expected


@pytest.mark.parametrize("before, after, expected", [("CPU", "CPU", "held"), ("CPU", "CUDA", "changed"), ("level", "CUDA", "cannot tell"),
                                                     ("CPU", "level", "cannot tell"), ("level", "level", "cannot tell")])
def test_the_order_needs_one_side_ahead_in_both_builds(before, after, expected):
    assert report.order_verdict(before, after) == expected


@pytest.mark.parametrize("expected, found, verdict", [("CPU", "CPU", "right"), ("CUDA", "CPU", "wrong"), ("CUDA", "level", "open")])
def test_the_expected_backend_is_right_wrong_or_open(expected, found, verdict):
    assert report.expectation(expected, found) == verdict


def test_an_order_that_held_can_still_show_the_forecast_wrong():
    stencil = ("stencil3x3", 1024, "uniform", "cuda_baseline")
    numbers = analyse(call_rows(lambda build, condition, ns: 2 * ns if condition == stencil else ns))
    order = next(o for o in numbers["orders"] if o["condition"] == stencil)
    assert order["verdict"] == "held" and order["forecast"] == {"before": "wrong", "after": "wrong"}
    assert "CPU ahead before, CPU after, held, the forecast is wrong before and wrong after" in report.answers(numbers)


@pytest.mark.parametrize("measured, predicted, session_rule, expected", [
    (125, 100, 125, ""), (75, 100, 75, ""), (126, 100, 126, "session"),
    # Less than one clock step away counts before the session does.
    (Fraction(3, 2), 1, Fraction(3, 2), "clock step"),
    # The rule's value has to lie within 25 percent and closer than half the distance of the prediction.
    (200, 100, 151, "not explained"), (200, 100, 161, "session"), (200, 150, 175, "not explained"), (200, 150, 176, "session"),
    (200, 100, 100, "not explained"),
    # The 25 percent is taken of the rule's value, so a gap of 22 percent of the measurement can still be too wide.
    (1000, 1455, 780, "not explained"), (1000, 1455, 801, "session"),
    # Checks timed alone can take longer than the call, which leaves the rule at or below zero.
    (1000, 1455, 0, "not explained"), (1000, 1455, -200, "not explained"),
])
def test_a_miss_gets_the_first_reason_that_applies(measured, predicted, session_rule, expected):
    assert report.miss_reason(Fraction(measured), Fraction(predicted), Fraction(session_rule), Fraction(1)) == expected


def test_a_session_whose_calls_and_checks_all_run_slower_carries_its_misses():
    slower = analyse(call_rows(lambda build, condition, ns: 2 * ns), check_rows(2))
    assert {e["reason"] for e in slower["entries"]} <= {"session", "clock step"} and all(e["miss"] for e in slower["entries"])


def test_a_gain_that_never_shows_is_a_miss_not_explained():
    same = analyse(call_rows(lambda build, condition, ns: forecast_ns("before", condition)))
    entry = entry_of(same, "after", MASKED)
    assert entry["reason"] == "not explained" and entry_of(same, "before", MASKED)["reason"] == ""
    assert condition_of(same, MASKED)["direction"] == "not apart" and condition_of(same, MASKED)["verdict"] == "cannot tell"


def test_an_order_that_turns_is_reported_against_the_forecast():
    def change(build, condition, ns):
        return ns // 4 if (build, condition) == ("after", MASKED) else ns
    order = next(o for o in analyse(call_rows(change))["orders"] if o["condition"] == MASKED)
    assert (order["before"], order["after"], order["verdict"]) == ("CPU", "CUDA", "changed") and order["expected"]["after"] == "CPU"


def test_missing_rows_or_predictions_are_refused():
    with pytest.raises(SystemExit, match="warm calls"):
        analyse(call_rows()[:-1])
    with pytest.raises(SystemExit, match="warm samples"):
        analyse(checks=check_rows()[126:])
    with pytest.raises(SystemExit, match="one prediction for every build and condition"):
        report.analyse(PROTOCOL, {**FORECAST, "predictions": FORECAST["predictions"][:-1]}, call_rows(), check_rows(), STEP)


def test_the_answers_name_every_question():
    text = report.answers(analyse())
    assert text.count("\n") == 30 + 24 + 18 + 3 and "60 predictions: 60 within 25%, 0 clock step, 0 session, 0 not explained" in text
    assert "masked_reduce 1024 uniform cuda_baseline: 5,889.1 us to 2,230.6 us, -62.1%, control 0.0%, faster" in text


@pytest.fixture
def kept(tmp_path):
    """The files of a session that passed, under a root of their own."""
    evidence = tmp_path / "docs" / "evidence"
    evidence.mkdir(parents=True)
    for path in (runner.PROTOCOL, runner.FORECAST):
        (tmp_path / path).write_bytes((ROOT / path).read_bytes())
    readings = [dict(zip(runner.LINK_COLUMNS, [phase, block, "0.0", "2026/12/26 08:00:00.000", "4", "4", "4", "5", "16", "16", "9", "6100"]))
                for phase, block in (("before", ""), *(("during", str(i)) for i in range(len(PROTOCOL["blocks"]))), ("after", ""))]
    texts = {"calls": runner.csv_text(runner.CALL_COLUMNS, call_rows()), "checks": runner.csv_text(runner.CHECK_COLUMNS, check_rows()),
             "link": runner.csv_text(runner.LINK_COLUMNS, readings)}
    for key, text in texts.items():
        (evidence / f"complete-call-{key}.csv").write_text(text, encoding="utf-8", newline="\n")
    sha = report.common.sha256
    receipt = {"status": "passed", "problems": [], "desktop_load_confirmed": True,
               "protocol_sha256": sha(report.common.lf_bytes(tmp_path / runner.PROTOCOL)),
               "forecast_sha256": sha(report.common.lf_bytes(tmp_path / runner.FORECAST)),
               **{f"{key}_sha256": sha(text.encode("utf-8")) for key, text in texts.items()},
               "builds": {b: {"commit": PROTOCOL["builds"]["before"]["commit"], "sources": PROTOCOL["builds"][b]["sources"]} for b in runner.BUILDS},
               "blocks": [{"block": i, "build": b, "call": {"exit_code": 0}, "check": {"exit_code": 0, "clock_step_ns": 100.0}}
                          for i, b in enumerate(PROTOCOL["blocks"])]}
    path = evidence / "complete-call-execution.json"

    def write(**changes):
        path.write_text(json.dumps({**receipt, **changes}), encoding="utf-8")
        return tmp_path
    write()
    return {"root": tmp_path, "receipt": receipt, "write": write, "evidence": evidence}


def test_a_kept_session_loads_and_gives_its_answers(kept):
    data = report.load(kept["root"])
    numbers = report.analyse(data["protocol"], data["forecast"], data["calls"], data["checks"], report.clock_step_ms(data["receipt"]))
    assert not any(e["miss"] for e in numbers["entries"]) and report.clock_step_ms(data["receipt"]) == STEP


def test_a_kept_session_is_refused_when_its_receipt_does_not_vouch_for_it(kept):
    receipt = kept["receipt"]
    for changes, message in (
            ({"status": "unqualified"}, "did not pass"), ({"problems": ["block 3: exit code 1"]}, "did not pass"),
            ({"calls_sha256": "0" * 64}, "the calls file changed"), ({"protocol_sha256": "0" * 64}, "the protocol file changed"),
            ({"forecast_sha256": "0" * 64}, "the forecast file changed"),
            ({"blocks": receipt["blocks"][:-1]}, "a block of the session did not pass"),
            ({"builds": {**receipt["builds"], "after": {"commit": "c" * 40, "sources": {}}}}, "other sources"),
            ({"builds": {**receipt["builds"], "before": {**receipt["builds"]["before"], "commit": "d" * 40}}}, "not at the commit")):
        with pytest.raises(SystemExit, match=message):
            report.load(kept["write"](**changes))


@pytest.mark.parametrize("key, old, new, message", [
    ("calls", "0,before,masked_reduce,32", "0,after,masked_reduce,32", "blocks in order"),
    ("calls", "masked_reduce,32,uniform,cpu_optimized_2,1", "masked_reduce,32,uniform,cpu_optimized_2,2", "not the benchmark's output"),
    ("checks", "0,before,plain,32,1", "0,before,plain,32,2", "the protocol's plan"),
    ("checks", "0,before,plain,32,1,1600", "0,before,plain,32,1,1600.5", "not a whole number"),
    ("link", "during,0,0.0,2026/12/26 08:00:00.000,4", "during,0,0.0,2026/12/26 08:00:00.000,3", "generation 3"),
    ("link", "during,7,0.0,2026/12/26 08:00:00.000,4", "during,7,0.0,2026/12/26 08:00:00.000,1", "block 7 showed"),
    ("link", "during,7,0.0", "during,,0.0", "block 7 showed"),
])
def test_a_changed_row_is_refused_even_with_a_matching_hash(kept, key, old, new, message):
    path = kept["evidence"] / f"complete-call-{key}.csv"
    text = path.read_text(encoding="utf-8")
    assert old in text
    changed = text.replace(old, new, 1)
    path.write_text(changed, encoding="utf-8", newline="\n")
    root = kept["write"](**{f"{key}_sha256": report.common.sha256(changed.encode("utf-8"))})
    with pytest.raises(SystemExit, match=message):
        report.load(root)


def test_a_kept_link_reading_between_the_calls_decides_nothing(kept):
    path = kept["evidence"] / "complete-call-link.csv"
    text = path.read_text(encoding="utf-8")
    between = next(line for line in text.splitlines() if line.startswith("during,0,")).replace("during,0,", "during,,").replace("000,4,4,4", "000,3,4,4")
    assert "000,3,4,4" in between
    changed = text + between + "\n"
    path.write_text(changed, encoding="utf-8", newline="\n")
    assert report.load(kept["write"](link_sha256=report.common.sha256(changed.encode("utf-8"))))["link"][-1]["gen_current"] == "3"


def test_the_clock_step_is_the_largest_any_block_saw(kept):
    blocks = kept["receipt"]["blocks"]
    changed = [{**blocks[0], "check": {"exit_code": 0, "clock_step_ns": 200.0}}, *blocks[1:]]
    assert report.clock_step_ms({"blocks": changed}) == 2 * STEP
