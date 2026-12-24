"""tools/run_finite_check.py and tools/forecast_finite_check.py. No test here runs the benchmark."""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load("run_finite_check", ROOT / "tools" / "run_finite_check.py")
forecast = load("forecast_finite_check", ROOT / "tools" / "forecast_finite_check.py")
PROTOCOL = runner.protocol_document()
NAMED = PROTOCOL["builds"]["after"]["header_blob"]
LOOP = 'for (double value : data) if (!std::isfinite(value)) throw std::invalid_argument("input values must be finite");'


def git_blob(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def block_text(change=None, rows=None):
    lines = [",".join(runner.COLUMNS)]
    for number, (condition, side, iteration) in enumerate(rows if rows is not None else runner.plan(PROTOCOL)):
        line = [condition, str(side), str(iteration), str(100 + number), "" if condition == "rejected" else str(200 + number)]
        if change and number == change[0]:
            line = change[1](line)
        lines.append(",".join(line))
    return "\n".join(lines) + "\n"


def state(build, **overrides):
    return {"commit": "c" * 40, "header_blob": PROTOCOL["builds"][build]["header_blob"], "benchmark_blob": "b" * 40,
            "range_header_blob": "r" * 40, "protocol_blob": "p" * 40, "forecast_blob": "f" * 40, "runner_blob": "1" * 40,
            "analysis_blob": "2" * 40, "forecast_script_blob": "4" * 40, "miss_rule_blob": "5" * 40, "cmake_blob": "3" * 40,
            "dirty": "", **overrides}


def test_forecast_file_matches_its_script():
    assert forecast.FORECAST.read_text(encoding="utf-8") == forecast.forecast()
    assert forecast.main([]) == 0


def test_forecast_check_fails_on_a_changed_file(tmp_path, monkeypatch):
    changed = tmp_path / "finite-check-forecast.json"
    changed.write_text(forecast.forecast().replace("1.621", "1.622"), encoding="utf-8")
    text = forecast.forecast()
    monkeypatch.setattr(forecast, "forecast", lambda: text)
    monkeypatch.setattr(forecast, "FORECAST", changed)
    monkeypatch.setattr(forecast, "ROOT", tmp_path)
    assert forecast.main([]) == 1


def test_forecast_follows_its_rules_from_the_published_page():
    document = json.loads(forecast.forecast())
    found = {(p["build"], p["side"], p["step"]): p["predicted_ms"] for p in document["predictions"]}
    assert len(found) == len(document["predictions"]) == 12
    page = (ROOT / "docs" / "range-check-results.md").read_text(encoding="utf-8")
    plain = page[page.index("On the plain input:"):page.index("On the fallback input")]
    for side, finite, ranged in ((32, 1.80, 0.60), (256, 94.20, 27.10), (1024, 1621.00, 459.50)):
        for step, value in (("check finite", finite), ("range check", ranged)):
            row = next(line for line in plain.splitlines() if line.startswith(f"| {step} | {side} |"))
            assert row.split("|")[5].strip() == f"{value:,.2f}"
        assert found[("before", side, "finite")] == round(finite / 1000, 7)
        assert found[("before", side, "range")] == found[("after", side, "range")] == round(ranged / 1000, 7)
        assert found[("after", side, "finite")] == round(ranged / 1000 * 13 / 44, 7)


def test_protocol_plan_and_blocks():
    assert PROTOCOL["blocks"] == ["before", "after", "after", "before"] * 2
    rows = runner.plan(PROTOCOL)
    assert len(rows) == PROTOCOL["rows_per_block"] == 126
    assert rows[0] == ("plain", 32, 0) and rows[21] == ("rejected", 32, 0) and rows[-1] == ("rejected", 1024, 20)


def test_this_tree_is_one_of_the_two_the_protocol_names():
    header = ROOT / runner.HEADER
    sources = {name: " ".join((ROOT / "src" / name).read_text(encoding="utf-8").split()) for name in ("cuda.cu", "kernels.cpp", "sycl.cpp")}
    if header.exists():
        assert git_blob(header) == NAMED
        assert all("std::isfinite(value)" not in text and "detail::finite(" in text for text in sources.values())
    else:
        # The loop the benchmark copies is the one all three paths run.
        assert LOOP in sources["cuda.cu"] and LOOP in sources["sycl.cpp"] and LOOP.replace(": data", ": values") in sources["kernels.cpp"]


def test_the_benchmark_writes_the_inputs_and_columns_the_protocol_names():
    source = (ROOT / runner.BENCHMARK).read_text(encoding="utf-8")
    assert 'std::cout << "' + ",".join(runner.COLUMNS) + '\\n";' in source and LOOP in source
    assert "values[i] = static_cast<double>(i%1009)/1009 - 0.5; mask[i] = i%3 != 0;" in source
    assert "if (expect) input[0] = std::numeric_limits<double>::quiet_NaN();" in source
    assert "for (int iteration = 0; iteration < 21; ++iteration)" in source and "for (unsigned side : {32u, 256u, 1024u})" in source
    assert [line for line in source.splitlines() if line.startswith('#include "')] == [
        '#include "hbr/detail/validation.hpp"', '#include "hbr/detail/finite.hpp"']
    assert all(f'timed = "{name}"' in source for name in runner.TIMED.values())


def test_parse_block_accepts_the_plan():
    rows = runner.parse_block(block_text(), PROTOCOL)
    assert rows[0] == {"condition": "plain", "side": 32, "iteration": 0, "finite_ns": 100, "range_ns": 200}
    assert rows[21]["condition"] == "rejected" and rows[21]["range_ns"] is None and len(rows) == 126


@pytest.mark.parametrize("text, message", [
    (block_text().replace("condition,side", "case,side", 1), "unexpected header"),
    (block_text(rows=runner.plan(PROTOCOL)[:-1]), "expected 126 rows"),
    (block_text((5, lambda line: line[:2] + ["9"] + line[3:])), "the plan gives"),
    (block_text((9, lambda line: line[:4] + ["-1"])), "not a whole number"),
    (block_text((11, lambda line: line[:3] + ["1.5", line[4]])), "not a whole number"),
    (block_text((12, lambda line: line[:4] + [""])), "not a whole number"),
    (block_text((13, lambda line: line + ["0"])), "fields"),
    (block_text((30, lambda line: line[:4] + ["7"])), "on the rejected input"),
])
def test_parse_block_refuses_anything_else(text, message):
    with pytest.raises(ValueError, match=message):
        runner.parse_block(text, PROTOCOL)


def test_parse_calibration_names_the_check_the_program_times():
    text = "check finite loop\nclock read ns 21.5\nclock step ns 100\n"
    assert runner.parse_calibration(text) == {"timed": "loop", "clock_read_ns": 21.5, "clock_step_ns": 100.0}
    with pytest.raises(ValueError, match="did not name the check"):
        runner.parse_calibration(text.replace("check finite loop\n", ""))
    with pytest.raises(ValueError, match="clock calibration"):
        runner.parse_calibration("check finite loop\nclock read ns 21.5\n")


@pytest.mark.parametrize("timed, message", [("loop", None), ("header", "times the header and not the loop")])
def test_a_program_that_times_the_other_check_fails_its_block(monkeypatch, timed, message):
    stderr = f"check finite {timed}\nclock read ns 20\nclock step ns 100\n"
    monkeypatch.setattr(runner.subprocess, "run",
                        lambda *args, **kwargs: runner.subprocess.CompletedProcess(args, 0, block_text(), stderr))
    record, rows = runner.run_block("bench.exe", "before", PROTOCOL)
    assert (len(rows) == 126 and "problem" not in record) if message is None else (rows == [] and message in record["problem"])


def plain_summary(before, after):
    """A summary from warm samples given by side for each build, with a slow iteration 0 that must not count."""
    rows = []
    for build, samples in (("before", before), ("after", after)):
        for side in PROTOCOL["square_sides"]:
            for iteration, value in enumerate([10 ** 9] + samples(side)):
                rows.append({"build": build, "condition": "plain", "side": side, "iteration": iteration, "finite_ns": value,
                             "range_ns": 5})
    return runner.summarize(rows)


def test_summarize_leaves_out_iteration_zero_and_empty_fields():
    samples = [5, 1, 9, 3, 7, 2, 8]
    rows = [{"build": "after", "condition": "rejected", "side": 32, "iteration": i, "finite_ns": v, "range_ns": empty}
            for i, (v, empty) in enumerate(zip([10 ** 9] + samples, [None, ""] * 4))]
    summary = runner.summarize(rows)
    assert list(summary) == [("after", "rejected", 32, "finite")]
    value = summary[("after", "rejected", 32, "finite")]
    assert [value["count"], value["lower"], value["median"], value["upper"]] == [
        7, *statistics.quantiles(samples, n=4, method="inclusive")]


def test_faster_needs_lower_medians_everywhere_and_separate_halves_at_the_largest_size():
    def slow(side):
        return [10, 11, 12, 13]

    assert runner.faster(plain_summary(slow, lambda side: [5, 6, 7, 8]), PROTOCOL)
    # Lower medians, but the middle halves overlap at 1024.
    assert not runner.faster(plain_summary(slow, lambda side: [5, 6, 11, 12] if side == 1024 else [5, 6, 7, 8]), PROTOCOL)
    # Separate at 1024, but slower at 32, and then equal there.
    assert not runner.faster(plain_summary(slow, lambda side: [20, 21, 22, 23] if side == 32 else [5, 6, 7, 8]), PROTOCOL)
    assert not runner.faster(plain_summary(slow, lambda side: slow(side) if side == 32 else [5, 6, 7, 8]), PROTOCOL)


def test_tree_state_reads_an_absent_header_as_none():
    def read(tree, *args):
        if args[0] == "ls-tree":
            return "" if args[-1] == runner.HEADER else f"100644 blob {'d' * 40}\t{args[-1]}"
        return {"rev-parse": "c" * 40, "status": ""}[args[0]]
    found = runner.tree_state("tree", read)
    assert found["header_blob"] is None and found["dirty"] == ""
    assert {key for key, value in found.items() if value == "d" * 40} == {*runner.SHARED, "cmake_blob"}


def test_check_trees_passes_matching_trees_and_names_every_problem():
    assert runner.check_trees(state("before"), state("after"), PROTOCOL) == []
    problems = runner.check_trees(state("before", header_blob=NAMED, dirty="?? src/x"),
                                  state("after", header_blob=None, benchmark_blob="e" * 40, forecast_blob="g" * 40), PROTOCOL)
    assert len(problems) == 5
    assert problems[0].endswith("?? src/x") and "the protocol names none" in problems[1] and "is absent" in problems[2]
    assert runner.BENCHMARK in problems[3] and "forecast" in problems[4]
    missing = runner.check_trees(state("before", range_header_blob=None), state("after", range_header_blob=None), PROTOCOL)
    assert missing == [f"the two trees do not hold the same {runner.common.HEADER}"]


def test_the_wait_ends_at_the_first_quiet_run_and_a_failed_reading_breaks_one():
    limits = PROTOCOL["limits"]
    loads = iter([60, 29, 28, None, 29, 30, 10, 11, 12, 99])
    pauses = []

    def read():
        load = next(loads)
        if load is None:
            raise ValueError("no reading")
        return "cpu", load
    readings = runner.wait_until_quiet(limits, read, pauses.append)
    assert [r["load_percent"] for r in readings] == [60, 29, 28, None, 29, 30, 10, 11, 12]
    assert pauses == [limits["quiet_pause_seconds"]] * 8


def test_the_wait_gives_up_after_the_protocols_attempts():
    pauses = []
    with pytest.raises(SystemExit, match="no sample was taken"):
        runner.wait_until_quiet(PROTOCOL["limits"], lambda: ("cpu", 30), pauses.append)
    assert len(pauses) == PROTOCOL["limits"]["quiet_attempts"] - 1


@pytest.fixture
def session(tmp_path, monkeypatch):
    """A session with every git, build, load and processor call replaced, in a temporary after tree."""
    (tmp_path / "docs" / "evidence").mkdir(parents=True)
    for key in ("protocol_blob", "forecast_blob"):
        (tmp_path / runner.SHARED[key]).write_bytes((ROOT / runner.SHARED[key]).read_bytes())
    binary = tmp_path / "bench.exe"
    binary.write_bytes(b"stand in")
    monkeypatch.setattr(runner, "tree_state", lambda tree: state("before" if tree == "before" else "after"))
    monkeypatch.setattr(runner.common, "git", lambda tree, *args: "a" * 40)
    monkeypatch.setattr(runner.common, "is_ancestor", lambda tree, older, newer: True)
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: runner.subprocess.CompletedProcess(args, 0, "", ""))
    monkeypatch.setattr(runner.common, "build_benchmark", lambda tree, target: (binary, "MSVC 19.44", {"CMAKE_GENERATOR": "Ninja"}))
    monkeypatch.setattr(runner.common, "processor", lambda: ("cpu", 20))
    monkeypatch.setattr(runner, "check_program", lambda binary, build: None)
    monkeypatch.setattr(runner, "wait_until_quiet", lambda limits: [{"attempt": 0, "load_percent": 20}])
    monkeypatch.setattr(runner, "run_block", lambda path, build, protocol: (
        {"exit_code": 0, "timed": runner.TIMED[build], "clock_read_ns": 20.0, "clock_step_ns": 100.0},
        runner.parse_block(block_text(), protocol)))
    return tmp_path


def kept(root):
    evidence = root / "docs" / "evidence"
    return evidence / "finite-check.csv", evidence / "finite-check-execution.json"


def test_a_session_that_passes_keeps_every_block_and_row(session):
    receipt, rows = runner.run("before", True, after_tree=session)
    samples, path = kept(session)
    assert receipt["status"] == "passed" and "interrupted" not in receipt and json.loads(path.read_text(encoding="utf-8")) == receipt
    assert [b["build"] for b in receipt["blocks"]] == PROTOCOL["blocks"] and len(rows) == 8 * 126 and len(receipt["loads"]) == 9
    assert receipt["builds"]["before"]["header_blob"] is None and receipt["builds"]["after"]["header_blob"] == NAMED
    lines = samples.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(runner.EVIDENCE_COLUMNS) and lines[1] == "0,before,plain,32,0,100,200"
    assert lines[22] == "0,before,rejected,32,0,121," and len(lines) == 1 + 8 * 126
    assert receipt["csv_sha256"] == hashlib.sha256(samples.read_bytes()).hexdigest()
    assert str(session) not in json.dumps(receipt)
    with pytest.raises(SystemExit, match="never overwritten"):
        runner.run("before", True, after_tree=session)


def test_a_session_needs_the_desktop_load_confirmation(session):
    with pytest.raises(SystemExit, match="confirm-desktop-load"):
        runner.run("before", False, after_tree=session)
    assert not any(path.exists() for path in kept(session))


@pytest.mark.parametrize("before_holds, message", [(False, "not main with the protocol merged"),
                                                   (True, "the after tree does not hold the protocol commit")])
def test_a_session_refuses_a_tree_without_the_merged_protocol(session, monkeypatch, before_holds, message):
    monkeypatch.setattr(runner.common, "is_ancestor", lambda tree, older, newer: (tree == "before") == before_holds)
    with pytest.raises(SystemExit, match=message):
        runner.run("before", True, after_tree=session)
    assert not any(path.exists() for path in kept(session))


def test_a_session_refuses_trees_that_differ(session, monkeypatch):
    monkeypatch.setattr(runner, "tree_state", lambda tree: state("before") if tree == "before" else state("after", runner_blob="9" * 40))
    with pytest.raises(SystemExit, match="do not hold the same tools/run_finite_check.py"):
        runner.run("before", True, after_tree=session)
    assert not any(path.exists() for path in kept(session))


def test_a_session_refuses_a_forecast_that_differs_from_its_script(session, monkeypatch):
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: runner.subprocess.CompletedProcess(args, 1, "", ""))
    with pytest.raises(SystemExit, match="the forecast differs from its script"):
        runner.run("before", True, after_tree=session)
    assert not any(path.exists() for path in kept(session))


@pytest.mark.parametrize("build, answer, code, refused", [("before", "loop\n", 0, False), ("after", "header\n", 0, False),
                                                          ("after", "loop\n", 0, True), ("before", "header\n", 0, True),
                                                          ("after", "header\n", 1, True), ("after", "", 0, True)])
def test_a_program_has_to_name_the_check_of_its_build(monkeypatch, build, answer, code, refused):
    asked = []

    def answered(command, **kwargs):
        asked.append(command)
        return runner.subprocess.CompletedProcess(command, code, answer, "")
    monkeypatch.setattr(runner.subprocess, "run", answered)
    if refused:
        with pytest.raises(SystemExit, match=f"the {build} program does not hold"):
            runner.check_program("bench.exe", build)
    else:
        runner.check_program("bench.exe", build)
    assert asked == [["bench.exe", "--name"]]


def test_a_program_that_names_the_other_check_stops_the_session_before_a_block(session, monkeypatch):
    def refuse(binary, build):
        raise SystemExit("does not hold")
    monkeypatch.setattr(runner, "check_program", refuse)
    with pytest.raises(SystemExit, match="does not hold"):
        runner.run("before", True, after_tree=session)
    assert not any(path.exists() for path in kept(session))


def test_a_session_refuses_two_builds_with_different_settings(session, monkeypatch):
    monkeypatch.setattr(runner.common, "build_benchmark", lambda tree, target: (session / "bench.exe", "MSVC 19.44", {"tree": str(tree)}))
    with pytest.raises(SystemExit, match="different compilers or settings"):
        runner.run("before", True, after_tree=session)
    assert not any(path.exists() for path in kept(session))


def test_a_processor_that_never_goes_quiet_leaves_no_file(session, monkeypatch):
    def never(limits):
        raise SystemExit("no sample was taken")
    monkeypatch.setattr(runner, "wait_until_quiet", never)
    with pytest.raises(SystemExit, match="no sample was taken"):
        runner.run("before", True, after_tree=session)
    assert not any(path.exists() for path in kept(session))


def test_an_interrupted_session_still_leaves_its_samples_and_a_failed_receipt(session, monkeypatch):
    passing, calls = runner.run_block, []

    def block(path, build, protocol):
        calls.append(build)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return passing(path, build, protocol)

    monkeypatch.setattr(runner, "run_block", block)
    with pytest.raises(KeyboardInterrupt):
        runner.run("before", True, after_tree=session)
    samples, path = kept(session)
    receipt = json.loads(path.read_text(encoding="utf-8"))
    assert receipt["status"] == "failed" and receipt["interrupted"] == "KeyboardInterrupt"
    assert [b["build"] for b in receipt["blocks"]] == ["before"] and len(samples.read_text(encoding="utf-8").splitlines()) == 127


def test_a_failed_block_marks_the_session_failed(session, monkeypatch):
    monkeypatch.setattr(runner, "run_block", lambda path, build, protocol: ({"problem": "TimeoutExpired after 120 seconds"}, []))
    receipt, rows = runner.run("before", True, after_tree=session)
    assert receipt["status"] == "failed" and rows == [] and len(receipt["blocks"]) == 8


def test_a_tree_that_changes_during_the_session_fails_it(session, monkeypatch):
    calls = []

    def changing(tree):
        calls.append(tree)
        return state("before" if tree == "before" else "after", commit=("c" if len(calls) < 3 else "d") * 40)
    monkeypatch.setattr(runner, "tree_state", changing)
    receipt, _ = runner.run("before", True, after_tree=session)
    assert receipt["status"] == "failed" and [("problem" in b) for b in receipt["blocks"]] == [False] * 8 + [True] * 2


def test_a_program_rebuilt_during_the_session_fails_it(session, monkeypatch):
    passing = runner.run_block

    def block(path, build, protocol):
        path.write_bytes(b"rebuilt")
        return passing(path, build, protocol)
    monkeypatch.setattr(runner, "run_block", block)
    receipt, _ = runner.run("before", True, after_tree=session)
    assert receipt["status"] == "failed" and [("problem" in b) for b in receipt["blocks"]] == [False] * 8 + [True] * 2
    assert receipt["builds"]["after"]["binary_sha256"] == hashlib.sha256(b"stand in").hexdigest()
