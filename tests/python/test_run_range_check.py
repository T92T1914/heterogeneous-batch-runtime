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


runner = load("run_range_check", ROOT / "tools" / "run_range_check.py")
forecast = load("forecast_range_check", ROOT / "tools" / "forecast_range_check.py")
PROTOCOL = runner.protocol_document()


def blob(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def block_text(rows=None, change=None):
    rows = rows if rows is not None else runner.plan(PROTOCOL)
    lines = [",".join(runner.COLUMNS)]
    for number, (condition, side, iteration, selected) in enumerate(rows):
        line = [condition, str(side), str(iteration), str(selected), str(100 + number), str(200 + number)]
        if change and number == change[0]:
            line = change[1](line)
        lines.append(",".join(line))
    return "\n".join(lines) + "\n"


def state(**overrides):
    value = {"commit": "c" * 40, "header_blob": PROTOCOL["builds"]["before"]["header_blob"], "benchmark_blob": "b" * 40,
             "protocol_blob": "p" * 40, "forecast_blob": "f" * 40, "dirty": ""}
    value.update(overrides)
    return value


def test_forecast_file_matches_its_script():
    assert forecast.FORECAST.read_text(encoding="utf-8") == forecast.forecast()
    assert forecast.main([]) == 0


def test_forecast_predicts_every_build_input_size_and_step_from_the_split_wait_build():
    document = json.loads(forecast.forecast())
    predictions = {(p["build"], p["condition"], p["side"], p["step"]): p["predicted_ms"] for p in document["predictions"]}
    assert len(predictions) == 24
    published = document["published_ms"]
    assert published["1024"] == {"check finite": 1.4893, "range check": 2.9629}
    for side in (32, 256, 1024):
        finite, ranged = published[str(side)]["check finite"], published[str(side)]["range check"]
        for build in ("before", "after"):
            for condition in ("plain", "fallback"):
                assert predictions[(build, condition, side, "finite")] == finite
        assert predictions[("before", "plain", side, "range")] == ranged
        assert predictions[("before", "fallback", side, "range")] == ranged
        assert predictions[("after", "plain", side, "range")] == finite
        assert predictions[("after", "fallback", side, "range")] == round(finite + ranged, 7)


def test_forecast_check_fails_on_a_changed_file(tmp_path, monkeypatch):
    changed = tmp_path / "range-check-forecast.json"
    changed.write_text(forecast.forecast().replace("2.9629", "2.9628"), encoding="utf-8")
    monkeypatch.setattr(forecast, "FORECAST", changed)
    monkeypatch.setattr(forecast, "ROOT", tmp_path)
    assert forecast.main([]) == 1


def test_protocol_plan_and_blocks():
    assert PROTOCOL["blocks"] == ["before", "after", "after", "before"] * 2
    assert PROTOCOL["blocks"].count("before") == PROTOCOL["blocks"].count("after") == 4
    half = PROTOCOL["blocks"][:4]
    assert half == half[::-1] and PROTOCOL["blocks"][4:] == half
    rows = runner.plan(PROTOCOL)
    assert len(rows) == PROTOCOL["rows_per_block"] == 126
    assert rows[0] == ("plain", 32, 0, 682) and rows[21] == ("fallback", 32, 0, 682) and rows[-1] == ("fallback", 1024, 20, 699050)


def test_the_header_in_this_tree_is_one_the_protocol_names():
    assert blob(ROOT / runner.HEADER) in {PROTOCOL["builds"]["before"]["header_blob"], PROTOCOL["builds"]["after"]["header_blob"]}


def test_the_benchmark_writes_the_inputs_and_columns_the_protocol_names():
    source = (ROOT / runner.BENCHMARK).read_text(encoding="utf-8")
    assert 'std::cout << "condition,side,iteration,selected,finite_ns,range_ns\\n";' in source
    assert "values[i] = static_cast<double>(i%1009)/1009 - 0.5; mask[i] = i%3 != 0;" in source
    assert "input[last_selected] = 1e306;" in source
    assert "for (int iteration = 0; iteration < 21; ++iteration)" in source
    assert "for (unsigned side : {32u, 256u, 1024u})" in source
    assert '#include "hbr/' in source and source.count('#include "') == 1, "the benchmark includes one header of the repository"
    cuda = (ROOT / "src" / "cuda.cu").read_text(encoding="utf-8")
    finite = 'for (double value : data) if (!std::isfinite(value)) throw std::invalid_argument("input values must be finite");'
    assert finite in source and finite in cuda


def test_parse_block_accepts_the_plan():
    rows = runner.parse_block(block_text(), PROTOCOL)
    assert len(rows) == 126 and rows[0] == {"condition": "plain", "side": 32, "iteration": 0, "selected": 682,
                                            "finite_ns": 100, "range_ns": 200}


@pytest.mark.parametrize("text, message", [
    (block_text().replace("condition,side", "case,side", 1), "unexpected header"),
    (block_text(runner.plan(PROTOCOL)[:-1]), "expected 126 rows"),
    (block_text(change=(5, lambda line: line[:2] + ["9"] + line[3:])), "the plan gives"),
    (block_text(change=(7, lambda line: line[:3] + ["683"] + line[4:])), "the plan gives"),
    (block_text(change=(9, lambda line: line[:5] + ["-1"])), "negative time"),
    (block_text(change=(11, lambda line: line[:4] + ["1.5", line[5]])), "not whole numbers"),
    (block_text(change=(13, lambda line: line + ["0"])), "fields"),
])
def test_parse_block_refuses_anything_else(text, message):
    with pytest.raises(ValueError, match=message):
        runner.parse_block(text, PROTOCOL)


def test_parse_calibration():
    assert runner.parse_calibration("clock read ns 21.5\nclock step ns 100\n") == {"clock_read_ns": 21.5, "clock_step_ns": 100.0}
    with pytest.raises(ValueError):
        runner.parse_calibration("clock read ns 21.5\n")


def rows_for(times):
    """Session rows where times maps (build, condition, side, step) to the warm samples."""
    rows = []
    for (build, condition, side, step), samples in times.items():
        for iteration, value in enumerate([10 ** 9] + samples):
            rows.append({"build": build, "condition": condition, "side": side, "iteration": iteration,
                         "finite_ns": value if step == "finite" else 0, "range_ns": value if step == "range" else 0})
    return rows


def test_summarize_leaves_out_iteration_zero_and_uses_inclusive_quartiles():
    samples = [5, 1, 9, 3, 7, 2, 8]
    summary = runner.summarize(rows_for({("before", "plain", 32, "range"): samples}))
    value = summary[("before", "plain", 32, "range")]
    assert value["count"] == 7
    assert [value["lower"], value["median"], value["upper"]] == statistics.quantiles(samples, n=4, method="inclusive")


def plain(before, after):
    times = {}
    for side in (32, 256, 1024):
        times[("before", "plain", side, "range")] = before(side)
        times[("after", "plain", side, "range")] = after(side)
    return runner.summarize(rows_for(times))


def test_faster_needs_lower_medians_everywhere_and_separate_halves_at_the_largest_size():
    assert runner.faster(plain(lambda s: [10, 11, 12, 13], lambda s: [5, 6, 7, 8]), PROTOCOL)
    # Lower medians, but the middle halves overlap at 1024.
    assert not runner.faster(plain(lambda s: [10, 11, 12, 13], lambda s: [5, 6, 11, 12] if s == 1024 else [5, 6, 7, 8]), PROTOCOL)
    # Separate at 1024, but slower at 32.
    assert not runner.faster(plain(lambda s: [10, 11, 12, 13], lambda s: [20, 21, 22, 23] if s == 32 else [5, 6, 7, 8]), PROTOCOL)


def test_check_trees_passes_matching_trees_and_names_every_problem():
    before = state()
    after = state(header_blob=PROTOCOL["builds"]["after"]["header_blob"], commit="d" * 40)
    assert runner.check_trees(before, after, PROTOCOL) == []
    problems = runner.check_trees(state(dirty=" M include/hbr/detail/validation.hpp"),
                                  state(header_blob=PROTOCOL["builds"]["before"]["header_blob"], benchmark_blob="e" * 40,
                                        forecast_blob="g" * 40), PROTOCOL)
    assert any("before tree has uncommitted" in p for p in problems)
    assert any("after tree's include/hbr/detail/validation.hpp" in p for p in problems)
    assert any("tools/range_check_benchmark.cpp" in p for p in problems)
    assert any("the forecast" in p for p in problems)


def test_run_refuses_to_overwrite_an_earlier_attempt(tmp_path):
    (tmp_path / "docs" / "evidence").mkdir(parents=True)
    (tmp_path / "docs" / "range-check-protocol.json").write_text(runner.PROTOCOL.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "docs" / "evidence" / "range-check.csv").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="never overwritten"):
        runner.run(tmp_path, True, after_tree=tmp_path)


def test_run_needs_the_desktop_load_confirmation(tmp_path):
    (tmp_path / "docs" / "evidence").mkdir(parents=True)
    (tmp_path / "docs" / "range-check-protocol.json").write_text(runner.PROTOCOL.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(SystemExit, match="confirm-desktop-load"):
        runner.run(tmp_path, False, after_tree=tmp_path)


def test_compiler_reads_the_record_of_the_cmake_that_wrote_the_cache(tmp_path):
    for version, compiler_version in (("3.30.0", "19.40.0.0"), ("3.31.0", "19.44.35228.0")):
        record = tmp_path / "CMakeFiles" / version
        record.mkdir(parents=True)
        (record / "CMakeCXXCompiler.cmake").write_text('set(CMAKE_CXX_COMPILER "C:/somewhere/cl.exe")\n'
                                                       'set(CMAKE_CXX_COMPILER_ID "MSVC")\n'
                                                       f'set(CMAKE_CXX_COMPILER_VERSION "{compiler_version}")\n', encoding="utf-8")
    cache = {"CMAKE_CACHE_MAJOR_VERSION": "3", "CMAKE_CACHE_MINOR_VERSION": "31", "CMAKE_CACHE_PATCH_VERSION": "0"}
    assert runner.compiler(tmp_path, cache) == "MSVC 19.44.35228.0"
    with pytest.raises(ValueError, match="no compiler record"):
        runner.compiler(tmp_path, {**cache, "CMAKE_CACHE_PATCH_VERSION": "1"})


@pytest.mark.parametrize("cache, message", [
    ({"CMAKE_GENERATOR": "Ninja", "CMAKE_BUILD_TYPE": "Debug"}, "must be Release"),
    ({"CMAKE_GENERATOR": "Ninja"}, "must be Release"),
    ({"CMAKE_GENERATOR": "Visual Studio 17 2022", "HBR_SANITIZERS": "ON"}, "sanitizer"),
    ({"CMAKE_GENERATOR": "Ninja", "CMAKE_BUILD_TYPE": "Release", "HBR_THREAD_SANITIZER": "TRUE"}, "sanitizer"),
])
def test_build_settings_refuse_a_build_that_times_other_code(cache, message):
    with pytest.raises(ValueError, match=message):
        runner.build_settings(cache)


def test_build_settings_name_where_each_generator_puts_the_binary():
    assert runner.build_settings({"CMAKE_GENERATOR": "Visual Studio 17 2022", "CMAKE_CXX_FLAGS_RELEASE": "/O2 /Ob2 /DNDEBUG"})[1]
    settings, multi = runner.build_settings({"CMAKE_GENERATOR": "Ninja", "CMAKE_BUILD_TYPE": "Release", "HBR_SANITIZERS": "OFF"})
    assert not multi and settings["HBR_SANITIZERS"] == "OFF" and set(settings) == set(runner.SAME_BUILD)


def test_a_failed_load_reading_is_kept_and_stops_nothing():
    def broken():
        raise runner.subprocess.TimeoutExpired("powershell", 60)
    reading = runner.load_reading({"after_block": 3}, broken)
    assert reading["after_block"] == 3 and reading["load_percent"] is None and "TimeoutExpired" in reading["problem"]
    assert runner.load_reading({"before_block": 0}, lambda: ("cpu", 12)) == {"before_block": 0, "load_percent": 12}


def test_a_block_that_cannot_start_is_recorded(tmp_path):
    record, rows = runner.run_block(tmp_path / "missing.exe", PROTOCOL)
    assert rows == [] and "problem" in record


def test_a_timeout_or_failed_command_keeps_no_path_in_the_receipt(monkeypatch):
    path = r"C:\Users\someone\repo\build\Release\hbr_range_check_bench.exe"

    def hang(*args, **kwargs):
        raise runner.subprocess.TimeoutExpired([path, "--run"], 120)

    monkeypatch.setattr(runner.subprocess, "run", hang)
    record, rows = runner.run_block(path, PROTOCOL)
    assert rows == [] and record == {"problem": "TimeoutExpired after 120 seconds"}
    failed = runner.failure(runner.subprocess.CalledProcessError(1, ["git", "-C", path, "status"]))
    assert failed == "CalledProcessError with exit code 1" and "someone" not in failed


def patch_session(tmp_path, monkeypatch, ancestor=True, block=None):
    """A session with every git, build and processor call replaced, in a temporary after tree."""
    (tmp_path / "docs" / "evidence").mkdir(parents=True)
    for name in ("docs/range-check-protocol.json", "docs/evidence/range-check-forecast.json"):
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    binary = tmp_path / "bench.exe"
    binary.write_bytes(b"stand in")
    after_state = state(header_blob=PROTOCOL["builds"]["after"]["header_blob"])
    monkeypatch.setattr(runner, "tree_state", lambda tree: state() if tree == "before" else after_state)
    monkeypatch.setattr(runner, "git", lambda tree, *args: "a" * 40)
    monkeypatch.setattr(runner, "is_ancestor", lambda tree, older, newer: ancestor)
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: runner.subprocess.CompletedProcess(args, 0, "", ""))
    monkeypatch.setattr(runner, "build_benchmark", lambda tree: (binary, "MSVC 19.44", {"CMAKE_GENERATOR": "Ninja"}))
    monkeypatch.setattr(runner, "processor", lambda: ("cpu", 20))
    monkeypatch.setattr(runner, "run_block", block or (lambda path, protocol: (
        {"exit_code": 0, "clock_read_ns": 20.0, "clock_step_ns": 100.0}, runner.parse_block(block_text(), protocol))))


def test_a_session_refuses_a_before_tree_that_is_not_main_with_the_protocol(tmp_path, monkeypatch):
    patch_session(tmp_path, monkeypatch, ancestor=False)
    with pytest.raises(SystemExit, match="not main with the protocol merged"):
        runner.run("before", True, after_tree=tmp_path)
    assert not (tmp_path / "docs" / "evidence" / "range-check.csv").exists()


def test_a_session_that_passes_keeps_every_block_and_row(tmp_path, monkeypatch):
    patch_session(tmp_path, monkeypatch)
    receipt, rows = runner.run("before", True, after_tree=tmp_path)
    assert receipt["status"] == "passed" and "interrupted" not in receipt
    assert [b["build"] for b in receipt["blocks"]] == PROTOCOL["blocks"] and len(rows) == 8 * 126
    assert len(receipt["loads"]) == 9 and receipt["protocol_sha256"] == hashlib.sha256(
        (ROOT / "docs" / "range-check-protocol.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert str(tmp_path) not in json.dumps(receipt)


def test_an_interrupted_session_still_leaves_its_samples_and_a_failed_receipt(tmp_path, monkeypatch):
    (tmp_path / "docs" / "evidence").mkdir(parents=True)
    for name in ("docs/range-check-protocol.json", "docs/evidence/range-check-forecast.json"):
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    binary = tmp_path / "bench.exe"
    binary.write_bytes(b"stand in")
    after_state = state(header_blob=PROTOCOL["builds"]["after"]["header_blob"])
    monkeypatch.setattr(runner, "tree_state", lambda tree: state() if tree == "before" else after_state)
    monkeypatch.setattr(runner, "git", lambda tree, *args: "a" * 40)
    monkeypatch.setattr(runner, "is_ancestor", lambda tree, older, newer: True)
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: runner.subprocess.CompletedProcess(args, 0, "", ""))
    monkeypatch.setattr(runner, "build_benchmark", lambda tree: (binary, "MSVC 19.44", {"CMAKE_GENERATOR": "Ninja"}))
    monkeypatch.setattr(runner, "processor", lambda: ("cpu", 20))
    calls = []

    def block(path, protocol):
        calls.append(path)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return {"exit_code": 0, "clock_read_ns": 20.0, "clock_step_ns": 100.0}, runner.parse_block(block_text(), protocol)

    monkeypatch.setattr(runner, "run_block", block)
    with pytest.raises(KeyboardInterrupt):
        runner.run("before", True, after_tree=tmp_path)
    receipt = json.loads((tmp_path / "docs" / "evidence" / "range-check-execution.json").read_text(encoding="utf-8"))
    samples = (tmp_path / "docs" / "evidence" / "range-check.csv").read_text(encoding="utf-8").splitlines()
    assert receipt["status"] == "failed" and receipt["interrupted"].startswith("KeyboardInterrupt")
    assert len(samples) == 1 + 126 and samples[0] == ",".join(runner.EVIDENCE_COLUMNS)
    assert receipt["csv_sha256"] == hashlib.sha256((tmp_path / "docs" / "evidence" / "range-check.csv").read_bytes()).hexdigest()
    assert [b["build"] for b in receipt["blocks"]] == ["before"]
    with pytest.raises(SystemExit, match="never overwritten"):
        runner.run("before", True, after_tree=tmp_path)
