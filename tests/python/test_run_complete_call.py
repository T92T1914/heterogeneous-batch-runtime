"""tools/run_complete_call.py and tools/forecast_complete_call.py. No test here runs a benchmark."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load("run_complete_call", ROOT / "tools" / "run_complete_call.py")
forecast = load("forecast_complete_call", ROOT / "tools" / "forecast_complete_call.py")
PROTOCOL = runner.protocol_document()
CALLS = (ROOT / "docs" / "evidence" / "baseline-cuda.csv").read_text(encoding="utf-8")
CALIBRATION = "clock read ns 20\nclock step ns 100\n"
IDLE = "2026/12/26 08:00:00.000, 1, 4, 4, 5, 16, 16, 9, 6100"
GEN4 = "2026/12/26 08:00:00.050, 4, 4, 4, 5, 16, 16, 31, 6900"
GEN3 = "2026/12/26 08:00:00.100, 3, 4, 4, 5, 16, 16, 30, 6900"


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def shallow():
    return git("rev-parse", "--is-shallow-repository") != "false"


def check_text(build, finite=100, ranged=200):
    """What the host check benchmark of one build writes, in the order of its own protocol."""
    second = PROTOCOL["builds"][build]["check_inputs"][1]
    lines = ["condition,side,iteration,selected,finite_ns,range_ns" if build == "before" else "condition,side,iteration,finite_ns,range_ns"]
    for side in (32, 256, 1024):
        for condition in ("plain", second):
            for iteration in range(21):
                selected = [str(runner.run_range_check.selected_count(side))] if build == "before" else []
                lines.append(",".join([condition, str(side), str(iteration), *selected, str(finite),
                                       "" if condition == "rejected" else str(ranged)]))
    return "\n".join(lines) + "\n"


def state(build, **overrides):
    commit = PROTOCOL["builds"]["before"]["commit"] if build == "before" else "c" * 40
    held = {key: None if build == "before" else "1" * 40 for key in runner.HELD}
    return {"commit": commit, "sources": dict(PROTOCOL["builds"][build]["sources"]), **held, "dirty": "", **overrides}


# The forecast.

def test_forecast_file_matches_its_script():
    assert forecast.FORECAST.read_text(encoding="utf-8") == forecast.forecast()
    assert forecast.main([]) == 0


def test_forecast_check_fails_on_a_changed_file(tmp_path, monkeypatch):
    text = forecast.forecast()
    changed = tmp_path / "complete-call-forecast.json"
    changed.write_text(text.replace('"predicted_ms": 5.', '"predicted_ms": 6.', 1), encoding="utf-8")
    monkeypatch.setattr(forecast, "forecast", lambda: text)
    monkeypatch.setattr(forecast, "FORECAST", changed)
    monkeypatch.setattr(forecast, "ROOT", tmp_path)
    assert changed.read_text(encoding="utf-8") != text and forecast.main([]) == 1


def test_forecast_follows_its_rules():
    document = json.loads(forecast.forecast())
    found = {(p["build"], p["workload"], p["side"], p["distribution"], p["backend"]): p for p in document["predictions"]}
    assert len(found) == len(document["predictions"]) == 60
    for (build, *condition), p in found.items():
        before = found[("before", *condition)]["predicted_ms"]
        if build == "before" or condition[0] == "tile_histogram":
            assert p["from"] == forecast.REPEATED and p["predicted_ms"] == before and "basis_ms" not in p
        else:
            basis = p["basis_ms"]
            assert p["from"] == forecast.FASTER_CHECKS and basis["published call"] == before
            assert p["predicted_ms"] == pytest.approx(before - basis["published check input"] + basis["published new checks"], abs=1e-9)


def test_forecast_starts_from_the_medians_the_pages_give():
    document = json.loads(forecast.forecast())
    basis = {(p["workload"], p["side"]): p["basis_ms"] for p in document["predictions"] if "basis_ms" in p}
    # The finite check page gives the new check for NaN and infinity after the change, in us.
    page = (ROOT / "docs" / "finite-check-results.md").read_text(encoding="utf-8")
    plain = page[page.index("On the plain input:"):page.index("On the rejected input")]
    for side in (32, 256, 1024):
        row = next(line for line in plain.splitlines() if line.startswith(f"| check finite | {side} |"))
        assert float(row.split("|")[5].replace(",", "")) == pytest.approx(basis[("stencil3x3", side)]["published new checks"] * 1000)


def test_the_old_checks_timed_alone_take_what_the_protocol_says():
    with (ROOT / "docs" / "evidence" / "range-check.csv").open(encoding="utf-8") as file:
        alone = statistics.median(int(r["finite_ns"]) + int(r["range_ns"]) for r in csv.DictReader(file)
                                  if (r["build"], r["condition"], r["side"]) == ("before", "plain", "1024") and int(r["iteration"]) > 0)
    step = next(p["basis_ms"]["published check input"] for p in json.loads(forecast.forecast())["predictions"]
                if "basis_ms" in p and (p["workload"], p["side"]) == ("masked_reduce", 1024))
    for text in (PROTOCOL["forecast"]["script"], forecast.__doc__):
        assert f"{alone / 1000:,.1f} us" in text and f"{step * 1000:,.1f} us" in text


def test_forecast_can_never_expect_the_order_to_change():
    document = json.loads(forecast.forecast())
    assert [tuple(o[k] for k in ("workload", "side", "distribution", "backend")) for o in document["faster_backend"]] == forecast.comparisons()
    assert len(document["faster_backend"]) == 18 and not any(o["changes"] for o in document["faster_backend"])


@pytest.mark.parametrize("text, value", [("0.34610000000000002", 346100), ("5.8890000000000002", 5889000), ("0.0001", 100), ("0", 0)])
def test_whole_ns_reads_the_benchmarks_milliseconds(text, value):
    assert forecast.whole_ns(text) == value


@pytest.mark.parametrize("text", ["0.00000051", "-0.1", "nan"])
def test_whole_ns_refuses_anything_else(text):
    with pytest.raises(ValueError):
        forecast.whole_ns(text)


# The protocol.

def test_protocol_plan_and_blocks():
    blocks = PROTOCOL["blocks"]
    assert blocks == ["before", "after", "after", "before"] * 8 and blocks == blocks[::-1]
    assert blocks.count("before") * (PROTOCOL["iterations"] - 1) == 80 and blocks.count("before") * (PROTOCOL["check_iterations"] - 1) == 320
    assert PROTOCOL["run_rows"] == len(runner.run_cuda_gen4.conditions()) * PROTOCOL["iterations"] == 180
    for name, build in (("range-check", "before"), ("finite-check", "after")):
        named = json.loads((ROOT / "docs" / f"{name}-protocol.json").read_text(encoding="utf-8"))
        assert named["conditions"] == PROTOCOL["builds"][build]["check_inputs"] and named["iterations"] == PROTOCOL["check_iterations"]
        assert named["square_sides"] == PROTOCOL["square_sides"] and named["benchmark"]["target"] == PROTOCOL["builds"][build]["targets"]["check"]


def test_the_two_builds_share_the_benchmark_of_the_complete_calls():
    before, after = (PROTOCOL["builds"][build]["sources"]["tools/cuda_benchmark.cpp"] for build in runner.BUILDS)
    assert before == after


@pytest.mark.parametrize("build", runner.BUILDS)
def test_the_git_ids_are_those_of_the_revisions(build):
    receipt = ROOT / "docs" / "evidence" / "complete-call-execution.json"
    if build == "before":
        revision = PROTOCOL["builds"]["before"]["commit"]
    else:
        # Until the session has run, the tree itself is the after build. Afterwards the receipt names it.
        revision = json.loads(receipt.read_text(encoding="utf-8"))["builds"]["after"]["commit"] if receipt.exists() else "HEAD"
    if revision != "HEAD" and shallow():
        pytest.skip("a shallow checkout does not hold the history")
    for path, named in PROTOCOL["builds"][build]["sources"].items():
        assert git("rev-parse", f"{revision}:{path}") == named, path


# What the runner refuses.

def test_check_trees_passes_the_named_trees_and_names_every_problem():
    assert runner.check_trees({b: state(b) for b in runner.BUILDS}, PROTOCOL) == []
    sources = {**PROTOCOL["builds"]["after"]["sources"], "src": "e" * 40, "include": None}
    problems = runner.check_trees({"before": state("before", commit="d" * 40, dirty="?? src/x"),
                                   "after": state("after", sources=sources, protocol_blob=None, forecast_blob=None)}, PROTOCOL)
    assert len(problems) == 6 and problems[0].endswith("?? src/x")
    assert "after tree's src is " + "e" * 40 in problems[1] and "include is absent" in problems[2]
    assert problems[3].startswith("the before tree is at " + "d" * 40)
    assert problems[4:] == [f"the after tree does not hold {path}" for path in (runner.PROTOCOL, runner.FORECAST)]


def test_tree_state_reads_a_file_the_tree_does_not_hold_as_none():
    def read(tree, *args):
        if args[0] == "ls-tree":
            return "" if args[-1] == runner.FORECAST else f"100644 blob {'d' * 40}\t{args[-1]}"
        return {"rev-parse": "c" * 40, "status": ""}[args[0]]
    found = runner.tree_state("tree", ["src"], read)
    assert found["forecast_blob"] is None and found["protocol_blob"] == found["sources"]["src"] == "d" * 40 and found["dirty"] == ""


@pytest.fixture
def ready(monkeypatch):
    """refuse_unless_ready with git and the forecast check replaced by ones that pass."""
    monkeypatch.setattr(runner, "tree_state", lambda tree, sources: state(tree.name))
    monkeypatch.setattr(runner.common, "is_ancestor", lambda tree, older, newer: True)
    monkeypatch.setattr(runner.common, "git", lambda tree, *args: "a" * 40)
    monkeypatch.setattr(runner.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0, "", ""))
    return {build: Path(build) for build in runner.BUILDS}


def test_ready_trees_pass_and_give_the_commits(ready):
    states, commits = runner.refuse_unless_ready(ready, PROTOCOL, True)
    assert set(states) == set(runner.BUILDS) and set(commits) == {"protocol_commit", "protocol_committed_utc", "forecast_commit", "forecast_committed_utc"}


def test_the_runner_refuses_without_confirmation(ready):
    with pytest.raises(SystemExit, match="confirm-desktop-load"):
        runner.refuse_unless_ready(ready, PROTOCOL, False)


@pytest.mark.parametrize("missing", ["protocol_blob", "forecast_blob"])
def test_the_runner_refuses_an_after_tree_without_the_two_files(ready, monkeypatch, missing):
    monkeypatch.setattr(runner, "tree_state", lambda tree, sources: state(tree.name, **({missing: None} if tree.name == "after" else {})))
    with pytest.raises(SystemExit, match=f"the after tree does not hold {runner.HELD[missing]}"):
        runner.refuse_unless_ready(ready, PROTOCOL, True)


def test_the_runner_refuses_an_after_tree_off_main_and_a_changed_forecast(ready, monkeypatch):
    monkeypatch.setattr(runner.common, "is_ancestor", lambda tree, older, newer: False)
    with pytest.raises(SystemExit, match="not on main"):
        runner.refuse_unless_ready(ready, PROTOCOL, True)
    monkeypatch.setattr(runner.common, "is_ancestor", lambda tree, older, newer: True)
    monkeypatch.setattr(runner.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 1, "", ""))
    with pytest.raises(SystemExit, match="the forecast differs from its script"):
        runner.refuse_unless_ready(ready, PROTOCOL, True)


def a_build(tree, **overrides):
    """A CMake build folder with a cache, two compiler records and the two programs."""
    build = tree / runner.BUILD_DIR
    version = build / "CMakeFiles" / "4.4.4"
    version.mkdir(parents=True)
    for language, name in (("CXX", "MSVC"), ("CUDA", "NVIDIA")):
        (version / f"CMake{language}Compiler.cmake").write_text(
            f'set(CMAKE_{language}_COMPILER_ID "{name}")\nset(CMAKE_{language}_COMPILER_VERSION "1.0")\n', encoding="utf-8")
    cache = {"CMAKE_HOME_DIRECTORY:INTERNAL": tree.as_posix(), "CMAKE_GENERATOR:INTERNAL": "Ninja", "CMAKE_BUILD_TYPE:STRING": "Release",
             "HBR_CUDA:BOOL": "ON", "HBR_SANITIZERS:BOOL": "OFF", **overrides}
    (build / "CMakeCache.txt").write_text("".join(f"{k}={v}\n" for k, v in cache.items()), encoding="utf-8")
    suffix = ".exe" if runner.platform.system() == "Windows" else ""
    for target in PROTOCOL["builds"]["before"]["targets"].values():
        (build / f"{target}{suffix}").write_bytes(target.encode())
    return tree


def test_a_current_build_gives_its_programs_compilers_and_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.run_cuda_probe, "build_is_current", lambda build: "ninja: no work to do.")
    found = runner.build_record(a_build(tmp_path), PROTOCOL["builds"]["before"]["targets"])
    assert found["compilers"] == {"cxx": "MSVC 1.0", "cuda": "NVIDIA 1.0"} and found["settings"]["HBR_CUDA"] == "ON"
    assert found["programs"]["check"].read_bytes() == b"hbr_range_check_bench"
    with pytest.raises(SystemExit, match="holds no hbr_finite_check_bench"):
        runner.build_record(tmp_path, PROTOCOL["builds"]["after"]["targets"])


@pytest.mark.parametrize("overrides, dry_run, message", [
    ({}, "[1/2] Building CXX object", "not up to date"),
    ({"CMAKE_HOME_DIRECTORY:INTERNAL": "/another/tree"}, "ninja: no work to do.", "configured from another tree"),
    ({"HBR_SANITIZERS:BOOL": "ON"}, "ninja: no work to do.", "sanitizer"),
    ({"CMAKE_BUILD_TYPE:STRING": "Debug"}, "ninja: no work to do.", "must be Release"),
])
def test_a_build_the_protocol_does_not_allow_is_refused(tmp_path, monkeypatch, overrides, dry_run, message):
    monkeypatch.setattr(runner.run_cuda_probe, "build_is_current", lambda build: dry_run)
    with pytest.raises(SystemExit, match=message):
        runner.build_record(a_build(tmp_path, **overrides), PROTOCOL["builds"]["before"]["targets"])


def test_a_tree_without_a_build_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="no build in build/cuda"):
        runner.build_record(tmp_path, PROTOCOL["builds"]["before"]["targets"])


@pytest.mark.parametrize("text, code, passed", [("100% tests passed out of 6\n", 0, 6), ("100% tests passed, 0 tests failed out of 4\n", 0, 4),
                                                ("83% tests passed, 1 tests failed out of 6\n", 8, None), ("No tests were found!!!\n", 0, None)])
def test_every_contract_test_has_to_pass(tmp_path, monkeypatch, text, code, passed):
    monkeypatch.setattr(runner.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, code, text, ""))
    if passed is None:
        with pytest.raises(SystemExit, match="contract tests did not pass"):
            runner.contract_tests(tmp_path)
    else:
        assert runner.contract_tests(tmp_path) == passed


def test_the_wait_needs_the_processor_and_the_card_quiet_in_a_row():
    limits, pauses = PROTOCOL["limits"], []
    loads = iter([(10, 40), (10, 10), (10, 10), (None, 10), (10, 10), (31, 10), (10, 10), (29, 29), (0, 0), (99, 99)])

    def read(label):
        cpu, gpu = next(loads)
        return {**label, "load_percent": cpu, "gpu_percent": gpu}
    readings = runner.wait_until_quiet(limits, read, pauses.append)
    assert [r["attempt"] for r in readings] == list(range(9)) and pauses == [limits["quiet_pause_seconds"]] * 8
    with pytest.raises(SystemExit, match="no sample was taken"):
        runner.wait_until_quiet(limits, lambda label: {"load_percent": 10, "gpu_percent": 30}, lambda seconds: None)


def test_a_load_reading_that_fails_is_kept_as_its_error():
    def fail():
        raise OSError("a local path")
    assert runner.load_reading({"after_block": 1}, lambda: ("cpu", 12), fail) == {
        "after_block": 1, "load_percent": 12, "gpu_percent": None, "gpu_problem": "OSError"}


def test_the_check_programs_are_read_by_their_own_protocols():
    before, after = (runner.check_rows(check_text(build), build) for build in runner.BUILDS)
    assert len(before) == len(after) == 126 and list(before[0]) == list(after[0]) == runner.CHECK_COLUMNS[2:]
    assert before[21]["condition"] == "fallback" and after[21] == {"condition": "rejected", "side": 32, "iteration": 0, "finite_ns": 100, "range_ns": None}
    with pytest.raises(ValueError):
        runner.check_rows(check_text("after"), "before")
    assert runner.check_calibration(CALIBRATION, "before") == {"clock_read_ns": 20.0, "clock_step_ns": 100.0}
    assert runner.check_calibration("check finite header\n" + CALIBRATION, "after") == {"clock_read_ns": 20.0, "clock_step_ns": 100.0}
    with pytest.raises(ValueError, match="times the old check"):
        runner.check_calibration("check finite loop\n" + CALIBRATION, "after")


# The session.

class FakeWatch:
    """Stands in for nvidia-smi: a reading before the session, one inside every block and one after it."""

    inside = GEN4

    def __init__(self, link):
        self.fields, self.received, self.now, self.stopped = link["fields"], [], 0.0, False

    def clock(self):
        self.now += 0.25
        return self.now

    def start(self):
        self.received.append((0.0, IDLE))

    def mark(self):
        return len(self.received)

    def readings(self):
        return len(self.received)

    def wait_for(self, count):
        while len(self.received) < count:
            self.received.append((99.0, IDLE))

    def stop(self):
        self.stopped = True
        return list(self.received)


@pytest.fixture
def session(tmp_path, monkeypatch):
    """A session with every tree, build, program, watch and load reading replaced, in a temporary after tree."""
    after = tmp_path / "after"
    (after / "docs" / "evidence").mkdir(parents=True)
    for path in (runner.PROTOCOL, runner.FORECAST, "docs/range-check-protocol.json", "docs/finite-check-protocol.json"):
        (after / path).write_bytes((ROOT / path).read_bytes())
    program = tmp_path / "bench.exe"
    program.write_bytes(b"stand in")
    watches = []

    def watch(link):
        watches.append(FakeWatch(link))
        return watches[-1]

    def run_program(command, timeout, mark=lambda: 0):
        build, role = Path(command[0]).name.split("-")
        first = mark()
        if role == "call":
            watches[-1].received.append((1.0, watches[-1].inside))
        text = CALLS if role == "call" else check_text(build)
        named = "check finite header\n" if build == "after" else ""
        return ({"exit_code": 0, "seconds": 0.1, "stdout_sha256": "0" * 64}, text, named + CALIBRATION if role == "check" else "card\n",
                (first, mark()))

    programs = {}
    for build in runner.BUILDS:
        programs[build] = {role: tmp_path / f"{build}-{role}" for role in ("call", "check")}
        for path in programs[build].values():
            path.write_bytes(path.name.encode())
    monkeypatch.setattr(runner, "refuse_unless_ready", lambda trees, protocol, confirm: (
        {b: state(b) for b in runner.BUILDS}, {"protocol_commit": "a" * 40, "protocol_committed_utc": "2026-12-25T18:00:00-06:00",
                                               "forecast_commit": "a" * 40, "forecast_committed_utc": "2026-12-25T18:00:00-06:00"}))
    monkeypatch.setattr(runner, "build_record", lambda tree, targets: {
        "programs": programs["after" if tree == after else "before"], "compilers": {"cxx": "MSVC 1.0", "cuda": "NVIDIA 1.0"}, "settings": {"HBR_CUDA": "ON"}})
    monkeypatch.setattr(runner, "contract_tests", lambda tree: 6 if tree == after else 4)
    monkeypatch.setattr(runner, "tree_state", lambda tree, sources: state("after" if tree == after else "before"))
    monkeypatch.setattr(runner.common, "processor", lambda: ("cpu", 20))
    monkeypatch.setattr(runner.run_pinned, "gpu_state", lambda: "card")
    monkeypatch.setattr(runner.run_cuda_split, "driver_version", lambda: "1.0")
    monkeypatch.setattr(runner.run_cuda_split, "gpu_scheduling", lambda: {"registry_value": 2, "reading": "on"})
    monkeypatch.setattr(runner, "load_reading", lambda label: {**label, "load_percent": 20, "gpu_percent": 10})
    monkeypatch.setattr(runner, "wait_until_quiet", lambda limits: [{"attempt": 0, "load_percent": 20, "gpu_percent": 10}])
    monkeypatch.setattr(runner, "run_program", run_program)
    before = tmp_path / "before"
    return {"after": after, "watches": watches, "run": lambda watch_type=watch: runner.run(before, True, after, watch_type)}


def kept(session):
    evidence = session["after"] / "docs" / "evidence"
    return {name: evidence / f"complete-call-{name}" for name in ("calls.csv", "checks.csv", "link.csv", "execution.json")}


def test_a_session_that_passes_keeps_every_block_and_row(session):
    receipt = session["run"]()
    files = kept(session)
    assert receipt["status"] == "passed" and receipt["problems"] == [] and json.loads(files["execution.json"].read_text(encoding="utf-8")) == receipt
    assert [b["build"] for b in receipt["blocks"]] == PROTOCOL["blocks"] and len(receipt["loads"]) == 33
    calls = files["calls.csv"].read_text(encoding="utf-8").splitlines()
    assert len(calls) == 1 + 32 * 180 and calls[0].startswith("block,build,workload,side") and calls[1] == "0,before," + CALLS.splitlines()[1]
    checks = files["checks.csv"].read_text(encoding="utf-8").splitlines()
    assert len(checks) == 1 + 32 * 126 and checks[1] == "0,before,plain,32,0,100,200" and checks[1 + 126 + 21] == "1,after,rejected,32,0,100,"
    link = files["link.csv"].read_text(encoding="utf-8").splitlines()
    assert link[0] == ",".join(runner.LINK_COLUMNS) and link[1].startswith("before,,") and link[2].startswith("during,0,") and link[-1].startswith("after,,")
    for key in ("calls", "checks", "link"):
        assert receipt[f"{key}_sha256"] == hashlib.sha256(files[f"{key}.csv"].read_bytes()).hexdigest()
    assert receipt["builds"]["before"]["contract_tests_passed"] == 4 and receipt["builds"]["after"]["contract_tests_passed"] == 6
    assert receipt["held"] == {key: "1" * 40 for key in runner.HELD}
    assert str(session["after"].parent) not in json.dumps(receipt)
    with pytest.raises(SystemExit, match="never overwritten"):
        session["run"]()


def test_a_tree_without_the_protocol_is_refused(session):
    (session["after"] / runner.PROTOCOL).unlink()
    with pytest.raises(SystemExit, match="the after tree does not hold docs/complete-call-protocol.json"):
        session["run"]()
    assert not any(path.exists() for path in kept(session).values())


@pytest.mark.parametrize("key", ["compilers", "settings"])
def test_two_builds_that_differ_are_refused(session, monkeypatch, key):
    passing = runner.build_record
    monkeypatch.setattr(runner, "build_record", lambda tree, targets: {**passing(tree, targets), key: {"tree": tree.name}})
    with pytest.raises(SystemExit, match=f"differ in their {key}"):
        session["run"]()
    assert not any(path.exists() for path in kept(session).values())


@pytest.mark.parametrize("role, change, message", [
    ("call", lambda found: ({**found[0], "exit_code": 1}, *found[1:]), "exit code 1"),
    ("call", lambda found: (found[0], "\n".join(found[1].splitlines()[:-1]), *found[2:]), "179 rows"),
    ("call", lambda found: (found[0], "", *found[2:]), "the columns are not"),
    ("check", lambda found: ({**found[0], "exit_code": "timeout"}, *found[1:]), "exit code timeout"),
    ("check", lambda found: (found[0], found[1], "no calibration", found[3]), "calibration"),
])
def test_a_block_that_fails_is_kept_and_fails_the_session(session, monkeypatch, role, change, message):
    passing, seen = runner.run_program, []

    def failing(command, timeout, mark=lambda: 0):
        found = passing(command, timeout, mark)
        if Path(command[0]).name == f"before-{role}":
            seen.append(command)
            return change(found) if len(seen) == 2 else found
        return found
    monkeypatch.setattr(runner, "run_program", failing)
    receipt = session["run"]()
    assert receipt["status"] == "failed" and len(receipt["blocks"]) == 32
    assert len(receipt["problems"]) == 1 and receipt["problems"][0].startswith("block 3: ") and message in receipt["problems"][0]
    assert message in receipt["blocks"][3][role]["problem"] and all(path.exists() for path in kept(session).values())


def interrupt_at(monkeypatch, number):
    """Raise an interrupt in place of the nth program the session starts."""
    passing, seen = runner.run_program, []

    def interrupted(command, timeout, mark=lambda: 0):
        seen.append(command)
        if len(seen) == number:
            raise KeyboardInterrupt
        return passing(command, timeout, mark)
    monkeypatch.setattr(runner, "run_program", interrupted)


@pytest.mark.parametrize("number, parts, call_rows, check_rows, last", [
    (3, [["call", "check"], []], 180, 126, "after"),
    # The calls of block 1 had ended, so they stay although its host checks never ran.
    (4, [["call", "check"], ["call"]], 360, 126, "after"),
])
def test_an_interrupt_leaves_every_finished_sample_and_a_failed_receipt(session, monkeypatch, number, parts, call_rows, check_rows, last):
    interrupt_at(monkeypatch, number)
    with pytest.raises(KeyboardInterrupt):
        session["run"]()
    files = kept(session)
    receipt = json.loads(files["execution.json"].read_text(encoding="utf-8"))
    assert receipt["status"] == "failed" and receipt["interrupted"] == "KeyboardInterrupt"
    assert [[part for part in ("call", "check") if part in b] for b in receipt["blocks"]] == parts
    assert len(files["calls.csv"].read_text(encoding="utf-8").splitlines()) == 1 + call_rows
    assert len(files["checks.csv"].read_text(encoding="utf-8").splitlines()) == 1 + check_rows
    link = files["link.csv"].read_text(encoding="utf-8").splitlines()
    assert len(link) == 1 + 2 + len([p for p in parts if "call" in p]) and link[-1].startswith(last)
    assert session["watches"][0].stopped


@pytest.mark.parametrize("step", ["the last reading", "the stop", "the check of the trees"])
def test_an_interrupt_while_the_session_closes_leaves_the_samples_and_a_failed_receipt(session, monkeypatch, step):
    waiting = FakeWatch.wait_for

    def interrupted(*args):
        raise KeyboardInterrupt
    if step == "the last reading":
        monkeypatch.setattr(FakeWatch, "wait_for", lambda self, count: waiting(self, count) if count == 1 else interrupted())
    elif step == "the stop":
        monkeypatch.setattr(FakeWatch, "stop", interrupted)
    else:
        monkeypatch.setattr(runner, "session_changes", interrupted)
    with pytest.raises(KeyboardInterrupt):
        session["run"]()
    files = kept(session)
    receipt = json.loads(files["execution.json"].read_text(encoding="utf-8"))
    assert receipt["status"] == "failed" and receipt["problems"] == ["the session did not finish closing"] and len(receipt["blocks"]) == 32
    assert len(files["calls.csv"].read_text(encoding="utf-8").splitlines()) == 1 + 32 * 180
    assert receipt["checks_sha256"] == hashlib.sha256(files["checks.csv"].read_bytes()).hexdigest()
    assert session["watches"][0].stopped or step == "the stop"


def test_samples_that_cannot_be_written_still_stop_the_watch(session, monkeypatch):
    def refuse(paths, receipt, **texts):
        raise PermissionError("the disk")
    monkeypatch.setattr(runner, "keep", refuse)
    with pytest.raises(PermissionError):
        session["run"]()
    assert session["watches"][0].stopped


def test_an_interrupt_before_the_first_block_leaves_no_file_and_no_watch(session, monkeypatch):
    def interrupted(label):
        raise KeyboardInterrupt
    monkeypatch.setattr(runner, "load_reading", interrupted)
    with pytest.raises(KeyboardInterrupt):
        session["run"]()
    assert session["watches"][0].stopped and not any(path.exists() for path in kept(session).values())


def test_the_files_the_session_wrote_are_no_change_of_the_after_tree(session, monkeypatch):
    passing, own = runner.tree_state, "?? docs/evidence/complete-call-calls.csv\n?? docs/evidence/complete-call-link.csv"
    monkeypatch.setattr(runner, "tree_state", lambda tree, sources: {**passing(tree, sources), "dirty": own if tree.name == "after" else ""})
    assert session["run"]()["status"] == "passed"


def test_any_other_file_that_appears_is_a_change(session, monkeypatch):
    passing = runner.tree_state
    monkeypatch.setattr(runner, "tree_state", lambda tree, sources: {**passing(tree, sources), "dirty": "?? docs/evidence/other.csv"})
    receipt = session["run"]()
    assert receipt["status"] == "failed" and receipt["problems"] == ["changed during the session: the before tree, the after tree"]


def test_a_link_that_trained_down_leaves_the_session_unqualified(session, monkeypatch):
    monkeypatch.setattr(FakeWatch, "inside", GEN3)
    receipt = session["run"]()
    assert receipt["status"] == "unqualified" and "generation 3" in receipt["link_problem"] and receipt["problems"] == []


@pytest.mark.parametrize("fast, named", [
    (lambda index: PROTOCOL["blocks"][index] == "before", "block 1, 2, 5, 6, 9"), (lambda index: index == 0, "block 1, 2, 3, 4"),
    (lambda index: index != 31, "block 31 showed")])
@pytest.mark.parametrize("slow", [IDLE, None])
def test_every_block_has_to_show_the_link_at_its_generation(session, monkeypatch, fast, named, slow):
    passing, calls = runner.run_program, []

    def run_program(command, timeout, mark=lambda: 0):
        if not Path(command[0]).name.endswith("-call"):
            return passing(command, timeout, mark)
        calls.append(command)
        if fast(len(calls) - 1):
            return passing(command, timeout, mark)
        received = session["watches"][0].received
        first = len(received)
        found = passing(command, timeout, mark)
        received[first:] = [(1.0, slow)] if slow else []
        return (*found[:3], (first, len(received)))
    monkeypatch.setattr(runner, "run_program", run_program)
    receipt = session["run"]()
    assert receipt["status"] == "unqualified" and named in receipt["link_problem"] and receipt["problems"] == []


def test_a_link_that_idles_lower_between_the_calls_is_kept_and_decides_nothing(session, monkeypatch):
    passing = runner.run_program

    def idling(command, timeout, mark=lambda: 0):
        found = passing(command, timeout, mark)
        if Path(command[0]).name.endswith("-check"):
            session["watches"][0].received.append((2.0, GEN3))
        return found
    monkeypatch.setattr(runner, "run_program", idling)
    receipt = session["run"]()
    assert receipt["status"] == "passed" and "link_problem" not in receipt
    rows = kept(session)["link.csv"].read_text(encoding="utf-8").splitlines()
    assert len([row for row in rows if row.startswith("during,,")]) == 31 and len(rows) == 1 + 32 + 32 + 2


def test_a_watch_that_does_not_start_leaves_the_session_unqualified(session, monkeypatch):
    def refuse(self):
        raise OSError("no nvidia-smi")
    monkeypatch.setattr(FakeWatch, "start", refuse)
    receipt = session["run"]()
    assert receipt["status"] == "unqualified" and len(receipt["blocks"]) == 32


def test_a_tree_or_a_program_that_changes_fails_the_session(session, monkeypatch):
    monkeypatch.setattr(runner, "tree_state", lambda tree, sources: state(tree.name, commit="e" * 40))
    passing = runner.run_program

    def rebuilt(command, timeout, mark=lambda: 0):
        Path(command[0]).write_bytes(b"rebuilt")
        return passing(command, timeout, mark)
    monkeypatch.setattr(runner, "run_program", rebuilt)
    receipt = session["run"]()
    assert receipt["status"] == "failed" and receipt["problems"] == ["changed during the session: the before tree, the after tree, a program"]
