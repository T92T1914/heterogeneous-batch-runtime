"""tools/run_host_check_compilers.py and its protocol. No test here builds or runs a benchmark."""
import hashlib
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


runner = load("run_host_check_compilers", ROOT / "tools" / "run_host_check_compilers.py")
PROTOCOL = runner.protocol_document()
CLOCK = "clock read ns 21.5\nclock step ns 100\n"
SETTINGS = json.loads((ROOT / PROTOCOL["checks"]["range check"]["receipt"]).read_text(encoding="utf-8"))["build_settings"]


def calibration(check, build="before"):
    """What a block writes to standard error. Only the finite check benchmark names the check it times."""
    return (f"check finite {runner.run_finite_check.TIMED[build]}\n" if check == "check finite" else "") + CLOCK


def block_text(check):
    """The output of one whole block of a check, each value telling its row."""
    plan = runner.block_plan(check, PROTOCOL)
    if check == "range check":
        lines = [",".join(runner.common.COLUMNS)]
        lines += [f"{c},{s},{i},{n},{100 + row},{200 + row}" for row, (c, s, i, n) in enumerate(runner.common.plan(plan))]
    else:
        lines = [",".join(runner.run_finite_check.COLUMNS)]
        lines += [f"{c},{s},{i},{100 + row},{'' if c == 'rejected' else 200 + row}"
                  for row, (c, s, i) in enumerate(runner.run_finite_check.plan(plan))]
    return "\n".join(lines) + "\n"


def test_protocol_names_the_sources_the_published_receipts_vouch_for():
    for check, name in (("range check", "range-check"), ("check finite", "finite-check")):
        receipt = json.loads((ROOT / "docs" / "evidence" / f"{name}-execution.json").read_text(encoding="utf-8"))
        entry = PROTOCOL["checks"][check]
        assert entry["benchmark_blob"] == receipt["benchmark_blob"]
        for build in ("before", "after"):
            assert {key: entry["builds"][build][key] for key in ("commit", "header_blob")} == {
                key: receipt["builds"][build][key] for key in ("commit", "header_blob")}
        assert PROTOCOL["compilers"]["msvc"]["id"] == receipt["compiler"]
        assert entry["receipt"] == f"docs/evidence/{name}-execution.json" and receipt["build_settings"] == SETTINGS


def test_every_program_runs_four_times_with_the_same_mean_position():
    order = runner.session_order(PROTOCOL)
    programs = [tuple(entry) for entry in PROTOCOL["round"]]
    assert len(set(programs)) == 12 and len(order) == 48
    assert {order.count(program) for program in programs} == {4}
    assert len({sum(i for i, entry in enumerate(order) if entry == program) for program in programs}) == 1


def test_wsl_path_maps_a_drive_and_refuses_anything_else():
    assert runner.wsl_path("C:\\work\\a b\\x") == "/mnt/c/work/a b/x"
    for path in ("work\\x", "\\\\server\\share\\x"):
        with pytest.raises(ValueError, match="drive letter"):
            runner.wsl_path(path)


def test_a_program_in_wsl_keeps_its_time_limit_inside_the_distribution():
    compilers = PROTOCOL["compilers"]
    assert runner.command_for("C:\\w\\bench", compilers["gcc"], "D", 120, "--run") == [
        "wsl.exe", "-d", "D", "--exec", "timeout", "-k", "5", "120", "/mnt/c/w/bench", "--run"]
    assert runner.command_for("C:\\w\\bench.exe", compilers["msvc"], "D", 120, "--run") == ["C:\\w\\bench.exe", "--run"]


def test_an_export_with_another_header_or_benchmark_is_refused(tmp_path):
    check = {"header": "h.hpp", "benchmark": "b.cpp", "benchmark_blob": runner.git_blob(b"bench\n")}
    named = {"commit": "c" * 40, "header_blob": None}
    (tmp_path / "b.cpp").write_bytes(b"bench\n")
    runner.check_export(tmp_path, check, named)
    (tmp_path / "h.hpp").write_bytes(b"header\n")
    with pytest.raises(SystemExit, match="the protocol names none"):
        runner.check_export(tmp_path, check, named)
    runner.check_export(tmp_path, check, {**named, "header_blob": runner.git_blob(b"header\n")})
    (tmp_path / "b.cpp").write_bytes(b"bench\r\n")
    with pytest.raises(SystemExit, match="b.cpp at ccccccc is"):
        runner.check_export(tmp_path, check, {**named, "header_blob": runner.git_blob(b"header\n")})


def finished(code=0, stdout="", stderr=CLOCK):
    return lambda command, **kwargs: runner.subprocess.CompletedProcess(command, code, stdout, stderr)


@pytest.mark.parametrize("check", list(PROTOCOL["checks"]))
def test_a_block_is_parsed_with_the_plan_of_its_own_benchmark(monkeypatch, check):
    plan = runner.block_plan(check, PROTOCOL)
    for build in ("before", "after"):
        monkeypatch.setattr(runner.subprocess, "run", finished(stdout=block_text(check), stderr=calibration(check, build)))
        record, rows = runner.run_block(["x"], check, build, plan, 9)
        named = {"timed": runner.run_finite_check.TIMED[build]} if check == "check finite" else {}
        assert record == {"exit_code": 0, **named, "clock_read_ns": 21.5, "clock_step_ns": 100.0} and len(rows) == 126
    other = next(name for name in PROTOCOL["checks"] if name != check)
    monkeypatch.setattr(runner.subprocess, "run", finished(stdout=block_text(other), stderr=calibration(check)))
    record, rows = runner.run_block(["x"], check, "before", plan, 9)
    assert rows == [] and "unexpected header" in record["problem"] and record["stdout"] == block_text(other)
    monkeypatch.setattr(runner.subprocess, "run", finished(code=124))
    assert runner.run_block(["x"], check, "before", plan, 9)[0]["problem"] == "exit code 124"


def test_a_finite_program_that_times_the_other_check_fails_its_block(monkeypatch):
    plan = runner.block_plan("check finite", PROTOCOL)
    for build, other in (("before", "after"), ("after", "before")):
        monkeypatch.setattr(runner.subprocess, "run", finished(stdout=block_text("check finite"), stderr=calibration("check finite", other)))
        record, rows = runner.run_block(["x"], "check finite", build, plan, 9)
        assert rows == [] and f"the {build} program times the" in record["problem"]
    monkeypatch.setattr(runner.subprocess, "run", finished(stdout=block_text("check finite"), stderr=CLOCK))
    assert "did not name the check" in runner.run_block(["x"], "check finite", "before", plan, 9)[0]["problem"]


@pytest.mark.parametrize("line", [
    "timeout: failed to run command '/mnt/c/Users/some one/w/bench': Permission denied",
    "cannot open C:\\Users\\some one\\w\\bench.exe",
    "cannot open c:/Users/some one/w/bench.exe",
    "no share \\\\wsl.localhost\\some one\\bench",
    "\0".join("cannot open C:\\Users\\some one\\bench"),
])
def test_a_failed_block_leaves_no_local_path_in_the_receipt(monkeypatch, line):
    plan = runner.block_plan("range check", PROTOCOL)
    for code in (126, 0):
        monkeypatch.setattr(runner.subprocess, "run", finished(code=code, stdout=line + "\nkept", stderr=line + "\nkept"))
        record, rows = runner.run_block(["x"], "range check", "before", plan, 9)
        text = json.dumps(record)
        assert rows == [] and record["problem"] and "some one" not in text and "bench" not in text
        assert record["stderr"].endswith("<path>\nkept")


@pytest.fixture
def session(tmp_path, monkeypatch):
    """A session with every git, build, load and program call replaced, in a temporary tree."""
    root = tmp_path / "tree"
    (root / "docs" / "evidence").mkdir(parents=True)
    for path in (runner.PROTOCOL, *(entry[key] for entry in PROTOCOL["checks"].values() for key in ("plan", "receipt"))):
        (root / path).write_bytes((ROOT / path).read_bytes())
    state = {"commit": "c" * 40, **{key: "b" * 40 for key in runner.WATCHED_BLOBS}, "dirty": ""}
    monkeypatch.setattr(runner, "tree_state", lambda root: dict(state))
    monkeypatch.setattr(runner.common, "git", lambda tree, *args: "a" * 40)
    monkeypatch.setattr(runner.common, "is_ancestor", lambda tree, older, newer: True)
    monkeypatch.setattr(runner, "export", lambda commit, folder, root: folder.mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(runner, "check_export", lambda folder, check, named: None)
    monkeypatch.setattr(runner.common, "processor", lambda: ("cpu", 7))
    monkeypatch.setattr(runner.run_finite_check, "wait_until_quiet", lambda limits: [{"attempt": 0, "load_percent": 7}])
    monkeypatch.setattr(runner, "load_reading", lambda label, distro: {**label, "load_percent": 7, "wsl_load_average": 0.1})
    calls = []

    def call(command, timeout=600):
        calls.append(command)
        if command[-1] == "--version":
            return next(c["version_line"] for c in PROTOCOL["compilers"].values() if c["command"] == command[-2]) + "\n"
        return 'NAME="x"\nPRETTY_NAME="Ubuntu 24.04"\n' if command[-1] == "/etc/os-release" else "6.0\n"

    def build(source, folder, compiler, targets, distro):
        folder.mkdir(parents=True, exist_ok=True)
        programs = [folder / target for target in targets]
        for program in programs:
            program.write_text(str(program), encoding="utf-8")
        return programs, compiler["id"], SETTINGS
    monkeypatch.setattr(runner, "call", call)
    monkeypatch.setattr(runner, "build", build)
    monkeypatch.setattr(runner, "command_for", lambda program, compiler, distro, seconds, *arguments: [str(program), *arguments])

    def run_block(command, check, build_name, plan, timeout):
        calls.append(command)
        assert timeout == (120 if Path(command[0]).parent.name == "msvc" else 150)
        return {"exit_code": 0, "clock_read_ns": 20.0, "clock_step_ns": 100.0}, runner.PARSERS[check](block_text(check), plan)
    monkeypatch.setattr(runner, "run_block", run_block)
    return root, tmp_path / "work", calls, state


def kept(root):
    evidence = root / "docs" / "evidence"
    return evidence / "host-check-compilers.csv", evidence / "host-check-compilers-execution.json"


def test_a_session_keeps_every_block_and_tests_every_after_build(session):
    root, work, calls, _ = session
    receipt, rows = runner.run(work, True, "D", root)
    samples, path = kept(root)
    assert receipt["status"] == "passed" and json.loads(path.read_text(encoding="utf-8")) == receipt
    assert [(b["check"], b["compiler"], b["build"]) for b in receipt["blocks"]] == runner.session_order(PROTOCOL)
    assert len(rows) == 48 * 126 and len(receipt["loads"]) == 49 and len(receipt["programs"]) == 12
    assert len({p["binary_sha256"] for p in receipt["programs"]}) == 12
    assert receipt["csv_sha256"] == hashlib.sha256(samples.read_bytes()).hexdigest()
    lines = samples.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(runner.EVIDENCE_COLUMNS) and lines[1] == "0,range check,gcc,before,plain,32,0,100,200"
    ran = [Path(command[0]) for command in calls if command[-1] == "--run"]
    assert [(path.name, path.parent.name, path.parent.parent.name) for path in ran] == [
        (PROTOCOL["checks"][check]["target"], compiler, PROTOCOL["checks"][check]["builds"][build]["commit"][:12])
        for check, compiler, build in runner.session_order(PROTOCOL)]
    tests = [command[0] for command in calls if command[0].endswith("_tests")]
    assert len(tests) == 6 and all(PROTOCOL["checks"][c]["builds"]["after"]["commit"][:12] in " ".join(tests) for c in PROTOCOL["checks"])
    assert str(work) not in path.read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="never overwritten"):
        runner.run(work.parent / "other", True, "D", root)


def test_build_only_times_nothing_and_needs_no_merge(session, monkeypatch):
    root, work, _, _ = session
    monkeypatch.setattr(runner.common, "is_ancestor", lambda *args: False)
    monkeypatch.setattr(runner, "run_block", lambda *args: pytest.fail("a block ran"))
    assert runner.run(work, False, "D", root, build_only=True) == (None, [])
    assert not any(path.exists() for path in kept(root))


@pytest.mark.parametrize("change, message", [
    (lambda patch, state, work: state.update(dirty=" M docs/x"), "uncommitted or untracked"),
    (lambda patch, state, work: patch.setattr(runner.common, "is_ancestor", lambda *args: False), "not merged into origin/main"),
    (lambda patch, state, work: patch.setattr(runner, "build", lambda source, folder, compiler, targets, distro: (
        [], "GNU 14.0.0", SETTINGS)), "the protocol names GNU 13.3.0"),
    (lambda patch, state, work: patch.setattr(runner, "build", lambda source, folder, compiler, targets, distro: (
        [folder] * len(targets), compiler["id"], SETTINGS if compiler["system"] == "windows" else {"at": str(folder)})), "differ in their settings"),
    (lambda patch, state, work: patch.setattr(runner, "build", lambda source, folder, compiler, targets, distro: (
        [folder] * len(targets), compiler["id"], {**SETTINGS, "CMAKE_CXX_FLAGS_RELEASE": "/O1"})), "settings of the published session"),
    (lambda patch, state, work: patch.setattr(runner, "call", lambda command, timeout=600: "clang 1.0\n"), "reports 'clang 1.0'"),
    (lambda patch, state, work: work.mkdir(), "the work folder exists"),
])
def test_a_session_that_is_not_ready_leaves_no_file(session, monkeypatch, change, message):
    root, work, _, state = session
    change(monkeypatch, state, work)
    with pytest.raises(SystemExit, match=message):
        runner.run(work, True, "D", root)
    assert not any(path.exists() for path in kept(root))


def test_a_session_needs_the_confirmation(session):
    root, work, _, _ = session
    with pytest.raises(SystemExit, match="confirm-desktop-load"):
        runner.run(work, False, "D", root)


def test_a_failed_block_marks_the_receipt_and_the_rest_still_runs(session, monkeypatch):
    root, work, _, _ = session
    good = runner.run_block
    numbers = iter(range(48))
    monkeypatch.setattr(runner, "run_block", lambda *args: ({"exit_code": 1, "problem": "exit code 1"}, []) if next(numbers) == 3 else good(*args))
    receipt, rows = runner.run(work, True, "D", root)
    assert receipt["status"] == "failed" and len(receipt["blocks"]) == 48 and len(rows) == 47 * 126


def test_an_interrupt_keeps_the_samples_so_far(session, monkeypatch):
    root, work, _, _ = session
    good = runner.run_block
    numbers = iter(range(48))

    def stop(*args):
        if next(numbers) == 2:
            raise KeyboardInterrupt
        return good(*args)
    monkeypatch.setattr(runner, "run_block", stop)
    with pytest.raises(KeyboardInterrupt):
        runner.run(work, True, "D", root)
    receipt = json.loads(kept(root)[1].read_text(encoding="utf-8"))
    assert receipt["status"] == "failed" and receipt["interrupted"] == "KeyboardInterrupt" and len(receipt["blocks"]) == 2


def test_a_program_that_changes_during_the_session_fails_it(session, monkeypatch):
    root, work, _, _ = session
    good = runner.run_block

    def change(command, *args):
        Path(command[0]).write_text("other", encoding="utf-8")
        return good(command, *args)
    monkeypatch.setattr(runner, "run_block", change)
    receipt, _ = runner.run(work, True, "D", root)
    assert receipt["status"] == "failed" and "changed during the session" in receipt["changed"]
