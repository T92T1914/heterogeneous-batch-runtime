import csv
import importlib.util
import itertools
import json
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


split = load("run_cuda_split", ROOT / "tools" / "run_cuda_split.py")
forecast = load("forecast_cuda_split", ROOT / "tools" / "forecast_cuda_split.py")
probe_tests = load("probe_tests", ROOT / "tests" / "python" / "test_run_cuda_probe.py")
runner = split.run_cuda_probe
PROTOCOL = json.loads(split.PROTOCOL.read_text(encoding="utf-8"))
PROBE_PROTOCOL = json.loads(runner.PROTOCOL.read_text(encoding="utf-8"))
BUILDS = ("call", "probe", "wait", "context")
STEPPED = ("probe", "wait", "context")


def test_the_blocks_run_four_of_each_build_in_a_balanced_order():
    blocks = PROTOCOL["blocks"]
    assert runner.builds_of(PROTOCOL) == list(BUILDS) == list(split.TARGETS)
    assert all(blocks.count(b) == 4 for b in BUILDS) and len(blocks) == 16
    assert blocks[:8] == blocks[8:] and blocks[:8] == blocks[:8][::-1]


def test_the_probe_build_records_the_steps_of_the_published_session():
    assert PROTOCOL["steps"]["probe"] == PROBE_PROTOCOL["steps"]
    assert runner.step_lists(PROBE_PROTOCOL, "probe") == PROBE_PROTOCOL["steps"]
    assert runner.step_lists(PROBE_PROTOCOL, "call") is None and runner.step_lists(PROTOCOL, "call") is None


def test_the_wait_and_context_builds_differ_from_the_probe_only_where_the_protocol_says():
    probe, wait, context = (PROTOCOL["steps"][b] for b in STEPPED)
    for workload, steps in probe.items():
        changed = list(wait[workload])
        assert changed.count("wait for kernels") == 1
        index = changed.index("wait for kernels")
        assert changed[index - 1] == "cudaEventRecord" and changed[index + 1] == "cudaMemcpyAsync to host"
        changed.remove("wait for kernels")
        if workload == "masked_reduce":
            assert changed[0] == "check finite" and context[workload][0] == "check finite"
            assert changed[1:] == steps and context[workload][1:] == steps
        else:
            assert changed == steps
    assert context["stencil3x3"] == probe["stencil3x3"]
    reuse = context["tile_histogram"]
    assert reuse[0] == "check owner" and reuse[-1] == "return and release result"
    assert reuse.count("cudaEventRecord") == probe["tile_histogram"].count("cudaEventRecord") == 4
    assert not set(reuse) & set(forecast.CONTEXT_DROPPED)
    assert set(reuse) - {"check owner"} == set(forecast.CONTEXT_SHARED)


def test_every_step_the_protocol_names_has_its_point_in_the_source():
    cuda = (ROOT / "src" / "cuda.cu").read_text(encoding="utf-8")
    bench = (ROOT / "tools" / "cuda_benchmark.cpp").read_text(encoding="utf-8")
    named = set(re.findall(r'HBR_PROBE\("([^"]*)"\)', cuda))
    named |= set(re.findall(r'HBR_PROBE_CHECK\("([^"]*)"\)', cuda))
    named |= set(re.findall(r'hbr::probe::point\("([^"]*)"\)', cuda + bench)) - {"calibration"}
    assert named == {s for build in PROTOCOL["steps"].values() for steps in build.values() for s in steps}
    # Each new point is its own statement after a complete one, so its empty expansion changes nothing.
    for macro in ("HBR_PROBE_CHECK", "HBR_PROBE_WAIT_FOR_KERNELS"):
        uses = [line for line in cuda.splitlines() if macro + "(" in line and "#define" not in line]
        assert uses and all(re.search(rf"[;{{}}] {macro}\([^;]*\);", line) for line in uses)
        assert f"#define {macro}(" in cuda and cuda.count(f"#define {macro}(") == 2
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "hbr_cuda_probe_wait_bench PRIVATE HBR_PROBE_STEPS=1 HBR_PROBE_CHECKS=1 HBR_PROBE_WAIT=1" in cmake
    assert "hbr_cuda_probe_context_bench PRIVATE HBR_PROBE_STEPS=1 HBR_PROBE_CHECKS=1 HBR_PROBE_CONTEXT=1" in cmake


def test_the_committed_forecast_is_what_the_script_writes():
    # The predictions are committed before the session. If the file and the script disagree, one of them changed.
    assert forecast.FORECAST.read_text(encoding="utf-8") == forecast.forecast_output()


def test_the_forecast_covers_every_question_once():
    document = json.loads(forecast.FORECAST.read_text(encoding="utf-8"))
    entries = document["predictions"]
    keys = [(e["build"], e["workload"], e["distribution"], e["backend"], e["side"], e["measure"]) for e in entries]
    assert len(keys) == len(set(keys)) == 18 * 3 + 3 * 2 * 3 + 12 * (len(forecast.CONTEXT_SHARED) + 1)
    assert document["miss_line"] == 0.25 and document["source_session"]["protocol_commit"] == \
        json.loads((ROOT / "docs" / "evidence" / "cuda-probe-execution.json").read_text(encoding="utf-8"))["protocol_commit"]
    by_key = {k: e for k, e in zip(keys, entries)}
    for (build, workload, distribution, backend, side, measure), entry in by_key.items():
        assert ("predicted_ms" in entry) != ("not_predicted" in entry)
        if measure == "wait for kernels and cudaMemcpyAsync to host":
            parts = [by_key[(build, workload, distribution, backend, side, m)]["predicted_ms"]
                     for m in ("wait for kernels", "cudaMemcpyAsync to host")]
            assert sum(parts) == pytest.approx(entry["predicted_ms"], abs=2e-9)
        if measure == "check finite and check input":
            parts = [by_key[(build, workload, distribution, backend, side, m)]["predicted_ms"]
                     for m in ("check finite", "check input, the range check alone")]
            assert sum(parts) == pytest.approx(entry["predicted_ms"], abs=2e-9)
    assert not any(e["measure"] == "check owner" for e in entries)


def test_the_scheduling_setting_is_read_as_it_is():
    assert split.gpu_scheduling(lambda: 2) == {"registry_value": 2, "reading": "on"}
    assert split.gpu_scheduling(lambda: 1) == {"registry_value": 1, "reading": "off"}
    assert split.gpu_scheduling(lambda: 7)["reading"] == "unknown value"

    def absent():
        raise FileNotFoundError

    assert split.gpu_scheduling(absent) == {"registry_value": None, "reading": "not set"}


def test_no_session_starts_before_its_forecast_is_in_the_source_history(monkeypatch):
    status = {"text": ""}
    monkeypatch.setattr(split.run_pinned, "git", lambda *args: status["text"] if args[0] == "status" else "f" * 40)
    identity = lambda **_: {"source": "a" * 40}  # noqa: E731
    found = split.environment(identity=identity, ancestor=lambda commit, source: True, scheduling=lambda: {"reading": "on"},
                              driver=lambda: "621.40")
    assert found["forecast_commit"] == "f" * 40 and found["driver_version"] == "621.40"
    assert found["forecast_sha256"] == split.run_pinned.sha256(forecast.FORECAST.read_bytes())
    with pytest.raises(SystemExit, match="not in the history"):
        split.environment(identity=identity, ancestor=lambda commit, source: False)
    status["text"] = " M docs/evidence/cuda-split-forecast.json"
    with pytest.raises(SystemExit, match="differs from its commit"):
        split.environment(identity=identity, ancestor=lambda commit, source: True)
    monkeypatch.setattr(split.run_pinned, "git", lambda *args: "")
    with pytest.raises(SystemExit, match="not committed"):
        split.environment(identity=identity, ancestor=lambda commit, source: True)


def steps_text(build):
    lines = [",".join(runner.STEP_HEADER[1:])]
    for workload, side, distribution, backend in runner.cuda_conditions():
        for iteration in range(PROTOCOL["iterations"]):
            for position, step in enumerate(PROTOCOL["steps"][build][workload]):
                lines.append(f"{workload},{side},{distribution},{backend},{iteration},{position},{step},1000")
    return ("\n".join(lines) + "\n").encode()


def stand_in(tmp_path, steps_for=steps_text):
    """One script inside a CMake build tree that acts as each of the four builds."""
    build = tmp_path / "build"
    version = build / "CMakeFiles" / "4.4.4"
    version.mkdir(parents=True)
    (version / "CMakeCXXCompiler.cmake").write_text(
        'set(CMAKE_CXX_COMPILER_ID "MSVC")\nset(CMAKE_CXX_COMPILER_VERSION "19.44.35228.0")\n', encoding="utf-8")
    (version / "CMakeCUDACompiler.cmake").write_text(
        'set(CMAKE_CUDA_COMPILER_ID "NVIDIA")\nset(CMAKE_CUDA_COMPILER_VERSION "13.2.86")\n', encoding="utf-8")
    (tmp_path / "rows.csv").write_bytes(probe_tests.SEPTEMBER)
    for name in STEPPED:
        (tmp_path / f"steps-{name}.csv").write_bytes(steps_for(name))
    script = build / "stand_in.py"
    script.write_text(
        "import sys\n"
        "if len(sys.argv) == 4:\n"
        "    print('probe clock read ns 25.5', file=sys.stderr)\n"
        "    print('probe clock step ns 100', file=sys.stderr)\n"
        "    print('probe point ns 30.25', file=sys.stderr)\n"
        f"    open(sys.argv[3], 'wb').write(open({str(tmp_path)!r} + '/steps-' + sys.argv[1] + '.csv', 'rb').read())\n"
        f"sys.stdout.buffer.write(open({str(tmp_path / 'rows.csv')!r}, 'rb').read())\n", encoding="utf-8")
    commands = {b: [sys.executable, str(script), b] for b in BUILDS}
    return commands, {b: script for b in BUILDS}, build


class Watch(probe_tests.FakeWatch):
    lines = {0: [probe_tests.IDLE], 2: [probe_tests.GEN4], 20: [probe_tests.GEN4], "after": [probe_tests.IDLE]}


def collect(tmp_path, steps_for=steps_text, untracked=""):
    commands, binaries, build = stand_in(tmp_path, steps_for)
    clock = itertools.count(10.0, 0.25)
    out = tmp_path / "evidence"
    receipt = runner.collect(commands, binaries, out, build, True, identity=lambda **_: dict(probe_tests.IDENTITY),
                             gpu=lambda: probe_tests.GPU, protocol_path=split.PROTOCOL, watch_type=Watch,
                             clock=lambda: next(clock), commit_time=lambda commit: probe_tests.COMMITTED,
                             current=lambda build_dir: "ninja: no work to do.", untracked=lambda: untracked,
                             environment=lambda: {"gpu_scheduling": {"registry_value": 2, "reading": "on"}})
    return receipt, out


def read(out, name):
    return list(csv.DictReader((out / name).read_text(encoding="utf-8").splitlines()))


def test_a_split_session_keeps_the_steps_of_every_probe_build(tmp_path):
    receipt, out = collect(tmp_path)
    assert receipt["status"] == "passed", receipt.get("validation_error") or receipt.get("link_problem")
    assert [b["build"] for b in receipt["blocks"]] == PROTOCOL["blocks"]
    assert set(receipt["binary_sha256"]) == set(BUILDS) and receipt["gpu_scheduling"]["reading"] == "on"
    calls, steps = read(out, "cuda-split-calls.csv"), read(out, "cuda-split-steps.csv")
    assert len(calls) == 16 * PROTOCOL["run_rows"]
    stepped_blocks = {str(i) for i, b in enumerate(PROTOCOL["blocks"]) if b in STEPPED}
    assert {r["block"] for r in steps} == stepped_blocks
    assert len(runner.calibration(receipt, STEPPED)) == 12
    runner.validate_session(calls, steps, PROTOCOL)


def test_a_probe_build_that_records_another_builds_steps_is_invalid(tmp_path):
    receipt, _ = collect(tmp_path, steps_for=lambda name: steps_text("probe"))
    assert receipt["status"] == "invalid" and "steps" in receipt["validation_error"]


def test_the_split_session_refuses_uncommitted_sources(tmp_path):
    with pytest.raises(SystemExit, match="not committed"):
        collect(tmp_path, untracked="?? docs/cuda-split-protocol.json")
