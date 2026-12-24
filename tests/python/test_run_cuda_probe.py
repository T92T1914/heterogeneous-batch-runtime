import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load("run_cuda_probe", ROOT / "tools" / "run_cuda_probe.py")
PROTOCOL = json.loads(runner.PROTOCOL.read_text(encoding="utf-8"))
SEPTEMBER = (ROOT / "docs" / "evidence" / "baseline-cuda.csv").read_bytes()
IDENTITY = {"source": "a" * 40, "source_tree": "b" * 40, "protocol_commit": "c" * 40}
GPU = "Stand in GPU, 1.0, 24564 MiB, 3 %, 100 MiB, 30"
IDLE = "2026/11/28 08:00:00.000, 1, 4, 4, 5, 16, 16, 9, 6100"
GEN4 = "2026/11/28 08:00:00.050, 4, 4, 4, 5, 16, 16, 31, 6900"
GEN3 = "2026/11/28 08:00:00.100, 3, 4, 4, 5, 16, 16, 30, 6900"
# The SHA-256 of src/cuda.cu and tools/cuda_benchmark.cpp at 7f3cda9, the source of the generation 4 run.
GEN4_SOURCES = {"src/cuda.cu": "ffbc21d40c601f4a29a1970666a2d22aff0101c7bbe29cd5dc27ed8c52909777",
                "tools/cuda_benchmark.cpp": "1d9b695a2822caa8f9a79899607647bfc02ec45e3fe014633c1e35e1f9052d18"}


def strip_probe(text):
    """The source with every HBR_PROBE block and every HBR_PROBE point taken out.

    The blocks are those under #ifdef HBR_PROBE_STEPS, HBR_PROBE_CONTEXT and the like, and those that
    define the points of docs/cuda-split-protocol.json. The points are HBR_PROBE, HBR_PROBE_CHECK and
    HBR_PROBE_WAIT_FOR_KERNELS, each standing as its own statement.
    """
    text = re.sub(r"#ifdef HBR_PROBE_\w+\n.*?#endif\n", "", text, flags=re.S)
    text = re.sub(r"#if defined\(HBR_PROBE_STEPS\)[^\n]*\n.*?#endif\n", "", text, flags=re.S)
    return re.sub(r" HBR_PROBE\w*\([^;]*\);", "", text)


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, encoding="utf-8", check=True).stdout


@pytest.mark.parametrize("receipt", ["cuda-probe-execution.json", "cuda-split-execution.json"])
def test_without_the_probe_the_sources_of_a_session_are_those_of_the_generation_4_run(receipt):
    # Read at the revision the session was built from, because src/cuda.cu has changed since both sessions.
    if git("rev-parse", "--is-shallow-repository").strip() != "false":
        pytest.skip("a shallow checkout does not hold the history")
    source = json.loads((ROOT / "docs" / "evidence" / receipt).read_text(encoding="utf-8"))["source"]
    for name, expected in GEN4_SOURCES.items():
        text = git("show", f"{source}:{name}")
        assert "HBR_PROBE" in text
        assert hashlib.sha256(strip_probe(text).encode("utf-8")).hexdigest() == expected, name


def test_without_the_probe_the_benchmark_is_still_the_one_of_the_generation_4_run():
    name = "tools/cuda_benchmark.cpp"
    text = (ROOT / name).read_text(encoding="utf-8")
    assert hashlib.sha256(strip_probe(text).encode("utf-8")).hexdigest() == GEN4_SOURCES[name]


def test_without_the_define_every_probe_point_is_an_empty_statement():
    text = (ROOT / "src" / "cuda.cu").read_text(encoding="utf-8")
    blocks = re.findall(r"#ifdef HBR_PROBE_STEPS\n(.*?)#endif\n", text, flags=re.S)
    assert len(blocks) == 1 and blocks[0].endswith("#else\n#define HBR_PROBE(step) ((void)0)\n")
    assert text.count("#define HBR_PROBE(") == 2
    # Every point stands as its own statement after a complete one, so the empty expansion changes nothing.
    assert all(re.search(r'[;{}] HBR_PROBE\("[^"]*"\);', line) for line in text.splitlines()
               if "HBR_PROBE(\"" in line and "#define" not in line)


def test_the_protocol_names_every_probe_point_and_no_other():
    named = set(re.findall(r'HBR_PROBE\("([^"]*)"\)', (ROOT / "src" / "cuda.cu").read_text(encoding="utf-8")))
    named |= set(re.findall(r'hbr::probe::point\("([^"]*)"\)',
                            (ROOT / "tools" / "cuda_benchmark.cpp").read_text(encoding="utf-8"))) - {"calibration"}
    # Check owner stands only in CudaHistogramContext::run, which the probe build never calls.
    # docs/cuda-split-protocol.json names it for its context build.
    assert named - {"check owner"} == {step for steps in PROTOCOL["steps"].values() for step in steps}
    for steps in PROTOCOL["steps"].values():
        assert steps[0] == "check input" and steps[-1] == "return and release result"
        assert len(steps) <= 64


def test_blocks_alternate_the_builds_in_a_balanced_order():
    blocks = PROTOCOL["blocks"]
    assert blocks == ["call", "probe", "probe", "call", "call", "probe", "probe", "call"]
    assert blocks == blocks[::-1] and blocks.count("call") == blocks.count("probe") == 4


def steps_text(skip=None):
    lines = [",".join(runner.STEP_HEADER[1:])]
    for workload, side, distribution, backend in runner.cuda_conditions():
        for iteration in range(PROTOCOL["iterations"]):
            for position, step in enumerate(PROTOCOL["steps"][workload]):
                if (workload, side, iteration, position) != skip:
                    lines.append(f"{workload},{side},{distribution},{backend},{iteration},{position},{step},1000")
    return ("\n".join(lines) + "\n").encode()


class FakeWatch:
    """Stands in for nvidia-smi. Lines keyed 0 are there once it starts, lines keyed n arrive by the
    runner's nth mark, and lines keyed after arrive one at a time as the runner waits."""

    lines = {0: [IDLE], 2: [GEN4], 9: [IDLE], 10: [GEN4], "after": [IDLE]}

    def __init__(self, link, clock=None):
        self.fields = link["fields"]
        self.received = []
        self.marks = 0
        self.pending = list(self.lines.get("after", []))

    def start(self):
        self.received.extend((0.0, line) for line in self.lines.get(0, []))

    def mark(self):
        self.marks += 1
        self.received.extend((float(self.marks), line) for line in self.lines.get(self.marks, []))
        return len(self.received)

    def readings(self):
        return sum(runner.run_cuda_gen4.is_reading(line, self.fields) for _, line in self.received)

    def wait_for(self, count, timeout=10):
        while self.readings() < count:
            if not self.pending:
                raise RuntimeError(f"nvidia-smi gave fewer than {count} link readings")
            self.received.append((99.0, self.pending.pop(0)))

    def stop(self):
        return list(self.received)


def stand_in(tmp_path, steps=None, exit_codes=None, rows=SEPTEMBER):
    """One script inside a CMake build tree that acts as either build, like the two benchmarks."""
    build = tmp_path / "build"
    version = build / "CMakeFiles" / "4.4.4"
    version.mkdir(parents=True)
    (version / "CMakeCXXCompiler.cmake").write_text(
        'set(CMAKE_CXX_COMPILER_ID "MSVC")\nset(CMAKE_CXX_COMPILER_VERSION "19.44.35228.0")\n', encoding="utf-8")
    (version / "CMakeCUDACompiler.cmake").write_text(
        'set(CMAKE_CUDA_COMPILER_ID "NVIDIA")\nset(CMAKE_CUDA_COMPILER_VERSION "13.2.86")\n', encoding="utf-8")
    (tmp_path / "rows.csv").write_bytes(rows)
    (tmp_path / "steps.csv").write_bytes(steps_text() if steps is None else steps)
    (tmp_path / "codes.json").write_text(json.dumps(exit_codes or {}), encoding="utf-8")
    script = build / "stand_in.py"
    script.write_text(
        "import json, sys\n"
        f"codes = json.load(open({str(tmp_path / 'codes.json')!r}))\n"
        f"count = {str(tmp_path / 'count.txt')!r}\n"
        "try:\n    block = int(open(count).read())\nexcept OSError:\n    block = 0\n"
        "open(count, 'w').write(str(block + 1))\n"
        "if sys.argv[1] == 'probe':\n"
        "    print('probe clock read ns 25.5', file=sys.stderr)\n"
        "    print('probe clock step ns 100', file=sys.stderr)\n"
        "    print('probe point ns 30.25', file=sys.stderr)\n"
        f"    open(sys.argv[3], 'wb').write(open({str(tmp_path / 'steps.csv')!r}, 'rb').read())\n"
        "print('NVIDIA GeForce RTX 4090 SM 8.9', file=sys.stderr)\n"
        f"sys.stdout.buffer.write(open({str(tmp_path / 'rows.csv')!r}, 'rb').read())\n"
        "sys.exit(codes.get(str(block), 0))\n", encoding="utf-8")
    commands = {b: [sys.executable, str(script), b] for b in runner.BUILDS}
    return commands, {b: script for b in runner.BUILDS}, build


COMMITTED = "2026-11-28T18:30:00-06:00"


def collect(tmp_path, steps=None, exit_codes=None, watch=FakeWatch, desktop_load=True, out=None, rows=SEPTEMBER,
            current="ninja: no work to do.", untracked=""):
    commands, binaries, build = stand_in(tmp_path, steps, exit_codes, rows)
    out = out or tmp_path / "evidence"
    clock = itertools.count(10.0, 0.25)
    receipt = runner.collect(commands, binaries, out, build, desktop_load, identity=lambda **_: dict(IDENTITY),
                             gpu=lambda: GPU, watch_type=watch, clock=lambda: next(clock),
                             commit_time=lambda commit: COMMITTED, current=lambda build_dir: current,
                             untracked=lambda: untracked)
    return receipt, out


def read(out, name):
    return list(csv.DictReader((out / name).read_text(encoding="utf-8").splitlines()))


def test_a_session_at_generation_4_passes_and_keeps_every_block(tmp_path):
    receipt, out = collect(tmp_path)
    assert receipt["status"] == "passed", receipt.get("validation_error") or receipt.get("link_problem")
    assert [b["build"] for b in receipt["blocks"]] == PROTOCOL["blocks"]
    assert all(b["gpu_before"] == GPU and b["gpu_after"] == GPU and b["exit_code"] == 0 for b in receipt["blocks"])
    calls, steps = read(out, "cuda-probe-calls.csv"), read(out, "cuda-probe-steps.csv")
    assert len(calls) == 8 * PROTOCOL["run_rows"]
    per_block = sum(len(PROTOCOL["steps"][c[0]]) for c in runner.cuda_conditions()) * PROTOCOL["iterations"]
    assert len(steps) == 4 * per_block and per_block == 3006
    assert {r["block"] for r in steps} == {"1", "2", "5", "6"}
    assert receipt["calls_sha256"] == hashlib.sha256((out / "cuda-probe-calls.csv").read_bytes()).hexdigest()
    assert receipt["steps_sha256"] == hashlib.sha256((out / "cuda-probe-steps.csv").read_bytes()).hexdigest()
    phases = [(r["phase"], r["block"]) for r in receipt["pcie_link_readings"]]
    assert phases == [("before", None), ("during", 0), ("during", None), ("during", 4), ("after", None)]
    assert runner.calibration(receipt) == [{"probe clock read ns": 25.5, "probe clock step ns": 100.0,
                                            "probe point ns": 30.25}] * 4
    assert receipt["protocol_committed_utc"] == COMMITTED and receipt["build_dry_run"] == "ninja: no work to do."
    runner.validate_session(calls, steps, PROTOCOL)


def test_a_probe_block_missing_one_step_is_invalid_and_still_written(tmp_path):
    receipt, out = collect(tmp_path, steps=steps_text(skip=("stencil3x3", 1024, 5, 26)))
    assert receipt["status"] == "invalid" and "steps" in receipt["validation_error"]
    assert (out / "cuda-probe-steps.csv").exists()


def test_a_block_that_prints_nothing_is_still_written(tmp_path):
    receipt, out = collect(tmp_path, rows=b"", exit_codes={str(i): 1 for i in range(8)})
    assert receipt["status"] == "failed" and (out / "cuda-probe-calls.csv").read_text() == ",".join(runner.CALL_HEADER) + "\n"


def test_other_columns_or_steps_out_of_order_are_invalid(tmp_path):
    receipt, _ = collect(tmp_path / "columns", rows=SEPTEMBER.replace(b"host_total_ms", b"total_ms", 1))
    assert receipt["status"] == "invalid"
    lines = steps_text().decode().splitlines(keepends=True)
    lines[2], lines[3] = lines[3], lines[2]
    receipt, _ = collect(tmp_path / "order", steps="".join(lines).encode())
    assert receipt["status"] == "invalid" and "steps" in receipt["validation_error"]


def test_nothing_runs_from_a_stale_build_or_with_untracked_sources(tmp_path):
    with pytest.raises(SystemExit, match="not up to date"):
        collect(tmp_path / "stale", current="[1/2] Building CXX object")
    with pytest.raises(SystemExit, match="not committed"):
        collect(tmp_path / "untracked", untracked="?? src/extra.hpp")


def test_a_failed_block_is_written_with_its_exit_code(tmp_path):
    receipt, out = collect(tmp_path, exit_codes={"5": 3})
    assert receipt["status"] == "failed" and receipt["blocks"][5]["exit_code"] == 3
    assert len(read(out, "cuda-probe-calls.csv")) == 8 * PROTOCOL["run_rows"]


def test_a_link_that_trained_down_or_no_confirmation_is_unqualified(tmp_path):
    down = type("Watch", (FakeWatch,), {"lines": {0: [IDLE], 2: [GEN4], 6: [GEN3], "after": [IDLE]}})
    receipt, _ = collect(tmp_path / "link", watch=down)
    assert receipt["status"] == "unqualified" and "generation 3" in receipt["link_problem"]
    receipt, _ = collect(tmp_path / "load", desktop_load=False)
    assert receipt["status"] == "unqualified"


def test_nothing_runs_over_an_earlier_attempt(tmp_path):
    _, out = collect(tmp_path / "first")
    with pytest.raises(SystemExit, match="earlier cuda-probe attempt"):
        collect(tmp_path / "second", out=out)


def test_the_session_check_refuses_swapped_or_missing_blocks(tmp_path):
    _, out = collect(tmp_path)
    calls, steps = read(out, "cuda-probe-calls.csv"), read(out, "cuda-probe-steps.csv")
    swapped = [dict(r, build="probe") if r["block"] == "0" else r for r in calls]
    with pytest.raises(ValueError, match="another build"):
        runner.validate_session(swapped, steps, PROTOCOL)
    with pytest.raises(ValueError, match="blocks in order"):
        runner.validate_session(calls[PROTOCOL["run_rows"]:], steps, PROTOCOL)
    moved = [dict(r, block="0") if r["block"] == "1" else r for r in steps]
    with pytest.raises(ValueError, match="call build and has step rows"):
        runner.validate_session(calls, moved, PROTOCOL)
    with pytest.raises(ValueError, match="invalid step time"):
        runner.validate_steps([dict(r, ns="-5") if i == 7 else r for i, r in enumerate(runner.split_block(steps, 1))],
                              PROTOCOL)
