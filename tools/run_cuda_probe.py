"""Run the fixed cost probe in its eight blocks and write its samples and execution receipt.

docs/cuda-probe-protocol.json fixes the session. Blocks of hbr_cuda_bench, the call
build, alternate with blocks of hbr_cuda_probe_bench, the same benchmark built with
a host clock point after every step of each CUDA call. nvidia-smi reads the card's
link, utilization and memory in use for the whole session, and one reading of the
card comes before and after each block.

The receipt names the source, the protocol commit, both binaries and the compilers.
It records no process list, because the measuring computer is a shared desktop. The
person who starts the run confirms with --confirm-desktop-load, after checking the
processes privately, that no game is running.

A session that fails, times out or breaks the protocol is still written, with its
status and its error text. The runner refuses to write over an earlier attempt.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import report_pinned  # noqa: E402
import run_cuda_gen4  # noqa: E402
import run_pinned  # noqa: E402

PROTOCOL = ROOT / "docs" / "cuda-probe-protocol.json"
CALL_HEADER = ["block", "build", *run_cuda_gen4.HEADER]
STEP_HEADER = ["block", "workload", "side", "distribution", "backend", "iteration", "position", "step", "ns"]
BUILDS = ("call", "probe")


def cuda_conditions():
    """The CUDA (workload, side, distribution, backend) groups of one block, in the benchmark's order."""
    return [c for c in run_cuda_gen4.conditions() if c[3] != "cpu_optimized_2"]


def step_lists(protocol, build):
    """The steps of each workload a build records, or None for a build with no probe point.

    docs/cuda-probe-protocol.json lists the steps of its one probe build by workload. A protocol with
    several probe builds lists them by build.
    """
    steps = protocol["steps"]
    if build in steps:
        return steps[build]
    if build == "probe" and "masked_reduce" in steps:
        return steps
    return None


def builds_of(protocol):
    """Every build the protocol's blocks run, in the order of its first block."""
    return list(dict.fromkeys(protocol["blocks"]))


def validate_steps(rows, protocol, steps=None):
    """Raise ValueError unless the rows are every step of every CUDA call of one probe block, in order."""
    steps = protocol["steps"] if steps is None else steps
    if not rows or list(rows[0]) != STEP_HEADER[1:]:
        raise ValueError(f"the step columns are not {','.join(STEP_HEADER[1:])}")
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("a step row has more or fewer fields than the header")
    expected = []
    for workload, side, distribution, backend in cuda_conditions():
        for iteration in range(protocol["iterations"]):
            for position, step in enumerate(steps[workload]):
                expected.append((workload, side, distribution, backend, iteration, position, step))
    actual = [(r["workload"], int(r["side"]), r["distribution"], r["backend"], int(r["iteration"]),
               int(r["position"]), r["step"]) for r in rows]
    if actual != expected:
        raise ValueError("the steps are not the protocol's steps of every CUDA call in the benchmark's order")
    for r in rows:
        if not r["ns"].isdigit():
            raise ValueError(f"invalid step time {r['ns']!r} for {r['workload']} at {r['side']}")


def prefixed(text, block, build=None):
    """The header and the data lines of one block's CSV, with its block, and for call rows its build, put
    in front of each data line. A block that printed nothing gives no header and no lines."""
    lines = text.splitlines()
    if not lines:
        return None, []
    front = f"{block},{build}," if build else f"{block},"
    return lines[0], [front + line for line in lines[1:] if line]


def committed_utc(commit):
    """When a commit was made, as git records it."""
    return run_pinned.git("show", "-s", "--format=%cI", commit)


def build_is_current(build_dir):
    """The last line of a dry run of the build, which reads no work to do only when both binaries are
    up to date with the source they were built from."""
    result = subprocess.run(["cmake", "--build", str(build_dir), "--", "-n"], capture_output=True, text=True,
                            timeout=120)
    lines = (result.stdout + result.stderr).strip().splitlines()
    return lines[-1] if result.returncode == 0 and lines else f"cmake --build exit {result.returncode}"


def untracked_sources(protocol_path=PROTOCOL):
    """Files under the sources the benchmarks are built from that git does not track."""
    return run_pinned.git("status", "--porcelain", "--untracked-files=all", "--", "src", "include", "tools",
                          "CMakeLists.txt", Path(protocol_path).resolve().relative_to(ROOT).as_posix())


def split_block(rows, block, build=None):
    """The rows of one block, without the columns this runner put in front."""
    found = [r for r in rows if r["block"] == str(block) and (build is None or r["build"] == build)]
    return [{k: v for k, v in r.items() if k not in ("block", "build")} for r in found]


def validate_session(call_rows, step_rows, protocol):
    """Raise ValueError unless both files hold every block of the protocol, each one valid."""
    blocks = protocol["blocks"]
    if [r["block"] for r in call_rows] != [str(i) for i, _ in enumerate(blocks) for _ in range(protocol["run_rows"])]:
        raise ValueError("the call rows are not the protocol's blocks in order")
    if any(r["build"] != blocks[int(r["block"])] for r in call_rows):
        raise ValueError("a call row names another build than its block")
    for index, build in enumerate(blocks):
        run_cuda_gen4.validate(split_block(call_rows, index, build), protocol)
        steps = split_block(step_rows, index)
        lists = step_lists(protocol, build)
        if lists is not None:
            validate_steps(steps, protocol, lists)
        elif steps:
            raise ValueError(f"block {index} ran the call build and has step rows")


def phase_of(index, marks):
    """before, during or after the session, and the block a reading arrived in, from its place in the stream."""
    if index < marks[0][0]:
        return "before", None
    if index >= marks[-1][1]:
        return "after", None
    for block, (first, last) in enumerate(marks):
        if first <= index < last:
            return "during", block
    return "during", None


def collect(commands, binaries, out_dir, build_dir, desktop_load, identity=run_pinned.source_identity,
            gpu=run_pinned.gpu_state, protocol_path=PROTOCOL, watch_type=run_cuda_gen4.Watch,
            clock=time.perf_counter, commit_time=committed_utc, current=build_is_current,
            untracked=None, environment=None):
    """Run every block with the link watched, then write both CSV files and the receipt. Returns the receipt.

    commands maps each build to the command that starts it, and binaries to the file it runs. environment,
    when given, returns more fields for the receipt, read once before the first block.
    """
    out_dir, protocol_path = Path(out_dir), Path(protocol_path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    builds = builds_of(protocol)
    link = protocol["pcie_link"]
    name = protocol["evidence_name"]
    calls_name, steps_name, receipt_name = f"{name}-calls.csv", f"{name}-steps.csv", f"{name}-execution.json"
    if any((out_dir / n).exists() for n in (calls_name, steps_name, receipt_name)):
        raise SystemExit(f"An earlier {name} attempt is in {out_dir}. Rename and keep it first.")
    source = identity(protocol=protocol_path)
    if (untracked() if untracked else untracked_sources(protocol_path)):
        raise SystemExit("Files the benchmarks are built from are not committed. Commit or remove them first.")
    dry_run = current(build_dir)
    if "no work to do" not in dry_run:
        raise SystemExit(f"The build is not up to date with the source: {dry_run}")
    receipt = {"schema_version": 1, **source, "protocol_committed_utc": commit_time(source["protocol_commit"]),
               "build_dry_run": dry_run, "protocol_sha256": run_pinned.sha256(protocol_path.read_bytes()),
               "binary_sha256": {b: run_pinned.sha256(Path(binaries[b]).read_bytes()) for b in builds},
               "compilers": run_pinned.compilers(binaries["call"], build_dir), "cpu": platform.processor(),
               "os": platform.platform(), "desktop_load_confirmed": bool(desktop_load),
               "pcie_link": {"generation": link["generation"], "width": link["width"]}}
    if any(run_pinned.compilers(binaries[b], build_dir) != receipt["compilers"] for b in builds if b != "call"):
        raise SystemExit("The binaries come from different builds.")
    if environment is not None:
        receipt.update(environment())
    out_dir.mkdir(parents=True, exist_ok=True)
    watch = watch_type(link, clock=clock)
    watch_errors = []
    started = run_pinned.guarded(watch.start)
    if started is None:
        before = run_pinned.guarded(lambda: watch.wait_for(1))
        if before is not None:
            watch_errors.append(f"before the session: {before}")
    else:
        watch_errors.append(f"nvidia-smi did not start: {started}")
    receipt["started_utc"] = run_pinned.now()
    blocks, marks, call_lines, step_lines, headers = [], [], [], [], set()
    begin = clock()
    try:
        with tempfile.TemporaryDirectory() as scratch:
            for index, build in enumerate(protocol["blocks"]):
                entry = {"index": index, "build": build, "gpu_before": run_pinned.guarded(gpu)}
                steps_path = Path(scratch) / f"steps-{index}.csv"
                stepped = step_lists(protocol, build) is not None
                command = [*commands[build], "--run", *([str(steps_path)] if stepped else [])]
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                first, block_begin = (watch.mark() if started is None else 0), clock()
                try:
                    stdout, stderr = process.communicate(timeout=protocol["limits"]["measurement_timeout_seconds"])
                    entry["exit_code"] = process.returncode
                except subprocess.TimeoutExpired:
                    process.kill()
                    stdout, stderr = process.communicate()
                    entry["exit_code"] = "timeout"
                finally:
                    last, block_end = (watch.mark() if started is None else 0), clock()
                    if process.poll() is None:
                        process.kill()
                        process.wait(timeout=30)
                marks.append((first, last))
                entry["seconds"] = round(block_end - block_begin, 4)
                entry["stdout_sha256"] = run_pinned.sha256(stdout)
                entry["stderr"] = stderr.decode("utf-8", "replace").strip().splitlines()
                header, lines = prefixed(stdout.decode("utf-8", "replace"), index, build)
                if header is not None:
                    headers.add(("call", header))
                call_lines += lines
                if stepped:
                    data = steps_path.read_bytes() if steps_path.exists() else b""
                    entry["steps_sha256"] = run_pinned.sha256(data)
                    if data:
                        header, lines = prefixed(data.decode("utf-8", "replace"), index)
                        if header is not None:
                            headers.add(("steps", header))
                        step_lines += lines
                entry["gpu_after"] = run_pinned.guarded(gpu)
                blocks.append(entry)
    finally:
        end = clock()
        entries = []
        if started is None:
            after = run_pinned.guarded(lambda: watch.wait_for(watch.readings() + 1))
            if after is not None:
                watch_errors.append(f"after the session: {after}")
            stopped = run_pinned.guarded(watch.stop)
            if isinstance(stopped, list):
                entries = stopped
            else:
                watch_errors.append(f"stopping nvidia-smi: {stopped}")
    calls = (",".join(CALL_HEADER) + "\n" + "".join(line + "\n" for line in call_lines)).encode("utf-8")
    steps = (",".join(STEP_HEADER) + "\n" + "".join(line + "\n" for line in step_lines)).encode("utf-8")
    # The samples reach disk before any step that could still fail.
    (out_dir / calls_name).write_bytes(calls)
    (out_dir / steps_name).write_bytes(steps)
    receipt["finished_utc"] = run_pinned.now()
    receipt["session_seconds"] = round(end - begin, 4)
    receipt["blocks"] = blocks
    receipt["calls_sha256"] = run_pinned.sha256(calls)
    receipt["steps_sha256"] = run_pinned.sha256(steps)
    readings, unread = [], []
    for index, (arrived, line) in enumerate(entries):
        phase, block = phase_of(index, marks) if marks else ("before", None)
        try:
            readings.append({**run_cuda_gen4.reading(line, link["fields"]), "phase": phase, "block": block,
                             "seconds_from_start": round(arrived - begin, 4)})
        except ValueError:
            unread.append(line)
    receipt["pcie_link_readings"] = readings
    if unread:
        receipt["pcie_link_unread"] = unread
    if watch_errors:
        receipt["pcie_link_watch_errors"] = watch_errors
    current = run_pinned.guarded(lambda: identity(check_clean=False, protocol=protocol_path)["source"])
    receipt["source_unchanged"] = current == receipt["source"]
    status = "passed" if all(b["exit_code"] == 0 for b in blocks) else "failed"
    if status == "passed":
        try:
            expected = {("call", ",".join(run_cuda_gen4.HEADER)), ("steps", ",".join(STEP_HEADER[1:]))}
            if headers != expected:
                raise ValueError("a block printed other columns than the protocol's")
            validate_session(list(csv.DictReader(calls.decode("utf-8").splitlines())),
                             list(csv.DictReader(steps.decode("utf-8").splitlines())), protocol)
        except (ValueError, TypeError) as error:
            status, receipt["validation_error"] = "invalid", str(error)
    if status == "passed" and not (receipt["source_unchanged"] and receipt["desktop_load_confirmed"]):
        status = "unqualified"
    if status == "passed":
        problem = (report_pinned.link_problem(readings, link["generation"], link["width"])
                   or run_cuda_gen4.watch_problem(watch_errors, readings, unread, link["generation"], link["width"]))
        if problem:
            status, receipt["link_problem"] = "unqualified", problem
    receipt["status"] = status
    (out_dir / receipt_name).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


CALIBRATION = ("probe clock read ns", "probe clock step ns", "probe point ns")


def calibration(receipt, stepped=("probe",)):
    """For each block of a probe build, the mean clock read, the smallest clock step and the mean probe
    point it printed, in nanoseconds."""
    found = []
    for block in receipt["blocks"]:
        if block["build"] in stepped:
            values = {}
            for name in CALIBRATION:
                lines = [line for line in block["stderr"] if line.startswith(name + " ")]
                if len(lines) != 1:
                    raise ValueError(f"block {block['index']} printed no single line {name!r}")
                value = float(lines[0].rsplit(" ", 1)[1])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"block {block['index']} printed an invalid {name!r}")
                values[name] = value
            found.append(values)
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("build_dir", type=Path, help="the CMake build that holds both benchmarks")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "evidence")
    parser.add_argument("--confirm-desktop-load", action="store_true",
                        help="I checked privately that no game is running and only the usual desktop applications use the GPU")
    args = parser.parse_args(argv)
    suffix = ".exe" if platform.system() == "Windows" else ""
    binaries = {"call": args.build_dir / f"hbr_cuda_bench{suffix}", "probe": args.build_dir / f"hbr_cuda_probe_bench{suffix}"}
    receipt = collect({b: [str(path)] for b, path in binaries.items()}, binaries, args.out_dir, args.build_dir,
                      args.confirm_desktop_load)
    print(f"{receipt['status']}: {len(receipt['blocks'])} blocks, receipt in {args.out_dir / 'cuda-probe-execution.json'}")
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
