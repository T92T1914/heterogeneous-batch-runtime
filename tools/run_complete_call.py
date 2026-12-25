"""Run the session of docs/complete-call-protocol.json and keep its samples with a receipt.

Run it from the after tree, a clean checkout of main that holds the protocol and the forecast, and
name the before tree, a clean checkout of the revision the protocol gives:

    python tools/run_complete_call.py --before <tree> --confirm-desktop-load

Each tree needs a Release build of its CUDA targets in build/cuda. The runner builds nothing. It
refuses to start while the after tree lacks the protocol or the forecast or is not on origin/main,
while the before tree is at another commit, while a source the protocol names has another git id in
either tree, while either tree has an uncommitted or untracked file under src, include, tools, tests,
CMakeLists.txt or docs, while the forecast differs from its script, while either build is out of date
or the two differ in compiler, toolkit, generator, flags or options, while a contract test of either
build fails, or while a file it would write already exists.

It then waits until the processor and the card have read under the protocol's lines three times in a
row and runs the blocks in the protocol's order. Each block is hbr_cuda_bench and then the host check
benchmark, both from the block's own build. nvidia-smi reads the card's link, load and memory for the
whole session. The runner writes complete-call-calls.csv, complete-call-checks.csv,
complete-call-link.csv and complete-call-execution.json under docs/evidence in the after tree. Once
the first block has started, a failed block, a timeout or an interrupt still leaves the samples of
every program that had ended and a receipt marked failed. It changes no setting.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import report_pinned  # noqa: E402
import run_cuda_gen4  # noqa: E402
import run_cuda_probe  # noqa: E402
import run_cuda_split  # noqa: E402
import run_finite_check  # noqa: E402
import run_pinned  # noqa: E402
import run_range_check  # noqa: E402

common = run_range_check
PROTOCOL = "docs/complete-call-protocol.json"
FORECAST = "docs/evidence/complete-call-forecast.json"
# What the session needs from the after tree besides the sources the protocol names.
HELD = {"protocol_blob": PROTOCOL, "forecast_blob": FORECAST, "runner_blob": "tools/run_complete_call.py",
        "analysis_blob": "tools/report_complete_call.py", "forecast_script_blob": "tools/forecast_complete_call.py"}
BUILD_DIR = Path("build") / "cuda"
BUILDS = ("before", "after")
SAME_BUILD = (*common.SAME_BUILD, "CMAKE_BUILD_TYPE", "CMAKE_CUDA_FLAGS", "CMAKE_CUDA_FLAGS_RELEASE",
              "CMAKE_CUDA_ARCHITECTURES", "HBR_AVX2", "HBR_CUDA", "HBR_SYCL", "HBR_PYTHON")
CALL_COLUMNS = ["block", "build", *run_cuda_gen4.HEADER]
CHECK_COLUMNS = ["block", "build", "condition", "side", "iteration", "finite_ns", "range_ns"]
LINK_COLUMNS = ["phase", "block", "seconds_from_start", "timestamp", *report_pinned.LINK_KEYS, *run_cuda_gen4.LOAD_KEYS]


def protocol_document(root=ROOT):
    return json.loads((root / PROTOCOL).read_text(encoding="utf-8"))


def git_id(tree, path, read=common.git):
    """The id git gives a file or a folder at HEAD, or None when the tree does not hold it."""
    listed = read(tree, "ls-tree", "HEAD", "--", path)
    return listed.split()[2] if listed else None


def tree_state(tree, sources, read=common.git):
    """The commit, the git ids the session depends on and whether the watched paths are clean, for one tree."""
    return {"commit": read(tree, "rev-parse", "HEAD"), "sources": {path: git_id(tree, path, read) for path in sources},
            **{key: git_id(tree, path, read) for key, path in HELD.items()},
            "dirty": read(tree, "status", "--porcelain", "--untracked-files=all", "--", *common.WATCHED)}


def check_trees(states, protocol):
    """Every way the two trees fail the protocol. An empty list means none."""
    problems = []
    for name in BUILDS:
        state, named = states[name], protocol["builds"][name]
        if state["dirty"]:
            problems.append(f"the {name} tree has uncommitted or untracked files: {state['dirty'].splitlines()[0]}")
        for path, expected in named["sources"].items():
            if state["sources"].get(path) != expected:
                problems.append(f"the {name} tree's {path} is {state['sources'].get(path) or 'absent'}, the protocol names {expected}")
    if states["before"]["commit"] != protocol["builds"]["before"]["commit"]:
        problems.append(f"the before tree is at {states['before']['commit']}, the protocol names "
                        f"{protocol['builds']['before']['commit']}")
    problems += [f"the after tree does not hold {path}" for key, path in HELD.items() if states["after"][key] is None]
    return problems


def refuse_unless_ready(trees, protocol, confirm_desktop_load):
    """Every condition that must hold before a build is looked at. Returns the two states and the commits."""
    if not confirm_desktop_load:
        raise SystemExit("confirm with --confirm-desktop-load that no game is running and the desktop load is the usual one")
    states = {name: tree_state(trees[name], protocol["builds"][name]["sources"]) for name in BUILDS}
    problems = check_trees(states, protocol)
    if not common.is_ancestor(trees["after"], "HEAD", "origin/main"):
        problems.append("the after tree is not on main as origin/main gives it")
    if problems:
        raise SystemExit("refused:\n" + "\n".join(f"  {problem}" for problem in problems))
    check = subprocess.run([sys.executable, str(trees["after"] / HELD["forecast_script_blob"])], capture_output=True, text=True)
    if check.returncode != 0:
        raise SystemExit("refused: the forecast differs from its script")
    commits = {}
    for name, path in (("protocol", PROTOCOL), ("forecast", FORECAST)):
        commit = common.git(trees["after"], "log", "-1", "--format=%H", "--", path)
        commits.update({f"{name}_commit": commit,
                        f"{name}_committed_utc": common.git(trees["after"], "show", "-s", "--format=%cI", commit)})
    return states, commits


def build_record(tree, targets):
    """The programs of one build with its compilers and settings, refused unless it is up to date with its tree."""
    build = tree / BUILD_DIR
    if not (build / "CMakeCache.txt").exists():
        raise SystemExit(f"refused: no build in {BUILD_DIR.as_posix()} of the tree. Configure and build it first")
    cache = common.cmake_cache(build)
    if Path(cache.get("CMAKE_HOME_DIRECTORY", "")).resolve() != tree.resolve():
        raise SystemExit("refused: the build was configured from another tree")
    try:
        common.build_settings(cache)
    except ValueError as error:
        raise SystemExit(f"refused: {error}") from None
    current = run_cuda_probe.build_is_current(build)
    if "no work to do" not in current:
        raise SystemExit(f"refused: the build is not up to date with its tree: {current}")
    suffix = ".exe" if platform.system() == "Windows" else ""
    programs = {role: build / f"{target}{suffix}" for role, target in targets.items()}
    missing = [path.name for path in programs.values() if not path.exists()]
    if missing:
        raise SystemExit(f"refused: the build holds no {' or '.join(missing)}")
    return {"programs": programs, "compilers": run_pinned.compilers(programs["call"], build),
            "settings": {key: cache.get(key, "") for key in SAME_BUILD}}


def contract_tests(tree):
    """How many contract tests of the build passed. Refused unless every one did."""
    result = subprocess.run(["ctest", "--test-dir", str(tree / BUILD_DIR), "--output-on-failure"], capture_output=True,
                            text=True, timeout=600)
    passed = re.search(r"100% tests passed.* out of (\d+)", result.stdout)
    if result.returncode != 0 or not passed:
        raise SystemExit(f"refused: the contract tests did not pass, ctest exit {result.returncode}")
    return int(passed[1])


def gpu_load():
    """The card's utilization in percent, read once with nvidia-smi."""
    result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], check=True,
                            capture_output=True, text=True, timeout=30)
    return int(result.stdout.strip())


def load_reading(label, processor=common.processor, gpu=gpu_load):
    """The processor's and the card's load. A reading that fails is kept as its error and stops nothing."""
    found = common.load_reading(label, processor)
    try:
        return {**found, "gpu_percent": gpu()}
    except (subprocess.SubprocessError, OSError, ValueError) as error:
        return {**found, "gpu_percent": None, "gpu_problem": common.failure(error)}


def wait_until_quiet(limits, read=load_reading, pause=time.sleep):
    """Load readings up to the first run of quiet ones the protocol asks for. Refused when none comes."""
    readings, quiet = [], 0
    for attempt in range(limits["quiet_attempts"]):
        if attempt:
            pause(limits["quiet_pause_seconds"])
        reading = read({"attempt": attempt})
        readings.append(reading)
        under = all(reading[key] is not None and reading[key] < limits[limit]
                    for key, limit in (("load_percent", "quiet_percent"), ("gpu_percent", "quiet_gpu_percent")))
        quiet = quiet + 1 if under else 0
        if quiet == limits["quiet_readings"]:
            return readings
    raise SystemExit(f"the processor and the card never read under their lines {limits['quiet_readings']} times in a row, and "
                     "no sample was taken")


def check_rows(text, build, root=ROOT):
    """The rows of the build's host check benchmark, refused unless they follow that benchmark's own protocol."""
    if build == "before":
        parsed = run_range_check.parse_block(text, run_range_check.protocol_document(root / "docs" / "range-check-protocol.json"))
    else:
        parsed = run_finite_check.parse_block(text, run_finite_check.protocol_document(root / "docs" / "finite-check-protocol.json"))
    return [{key: row[key] for key in CHECK_COLUMNS[2:]} for row in parsed]


def check_calibration(text, build):
    """The clock figures of one host check run. The after program also names the check it was built with."""
    if build == "before":
        return run_range_check.parse_calibration(text)
    found = run_finite_check.parse_calibration(text)
    if found.pop("timed") != "header":
        raise ValueError("the after program times the old check")
    return found


def run_program(command, timeout, mark=lambda: 0):
    """One program's record and its standard output, with the watch marked at its start and its end."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    first, begin = mark(), time.perf_counter()
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        code = process.returncode
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
        code = "timeout"
    finally:
        if process.poll() is None:
            # Only an interrupt reaches here with the program still running.
            process.kill()
            process.wait(timeout=30)
    record = {"exit_code": code, "seconds": round(time.perf_counter() - begin, 4), "stdout_sha256": common.sha256(stdout)}
    return record, stdout.decode("utf-8", "replace"), stderr.decode("utf-8", "replace"), (first, mark())


def run_calls(programs, protocol, mark=lambda: 0):
    """The complete calls of one block: their record, their rows as printed and the watch marks around them."""
    record, stdout, stderr, marks = run_program([str(programs["call"]), "--run"], protocol["limits"]["measurement_timeout_seconds"], mark)
    record["stderr"] = stderr.strip().splitlines()
    lines = stdout.splitlines()
    try:
        if record["exit_code"] != 0:
            raise ValueError(f"exit code {record['exit_code']}")
        run_cuda_gen4.validate(list(csv.DictReader(lines)), protocol)
    except (ValueError, TypeError) as error:
        record["problem"] = str(error)
    return record, [line for line in lines[1:] if line], marks


def run_checks(programs, build, protocol, root=ROOT):
    """The host checks of one block: their record and their rows, or the raw output when the program failed."""
    record, stdout, stderr, _ = run_program([str(programs["check"]), "--run"], protocol["limits"]["measurement_timeout_seconds"])
    rows = []
    try:
        if record["exit_code"] != 0:
            raise ValueError(f"exit code {record['exit_code']}")
        record.update(check_calibration(stderr, build))
        rows = check_rows(stdout, build, root)
    except ValueError as error:
        record.update(problem=str(error), stdout=stdout, stderr=stderr)
    return record, rows


def keep(paths, receipt, **texts):
    """Write each text to its file and its SHA-256 to the receipt."""
    for key, text in texts.items():
        data = text.encode("utf-8")
        paths[key].write_bytes(data)
        receipt[f"{key}_sha256"] = common.sha256(data)


def link_summary(entries, marks, begin, fields):
    """Every nvidia-smi line as a reading with the phase and the block it arrived in, and the lines that are none."""
    readings, unread = [], []
    for index, (arrived, line) in enumerate(entries):
        phase, block = run_cuda_probe.phase_of(index, marks) if marks else ("before", None)
        try:
            readings.append({**run_cuda_gen4.reading(line, fields), "phase": phase, "block": block,
                             "seconds_from_start": round(arrived - begin, 4)})
        except ValueError:
            unread.append(line)
    return readings, unread


def link_problem(readings, blocks, link):
    """Why the link does not qualify a session of this many blocks, or None when it does.

    Only the readings that arrived during a block's complete calls count, because the card may lower its link
    between them. Every block needs one at the protocol's generation and width, or one build could have run
    on a slower link than the other."""
    during = [reading for reading in readings if reading["block"] is not None]
    problem = report_pinned.link_problem(during, link["generation"], link["width"])
    if problem:
        return problem
    seen = {r["block"] for r in during if (r["gen_current"], r["width_current"]) == (link["generation"], link["width"])}
    missing = [str(index) for index in range(blocks) if index not in seen]
    if missing:
        return (f"no reading during the calls of block {', '.join(missing)} showed generation {link['generation']} "
                f"with {link['width']} lanes")
    return None


def session_changes(trees, states, protocol, binaries, hashes, written):
    """What changed in the trees or the programs since the session began, as problems. An error counts as a change.

    written names the files this session wrote before the check, which are no change of the after tree."""
    def now(build):
        found = tree_state(trees[build], protocol["builds"][build]["sources"])
        return {**found, "dirty": "\n".join(line for line in found["dirty"].splitlines() if line[3:] not in written)}
    try:
        changed = [f"the {build} tree" for build in BUILDS if now(build) != states[build]]
        changed += [] if binaries() == hashes else ["a program"]
    except (subprocess.SubprocessError, OSError) as error:
        changed = [f"a tree or a program could not be read, {common.failure(error)}"]
    return [f"changed during the session: {', '.join(changed)}"] if changed else []


def csv_text(columns, rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def run(before_tree, confirm_desktop_load, after_tree=ROOT, watch_type=run_cuda_gen4.Watch):
    if not (after_tree / PROTOCOL).exists():
        raise SystemExit(f"refused: the after tree does not hold {PROTOCOL}")
    protocol = protocol_document(after_tree)
    name, link = protocol["evidence_name"], protocol["pcie_link"]
    evidence = after_tree / "docs" / "evidence"
    paths = {key: evidence / f"{name}-{ending}" for key, ending in
             (("calls", "calls.csv"), ("checks", "checks.csv"), ("link", "link.csv"), ("receipt", "execution.json"))}
    for path in paths.values():
        if path.exists():
            raise SystemExit(f"{path.name} exists. An earlier attempt is never overwritten")
    trees = {"before": before_tree, "after": after_tree}
    states, commits = refuse_unless_ready(trees, protocol, confirm_desktop_load)
    built = {build: build_record(trees[build], protocol["builds"][build]["targets"]) for build in BUILDS}
    for key in ("compilers", "settings"):
        if built["before"][key] != built["after"][key]:
            raise SystemExit(f"refused: the two builds differ in their {key}")
    tests = {build: contract_tests(trees[build]) for build in BUILDS}

    def binaries():
        return {build: {role: common.sha256(path.read_bytes()) for role, path in built[build]["programs"].items()}
                for build in BUILDS}

    hashes = binaries()
    receipt = {
        "schema_version": 1, "evidence_name": name, "status": "failed", **commits,
        "protocol_sha256": common.sha256(common.lf_bytes(after_tree / PROTOCOL)),
        "forecast_sha256": common.sha256(common.lf_bytes(after_tree / FORECAST)),
        "builds": {build: {"commit": states[build]["commit"], "sources": states[build]["sources"],
                           "contract_tests_passed": tests[build], "binary_sha256": hashes[build]} for build in BUILDS},
        "held": {key: states["after"][key] for key in HELD},
        "compilers": built["after"]["compilers"], "build_settings": built["after"]["settings"],
        "processor": common.processor()[0], "os": platform.platform(), "gpu": run_pinned.gpu_state(),
        "driver_version": run_cuda_split.driver_version(), "gpu_scheduling": run_cuda_split.gpu_scheduling(),
        "desktop_load_confirmed": True, "pcie_link": {"generation": link["generation"], "width": link["width"]},
        "quiet_readings": wait_until_quiet(protocol["limits"]),
    }
    watch, watch_errors, started = watch_type(link), [], "not started"
    loads, blocks, call_lines, checks, marks, problems = [], [], [], [], [], []
    receipt["started_utc"], begin = common.utc_now(), watch.clock()
    try:
        started = run_pinned.guarded(watch.start)
        if started is None:
            problem = run_pinned.guarded(lambda: watch.wait_for(1))
            if problem is not None:
                watch_errors.append(f"before the session: {problem}")
        else:
            watch_errors.append(f"nvidia-smi did not start: {started}")
        mark = watch.mark if started is None else (lambda: 0)
        loads.append(load_reading({"before_block": 0}))
        for index, build in enumerate(protocol["blocks"]):
            # Each program's record and rows are kept as soon as it ends, so an interrupt in the next one loses nothing.
            blocks.append({"block": index, "build": build})
            record, lines, marked = run_calls(built[build]["programs"], protocol, mark)
            blocks[-1]["call"] = record
            call_lines += [f"{index},{build},{line}" for line in lines]
            marks.append(marked)
            record, rows = run_checks(built[build]["programs"], build, protocol, after_tree)
            blocks[-1]["check"] = record
            checks += [{"block": index, "build": build, **row} for row in rows]
            problems += [f"block {index}: {blocks[-1][part]['problem']}" for part in ("call", "check") if "problem" in blocks[-1][part]]
            loads.append(load_reading({"after_block": index}))
    except BaseException as error:
        # An interrupt or anything else unforeseen still leaves the samples so far and a failed receipt.
        receipt["interrupted"] = common.failure(error)
        problems.append("the session was interrupted")
        raise
    finally:
        receipt["finished_utc"] = common.utc_now()

        def write_receipt(**fields):
            text = json.dumps({**receipt, **fields, "loads": loads, "blocks": blocks}, indent=2) + "\n"
            paths["receipt"].write_text(text, encoding="utf-8", newline="\n")

        try:
            if blocks:
                # The samples and a failed receipt reach disk before any step that takes time or could still fail.
                keep(paths, receipt, calls="\n".join([",".join(CALL_COLUMNS), *call_lines]) + "\n",
                     checks=csv_text(CHECK_COLUMNS, checks))
                write_receipt(problems=[*problems, "the session did not finish closing"])
            if started is None:
                after = run_pinned.guarded(lambda: watch.wait_for(watch.readings() + 1))
                if after is not None:
                    watch_errors.append(f"after the session: {after}")
        finally:
            # nvidia-smi does not end with this process, so it is stopped whatever happened before.
            entries = run_pinned.guarded(watch.stop)
        if not isinstance(entries, list):
            if started is None:
                watch_errors.append(f"stopping nvidia-smi: {entries}")
            entries = []
        if blocks:
            readings, unread = link_summary(entries, marks, begin, link["fields"])
            keep(paths, receipt, link=csv_text(LINK_COLUMNS, readings))
            written = {f"docs/evidence/{path.name}" for path in paths.values()}
            problems += session_changes(trees, states, protocol, binaries, hashes, written)
            trouble = (link_problem(readings, len(marks), link)
                       or run_cuda_gen4.watch_problem(watch_errors, readings, unread, link["generation"], link["width"]))
            if trouble:
                receipt["link_problem"] = trouble
            receipt.update(status="failed" if problems else "unqualified" if trouble else "passed", problems=problems,
                           loads=loads, blocks=blocks, link_unread=unread, link_watch_errors=watch_errors)
            write_receipt()
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--before", required=True, type=Path, help="a clean tree at the before revision of the protocol")
    parser.add_argument("--confirm-desktop-load", action="store_true",
                        help="confirm that no game is running and the desktop load is the usual one")
    args = parser.parse_args(argv)
    receipt = run(args.before.resolve(), args.confirm_desktop_load)
    print(f"session {receipt['status']}, {len(receipt['blocks'])} blocks")
    for problem in [*receipt["problems"], receipt.get("link_problem")]:
        if problem:
            print(f"  {problem}")
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
