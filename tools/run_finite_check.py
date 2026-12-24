"""Run the session of docs/finite-check-protocol.json and keep its samples with a receipt.

Run it from the after tree, the change that holds the candidate check, and name the before
tree, a clean checkout of main at or after the merge of the protocol:

    python tools/run_finite_check.py --before <tree> --confirm-desktop-load

Each tree needs a Release build of the project in its build folder, configured from that
tree with no sanitizer. The runner refuses to start while either tree has an uncommitted or
untracked file under src, include, tools, tests, CMakeLists.txt or docs, while the candidate
header is not the one the protocol names in the after tree or exists at all in the before tree,
while the benchmark, range check header, protocol, forecast, runner or a script of the analysis
differs between the trees, while the before tree is not on origin/main with the protocol merged, while the
forecast differs from its script, while the two builds differ in compiler, generator, flags or
sanitizer settings, while a program names the other check, or while a file it would write already
exists. It builds hbr_finite_check_bench in both trees, waits until the processor's load has read
under the protocol's line three times in a row, runs the eight blocks in the protocol's order,
checks every row against the plan and writes docs/evidence/finite-check.csv and
docs/evidence/finite-check-execution.json in the after tree.
Once the first block has started, a failed block, a timeout or an interrupt still leaves both
files, with the receipt marked failed. It changes no setting.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_range_check as common  # noqa: E402

PROTOCOL = ROOT / "docs" / "finite-check-protocol.json"
FORECAST = ROOT / "docs" / "evidence" / "finite-check-forecast.json"
HEADER = "include/hbr/detail/finite.hpp"
BENCHMARK = "tools/finite_check_benchmark.cpp"
SHARED = {"benchmark_blob": BENCHMARK, "range_header_blob": common.HEADER, "protocol_blob": "docs/finite-check-protocol.json",
          "forecast_blob": "docs/evidence/finite-check-forecast.json", "runner_blob": "tools/run_finite_check.py",
          "analysis_blob": "tools/report_finite_check.py", "forecast_script_blob": "tools/forecast_finite_check.py",
          "miss_rule_blob": "tools/report_range_check.py"}
# What each build says about the check it was compiled with.
TIMED = {"before": "loop", "after": "header"}
STEPS = ("finite", "range")
COLUMNS = ["condition", "side", "iteration", "finite_ns", "range_ns"]
EVIDENCE_COLUMNS = ["block", "build"] + COLUMNS


def protocol_document(path=PROTOCOL):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(protocol):
    """The rows one block writes, in order, as (condition, side, iteration)."""
    rows = [(condition, side, iteration) for side in protocol["square_sides"] for condition in protocol["conditions"]
            for iteration in range(protocol["iterations"])]
    if len(rows) != protocol["rows_per_block"]:
        raise ValueError(f"the plan has {len(rows)} rows and the protocol says {protocol['rows_per_block']}")
    return rows


def whole(text):
    """A field of digits alone, so a sign, a space or a decimal point is refused."""
    if not (text.isascii() and text.isdigit()):
        raise ValueError(f"{text!r} is not a whole number")
    return int(text)


def parse_block(text, protocol):
    """The rows of one block's standard output, refused unless they follow the plan exactly.

    range_ns is None on the rejected input, where the range check does not run."""
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if header != COLUMNS:
        raise ValueError(f"unexpected header {header}")
    rows = list(reader)
    expected = plan(protocol)
    if len(rows) != len(expected):
        raise ValueError(f"expected {len(expected)} rows, found {len(rows)}")
    parsed = []
    for number, (row, want) in enumerate(zip(rows, expected), start=1):
        if len(row) != len(COLUMNS):
            raise ValueError(f"row {number} has {len(row)} fields")
        try:
            place = (row[0], whole(row[1]), whole(row[2]))
            finite = whole(row[3])
            ranged = None if want[0] == "rejected" and row[4] == "" else whole(row[4])
        except ValueError as error:
            raise ValueError(f"row {number}: {error}") from None
        if place != want:
            raise ValueError(f"row {number} is {place}, the plan gives {want}")
        if want[0] == "rejected" and ranged is not None:
            raise ValueError(f"row {number} times a range check on the rejected input")
        parsed.append(dict(zip(COLUMNS, (*place, finite, ranged))))
    return parsed


def parse_calibration(text):
    """The clock figures of one block and the check it was built with."""
    found = common.parse_calibration(text)
    timed = [line.removeprefix("check finite ") for line in text.splitlines() if line.startswith("check finite ")]
    if len(timed) != 1:
        raise ValueError(f"the block did not name the check it timed: {text!r}")
    return {"timed": timed[0], **found}


def summarize(rows):
    """Median and quartiles in nanoseconds of the warm samples, by build, condition, side and step."""
    groups = {}
    for row in rows:
        if int(row["iteration"]) == 0:
            continue
        for step in STEPS:
            if row[f"{step}_ns"] not in (None, ""):
                groups.setdefault((row["build"], row["condition"], int(row["side"]), step), []).append(int(row[f"{step}_ns"]))
    summary = {}
    for key, samples in sorted(groups.items()):
        lower, median, upper = statistics.quantiles(samples, n=4, method="inclusive")
        summary[key] = {"count": len(samples), "lower": lower, "median": median, "upper": upper}
    return summary


def faster(summary, protocol):
    """The protocol's rule: lower plain medians of check finite at every size, and separate middle halves at the largest."""
    def value(build, side, name):
        return summary[(build, "plain", side, "finite")][name]

    sides = protocol["square_sides"]
    medians = all(value("after", side, "median") < value("before", side, "median") for side in sides)
    return medians and value("after", max(sides), "upper") < value("before", max(sides), "lower")


def blob(tree, path, read):
    """The blob git holds for a path at HEAD, or None when the tree has no such file."""
    listed = read(tree, "ls-tree", "HEAD", "--", path)
    return listed.split()[2] if listed else None


def tree_state(tree, read=common.git):
    """The commit, the blobs the session depends on and whether the watched paths are clean, for one tree."""
    return {"commit": read(tree, "rev-parse", "HEAD"), "header_blob": blob(tree, HEADER, read),
            **{key: blob(tree, path, read) for key, path in SHARED.items()}, "cmake_blob": blob(tree, "CMakeLists.txt", read),
            "dirty": read(tree, "status", "--porcelain", "--untracked-files=all", "--", *common.WATCHED)}


def check_trees(before, after, protocol):
    """Every way the two trees fail the protocol or each other. An empty list means none."""
    problems = []
    for name, state in (("before", before), ("after", after)):
        if state["dirty"]:
            problems.append(f"the {name} tree has uncommitted or untracked files: {state['dirty'].splitlines()[0]}")
        named = protocol["builds"][name]["header_blob"]
        if state["header_blob"] != named:
            problems.append(f"the {name} tree's {HEADER} is {state['header_blob'] or 'absent'}, the protocol names {named or 'none'}")
    for key, path in SHARED.items():
        if before[key] is None or before[key] != after[key]:
            problems.append(f"the two trees do not hold the same {path}")
    return problems


def wait_until_quiet(limits, read=common.processor, pause=time.sleep):
    """Load readings up to the first run of quiet ones the protocol asks for. Refused when none comes."""
    readings, quiet = [], 0
    for attempt in range(limits["quiet_attempts"]):
        if attempt:
            pause(limits["quiet_pause_seconds"])
        reading = common.load_reading({"attempt": attempt}, read)
        readings.append(reading)
        load = reading["load_percent"]
        quiet = quiet + 1 if load is not None and load < limits["quiet_percent"] else 0
        if quiet == limits["quiet_readings"]:
            return readings
    raise SystemExit(f"the processor never read under {limits['quiet_percent']} percent {limits['quiet_readings']} times in a "
                     "row, and no sample was taken")


def check_program(binary, build):
    """Refuse a program built with the other check, which a build that missed a new header can leave behind."""
    result = subprocess.run([str(binary), "--name"], capture_output=True, text=True, timeout=60)
    if result.returncode != 0 or result.stdout.strip() != TIMED[build]:
        raise SystemExit(f"refused: the {build} program does not hold the {TIMED[build]} check. Build its tree again from an "
                         "empty build folder")


def run_block(binary, build, protocol):
    """One block: its record for the receipt and its rows, or the problem and the raw output when it fails."""
    record, rows = {}, []
    try:
        result = subprocess.run([str(binary), "--run"], capture_output=True, text=True,
                                timeout=protocol["limits"]["measurement_timeout_seconds"])
        record["exit_code"] = result.returncode
        try:
            if result.returncode != 0:
                raise ValueError(f"exit code {result.returncode}")
            record.update(parse_calibration(result.stderr))
            if record["timed"] != TIMED[build]:
                raise ValueError(f"the {build} program times the {record['timed']} and not the {TIMED[build]}")
            rows = parse_block(result.stdout, protocol)
        except ValueError as error:
            rows = []
            record.update(problem=str(error), stdout=result.stdout, stderr=result.stderr)
    except (subprocess.TimeoutExpired, OSError) as error:
        record["problem"] = common.failure(error)
    return record, rows


def refuse_unless_ready(before_tree, after_tree, protocol, confirm_desktop_load):
    """Every condition that must hold before a build. Returns the two states and the commit of the protocol."""
    if not confirm_desktop_load:
        raise SystemExit("confirm with --confirm-desktop-load that no game is running and the desktop load is the usual one")
    before, after = tree_state(before_tree), tree_state(after_tree)
    problems = check_trees(before, after, protocol)
    protocol_commit = common.git(before_tree, "log", "-1", "--format=%H", "--", SHARED["protocol_blob"], SHARED["forecast_blob"])
    if not (common.is_ancestor(before_tree, protocol_commit, "origin/main")
            and common.is_ancestor(before_tree, "HEAD", "origin/main")):
        problems.append("the before tree is not main with the protocol merged, as origin/main gives it")
    if not common.is_ancestor(after_tree, protocol_commit, "HEAD"):
        problems.append("the after tree does not hold the protocol commit")
    if problems:
        raise SystemExit("refused:\n" + "\n".join(f"  {problem}" for problem in problems))
    check = subprocess.run([sys.executable, str(after_tree / "tools" / "forecast_finite_check.py")], capture_output=True, text=True)
    if check.returncode != 0:
        raise SystemExit("refused: the forecast differs from its script")
    return before, after, protocol_commit


def run(before_tree, confirm_desktop_load, after_tree=ROOT):
    protocol = protocol_document(after_tree / SHARED["protocol_blob"])
    evidence = after_tree / "docs" / "evidence"
    csv_path = evidence / f"{protocol['evidence_name']}.csv"
    receipt_path = evidence / f"{protocol['evidence_name']}-execution.json"
    for path in (csv_path, receipt_path):
        if path.exists():
            raise SystemExit(f"{path.name} exists. An earlier attempt is never overwritten")
    before, after, protocol_commit = refuse_unless_ready(before_tree, after_tree, protocol, confirm_desktop_load)
    trees = {"before": (before_tree, before), "after": (after_tree, after)}
    built = {name: common.build_benchmark(tree, protocol["benchmark"]["target"]) for name, (tree, _) in trees.items()}
    if built["before"][1:] != built["after"][1:]:
        raise SystemExit("refused: the two trees were built with different compilers or settings")
    for name, found in built.items():
        check_program(found[0], name)
    _, compiler, settings = built["after"]
    binaries = {name: common.sha256(found[0].read_bytes()) for name, found in built.items()}
    name, _ = common.processor()
    quiet = wait_until_quiet(protocol["limits"])
    started = common.utc_now()
    loads = [common.load_reading({"before_block": 0})]
    blocks, rows = [], []
    state = {"status": "passed"}
    try:
        for index, build in enumerate(protocol["blocks"]):
            record, block_rows = run_block(built[build][0], build, protocol)
            if "problem" in record:
                state["status"] = "failed"
            blocks.append({"block": index, "build": build, **record})
            rows.extend({"block": index, "build": build, **row} for row in block_rows)
            loads.append(common.load_reading({"after_block": index}))
    except BaseException as error:
        # An interrupt or anything else unforeseen still leaves the samples so far and a failed receipt.
        state.update(status="failed", interrupted=common.failure(error))
        raise
    finally:
        finished = common.utc_now()
        for label, (tree, kept) in trees.items():
            try:
                changed = tree_state(tree) != kept or common.sha256(built[label][0].read_bytes()) != binaries[label]
            except (subprocess.SubprocessError, OSError) as error:
                changed = common.failure(error)
            if changed:
                state["status"] = "failed"
                blocks.append({"problem": f"the {label} tree or its program changed during the session or could not be read: "
                                          f"{changed}"})
        out = io.StringIO(newline="")
        writer = csv.DictWriter(out, fieldnames=EVIDENCE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        csv_bytes = out.getvalue().encode("utf-8")
        csv_path.write_bytes(csv_bytes)
        receipt = {
            "schema_version": 1,
            "evidence_name": protocol["evidence_name"],
            **state,
            "started_utc": started,
            "finished_utc": finished,
            "protocol_sha256": common.sha256(common.lf_bytes(after_tree / SHARED["protocol_blob"])),
            "forecast_sha256": common.sha256(common.lf_bytes(after_tree / SHARED["forecast_blob"])),
            "protocol_commit": protocol_commit,
            "benchmark_blob": after["benchmark_blob"],
            "range_header_blob": after["range_header_blob"],
            "builds": {label: {"commit": kept["commit"], "header_blob": kept["header_blob"], "cmake_blob": kept["cmake_blob"],
                               "binary_sha256": binaries[label]} for label, (_, kept) in trees.items()},
            "compiler": compiler,
            "build_settings": settings,
            "processor": name,
            "desktop_load_confirmed": True,
            "quiet_readings": quiet,
            "loads": loads,
            "blocks": blocks,
            "csv_sha256": common.sha256(csv_bytes),
        }
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    return receipt, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--before", required=True, type=Path, help="a clean tree of main with the protocol merged")
    parser.add_argument("--confirm-desktop-load", action="store_true",
                        help="confirm that no game is running and the desktop load is the usual one")
    args = parser.parse_args(argv)
    receipt, rows = run(args.before, args.confirm_desktop_load)
    if receipt["status"] == "passed":
        summary = summarize(rows)
        for (build, condition, side, step), value in summary.items():
            print(f"{build} {condition} {side} {step}: median {value['median']:.0f} ns, middle half "
                  f"{value['lower']:.0f} to {value['upper']:.0f} ns, {value['count']} samples")
        print(f"faster by the protocol's rule: {faster(summary, protocol_document())}")
    print(f"session {receipt['status']}, {len(rows)} rows")
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
