"""Run the session of docs/range-check-protocol.json and keep its samples with a receipt.

Run it from the after tree, the change that holds the candidate range check, and name the
before tree, a clean checkout of main at or after the merge of the protocol:

    python tools/run_range_check.py --before <tree> --confirm-desktop-load

Each tree needs a Release build of the project in its build folder, configured from that
tree with no sanitizer. The runner refuses to start while either tree has an uncommitted or
untracked file under src, include, tools, tests, CMakeLists.txt or docs, while a header blob
differs from the one the protocol names, while the benchmark, protocol or forecast blob
differs between the trees, while the before tree is not on origin/main with the protocol
merged, while the forecast differs from its script, while the two builds differ in compiler,
generator, flags or sanitizer settings, or while a file it would write already exists. It
builds hbr_range_check_bench in both trees, runs the eight blocks in the protocol's order,
checks every row against the plan and writes docs/evidence/range-check.csv and
docs/evidence/range-check-execution.json in the after tree. Once the first block has started,
a failed block, a timeout or an interrupt still leaves both files, with the receipt marked
failed. It changes no setting.
"""
import argparse
import csv
import datetime
import hashlib
import io
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "range-check-protocol.json"
FORECAST = ROOT / "docs" / "evidence" / "range-check-forecast.json"
HEADER = "include/hbr/detail/validation.hpp"
BENCHMARK = "tools/range_check_benchmark.cpp"
WATCHED = ("src", "include", "tools", "tests", "CMakeLists.txt", "docs")
COLUMNS = ["condition", "side", "iteration", "selected", "finite_ns", "range_ns"]
EVIDENCE_COLUMNS = ["block", "build"] + COLUMNS
NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def protocol_document(path=PROTOCOL):
    return json.loads(path.read_text(encoding="utf-8"))


def lf_bytes(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def selected_count(side):
    n = side * side
    return n - (n + 2) // 3


def plan(protocol):
    """The rows one block writes, in order, as (condition, side, iteration, selected)."""
    rows = [(condition, side, iteration, selected_count(side))
            for side in protocol["square_sides"] for condition in protocol["conditions"]
            for iteration in range(protocol["iterations"])]
    if len(rows) != protocol["rows_per_block"]:
        raise ValueError(f"the plan has {len(rows)} rows and the protocol says {protocol['rows_per_block']}")
    return rows


def parse_block(text, protocol):
    """The rows of one block's standard output, refused unless they follow the plan exactly."""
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
            values = (row[0], int(row[1]), int(row[2]), int(row[3]), int(row[4]), int(row[5]))
        except ValueError as error:
            raise ValueError(f"row {number} is not whole numbers: {error}") from None
        if values[:4] != want:
            raise ValueError(f"row {number} is {values[:4]}, the plan gives {want}")
        if values[4] < 0 or values[5] < 0:
            raise ValueError(f"row {number} has a negative time")
        parsed.append(dict(zip(COLUMNS, values)))
    return parsed


def parse_calibration(text):
    found = {}
    for line in text.splitlines():
        for key in ("clock read ns", "clock step ns"):
            if line.startswith(key + " "):
                found[key.replace(" ", "_")] = float(line[len(key) + 1:])
    if set(found) != {"clock_read_ns", "clock_step_ns"}:
        raise ValueError(f"the block did not report its clock calibration: {text!r}")
    return found


def summarize(rows):
    """Median and quartiles in nanoseconds of the warm samples, by build, condition, side and step."""
    groups = {}
    for row in rows:
        if int(row["iteration"]) == 0:
            continue
        for step in ("finite", "range"):
            groups.setdefault((row["build"], row["condition"], int(row["side"]), step), []).append(int(row[f"{step}_ns"]))
    summary = {}
    for key, samples in sorted(groups.items()):
        lower, median, upper = statistics.quantiles(samples, n=4, method="inclusive")
        summary[key] = {"count": len(samples), "lower": lower, "median": median, "upper": upper}
    return summary


def faster(summary, protocol):
    """The protocol's rule: lower plain range medians at every size, and separate middle halves at the largest."""
    sides = protocol["square_sides"]
    medians = all(summary[("after", "plain", side, "range")]["median"] < summary[("before", "plain", side, "range")]["median"]
                  for side in sides)
    largest = max(sides)
    halves = summary[("after", "plain", largest, "range")]["upper"] < summary[("before", "plain", largest, "range")]["lower"]
    return medians and halves


def git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], check=True, capture_output=True, text=True).stdout.strip()


def tree_state(tree, read=git):
    """The commit, the two blobs and whether the watched paths are clean, for one tree."""
    return {"commit": read(tree, "rev-parse", "HEAD"),
            "header_blob": read(tree, "rev-parse", f"HEAD:{HEADER}"),
            "benchmark_blob": read(tree, "rev-parse", f"HEAD:{BENCHMARK}"),
            "protocol_blob": read(tree, "rev-parse", "HEAD:docs/range-check-protocol.json"),
            "forecast_blob": read(tree, "rev-parse", "HEAD:docs/evidence/range-check-forecast.json"),
            "dirty": read(tree, "status", "--porcelain", "--untracked-files=all", "--", *WATCHED)}


def check_trees(before, after, protocol):
    """Refuse unless both trees match the protocol and each other. Returns the problems found."""
    problems = []
    for name, state in (("before", before), ("after", after)):
        if state["dirty"]:
            problems.append(f"the {name} tree has uncommitted or untracked files: {state['dirty'].splitlines()[0]}")
        if state["header_blob"] != protocol["builds"][name]["header_blob"]:
            problems.append(f"the {name} tree's {HEADER} is blob {state['header_blob']}, the protocol names "
                            f"{protocol['builds'][name]['header_blob']}")
    for key, label in (("benchmark_blob", BENCHMARK), ("protocol_blob", "the protocol"), ("forecast_blob", "the forecast")):
        if before[key] != after[key]:
            problems.append(f"the two trees hold different blobs of {label}")
    return problems


def cmake_cache(build):
    cache = {}
    for line in (build / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line and ":" in line.split("=", 1)[0] and not line.startswith(("//", "#")):
            key, value = line.split("=", 1)
            cache[key.split(":", 1)[0]] = value
    return cache


MULTI_CONFIG = ("Visual Studio", "Ninja Multi-Config", "Xcode")
SAME_BUILD = ("CMAKE_GENERATOR", "CMAKE_CXX_FLAGS", "CMAKE_CXX_FLAGS_RELEASE", "CMAKE_EXE_LINKER_FLAGS",
              "CMAKE_EXE_LINKER_FLAGS_RELEASE", "CMAKE_INTERPROCEDURAL_OPTIMIZATION", "CMAKE_MSVC_RUNTIME_LIBRARY",
              "HBR_SANITIZERS", "HBR_THREAD_SANITIZER")


def build_settings(cache):
    """The settings both builds must share. Refused unless they give a Release build with no sanitizer."""
    settings = {key: cache.get(key, "") for key in SAME_BUILD}
    multi = settings["CMAKE_GENERATOR"].startswith(MULTI_CONFIG)
    if not multi and cache.get("CMAKE_BUILD_TYPE") != "Release":
        raise ValueError(f"a single configuration build must be Release, and this one is {cache.get('CMAKE_BUILD_TYPE')!r}")
    if any(settings[key].upper() in ("ON", "TRUE", "1", "YES", "Y") for key in ("HBR_SANITIZERS", "HBR_THREAD_SANITIZER")):
        raise ValueError("a sanitizer build would time other code")
    return settings, multi


def compiler(build, cache):
    """The C++ compiler id and version CMake recorded for the version that wrote this cache, with no path."""
    version = ".".join(cache.get(f"CMAKE_CACHE_{part}_VERSION", "") for part in ("MAJOR", "MINOR", "PATCH"))
    path = build / "CMakeFiles" / version / "CMakeCXXCompiler.cmake"
    found = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            for key in ("CMAKE_CXX_COMPILER_ID", "CMAKE_CXX_COMPILER_VERSION"):
                if line.startswith(f"set({key} "):
                    found[key] = line.split('"')[1]
    if len(found) != 2:
        raise ValueError(f"no compiler record for CMake {version} in {build}")
    return f"{found['CMAKE_CXX_COMPILER_ID']} {found['CMAKE_CXX_COMPILER_VERSION']}"


def build_benchmark(tree):
    """Build hbr_range_check_bench in the tree's build folder and return it with its compiler and settings."""
    build = tree / "build"
    cache = cmake_cache(build)
    if Path(cache.get("CMAKE_HOME_DIRECTORY", "")).resolve() != tree.resolve():
        raise ValueError(f"{build} was not configured from {tree}")
    settings, multi = build_settings(cache)
    subprocess.run(["cmake", "--build", str(build), "--config", "Release", "--target", "hbr_range_check_bench",
                    "--parallel", "2"], check=True, capture_output=True, text=True)
    binary = (build / "Release" if multi else build) / ("hbr_range_check_bench.exe" if sys.platform == "win32"
                                                        else "hbr_range_check_bench")
    if not binary.exists():
        raise ValueError(f"no {binary.name} where the {settings['CMAKE_GENERATOR']} generator puts it")
    return binary, compiler(build, cache), settings


def processor():
    """The processor's name and its LoadPercentage through Win32_Processor, read and never written."""
    command = ("Get-CimInstance Win32_Processor | Select-Object -First 1 Name, LoadPercentage | ConvertTo-Json -Compress")
    result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command], check=True,
                            capture_output=True, text=True, creationflags=NO_WINDOW, timeout=60)
    reading = json.loads(result.stdout)
    load = reading.get("LoadPercentage")
    return reading["Name"].strip(), None if load is None else int(load)


def failure(error):
    """What the receipt keeps of an error: its type, and the timeout or exit code when it has one. The message
    is left out, because the message of a failed command holds its arguments, and those hold local paths."""
    text = type(error).__name__
    if isinstance(error, subprocess.TimeoutExpired):
        text += f" after {error.timeout} seconds"
    elif isinstance(error, subprocess.CalledProcessError):
        text += f" with exit code {error.returncode}"
    return text


def load_reading(label, read=processor):
    """One load reading for the receipt. A reading that fails is kept as its error and stops nothing."""
    try:
        return {**label, "load_percent": read()[1]}
    except (subprocess.SubprocessError, OSError, ValueError, KeyError) as error:
        return {**label, "load_percent": None, "problem": failure(error)}


def is_ancestor(tree, older, newer):
    return subprocess.run(["git", "-C", str(tree), "merge-base", "--is-ancestor", older, newer],
                          capture_output=True).returncode == 0


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def run_block(binary, protocol):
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
            rows = parse_block(result.stdout, protocol)
        except ValueError as error:
            record.update(problem=str(error), stdout=result.stdout, stderr=result.stderr)
    except (subprocess.TimeoutExpired, OSError) as error:
        record["problem"] = failure(error)
    return record, rows


def run(before_tree, confirm_desktop_load, after_tree=ROOT):
    protocol = protocol_document(after_tree / "docs" / "range-check-protocol.json")
    evidence = after_tree / "docs" / "evidence"
    csv_path = evidence / f"{protocol['evidence_name']}.csv"
    receipt_path = evidence / f"{protocol['evidence_name']}-execution.json"
    for path in (csv_path, receipt_path):
        if path.exists():
            raise SystemExit(f"{path.name} exists. An earlier attempt is never overwritten")
    if not confirm_desktop_load:
        raise SystemExit("confirm with --confirm-desktop-load that no game is running and the desktop load is the usual one")
    before, after = tree_state(before_tree), tree_state(after_tree)
    problems = check_trees(before, after, protocol)
    protocol_commit = git(before_tree, "log", "-1", "--format=%H", "--", "docs/range-check-protocol.json",
                          "docs/evidence/range-check-forecast.json")
    if not is_ancestor(before_tree, protocol_commit, "origin/main") or not is_ancestor(before_tree, "HEAD", "origin/main"):
        problems.append("the before tree is not main with the protocol merged, as origin/main gives it")
    if not is_ancestor(after_tree, protocol_commit, "HEAD"):
        problems.append("the after tree does not hold the protocol commit")
    if problems:
        raise SystemExit("refused:\n" + "\n".join(f"  {problem}" for problem in problems))
    check = subprocess.run([sys.executable, str(after_tree / "tools" / "forecast_range_check.py")], capture_output=True, text=True)
    if check.returncode != 0:
        raise SystemExit("refused: the forecast differs from its script")
    binaries = {}
    for name, tree in (("before", before_tree), ("after", after_tree)):
        binary, compiler_name, settings = build_benchmark(tree)
        binaries[name] = {"path": binary, "sha256": sha256(binary.read_bytes()), "compiler": compiler_name,
                          "settings": settings}
    if (binaries["before"]["compiler"], binaries["before"]["settings"]) != (binaries["after"]["compiler"],
                                                                            binaries["after"]["settings"]):
        raise SystemExit("refused: the two trees were built with different compilers or settings")
    hashes = {"protocol_sha256": sha256(lf_bytes(after_tree / "docs" / "range-check-protocol.json")),
              "forecast_sha256": sha256(lf_bytes(after_tree / "docs" / "evidence" / "range-check-forecast.json"))}
    name, _ = processor()
    started = utc_now()
    loads = [load_reading({"before_block": 0})]
    blocks, rows = [], []
    state = {"status": "passed"}
    try:
        for index, build in enumerate(protocol["blocks"]):
            record, block_rows = run_block(binaries[build]["path"], protocol)
            if "problem" in record:
                state["status"] = "failed"
            blocks.append({"block": index, "build": build, **record})
            rows.extend({"block": index, "build": build, **row} for row in block_rows)
            loads.append(load_reading({"after_block": index}))
    except BaseException as error:
        # An interrupt or anything else unforeseen still leaves the samples so far and a failed receipt.
        state.update(status="failed", interrupted=failure(error))
        raise
    finally:
        finished = utc_now()
        for label, tree, kept in (("before", before_tree, before), ("after", after_tree, after)):
            try:
                changed = tree_state(tree) != kept
            except (subprocess.SubprocessError, OSError) as error:
                changed = failure(error)
            if changed:
                state["status"] = "failed"
                blocks.append({"problem": f"the {label} tree changed during the session or could not be read: {changed}"})
        out = io.StringIO(newline="")
        writer = csv.DictWriter(out, fieldnames=EVIDENCE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        csv_bytes = out.getvalue().encode("utf-8")
        csv_path.write_bytes(csv_bytes)
        receipt = {
            "schema_version": 1,
            "evidence_name": protocol["evidence_name"],
            "status": state["status"],
            "started_utc": started,
            "finished_utc": finished,
            **hashes,
            "protocol_commit": protocol_commit,
            "benchmark_blob": after["benchmark_blob"],
            "builds": {key: {"commit": kept["commit"], "header_blob": kept["header_blob"],
                             "binary_sha256": binaries[key]["sha256"]} for key, kept in (("before", before), ("after", after))},
            "compiler": binaries["after"]["compiler"],
            "build_settings": binaries["after"]["settings"],
            "processor": name,
            "desktop_load_confirmed": True,
            "loads": loads,
            "blocks": blocks,
            "csv_sha256": sha256(csv_bytes),
        }
        if "interrupted" in state:
            receipt["interrupted"] = state["interrupted"]
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    return receipt, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--before", required=True, type=Path, help="a clean tree of main with the protocol merged")
    parser.add_argument("--confirm-desktop-load", action="store_true",
                        help="confirm that no game is running and the desktop load is the usual one")
    args = parser.parse_args(argv)
    receipt, rows = run(args.before, args.confirm_desktop_load)
    protocol = protocol_document()
    if receipt["status"] == "passed":
        summary = summarize(rows)
        for (build, condition, side, step), value in summary.items():
            print(f"{build} {condition} {side} {step}: median {value['median']:.0f} ns, middle half "
                  f"{value['lower']:.0f} to {value['upper']:.0f} ns, {value['count']} samples")
        print(f"faster by the protocol's rule: {faster(summary, protocol)}")
    print(f"session {receipt['status']}, {len(rows)} rows")
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
