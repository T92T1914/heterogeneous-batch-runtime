"""Run the session of docs/host-check-compilers-protocol.json and keep its samples with a receipt.

Run it on Windows from a clean tree that holds the merged protocol, with a work folder that
does not exist yet:

    python tools/run_host_check_compilers.py --work <folder> --confirm-desktop-load

It exports the four commits the protocol names from git, compares the exported header and
benchmark with the blobs the protocol names, and builds each with GCC and Clang in WSL and with
MSVC on Windows. It then runs the tests of both checks, waits for a quiet processor, runs the 48
blocks in the protocol's order and writes docs/evidence/host-check-compilers.csv and
docs/evidence/host-check-compilers-execution.json.

It refuses to start while the protocol is not on origin/main, while this tree has a change under
the watched paths, while a compiler is not the one the protocol names, while the builds of one
compiler differ in their settings, while MSVC has other settings than in the published sessions,
while a test fails or while a file it would write exists. Once the first block has started, a
failed block, a timeout or an interrupt still leaves both files, with the receipt marked failed.
It changes no setting. With --build-only it stops after the builds and their tests and times
nothing.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_finite_check  # noqa: E402
import run_range_check as common  # noqa: E402

PROTOCOL = "docs/host-check-compilers-protocol.json"
WATCHED_BLOBS = {"protocol_blob": PROTOCOL, "runner_blob": "tools/run_host_check_compilers.py",
                 "analysis_blob": "tools/report_host_check_compilers.py"}
PARSERS = {"range check": common.parse_block, "check finite": run_finite_check.parse_block}
CALIBRATIONS = {"range check": common.parse_calibration, "check finite": run_finite_check.parse_calibration}
# From the start of a Windows, WSL or network path to the end of its line, because a folder name can hold spaces.
LOCAL_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|/mnt/[a-z]/|\\\\)[^\r\n]*")
STEPS = ("finite", "range")
EVIDENCE_COLUMNS = ["block", "check", "compiler", "build", "condition", "side", "iteration", "finite_ns", "range_ns"]
EXPORTED = ("CMakeLists.txt", "cmake", "include", "src", "tests", "tools")
DISTRO = "HBR-SYCL-20261115"


def protocol_document(root=ROOT):
    return json.loads((root / PROTOCOL).read_text(encoding="utf-8"))


def session_order(protocol):
    """The blocks of the whole session in order, each a (check, compiler, build)."""
    forward = [tuple(entry) for entry in protocol["round"]]
    return [entry for way in protocol["rounds"] for entry in (forward if way == "forward" else forward[::-1])]


def block_plan(check, protocol, root=ROOT):
    """The published protocol of a check's benchmark, whose plan its blocks follow."""
    return json.loads((root / protocol["checks"][check]["plan"]).read_text(encoding="utf-8"))


def wsl_path(path):
    """The path of a Windows file as WSL mounts it."""
    pure = PureWindowsPath(path)
    if len(pure.drive) != 2 or not pure.is_absolute():
        raise ValueError("a WSL build needs a work folder with a drive letter")
    return str(PurePosixPath("/mnt", pure.drive[0].lower(), *pure.parts[1:]))


def in_distro(distro, *command):
    # --exec runs the command with no Linux shell in between, so no argument is read twice.
    return ["wsl.exe", "-d", distro, "--exec", *command]


def call(command, timeout=600):
    """A command that has to succeed, with no window, and its output."""
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            timeout=timeout, creationflags=common.NO_WINDOW)
    if result.returncode != 0:
        raise SystemExit(f"refused: {Path(command[0]).name} ended with exit code {result.returncode}:\n"
                         f"{(result.stdout + result.stderr)[-2000:]}")
    return result.stdout


def git_blob(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def export(commit, folder, root=ROOT):
    """The files of one commit exactly as git holds them, in a new folder."""
    archive = subprocess.run(["git", "-C", str(root), "-c", "core.autocrlf=false", "archive", "--format=tar", commit, *EXPORTED],
                             check=True, capture_output=True).stdout
    folder.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(folder, filter="data")


def check_export(folder, check, named):
    """Refuse an export whose header or benchmark is not the one the published session timed."""
    for path, blob in ((check["header"], named["header_blob"]), (check["benchmark"], check["benchmark_blob"])):
        file = folder / path
        found = git_blob(file.read_bytes()) if file.exists() else None
        if found != blob:
            raise SystemExit(f"refused: {path} at {named['commit'][:7]} is {found or 'absent'}, the protocol names {blob or 'none'}")


def build(source, folder, compiler, targets, distro):
    """Configure and build with one compiler. Returns the programs, the compiler and the settings."""
    if compiler["system"] == "wsl":
        call(in_distro(distro, "cmake", "-S", wsl_path(source), "-B", wsl_path(folder), "-G", "Ninja",
                       "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CXX_COMPILER={compiler['command']}"))
        call(in_distro(distro, "cmake", "--build", wsl_path(folder), "--parallel", "2", "--target", *targets))
    else:
        call(["cmake", "-S", str(source), "-B", str(folder)])
        call(["cmake", "--build", str(folder), "--config", "Release", "--parallel", "2", "--target", *targets])
    cache = common.cmake_cache(folder)
    settings, multi = common.build_settings(cache)
    place = folder / "Release" if multi else folder
    suffix = ".exe" if compiler["system"] == "windows" else ""
    programs = [place / f"{target}{suffix}" for target in targets]
    return programs, common.compiler(folder, cache), settings


def command_for(program, compiler, distro, seconds, *arguments):
    """How to start one program. In WSL the time limit also holds inside the distribution."""
    if compiler["system"] == "wsl":
        return in_distro(distro, "timeout", "-k", "5", str(seconds), wsl_path(program), *arguments)
    return [str(program), *arguments]


def without_paths(text):
    """Program output as a public receipt may keep it. wsl.exe writes its own errors in UTF-16, hence the zeros."""
    return LOCAL_PATH.sub("<path>", text.replace("\0", ""))


def run_block(command, check, build_name, plan, timeout):
    """One block: its record for the receipt and its rows, or the problem and its output without paths when it fails."""
    record, rows = {}, []
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=timeout, creationflags=common.NO_WINDOW)
        record["exit_code"] = result.returncode
        stdout, stderr = without_paths(result.stdout), without_paths(result.stderr)
        try:
            if result.returncode != 0:
                raise ValueError(f"exit code {result.returncode}")
            record.update(CALIBRATIONS[check](stderr))
            if check == "check finite" and record["timed"] != run_finite_check.TIMED[build_name]:
                raise ValueError(f"the {build_name} program times the {record['timed']} and not the {run_finite_check.TIMED[build_name]}")
            rows = PARSERS[check](stdout, plan)
        except ValueError as error:
            rows = []
            record.update(problem=str(error), stdout=stdout, stderr=stderr)
    except (subprocess.TimeoutExpired, OSError) as error:
        record["problem"] = common.failure(error)
    return record, rows


def load_reading(label, distro):
    """The processor load Windows gives and the load average of the WSL kernel. A failure is kept and stops nothing."""
    reading = common.load_reading(label)
    try:
        text = subprocess.run(in_distro(distro, "cat", "/proc/loadavg"), check=True, capture_output=True, text=True,
                              timeout=60, creationflags=common.NO_WINDOW).stdout
        return {**reading, "wsl_load_average": float(text.split()[0])}
    except (subprocess.SubprocessError, OSError, ValueError, IndexError) as error:
        return {**reading, "wsl_load_average": None, "wsl_problem": common.failure(error)}


def tree_state(root=ROOT, read=common.git):
    return {"commit": read(root, "rev-parse", "HEAD"),
            **{key: read(root, "rev-parse", f"HEAD:{path}") for key, path in WATCHED_BLOBS.items()},
            "dirty": read(root, "status", "--porcelain", "--untracked-files=all", "--", *common.WATCHED)}


def refuse_unless_ready(state, root=ROOT):
    """Every condition on this tree. Returns the commit that last changed the protocol, the runner or the rules."""
    if state["dirty"]:
        raise SystemExit(f"refused: this tree has uncommitted or untracked files: {state['dirty'].splitlines()[0]}")
    protocol_commit = common.git(root, "log", "-1", "--format=%H", "--", *WATCHED_BLOBS.values())
    if not common.is_ancestor(root, protocol_commit, "origin/main"):
        raise SystemExit("refused: the protocol, the runner and the rules are not merged into origin/main as they stand here")
    return protocol_commit


def prepare(work, protocol, distro, root=ROOT):
    """Export and build every program and run the tests of the after builds. Nothing here is timed."""
    programs, settings, versions = {}, {}, {}
    for name, compiler in protocol["compilers"].items():
        if compiler["command"]:
            versions[name] = call(in_distro(distro, compiler["command"], "--version")).splitlines()[0].strip()
            if compiler["version_line"] not in versions[name]:
                raise SystemExit(f"refused: {name} reports {versions[name]!r}, the protocol names {compiler['version_line']}")
    for check_name, check in protocol["checks"].items():
        for build_name, named in check["builds"].items():
            source = work / named["commit"][:12] / "source"
            export(named["commit"], source, root)
            check_export(source, check, named)
            for name, compiler in protocol["compilers"].items():
                targets = [check["target"]] + ([check["tests"]] if build_name == "after" else [])
                built, found, used = build(source, source.parent / name, compiler, targets, distro)
                if found != compiler["id"]:
                    raise SystemExit(f"refused: the {name} build used {found}, the protocol names {compiler['id']}")
                if compiler["system"] == "windows" and used != json.loads((root / check["receipt"]).read_text(encoding="utf-8"))["build_settings"]:
                    raise SystemExit(f"refused: the {name} build does not have the settings of the published session")
                if settings.setdefault(name, used) != used:
                    raise SystemExit(f"refused: the builds of {name} differ in their settings")
                if build_name == "after":
                    call(command_for(built[1], compiler, distro, 120))
                programs[(check_name, name, build_name)] = built[0]
    return programs, settings, versions


def run(work, confirm_desktop_load, distro=DISTRO, root=ROOT, build_only=False):
    protocol = protocol_document(root)
    name = protocol["evidence_name"]
    csv_path, receipt_path = (root / "docs" / "evidence" / file for file in (f"{name}.csv", f"{name}-execution.json"))
    for path in (csv_path, receipt_path):
        if path.exists():
            raise SystemExit(f"{path.name} exists. An earlier attempt is never overwritten")
    if work.exists():
        raise SystemExit("the work folder exists. Every session builds in a new one")
    if not (confirm_desktop_load or build_only):
        raise SystemExit("confirm with --confirm-desktop-load that no game is running and the desktop load is the usual one")
    state = tree_state(root)
    protocol_commit = None if build_only else refuse_unless_ready(state, root)
    programs, settings, versions = prepare(work, protocol, distro, root)
    if build_only:
        return None, []
    compilers = protocol["compilers"]
    hashes = {key: common.sha256(path.read_bytes()) for key, path in programs.items()}
    plans = {check: block_plan(check, protocol, root) for check in protocol["checks"]}
    system = [line for line in call(in_distro(distro, "cat", "/etc/os-release")).splitlines() if line.startswith("PRETTY_NAME=")]
    kernel = call(in_distro(distro, "uname", "-r")).strip()
    processor, _ = common.processor()
    seconds = protocol["limits"]["measurement_timeout_seconds"]
    quiet = run_finite_check.wait_until_quiet(protocol["limits"])
    started = common.utc_now()
    loads, blocks, rows = [load_reading({"before_block": 0}, distro)], [], []
    status = {"status": "passed"}
    try:
        for index, (check, compiler, build_name) in enumerate(session_order(protocol)):
            command = command_for(programs[(check, compiler, build_name)], compilers[compiler], distro, seconds, "--run")
            # The limit inside WSL ends a program there, so wsl.exe itself gets a little longer.
            limit = seconds + 30 if compilers[compiler]["system"] == "wsl" else seconds
            record, block_rows = run_block(command, check, build_name, plans[check], limit)
            if "problem" in record:
                status["status"] = "failed"
            label = {"block": index, "check": check, "compiler": compiler, "build": build_name}
            blocks.append({**label, **record})
            rows.extend({**label, **{key: row[key] for key in EVIDENCE_COLUMNS[4:]}} for row in block_rows)
            loads.append(load_reading({"after_block": index}, distro))
    except BaseException as error:
        # An interrupt or anything else unforeseen still leaves the samples so far and a failed receipt.
        status.update(status="failed", interrupted=common.failure(error))
        raise
    finally:
        finished = common.utc_now()
        try:
            changed = tree_state(root) != state or any(common.sha256(programs[key].read_bytes()) != value
                                                       for key, value in hashes.items())
        except (subprocess.SubprocessError, OSError) as error:
            changed = common.failure(error)
        if changed:
            status.update(status="failed", changed=f"the tree or a program changed during the session: {changed}")
        out = io.StringIO(newline="")
        writer = csv.DictWriter(out, fieldnames=EVIDENCE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        csv_bytes = out.getvalue().encode("utf-8")
        csv_path.write_bytes(csv_bytes)
        receipt = {
            "schema_version": 1, "evidence_name": name, **status,
            "started_utc": started, "finished_utc": finished,
            "protocol_sha256": common.sha256(common.lf_bytes(root / PROTOCOL)),
            "protocol_commit": protocol_commit,
            **{key: value for key, value in state.items() if key != "dirty"},
            "programs": [{"check": check, "compiler": compiler, "build": build_name,
                          "commit": protocol["checks"][check]["builds"][build_name]["commit"], "binary_sha256": value}
                         for (check, compiler, build_name), value in hashes.items()],
            "compilers": {key: {"id": compilers[key]["id"], **({"version_line": versions[key]} if key in versions else {}),
                                "build_settings": settings[key]} for key in compilers},
            "tests_passed": True,
            "processor": processor, "wsl_kernel": kernel, "wsl_system": system[0].split("=", 1)[1].strip('"') if system else "unknown",
            "desktop_load_confirmed": True,
            "quiet_readings": quiet, "loads": loads, "blocks": blocks,
            "csv_sha256": common.sha256(csv_bytes),
        }
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    return receipt, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", required=True, type=Path, help="a folder that does not exist, for the exports and the builds")
    parser.add_argument("--distro", default=DISTRO, help="the WSL distribution that holds GCC and the DPC++ release")
    parser.add_argument("--build-only", action="store_true", help="build, run the tests and time nothing")
    parser.add_argument("--confirm-desktop-load", action="store_true",
                        help="confirm that no game is running and the desktop load is the usual one")
    args = parser.parse_args(argv)
    receipt, rows = run(args.work.resolve(), args.confirm_desktop_load, args.distro, build_only=args.build_only)
    if receipt is None:
        print("12 programs built and their tests passed. Nothing was timed")
        return 0
    print(f"session {receipt['status']}, {len(rows)} rows")
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
