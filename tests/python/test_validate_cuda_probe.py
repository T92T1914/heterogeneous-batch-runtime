"""validate_evidence.py against changed copies of the retained probe session, and the receipt's
protocol commit against git."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path("docs") / "evidence"
RECEIPT = EVIDENCE / "cuda-probe-execution.json"
STEPS = EVIDENCE / "cuda-probe-steps.csv"
CALLS = EVIDENCE / "cuda-probe-calls.csv"
PROTOCOL = Path("docs") / "cuda-probe-protocol.json"


def copy(tmp_path):
    for folder in ("docs", "tools"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    # The validator checks the README sentences that cite the generation 4 page.
    shutil.copyfile(ROOT / "README.md", tmp_path / "README.md")
    # The split page reads the range check, its probe points, the benchmark mask and the probe builds. The finite
    # check page says that all three paths call the header its session timed.
    for name in ("include/hbr/detail/validation.hpp", "include/hbr/detail/finite.hpp", "src/cuda.cu", "src/kernels.cpp",
                 "src/sycl.cpp", "tools/cuda_benchmark.cpp", "CMakeLists.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    return tmp_path


def validate(root):
    return subprocess.run([sys.executable, str(root / "tools" / "validate_evidence.py")],
                          capture_output=True, text=True, encoding="utf-8", timeout=300)


def lf_hash(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def repin(root, old, new):
    """Rewrite one pinned hash in the copied validator, as a tamperer who also edits it would."""
    validator = root / "tools" / "validate_evidence.py"
    text = validator.read_text(encoding="utf-8")
    assert text.count(old) == 1
    validator.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def change_receipt(root, change, pin=True):
    path = root / RECEIPT
    before = path.read_bytes()
    receipt = json.loads(before)
    change(receipt)
    after = (json.dumps(receipt, indent=2) + "\n").encode("utf-8")
    path.write_bytes(after)
    if pin:
        repin(root, lf_hash(before), lf_hash(after))


def change_step(root, pin=False):
    """Add 20 us to the first step of the first probe call, and rewrite the receipt's hash to match."""
    path = root / STEPS
    before = path.read_bytes()
    lines = before.split(b"\n")
    head, _, ns = lines[1].rpartition(b",")
    lines[1] = head + b"," + str(int(ns) + 20000).encode()
    after = b"\n".join(lines)
    path.write_bytes(after)
    old, new = hashlib.sha256(before).hexdigest(), hashlib.sha256(after).hexdigest()
    change_receipt(root, lambda r: r.update(steps_sha256=new))
    if pin:
        repin(root, old, new)


def failure(root):
    result = validate(root)
    assert result.returncode != 0, result.stdout[-600:]
    return result.stderr


def test_the_retained_session_passes(tmp_path):
    result = validate(copy(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "8 probe blocks with 1440 calls and 12024 steps" in result.stdout


def test_a_receipt_changed_without_its_pinned_hash_fails(tmp_path):
    root = copy(tmp_path)
    change_receipt(root, lambda r: r["pcie_link_readings"].pop(10), pin=False)
    assert "Retained evidence changed: cuda-probe-execution.json" in failure(root)


def test_a_receipt_with_other_line_ends_still_passes(tmp_path):
    root = copy(tmp_path)
    path = root / RECEIPT
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert validate(root).returncode == 0


def set_block(position, **fields):
    return lambda r: r["blocks"][position].update(fields)


def swapped_builds(receipt):
    receipt["blocks"][0]["build"], receipt["blocks"][1]["build"] = "probe", "call"


def late_commit(receipt):
    receipt["protocol_committed_utc"] = "2026-11-29T00:30:00+00:00"


def lost_calibration(receipt):
    receipt["blocks"][2]["stderr"] = [line for line in receipt["blocks"][2]["stderr"]
                                      if not line.startswith("probe point ns")]


def marked_before(receipt):
    receipt["pcie_link_readings"][0]["block"] = 0


def blocks_out_of_order(receipt):
    during = [r for r in receipt["pcie_link_readings"] if r["block"] is not None]
    during[0]["block"], during[-1]["block"] = during[-1]["block"], during[0]["block"]


def trained_down(receipt):
    receipt["pcie_link_readings"][10]["gen_current"] = 3


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(status="unqualified"), "probe session did not pass"),
    (lambda r: r.update(source_unchanged=False), "probe session did not pass"),
    (lambda r: r.update(desktop_load_confirmed=False), "probe session did not pass"),
    (lambda r: r.update(build_dry_run="[1/3] Building CUDA object"), "probe session did not pass"),
    (set_block(5, exit_code=1), "probe session did not pass"),
    (set_block(5, exit_code="timeout"), "probe session did not pass"),
    (set_block(3, index=4), "probe session did not pass"),
    (swapped_builds, "probe session did not pass"),
    (late_commit, "not committed before the session started"),
    (lambda r: r.update(pcie_link={"generation": 3, "width": 16}), "names another link"),
    (lost_calibration, "probe point ns"),
    (marked_before, "in block order"),
    (blocks_out_of_order, "in block order"),
    (trained_down, "generation 3"),
])
def test_a_changed_receipt_fails(tmp_path, change, message):
    root = copy(tmp_path)
    change_receipt(root, change)
    stderr = failure(root)
    assert message in stderr, stderr[-600:]


def test_a_changed_protocol_fails(tmp_path):
    root = copy(tmp_path)
    path = root / PROTOCOL
    path.write_bytes(path.read_bytes().replace(b"within 25 percent", b"within 50 percent", 1))
    assert "probe protocol changed after its run" in failure(root)


def test_a_changed_call_fails(tmp_path):
    root = copy(tmp_path)
    path = root / CALLS
    data = path.read_bytes()
    path.write_bytes(data[:-3] + (b"9" if data[-3:-2] != b"9" else b"8") + data[-2:])
    assert "Retained evidence changed: cuda-probe-calls.csv" in failure(root)


def test_a_changed_step_fails_against_the_pinned_hash(tmp_path):
    root = copy(tmp_path)
    change_step(root)
    assert "Retained evidence changed: cuda-probe-steps.csv" in failure(root)


def test_a_step_that_no_longer_adds_up_to_its_call_fails(tmp_path):
    root = copy(tmp_path)
    change_step(root, pin=True)
    assert "do not add up to its host_total_ms" in failure(root)


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, encoding="utf-8",
                          timeout=60)


def test_git_holds_the_protocol_commit_before_the_samples():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("a shallow checkout does not hold the history")
    receipt = json.loads((ROOT / RECEIPT).read_bytes())
    commit = receipt["protocol_commit"]
    assert git("cat-file", "-e", f"{commit}^{{commit}}").returncode == 0, "the receipt names a commit git lacks"
    assert git("show", "-s", "--format=%cI", commit).stdout.strip() == receipt["protocol_committed_utc"]
    protocol = git("show", f"{commit}:{PROTOCOL.as_posix()}")
    assert hashlib.sha256(protocol.stdout.encode("utf-8")).hexdigest() == receipt["protocol_sha256"]
    assert git("merge-base", "--is-ancestor", commit, receipt["source"]).returncode == 0
    for path in (CALLS, STEPS, RECEIPT):
        added = git("log", "--diff-filter=A", "--format=%H", "--", path.as_posix()).stdout.split()
        if not added:
            pytest.skip(f"{path.as_posix()} is not committed yet")
        # The commit that first added the samples comes after the protocol commit.
        assert added[-1] != commit and git("merge-base", "--is-ancestor", commit, added[-1]).returncode == 0
