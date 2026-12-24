"""validate_evidence.py against changed copies of the retained split probe session, and the receipt's
protocol and forecast commit against git."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path("docs") / "evidence"
RECEIPT = EVIDENCE / "cuda-split-execution.json"
STEPS = EVIDENCE / "cuda-split-steps.csv"
CALLS = EVIDENCE / "cuda-split-calls.csv"
FORECAST = EVIDENCE / "cuda-split-forecast.json"
PROTOCOL = Path("docs") / "cuda-split-protocol.json"


def copy(tmp_path):
    for folder in ("docs", "tools"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    # The validator checks the README sentences that cite the generation 4 page and the split page.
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


def first_step_line(lines, build_block):
    """The index of the first step line of a block."""
    return next(i for i, line in enumerate(lines) if line.startswith(f"{build_block},".encode()))


def change_step(root, block, pin=False):
    """Add 20 us to the first step of the first call of one block, and rewrite the receipt's hash to match."""
    path = root / STEPS
    before = path.read_bytes()
    lines = before.split(b"\n")
    index = first_step_line(lines, block)
    head, _, ns = lines[index].rpartition(b",")
    lines[index] = head + b"," + str(int(ns) + 20000).encode()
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
    assert "16 split probe blocks with 2880 calls and 32616 steps" in result.stdout


@pytest.mark.parametrize("old, new", [
    ("76 of the session's 192 predictions", "77 of the session's 192 predictions"),
    ("of waiting for the kernels and 9.9 to 16.6 us of copying", "of waiting for the kernels and 9.9 to 16.7 us of copying"),
    ("took 66.5% to 69.4% of its input checks", "took most of its input checks"),
])
def test_a_readme_sentence_that_differs_from_the_split_page_fails(tmp_path, old, new):
    root = copy(tmp_path)
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert readme.count(old) == 1
    (root / "README.md").write_text(readme.replace(old, new), encoding="utf-8")
    assert "The README does not say what the split page shows" in failure(root)


def test_a_receipt_changed_without_its_pinned_hash_fails(tmp_path):
    root = copy(tmp_path)
    change_receipt(root, lambda r: r["pcie_link_readings"].pop(10), pin=False)
    assert "Retained evidence changed: cuda-split-execution.json" in failure(root)


def test_a_receipt_with_other_line_ends_still_passes(tmp_path):
    root = copy(tmp_path)
    path = root / RECEIPT
    for data in (path.read_bytes().replace(b"\r\n", b"\n"), path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")):
        path.write_bytes(data)
        assert validate(root).returncode == 0


def set_block(position, **fields):
    return lambda r: r["blocks"][position].update(fields)


def swapped_builds(receipt):
    receipt["blocks"][1]["build"], receipt["blocks"][2]["build"] = "wait", "probe"


def late_commit(receipt):
    receipt["protocol_committed_utc"] = "2026-12-16T07:30:00+00:00"


def other_forecast_commit(receipt):
    receipt["forecast_commit"] = "1e2e61f502ff98be2a7e33fb6375a6f4001fa3ce"


def lost_calibration(build):
    def change(receipt):
        block = next(b for b in receipt["blocks"] if b["build"] == build)
        block["stderr"] = [line for line in block["stderr"] if not line.startswith("probe point ns")]
    return change


def dropped_binary(receipt):
    del receipt["binary_sha256"]["context"]


def marked_before(receipt):
    receipt["pcie_link_readings"][0]["block"] = 0


def blocks_out_of_order(receipt):
    during = [r for r in receipt["pcie_link_readings"] if r["block"] is not None]
    during[0]["block"], during[-1]["block"] = during[-1]["block"], during[0]["block"]


def trained_down(receipt):
    receipt["pcie_link_readings"][10]["gen_current"] = 3


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(status="unqualified"), "split session did not pass"),
    (lambda r: r.update(source_unchanged=False), "split session did not pass"),
    (lambda r: r.update(desktop_load_confirmed=False), "split session did not pass"),
    (lambda r: r.update(build_dry_run="[1/3] Building CUDA object"), "split session did not pass"),
    (set_block(11, exit_code=1), "split session did not pass"),
    (set_block(11, exit_code="timeout"), "split session did not pass"),
    (set_block(3, index=4), "split session did not pass"),
    (swapped_builds, "split session did not pass"),
    (dropped_binary, "split session did not pass"),
    (late_commit, "not committed before the session started"),
    (other_forecast_commit, "not committed before the session started"),
    (lambda r: r.update(driver_version=""), "driver and the GPU scheduling setting"),
    (lambda r: r.update(driver_version="nvidia-smi exit 1"), "driver and the GPU scheduling setting"),
    (lambda r: r.update(gpu_scheduling={"registry_value": 9, "reading": "unknown value"}),
     "driver and the GPU scheduling setting"),
    (lambda r: r.update(gpu_scheduling={"registry_value": 1, "reading": "on"}),
     "driver and the GPU scheduling setting"),
    (lambda r: r.update(pcie_link={"generation": 3, "width": 16}), "names another link"),
    (lost_calibration("probe"), "probe point ns"),
    (lost_calibration("wait"), "probe point ns"),
    (lost_calibration("context"), "probe point ns"),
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
    data = path.read_bytes()
    assert data.count(b"the 25 percent line") == 1
    path.write_bytes(data.replace(b"the 25 percent line", b"the 50 percent line"))
    assert "split protocol changed after its run" in failure(root)


def test_a_changed_forecast_fails(tmp_path):
    root = copy(tmp_path)
    path = root / FORECAST
    data = path.read_bytes()
    assert data.count(b'"miss_line": 0.25') == 1
    path.write_bytes(data.replace(b'"miss_line": 0.25', b'"miss_line": 0.5'))
    assert "split forecast changed after its run" in failure(root)


def test_a_changed_call_fails(tmp_path):
    root = copy(tmp_path)
    path = root / CALLS
    data = path.read_bytes()
    path.write_bytes(data[:-3] + (b"9" if data[-3:-2] != b"9" else b"8") + data[-2:])
    assert "Retained evidence changed: cuda-split-calls.csv" in failure(root)


def test_a_changed_call_fails_against_the_pinned_hash_with_the_receipt_rewritten(tmp_path):
    root = copy(tmp_path)
    path = root / CALLS
    data = path.read_bytes()
    changed = data[:-3] + (b"9" if data[-3:-2] != b"9" else b"8") + data[-2:]
    path.write_bytes(changed)
    change_receipt(root, lambda r: r.update(calls_sha256=hashlib.sha256(changed).hexdigest()))
    assert "Retained evidence changed: cuda-split-calls.csv" in failure(root)


def test_a_changed_step_fails_against_the_pinned_hash(tmp_path):
    root = copy(tmp_path)
    change_step(root, 2)
    assert "Retained evidence changed: cuda-split-steps.csv" in failure(root)


@pytest.mark.parametrize("block", [1, 2, 3])
def test_a_step_that_no_longer_adds_up_to_its_call_fails_in_every_probe_build(tmp_path, block):
    root = copy(tmp_path)
    change_step(root, block, pin=True)
    assert "do not add up to its host_total_ms" in failure(root)


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, encoding="utf-8",
                          timeout=60)


def test_git_holds_the_protocol_and_forecast_commit_before_the_samples():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("a shallow checkout does not hold the history")
    receipt = json.loads((ROOT / RECEIPT).read_bytes())
    commit = receipt["protocol_commit"]
    assert receipt["forecast_commit"] == commit
    assert git("cat-file", "-e", f"{commit}^{{commit}}").returncode == 0, "the receipt names a commit git lacks"
    assert git("show", "-s", "--format=%cI", commit).stdout.strip() == receipt["protocol_committed_utc"]
    for path, key in ((PROTOCOL, "protocol_sha256"), (FORECAST, "forecast_sha256")):
        blob = git("show", f"{commit}:{path.as_posix()}")
        assert hashlib.sha256(blob.stdout.encode("utf-8")).hexdigest() == receipt[key]
    assert git("merge-base", "--is-ancestor", commit, receipt["source"]).returncode == 0
    for path in (CALLS, STEPS, RECEIPT):
        added = git("log", "--diff-filter=A", "--format=%H", "--", path.as_posix()).stdout.split()
        if not added:
            pytest.skip(f"{path.as_posix()} is not committed yet")
        # The commit that first added the samples comes after the protocol commit.
        assert added[-1] != commit and git("merge-base", "--is-ancestor", commit, added[-1]).returncode == 0


@pytest.mark.parametrize("name, old, new, message", [
    ("cuda-split-results.md", b"avoided in 12 of 12", b"avoided in 11 of 12", "split results page differs"),
    ("evidence/cuda-split-forecast-check.csv", b",not explained,", b",session,", "split check table differs"),
])
def test_a_changed_page_or_check_table_fails(tmp_path, name, old, new, message):
    root = copy(tmp_path)
    path = root / "docs" / name
    data = path.read_bytes()
    assert old in data
    path.write_bytes(data.replace(old, new, 1))
    assert message in failure(root)


def test_a_moved_figure_value_fails(tmp_path):
    root = copy(tmp_path)
    path = root / "docs" / "cuda-split-steps-figure.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["points"]["copy_back"][0]["wait_ms"] += 1e-6
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    assert "Split figure values differ from the report" in failure(root)


def test_a_changed_figure_export_fails(tmp_path):
    root = copy(tmp_path)
    path = root / "docs" / "cuda-split-steps-obscur-narrow.png"
    data = bytearray(path.read_bytes())
    data[-20] ^= 1
    path.write_bytes(bytes(data))
    assert "Split figure output changed: docs/cuda-split-steps-obscur-narrow.png" in failure(root)


def test_a_missing_narrow_edition_fails(tmp_path):
    root = copy(tmp_path)
    path = root / "docs" / "cuda-split-steps-figure.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["outputs_sha256"]["docs/cuda-split-steps-obscur-narrow.svg"]
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    assert "Wide and narrow PNG and SVG editions are required" in failure(root)


def test_a_renamed_condition_leaves_the_figure_stale(tmp_path):
    root = copy(tmp_path)
    path = root / "tools" / "cost_model.py"
    text = path.read_text(encoding="utf-8")
    assert text.count(': "masked reduce",') == 1
    path.write_text(text.replace(': "masked reduce",', ': "masked sum",'), encoding="utf-8")
    result = subprocess.run([sys.executable, str(root / "tools" / "render_split_figure.py"), "--check"],
                            capture_output=True, text=True, cwd=root)
    assert result.returncode != 0 and "Split figure values differ from the report" in result.stderr
