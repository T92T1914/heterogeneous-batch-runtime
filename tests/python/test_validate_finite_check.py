"""validate_evidence.py against changed copies of the retained finite check session, and the receipt's
commits against git."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

import pytest

import test_validate_cuda_split as split

ROOT = split.ROOT
EVIDENCE = Path("docs") / "evidence"
RECEIPT = EVIDENCE / "finite-check-execution.json"
SAMPLES = EVIDENCE / "finite-check.csv"
PROTOCOL = Path("docs") / "finite-check-protocol.json"
FORECAST = EVIDENCE / "finite-check-forecast.json"
HEADER = "include/hbr/detail/finite.hpp"
BENCHMARK = "tools/finite_check_benchmark.cpp"


def lf(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def change_receipt(root, change, pin=True):
    """Change the receipt, and with pin rewrite its hash in the copied validator too."""
    path = root / RECEIPT
    before = lf(path)
    receipt = json.loads(before)
    change(receipt)
    after = (json.dumps(receipt, indent=2) + "\n").encode("utf-8")
    assert after != before
    path.write_bytes(after)
    if pin:
        split.repin(root, split.lf_hash(before), split.lf_hash(after))


def change_samples(root, change, vouch=True, pin=True):
    """Change the samples, with vouch also the receipt's hash of them and with pin the validator's."""
    path = root / SAMPLES
    before = lf(path)
    after = change(before)
    assert after != before
    path.write_bytes(after)
    if vouch:
        change_receipt(root, lambda r: r.update(csv_sha256=split.lf_hash(after)))
    if pin:
        split.repin(root, split.lf_hash(before), split.lf_hash(after))


def longer(chosen, factor):
    """Check finite made longer by a whole factor in the chosen rows, with every row still in the plan."""
    def change(data):
        lines = data.decode("utf-8").splitlines()
        rows = list(csv.DictReader(lines))
        for row in rows:
            if chosen(row):
                row["finite_ns"] = str(int(row["finite_ns"]) * factor)
        return ("\n".join([lines[0]] + [",".join(row.values()) for row in rows]) + "\n").encode("utf-8")
    return change


def test_the_retained_session_passes_with_either_line_ending(tmp_path):
    root = split.copy(tmp_path)
    for name in (RECEIPT, SAMPLES):
        (root / name).write_bytes(lf(root / name).replace(b"\n", b"\r\n"))
    result = split.validate(root)
    assert result.returncode == 0, result.stderr
    assert "8 finite check blocks with 1008 rows and 12 predictions" in result.stdout


@pytest.mark.parametrize("vouch", [False, True])
def test_changed_samples_fail_against_the_pinned_hash(tmp_path, vouch):
    root = split.copy(tmp_path)
    change_samples(root, longer(lambda row: row["block"] == "7", 2), vouch=vouch, pin=False)
    assert "Retained evidence changed: finite-check.csv" in split.failure(root)


def test_a_changed_receipt_fails_against_the_pinned_hash(tmp_path):
    root = split.copy(tmp_path)
    change_receipt(root, lambda r: r["loads"][0].update(load_percent=1), pin=False)
    assert "Retained evidence changed: finite-check-execution.json" in split.failure(root)


@pytest.mark.parametrize("change, message", [
    (lambda d: d.replace(b"\n0,before,", b"\n0,after,", 1), "do not follow the protocol's plan"),
    (longer(lambda row: row["build"] == "after", 1000), "not faster by the protocol's rule"),
    (longer(lambda row: (row["build"], row["condition"], row["side"]) == ("before", "plain", "256"), 2),
     "misses are no longer the three the page tells"),
    (longer(lambda row: (row["build"], row["condition"], row["side"]) == ("after", "rejected", "256"), 2), "results page differs"),
])
def test_changed_samples_fail_with_every_hash_rewritten(tmp_path, change, message):
    root = split.copy(tmp_path)
    change_samples(root, change)
    stderr = split.failure(root)
    assert message in stderr, stderr[-600:]


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(status="failed"), "the finite check session did not pass"),
    (lambda r: r["blocks"][5].update(timed="loop"), "a block of the finite check session did not pass"),
    (lambda r: r["builds"]["before"].update(commit="0" * 40), "results page differs"),
    (lambda r: r["loads"][2].update(load_percent=None), "load reading is missing"),
    (lambda r: r["quiet_readings"][-1].update(load_percent=30), "did not wait for the quiet readings"),
])
def test_a_changed_receipt_fails_with_its_hash_rewritten(tmp_path, change, message):
    root = split.copy(tmp_path)
    change_receipt(root, change)
    stderr = split.failure(root)
    assert message in stderr, stderr[-600:]


@pytest.mark.parametrize("name, message", [(PROTOCOL, "finite check protocol changed after its run"),
                                           (FORECAST, "finite check forecast changed after its run")])
def test_a_changed_protocol_or_forecast_fails(tmp_path, name, message):
    root = split.copy(tmp_path)
    path = root / name
    path.write_bytes(lf(path).replace(b'"schema_version": 1', b'"schema_version": 2'))
    assert message in split.failure(root)


@pytest.mark.parametrize("name", [HEADER, BENCHMARK])
def test_a_source_other_than_the_timed_one_fails(tmp_path, name):
    root = split.copy(tmp_path)
    path = root / name
    path.write_bytes(lf(path) + b"// one more line\n")
    assert f"{name} is no longer the one the finite check session timed" in split.failure(root)


@pytest.mark.parametrize("name", ["src/kernels.cpp", "src/cuda.cu", "src/sycl.cpp"])
@pytest.mark.parametrize("call", [
    "",
    "// detail::finite(image);\n",
    "/* detail::finite(image); */",
    "detail::finite(image); for (double v : image) if (!std::isfinite(v)) throw std::invalid_argument(\"\");",
])
def test_a_path_that_skips_the_shared_check_or_keeps_a_loop_fails(tmp_path, name, call):
    root = split.copy(tmp_path)
    path = root / name
    text = path.read_text(encoding="utf-8")
    assert text.count("detail::finite(image);") == 1
    path.write_text(text.replace("detail::finite(image);", call), encoding="utf-8", newline="\n")
    assert f"{name} no longer checks its input through detail::finite alone" in split.failure(root)


@pytest.mark.parametrize("name, message", [("finite-check-results.md", "finite check results page differs"),
                                           ("evidence/finite-check-forecast-check.csv", "finite check table differs")])
def test_a_changed_page_or_check_table_fails(tmp_path, name, message):
    root = split.copy(tmp_path)
    path = root / "docs" / name
    text = path.read_text(encoding="utf-8")
    assert "1024" in text
    path.write_text(text.replace("1024", "1025", 1), encoding="utf-8", newline="\n")
    assert message in split.failure(root)


def test_git_holds_the_protocol_before_the_session_and_both_timed_trees():
    git = split.git
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("a shallow checkout does not hold the history")
    receipt = json.loads((ROOT / RECEIPT).read_bytes())
    commit = receipt["protocol_commit"]
    committed = datetime.fromisoformat(git("show", "-s", "--format=%cI", commit).stdout.strip())
    assert committed < datetime.fromisoformat(receipt["started_utc"])
    for path, key in ((PROTOCOL, "protocol_sha256"), (FORECAST, "forecast_sha256")):
        blob = git("show", f"{commit}:{path.as_posix()}")
        assert hashlib.sha256(blob.stdout.encode("utf-8")).hexdigest() == receipt[key]
    for build in receipt["builds"].values():
        assert git("merge-base", "--is-ancestor", commit, build["commit"]).returncode == 0
        listed = git("ls-tree", build["commit"], "--", HEADER).stdout.split()
        assert (listed[2] if listed else None) == build["header_blob"]
        assert git("rev-parse", f"{build['commit']}:{BENCHMARK}").stdout.strip() == receipt["benchmark_blob"]
    for path in (SAMPLES, RECEIPT):
        added = git("log", "--diff-filter=A", "--format=%H", "--", path.as_posix()).stdout.split()
        if not added:
            pytest.skip(f"{path.as_posix()} is not committed yet")
        # The commit that first added the samples comes after the build the session timed.
        assert git("merge-base", "--is-ancestor", receipt["builds"]["after"]["commit"], added[-1]).returncode == 0
        assert added[-1] != receipt["builds"]["after"]["commit"]
        assert f"`{added[-1]}`" in (ROOT / "docs" / "finite-check-results.md").read_text(encoding="utf-8")
