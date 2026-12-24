"""validate_evidence.py against changed copies of the retained range check session, and the receipt's
commits against git."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pytest

import test_validate_cuda_split as split

ROOT = split.ROOT
EVIDENCE = Path("docs") / "evidence"
RECEIPT = EVIDENCE / "range-check-execution.json"
SAMPLES = EVIDENCE / "range-check.csv"
PROTOCOL = Path("docs") / "range-check-protocol.json"
FORECAST = EVIDENCE / "range-check-forecast.json"
HEADER = "include/hbr/detail/validation.hpp"
BENCHMARK = "tools/range_check_benchmark.cpp"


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


def slower_sample(data):
    """The last sample of the session, a warm fallback one at the largest size, made a millisecond longer."""
    head, _, last = data.rstrip(b"\n").rpartition(b",")
    return head + b"," + str(int(last) + 1_000_000).encode() + b"\n"


def longer(chosen, factor):
    """Every range check of the chosen rows made longer by a whole factor, with every row still in the plan."""
    def change(data):
        lines = data.decode("utf-8").splitlines()
        rows = list(csv.DictReader(lines))
        for row in rows:
            if chosen(row):
                row["range_ns"] = str(int(row["range_ns"]) * factor)
        return ("\n".join([lines[0]] + [",".join(row.values()) for row in rows]) + "\n").encode("utf-8")
    return change


def test_the_retained_session_passes(tmp_path):
    result = split.validate(split.copy(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "8 range check blocks with 1008 rows and 24 predictions" in result.stdout


def test_either_line_ending_passes(tmp_path):
    root = split.copy(tmp_path)
    for name in (RECEIPT, SAMPLES):
        (root / name).write_bytes(lf(root / name).replace(b"\n", b"\r\n"))
    assert split.validate(root).returncode == 0


@pytest.mark.parametrize("vouch", [False, True])
def test_changed_samples_fail_against_the_pinned_hash(tmp_path, vouch):
    root = split.copy(tmp_path)
    change_samples(root, slower_sample, vouch=vouch, pin=False)
    assert "Retained evidence changed: range-check.csv" in split.failure(root)


def test_a_changed_receipt_fails_against_the_pinned_hash(tmp_path):
    root = split.copy(tmp_path)
    change_receipt(root, lambda r: r["loads"][0].update(load_percent=1), pin=False)
    assert "Retained evidence changed: range-check-execution.json" in split.failure(root)


@pytest.mark.parametrize("change, message", [
    (lambda d: d.replace(b"\n0,before,", b"\n0,after,", 1), "do not follow the protocol's plan"),
    (lambda d: b"\n".join(d.split(b"\n")[:-2]) + b"\n", "do not follow the protocol's plan"),
    (longer(lambda row: row["build"] == "after", 10), "not faster by the protocol's rule"),
    (longer(lambda row: (row["block"], row["condition"], row["side"]) == ("1", "plain", "256"), 2), "results page differs"),
])
def test_changed_samples_fail_with_every_hash_rewritten(tmp_path, change, message):
    root = split.copy(tmp_path)
    change_samples(root, change)
    stderr = split.failure(root)
    assert message in stderr, stderr[-600:]


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(status="failed"), "the range check session did not pass"),
    (lambda r: r["blocks"][5].update(exit_code=1), "a block of the range check session did not pass"),
    (lambda r: r["builds"]["after"].update(header_blob=r["builds"]["before"]["header_blob"]), "another header"),
    (lambda r: r["builds"]["before"].update(commit="0" * 40), "results page differs"),
    (lambda r: r["loads"].pop(), "load reading is missing"),
    (lambda r: r["loads"][2].update(load_percent=None), "load reading is missing"),
])
def test_a_changed_receipt_fails_with_its_hash_rewritten(tmp_path, change, message):
    root = split.copy(tmp_path)
    change_receipt(root, change)
    stderr = split.failure(root)
    assert message in stderr, stderr[-600:]


@pytest.mark.parametrize("name, message", [(PROTOCOL, "range check protocol changed after its run"),
                                           (FORECAST, "range check forecast changed after its run")])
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
    assert f"{name} is no longer the one the range check session timed" in split.failure(root)


@pytest.mark.parametrize("name, message", [("range-check-results.md", "range check results page differs"),
                                           ("evidence/range-check-forecast-check.csv", "range check table differs")])
def test_a_changed_page_or_check_table_fails(tmp_path, name, message):
    root = split.copy(tmp_path)
    path = root / "docs" / name
    text = path.read_text(encoding="utf-8")
    assert "1024" in text
    path.write_text(text.replace("1024", "1025", 1), encoding="utf-8", newline="\n")
    assert message in split.failure(root)


def test_git_holds_the_protocol_before_the_session_and_both_timed_headers():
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
        assert git("rev-parse", f"{build['commit']}:{HEADER}").stdout.strip() == build["header_blob"]
        assert git("rev-parse", f"{build['commit']}:{BENCHMARK}").stdout.strip() == receipt["benchmark_blob"]
    for path in (SAMPLES, RECEIPT):
        added = git("log", "--diff-filter=A", "--format=%H", "--", path.as_posix()).stdout.split()
        if not added:
            pytest.skip(f"{path.as_posix()} is not committed yet")
        # The commit that first added the samples comes after the build the session timed.
        assert git("merge-base", "--is-ancestor", receipt["builds"]["after"]["commit"], added[-1]).returncode == 0
        assert added[-1] != receipt["builds"]["after"]["commit"]
        assert f"`{added[-1]}`" in (ROOT / "docs" / "range-check-results.md").read_text(encoding="utf-8")
