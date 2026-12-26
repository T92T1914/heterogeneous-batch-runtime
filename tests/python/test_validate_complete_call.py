"""validate_evidence.py against changed copies of the retained complete call session, and the receipt's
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
RECEIPT = EVIDENCE / "complete-call-execution.json"
PROTOCOL = Path("docs") / "complete-call-protocol.json"
FORECAST = EVIDENCE / "complete-call-forecast.json"
SAMPLES = {key: EVIDENCE / f"complete-call-{key}.csv" for key in ("calls", "checks", "link")}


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


def change_samples(root, key, change, vouch=True, pin=True):
    """Change one file of samples, with vouch also the receipt's hash of it and with pin the validator's."""
    path = root / SAMPLES[key]
    before = lf(path)
    after = change(before)
    assert after != before
    path.write_bytes(after)
    if vouch:
        change_receipt(root, lambda r: r.update({f"{key}_sha256": split.lf_hash(after)}))
    if pin:
        split.repin(root, split.lf_hash(before), split.lf_hash(after))


def changed_rows(chosen, change):
    """The chosen rows changed by one function, with every other byte as it was."""
    def rewrite(data):
        lines = data.decode("utf-8").splitlines()
        rows = list(csv.DictReader(lines))
        for index, row in enumerate(rows, 1):
            if chosen(row):
                change(row)
                lines[index] = ",".join(row.values())
        return ("\n".join(lines) + "\n").encode("utf-8")
    return rewrite


def doubled(column):
    return lambda row: row.update({column: repr(2 * float(row[column])) if "." in row[column] else str(2 * int(row[column]))})


def test_the_retained_session_passes_with_either_line_ending(tmp_path):
    root = split.copy(tmp_path)
    for name in (RECEIPT, PROTOCOL, FORECAST, *SAMPLES.values()):
        (root / name).write_bytes(lf(root / name).replace(b"\n", b"\r\n"))
    result = split.validate(root)
    assert result.returncode == 0, result.stderr
    assert "32 complete call blocks with 5760 calls, 4032 host checks" in result.stdout


@pytest.mark.parametrize("key, column", [("calls", "host_total_ms"), ("checks", "finite_ns")])
def test_changed_samples_fail_against_the_pinned_hash(tmp_path, key, column):
    root = split.copy(tmp_path)
    change_samples(root, key, changed_rows(lambda row: row["block"] == "7", doubled(column)), pin=False)
    assert f"Retained evidence changed: complete-call-{key}.csv" in split.failure(root)


def test_a_changed_sample_and_output_hash_still_differ_from_the_page(tmp_path):
    root = split.copy(tmp_path)
    change_samples(root, "checks", changed_rows(lambda row: row["block"] == "31", doubled("finite_ns")))
    lines = lf(root / SAMPLES["checks"]).decode("utf-8").splitlines()
    # The mask selects two of every three values.
    counts = {side: int(side) ** 2 - (int(side) ** 2 + 2) // 3 for side in ("32", "256", "1024")}
    rows = [line.split(",") for line in lines[1:] if line.startswith("31,")]
    assert rows[0][1] == "before"
    printed = ["condition,side,iteration,selected,finite_ns,range_ns", *(",".join([*r[2:5], str(counts[r[3]]), *r[5:]]) for r in rows)]
    digest = hashlib.sha256("".join(line + "\r\n" for line in printed).encode("utf-8")).hexdigest()
    change_receipt(root, lambda r: r["blocks"][31]["check"].update(stdout_sha256=digest))
    assert "complete call results page differs" in split.failure(root)


def test_a_changed_receipt_fails_against_the_pinned_hash(tmp_path):
    root = split.copy(tmp_path)
    change_receipt(root, lambda r: r["loads"][0].update(load_percent=1), pin=False)
    assert "Retained evidence changed: complete-call-execution.json" in split.failure(root)


@pytest.mark.parametrize("key, change, message", [
    ("calls", lambda d: d.replace(b"\n0,before,", b"\n0,after,", 1), "the call rows are not the protocol's blocks in order"),
    ("calls", changed_rows(lambda row: row["build"] == "after" and row["workload"] == "stencil3x3", doubled("host_total_ms")),
     "the call rows of block 1 are not what its program printed"),
    ("checks", lambda d: d.replace(b"\n0,before,plain,32,1,", b"\n0,before,plain,32,2,", 1), "the check rows are not the protocol's plan"),
    ("link", changed_rows(lambda row: row["block"] == "7", lambda row: row.update(gen_current="1")), "block 7 showed generation 4"),
])
def test_changed_samples_fail_with_every_hash_rewritten(tmp_path, key, change, message):
    root = split.copy(tmp_path)
    change_samples(root, key, change)
    stderr = split.failure(root)
    assert message in stderr, stderr[-600:]


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(status="unqualified"), "the session did not pass"),
    (lambda r: r["blocks"][5]["call"].update(exit_code=1), "a block of the session did not pass"),
    (lambda r: r["builds"]["before"].update(commit="0" * 40), "not at the commit the protocol names"),
    (lambda r: r["builds"]["after"]["sources"].update(src="0" * 40), "other sources than the protocol names"),
    (lambda r: r["held"].update(analysis_blob="0" * 40), "report_complete_call.py is no longer the file the session's receipt records"),
    (lambda r: r["loads"][2].update(gpu_percent=None), "a load reading is missing"),
    (lambda r: r["quiet_readings"][-1].update(load_percent=30), "did not wait for the quiet readings"),
    (lambda r: r.update(protocol_committed_utc=r["finished_utc"]), "not older than the session"),
])
def test_a_changed_receipt_fails_with_its_hash_rewritten(tmp_path, change, message):
    root = split.copy(tmp_path)
    change_receipt(root, change)
    stderr = split.failure(root)
    assert message in stderr, stderr[-600:]


@pytest.mark.parametrize("name, message", [(PROTOCOL, "the protocol file changed after the session"),
                                           (FORECAST, "the forecast file changed after the session")])
def test_a_changed_protocol_or_forecast_fails(tmp_path, name, message):
    root = split.copy(tmp_path)
    path = root / name
    path.write_bytes(lf(path).replace(b'"schema_version": 1', b'"schema_version": 2'))
    assert message in split.failure(root)


@pytest.mark.parametrize("name", ["tools/report_complete_call.py", "tools/run_complete_call.py", "tools/forecast_complete_call.py"])
def test_a_rule_changed_after_the_session_fails(tmp_path, name):
    root = split.copy(tmp_path)
    path = root / name
    path.write_bytes(lf(path) + b"# one more line\n")
    assert f"{name} is no longer the file the session's receipt records" in split.failure(root)


@pytest.mark.parametrize("name, message", [("complete-call-results.md", "complete call results page differs"),
                                           ("evidence/complete-call-forecast-check.csv", "complete call check table differs")])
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
    after = receipt["builds"]["after"]["commit"]
    for path, name in ((PROTOCOL, "protocol"), (FORECAST, "forecast")):
        commit = receipt[f"{name}_commit"]
        committed = git("show", "-s", "--format=%cI", commit).stdout.strip()
        assert committed == receipt[f"{name}_committed_utc"]
        assert datetime.fromisoformat(committed) < datetime.fromisoformat(receipt["started_utc"])
        assert git("merge-base", "--is-ancestor", commit, after).returncode == 0
        text = git("show", f"{after}:{path.as_posix()}").stdout
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == receipt[f"{name}_sha256"]
    # The rules, the runner and the forecast script the receipt records are the ones of the protocol's commit.
    held = {"protocol_blob": PROTOCOL.as_posix(), "forecast_blob": FORECAST.as_posix(), "runner_blob": "tools/run_complete_call.py",
            "analysis_blob": "tools/report_complete_call.py", "forecast_script_blob": "tools/forecast_complete_call.py"}
    assert receipt["held"] == {key: git("rev-parse", f"{receipt['protocol_commit']}:{path}").stdout.strip() for key, path in held.items()}
    for build in receipt["builds"].values():
        for path, blob in build["sources"].items():
            assert git("rev-parse", f"{build['commit']}:{path}").stdout.strip() == blob
    for path in (RECEIPT, *SAMPLES.values()):
        added = git("log", "--diff-filter=A", "--format=%H", "--", path.as_posix()).stdout.split()
        if not added:
            pytest.skip(f"{path.as_posix()} is not committed yet")
        # The commit that first added the samples comes after the build the session timed.
        assert git("merge-base", "--is-ancestor", after, added[-1]).returncode == 0 and added[-1] != after
