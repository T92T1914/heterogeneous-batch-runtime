"""validate_evidence.py against changed copies of the retained compiler session, and the receipt's
commits against git."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

import pytest

import test_validate_cuda_split as split

ROOT = split.ROOT
EVIDENCE = Path("docs") / "evidence"
RECEIPT = EVIDENCE / "host-check-compilers-execution.json"
SAMPLES = EVIDENCE / "host-check-compilers.csv"
PROTOCOL = Path("docs") / "host-check-compilers-protocol.json"
PAGE = Path("docs") / "host-check-compilers-results.md"
HELD = {"protocol_blob": PROTOCOL.as_posix(), "runner_blob": "tools/run_host_check_compilers.py",
        "analysis_blob": "tools/report_host_check_compilers.py"}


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


def change_samples(root, change, pin=True):
    """Change the samples and the receipt's hash of them, and with pin the validator's hashes."""
    path = root / SAMPLES
    before = lf(path)
    after = change(before)
    assert after != before
    path.write_bytes(after)
    change_receipt(root, lambda r: r.update(csv_sha256=split.lf_hash(after)))
    if pin:
        split.repin(root, split.lf_hash(before), split.lf_hash(after))


def slower(block):
    """Every finite time of one block ten times as long."""
    def rewrite(data):
        lines = data.decode("utf-8").splitlines()
        for index, line in enumerate(lines):
            if line.startswith(f"{block},"):
                cells = line.split(",")
                cells[7] = str(10 * int(cells[7]) + 1)
                lines[index] = ",".join(cells)
        return ("\n".join(lines) + "\n").encode("utf-8")
    return rewrite


def test_the_retained_session_passes_with_windows_line_endings(tmp_path):
    root = split.copy(tmp_path)
    for name in (RECEIPT, PROTOCOL, SAMPLES, *(Path(path) for key, path in HELD.items() if key != "protocol_blob")):
        (root / name).write_bytes(lf(root / name).replace(b"\n", b"\r\n"))
    result = split.validate(root)
    assert result.returncode == 0, result.stderr
    assert "48 blocks of the host checks with three compilers and 6048 rows" in result.stdout


def test_changed_samples_fail_against_the_pinned_hash(tmp_path):
    root = split.copy(tmp_path)
    change_samples(root, slower(7), pin=False)
    assert "Retained evidence changed: host-check-compilers.csv" in split.failure(root)


def test_changed_samples_with_every_hash_rewritten_differ_from_the_page(tmp_path):
    root = split.copy(tmp_path)
    change_samples(root, slower(7))
    assert "The compiler results page differs" in split.failure(root)


def test_samples_out_of_the_plan_fail_with_every_hash_rewritten(tmp_path):
    root = split.copy(tmp_path)
    change_samples(root, lambda data: data.replace(b",32,1,", b",32,2,", 1))
    assert "do not follow the protocol's plan" in split.failure(root)


def test_a_changed_receipt_fails_against_the_pinned_hash(tmp_path):
    root = split.copy(tmp_path)
    change_receipt(root, lambda r: r["loads"][0].update(load_percent=99), pin=False)
    assert "Retained evidence changed: host-check-compilers-execution.json" in split.failure(root)


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(status="failed"), "the compiler session did not pass"),
    (lambda r: r["blocks"][5].update(exit_code=1), "a block of the compiler session did not pass"),
    (lambda r: r["programs"][0].update(commit="0" * 40), "does not name the twelve programs"),
    (lambda r: r["compilers"]["gcc"].update(id="GNU 14.2.0"), "a build used another compiler"),
])
def test_a_changed_receipt_fails_with_its_hash_rewritten(tmp_path, change, message):
    root = split.copy(tmp_path)
    change_receipt(root, change)
    assert message in split.failure(root)


@pytest.mark.parametrize("name", [HELD["runner_blob"], HELD["analysis_blob"]])
def test_a_rule_changed_after_the_session_fails(tmp_path, name):
    root = split.copy(tmp_path)
    path = root / name
    path.write_bytes(lf(path) + b"# one more line\n")
    assert f"{name} changed after the session" in split.failure(root)


def test_a_changed_page_fails(tmp_path):
    root = split.copy(tmp_path)
    text = (root / PAGE).read_text(encoding="utf-8")
    (root / PAGE).write_text(text.replace("1024", "1025", 1), encoding="utf-8", newline="\n")
    assert "The compiler results page differs" in split.failure(root)


def test_git_holds_the_protocol_the_runner_and_the_rules_before_the_session():
    git = split.git
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("a shallow checkout does not hold the history")
    receipt = json.loads((ROOT / RECEIPT).read_bytes())
    commit = receipt["protocol_commit"]
    committed = git("show", "-s", "--format=%cI", commit).stdout.strip()
    assert datetime.fromisoformat(committed) < datetime.fromisoformat(receipt["started_utc"])
    text = git("show", f"{commit}:{PROTOCOL.as_posix()}").stdout
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == receipt["protocol_sha256"]
    for key, path in HELD.items():
        assert git("rev-parse", f"{commit}:{path}").stdout.strip() == receipt[key]
    for path in (RECEIPT, SAMPLES):
        added = git("log", "--diff-filter=A", "--format=%H", "--", path.as_posix()).stdout.split()
        if not added:
            pytest.skip(f"{path.as_posix()} is not committed yet")
        # The commit that first added the samples comes after the one that fixed the rules.
        assert git("merge-base", "--is-ancestor", commit, added[-1]).returncode == 0 and added[-1] != commit
