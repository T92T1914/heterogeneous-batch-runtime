"""tools/report_cuda_split.py against the retained split session: the page and the check table, the
reason rule for every miss, and refusal of changed inputs."""
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import statistics

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = load("report_cuda_split", ROOT / "tools" / "report_cuda_split.py")


def rows():
    return list(csv.DictReader((ROOT / report.TABLE).read_text(encoding="utf-8").splitlines()))


def test_the_page_and_the_check_table_match_the_retained_session():
    page, table = report.outputs()
    assert (ROOT / report.PAGE).read_text(encoding="utf-8") == page
    assert (ROOT / report.TABLE).read_text(encoding="utf-8") == table


def test_every_prediction_is_in_the_check_table_once():
    forecast = json.loads((ROOT / "docs" / "evidence" / "cuda-split-forecast.json").read_text(encoding="utf-8"))
    keys = [(r["build"], r["workload"], r["distribution"], r["backend"], int(r["side"]), r["measure"]) for r in rows()]
    expected = [(p["build"], p["workload"], p["distribution"], p["backend"], p["side"], p["measure"])
                for p in forecast["predictions"]]
    assert keys == expected and len(set(keys)) == 192


def test_every_miss_carries_the_reason_its_rule_gives():
    for row in rows():
        predicted, measured, rule = (float(row[k]) for k in ("predicted_ms", "measured_ms", "session_rule_ms"))
        within = measured > 0 and abs(predicted / measured - 1) <= report.MISS
        under = predicted < report.UNDER_MS and measured < report.UNDER_MS
        session = measured > 0 and abs(rule / measured - 1) <= report.MISS
        assert row["miss"] == ("no" if within else "yes")
        if within:
            assert row["reason"] == ""
        elif under:
            assert row["reason"] == "under 1 us"
        elif session:
            assert row["reason"] == "session"
        else:
            assert row["reason"] == "not explained"


def test_the_session_rule_reads_this_sessions_probe_build():
    calls = list(csv.DictReader((ROOT / "docs" / "evidence" / "cuda-split-calls.csv").read_text(encoding="utf-8").splitlines()))
    for row in rows():
        if row["build"] == "wait" and row["measure"] == "cudaMemcpyAsync to host":
            downloads = [float(c["download_ms"]) for c in calls
                         if (c["build"], c["workload"], c["distribution"], c["backend"], c["side"]) ==
                         ("probe", row["workload"], row["distribution"], row["backend"], row["side"])
                         and int(c["iteration"]) > 0]
            assert len(downloads) == 20
            assert row["session_rule_ms"] == f"{statistics.median(downloads):.9f}"


def copy(tmp_path):
    shutil.copytree(ROOT / "docs", tmp_path / "docs")
    return tmp_path


@pytest.mark.parametrize("name, message", [
    ("cuda-split-steps.csv", "retained samples changed"),
    ("cuda-split-calls.csv", "retained samples changed"),
    ("cuda-split-forecast.json", "split forecast changed"),
])
def test_a_changed_input_is_refused(tmp_path, name, message):
    root = copy(tmp_path)
    path = root / "docs" / "evidence" / name
    data = path.read_bytes()
    index = data.rindex(b"1")
    path.write_bytes(data[:index] + b"2" + data[index + 1:])
    with pytest.raises(SystemExit, match=message):
        report.load(root)


def test_an_unpassed_session_is_refused(tmp_path):
    root = copy(tmp_path)
    path = root / "docs" / "evidence" / "cuda-split-execution.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    receipt["status"] = "unqualified"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(SystemExit, match="did not pass"):
        report.load(root)
