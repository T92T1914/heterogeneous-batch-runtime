"""tools/report_cuda_split.py against the retained split session: the page and the check table, the
reason rule for every miss, and refusal of changed inputs."""
import csv
from fractions import Fraction
import importlib.util
import json
import math
from pathlib import Path
import re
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
    # The table's decimals read as exact fractions, so a row exactly on the 25 percent line is within it.
    line, under_line = Fraction(1, 4), Fraction(1, 1000)
    for row in rows():
        predicted, measured, rule = (Fraction(row[k]) for k in ("predicted_ms", "measured_ms", "session_rule_ms"))
        within = measured > 0 and abs(predicted / measured - 1) <= line
        under = predicted < under_line and measured < under_line
        session = measured > 0 and abs(rule / measured - 1) <= line
        assert row["miss"] == ("no" if within else "yes")
        if within:
            assert row["reason"] == ""
        elif under:
            assert row["reason"] == "under 1 us"
        elif session:
            assert row["reason"] == "session"
        else:
            assert row["reason"] == "not explained"


def test_a_prediction_exactly_on_the_25_percent_line_is_within_it():
    # 0.0015 over 0.0012 is exactly 1.25, which binary floating point reads as a little more.
    assert 0.0015 / 0.0012 - 1 > report.MISS
    assert report.within(Fraction("0.0015"), Fraction("0.0012"))
    assert report.within(Fraction("0.0009"), Fraction("0.0012"))
    assert not report.within(Fraction("0.001500001"), Fraction("0.0012"))
    assert not report.within(Fraction("0.000899999"), Fraction("0.0012"))
    assert not report.within(Fraction("0.0015"), Fraction(0))
    row = [r for r in rows() if (r["build"], r["distribution"], r["backend"], r["side"], r["measure"]) ==
           ("context", "single_bin", "cuda_shared", "256", "allocate host result")]
    assert len(row) == 1
    assert (row[0]["predicted_ms"], row[0]["measured_ms"], row[0]["error"]) == ("0.001500000", "0.001200000", "+0.2500")
    assert (row[0]["miss"], row[0]["reason"]) == ("no", "")


def range_check_sources(tmp_path):
    for name in ("include/hbr/detail/validation.hpp", "src/cuda.cu", "tools/cuda_benchmark.cpp", "CMakeLists.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    return tmp_path


def test_the_range_check_paragraph_reads_the_current_source(tmp_path):
    assert report.range_check_reading(range_check_sources(tmp_path))["header"] == "include/hbr/detail/validation.hpp"
    page = (ROOT / report.PAGE).read_text(encoding="utf-8")
    assert "699,050 of 1,048,576 elements" in page and "no code changed for this page" in page


def old_header(header):
    """The header as the session ran it: the loop's body in reduction_range itself, with no first pass."""
    loop = report.function_body(header, "reduction_range_loop")
    return ("#pragma once\nnamespace hbr::detail {\n" + loop.replace("inline void reduction_range_loop(", "inline void reduction_range(")
            + "\n}\n}\n")


def test_the_paragraph_names_the_renamed_loop_only_when_the_header_has_one(tmp_path):
    root = range_check_sources(tmp_path)
    header = (root / "include/hbr/detail/validation.hpp").read_text(encoding="utf-8")
    assert report.range_check_reading(root)["renamed"] == ("inline void reduction_range_loop(" in header)
    (root / "include/hbr/detail/validation.hpp").write_text(old_header(header), encoding="utf-8")
    assert report.range_check_reading(root)["renamed"] is False
    page = (ROOT / report.PAGE).read_text(encoding="utf-8")
    assert ("renamed `detail::reduction_range_loop` with its body unchanged" in page) == ("inline void reduction_range_loop(" in header)


@pytest.mark.parametrize("old, new", [
    ("if (!reduction_range_bounded(values, mask)) reduction_range_loop(values, mask);",
     "(void)reduction_range_bounded(values, mask);"),
    ("if (!reduction_range_bounded(values, mask)) reduction_range_loop(values, mask);",
     "if (reduction_range_bounded(values, mask)) reduction_range_loop(values, mask);"),
    ("std::numeric_limits<double>::max() / 8 / static_cast<double>(n)", "std::numeric_limits<double>::max() / static_cast<double>(n)"),
])
def test_a_first_pass_the_page_does_not_describe_is_refused(tmp_path, old, new):
    root = range_check_sources(tmp_path)
    path = root / "include/hbr/detail/validation.hpp"
    header = path.read_text(encoding="utf-8")
    if "reduction_range_bounded" not in header:
        pytest.skip("the header has no first pass")
    assert old in header
    path.write_text(header.replace(old, new), encoding="utf-8")
    with pytest.raises(SystemExit, match="detail::reduction_range no longer does what the page says"):
        report.range_check_reading(root)


def test_a_changed_loop_body_is_refused_in_either_form(tmp_path):
    root = range_check_sources(tmp_path)
    path = root / "include/hbr/detail/validation.hpp"
    header = path.read_text(encoding="utf-8")
    for text in (header, old_header(header) if "reduction_range_loop" in header else header):
        path.write_text(text.replace("double upper = 0;", "double upper = 0.0;", 1), encoding="utf-8")
        with pytest.raises(SystemExit, match="no longer does what the page says"):
            report.range_check_reading(root)


@pytest.mark.parametrize("name, old, new, message", [
    ("src/cuda.cu", 'detail::reduction_range(values, mask); HBR_PROBE("check input");',
     'detail::reduction_range(values, mask); detail::reduction_range(values, mask); HBR_PROBE("check input");',
     "no longer bracket"),
    ("include/hbr/detail/validation.hpp", "std::nextafter", "std::nexttoward", "no longer does what the page says"),
    ("include/hbr/detail/validation.hpp", "if (mask[i])", "if (true)", "no longer does what the page says"),
    ("include/hbr/detail/validation.hpp", "const double residual = (upper - (sum - recovered)) + (value - recovered);",
     "const double residual = 0;", "no longer does what the page says"),
    ("include/hbr/detail/validation.hpp", "residual > 0 ? std::nextafter(sum, std::numeric_limits<double>::infinity()) : sum",
     "std::nextafter(sum, std::numeric_limits<double>::infinity())", "no longer does what the page says"),
    ("CMakeLists.txt", "HBR_PROBE_STEPS=1 HBR_PROBE_CHECKS=1 HBR_PROBE_WAIT=1", "HBR_PROBE_STEPS=1 HBR_PROBE_WAIT=1",
     "no longer read the clock after the finite check"),
    ("tools/cuda_benchmark.cpp", "mask[i] = i%3 != 0;", "mask[i] = i%2 != 0;", "multiples of three"),
])
def test_a_changed_range_check_source_is_refused(tmp_path, name, old, new, message):
    root = range_check_sources(tmp_path)
    text = (root / name).read_text(encoding="utf-8")
    assert old in text
    (root / name).write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(SystemExit, match=message):
        report.range_check_reading(root)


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


figure = load("render_split_figure", ROOT / "tools" / "render_split_figure.py")


def test_figure_draws_only_obscur_values_and_outlined_text():
    record = json.loads((ROOT / report.FIGURE_RECORD).read_text(encoding="utf-8"))
    tokens = json.loads((ROOT / "docs" / "figure-tokens-obscur.json").read_text(encoding="utf-8"))["Obscur"]
    allowed = {tokens[role].lower() for role in record["palette_roles"]}
    for name in figure.FILES:
        if not name.endswith(".svg"):
            continue
        svg = (ROOT / name).read_text(encoding="utf-8")
        assert "<text" not in svg
        colors = {c.lower() for c in re.findall(r"#[0-9a-fA-F]{6}\b", svg)}
        assert colors and colors <= allowed, colors - allowed
    assert record["points"] == figure.points()
    figure.check_outputs()


def test_figure_shows_the_page_values():
    numbers = report.analyse(report.load())
    data = figure.points()
    assert [(p["workload"], p["distribution"], p["backend"]) for p in data["copy_back"]] == list(report.cost_model.CONDITIONS)
    for p in data["copy_back"]:
        cell = (p["workload"], p["distribution"], p["backend"], 32)
        assert p["wait_ms"] == round(numbers["copy_back"][cell]["wait"], 9)
        assert p["copy_ms"] == round(numbers["copy_back"][cell]["copy"], 9)
    for p in data["context"]:
        cell = (p["workload"], p["distribution"], p["backend"], 32)
        assert p["context_call_ms"] == round(numbers["context"][cell]["context"], 9)
        assert p["probe_call_ms"] == round(numbers["context"][cell]["probe"], 9)
        assert p["predicted_call_ms"] == round(report.find(numbers, "context", cell, "complete call")["predicted"], 9)


def test_the_printed_answers_do_not_depend_on_how_sum_rounds(monkeypatch):
    # The same stand in as in test_report_cuda_gen4.py, for the answers printed without an argument.
    def compensated(values):
        values = list(values)
        return math.fsum(values) if any(isinstance(v, float) for v in values) else sum(values)

    data = report.load()
    printed = report.answers(report.analyse(data))
    monkeypatch.setattr(report, "sum", compensated, raising=False)
    assert report.answers(report.analyse(data)) == printed
