import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = load("report_cuda_gen4", ROOT / "tools" / "report_cuda_gen4.py")
figure = load("render_forecast_figure", ROOT / "tools" / "render_forecast_figure.py")
DATA = report.load()
ENTRIES = report.compare(DATA)
INPUTS = ("docs/cuda-gen4-protocol.json", "docs/evidence/cuda-gen4.csv", "docs/evidence/cuda-gen4-execution.json",
          "docs/evidence/cost-model-forecast.json", "docs/cuda-probe-protocol.json", "docs/evidence/cuda-probe-calls.csv",
          "docs/evidence/cuda-probe-steps.csv", "docs/evidence/cuda-probe-execution.json")


def copy_inputs(tmp_path):
    for name in INPUTS:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    return tmp_path


def rewrite_receipt(root, **fields):
    path = root / "docs" / "evidence" / "cuda-gen4-execution.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    receipt.update(fields)
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


@pytest.mark.parametrize("fit, change, overlap, september, measured, byte_part, expected", [
    (0.40, 0.00, False, 1.0, 1.0, 0.1, "fit"),
    (-0.30, -0.10, False, 1.0, 1.0, 0.1, "fit"),
    # A tie between the factors goes to the fit.
    (0.25, 0.25, False, 1.0, 0.5, 0.6, "fit"),
    # The factors are compared as logarithms: 1.5 is a smaller factor than 0.6, though 0.5 is more than 0.4.
    (0.50, -0.40, False, 1.0, 0.6, 0.5, "byte part"),
    (0.05, 0.40, True, 1.0, 0.6, 0.5, "spread"),
    (0.05, 0.40, False, 1.0, 0.6, 0.5, "byte part"),
    (0.05, 0.40, False, 1.0, 0.5, 0.5, "byte part"),
    (0.05, 0.40, False, 1.0, 1.0, 0.5, "byte part"),
    (0.05, 0.40, False, 1.0, 1.2, 0.5, "not explained"),
    (0.05, 0.40, False, 1.0, 0.4, 0.5, "not explained"),
])
def test_reason_is_the_first_rule_that_holds(fit, change, overlap, september, measured, byte_part, expected):
    assert report.reason(fit, change, september, measured, byte_part, overlap) == expected


@pytest.mark.parametrize("before, after, expected", [
    ([1, 2, 3, 4, 5], [2, 3, 4, 5, 6], True),
    # The ranges meet at one sample, but each median lies outside the other range.
    ([1, 2, 3, 4, 10], [6, 7, 8, 9, 10], False),
    ([1, 2, 3, 4, 5], [5, 6, 7, 8, 9], False),
    ([1, 1, 3, 3, 3], [3, 3, 3, 4, 4], True),
])
def test_samples_separate_the_runs_unless_each_median_lies_in_the_other_range(before, after, expected):
    assert report.unseparated(before, after) is expected


def test_every_error_splits_into_its_two_factors():
    assert len(ENTRIES) == 3 * 6 * 3
    for entry in ENTRIES:
        for variant in report.VARIANTS:
            forecast = entry["forecasts"][variant]
            assert math.isclose((1 + entry["fit_error"]) * (1 + forecast["change_error"]), 1 + forecast["error"],
                                rel_tol=1e-12)
            assert forecast["miss"] == (abs(forecast["error"]) > 0.25)
            assert bool(forecast["reason"]) == forecast["miss"]


def test_measured_medians_are_the_five_warm_samples():
    rows = DATA["rows"]
    entry = next(e for e in ENTRIES if e["model"] == "complete" and e["condition"][0] == "masked_reduce"
                 and e["side"] == 1024)
    warm = sorted(float(r["host_total_ms"]) for r in rows if r["workload"] == "masked_reduce" and r["side"] == "1024"
                  and r["backend"] == "cuda_baseline" and r["iteration"] != "0")
    assert len(warm) == 5 and entry["measured"] == warm[2]
    assert entry["measured_range"] == (warm[0], warm[-1])


def test_committed_page_table_and_figure_are_the_generated_ones():
    page, table = report.outputs()
    assert (ROOT / report.PAGE).read_text(encoding="utf-8") == page
    assert (ROOT / report.TABLE).read_text(encoding="utf-8") == table
    assert len(list(csv.DictReader(io.StringIO(table)))) == 108
    figure.check_outputs()


def test_page_names_every_miss_with_a_reason():
    page = (ROOT / report.PAGE).read_text(encoding="utf-8")
    cells = re.findall(r"\| ([+-]?\d+%)( miss, [a-z ,]+)? \|", page)
    misses = [c for c in cells if c[1]]
    assert len(misses) == sum(e["forecasts"][v]["miss"] for e in ENTRIES for v in report.VARIANTS) == 53
    assert {c[1] for c in misses} == {f" miss, {r}" for r in report.REASONS if r != "spread"}


def change_host_totals(root, value):
    """Set the warm host totals of iterations 1 to 3 of masked reduce at 1024, which moves its median."""
    path = root / "docs" / "evidence" / "cuda-gen4.csv"
    lines = path.read_bytes().decode("utf-8").splitlines(keepends=True)
    changed = 0
    for index, line in enumerate(lines):
        if any(line.startswith(f"masked_reduce,1024,uniform,cuda_baseline,{i},") for i in (1, 2, 3)):
            fields = line.split(",")
            fields[8] = value
            lines[index] = ",".join(fields)
            changed += 1
    assert changed == 3
    path.write_bytes("".join(lines).encode("utf-8"))
    return path


def test_changed_samples_fail(tmp_path):
    change_host_totals(copy_inputs(tmp_path), "9.9999")
    with pytest.raises(SystemExit, match="retained samples changed"):
        report.load(tmp_path)


def test_changed_samples_with_a_rewritten_receipt_change_the_page(tmp_path):
    root = copy_inputs(tmp_path)
    path = change_host_totals(root, "6.5")
    rewrite_receipt(root, csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    shutil.copyfile(ROOT / report.FIGURE_RECORD, root / report.FIGURE_RECORD)
    page, _ = report.outputs(root)
    assert "| masked reduce | 1024 | 6.92920 | 6.50000 |" in page
    assert page != (ROOT / report.PAGE).read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="points differ"):
        figure.check_outputs(root)


def test_a_page_whose_named_largest_miss_changed_is_not_written(tmp_path):
    # At 9.9999 ms the masked reduce miss is carried by the change since September, not by the fit,
    # so the sentence that names it would be false and the script refuses to write the page.
    root = copy_inputs(tmp_path)
    path = change_host_totals(root, "9.9999")
    rewrite_receipt(root, csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    shutil.copyfile(ROOT / report.FIGURE_RECORD, root / report.FIGURE_RECORD)
    with pytest.raises(SystemExit, match="largest miss"):
        report.outputs(root)


def test_changed_forecast_fails_even_with_a_rewritten_receipt(tmp_path):
    root = copy_inputs(tmp_path)
    path = root / "docs" / "evidence" / "cost-model-forecast.json"
    forecast = json.loads(path.read_text(encoding="utf-8"))
    forecast["predictions"][0]["upload_ms"]["scaled"] += 0.001
    path.write_text(json.dumps(forecast, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="the forecast changed after"):
        report.load(root)
    rewrite_receipt(root, forecast_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(SystemExit, match="disagree"):
        report.load(root)


def test_changed_protocol_fails(tmp_path):
    root = copy_inputs(tmp_path)
    path = root / "docs" / "cuda-gen4-protocol.json"
    path.write_bytes(path.read_bytes().replace(b'"iterations": 6', b'"iterations": 7'))
    with pytest.raises(SystemExit, match="protocol changed"):
        report.load(root)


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


def test_figure_check_fails_when_a_point_moves(tmp_path):
    root = copy_inputs(tmp_path)
    record = json.loads((ROOT / report.FIGURE_RECORD).read_text(encoding="utf-8"))
    record["points"][0]["measured_ms"] += 1e-6
    (root / report.FIGURE_RECORD).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="points differ"):
        figure.check_outputs(root)


@pytest.mark.parametrize("old, new", [
    ("The uploads fit the scaled forecast better", "The uploads fit the unscaled forecast better"),
    ("| 5.86340 |", "| 5.86341 |"),
    ("+119% miss, byte part", "+119% miss, fit"),
    ("| cudaFree | 94.97 |", "| cudaFree | 94.98 |"),
    ("Four steps hold 97.6% of the fixed cost.", "Four steps hold 97.7% of the fixed cost."),
    ("It does in 7 of the 18 conditions", "It does in 8 of the 18 conditions"),
])
def test_validator_fails_on_a_changed_page(tmp_path, old, new):
    for folder in ("docs", "tools"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    shutil.copyfile(ROOT / "README.md", tmp_path / "README.md")
    page = tmp_path / report.PAGE
    text = page.read_text(encoding="utf-8")
    assert text.count(old) >= 1
    page.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")
    result = subprocess.run([sys.executable, str(tmp_path / "tools" / "validate_evidence.py")],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode != 0
    assert "forecast page differs" in result.stderr


def test_changed_probe_steps_fail(tmp_path):
    root = copy_inputs(tmp_path)
    path = root / "docs" / "evidence" / "cuda-probe-steps.csv"
    lines = path.read_bytes().splitlines(keepends=True)
    fields = lines[1].rstrip().split(b",")
    fields[-1] = str(int(fields[-1]) + 1).encode()
    lines[1] = b",".join(fields) + lines[1][len(lines[1].rstrip()):]
    path.write_bytes(b"".join(lines))
    with pytest.raises(SystemExit, match="retained samples changed: cuda-probe-steps.csv"):
        report.load(root)


def with_fit(name, fixed_ms):
    numbers = dict(DATA["probe_numbers"])
    fits = dict(numbers["step_fits"])
    fits[name] = (fixed_ms, fits[name][1])
    numbers["step_fits"] = fits
    return numbers


def with_step_median(cell, name, value_ms):
    numbers = dict(DATA["probe_numbers"])
    medians = dict(numbers["step_medians"])
    medians[(cell, name)] = value_ms
    numbers["step_medians"] = medians
    return numbers


MASKED_1024 = ("masked_reduce", "uniform", "cuda_baseline", 1024)


@pytest.mark.parametrize("numbers, message", [
    # Two of the named steps change places.
    (lambda: with_fit("cudaEventRecord", DATA["probe_numbers"]["step_fits"]["cudaFree"][0] + 0.001), "four largest fixed costs"),
    # A fifth step enters the four the page names.
    (lambda: with_fit("kernel launch", 0.030), "four largest fixed costs"),
    # A step outside the four holds more than the share the page gives the rest.
    (lambda: with_fit("kernel launch", 0.015), "another step holds more"),
    # A host step no longer has a negative fixed cost, so the page would name the wrong steps.
    (lambda: with_fit("check input", 0.0001), "negative fixed cost"),
    # Check input in a histogram grows past what the page says it stays under.
    (lambda: with_step_median(("tile_histogram", "uniform", "cuda_shared", 1024), "check input", 0.002), "check input no longer"),
    # The copy to the host at masked reduce 1024 rises above its median at 256.
    (lambda: with_step_median(MASKED_1024, "cudaMemcpyAsync to host", 0.5), "copy to the host"),
])
def test_the_probe_section_refuses_numbers_its_sentences_do_not_fit(numbers, message):
    with pytest.raises(SystemExit, match=message):
        report.report_cuda_probe.section(DATA["probe"], numbers())


def test_the_page_answers_both_probe_questions_from_the_probe_report():
    page = (ROOT / report.PAGE).read_text(encoding="utf-8")
    numbers = DATA["probe_numbers"]
    probe = report.report_cuda_probe
    a_steps = sum(a for a, _ in numbers["step_fits"].values())
    assert f"add up to {a_steps:.6f} ms" in page
    assert f"a fixed cost of {numbers['call_fit'][0]:.6f} ms" in page
    cells = numbers["cells"]
    near = sum(abs(numbers["medians"][("probe", c)] / numbers["medians"][("call", c)] - 1) <= probe.CALL_RATIO for c in cells)
    wide = sum(abs(numbers["reference"][("call", c)] - 1) > probe.CALL_RATIO for c in cells)
    assert f"It does in {near} of the {len(cells)} conditions and sizes" in page
    assert f"is missed in {wide} of {len(cells)} by the call build" in page
    assert wide >= len(cells) - near
    assert "## What the fixed cost is made of" in page and page.index("## What the fixed cost") < page.index("## Limits")
    assert "is not measured here" not in page


@pytest.mark.parametrize("old, new", [("within 2.6% of", "within 2.7% of"), ("and 53 of its 108", "and 52 of its 108")])
def test_validator_fails_on_a_changed_readme_sentence(tmp_path, old, new):
    for folder in ("docs", "tools"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert text.count(old) == 1
    (tmp_path / "README.md").write_text(text.replace(old, new), encoding="utf-8", newline="")
    result = subprocess.run([sys.executable, str(tmp_path / "tools" / "validate_evidence.py")],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode != 0
    assert "README does not say what the generation 4 forecast page shows" in result.stderr


def test_the_page_does_not_depend_on_how_sum_rounds(monkeypatch):
    # sum() of floats compensates for rounding since Python 3.12. This puts such a sum in its place on
    # any version and fails when the difference reaches the page, the check table or a README sentence.
    def compensated(values):
        values = list(values)
        return math.fsum(values) if any(isinstance(v, float) for v in values) else sum(values)

    for module in (report, report.report_cuda_probe, report.cost_model):
        monkeypatch.setattr(module, "sum", compensated, raising=False)
    page, table = report.outputs()
    assert page == (ROOT / report.PAGE).read_text(encoding="utf-8")
    assert table == (ROOT / report.TABLE).read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    data = report.load()
    assert all(sentence in readme for sentence in report.readme_sentences(data, report.compare(data)))
