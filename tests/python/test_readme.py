"""The README's results table repeats the published medians, and no paragraph is long."""
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def results_table():
    section = README[README.index("\n## Results\n"):README.index("\n## Build and inspect\n")]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in section.splitlines() if line.startswith("|")]
    return rows[0], rows[2:]


def page_medians(path):
    """The rows of a page's tables, by their first cells."""
    lines = (ROOT / "docs" / path).read_text(encoding="utf-8").splitlines()
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines if line.startswith("|")]


def test_every_row_names_its_date_and_revision():
    header, rows = results_table()
    assert header == ["Workload", "CPU, ms", "CUDA, ms", "Measured (UTC)", "Revision"] and 1 <= len(rows) <= 8
    assert all(re.fullmatch(r"[A-Z][a-z]+ \d{1,2}, \d{4}", row[3]) and re.fullmatch(r"`[0-9a-f]{7}`", row[4]) for row in rows)


def test_the_table_repeats_the_published_medians():
    _, rows = results_table()
    shown = {row[0]: row[1:3] for row in rows}
    calls = {}
    for row in page_medians("complete-call-results.md"):
        # The first two tables of that page have the medians before and after in the fourth and sixth cells.
        if row[2:3] == ["1024"] and len(row) in (9, 10) and re.fullmatch(r"[\d,.]+", row[5]):
            calls.setdefault((row[0], row[1]), [float(row[i].replace(",", "")) / 1000 for i in (3, 5)])
    names = {"Masked reduction": ("masked reduction", "CUDA"), "Stencil": ("stencil", "CUDA"),
             "Histogram of uniform bytes, global bins": ("histogram, uniform", "CUDA, global bins")}
    for label, (workload, cuda) in names.items():
        assert shown.pop(label) == [f"{calls[(workload, path)][1]:.3f}" for path in ("CPU", cuda)], label
    for label, workload in (("Masked reduction, before faster host checks", "masked reduction"),
                            ("Stencil, before a faster host check", "stencil")):
        assert shown.pop(label) == [f"{calls[(workload, path)][0]:.3f}" for path in ("CPU", "CUDA")], label
    reuse = page_medians("reuse-results.md")
    header, row = reuse[0], next(row for row in reuse if row[:2] == ["1024 × 1024", "uniform"])
    assert shown.pop("Histogram of uniform bytes, shared bins, reused CUDA context") == [
        f"{float(row[header.index(name)]):.3f}" for name in ("CPU, two threads", "Reused shared")]
    assert shown == {}
    assert f"the same call without the context took {float(row[header.index('Simple shared')]):.3f} ms" in README


def test_the_revisions_are_the_ones_the_receipts_name():
    _, rows = results_table()
    receipt = load("report_complete_call").load()["receipt"]
    builds = {name: f"`{receipt['builds'][name]['commit'][:7]}`" for name in ("before", "after")}
    for row in rows[:5]:
        assert row[4] == builds["before" if ", before " in row[0] else "after"] and row[3] == "December 26, 2026"
    assert receipt["started_utc"].startswith("2026-12-26")
    reuse = json.loads((ROOT / "docs" / "evidence" / "reuse-execution.json").read_text(encoding="utf-8"))
    assert rows[5][3] == "September 29, 2026" and reuse["started_utc"].startswith("2026-09-29")
    assert rows[5][4] == f"`{reuse['source'][:7]}`"


def test_the_december_rows_state_the_load_the_receipt_holds():
    loads = load("report_complete_call").load()["receipt"]["loads"]
    processor, card = ([entry[key] for entry in loads if entry[key] is not None] for key in ("load_percent", "gpu_percent"))
    section = README[README.index("\n## Results\n"):README.index("\n## Build and inspect\n")]
    assert (f"the processor load read {min(processor)} to {max(processor)} percent and the graphics card "
            f"{min(card)} to {max(card)} percent") in section


def test_no_paragraph_is_longer_than_120_words():
    text = re.sub(r"```.*?```", "", README, flags=re.S)
    paragraphs = [block for block in re.split(r"\n\s*\n", text) if not block.lstrip().startswith("|")]
    assert len(paragraphs) > 20 and max(len(block.split()) for block in paragraphs) <= 120
