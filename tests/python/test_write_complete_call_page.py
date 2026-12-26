"""The tables and the refusals of tools/write_complete_call_page.py on made up sessions. No number here is a measurement."""
import copy
from fractions import Fraction
import importlib.util
from pathlib import Path
import subprocess

import pytest

import test_report_complete_call as made

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("write_complete_call_page", ROOT / "tools" / "write_complete_call_page.py")
page = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(page)
PROTOCOL = made.PROTOCOL
READING = {"load_percent": 7, "gpu_percent": 12}


def rows(table):
    """The cells of a table's rows without its two header lines."""
    lines = table.splitlines()
    assert len({line.count("|") for line in lines}) == 1
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


def receipt():
    return {"started_utc": "2026-12-26T08:00:00+00:00", "finished_utc": "2026-12-26T08:03:00+00:00",
            "protocol_committed_utc": "2026-12-25T20:00:00-06:00", "forecast_committed_utc": "2026-12-25T20:00:00-06:00",
            "protocol_commit": "a" * 40, "forecast_commit": "a" * 40, "builds": {b: {"contract_tests_passed": 4} for b in ("before", "after")},
            "blocks": [{"block": i, "check": {"clock_step_ns": 100.0}} for i in range(len(PROTOCOL["blocks"]))],
            "loads": [{"before_block": 0, **READING}] + [{"after_block": i, **READING} for i in range(len(PROTOCOL["blocks"]))],
            "quiet_readings": [{"attempt": i, **READING} for i in range(3)]}


def facts(changed):
    link = [{**dict.fromkeys(page.report.report_pinned.LINK_KEYS, "4"), "block": ""}]
    return page.session_facts({"receipt": changed, "protocol": PROTOCOL, "link": link})


def test_every_condition_is_in_one_row_of_the_calls_and_of_the_predictions():
    numbers = made.analyse()
    checked, control = rows(page.calls_table(numbers, True)), rows(page.calls_table(numbers, False))
    assert len(checked) == 12 and len(control) == 18 and len({tuple(r[:3]) for r in checked + control}) == 30
    assert {tuple(r[:3]) for r in rows(page.predictions_table(numbers))} == {tuple(r[:3]) for r in checked + control}
    assert ["masked reduction", "CUDA", "1024", "5,889.05", "5,889.050 to 5,889.050", "2,230.60", "2,230.600 to 2,230.600", "-62.1%", "0.0%",
            "faster"] in checked
    assert {row[-1] for row in control} == {"not apart"}


def test_a_call_the_control_moved_as_much_as_reads_cannot_tell():
    same = made.analyse(made.call_rows(lambda build, condition, ns: made.forecast_ns("before", condition)))
    assert {row[-1] for row in rows(page.calls_table(same, True))} == {"cannot tell"}


def test_a_share_the_session_cannot_give_reads_so_and_keeps_the_check_time():
    def change(build, condition, ns):
        return made.basis_ns(made.MASKED, "published check input") if (build, condition) == ("before", made.MASKED) else ns
    table = rows(page.shares_table(made.analyse(made.call_rows(change))))
    assert len(table) == 12
    assert ["masked reduction", "CUDA", "1024", "4,239.00", "cannot be given", "580.55", "26.0%"] in table
    assert sum("cannot be given" in row for row in table) == 1


def test_the_order_table_sets_the_forecast_beside_what_the_session_found():
    def change(build, condition, ns):
        return ns // 4 if (build, condition) == ("after", made.MASKED) else ns
    table = rows(page.orders_table(made.analyse(made.call_rows(change))))
    assert len(table) == 18
    assert ["masked reduction", "CUDA", "1024", "CPU", "CUDA", "changed", "CPU, right", "CPU, wrong"] in table


def test_a_miss_carries_its_reason_in_the_page_and_in_the_check_table():
    numbers = made.analyse(made.call_rows(lambda build, condition, ns: made.forecast_ns("before", condition)))
    row = next(r for r in rows(page.predictions_table(numbers)) if r[:3] == ["masked reduction", "CPU", "1024"])
    assert row[5] == "+0.0%" and row[8] == "+251.5%, not explained"
    lines = page.check_table(numbers).splitlines()
    assert lines[0].split(",") == page.TABLE_HEADER and len(lines) == 61
    entry = next(line for line in lines if line.startswith("after,masked_reduce,1024,uniform,cpu_optimized_2,"))
    assert entry.split(",")[6:11] == ["1.454600000", "5.113050000", "+2.5151", "yes", "not explained"]
    assert sum(",yes," in line for line in lines) == sum(e["miss"] for e in numbers["entries"])


def test_the_blob_id_is_the_one_git_gives():
    path = "tools/report_complete_call.py"
    listed = subprocess.run(["git", "-C", str(ROOT), "hash-object", path], capture_output=True, text=True, check=True).stdout.strip()
    assert page.git_blob(page.report.common.lf_bytes(ROOT / path)) == listed


def test_a_rule_that_changed_since_the_session_is_named():
    held = {key: page.git_blob(page.report.common.lf_bytes(ROOT / path)) for key, path in page.runner.HELD.items()}
    assert page.rules_problem({"held": held}) is None
    assert page.rules_problem({"held": {**held, "runner_blob": "0" * 40}}).startswith("tools/run_complete_call.py is no longer the file")
    # A list with a file taken out would leave that file unchecked, so the list is not read from a file on it.
    assert page.HELD == page.runner.HELD
    assert "five files" in page.rules_problem({"held": {key: value for key, value in held.items() if key != "analysis_blob"}})


def test_the_session_facts_come_from_the_receipt():
    found = facts(receipt())
    assert found["processor"] == [7] * 33 and found["gpu"] == [12] * 33 and found["clock_step"] == Fraction(100)


@pytest.mark.parametrize("change, message", [
    (lambda r: r["loads"].pop(), "a load reading is missing"), (lambda r: r["loads"][4].update(gpu_percent=None), "a load reading is missing"),
    (lambda r: r["quiet_readings"].pop(), "did not wait"), (lambda r: r["quiet_readings"][1].update(gpu_percent=30), "did not wait"),
    (lambda r: r.update(finished_utc="2026-12-27T00:01:00+00:00"), "crossed midnight"),
    (lambda r: r.update(forecast_committed_utc="2026-12-26T08:00:00+00:00"), "not older than the session"),
])
def test_a_receipt_the_page_could_not_describe_is_refused(change, message):
    changed = copy.deepcopy(receipt())
    change(changed)
    with pytest.raises(SystemExit, match=message):
        facts(changed)


@pytest.mark.parametrize("values, end, expected", [([5, 6, 5], " times", "5 to 6 times"), ([4, 4], " percent", "4 percent"), ([3], "", "3")])
def test_a_spread_of_one_value_is_that_value(values, end, expected):
    assert page.spread(values, end) == expected


def test_a_time_the_decimals_cannot_hold_is_refused_and_not_rounded():
    assert page.us(Fraction(145925, 10 ** 6), 3) == "145.925" and page.us(Fraction(5071150, 10 ** 6)) == "5,071.15"
    with pytest.raises(SystemExit, match="does not fit 2 decimals"):
        page.us(Fraction(145925, 10 ** 6))


def test_a_share_too_small_for_one_decimal_is_not_printed_as_zero():
    table = rows(page.shares_table(made.analyse()))
    assert ["stencil", "CUDA", "32", "1.60", "0.4%", "0.10", "under 0.1%"] in table and not any("0.0%" in row for row in table)


def test_the_september_times_are_the_ones_that_report_prints():
    text = (ROOT / "docs" / "results-2026-09-29.md").read_text(encoding="utf-8")
    assert f"| Stencil | {' | '.join(page.SEPTEMBER_STENCIL)} |" in text


# The retained session with one thing changed in memory. The page has to refuse it or say something else.
@pytest.fixture(scope="module")
def retained():
    return page.report.load(ROOT)


def written(data):
    numbers = page.report.analyse(data["protocol"], data["forecast"], data["calls"], data["checks"], page.report.clock_step_ms(data["receipt"]))
    return page.page(data, numbers)


def calls_at(data, build, workload, side, backend, change):
    for row in data["calls"]:
        if (row["build"], row["workload"], row["side"], row["backend"]) == (build, workload, str(side), backend):
            row["host_total_ms"] = change(row["host_total_ms"])


def one_step_less(data):
    for row in data["calls"]:
        if (row["build"], row["workload"], row["side"], row["distribution"], row["backend"]) == ("after", "tile_histogram", "32", "uniform", "cpu_optimized_2"):
            row["host_total_ms"] = "0.0006"


def test_the_retained_session_gives_the_retained_page(retained):
    assert written(copy.deepcopy(retained)) == (ROOT / page.PAGE).read_text(encoding="utf-8")


@pytest.mark.parametrize("change, message", [
    # The stencil on CUDA at 256 by 256 a little slower after the changes, with middle halves that still meet.
    (lambda d: calls_at(d, "after", "stencil3x3", 256, "cuda_baseline", lambda ms: repr(round(float(ms) * 1.215, 4))), "is no longer lower"),
    (one_step_less, "no longer two of one clock step"),
    (lambda d: [b["check"].update(clock_step_ns=300.0) for b in d["receipt"]["blocks"]], "no longer two of one clock step"),
    (lambda d: d["receipt"].update(forecast_commit="0" * 40), "no longer from one commit"),
    (lambda d: d["receipt"]["builds"]["after"].update(contract_tests_passed=0), "no passed contract tests"),
])
def test_a_sentence_the_data_no_longer_supports_is_refused(retained, change, message):
    data = copy.deepcopy(retained)
    change(data)
    with pytest.raises(SystemExit, match=message):
        written(data)


def test_a_reading_on_a_slower_link_is_not_counted_as_generation_4(retained):
    data, seen = copy.deepcopy(retained), set()
    for row in data["link"]:
        if row["block"]:
            row["gen_current"] = "1" if row["block"] in seen else row["gen_current"]
            seen.add(row["block"])
    assert "during the calls of every block, 1 times in each" in written(data)


@pytest.mark.parametrize("key, column, name", [("calls", "host_total_ms", "call"), ("checks", "finite_ns", "check")])
@pytest.mark.parametrize("block", [0, 31, 30])
def test_a_row_the_program_did_not_print_is_found(retained, key, column, name, block):
    assert page.output_problem(retained) is None
    data = copy.deepcopy(retained)
    row = next(r for r in data[key] if r["block"] == str(block))
    row[column] = row[column].rstrip("0") + "7"
    assert page.output_problem(data) == f"the {name} rows of block {block} are not what its program printed"
