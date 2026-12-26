"""tools/report_host_check_compilers.py on sessions these tests make up. No number here is a measurement."""
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = load("report_host_check_compilers", ROOT / "tools" / "report_host_check_compilers.py")
runner = report.runner
PROTOCOL = runner.protocol_document()
PUBLISHED = report.published_medians()
SIDES = (32, 256, 1024)
OTHERS = ("gcc", "clang")


def times(check, compiler, build, side, step):
    """MSVC repeats the published medians. The others halve the old check finite, GCC takes a tenth off the old
    range check, and the rest is kept."""
    if step != PROTOCOL["checks"][check]["step"]:
        return 1000
    value = PUBLISHED[(check, build, side)]
    if build == "before" and check == "check finite" and compiler != "msvc":
        return int(value / 2)
    return int(value * 9 / 10 if (build, check, compiler) == ("before", "range check", "gcc") else value)


def session_rows(at=times):
    """A whole session whose samples of one set all take the same time, except a slow iteration 0."""
    rows = []
    for index, (check, compiler, build) in enumerate(runner.session_order(PROTOCOL)):
        for side in SIDES:
            for condition in ("plain", "fallback" if check == "range check" else "rejected"):
                for iteration in range(21):
                    values = {step: str(at(check, compiler, build, side, step) if iteration else 10 ** 9) for step in runner.STEPS}
                    if condition == "rejected":
                        values["range"] = ""
                    rows.append({"block": str(index), "check": check, "compiler": compiler, "build": build, "condition": condition,
                                 "side": str(side), "iteration": str(iteration), "finite_ns": values["finite"], "range_ns": values["range"]})
    return rows


def analyse(at=times):
    return report.analyse(session_rows(at), PROTOCOL, PUBLISHED)


def test_the_published_medians_are_the_ones_on_the_pages():
    assert float(PUBLISHED[("range check", "before", 1024)]) == 3465750 and float(PUBLISHED[("range check", "after", 1024)]) == 459500
    assert float(PUBLISHED[("check finite", "before", 1024)]) == 1461150 and float(PUBLISHED[("check finite", "after", 256)]) == 8300
    assert len(PUBLISHED) == 12


def test_the_share_is_the_time_saved_over_what_msvc_saves():
    numbers = analyse()
    assert all(result["faster"] for result in numbers["results"].values())
    before, after = PUBLISHED[("check finite", "before", 1024)], PUBLISHED[("check finite", "after", 1024)]
    for compiler in OTHERS:
        assert numbers["results"][("check finite", compiler)]["share"] == (int(before / 2) - after) / (before - after)
    assert numbers["results"][("check finite", "msvc")]["share"] == numbers["results"][("range check", "clang")]["share"] == 1
    old, new = PUBLISHED[("range check", "before", 1024)], PUBLISHED[("range check", "after", 1024)]
    assert numbers["results"][("range check", "gcc")]["share"] == (int(old * 9 / 10) - new) / (old - new)
    assert all(all(parts.values()) for parts in numbers["expectations"].values())
    assert [len(parts) for parts in numbers["expectations"].values()] == [4, 2, 1, 8]


def test_no_share_without_a_faster_check_on_both_sides():
    def slow_at_32(name):
        return lambda check, compiler, build, side, step: 10 ** 7 if (
            compiler == name and build == "after" and side == 32 and step == "range" and check == "range check") else times(
                check, compiler, build, side, step)
    numbers = analyse(slow_at_32("gcc"))
    assert numbers["results"][("range check", "gcc")]["share"] is None and numbers["results"][("range check", "clang")]["share"] == 1
    assert numbers["expectations"]["faster everywhere"][("range check", "gcc")] is False
    numbers = analyse(slow_at_32("msvc"))
    assert all(numbers["results"][("range check", compiler)]["share"] is None for compiler in ("gcc", "clang", "msvc"))


def test_the_published_line_is_exact_and_a_value_on_it_is_within():
    key = ("range check", "before", 1024)
    line = PUBLISHED[key] * Fraction(5, 4)
    whole = int(line)

    def at(value):
        return lambda *place: value if place == ("range check", "msvc", "before", 1024, "range") else times(*place)
    assert analyse(at(whole))["expectations"]["MSVC repeats"][key] is True
    assert analyse(at(whole + 1))["expectations"]["MSVC repeats"][key] is False
    exact = {**PUBLISHED, key: Fraction(4000)}
    assert report.analyse(session_rows(at(5000)), PROTOCOL, exact)["expectations"]["MSVC repeats"][key] is True


def test_overlapping_quartiles_are_not_faster_and_a_zero_median_has_no_ratio():
    def spread(wide):
        rows = session_rows()
        for row in rows:
            if (row["check"], row["compiler"], row["build"], row["side"], row["condition"]) == ("range check", "gcc", "after", "1024", "plain"):
                # A lower median whose upper quartile reaches the lower quartile before, or stops one step short of it.
                old = times("range check", "gcc", "before", 1024, "range")
                row["range_ns"] = "1000" if int(row["iteration"]) <= 12 else str(old if wide else old - 1)
        return report.analyse(rows, PROTOCOL, PUBLISHED)["results"][("range check", "gcc")]
    assert spread(True)["faster"] is False and spread(True)["share"] is None and spread(True)["saved"] > 0
    assert spread(False)["faster"] is True
    assert spread(True)["saved"] == times("range check", "gcc", "before", 1024, "range") - 1000

    def zero(check, compiler, build, side, step):
        return 0 if (check, compiler, side) == ("check finite", "msvc", 32) and build == "after" else times(check, compiler, build, side, step)
    numbers = analyse(zero)
    assert numbers["results"][("check finite", "msvc")]["ratio"][32] is None and numbers["results"][("check finite", "msvc")]["faster"] is True
    assert "check finite msvc: faster" in report.answers(numbers)


def test_a_share_can_be_over_the_whole_msvc_saving():
    def more(check, compiler, build, side, step):
        value = times(check, "msvc", build, side, step)
        return 2 * value if (check, compiler, build, step) == ("range check", "clang", "before", "range") else value
    numbers = analyse(more)
    assert numbers["results"][("range check", "clang")]["share"] > 2 and numbers["results"][("range check", "gcc")]["share"] == 1


def test_the_control_is_the_move_of_the_unchanged_check_at_each_size_with_its_sign():
    def moved(check, compiler, build, side, step):
        if (check, compiler, build, step) == ("range check", "clang", "after", "finite"):
            return {32: 1050, 256: 900, 1024: 1000}[side]
        return 0 if (check, compiler, side, step) == ("range check", "gcc", 32, "finite") else times(check, compiler, build, side, step)
    numbers = analyse(moved)
    control = numbers["control"]
    assert control.pop(("range check", "clang")) == {32: Fraction(1, 20), 256: Fraction(-1, 10), 1024: 0}
    assert control.pop(("range check", "gcc")) == {32: None, 256: 0, 1024: 0}
    assert all(moves == {32: 0, 256: 0, 1024: 0} for moves in control.values()) and len(control) == 4
    assert "control +5.0% at 32, -10.0% at 256, +0.0% at 1024" in report.answers(analyse(moved))
    assert "control none at 32" in report.answers(analyse(moved))


def test_the_answers_name_what_did_not_hold():
    def equal(check, compiler, build, side, step):
        return times(check, "msvc", build, side, step)
    text = report.answers(analyse(equal))
    assert "smaller ratio for the range check with GCC: 0 of 1 hold" in text
    assert "smaller ratio for check finite: 0 of 2 hold" in text and "does not hold: check finite clang" in text
    assert "check finite gcc: faster" in text and "share of MSVC 100.0%" in text


def test_a_missing_warm_sample_is_refused():
    rows = session_rows()
    with pytest.raises(SystemExit, match="80 warm samples"):
        report.analyse(rows[:-1], PROTOCOL, PUBLISHED)


@pytest.fixture
def kept(tmp_path):
    """A copy of what the report reads, with a made up session and the receipt that vouches for it."""
    for path in ("docs/evidence", "tools"):
        (tmp_path / path).mkdir(parents=True)
    names = [*runner.WATCHED_BLOBS.values()]
    for name in ("range-check", "finite-check"):
        names += [f"docs/{name}-protocol.json", f"docs/evidence/{name}-forecast.json", f"docs/evidence/{name}-execution.json",
                  f"docs/evidence/{name}.csv"]
    for name in names:
        shutil.copyfile(ROOT / name, tmp_path / name)
    body = [",".join(runner.EVIDENCE_COLUMNS)] + [",".join(row[key] for key in runner.EVIDENCE_COLUMNS) for row in session_rows()]
    data = ("\n".join(body) + "\n").encode()
    (tmp_path / report.SAMPLES).write_bytes(data)
    receipt = {
        "evidence_name": report.NAME, "status": "passed", "desktop_load_confirmed": True, "tests_passed": True,
        "protocol_sha256": runner.common.sha256(runner.common.lf_bytes(ROOT / runner.PROTOCOL)),
        **{key: runner.git_blob(runner.common.lf_bytes(ROOT / path)) for key, path in runner.WATCHED_BLOBS.items()},
        "compilers": {name: {"id": named["id"]} for name, named in PROTOCOL["compilers"].items()},
        "programs": [{"check": c, "compiler": k, "build": b, "commit": PROTOCOL["checks"][c]["builds"][b]["commit"]}
                     for c, k, b in PROTOCOL["round"]],
        "blocks": [{"block": i, "check": c, "compiler": k, "build": b, "exit_code": 0,
                    **({"timed": runner.run_finite_check.TIMED[b]} if c == "check finite" else {})}
                   for i, (c, k, b) in enumerate(runner.session_order(PROTOCOL))],
        "csv_sha256": runner.common.sha256(data)}
    (tmp_path / report.RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")
    return tmp_path


def rewrite(root, change):
    path = root / report.RECEIPT
    receipt = json.loads(path.read_text(encoding="utf-8"))
    change(receipt)
    path.write_text(json.dumps(receipt), encoding="utf-8")


def test_the_copy_loads_with_either_line_ending(kept):
    assert len(report.load(kept)["rows"]) == 48 * 126
    for path in (report.SAMPLES, *runner.WATCHED_BLOBS.values()):
        (kept / path).write_bytes((kept / path).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert len(report.load(kept)["rows"]) == 48 * 126


def test_changed_samples_are_refused_even_when_the_receipt_is_changed_with_them(kept):
    path = kept / report.SAMPLES
    data = path.read_bytes().replace(b"\n0,range check,gcc,before,plain,32,1,", b"\n0,range check,gcc,before,plain,32,2,", 1)
    path.write_bytes(data)
    with pytest.raises(SystemExit, match="retained samples changed"):
        report.load(kept)
    rewrite(kept, lambda receipt: receipt.update(csv_sha256=runner.common.sha256(data)))
    with pytest.raises(SystemExit, match="do not follow the protocol's plan"):
        report.load(kept)


@pytest.mark.parametrize("path", list(runner.WATCHED_BLOBS.values()))
def test_a_changed_protocol_runner_or_rule_is_refused(kept, path):
    (kept / path).write_bytes((kept / path).read_bytes() + b"\n")
    with pytest.raises(SystemExit, match="changed after"):
        report.load(kept)


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(status="failed"), "did not pass"),
    (lambda r: r.update(interrupted="KeyboardInterrupt"), "did not pass"),
    (lambda r: r.update(tests_passed=False), "did not pass"),
    (lambda r: r["compilers"]["gcc"].update(id="GNU 14.0.0"), "another compiler"),
    (lambda r: r["programs"][0].update(commit="0" * 40), "twelve programs"),
    (lambda r: r["blocks"].pop(), "a block"),
    (lambda r: r["blocks"][5].update(exit_code=1), "a block"),
    (lambda r: r["blocks"][5].update(problem="x"), "a block"),
    (lambda r: next(b for b in r["blocks"] if b["check"] == "check finite" and b["build"] == "after").update(timed="loop"), "does not name the check"),
    (lambda r: next(b for b in r["blocks"] if b["check"] == "check finite").pop("timed"), "does not name the check"),
])
def test_a_receipt_that_does_not_vouch_for_a_whole_session_is_refused(kept, change, message):
    rewrite(kept, change)
    with pytest.raises(SystemExit, match=message):
        report.load(kept)
