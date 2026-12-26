"""The compiler results page: its rounding, its answers on made up sessions and the retained page."""
from fractions import Fraction

import pytest

import test_report_host_check_compilers as made_up
import write_host_check_compilers_page as page


@pytest.mark.parametrize("value, places, text", [
    (Fraction(2715, 10000), 3, "0.272"), (Fraction(149205, 1000), 2, "149.21"), (Fraction(-1, 2000), 2, "0.00"),
    (1234567, 0, "1,234,567"), (Fraction(-12345, 10), 0, "-1,235"), (Fraction(5, 1000), 2, "0.01")])
def test_a_tie_is_rounded_away_from_zero(value, places, text):
    assert page.rounded(value, places) == text


def test_a_change_shows_its_sign_and_a_zero_has_none():
    assert [page.percent(Fraction(n, 1000), True) for n in (25, -25, 0)] == ["+2.5%", "-2.5%", "0.0%"]
    assert page.percent(Fraction(1, 100000), True) == "0.0%"


def test_the_answer_gives_the_share_that_does_not_appear_outside_msvc():
    numbers = made_up.analyse()
    text = page.answer_sentences(numbers, made_up.PROTOCOL)[1]
    share = numbers["results"][("check finite", "gcc")]["share"]
    assert 0 < share < 1
    assert f"That is {page.percent(share)} of the MSVC saving, and the other {page.percent(1 - share)} does not appear with GCC." in text


@pytest.mark.parametrize("change, expected", [
    ({"share": Fraction(3, 2)}, "150.0% of the MSVC saving and so more than all of it"),
    ({"share": Fraction(99972, 100000)}, "the same saving as with MSVC to a tenth of a percent"),
    ({"share": None, "faster": False}, "does not count as faster there")])
def test_an_answer_outside_the_usual_range_is_said_plainly(change, expected):
    numbers = made_up.analyse()
    numbers["results"][("range check", "gcc")].update(change)
    assert expected in page.answer_sentences(numbers, made_up.PROTOCOL)[0]


def test_a_part_that_does_not_hold_is_named():
    numbers = made_up.analyse()
    assert "Every part holds." in page.expectation_text(numbers)
    numbers["expectations"]["faster everywhere"][("range check", "clang")] = False
    numbers["expectations"]["MSVC repeats"][("check finite", "after", 256)] = False
    text = page.expectation_text(numbers)
    assert "- faster everywhere: the range check with Clang." in text
    assert "- MSVC repeats: check finite after the change at 256 by 256." in text


def test_the_second_input_is_said_as_the_medians_give_it():
    numbers = made_up.analyse()
    for (check, compiler, build, condition, side, step), entry in numbers["summary"].items():
        if condition == "fallback" and step == "range":
            entry["median"] = Fraction(1 if (build == "after") == (compiler == "clang") else 2)
    text = page.second_sentence(numbers, made_up.PROTOCOL)
    assert "the new range check is slower with GCC and MSVC and faster with Clang" in text


def test_the_readme_gives_the_shares_of_the_retained_session():
    data = page.report.load()
    numbers = page.report.analyse(data["rows"], data["protocol"], page.report.published_medians())
    results = numbers["results"]
    share = {key: page.percent(result["share"]) for key, result in results.items()}
    readme = (page.ROOT / "README.md").read_text(encoding="utf-8")
    assert share[("range check", "clang")] == "100.0%"
    assert f"saved {share[('range check', 'gcc')]} as much time with GCC as with MSVC, and the same with Clang." in readme
    assert (f"saved {share[('check finite', 'gcc')]} as much with GCC and "
            f"{share[('check finite', 'clang')]} as much with Clang.") in readme

    def moves(check, compiler, condition, step):
        medians = [[numbers["summary"][(check, compiler, build, condition, side, step)]["median"] for side in numbers["sides"]]
                   for build in ("before", "after")]
        ratios = [after / before - 1 for before, after in zip(*medians)]
        return (f"{page.rounded(100 * min(ratios), 0)} to {page.rounded(100 * max(ratios), 0)}%",
                max(after - before for before, after in zip(*medians)))
    gcc, clang = (moves("check finite", compiler, "rejected", "finite") for compiler in ("gcc", "clang"))
    assert (f"took {gcc[0]} longer to reject with GCC and {clang[0]} longer with Clang, "
            f"at most {page.us(max(gcc[1], clang[1]))} us.") in readme
    assert f"the new range check was {moves('range check', 'gcc', 'fallback', 'range')[0]} slower with GCC." in readme


def test_the_retained_page_is_what_its_session_gives():
    assert (page.ROOT / page.PAGE).read_text(encoding="utf-8") == page.output()
