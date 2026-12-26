"""Write docs/host-check-compilers-results.md from the retained compiler session.

Every rule that decides an answer is in tools/report_host_check_compilers.py, which was committed with
docs/host-check-compilers-protocol.json before the first sample. This script makes the page from its
answers and decides nothing.

Run with --write to write the page and with --check to compare it with the session. With no argument
the script prints the answers. Nothing here runs a workload.
"""
import argparse
import datetime
from fractions import Fraction
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import report_host_check_compilers as report  # noqa: E402

runner, require = report.runner, report.require
PAGE = "docs/host-check-compilers-results.md"
NAMES = {"gcc": "GCC", "clang": "Clang", "msvc": "MSVC"}
SECOND = {"range check": "fallback", "check finite": "rejected"}
LARGE = 1024


def rounded(value, places):
    """An exact fraction as decimal text, a tie away from zero, so no cell depends on how a float is stored."""
    scaled = abs(Fraction(value)) * 10 ** places
    whole = (2 * scaled.numerator + scaled.denominator) // (2 * scaled.denominator)
    digits = f"{whole:0{places + 1}d}"
    text = f"{int(digits[:-places] if places else digits):,}" + (f".{digits[-places:]}" if places else "")
    return f"-{text}" if value < 0 and whole else text


def us(nanoseconds, places=2):
    return rounded(Fraction(nanoseconds) / 1000, places)


def half(entry):
    """The middle half of one set. Three places show the single nanoseconds the clock in WSL gives."""
    return f"{us(entry['lower'], 3)} to {us(entry['upper'], 3)}"


def percent(value, sign=False):
    text = rounded(Fraction(value) * 100, 1)
    return f"{'+' if sign and value > 0 and text != '0.0' else ''}{text}%"


def ratio(before, after):
    return rounded(before / after, 2) if after else "none"


def listed(items):
    items = list(items)
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def span(values):
    low, high = min(values), max(values)
    return f"{low:g}" if low == high else f"{low:g} to {high:g}"


def answer_sentences(numbers, protocol):
    """One paragraph for each check: what each compiler saves, and what does not appear outside MSVC."""
    paragraphs = []
    for check, entry in protocol["checks"].items():
        step = entry["step"]

        def median(compiler, build):
            return numbers["summary"][(check, compiler, build, "plain", LARGE, step)]["median"]
        name = "The range check" if check == "range check" else "The check for NaN and infinity"
        base = numbers["results"][(check, "msvc")]
        text = (f"{name} at 1024 by 1024 went from {us(median('msvc', 'before'))} to {us(median('msvc', 'after'))} us with MSVC, "
                f"{us(base['saved'])} us less." if base["faster"] else f"{name} did not count as faster with MSVC, so it has no answer.")
        for compiler in ("gcc", "clang"):
            result = numbers["results"][(check, compiler)]
            move = f"from {us(median(compiler, 'before'))} to {us(median(compiler, 'after'))} us with {NAMES[compiler]}"
            if not result["faster"]:
                text += f" It went {move} and does not count as faster there."
            elif result["share"] is None:
                text += f" It went {move}."
            elif result["share"] > 1:
                text += f" It went {move}, {us(result['saved'])} us less, which is {percent(result['share'])} of the MSVC saving and so more than all of it."
            elif percent(result["share"]) == "100.0%":
                text += f" It went {move}, {us(result['saved'])} us less, the same saving as with MSVC to a tenth of a percent."
            else:
                text += (f" It went {move}, {us(result['saved'])} us less. That is {percent(result['share'])} of the MSVC saving, "
                         f"and the other {percent(1 - result['share'])} does not appear with {NAMES[compiler]}.")
        paragraphs.append(text)
    return paragraphs


def answer_table(numbers, protocol):
    lines = ["| Check | Compiler | Before, us | After, us | Before over after | Saved, us | Share of the MSVC saving | Other check | Verdict |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for check, entry in protocol["checks"].items():
        for compiler in protocol["compilers"]:
            result = numbers["results"][(check, compiler)]
            before, after = (numbers["summary"][(check, compiler, build, "plain", LARGE, entry["step"])]["median"] for build in ("before", "after"))
            share = "none" if result["share"] is None else percent(result["share"])
            move = numbers["control"][(check, compiler)][LARGE]
            lines.append(f"| {check} | {NAMES[compiler]} | {us(before)} | {us(after)} | {ratio(before, after)} | {us(result['saved'])} | "
                         f"{share} | {'none' if move is None else percent(move, True)} | {'faster' if result['faster'] else 'not faster'} |")
    return "\n".join(lines)


def size_table(numbers, protocol, second=False):
    lines = ["| Check | Compiler | Size | Before, us | Middle half | After, us | Middle half | Before over after |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for check, entry in protocol["checks"].items():
        condition = SECOND[check] if second else "plain"
        for compiler in protocol["compilers"]:
            for side in numbers["sides"]:
                before, after = (numbers["summary"][(check, compiler, build, condition, side, entry["step"])] for build in ("before", "after"))
                lines.append(f"| {check} | {NAMES[compiler]} | {side} | {us(before['median'], 3)} | {half(before)} | {us(after['median'], 3)} | "
                             f"{half(after)} | {ratio(before['median'], after['median'])} |")
    return "\n".join(lines)


def second_sentence(numbers, protocol):
    """Which compilers have a higher or a lower median after the change on the second input, at all three sizes."""
    sentences = []
    for check, entry in protocol["checks"].items():
        found = {"slower": [], "faster": [], "mixed": []}
        for compiler in protocol["compilers"]:
            before, after = ([numbers["summary"][(check, compiler, build, SECOND[check], side, entry["step"])]["median"]
                              for side in numbers["sides"]] for build in ("before", "after"))
            found["slower" if all(a > b for b, a in zip(before, after)) else
                  "faster" if all(a < b for b, a in zip(before, after)) else "mixed"].append(NAMES[compiler])
        parts = [f"{word} with {listed(names)}" for word, names in found.items() if names]
        sentences.append(f"the new {check} is {' and '.join(parts)}")
    return f"By the medians at all three sizes, {', and '.join(sentences)}."


def control_table(numbers, protocol):
    lines = ["| Benchmark | Other check | Compiler | 32 | 256 | 1024 |", "| --- | --- | --- | ---: | ---: | ---: |"]
    others = {"range check": "check finite", "check finite": "range check"}
    for (check, compiler), moves in numbers["control"].items():
        cells = " | ".join("none" if moves[side] is None else percent(moves[side], True) for side in numbers["sides"])
        lines.append(f"| {check} | {others[check]} | {NAMES[compiler]} | {cells} |")
    return "\n".join(lines)


def expectation_text(numbers):
    parts = [(name, key, held) for name, found in numbers["expectations"].items() for key, held in found.items()]
    failed = [(name, key) for name, key, held in parts if not held]
    text = f"The protocol states four expectations with {len(parts)} parts. "
    if not failed:
        return text + "Every part holds."
    text += f"{len(parts) - len(failed)} of them hold. The {'one that does not is' if len(failed) == 1 else 'ones that do not are'} in this list."
    lines = []
    called = {"range check": "the range check", "check finite": "check finite"}
    for name, key in failed:
        if name == "MSVC repeats":
            check, build, side = key
            lines.append(f"- {name}: {called[check]} {build} the change at {side} by {side}.")
        else:
            lines.append(f"- {name}: {called[key[0]]} with {NAMES[key[1]]}.")
    return text + "\n\n" + "\n".join(lines) + "\n\nThe session does not explain them."


def repeat_table(numbers, protocol):
    lines = ["| Check | Build | Size | Published, us | This session, us | Difference | Within 25% |", "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for (check, build, side), held in sorted(numbers["expectations"]["MSVC repeats"].items(), key=lambda item: (
            list(protocol["checks"]).index(item[0][0]), item[0][2], item[0][1] == "after")):
        published = numbers["published"][(check, build, side)]
        found = numbers["summary"][(check, "msvc", build, "plain", side, protocol["checks"][check]["step"])]["median"]
        lines.append(f"| {check} | {build} | {side} | {us(published)} | {us(found)} | {percent(found / published - 1, True)} | {'yes' if held else 'no'} |")
    return "\n".join(lines)


def page(data, numbers):
    receipt, protocol = data["receipt"], data["protocol"]
    started, finished = (datetime.datetime.fromisoformat(receipt[key]) for key in ("started_utc", "finished_utc"))
    day = f"{started:%B} {started.day}, {started.year}"
    loads = [entry["load_percent"] for entry in receipt["loads"] if entry["load_percent"] is not None]
    kernel = [entry["wsl_load_average"] for entry in receipt["loads"] if entry["wsl_load_average"] is not None]
    unread = 2 * len(receipt["loads"]) - len(loads) - len(kernel)
    require(loads and kernel, "the session kept no load reading")
    quiet = [entry["load_percent"] for entry in receipt["quiet_readings"]][-protocol["limits"]["quiet_readings"]:]
    steps = {name: sorted({block["clock_step_ns"] for block in receipt["blocks"] if block["compiler"] in group})
             for name, group in (("wsl", ("gcc", "clang")), ("msvc", ("msvc",)))}
    commits = {(check, build): named["commit"] for check, entry in protocol["checks"].items() for build, named in entry["builds"].items()}
    flags = {name: receipt["compilers"][name]["build_settings"]["CMAKE_CXX_FLAGS_RELEASE"] for name in NAMES}
    require(flags["gcc"] == flags["clang"], "GCC and Clang were built with different flags")
    rows = len(data["rows"])
    answers = "\n\n".join(answer_sentences(numbers, protocol))
    return f"""# The two host checks with GCC, Clang and MSVC

{answers}

The two checks were made faster in December 2026 and timed with MSVC alone. One session on {day} (UTC) built the same source with GCC, with Clang and again with MSVC, and timed all twelve programs in one run. Its [protocol](host-check-compilers-protocol.json) was committed before the first sample. The GCC and Clang programs ran on Linux in a virtual machine on the same computer, so a difference from MSVC can come from the compiler, from the C library or from the system.

## What was timed

The range check rejects an input whose selected absolute sum could leave the binary64 range. The check for NaN and infinity, named check finite in the tables, rejects an input that holds either. The [range check page](range-check-results.md) and the [finite check page](finite-check-results.md) describe both changes and give the MSVC times published first. The old form of each check calls `std::isfinite`. In check finite MSVC compiles that to a call of the C runtime function `_dclass`, as its assembly shows. Its assembly of the range check was not read, and the same call there is an inference. GCC and Clang test the value with instructions inside the loop.

Each check has a program from before its change and one from after it. The range check programs come from commits `{commits[('range check', 'before')]}` and `{commits[('range check', 'after')]}`, and the check finite programs from `{commits[('check finite', 'before')]}` and `{commits[('check finite', 'after')]}`. These are the commits of the two published measurements.

The compilers were {receipt['compilers']['gcc']['id'].replace('GNU', 'GCC')} from Ubuntu 24.04, the `clang++` of the DPC++ 7.2.0 release, which reports {receipt['compilers']['clang']['id']} as its base and compiled these programs as ordinary C++, and {receipt['compilers']['msvc']['id']}. CMake built every program in Release with the project's own flags, `{flags['gcc']}` for GCC and Clang and `{flags['msvc']}` for MSVC. The tests of both checks passed in the build of every compiler right before the session.

## How the session ran

The session ran from {started:%H:%M:%S} to {finished:%H:%M:%S} UTC, after processor readings of {listed(str(value) for value in quiet)} percent in a row. {len(receipt['blocks'])} blocks ran, four of each program. Two of the four rounds ran backward, so a steady drift falls on all programs alike. Each block is one process that times both checks 21 times for each of two inputs at each size. Iteration 0 is kept and left out of every result, which leaves 80 warm samples in each set.

The processor was an {receipt['processor']}, on a working desktop with no game open. Before the first block and after each one, its load read {span(loads)} percent, and the load average inside WSL read {span(kernel)}.{f' {unread} of the readings failed and are kept as errors.' if unread else ''} The clock moved in steps of {span(steps['msvc'])} ns on Windows and {span(steps['wsl'])} ns in WSL. The [samples](evidence/host-check-compilers.csv) are the {rows:,} rows the programs wrote, and the [receipt](evidence/host-check-compilers-execution.json) records the SHA-256 of all twelve programs.

## How much of the MSVC saving appears with GCC and Clang

The table gives medians at 1024 by 1024 on the plain input, which is the one the CUDA benchmark gives masked reduction. A check counts as faster when its median is lower at all three sizes and, at 1024 by 1024, its upper quartile after the change is below the lower quartile before it. The share is the time a compiler saves over the time MSVC saves in this session. The column Other check gives the change in the median of the check that the benchmark times beside the one that changed. Its source is the same in both programs, but a compiler may compile it differently in each.

{answer_table(numbers, protocol)}

## Every size

Every value is a median in microseconds with the middle half of its samples. A size of 32 means 32 by 32 values. The ratios on this page come from the medians before rounding.

{size_table(numbers, protocol)}

The second input decides nothing. For the range check it has one value over the bound at the end, so the new check runs its first pass and then the old loop. For check finite it has NaN at index 0, and the time includes the throw and the catch. {second_sentence(numbers, protocol)}

{size_table(numbers, protocol, second=True)}

The next table gives the change in the median of the other check at each size, on the plain input.

{control_table(numbers, protocol)}

A move there does not come from a change in the source of that check, so it shows how far two programs of one compiler can differ for the same source in this session.

## The expectations

{expectation_text(numbers)}

No median was predicted for GCC or Clang, because no published session had timed these checks with either. For MSVC the published medians were expected to repeat within 25 percent at the two larger sizes.

{repeat_table(numbers, protocol)}

## Limits

This is one session on one processor with one version of each compiler. The Clang is the one of the DPC++ release and not a build of the LLVM project. The page cannot separate the compiler from the C library or from the virtual machine. With MSVC the medians at 32 by 32 are a few steps of the clock, so the ratios there say little. The session times the checks alone. The [complete call page](complete-call-results.md) gives what they did to a whole call, with MSVC. A separate CPU test suite ran on the computer for about 10 seconds while the twelve programs were being built. Its noted start and length put its end before the first block, and the runner waited for three quiet readings after the builds. There are no hardware counters, so the page names no cause for any time.

## Reproduce

`python tools/write_host_check_compilers_page.py --check` checks the samples against the receipt and the protocol, recomputes this page and fails if it differs. `--write` writes it again, and with no argument the script prints the answers. `python tools/validate_evidence.py` runs the same check. None of them runs a workload.
"""


def output(root=ROOT):
    data = report.load(root)
    return page(data, report.analyse(data["rows"], data["protocol"], report.published_medians(root)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if not (args.write or args.check):
        return report.main()
    expected, path = output(), ROOT / PAGE
    if args.write:
        path.write_text(expected, encoding="utf-8", newline="\n")
    else:
        require(path.exists() and path.read_text(encoding="utf-8") == expected, f"stale generated output: {PAGE}")
    print("48 compiler blocks: the session, the rules and the page passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
