"""Set each forecast of the generation 4 CUDA run beside the median the run measured.

The forecast is docs/evidence/cost-model-forecast.json, which tools/cost_model.py --forecast
wrote and committed before the run. The measurement is docs/evidence/cuda-gen4.csv with its
receipt. The September samples come through tools/cost_model.py, which checks them against
their own receipt. Nothing here runs a workload.

`--write` regenerates docs/cuda-gen4-results.md and docs/evidence/cuda-gen4-forecast-check.csv.
`--check` recomputes both and fails if either differs from the committed bytes. The page takes
the figure's size from docs/cuda-gen4-forecast-figure.json, which tools/render_forecast_figure.py
writes from the same comparison.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cost_model  # noqa: E402
import run_cuda_gen4  # noqa: E402

PAGE = "docs/cuda-gen4-results.md"
TABLE = "docs/evidence/cuda-gen4-forecast-check.csv"
FIGURE_RECORD = "docs/cuda-gen4-forecast-figure.json"
FIGURE = "cuda-gen4-forecast-obscur"
MISS = cost_model.MISS
VARIANTS = ("scaled", "unscaled")
MODEL_TITLES = {"upload": "Upload", "download": "Download", "complete": "Complete call"}
# A miss gets the first of these that holds. See reason().
REASONS = ("fit", "spread", "per byte", "fixed term")
# The September run's environment is free text in its receipt. Each value the page names is
# checked against that text, so the page cannot name one the receipt does not hold.
SEPTEMBER = {"date": "September 29, 2026", "toolkit": "nvcc 13.4.59", "driver": "617.14",
             "host_compiler": "MSVC 19.44.35228.0", "windows": "build 26200"}


def require(condition, message):
    """Fail even under python -O, which strips assert statements."""
    if not condition:
        raise SystemExit(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def warm(rows, condition, side, field):
    """The five warm samples of one condition and size, iterations 1 to 5."""
    values = [float(r[field]) for r in rows
              if (r["workload"], r["distribution"], r["backend"]) == condition
              and int(r["side"]) == side and int(r["iteration"]) > 0]
    require(len(values) == 5, f"expected five warm samples of {field} for {condition} at {side}")
    return values


def load(root=ROOT):
    """Read and check every input. cost_model reads the September and pinned files from its own ROOT."""
    evidence = root / "docs" / "evidence"
    receipt = json.loads((evidence / "cuda-gen4-execution.json").read_text(encoding="utf-8"))
    protocol_bytes = (root / "docs" / "cuda-gen4-protocol.json").read_bytes()
    forecast_bytes = (evidence / "cost-model-forecast.json").read_bytes()
    samples = (evidence / "cuda-gen4.csv").read_bytes()
    require(sha256(samples) == receipt["csv_sha256"], "retained samples changed: cuda-gen4.csv")
    require(sha256(protocol_bytes) == receipt["protocol_sha256"], "the generation 4 protocol changed after its run")
    require(sha256(forecast_bytes) == receipt["forecast_sha256"], "the forecast changed after the generation 4 run")
    require(receipt["status"] == "passed" and receipt["exit_code"] == 0 and receipt["source_unchanged"] is True,
            "the generation 4 run did not pass")
    protocol = json.loads(protocol_bytes)
    rows = list(csv.DictReader(samples.decode("utf-8-sig").splitlines()))
    try:
        run_cuda_gen4.validate(rows, protocol)
    except ValueError as error:
        raise SystemExit(f"cuda-gen4.csv is not the protocol's output: {error}")
    forecast = json.loads(forecast_bytes)
    september, points = cost_model.load()
    require(forecast["september_csv_sha256"] == september["artifact_sha256"]["baseline-cuda.csv"],
            "the forecast names other September samples")
    # The forecast must be what the script makes from the September and pinned samples, so the
    # fitted terms used below are the ones behind every prediction in the file.
    ratio, _, _ = cost_model.upload_rate_ratio()
    terms, predictions = cost_model.forecast(points, ratio)
    require(predictions == forecast["predictions"], "the forecast file and tools/cost_model.py disagree")
    september_rows = list(csv.DictReader((cost_model.ROOT / "docs/evidence/baseline-cuda.csv")
                                         .read_text(encoding="utf-8").splitlines()))
    for name, value in SEPTEMBER.items():
        if name != "date":
            require(value in json.dumps(september), f"the September receipt does not hold {value}")
    return {"receipt": receipt, "protocol": protocol, "rows": rows, "forecast": forecast, "ratio": ratio,
            "terms": terms, "points": points, "september": september, "september_rows": september_rows}


def reason(fit_error, change_error, september, measured, byte_part, overlap):
    """Name what carries a miss. The forecast over the measurement is (1 + fit_error) * (1 + change_error).

    fit: the fit missed this condition's own September median by more than the change since then.
    spread: the five warm samples of the two runs overlap, so their medians are no farther apart
    than samples within a run.
    per byte: the median fell from September by no more than the fit's part that grows with bytes,
    so the time per byte changed by another factor than the forecast assumed.
    fixed term: anything else. The median rose, or fell by more than all its bytes could account
    for. A change of link speed moves only the term per byte in this model, so it cannot do either.
    """
    if abs(math.log1p(fit_error)) >= abs(math.log1p(change_error)):
        return "fit"
    if overlap:
        return "spread"
    if september - byte_part <= measured <= september:
        return "per byte"
    return "fixed term"


def compare(data):
    """One entry for each model, condition and size, in the order of cost_model.CONDITIONS and SIDES."""
    entries = []
    for point, predicted in zip(data["points"], data["forecast"]["predictions"]):
        condition, side = point["condition"], point["side"]
        require((predicted["workload"], predicted["distribution"], predicted["backend"], predicted["side"])
                == (*condition, side), "the forecast lists its conditions in another order")
        for name, view in cost_model.MODELS.items():
            field = cost_model.FORECAST_FIELDS[name]
            a, b = data["terms"][name]
            x0, x1, september = view(point)
            before = warm(data["september_rows"], condition, side, field)
            after = warm(data["rows"], condition, side, field)
            require(statistics.median(before) == september, "the September median moved")
            measured = statistics.median(after)
            fitted = predicted[field]["unscaled"]
            byte_part = b * x1
            overlap = max(before) >= min(after) and max(after) >= min(before)
            entry = {"model": name, "condition": condition, "side": side, "september": september,
                     "measured": measured, "september_range": (min(before), max(before)),
                     "measured_range": (min(after), max(after)), "fitted": fitted, "byte_part": byte_part,
                     "fit_error": fitted / september - 1, "forecasts": {}}
            for variant in VARIANTS:
                value = predicted[field][variant]
                error = value / measured - 1
                change_error = (value / fitted) / (measured / september) - 1
                miss = abs(error) > MISS
                entry["forecasts"][variant] = {
                    "value": value, "error": error, "miss": miss, "change_error": change_error,
                    "reason": reason(entry["fit_error"], change_error, september, measured, byte_part, overlap)
                    if miss else ""}
            entries.append(entry)
    return entries


def pct(value):
    rounded = round(value * 100)
    return f"{rounded:+d}%" if rounded else "0%"


def summary(entries, name, variant):
    chosen = [e for e in entries if e["model"] == name]
    other = VARIANTS[1 - VARIANTS.index(variant)]
    errors = [abs(e["forecasts"][variant]["error"]) for e in chosen]
    return {"closer": sum(abs(e["forecasts"][variant]["error"]) < abs(e["forecasts"][other]["error"]) for e in chosen),
            "median": statistics.median(errors), "misses": sum(e["forecasts"][variant]["miss"] for e in chosen),
            "count": len(chosen),
            "reasons": {r: sum(e["forecasts"][variant]["reason"] == r for e in chosen) for r in REASONS}}


def check_table(entries):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["model", "workload", "distribution", "backend", "side", "forecast", "september_median_ms",
                     "measured_median_ms", "september_min_ms", "september_max_ms", "measured_min_ms",
                     "measured_max_ms", "fitted_ms", "fitted_byte_part_ms", "forecast_ms", "error", "miss",
                     "fit_error", "change_error", "reason"])
    for e in entries:
        for variant in VARIANTS:
            f = e["forecasts"][variant]
            writer.writerow([e["model"], *e["condition"], e["side"], variant, f"{e['september']:.9f}",
                             f"{e['measured']:.9f}", *(f"{v:.9f}" for v in (*e["september_range"], *e["measured_range"])),
                             f"{e['fitted']:.9f}", f"{e['byte_part']:.9f}", f"{f['value']:.9f}", f"{f['error']:.6f}",
                             "yes" if f["miss"] else "no", f"{e['fit_error']:.6f}", f"{f['change_error']:.6f}",
                             f["reason"]])
    return buffer.getvalue()


def cell(forecast):
    text = pct(forecast["error"])
    if not forecast["miss"]:
        return text
    named = forecast["reason"] + (", not explained" if forecast["reason"] == "fixed term" else "")
    return f"{text} miss, {named}"


def report(data, entries, figure):
    receipt, forecast = data["receipt"], data["forecast"]
    ratio = data["ratio"]
    readings = receipt["pcie_link_readings"]
    busy = [r["utilization_percent"] for r in readings]
    memory = [r["memory_used_mib"] for r in readings]
    load = (f"{min(busy)} to {max(busy)} percent GPU utilization and {min(memory)} to {max(memory)} MiB in use, "
            f"from the {len(readings)} readings nvidia-smi took before, during and after the run")
    sums = {(name, variant): summary(entries, name, variant) for name in cost_model.MODELS for variant in VARIANTS}

    def verdict(name, used=""):
        s, u = sums[(name, "scaled")], sums[(name, "unscaled")]
        winners = {"scaled" if a < b else "unscaled" if b < a else None
                   for a, b in ((-s["closer"], -u["closer"]), (s["median"], u["median"]), (s["misses"], u["misses"]))}
        noun = {"upload": "uploads", "download": "downloads", "complete": "complete calls"}[name]
        if len(winners) == 1 and None not in winners:
            opening = f"The {noun} fit the {winners.pop()} forecast better by all three measures{used}."
        else:
            opening = f"The three measures{used} do not agree on which forecast the {noun} fit better."
        return (f"{opening} The scaled forecast came closer in {s['closer']} of the {s['count']} conditions and the "
                f"unscaled one in {u['closer']}. The median absolute error was {s['median'] * 100:.0f}% scaled and "
                f"{u['median'] * 100:.0f}% unscaled. The scaled forecast missed by more than 25% in {s['misses']} "
                f"conditions and the unscaled one in {u['misses']}.")

    total = {variant: sum(sums[(name, variant)]["misses"] for name in cost_model.MODELS) for variant in VARIANTS}
    reason_total = {r: sum(sums[key]["reasons"][r] for key in sums) for r in REASONS}

    # The largest miss in time, and the largest relative errors, which the page describes by name.
    worst_entry = max(((e, v) for e in entries for v in VARIANTS),
                      key=lambda item: abs(item[0]["forecasts"][item[1]]["value"] - item[0]["measured"]))[0]
    relative = sorted(((e, v) for e in entries for v in VARIANTS),
                      key=lambda item: -abs(item[0]["forecasts"][item[1]]["error"]))[:2]
    require([(e["model"], e["condition"][0], e["side"], v, e["forecasts"][v]["reason"]) for e, v in relative]
            == [("upload", "masked_reduce", 1024, "unscaled", "per byte"), ("upload", "stencil3x3", 1024, "unscaled", "per byte")],
            "the largest relative errors are no longer the unscaled 1024 uploads the page describes")
    # The sentence about the largest miss names this condition and the reason the cost model page gives.
    require(worst_entry["model"] == "complete" and worst_entry["condition"] == cost_model.CONDITIONS[0]
            and worst_entry["side"] == 1024 and worst_entry["forecasts"]["scaled"]["reason"] == "fit"
            and abs(worst_entry["forecasts"]["scaled"]["error"]) > abs(worst_entry["forecasts"]["unscaled"]["error"]),
            "the largest miss is no longer the masked reduce complete call at 1024 that the page describes")
    small = [e for e in entries if e["model"] == "complete" and e["side"] == 32]
    moves = [e["measured"] - e["september"] for e in small]
    small_bytes = max(e["byte_part"] for e in small)
    small_fixed = sum(e["forecasts"][v]["reason"] == "fixed term" for e in small for v in VARIANTS)
    small_misses = sum(e["forecasts"][v]["miss"] for e in small for v in VARIANTS)

    def summary_rows():
        lines = ["| Model | Forecast | Closer | Median absolute error | Misses | Fit | Spread | Per byte | Fixed term |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name in cost_model.MODELS:
            for variant in VARIANTS:
                s = sums[(name, variant)]
                lines.append(f"| {MODEL_TITLES[name]} | {variant} | {s['closer']} of {s['count']} | "
                             f"{s['median'] * 100:.0f}% | {s['misses']} | "
                             + " | ".join(str(s["reasons"][r]) for r in REASONS) + " |")
        return "\n".join(lines)

    def model_table(name):
        lines = ["| Condition | Side | September | Measured | Fit to September | Scaled | Error | Unscaled | Error |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |"]
        for e in entries:
            if e["model"] != name:
                continue
            s, u = e["forecasts"]["scaled"], e["forecasts"]["unscaled"]
            lines.append(f"| {cost_model.LABELS[e['condition']]} | {e['side']} | {e['september']:.5f} | "
                         f"{e['measured']:.5f} | {pct(e['fit_error'])} | {s['value']:.5f} | {cell(s)} | "
                         f"{u['value']:.5f} | {cell(u)} |")
        return "\n".join(lines)

    terms = forecast["terms"]
    gen4_driver = receipt["gpu_before"].split(", ")[1]
    require(receipt["compilers"]["cuda"].startswith("NVIDIA "), "the receipt names another CUDA compiler")
    gen4_toolkit = "nvcc " + receipt["compilers"]["cuda"].split(" ", 1)[1]

    def load_fields(text, skip):
        """Utilization and memory in use from an nvidia-smi line, after `skip` leading fields."""
        fields = text.split(", ")[skip:skip + 2]
        require(fields[0].endswith(" %") and fields[1].endswith(" MiB"), f"unexpected GPU state: {text}")
        return ", ".join(fields)
    gen4_windows = "build " + receipt["os"].split(".")[-1].split("-")[0]
    september = data["september"]["measurement"]
    gen4_cuda_binary = receipt["binary_sha256"]
    narrow, wide = figure["layouts"][FIGURE + "-narrow"], figure["layouts"][FIGURE]
    ups = {w: next(e for e in entries if e["model"] == "upload" and e["condition"][0] == w and e["side"] == 1024)
           for w in ("masked_reduce", "stencil3x3")}

    page = f"""# The cost model forecast against the generation 4 CUDA run

Before I ran the [September CUDA protocol](cuda-protocol.json) again with the card's link at PCIe generation 4 and 16 lanes, I committed a forecast of what that run would measure. `tools/cost_model.py --forecast` fitted the three models of the [cost model page](cost-model.md) on all 18 September medians and predicted every condition twice. The unscaled forecast keeps the fitted terms as they are. The scaled forecast divides every term per byte by {ratio:.4f}, the ratio of the upload rates that the [generation 3](pinned-results.md) and [generation 4](pinned-gen4-results.md) pinned input runs measured with one binary. This page sets each of the {2 * len(entries)} predictions beside the median the run measured, on a working desktop at {load}.

<picture>
  <source media="(max-width: 680px)" srcset="{FIGURE}-narrow.png" width="{narrow['width']}" height="{narrow['height']}">
  <img src="{FIGURE}.png" alt="Each forecast against its measured median, on log scales, for the upload, the download and the complete call of the six CUDA conditions at three sizes. Filled dots are the scaled forecast and open rings the unscaled one. The solid line is where the forecast equals the measurement and the dashed lines are 25 percent over and under it. The tables below hold every value." width="900">
</picture>

{verdict('upload', ' I used')} That does not say what the link was in September. The ratio came from two runs at known links, and this run differs from the September run in more than the link, as [the two runs](#the-two-runs) lists.

{verdict('download')} {verdict('complete')} In all, {total['scaled'] + total['unscaled']} of the {2 * len(entries)} predictions missed by more than 25%, {total['scaled']} scaled and {total['unscaled']} unscaled. The reasons below put {reason_total['fit']} of those misses on the fit, {reason_total['spread']} on the spread of the samples, {reason_total['per byte']} on the time per byte and {reason_total['fixed term']} on a fixed term that moved for a reason this page does not explain.

The largest relative errors are the unscaled uploads of masked reduce and the stencil at 1024, {pct(relative[0][0]['forecasts']['unscaled']['error'])} and {pct(relative[1][0]['forecasts']['unscaled']['error'])}, where the measured upload fell to {relative[0][0]['measured'] / relative[0][0]['september']:.2f} and {relative[1][0]['measured'] / relative[1][0]['september']:.2f} of September's and the unscaled forecast assumes no change in the time per byte. The largest miss in time is the complete call of masked reduce at 1024, measured at {worst_entry['measured']:.5f} ms against {worst_entry['forecasts']['scaled']['value']:.5f} scaled and {worst_entry['forecasts']['unscaled']['value']:.5f} unscaled. The fit had already missed that condition's September median by {pct(worst_entry['fit_error'])}, because one fixed cost and one rate per byte cannot follow masked reduce and the stencil at the same time, as the cost model page found. Scaling made it worse. The scaled forecast divides the complete call's term per byte too, although that term also holds host work that grows with the image.

In the fit, every complete call at 32 by 32 is mostly fixed cost. The measured medians at that size changed from September by {min(moves):+.3f} to {max(moves):+.3f} ms, while the fit gives all the bytes those calls move at most {small_bytes:.4f} ms. In this model a change of link speed moves only the bytes, so neither forecast could follow those changes, and {small_fixed} of the {small_misses} misses at that size are a fixed term that moved. What the fixed cost of one call is made of is not measured here.

## How the comparison works

The forecast file says what it predicts: for each of the six CUDA conditions at each of the three sizes, the median of the five warm samples of the upload interval, the download interval and the complete call on the host clock. The first call of each condition is left out, as it is on the September pages. A prediction more than 25% from the measured median counts as a miss, the line the cost model page uses. The file does not say how the two forecasts would be compared, and on November 27, 2026, before this page existed, I had already counted from the same two files which forecast came closer on the uploads. So the three measures above were chosen after that count, and the page reports all three for every model.

Every miss gets a reason by one rule that the script applies the same way to every row. The forecast divided by the measurement splits exactly into two factors. The first is how far the fit missed this condition's own September median, the Fit to September column. The second is how far the change from September that the forecast assumed differs from the change the run measured. The reason is the first of these that holds.

1. Fit. The fit's miss in September is the larger of the two factors, so the two term form does not follow this condition even on the samples it was fitted to.
2. Spread. The five warm samples of the two runs overlap, so the two medians are no farther apart than samples within one run.
3. Per byte. The median fell from September by no more than the part of the fit that grows with bytes, so the time per byte changed by another factor than the forecast assumed. That factor is 1 for the unscaled forecast and 1 over {ratio:.4f} for the scaled one.
4. Fixed term. The median rose from September, or fell by more than all of its bytes could account for. A change of link speed moves only the term per byte in this model, so it can do neither, and the page names no cause. These are marked not explained.

The rule names where in the model a miss sits. It does not say why the hardware behaved that way. [The full check table](evidence/cuda-gen4-forecast-check.csv) holds both factors, the sample ranges of both runs and the reason for each of the {2 * len(entries)} predictions.

## Forecast beside measurement

All durations are milliseconds. September is the median of the five warm samples of the September run, and Measured is the median of the five warm samples of this run. Fit to September is how far the fitted model at the September point lies from the September median, which is the same for both forecasts. The fitted terms are a latency of {terms['upload']['fixed_ms']:.6f} ms per copy and {terms['upload']['ms_per_mib']:.6f} ms per MiB for the upload, {terms['download']['fixed_ms']:.6f} ms per copy and {terms['download']['ms_per_mib']:.6f} ms per MiB for the download, and a fixed cost of {terms['complete']['fixed_ms']:.6f} ms with {terms['complete']['ms_per_mib']:.6f} ms per MiB moved for the complete call. Scaled, the terms per MiB are {terms['upload']['scaled_ms_per_mib']:.6f}, {terms['download']['scaled_ms_per_mib']:.6f} and {terms['complete']['scaled_ms_per_mib']:.6f} ms.

{summary_rows()}

Closer counts the conditions where that forecast's error was the smaller of the two. The reason columns count the misses.

### Upload

{model_table('upload')}

### Download

{model_table('download')}

### Complete call

{model_table('complete')}

## The two runs

The run started at {receipt['started_utc'][11:19]} UTC on November 27, 2026, from source `{receipt['source']}`, and passed. Its [execution receipt](evidence/cuda-gen4-execution.json) names the protocol commit `{receipt['protocol_commit']}` and the forecast commit `{receipt['forecast_commit']}`, both older than the run, the forecast file's SHA-256 `{receipt['forecast_sha256']}`, the binary, the compilers and every link reading. Its [samples](evidence/cuda-gen4.csv) hold all {data['protocol']['run_rows']} rows, with SHA-256 `{receipt['csv_sha256']}`. The benchmark ran for {receipt['benchmark_seconds']:.2f} s. nvidia-smi read the link every {data['protocol']['pcie_link']['interval_milliseconds']} ms, and all {len(readings)} readings gave generation {receipt['pcie_link']['generation']} with {receipt['pcie_link']['width']} lanes, both as the current link and as its maximum.

The two runs differ in more than the link. [The protocol](cuda-gen4-protocol.json) keeps the benchmark, its sizes, inputs, iterations and timing boundaries, and the rest is in this table. `src/cuda.cu`, `src/kernels.cpp` and `CMakeLists.txt` changed between the two source revisions, while `tools/cuda_benchmark.cpp` did not. So this page claims no cause for any difference between the two runs, the link included.

| | September run | Generation 4 run |
| --- | --- | --- |
| Date | {SEPTEMBER['date']} | November 27, 2026 |
| Source | `{september['revision']}` | `{receipt['source']}` |
| Binary SHA-256 | `{september['runs'][1]['binary_sha256']}` | `{gen4_cuda_binary}` |
| CUDA toolkit | {SEPTEMBER['toolkit']} | {gen4_toolkit} |
| Driver | {SEPTEMBER['driver']} | {gen4_driver} |
| Host compiler | {SEPTEMBER['host_compiler']} | {receipt['compilers']['cxx']} |
| Windows | {SEPTEMBER['windows']} | {gen4_windows} |
| GPU before the run | {load_fields(september['gpu_before'], 3)} | {load_fields(receipt['gpu_before'], 3)} |
| GPU after the run | {load_fields(september['gpu_after'], 0)} | {load_fields(receipt['gpu_after'], 3)} |
| Link readings | none | {len(readings)}, every one generation {receipt['pcie_link']['generation']} with {receipt['pcie_link']['width']} lanes |
| nvidia-smi polling beside the benchmark | no | every {data['protocol']['pcie_link']['interval_milliseconds']} ms |

The GPU rows give the utilization and the memory in use that each receipt records. At 1024 by 1024 the masked reduce upload median went from {ups['masked_reduce']['september']:.5f} to {ups['masked_reduce']['measured']:.5f} ms, {ups['masked_reduce']['september'] / ups['masked_reduce']['measured']:.3f} times faster, and the stencil upload from {ups['stencil3x3']['september']:.5f} to {ups['stencil3x3']['measured']:.5f} ms, {ups['stencil3x3']['september'] / ups['stencil3x3']['measured']:.3f} times faster, where the pinned runs gave a ratio of {ratio:.4f}.

## Limits

This is one RTX 4090 in one Windows desktop, with one run on each date and five warm samples per condition, at the desktop load each run recorded. Only this run had nvidia-smi polling beside the benchmark. There is no profiler trace and no hardware counter reading, because the counter permission is not granted on this computer and I do not change that setting. The forecast predicts medians, so this page says nothing about the spread of the samples or the first call beyond the spread test above. The September files, the cost model page and the forecast file stay as they are.

## Reproduce

`python tools/report_cuda_gen4.py --check` checks the samples, the protocol and the forecast against the receipt, checks the forecast against `tools/cost_model.py`, recomputes every comparison and fails if this page or the check table differs. `--write` regenerates both. `python tools/render_forecast_figure.py --check` checks the figure against the same comparison. `python tools/validate_evidence.py` runs the first check as part of the evidence checks. None of them runs a workload.
"""
    return page


def outputs(root=ROOT):
    data = load(root)
    entries = compare(data)
    figure = json.loads((root / FIGURE_RECORD).read_text(encoding="utf-8"))
    return report(data, entries, figure), check_table(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    page, table = outputs()
    for name, expected in ((PAGE, page), (TABLE, table)):
        path = ROOT / name
        if args.write:
            path.write_text(expected, encoding="utf-8", newline="\n")
        else:
            require(path.exists() and path.read_text(encoding="utf-8") == expected, f"stale generated output: {name}")
    print("108 forecasts beside their generation 4 measurements: inputs, page and check table passed")


if __name__ == "__main__":
    main()
