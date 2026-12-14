"""Write the predictions of docs/cuda-split-protocol.json from the published probe session.

Every prediction comes from the retained probe session of November 29, 2026, its calls,
its steps and its receipt, which tools/report_cuda_probe.py checks against each other
before anything is read. Each one is a median of 20 warm samples in milliseconds for one
condition and size, and the protocol counts it as a miss when it lies more than 25 percent
from the measured median.

The wait build. The wait for kernels is predicted as the published copy to the host step
less the published download interval on the device clock, and the copy that follows the
wait as that download interval. Their sum is predicted as the published copy to the host.

Check input of masked reduce, in the wait and context builds. The benchmark gives masked
reduce and the stencil the same values at every size, and the stencil's check input is
its finite check of them. So check finite, which also holds the comparison of the two
shapes, is predicted as the stencil's published check input, and the range check as
masked reduce's published check input less that.

The context build. Every step the context call shares with the plain call is predicted as
the plain call's published median. Check owner has no published counterpart and no
prediction. The complete call is predicted as the probe build's published median less the
published medians of the steps the context does not take: the stream, the events, the
device buffers and the drain in cleanup, made and released in every plain call.

A prediction of zero or below is not made. Run with --write to write the file and with
no argument to check it. Nothing here measures anything.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import report_cuda_probe  # noqa: E402

FORECAST = ROOT / "docs" / "evidence" / "cuda-split-forecast.json"
MISS = 0.25
CONTEXT_SHARED = ("check input", "allocate host result", "cudaEventRecord", "cudaMemcpyAsync to device",
                  "kernel launch", "cudaMemcpyAsync to host", "cudaStreamSynchronize", "cudaEventElapsedTime",
                  "return and release result")
CONTEXT_DROPPED = ("cudaStreamCreateWithFlags", "cudaEventCreate", "cudaMalloc", "cudaStreamSynchronize in cleanup",
                   "cudaFree", "cudaEventDestroy", "cudaStreamDestroy")


def ms(value):
    return round(value, 9)


def published(data=None):
    """The published medians every prediction uses, in milliseconds, keyed by cell."""
    data = report_cuda_probe.load() if data is None else data
    numbers = report_cuda_probe.analyse(data)
    downloads = defaultdict(list)
    for row in data["calls"]:
        if row["build"] == "probe" and row["backend"] != "cpu_optimized_2" and int(row["iteration"]) > 0:
            downloads[report_cuda_probe.cell_key(row)].append(float(row["download_ms"]))
    return {"cells": numbers["cells"], "steps": numbers["step_medians"],
            "probe_call": {c: numbers["medians"][("probe", c)] for c in numbers["cells"]},
            "download": {c: statistics.median(downloads[c]) for c in numbers["cells"]},
            "receipt": data["receipt"]}


def prediction(build, cell, measure, value, basis):
    workload, distribution, backend, side = cell
    entry = {"build": build, "workload": workload, "distribution": distribution, "backend": backend, "side": side,
             "measure": measure}
    if value > 0:
        entry["predicted_ms"] = ms(value)
    else:
        entry["not_predicted"] = f"the published medians give {ms(value)} ms, zero or below"
    entry["basis_ms"] = {name: ms(v) for name, v in basis.items()}
    return entry


def predictions(numbers):
    steps, found = numbers["steps"], []
    for cell in numbers["cells"]:
        copy, download = steps[(cell, "cudaMemcpyAsync to host")], numbers["download"][cell]
        basis = {"published copy to the host step": copy, "published download interval": download}
        found.append(prediction("wait", cell, "wait for kernels", copy - download, basis))
        found.append(prediction("wait", cell, "cudaMemcpyAsync to host", download, basis))
        found.append(prediction("wait", cell, "wait for kernels and cudaMemcpyAsync to host", copy, basis))
    for cell in numbers["cells"]:
        if cell[0] != "masked_reduce":
            continue
        stencil = ("stencil3x3", "uniform", "cuda_baseline", cell[3])
        whole, finite = steps[(cell, "check input")], steps[(stencil, "check input")]
        basis = {"published check input of masked reduce": whole, "published check input of the stencil": finite}
        for build in ("wait", "context"):
            found.append(prediction(build, cell, "check finite", finite, basis))
            found.append(prediction(build, cell, "check input, the range check alone", whole - finite, basis))
            found.append(prediction(build, cell, "check finite and check input", whole, basis))
    for cell in numbers["cells"]:
        if cell[0] != "tile_histogram":
            continue
        for name in CONTEXT_SHARED:
            found.append(prediction("context", cell, name, steps[(cell, name)],
                                    {f"published {name}": steps[(cell, name)]}))
        dropped = {f"published {name}": steps[(cell, name)] for name in CONTEXT_DROPPED}
        call = numbers["probe_call"][cell]
        found.append(prediction("context", cell, "complete call", call - sum(dropped.values()),
                                {"published probe build call": call, **dropped}))
    return found


def forecast_output(numbers=None):
    numbers = published() if numbers is None else numbers
    receipt = numbers["receipt"]
    document = {
        "schema_version": 1,
        "target": "docs/cuda-split-protocol.json, the wait, context and check input questions",
        "written_before": "the first sample of that session. The commit that adds this file is older than the session, "
                          "which the session's receipt records by revision",
        "predicts": "the median of the 20 warm samples of one step, one sum of steps or the complete call on the host "
                    "clock, for one build, condition and size, in milliseconds",
        "miss_line": MISS,
        "source_session": {"receipt": "docs/evidence/cuda-probe-execution.json", "source": receipt["source"],
                           "protocol_commit": receipt["protocol_commit"], "calls_sha256": receipt["calls_sha256"],
                           "steps_sha256": receipt["steps_sha256"]},
        "rules": {
            "wait for kernels": "the published copy to the host step less the published download interval",
            "cudaMemcpyAsync to host": "in the wait build, the published download interval on the device clock",
            "wait for kernels and cudaMemcpyAsync to host": "the published copy to the host step",
            "check finite": "the published check input of the stencil at the same size, the finite check of the same values",
            "check input, the range check alone": "the published check input of masked reduce less that of the stencil",
            "check finite and check input": "the published check input of masked reduce",
            "context steps": "the published median of the same step of the plain call, for "
                             + ", ".join(CONTEXT_SHARED),
            "complete call": "the published probe build call less the published medians of "
                             + ", ".join(CONTEXT_DROPPED),
            "check owner": "no published counterpart, so no prediction",
        },
        "claims_nothing_about": "a cause for any miss, which the report gives by its own rule after the session",
        "predictions": predictions(numbers),
    }
    return json.dumps(document, indent=2) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write the forecast file instead of checking it")
    args = parser.parse_args(argv)
    expected = forecast_output()
    if args.write:
        FORECAST.write_text(expected, encoding="utf-8", newline="\n")
        print(f"{len(json.loads(expected)['predictions'])} predictions written to {FORECAST.relative_to(ROOT).as_posix()}")
        return 0
    if FORECAST.read_text(encoding="utf-8") != expected:
        raise SystemExit(f"{FORECAST.relative_to(ROOT).as_posix()} differs from what the script writes")
    print("the forecast file matches the published probe session")
    return 0


if __name__ == "__main__":
    sys.exit(main())
