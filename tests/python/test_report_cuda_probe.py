import importlib.util
import json
import math
from pathlib import Path
import random
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = load("report_cuda_probe", ROOT / "tools" / "report_cuda_probe.py")
cost_model = report.cost_model
probe_tests = load("test_run_cuda_probe", ROOT / "tests" / "python" / "test_run_cuda_probe.py")


def test_fits_with_shared_weights_add_up_to_the_fit_of_the_sum():
    generator = random.Random(7)
    xs = [(1, generator.uniform(0, 1e7)) for _ in range(18)]
    series = [[generator.uniform(0.001, 0.5) for _ in xs] for _ in range(5)]
    total = [sum(values) for values in zip(*series)]
    weights = [1 / t ** 2 for t in total]
    parts = [report.weighted_fit([(x0, x1, y) for (x0, x1), y in zip(xs, s)], weights) for s in series]
    whole = cost_model.fit([(x0, x1, y) for (x0, x1), y in zip(xs, total)])
    assert math.isclose(sum(a for a, _ in parts), whole[0], rel_tol=1e-9)
    assert math.isclose(sum(b for _, b in parts), whole[1], rel_tol=1e-9)


def session(tmp_path):
    (tmp_path / "docs").mkdir()
    shutil.copyfile(ROOT / "docs" / "cuda-probe-protocol.json", tmp_path / "docs" / "cuda-probe-protocol.json")
    probe_tests.collect(tmp_path / "run", out=tmp_path / "docs" / "evidence")
    return tmp_path


def test_the_answers_come_from_a_passed_session(tmp_path):
    root = session(tmp_path)
    data = report.load(root)
    numbers = report.analyse(data)
    # Every stand in step takes 1000 ns, so each call's steps sum to 0.032 or 0.027 ms.
    assert numbers["step_medians"][(("masked_reduce", "uniform", "cuda_baseline", 32), "cudaMalloc")] == 0.004
    assert numbers["step_medians"][(("stencil3x3", "uniform", "cuda_baseline", 32), "allocate host result")] == 0.001
    assert numbers["step_medians"][(("masked_reduce", "uniform", "cuda_baseline", 32), "allocate host result")] == 0
    assert math.isclose(sum(a for a, _ in numbers["step_fits"].values()), numbers["sum_fit"][0], rel_tol=1e-9)
    text = report.answers(data, numbers)
    assert "Check of the files: 432 probe calls" in text and "within 25 percent" in text
    assert "Reference, call build later blocks against earlier: ratios 1.000 to 1.000" in text
    assert "one probe point 30.2, 30.2, 30.2, 30.2 ns" in text


def test_a_changed_sample_or_an_unpassed_session_is_refused(tmp_path):
    root = session(tmp_path)
    path = root / "docs" / "evidence" / "cuda-probe-steps.csv"
    path.write_bytes(path.read_bytes().replace(b",1000\n", b",1001\n", 1))
    with pytest.raises(SystemExit, match="retained samples changed"):
        report.load(root)
    receipt_path = root / "docs" / "evidence" / "cuda-probe-execution.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["steps_sha256"] = report.hashlib.sha256(path.read_bytes()).hexdigest()
    receipt["status"] = "unqualified"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(SystemExit, match="did not pass"):
        report.load(root)
