"""validate_evidence.py against changed copies of the generation 4 CUDA receipt and protocol."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
RECEIPT = Path("docs") / "evidence" / "cuda-gen4-execution.json"
PROTOCOL = Path("docs") / "cuda-gen4-protocol.json"
PINNED = "Retained evidence changed: cuda-gen4-execution.json"


def copy(tmp_path):
    for folder in ("docs", "tools"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    shutil.copyfile(ROOT / "README.md", tmp_path / "README.md")
    # The split page reads the range check, its probe points, the benchmark mask and the probe builds. The finite
    # check page says that all three paths call the header its session timed.
    for name in ("include/hbr/detail/validation.hpp", "include/hbr/detail/finite.hpp", "src/cuda.cu", "src/kernels.cpp",
                 "src/sycl.cpp", "tools/cuda_benchmark.cpp", "CMakeLists.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    return tmp_path


def validate(root):
    return subprocess.run([sys.executable, str(root / "tools" / "validate_evidence.py")],
                          capture_output=True, text=True, encoding="utf-8", timeout=300)


def change_receipt(root, change):
    path = root / RECEIPT
    receipt = json.loads(path.read_bytes())
    change(receipt)
    path.write_bytes((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))


def test_the_retained_receipt_passes(tmp_path):
    result = validate(copy(tmp_path))
    assert result.returncode == 0, result.stderr


def test_a_receipt_with_crlf_line_ends_still_passes(tmp_path):
    root = copy(tmp_path)
    path = root / RECEIPT
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    result = validate(root)
    assert result.returncode == 0, result.stderr


def test_a_receipt_with_one_link_reading_dropped_fails(tmp_path):
    root = copy(tmp_path)
    change_receipt(root, lambda r: r["pcie_link_readings"].pop(3))
    result = validate(root)
    assert result.returncode != 0
    assert PINNED in result.stderr


def test_a_loosened_protocol_with_the_receipt_hash_rewritten_fails(tmp_path):
    # The preconditions are read by no check, so dropping the rule against a running game changes
    # nothing but the protocol's hash. Only a pinned receipt catches the rewritten hash.
    root = copy(tmp_path)
    path = root / PROTOCOL
    protocol = json.loads(path.read_bytes())
    protocol["preconditions"] = [p for p in protocol["preconditions"] if not p.startswith("no game running")]
    path.write_bytes((json.dumps(protocol, indent=2) + "\n").encode("utf-8"))
    new_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    change_receipt(root, lambda r: r.update(protocol_sha256=new_hash))
    result = validate(root)
    assert result.returncode != 0
    assert PINNED in result.stderr
