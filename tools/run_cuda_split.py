"""Run the split probe session in its sixteen blocks and write its samples and execution receipt.

docs/cuda-split-protocol.json fixes the session. Blocks of four builds run in a fixed
order: hbr_cuda_bench, the call with no probe point, hbr_cuda_probe_bench, the probe
build of the November 29 session, hbr_cuda_probe_wait_bench, which waits on the
kernels before the copy to the host, and hbr_cuda_probe_context_bench, which sends
every CUDA histogram call through CudaHistogramContext. The session itself runs
through tools/run_cuda_probe.py, which watches the link and the load with nvidia-smi
and refuses a stale build or an uncommitted source.

The runner also refuses to start unless the forecast file is committed in the history
of the source, and it records the driver version and the hardware accelerated GPU
scheduling setting, read and never written.
"""
import argparse
import platform
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_cuda_probe  # noqa: E402
import run_pinned  # noqa: E402

PROTOCOL = ROOT / "docs" / "cuda-split-protocol.json"
FORECAST = "docs/evidence/cuda-split-forecast.json"
TARGETS = {"call": "hbr_cuda_bench", "probe": "hbr_cuda_probe_bench", "wait": "hbr_cuda_probe_wait_bench",
           "context": "hbr_cuda_probe_context_bench"}
SCHEDULING_KEY = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers"


def gpu_scheduling(read=None):
    """The hardware accelerated GPU scheduling setting as the registry holds it, read and never written.

    HwSchMode 2 means on and 1 means off. An absent value reads as not set, and the driver's default then
    applies. Off Windows the setting does not exist.
    """
    if read is None:
        if platform.system() != "Windows":
            return {"registry_value": None, "reading": "not Windows"}
        import winreg

        def read():
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, SCHEDULING_KEY, 0, winreg.KEY_READ) as key:
                return winreg.QueryValueEx(key, "HwSchMode")[0]
    try:
        value = read()
    except FileNotFoundError:
        return {"registry_value": None, "reading": "not set"}
    meaning = {2: "on", 1: "off"}.get(value, "unknown value")
    return {"registry_value": value, "reading": meaning}


def driver_version(run=subprocess.run):
    result = run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                 text=True, timeout=30)
    return result.stdout.strip() if result.returncode == 0 else f"nvidia-smi exit {result.returncode}"


def is_ancestor(commit, source):
    return subprocess.run(["git", "merge-base", "--is-ancestor", commit, source], cwd=ROOT).returncode == 0


def environment(identity=run_pinned.source_identity, ancestor=is_ancestor, scheduling=gpu_scheduling,
                driver=driver_version):
    """The fields this session adds to the receipt of tools/run_cuda_probe.py."""
    source = identity(protocol=PROTOCOL)["source"]
    commit = run_pinned.git("log", "-1", "--format=%H", "--", FORECAST)
    if not commit:
        raise SystemExit(f"{FORECAST} is not committed. The predictions are committed before any sample.")
    if not ancestor(commit, source):
        raise SystemExit(f"{FORECAST} at {commit} is not in the history of {source}.")
    if run_pinned.git("status", "--porcelain", "--untracked-files=all", "--", FORECAST):
        raise SystemExit(f"{FORECAST} differs from its commit. The session runs only against the committed predictions.")
    return {"forecast_commit": commit,
            "forecast_sha256": run_pinned.sha256((ROOT / FORECAST).read_bytes()),
            "driver_version": driver(), "gpu_scheduling": scheduling()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("build_dir", type=Path, help="the CMake build that holds all four benchmarks")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "evidence")
    parser.add_argument("--confirm-desktop-load", action="store_true",
                        help="I checked privately that no game is running and only the usual desktop applications use the GPU")
    args = parser.parse_args(argv)
    suffix = ".exe" if platform.system() == "Windows" else ""
    binaries = {build: args.build_dir / f"{target}{suffix}" for build, target in TARGETS.items()}
    receipt = run_cuda_probe.collect({b: [str(path)] for b, path in binaries.items()}, binaries, args.out_dir,
                                     args.build_dir, args.confirm_desktop_load, protocol_path=PROTOCOL,
                                     environment=environment)
    print(f"{receipt['status']}: {len(receipt['blocks'])} blocks, receipt in {args.out_dir / 'cuda-split-execution.json'}")
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
