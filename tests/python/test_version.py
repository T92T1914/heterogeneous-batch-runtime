"""The version is written in three places. They have to name the same one."""
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[2]


def test_cmake_the_python_package_and_the_changelog_name_one_version():
    cmake = re.search(r"^project\(heterogeneous_batch_runtime VERSION (\S+)", (ROOT / "CMakeLists.txt").read_text(encoding="utf-8"), re.M)
    package = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    changelog = re.search(r"^## (\d+\.\d+\.\d+)", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
    assert cmake[1] == package == changelog[1]
