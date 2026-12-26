import re
import shlex
import sys
from pathlib import Path

from invoke import task

REPO_ROOT = Path(__file__).resolve().parent
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
README_PATH = REPO_ROOT / "README.md"
CMAKE_PATH = REPO_ROOT / "CMakeLists.txt"


def _bump_four_part_version(version: str) -> str:
    parts = version.split(".")
    if len(parts) != 4 or any(not part.isdigit() for part in parts):
        raise ValueError(
            f"expected four-part numeric version 'X.Y.Z.W', got '{version}'"
        )
    major, minor, patch, build = (int(part) for part in parts)
    return f"{major}.{minor}.{patch}.{build + 1}"


@task
def test(c):
    """Run all CPU tests and repeat the examples and fast kernels on available GPUs."""
    import mlx.core as mx

    def run(device, *paths):
        command = (
            "import sys, pytest, mlx.core as mx; "
            f"mx.set_default_device(mx.{device}); "
            "sys.exit(pytest.main(sys.argv[1:]))"
        )
        c.run(shlex.join([sys.executable, "-c", command, "-q", "-rs", *paths]))

    run("cpu", "python/tests")
    if mx.is_available(mx.gpu):
        run("gpu", "python/tests/test_examples.py", "python/tests/unit/test_fast.py")


@task
def bump_version(c):
    """Bump the build number in Python, CMake and the README badge."""
    pyproject = PYPROJECT_PATH.read_text(encoding="utf-8")
    match = re.search(
        r'^version\s*=\s*"(\d+\.\d+\.\d+\.\d+)"\s*$', pyproject, re.MULTILINE
    )
    if match is None:
        raise RuntimeError("could not locate version in pyproject.toml")

    old_version = match[1]
    new_version = _bump_four_part_version(old_version)
    files = {
        PYPROJECT_PATH: f'"{old_version}"',
        CMAKE_PATH: f"project(mlx_onnx VERSION {old_version} ",
        README_PATH: f"img.shields.io/badge/version-{old_version}-blue",
    }
    updates = {}
    for path, marker in files.items():
        text = path.read_text(encoding="utf-8")
        if text.count(marker) != 1:
            raise RuntimeError(f"expected version {old_version} in {path.name}")
        updates[path] = text.replace(marker, marker.replace(old_version, new_version))

    for path, text in updates.items():
        path.write_text(text, encoding="utf-8")
    print(f"Bumped version from {old_version} to {new_version}")
