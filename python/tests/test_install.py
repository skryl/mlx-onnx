"""The bundled Python modules and the C++ SDK must come from one MLX build."""

import subprocess
import sys
import tomllib
from pathlib import Path


def test_bundled_sdk():
    prefix = subprocess.check_output(
        [sys.executable, "-m", "mlx", "--cmake-dir"], text=True
    ).strip()
    root = Path(prefix)
    assert (root / "include/mlx/array.h").is_file()
    assert (root / "share/cmake/MLX/MLXConfig.cmake").is_file()
    assert list((root / "lib").glob("libmlx.*"))


def test_exporter_can_be_imported_first():
    code = """
import sys
import mlx_onnx
import mlx.core as mx
from mlx import nn, optimizers

assert mlx_onnx.__version__ == sys.argv[1]
assert mx.__version__ == '0.33.0'
x = mx.array([1.0])
payload = mlx_onnx.export_ir(lambda a: a + 1, x)
assert payload['nodes'][-1]['op'] == 'Add'
"""
    project = Path(__file__).resolve().parents[2] / "pyproject.toml"
    version = tomllib.loads(project.read_text())["project"]["version"]
    subprocess.run([sys.executable, "-c", code, version], check=True)
