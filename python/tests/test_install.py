"""The bundled Python modules and the C++ SDK must come from one MLX build."""

import subprocess
import sys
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
import mlx_onnx
import mlx.core as mx
from mlx import nn, optimizers

assert mx.__version__ == '0.33.0'
x = mx.array([1.0])
payload = mlx_onnx.export_ir(lambda a: a + 1, x)
assert payload['nodes'][-1]['op'] == 'Add'
"""
    subprocess.run([sys.executable, "-c", code], check=True)
