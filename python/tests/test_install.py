"""The bundled Python modules and the C++ SDK must come from one MLX build."""

import subprocess
import sys
import tomllib
from pathlib import Path

import mlx.core as mx


def test_bundled_sdk():
    prefix = subprocess.check_output(
        [sys.executable, "-m", "mlx", "--cmake-dir"], text=True
    ).strip()
    root = Path(prefix)
    assert (root / "include/mlx/array.h").is_file()
    assert (root / "share/cmake/MLX/MLXConfig.cmake").is_file()
    assert list((root / "lib").glob("libmlx.*"))


def test_exported_function_preserves_transposed_weights(tmp_path):
    # Once evaluated, the transpose is a captured constant, not a traced op.
    weight = mx.arange(12, dtype=mx.float32).reshape(4, 3).T
    bias = mx.arange(8, dtype=mx.float32)[1::2]
    mx.eval(weight, bias)
    x = mx.ones((2, 3))
    path = str(tmp_path / "linear.mlxfn")
    mx.export_function(path, lambda a: a @ weight + bias, x, metadata="linear")
    imported, metadata = mx.import_function(path, return_metadata=True)
    assert metadata == "linear"
    (result,) = imported(x)
    assert result.tolist() == [[4.0, 15.0, 26.0, 37.0]] * 2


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
