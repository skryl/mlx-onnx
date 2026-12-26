import json

import mlx.core as mx
import numpy as np
import pytest

import mlx_onnx as ir
from _runtime import assert_export


def test_bundled_mlx_version():
    assert mx.__version__ == "0.33.0"


def test_flip_unstack_and_inferred_reshape(tmp_path):
    x = mx.arange(24).reshape(2, 3, 4)
    graph = assert_export(
        tmp_path, lambda a: mx.unstack(mx.flip(a).reshape(2, -1)), x
    )
    reshape = next(n for n in graph["nodes"] if n["op"] == "Reshape")
    assert reshape["arguments"] == [[2, -1]]


def test_not_equal_broadcast_and_count_nonzero(tmp_path):
    a = mx.array([[0.0, 2.0, -1.0], [1.0, 0.0, 4.0]])
    b = mx.array([0, 2, 3])
    assert_export(tmp_path, lambda x, y: (x != y, mx.count_nonzero(x, axis=1)), a, b)


def test_extrema_after_argreduce(tmp_path):
    x = mx.array([[0.5, 1.0, 4.0], [0.0, 2.0, 1.0]])
    assert_export(tmp_path, lambda a: mx.minimum(mx.argmax(a, axis=-1), 1), x)


@pytest.mark.parametrize("dtype", [mx.uint8, mx.int8, mx.uint16, mx.int16, mx.uint32])
def test_narrow_integer_extrema(tmp_path, dtype):
    largest = mx.iinfo(dtype).max
    x = mx.array([largest, 1, 2], dtype)
    y = mx.array([largest - 1, 1, 4], dtype)
    assert_export(tmp_path, lambda a, b: (mx.minimum(a, b), mx.maximum(a, b)), x, y)


@pytest.mark.parametrize("mode", ["add", "multiply", "maximum", "minimum", "update"])
def test_slice_update_reductions(tmp_path, mode):
    def update(x, y):
        if mode == "update":
            out = mx.array(x)
            out[::-1, 1:4:2] = y
            return out
        return getattr(x.at[::-1, 1:4:2], mode)(y)

    x = mx.arange(12, dtype=mx.float32).reshape(3, 4)
    y = mx.array([[-1.0, 7.0], [4.0, 3.0], [0.0, 6.0]])
    payload = assert_export(tmp_path, update, x, y)
    node = next(n for n in payload["nodes"] if n["op"] == "SliceUpdate")
    assert len(node["arguments"]) == 4
    node["arguments"][0] = 5
    assert json.loads(ir.ir_compatibility_report_json(payload))["unsupported_ops"] == [
        "SliceUpdate"
    ]


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
def test_nonfinite_and_strided_constants(tmp_path, dtype):
    data = mx.array([0, 8, float("inf"), 9, -float("inf"), 10, float("nan"), 11], dtype)
    weights = data[::2]
    mx.eval(weights)
    graph = assert_export(tmp_path, lambda a: a + weights, mx.ones((4,), dtype))
    assert graph["constants"][0]["values"] == [0.0, "Infinity", "-Infinity", "NaN"]


def test_external_data_validation(tmp_path):
    weights = mx.arange(24, dtype=mx.float32).reshape(6, 4).T
    mx.eval(weights)
    target = tmp_path / "nested" / "model.onnx"
    ir.export_onnx(
        target,
        lambda x: x @ weights,
        mx.ones((1, 4)),
        external_data=True,
        external_data_size_threshold=1,
    )
    assert target.with_suffix(".data").read_bytes() == np.asarray(weights).tobytes()
