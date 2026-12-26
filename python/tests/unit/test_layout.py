import json

import mlx.core as mx
import mlx_onnx as ir
import numpy as np
import onnx
import pytest
from _runtime import assert_export


@pytest.mark.parametrize(
    "dtype",
    [mx.int8, mx.uint8, mx.int16, mx.uint16, mx.int32, mx.uint32, mx.int64, mx.uint64],
)
def test_little_endian_views(tmp_path, dtype):
    raw = mx.array(
        [[0, 127, 128, 255, 25, 12, 221, 255], [9, 1, 0, 0, 0, 0, 0, 1]], mx.uint8
    )
    assert_export(
        tmp_path, lambda x: (x.view(dtype), x.view(dtype).view(mx.uint8)), raw
    )
    assert_export(
        tmp_path, lambda x: (x.view(mx.uint8), x.view(mx.int8)), raw.view(dtype)
    )


def test_float_views_require_bitcast(tmp_path):
    x = mx.array([[5.5, -0.0, -1.0, float("inf")]], mx.float32)

    def f(x):
        return x.view(mx.int32), x.view(mx.uint8)

    before = ir.export_onnx_compatibility_report(f, x)
    assert before["unsupported_ops"] == ["View"]
    assert "opset 26" in before["nodes"][0]["reason"]
    after = ir.export_onnx_compatibility_report(f, x, opset=26)
    assert after["ready_for_stub_conversion"]
    assert after == json.loads(
        ir.ir_compatibility_report_json(ir.export_ir(f, x), opset=26)
    )
    with pytest.raises((ValueError, RuntimeError), match="opset"):
        ir.export_onnx_compatibility_report(f, x, opset=0)
    path = tmp_path / "views.onnx"
    ir.export_onnx(path, f, x, opset=26)
    onnx.checker.check_model(path, full_check=True)
    from onnx.reference import ReferenceEvaluator

    evaluator = ReferenceEvaluator(str(path))
    for expected, result in zip(
        f(x),
        evaluator.run(None, {evaluator.input_names[0]: np.asarray(x)}),
        strict=True,
    ):
        np.testing.assert_array_equal(result, np.asarray(expected))


@pytest.mark.parametrize("width", [2, 4, 8, 12, 20, 28, 48, 80, 112, 256])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_hadamard_transform(tmp_path, width, dtype):
    x = (mx.arange(2 * width).reshape(2, width) % 7 - 3).astype(dtype)

    def f(x):
        return mx.hadamard_transform(x), mx.hadamard_transform(x, scale=0.5)

    assert_export(tmp_path, f, x, rtol=1e-3 if dtype == mx.float16 else 1e-5)


@pytest.mark.parametrize(
    "dtype", [mx.bool_, mx.int8, mx.uint8, mx.int16, mx.uint16, mx.uint32, mx.uint64]
)
def test_reduction_promotions(tmp_path, dtype):
    x = mx.array([[0, 1, 2, 3], [20, 22, 30, 36]], dtype)
    assert_export(
        tmp_path,
        lambda a: (mx.min(a), mx.max(a), mx.prod(a, axis=-1), mx.sum(a, axis=0)),
        x,
    )


@pytest.mark.parametrize("dtype", [mx.int8, mx.int16, mx.int32, mx.int64])
def test_arithmetic_right_shift_feeds_another_op(tmp_path, dtype):
    data = mx.array([[-127, -2, 47], [99, 34, -48]], dtype)
    count = mx.array([1, 2, 3], dtype)
    assert_export(
        tmp_path, lambda a, b: mx.sum(mx.right_shift(a, b), axis=1), data, count
    )


def test_extrema_across_unsigned_sign_boundary(tmp_path):
    x = mx.array(np.array([[0, 1 << 63], [(1 << 64) - 1, 1]], np.uint64))
    assert_export(tmp_path, lambda a: (mx.min(a, axis=0), mx.max(a, axis=1)), x)
