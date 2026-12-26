import json

import mlx.core as mx
import mlx_onnx as ir
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from _runtime import assert_export


@pytest.mark.parametrize("dtype", [mx.int8, mx.int32, mx.int64, mx.float16, mx.float32])
def test_floor_divide_remainder_and_divmod(tmp_path, dtype):
    def fun(a, b):
        return a // b, a % b, *mx.divmod(a, b)

    x = mx.array([[5, -7, -11, 6], [-2, 3, 1, -9]], dtype)
    y = mx.array([-2, 3, -4, 3], dtype)
    assert_export(tmp_path, fun, x, y)


@pytest.mark.parametrize(
    "dtype",
    [mx.int8, mx.uint8, mx.int16, mx.uint16, mx.int32, mx.uint32, mx.int64, mx.uint64],
)
def test_integer_division_including_zero_and_large_values(tmp_path, dtype):
    def fun(a, b):
        return a // b, a % b, *mx.divmod(a, b)

    info = mx.iinfo(dtype)
    signed = info.min < 0
    # Exercise both vector lanes and a scalar tail. In particular, check
    # zero divisors and the signed division that can trap on x86.
    nums = [info.max, 7, 9, info.min, info.min] * 5
    denoms = [3, 2, 0, -1 if signed else 1, 0] * 5
    quotient = [info.max // 3, 3, 0, info.min, 0] * 5
    remainder = [info.max % 3, 1, 9, 0, info.min] * 5
    x = mx.array(np.array(nums, dtype=np.int64 if signed else np.uint64), dtype)
    y = mx.array(denoms, dtype)
    for result, expected in zip(fun(x, y), (quotient, remainder) * 2, strict=True):
        assert result.tolist() == expected
    assert_export(tmp_path, fun, x, y)


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
def test_signbit_preserves_signed_zero_and_infinities(tmp_path, dtype):
    x = mx.array([-float("inf"), -1, -0.0, 0.0, 1, float("inf")], dtype)
    assert_export(tmp_path, mx.signbit, x)


def test_signbit_preserves_negative_nan_with_opset_26(tmp_path):
    if (
        onnx.defs.onnx_opset_version() < 26
        or np.lib.NumpyVersion(ort.__version__) < "1.26.0"
    ):
        pytest.skip("opset 26 BitCast requires a recent ONNX and ONNX Runtime")
    path = tmp_path / "signbit.onnx"
    values = np.array([-np.nan, np.nan, -0.0, 0.0], dtype=np.float32)
    ir.export_onnx(path, mx.signbit, mx.array(values), opset=26)
    onnx.checker.check_model(path, full_check=True)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (result,) = session.run(None, {"A": values})
    np.testing.assert_array_equal(result, np.signbit(values))


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("size", [0, 1, 3, 4, 7, 8])
def test_searchsorted_nan_and_duplicate_values(tmp_path, side, size):
    seq = mx.array([-2.0, 0, 1, 1, 3, 4, float("inf"), float("nan")])[:size]
    values = mx.array([[-4.0, 1, 1.5, 4], [0, 8, float("inf"), float("nan")]])
    assert_export(tmp_path, lambda a, v: mx.searchsorted(a, v, side=side), seq, values)


@pytest.mark.parametrize("dtype", [mx.bool_, mx.int32, mx.uint32, mx.float32])
def test_searchsorted_scalar_and_dynamic_sorter(tmp_path, dtype):
    x = mx.array([1, 3, 0, 1], dtype)
    indices = mx.array([2, 0, 3, 1])
    value = mx.array(1, dtype)
    assert_export(
        tmp_path,
        lambda a, v, i: mx.searchsorted(a, v, side="right", sorter=i),
        x,
        value,
        indices,
        feeds=(x, mx.array(0, dtype), indices),
    )


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", [mx.int32, mx.uint32, mx.float32])
def test_sort_and_stable_indices(tmp_path, axis, dtype):
    x = mx.array([[3, 4, 1, 3], [1, 7, 8, 2], [1, 2, 0, 5]], dtype)
    assert_export(tmp_path, lambda a: (mx.sort(a, axis), mx.argsort(a, axis)), x)


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32, mx.float64])
def test_sort_nan(tmp_path, dtype):
    # MLX only supports float64 computation on CPU.
    with mx.stream(mx.cpu if dtype == mx.float64 else mx.default_device()):
        x = mx.array([3, np.nan, 1, 1, -2, np.inf, -np.inf, np.nan, np.inf], dtype)
        assert_export(tmp_path, lambda a: (mx.sort(a), mx.argsort(a)), x)


def test_partition_prefix_orders_nan_after_positive_infinity(tmp_path):
    x = mx.array([[np.nan, 4, np.inf, 1], [5, 1, -3, 7], [np.nan, 1, np.nan, 0]])

    def route(a):
        indices = mx.argpartition(a, 2, axis=1)[:, :3]
        return mx.sort(mx.take_along_axis(a, indices, axis=1), axis=1)

    assert_export(tmp_path, route, x, reference=lambda a: mx.sort(a, axis=1)[:, :3])


def test_partition_preserves_all_values_and_indices(tmp_path):
    def fun(x):
        return mx.partition(x, 2), mx.argpartition(x, 2)

    x = mx.array([[9, 3, 1, 2, 0, 6], [6, 2, 0, 7, 9, 3]])
    path = tmp_path / "partition.onnx"
    ir.export_onnx(path, fun, x)
    onnx.checker.check_model(path, full_check=True)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    values, order = session.run(None, {"A": np.asarray(x)})
    assert values.shape == order.shape == x.shape
    assert order.dtype == np.uint32
    np.testing.assert_array_equal(np.take_along_axis(np.asarray(x), order, -1), values)
    np.testing.assert_array_equal(values[:, 2], np.asarray(fun(x)[0])[:, 2])
    np.testing.assert_array_equal(np.sort(values), np.sort(np.asarray(x)))


def test_log_variants_and_truncation(tmp_path):
    x = mx.array([1e-7, 0.25, 0.5, 1.0, 3.0])
    assert_export(
        tmp_path,
        lambda a: (mx.log(a), mx.log2(a), mx.log10(a), mx.log1p(a), mx.trunc(a - 1)),
        x,
    )


def test_inverse_trigonometric_and_hyperbolic_ops(tmp_path):
    x = mx.array([-0.75, -0.25, 0.0, 0.25, 0.75])
    assert_export(
        tmp_path,
        lambda a: (
            mx.arccos(a),
            mx.arcsin(a),
            mx.arctan(a),
            mx.tan(a),
            mx.arccosh(a + 2),
            mx.arcsinh(a),
            mx.arctanh(a),
            mx.cosh(a),
            mx.sinh(a),
            mx.sign(a),
            mx.round(a),
            mx.ceil(a),
        ),
        x,
    )


def test_atan2_quadrants_and_signed_zero(tmp_path):
    x = mx.array([1.0, -1.0, 0.0, -0.0, float("inf"), -float("inf")])
    assert_export(tmp_path, mx.arctan2, x[:, None], x[None, :])


def test_boolean_and_isclose_ops(tmp_path):
    x = mx.array([0.0, 2.0, -5.0, float("inf")])
    y = mx.array([1.0, 2.0, 0.0, float("inf")])
    assert_export(
        tmp_path,
        lambda a, b: (mx.logical_xor(a, b), mx.logical_not(a), mx.isclose(a, b)),
        x,
        y,
    )


def test_invalid_searchsorted_arguments_reported():
    payload = ir.export_ir(mx.searchsorted, mx.arange(4), mx.array(1))
    payload["nodes"][-1]["arguments"] = ["neither"]
    report = json.loads(ir.ir_compatibility_report_json(payload))
    assert report["unsupported_ops"] == ["SearchSorted"]
    with pytest.raises(NotImplementedError, match="SearchSorted"):
        ir.ir_to_onnx_json(payload)
