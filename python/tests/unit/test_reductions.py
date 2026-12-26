import mlx.core as mx
import numpy as np
import pytest
from _runtime import assert_export


@pytest.mark.parametrize(
    "dtype",
    [
        mx.float16,
        mx.float32,
        mx.bool_,
        mx.int8,
        mx.uint16,
        mx.int32,
        mx.uint32,
        mx.uint64,
    ],
)
@pytest.mark.parametrize(
    "reverse,inclusive", [(False, True), (True, True), (False, False), (True, False)]
)
def test_cumulative_reductions(tmp_path, dtype, reverse, inclusive):
    def f(x):
        reductions = (mx.cummin, mx.cummax, mx.cumprod, mx.cumsum)
        return tuple(
            op(x, axis=-1, reverse=reverse, inclusive=inclusive) for op in reductions
        )

    x = mx.array([[3, 0, 1, 3, 5], [1, 2, 5, 1, 6]], dtype=dtype)
    assert_export(tmp_path, f, x)


@pytest.mark.parametrize(
    "dtype",
    [mx.int8, mx.uint8, mx.int16, mx.uint16, mx.int32, mx.uint32, mx.int64, mx.uint64],
)
def test_integer_selection_and_extrema(tmp_path, dtype):
    def f(x, mask):
        a, b = x[0], x[1]
        return (
            mx.where(mask, a, b),
            mx.minimum(a, b),
            mx.maximum(a, b),
            mx.min(x),
            mx.max(x),
            mx.min(x, axis=0),
            mx.max(x, axis=1),
            mx.argmin(x, axis=0),
            mx.argmax(x, axis=1),
            mx.cummin(x, axis=-1, inclusive=False),
            mx.cummax(x, axis=-1),
            mx.cummax(x, axis=0, reverse=True, inclusive=False),
        )

    limits = mx.iinfo(dtype)
    # Include low words that cross the signed 32-bit boundary, as well as
    # full-width endpoints and ties. Avoid Python's default int32 inference.
    lo, hi = limits.min, limits.max
    word = min(hi, 2**32 - 1)
    x = mx.array(
        np.array(
            [[word - 3, word, word - 1, 1, lo, hi], [0, 10, word, 0, lo + 1, hi]],
            dtype=np.int64 if lo < 0 else np.uint64,
        ),
        dtype,
    )
    assert_export(tmp_path, f, x, mx.array([[True], [False]]))


@pytest.mark.parametrize("length", [1, 5, 8])
def test_prefixes_on_leading_axis(tmp_path, length):
    def f(x):
        return mx.cumprod(x, axis=0), mx.cummin(
            x, axis=0, reverse=True, inclusive=False
        )

    x = mx.arange(-length, length, dtype=mx.float32).reshape(length, 2)
    assert_export(tmp_path, f, x)


def test_cumulative_sum_intermediate_type(tmp_path):
    assert_export(tmp_path, lambda x: mx.cumsum(x) + 2, mx.array([True, False, True]))


def test_shapeless_moments(tmp_path):
    def f(x):
        return mx.mean(x), mx.mean(x, axis=-1), mx.var(x, axis=0)

    payload = assert_export(
        tmp_path, f, mx.arange(10, dtype=mx.float32).reshape(2, 5), shapeless=True
    )
    assert any(n["op"] == "NumberOfElements" for n in payload["nodes"])


def test_logaddexp_infinities(tmp_path):
    x = mx.array([float("inf"), 1, float("-inf"), float("inf"), 100000])
    y = mx.array([1, float("-inf"), float("-inf"), float("inf"), -1])
    assert_export(tmp_path, mx.logaddexp, x, y)


def test_reciprocal_sqrt_preserves_shape_for_softplus_projection(tmp_path):
    # A recurrent time-step projection normalizes before the linear layer.
    # LogAddExp needs the shape of the Gemm result to check broadcasting.
    def f(x, w, b):
        norm = mx.rsqrt(mx.square(x) + 0.05)
        return mx.logaddexp(mx.addmm(b, x * norm, w), 0.0)

    x = mx.array([[0.7, -0.2], [1.0, 3.2]])
    w = mx.arange(6, dtype=mx.float32).reshape(2, 3)
    assert_export(tmp_path, f, x, w, mx.array([1.0, 2.0, 3.0]))


@pytest.mark.parametrize("same", [True, False])
def test_equality_with_nan(tmp_path, same):
    x = mx.array([float("nan"), 1.0])
    y = mx.array([float("nan") if same else 0, 1.0])
    assert_export(tmp_path, lambda a, b: mx.array_equal(a, b, equal_nan=True), x, y)


def test_multiple_depends_outputs(tmp_path):
    x = mx.arange(10)
    assert_export(tmp_path, lambda a: mx.depends([a, a + 1], [a * 2]), x)


@pytest.mark.parametrize("dtype", [mx.float32, mx.int32, mx.bool_])
def test_masked_assignment(tmp_path, dtype):
    def f(x, mask, updates):
        result = mx.array(x)
        result[mask] = updates
        return result

    x = mx.arange(12).reshape(3, 4).astype(dtype)
    updates = mx.array([[-3, 0, -5, -6], [5, 0, 8, 0]], dtype)
    mask = mx.array([True, False, True])
    assert_export(
        tmp_path, f, x, mask, updates, feeds=(x, mx.array([False, True, True]), updates)
    )


def test_masked_scalar_assignment(tmp_path):
    def f(x, mask, scalar):
        result = mx.array(x)
        result[mask] = scalar
        return result

    x = mx.arange(6).reshape(2, 3)
    assert_export(tmp_path, f, x, x > 1, mx.array(27), feeds=(x, x < 2, mx.array(-1)))
