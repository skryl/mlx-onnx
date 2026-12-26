import mlx.core as mx
import mlx_onnx as ir
import pytest
from _runtime import assert_export


@pytest.mark.parametrize(
    "reverse,inclusive", [(False, True), (False, False), (True, True), (True, False)]
)
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_logcumsumexp(tmp_path, reverse, inclusive, dtype):
    def f(x):
        return mx.logcumsumexp(x, axis=1, reverse=reverse, inclusive=inclusive)

    x = mx.array([[1, 2, 3, 4, -2], [-2000, -1000, 750, 500, 1000]], dtype)
    assert_export(tmp_path, f, x, rtol=1e-3 if dtype == mx.float16 else 1e-5)


@pytest.mark.parametrize("starts", [[0], [0, 2, 2, 4], [0, 0, 0, 4], [0, 1, 5, 5]])
def test_grouped_mm_with_runtime_offsets_and_shared_consumers(tmp_path, starts):
    groups = len(starts)
    a = mx.arange(15, dtype=mx.float32).reshape(5, 3)
    b = mx.arange(groups * 12, dtype=mx.float32).reshape(groups, 3, 4)
    offsets = mx.zeros((groups, 1, 1), dtype=mx.int32)

    def compose(y):
        l, r = mx.split(y, 2, axis=-1)
        return y, r + 1, l, r

    def f(x, weights, indices):
        return compose(mx.grouped_mm(x, weights, indices))

    # MLX only implements the native grouped kernel on CUDA.
    def reference(x, weights, indices):
        start = indices.flatten().tolist()
        end = start[1:] + [x.shape[0]]
        return compose(
            mx.concatenate(
                [
                    x[l:h] @ weights[g]
                    for g, (l, h) in enumerate(zip(start, end, strict=True))
                    if l < h
                ]
            )
        )

    assert_export(
        tmp_path,
        f,
        a,
        b,
        offsets,
        feeds=(a, b, mx.array(starts).reshape(groups, 1, 1)),
        reference=reference,
    )


def test_trace_calls_user_function_once():
    calls = []

    def f(x, *, weights, offsets):
        calls.append(1)
        return mx.grouped_mm(x, weights, offsets)

    payload = ir.export_ir(
        f, mx.ones((5, 3)), weights=mx.ones((2, 3, 4)), offsets=mx.array([0, 3])
    )
    assert len(calls) == 1
    assert [item["name"] for item in payload["keyword_inputs"]] == [
        "offsets",
        "weights",
    ]


@pytest.mark.parametrize("shape", [(4, 2), (2, 2, 2)])
def test_segmented_mm(tmp_path, shape):
    x = mx.arange(24, dtype=mx.float32).reshape(4, 6)
    y = mx.arange(18, dtype=mx.float32).reshape(6, 3)
    ranges = mx.array([[0, 0], [0, 2], [2, 5], [5, 6]], mx.uint32).reshape(shape)
    assert_export(
        tmp_path, mx.segmented_mm, x, y, mx.zeros_like(ranges), feeds=(x, y, ranges)
    )


@pytest.mark.parametrize("dtype", [mx.uint8, mx.int16, mx.uint32, mx.int32, mx.uint64])
def test_contiguous_and_invert(tmp_path, dtype):
    def f(x):
        return mx.contiguous(x.T), mx.bitwise_invert(x)

    assert_export(tmp_path, f, mx.arange(24, dtype=dtype).reshape(2, 12))
