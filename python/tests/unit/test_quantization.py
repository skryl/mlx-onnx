import mlx.core as mx
import pytest
from _runtime import assert_export

MODES = ["nvfp4", "mxfp4", "mxfp8"]
AFFINE_BITS = [1, 2, 3, 4, 5, 6, 8]


def matrix(*shape):
    size = 1
    for dim in shape:
        size *= dim
    return mx.sin(mx.arange(size, dtype=mx.float32).reshape(shape) * 0.41) * 1.12


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
def test_every_fp8_code_and_rounding_boundaries(tmp_path, dtype):
    values = mx.arange(256, dtype=mx.uint8)

    def decode(a):
        return mx.from_fp8(a, dtype=dtype)

    assert_export(tmp_path, decode, values)
    finite = decode(values[:127])
    mid = (finite[:-1] + finite[1:]) * 0.5
    special = mx.array([float("inf"), float("nan"), 0.0, -0.0, -float("inf")], dtype)
    assert_export(tmp_path, mx.to_fp8, mx.concatenate([finite, mid, -mid, special]))


@pytest.mark.parametrize("mode", MODES)
def test_fp_quantization(tmp_path, mode):
    def f(x):
        return mx.quantize(x, mode=mode)

    x = matrix(5, 64)
    assert_export(tmp_path, f, x, feeds=(matrix(5, 64) * 3,))

    def decode(w, s):
        return mx.dequantize(w, s, mode=mode, dtype=mx.float32)

    assert_export(tmp_path, decode, *f(x))


@pytest.mark.parametrize("bits", AFFINE_BITS)
def test_affine_dequantization(tmp_path, bits):
    def decode(w, s, b):
        return mx.dequantize(w, s, b, bits=bits)

    assert_export(tmp_path, decode, *mx.quantize(matrix(3, 128), bits=bits))


@pytest.mark.parametrize("mode", MODES)
def test_qqmm(tmp_path, mode):
    def f(x, q, s):
        return mx.qqmm(x, q, s, mode=mode)

    x = matrix(3, 64)
    q, s = mx.quantize(matrix(4, 64), mode=mode)
    assert_export(tmp_path, f, x, q, s, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("packed", [True, False])
def test_gather_qqmm(tmp_path, mode, packed):
    x = matrix(2, 1, 64)
    w = matrix(3, 4, 64)
    weights = mx.quantize(w, mode=mode) if packed else (w,)

    def f(x, li, ri, *args):
        return mx.gather_qqmm(x, *args, lhs_indices=li, rhs_indices=ri, mode=mode)

    # MLX has no CPU gather_qqmm kernel. Build the equivalent gather on
    # dequantized weights, including the implicit activation quantization.
    def reference(x, li, ri, *args):
        qx = mx.quantize(x, mode=mode)
        qw = args if packed else mx.quantize(args[0], mode=mode)
        a = mx.dequantize(*qx, mode=mode, dtype=x.dtype)
        b = mx.dequantize(*qw, mode=mode, dtype=x.dtype)
        return mx.stack(
            [
                a[lhs] @ b[rhs].T
                for lhs, rhs in zip(li.tolist(), ri.tolist(), strict=True)
            ]
        )

    li = mx.array([0, 1, 0])
    ri = mx.array([2, 0, 1])
    assert_export(
        tmp_path,
        f,
        x,
        li,
        ri,
        *weights,
        feeds=(x, ri % 2, li, *weights),
        reference=reference,
        atol=1e-5,
    )
