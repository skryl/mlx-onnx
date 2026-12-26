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
        reference=reference if mx.default_device() == mx.cpu else None,
        atol=1e-5,
    )


@pytest.mark.parametrize("bits", AFFINE_BITS)
@pytest.mark.parametrize("group", [32, 64, 128])
def test_affine_quantize(tmp_path, bits, group):
    def f(x):
        return mx.quantize(x, bits=bits, group_size=group)

    zeros = mx.zeros((1, 128))
    x = mx.concatenate([matrix(2, 128), zeros, zeros - 2.0, zeros + 2.0], axis=0)
    assert_export(tmp_path, f, x)


@pytest.mark.parametrize(
    "mode,bits", [("affine", b) for b in AFFINE_BITS] + [(m, None) for m in MODES]
)
@pytest.mark.parametrize("transpose", [True, False])
def test_quantized_matmul(tmp_path, mode, bits, transpose):
    def f(x, *parts):
        return mx.quantized_matmul(x, *parts, bits=bits, mode=mode, transpose=transpose)

    # The Metal vector-matrix kernel handles K in tiles of 32.
    rows = 32 if mode == "mxfp8" and not transpose else 5
    w = matrix(rows, 64)
    q = mx.quantize(w, bits=bits, mode=mode)
    x = matrix(2, 64 if transpose else rows)
    assert_export(tmp_path, f, x, *q, rtol=1e-4, atol=1e-5)


def test_mxfp8_matmul_partial_tile(tmp_path):
    def f(x, w, scales):
        return mx.quantized_matmul(x, w, scales, mode="mxfp8", transpose=False)

    # For K < 32 the MLX 0.33 Metal kernel can return NaNs for finite
    # inputs. Check the exported operation against the dense product.
    def reference(x, w, scales):
        return x @ mx.dequantize(w, scales, mode="mxfp8", dtype=x.dtype)

    x = matrix(2, 5)
    q = mx.quantize(matrix(5, 64), mode="mxfp8")
    assert_export(
        tmp_path,
        f,
        x,
        *q,
        reference=reference if mx.default_device() == mx.gpu else None,
        rtol=1e-4,
        atol=1e-5,
    )


@pytest.mark.parametrize("mode", ["affine", *MODES])
def test_gather_qmm(tmp_path, mode):
    def f(x, li, ri, *weights):
        return mx.gather_qmm(x, *weights, lhs_indices=li, rhs_indices=ri, mode=mode)

    x = matrix(3, 2, 64)
    q = mx.quantize(matrix(2, 4, 64), mode=mode)
    li = mx.array([1, 2, 0])
    ri = mx.array([0, 1, 1])
    assert_export(
        tmp_path, f, x, li, ri, *q, feeds=(x, ri, li % 2, *q), atol=1e-5, rtol=1e-4
    )


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
def test_affine_quantizer_feeds_matmul(tmp_path, dtype):
    def f(x, w):
        return mx.quantized_matmul(
            x, *mx.quantize(w, group_size=32, bits=4), group_size=32, bits=4
        )

    x = matrix(2, 64).astype(dtype)
    w = matrix(5, 64).astype(dtype)
    atol = 0.01 if dtype == mx.float16 else 1e-5
    assert_export(tmp_path, f, x, w, atol=atol, rtol=atol)


def test_quantized_layer_with_captured_weights(tmp_path):
    from mlx import nn

    model = nn.QuantizedLinear(64, 16, bits=4)
    mx.eval(model.parameters())
    assert_export(tmp_path, model, matrix(3, 2, 64), rtol=1e-4, atol=1e-5)
