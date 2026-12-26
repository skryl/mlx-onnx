import mlx.core as mx
import pytest
from _runtime import assert_export


@pytest.mark.parametrize("block", [32, 64])
@pytest.mark.parametrize("masks", ["out", "lhs", "rhs", "all"])
@pytest.mark.parametrize("boolean", [True, False])
def test_block_masked_mm(tmp_path, block, masks, boolean):
    n = block + 3
    a = mx.arange(n * (n + 2), dtype=mx.float32).reshape(n, n + 2) % 7 - 2
    b = mx.arange((n + 2) * n, dtype=mx.float32).reshape(n + 2, n) % 5 - 1
    mask = mx.array([[[1.0, 0], [0, -0.5]], [[0.5, 0], [1, 1]]])
    if boolean:
        mask = mask != 0

    def f(x, y, m):
        return mx.block_masked_mm(
            x,
            y,
            block,
            mask_out=m if masks in ("out", "all") else None,
            mask_lhs=m[..., ::-1] if masks in ("lhs", "all") else None,
            mask_rhs=m[..., ::-1, :] if masks in ("rhs", "all") else None,
        )

    batch = mx.stack([a, a + 1])
    assert_export(tmp_path, f, batch, b, mx.ones_like(mask), feeds=(batch, b, mask))


def test_vector_and_matrix_operations(tmp_path):
    def fun(x, y):
        return (
            mx.vecdot(x, y),
            mx.matrix_transpose(y),
            mx.diff(x, axis=1, n=2),
            mx.flip(mx.diff(x, axis=0)),
            mx.positive(x),
            mx.full_like(x, -3),
            mx.astype(x, mx.int32),
            *mx.minmax(y, axis=0),
        )

    a = mx.array([[1.0, 2, -2], [0.25, -3, 0]])
    assert_export(tmp_path, fun, a, -a)


def test_linalg_ops(tmp_path):
    def fun(a):
        return (
            # MLX requires CPU streams for determinant operations.
            mx.linalg.det(a, stream=mx.cpu),
            *mx.linalg.slogdet(a, stream=mx.cpu),
            mx.linalg.diagonal(a),
            mx.linalg.trace(a),
            mx.linalg.vector_norm(a, axis=-1),
            mx.linalg.matrix_norm(a),
        )

    x = mx.array([[2.0, -3, 4], [1, 2, 3], [-4, -3, 2]])
    assert_export(tmp_path, fun, x)


def test_cross_entropy(tmp_path):
    logits = mx.array([[1.2, -3, 2.1], [3.2, 4.5, 0.1]])
    targets = mx.array([1, 2])
    assert_export(tmp_path, mx.fast.cross_entropy, logits, targets)


@pytest.mark.parametrize("length", [5, 8])
def test_spectral_windows_and_frequencies(tmp_path, length):
    def fun(a):
        return (
            a + mx.bartlett(length),
            a + mx.blackman(length),
            a + mx.fft.fftfreq(length),
            a + mx.fft.rfftfreq(length),
        )

    assert_export(tmp_path, fun, mx.array(0.25))


@pytest.mark.parametrize("size", [2, 4, 8])
def test_fixed_size_unique(tmp_path, size):
    def fun(a):
        return mx.unique(
            a, size=size, return_index=True, return_inverse=True, return_counts=True
        )

    x = mx.array([[1, 2, 3, 1], [3, 2, 3, 4]])
    assert_export(tmp_path, fun, x)


@pytest.mark.parametrize("dtype", [mx.int32, mx.uint32, mx.float16, mx.float32])
def test_arange_retains_dtype_from_trace(tmp_path, dtype):
    assert_export(tmp_path, lambda: mx.arange(0, 8, 2, dtype=dtype))


def test_dynamic_slice_and_update_use_runtime_indices(tmp_path):
    def fun(x, update, indices):
        axes = [1, 0]
        return (
            mx.slice(x, indices, axes, (2, 3)),
            mx.slice_update(x, update, indices, axes),
        )

    x = mx.arange(24, dtype=mx.float32).reshape(4, 6)
    update = -mx.ones((2, 3))
    assert_export(
        tmp_path,
        fun,
        x,
        update,
        mx.array([1, 0]),
        feeds=(x, update, mx.array([2, 2])),
    )


def test_dynamic_slice_with_scalar_start(tmp_path):
    def fun(x, update, index):
        return (
            mx.slice(x, index, [-1], [3, 2]),
            mx.slice_update(x, update, index, [0]),
        )

    x = mx.arange(12).reshape(3, 4)
    update = mx.full((1, 4), 99)
    assert_export(tmp_path, fun, x, update, mx.array(0), feeds=(x, update, mx.array(2)))


@pytest.mark.parametrize("mode", ["minimum", "maximum", "add", "multiply"])
def test_scatter_rows_with_repeated_and_negative_indices(tmp_path, mode):
    def fun(x, idx, update):
        return getattr(x.at[idx], mode)(update)

    x = mx.arange(12).reshape(3, 4)
    update = mx.array([[1, 2, 3, 4], [-1, 6, 7, 2], [2, 3, 0, 1]])
    assert_export(tmp_path, fun, x, mx.array([-1, 0, 0]), update)


def test_scatter_nontrivial_windows_and_pairs(tmp_path):
    x = mx.arange(20, dtype=mx.float32).reshape(4, 5)
    assert_export(
        tmp_path,
        lambda a, i: (a.at[i, 1:4].add(2), a.at[i, i].maximum(5), a.at[:, i].add(2)),
        x,
        mx.array([1, 3]),
    )


def test_put_along_axis_unsigned_indices(tmp_path):
    assert_export(
        tmp_path,
        lambda x, i, y: mx.put_along_axis(x, i, y, axis=1),
        mx.ones((2, 4)),
        mx.array([[2], [1]], mx.uint32),
        mx.array([[2.0], [4.0]]),
    )
