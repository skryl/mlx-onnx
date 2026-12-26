import mlx.core as mx
import pytest
from _runtime import assert_export


def features(*shape):
    count = 1
    for size in shape:
        count *= size
    return mx.sin(mx.arange(count, dtype=mx.float32) * 0.3).reshape(shape)


@pytest.mark.parametrize("config", [{}, {"state_at": 1}, {"intermediate_states": True}])
def test_gated_delta_update(tmp_path, config):
    q = features(1, 3, 2, 8)
    gates = mx.full((1, 3, 2), 0.5)
    beta = mx.full((1, 3, 2), 0.25)
    mask = mx.array([[True, False, True]])

    def f(q, k, v, g, b, m):
        return mx.fast.gated_delta_update(q, k, v, g, b, mask=m, **config)

    assert_export(tmp_path, f, q, -q, q * 0.1, gates, beta, mask)


def test_gated_delta_gradients(tmp_path):
    q = features(1, 3, 2, 8)
    gates = mx.full((1, 3, 2), 0.5)
    beta = mx.full((1, 3, 2), 0.25)

    def loss(*args):
        return mx.sum(mx.fast.gated_delta_update(*args)[0])

    assert_export(
        tmp_path, mx.grad(loss, (0, 1, 2)), q, -q, q * 0.1, gates, beta, atol=2e-5
    )


def test_gated_delta_metal_head_shape(tmp_path):
    # Smaller head shapes always take the unfused path, even on Metal.
    q = features(1, 2, 16, 128) * 0.05
    g = mx.full((1, 2, 16), 0.5)
    assert_export(tmp_path, mx.fast.gated_delta_update, q, -q, q * 2, g, g, atol=2e-5)


@pytest.mark.parametrize("dim", [8, 64])
@pytest.mark.parametrize(
    "config", [{}, {"mask": "causal"}, {"mask": "causal", "window_size": 2}]
)
def test_attention(tmp_path, config, dim):
    x = features(1, 2, 3, dim)

    def f(q, k, v):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=0.35, **config)

    assert_export(tmp_path, f, x, x + 0.5, x - 1)
    assert_export(
        tmp_path,
        mx.grad(lambda *args: mx.sum(f(*args)), (0, 1, 2)),
        x,
        x + 0.5,
        x - 1,
        atol=2e-5,
    )


def test_attention_with_mask_and_sinks(tmp_path):
    def f(q, k, v, m, s):
        return mx.fast.scaled_dot_product_attention(
            q, k, v, scale=0.25, mask=m, sinks=s
        )

    q = features(1, 4, 2, 8)
    k = features(1, 2, 3, 8)
    mask = mx.array([[True, False, True], [False, True, False]])
    assert_export(tmp_path, f, q, k, -k, mask, features(4))


def test_norms_and_gradients(tmp_path):
    x = features(2, 4, 3)
    w = mx.array([1.0, 0.5, 1.2])
    b = mx.array([0.125, 0.5, 0.0])

    def f(x, w, b):
        return (
            mx.fast.layer_norm(x, w, b, 1e-4),
            mx.fast.rms_norm(x, w, 1e-4),
            mx.fast.rms_norm(x, None, 1e-4),
        )

    assert_export(tmp_path, f, x, w, b, atol=2e-5)

    def loss(*args):
        return sum(mx.sum(y) for y in f(*args))

    assert_export(tmp_path, mx.grad(loss, (0, 1, 2)), x, w, b, atol=3e-4)


def test_cross_entropy_gradients(tmp_path):
    x = features(2, 4, 3)
    targets = mx.array([[0, 1, 2, 1], [1, 0, 0, 2]])

    def loss(x, t):
        return mx.sum(mx.fast.cross_entropy(x, t))

    assert_export(tmp_path, mx.grad(loss), x, targets)
