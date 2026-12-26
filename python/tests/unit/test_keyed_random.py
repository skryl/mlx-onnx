import mlx.core as mx
import numpy as np
import onnx
import onnxruntime as ort
import pytest

import mlx_onnx as ir
from _runtime import assert_export


@pytest.mark.parametrize("shape", [(), (2,), (5,), (3, 4)])
def test_same_key_matches_mlx_for_odd_and_even_counts(tmp_path, shape):
    assert_export(
        tmp_path,
        lambda k: mx.random.uniform(shape=shape, key=k),
        mx.random.key(1),
        feeds=(mx.random.key(987654321),),
        rtol=0,
        atol=0,
    )


def test_key_splitting_and_batched_random(tmp_path):
    def samples(key):
        keys = mx.random.split(key, 3)
        return keys, mx.vmap(lambda k: mx.random.uniform(shape=(5,), key=k))(keys)

    assert_export(
        tmp_path,
        samples,
        mx.random.key(42),
        feeds=(mx.random.key(101),),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("width", [1, 2, 4])
def test_subword_packing_and_partial_words(tmp_path, width):
    key = mx.random.key(31415)
    # Six 32-bit words match MLX split(key, 3). Shorter element widths
    # consume the low bytes first and leave part of the last word unused.
    size = 20 // width + 1
    payload = ir.export_ir(lambda k: mx.random.split(k, 3), key)
    payload["nodes"][0]["arguments"] = [[size], width]
    payload["outputs"][0].update(shape=[size], dtype=f"uint{8 * width}")
    path = tmp_path / "bits.onnx"
    ir.ir_to_onnx(path, payload)
    onnx.checker.check_model(path, full_check=True)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (raw,) = session.run(None, {"A": np.asarray(key)})
    expected = np.asarray(mx.random.split(key, 3)).flatten()
    assert raw.dtype.itemsize == width
    np.testing.assert_array_equal(raw, expected.view(raw.dtype)[:size])
