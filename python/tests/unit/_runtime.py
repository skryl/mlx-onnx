"""End-to-end checks for native capture, graph IR conversion and ONNX execution."""

import json

import mlx.core as mx
import mlx_onnx as ir
import numpy as np
import onnx
import onnxruntime as ort


def assert_export(
    tmp_path,
    fun,
    *args,
    feeds=None,
    rtol=1e-5,
    atol=1e-6,
    shapeless=False,
    reference=None,
):
    payload = ir.export_ir(fun, *args, shapeless=shapeless)
    report = ir.export_onnx_compatibility_report(fun, *args, shapeless=shapeless)
    assert report["ready_for_stub_conversion"], report["unsupported_ops"]
    assert report == json.loads(ir.ir_compatibility_report_json(payload))

    direct, converted = tmp_path / "direct.onnx", tmp_path / "converted.onnx"
    ir.export_onnx(direct, fun, *args, shapeless=shapeless)
    ir.ir_to_onnx(converted, json.dumps(payload, allow_nan=False))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    actual_args = feeds if feeds is not None else args
    expected = (reference or fun)(*actual_args)
    if isinstance(expected, mx.array):
        expected = (expected,)
    inputs = {
        item["name"]: np.asarray(arg)
        for item, arg in zip(payload["inputs"], actual_args, strict=True)
    }
    for path in (direct, converted):
        onnx.checker.check_model(path, full_check=True)
        session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        outputs = session.run(None, inputs)
        for expected_value, result in zip(expected, outputs, strict=True):
            reference = np.asarray(expected_value)
            assert result.dtype == reference.dtype
            assert result.shape == reference.shape
            if reference.dtype.kind in "biu":
                np.testing.assert_array_equal(result, reference)
            else:
                np.testing.assert_allclose(result, reference, rtol=rtol, atol=atol)
    return payload
