import mlx.core as mx
import mlx_onnx as ir
import pytest
from _contract_harness import nodes, stub
from _op_cases import build_case
from _op_harness import run_case
from _runtime import assert_export


def test_as_type_mlx_to_onnx_and_parity():
    run_case("AsType")


def test_as_type_lowers_to_cast_with_expected_to_attribute():
    case = build_case("AsType")
    onnx_stub = stub(case.payload, model_name="contract_as_type")
    cast_nodes = [node for node in nodes(onnx_stub) if node["op_type"] == "Cast"]
    assert len(cast_nodes) == 1
    assert cast_nodes[0]["attributes"] == {"to": "FLOAT16"}


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32, mx.float64, mx.int32])
def test_bfloat16_cast_rounds_before_float32_computation(tmp_path, dtype):
    # Include both halfway cases for round-to-nearest-even and integers
    # that lose precision. The exported graph still uses float32 for math.
    def forward(a):
        b = a.astype(mx.bfloat16).astype(mx.float32)
        return b, b * 2 + 1

    with mx.stream(mx.cpu if dtype == mx.float64 else mx.default_device()):
        x = mx.array([1.00390625, 1.01171875, -0.999, 257.0, -1133.0], dtype)
        assert_export(tmp_path, forward, x, rtol=0, atol=0)


def test_bfloat16_cast_requires_opset_13(tmp_path):
    x = mx.array([1.01])

    def forward(a):
        return a.astype(mx.bfloat16)

    before = ir.export_onnx_compatibility_report(forward, x, opset=12)
    assert before["unsupported_ops"] == ["AsType"]
    assert "opset 13" in before["nodes"][0]["reason"]
    assert ir.export_onnx_compatibility_report(forward, x, opset=13)[
        "ready_for_stub_conversion"
    ]
    # Keep the default graph interface accessible to float32-only consumers.
    assert_export(
        tmp_path, forward, x, reference=lambda a: forward(a).astype(mx.float32)
    )
