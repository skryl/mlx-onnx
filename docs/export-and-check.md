# Export an MLX model and compare its predictions

This walkthrough uses `mlx-onnx` 0.33.0.0 with its bundled MLX 0.33.0 runtime. You will capture a function once, check the graph at opset 18 and run the exported model with a different input. Changing the input helps catch a trace that accidentally recorded a sample as a constant.

## Choose an installation

Use a fresh virtual environment. This distribution supplies the `mlx` modules, native library and SDK. Installing a second copy of MLX into the same environment can leave the Python modules and shared library out of sync.

| Starting point | Installation |
| --- | --- |
| Source checkout, Python 3.11 or newer | Follow [the source build instructions](../README.md#install-from-source). Build from the checkout with `python -m pip install .`. |
| Release archive, Python 3.11 or newer | Install `mlx_onnx-0.33.0.0.tar.gz` with pip. The build needs the same compiler, CMake and platform libraries as a checkout. |
| CPython 3.14 on Apple silicon, macOS 15 or newer | Install the matching `cp314-cp314-macosx_15_0_arm64.whl` file with pip. |
| Ruby application | Use the [Ruby binding](https://github.com/skryl/mlx-ruby) and `MLX::ONNX`. Python is only needed here for the independent ONNX comparison. |

The checker and execution provider are separate dependencies. Install them in the environment where you will run the comparison.

```sh
python -m pip install numpy 'onnx>=1.21' 'onnxruntime>=1.26'
python -m mlx --version
python -c 'import mlx_onnx as exporter; print(exporter.__version__)'
```

The first command that prints a version should report `0.33.0`. The exporter should report `0.33.0.0`.

## Capture and inspect

Put the Python blocks below into the same script. Explicit inputs become graph inputs. The evaluated arrays closed over by `predict` become constants.

```python
import json

import mlx.core as mx
import mlx_onnx as exporter
import numpy as np
import onnx
import onnxruntime as ort

mx.set_default_device(mx.cpu)
weights = mx.array([[2.0, 0.0], [0.0, 0.5]])
bias = mx.array([0.25, -1.0])
mx.eval(weights, bias)

def predict(x):
    return x @ weights + bias

opset = 18
sample = mx.zeros((2, 2), dtype=mx.float32)
graph = exporter.export_ir(predict, sample)
report = json.loads(exporter.ir_compatibility_report_json(graph, opset=opset))

if not report["ready_for_stub_conversion"]:
    for node in report["nodes"]:
        if not node["supported"]:
            print(node["op"], node["reason"])
    raise RuntimeError("Resolve the unsupported operations before exporting")
```

The report describes conversion at the selected opset. For unsupported operations, check the [operator reference](supported-mlx-ops.md). For example, a floating-point bit reinterpretation needs `BitCast` at opset 26. Pick an opset your deployment runtime accepts and use the same value for both the report and the binary writer.

## Write the model and check it

```python
path = "affine.onnx"
exporter.ir_to_onnx(path, graph, opset=opset, model_name="affine")
onnx.checker.check_model(path, full_check=True)

session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
input_spec, = session.get_inputs()
values = np.array([[1.0, 2.0], [-1.0, 3.0]], dtype=np.float32)
actual, = session.run(None, {input_spec.name: values})
expected = np.asarray(predict(mx.array(values)))

assert actual.shape == expected.shape
assert actual.dtype == expected.dtype
np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
print(actual.tolist())
```

The expected result is `[[2.25, 0.0], [-1.75, 0.5]]`. The checker validates graph structure and types. The final comparison evaluates the arithmetic on new input values. For multiple outputs, compare every output in the order returned by the traced callable.

## Store large weights separately

The direct writer avoids the intermediate JSON representation. The default threshold of 1,024 bytes keeps small shape tensors in the model. This example sets it to zero to exercise external storage with a tiny model. That also moves the shape for the broadcast addition into the data file. Load the external data before shape inference so the checker and ONNX Runtime can read it.

```python
exporter.export_onnx(
    "affine_external.onnx",
    predict,
    sample,
    opset=opset,
    external_data=True,
    external_data_file="affine_external.data",
    external_data_size_threshold=0,
)
external = onnx.load("affine_external.onnx", load_external_data=True)
onnx.checker.check_model(external, full_check=True)
external_session = ort.InferenceSession(
    external.SerializeToString(), providers=["CPUExecutionProvider"]
)
external_input, = external_session.get_inputs()
result, = external_session.run(None, {external_input.name: values})
np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)
```

Move the `.onnx` file and its tensor file together. The model stores a relative reference to the tensor file. For large models, keep the default threshold or choose one larger than the shape tensors. Then pass the model path to the checker and ONNX Runtime so they can find the weights without first loading them all into a single protobuf. Serializing the entire model in memory, as above, is only suitable for small models.

## Diagnose a mismatch

| Symptom | Next step |
| --- | --- |
| Tracing raises before a report appears | Run the callable with the sample arrays in MLX. Check argument order, keyword arguments and return types. |
| The report lists an unsupported primitive | Read the node's `reason`. Try a supported decomposition or a compatible opset, then check the same graph again. |
| The checker passes but the runtime rejects the input | Inspect `session.get_inputs()` for the actual names, dtypes and dimensions. Exports retain concrete input shapes even with `shapeless=True`. |
| Model outputs differ only with optimization enabled | Compare with `SessionOptions.graph_optimization_level` set to `GraphOptimizationLevel.ORT_DISABLE_ALL`. Keep the inputs, runtime version and execution provider fixed. |
| Reduced-precision predictions drift | Compare each output with MLX on the same input. Check casts and rounding before adjusting tolerances. A matching top token alone cannot establish logit equality. |
| A GPU is present but a comparison uses CPU | The MLX device and ONNX Runtime provider are independent. This walkthrough explicitly selects CPU for both. Check `mx.device_info(mx.gpu)` when a GPU is available and inspect `session.get_providers()`. |

See the [Python API](python-interface.md), [C++ API](cpp-interface.md) and [native architecture](native-architecture.md) for other ways to capture and convert a graph.
