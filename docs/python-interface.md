# Python interface

Follow [the installation steps](../README.md#install-from-source) and use
`import mlx_onnx as mxonnx`. The package provides its own build of MLX 0.33.0.

For a complete first export, follow [Export an MLX model and compare its predictions](export-and-check.md). The guide covers installation, the compatibility report, an independent input and external weights.

## Pick an export path

| Goal | API |
| --- | --- |
| Write a model directly from an MLX callable | `export_onnx` |
| Check several opsets against the same trace | `export_ir` followed by `ir_compatibility_report_json` |
| Save a trace for later conversion | `export_ir_json` followed by `ir_to_onnx` |
| Inspect converted nodes and initializer metadata | `export_onnx_json` or `ir_to_onnx_json` |

The JSON representations are intended for inspection and interchange. Use the binary writer for an ONNX Runtime session.

## Tracing a callable

Pass positional and keyword `mlx.core.array` objects to the trace APIs.
A single tuple supplies positional arguments, a dictionary supplies
keyword arguments, and a tuple followed by a dictionary supplies both.
The callable must return one array or a tuple or list of arrays.

The following example checks one trace at two opsets, then converts the
same graph to ONNX.

```python
import json

import mlx.core as mx
import mlx_onnx as mxonnx

x = mx.array([1.0, -0.0])
graph = mxonnx.export_ir(lambda a: mx.view(a, mx.int32), x)
for opset in (18, 26):
    report = json.loads(mxonnx.ir_compatibility_report_json(graph, opset=opset))
    for node in report["nodes"]:
        if not node["supported"]:
            print(opset, node["op"], node["reason"])

mxonnx.ir_to_onnx("bits.onnx", graph, opset=26)
```

The floating-point view needs `BitCast`, introduced in opset 26.
The default opset for conversion and compatibility is 18. Pass the same
opset to both. `shapeless=True` enables MLX shapeless tracing where
supported. The exported ONNX model still uses concrete input shapes.

## API reference

| Function | Result |
| --- | --- |
| `export_ir(fun, *args, shapeless=False, **kwargs)` | Graph IR as a dictionary |
| `export_ir_json(fun, *args, shapeless=False, **kwargs)` | Graph IR as JSON text |
| `export_onnx_compatibility_report(fun, *args, shapeless=False, opset=18, **kwargs)` | Compatibility report as a dictionary |
| `export_onnx_json(fun, *args, shapeless=False, opset=18, model_name="mlx_graph", **kwargs)` | ONNX debug representation as JSON text |
| `export_onnx(target_path, fun, *args, shapeless=False, opset=18, model_name="mlx_graph", external_data=False, external_data_file=None, external_data_size_threshold=1024, **kwargs)` | Path of the written ONNX file |
| `ir_compatibility_report_json(ir_source, *, opset=18)` | Compatibility report as JSON text |
| `ir_to_onnx_json(ir_source, *, opset=18, model_name="mlx_graph")` | ONNX debug representation as JSON text |
| `ir_to_onnx(target_path, ir_source, *, opset=18, model_name="mlx_graph", external_data=False, external_data_file=None, external_data_size_threshold=1024)` | Path of the written ONNX file |

`ir_source` accepts an in-memory graph, a tuple or list container, JSON text
or a filesystem path. For external tensor storage, set `external_data=True`.
The size threshold is in bytes and the default sidecar name is `<stem>.data`.
Keep both files together when moving the model.

Inspect `ready_for_stub_conversion`, `unsupported_ops` and the individual
`nodes` in the report. A successful report means the graph can be lowered.
Check the written model with `onnx.checker.check_model(path, full_check=True)`
and test it on the intended execution provider.
