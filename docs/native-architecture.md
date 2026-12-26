# Native architecture

The Python and Ruby bindings use the same C++ graph capture, operator
conversion and binary writer. The public C++ API lives in
[include/mlx/ir.hpp](../include/mlx/ir.hpp). The bindings use the internal
[src/json.hpp](../src/json.hpp) interface when they need an in-memory
payload or capture timings.

```mermaid
flowchart LR
    A[MLX callable] --> T[Normalize and trace]
    T --> I[Graph IR]
    J[Saved IR] --> I
    I --> C[Compatibility report]
    I --> L[Lower to ONNX]
    L --> S[Debug JSON]
    L --> P[Protobuf writer]
    P --> O[ONNX model and optional tensor file]
```

## Capture

The Python extension in `python/src/onnx.cpp` converts positional and
keyword arrays to MLX `Args` and `Kwargs`, calls the function with the GIL
held, and checks the outputs. Both Python extensions use the same
nanobind domain and shared MLX library. The Ruby extension links the
exporter to its existing MLX library. Shared state matters because a
callback can build lazy operations in one extension while another
extension traces them.

`src/export.cpp` calls `mlx::core::export_function`. The callback wraps
the result of the user's function with `normalize_trace` from `src/trace.cpp`.
It walks the graph in dependency order, preserving shared intermediates
and sibling outputs. It expands selected fused kernels using MLX's own
fallbacks and rewrites primitives missing from the MLX serializer. It
does this without calling the user function a second time.

The capture callback records Graph IR version 1. The top-level fields are
`ir_version`, `shapeless`, `inputs`, `keyword_inputs`, `outputs`, `constants`
and `nodes`. Each node records a primitive name in `op`, input and output
tensor names and serialized `arguments`. The capture path resolves
shape-only broadcast operands and preserves signed slice and reshape
arguments. Exported input shapes are concrete even for shapeless traces.

`ConstantFormat` controls how capture handles weights.

| Mode | Use | Representation |
| --- | --- | --- |
| `Json` | Inspect or save the IR | Nested lists in logical tensor order. Nonfinite values use the strings `NaN`, `Infinity` and `-Infinity`. |
| `Binary` | Direct ONNX export | Contiguous little-endian floating-point bytes where possible. Other types use typed values. |
| `Metadata` | Compatibility checks | Tensor names, shapes and dtypes without materializing all the values. |

The optional `IrCaptureStats` records tracing time, constant capture time
and the number of constant tensors and elements.

## Conversion

`src/lowering.cpp` validates the graph and tracks tensor names, shapes,
dtypes and initializers in a `LoweringContext`. It selects a conversion
using `src/mappings.cpp` and the node's arguments. For example, the
convolution flags determine whether to emit `Conv` or `ConvTranspose`.

`src/subgraph.cpp` provides a builder for expansions that use several ONNX
nodes for a single MLX primitive. Each expansion records the shape and
dtype of each result for downstream operations.

| Source file | Responsibilities |
| --- | --- |
| `src/math.cpp` | Division, remainder, signs, logarithms and two-argument arctangent |
| `src/indexing.cpp` | Binary search, ordering, partitions and block mask expansion |
| `src/layout.cpp` | Bit-preserving views and Hadamard transforms |
| `src/quantization.cpp` and `src/fp8.hpp` | Grouped packing, unpacking, scales and floating-point codebooks |
| `src/random.cpp` | Deterministic keyed random bits |
| `src/reductions.cpp` | Scans, element counts and stable log-addition |
| `src/scatter.cpp` | Indexed updates, reductions and dynamic slices |

See [supported operations](supported-mlx-ops.md) for coverage and limits.

## Compatibility

`src/compat.cpp` probes each node with the requested opset using the same
conversion routines. A probe copies only the facts for the node's inputs
and known output constraints. It discards temporary nodes and initializers
and commits inferred output facts on success. A failed probe records its
`reason` and leaves the previous facts intact.

The `webgpu_compat_report_v1` format includes `nodes`, `total_nodes`,
`supported_nodes`, `unsupported_nodes`, `unsupported_ops` and
`ready_for_stub_conversion`. The format name is historical. The check
tests conversion to ONNX. Execution still depends on the target runtime.

## Output and validation

`src/onnx.cpp` serializes the in-memory ONNX representation to protobuf.
`src/io.cpp` writes the model and, when requested, the external tensor
file. The JSON APIs expose intermediate graphs for debugging. Direct
binary export avoids converting the graph to JSON text and back.

The Python bindings translate unsupported conversions into
`NotImplementedError`. Malformed inputs and MLX tracing failures can
raise other exceptions before conversion starts.

For a new primitive, add the mapping or trace rewrite, implement shape
and dtype propagation, and exercise both direct export and saved IR.
`python/tests/unit/_runtime.py` checks both paths using the ONNX checker
and compares ONNX Runtime outputs to MLX. Supply different runtime feeds
to catch accidental constant folding of traced inputs.
