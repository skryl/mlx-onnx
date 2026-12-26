# Supported MLX operations

The exporter targets MLX 0.33.0 and defaults to ONNX opset 18. A single
MLX call can produce several primitives, and a primitive can expand to many
ONNX nodes. Check the actual model with `export_onnx_compatibility_report`
using the intended inputs and opset. Each unsupported node includes a
`reason`. A runtime or execution provider can still lack a kernel for an
otherwise valid ONNX operator and dtype.

## Tensor and math primitives

| MLX graph operations | ONNX implementation |
| --- | --- |
| `Add`, `Subtract`, `Multiply`, `Divide`, `Power`, `Square` | `Add`, `Sub`, `Mul`, `Div`, `Pow` and multiplication by the same operand |
| `Abs`, `Negative`, `Maximum`, `Minimum`, `Sign`, `Ceil`, `Floor`, `Round` | Elementwise arithmetic and rounding |
| `FloorDivide`, `Remainder`, `DivMod` | Integer division with sign correction or floating-point division and remainder. For a zero integer divisor, the quotient is zero and the remainder is the dividend. The minimum signed integer divided by `-1` wraps to the minimum value with zero remainder. `DivMod` returns both results. |
| `SignBit` | Sign and negative-zero detection. Use opset 26 for bit-exact floating-point signs, including negative NaNs. |
| `Exp`, `Expm1`, `Log`, `Log1p`, `LogAddExp`, `LogSumExp` | Exponentials, natural and scaled logarithms, stable log-addition and `ReduceLogSumExp` |
| `Sqrt`, `Erf`, `ErfInv` | Square root, error function and a numerical approximation of the inverse error function |
| `Sin`, `Cos`, `Tan`, `ArcSin`, `ArcCos`, `ArcTan`, `ArcTan2` | Trigonometric operators with quadrant and signed-zero handling for `ArcTan2` |
| `Sinh`, `Cosh`, `Tanh`, `ArcSinh`, `ArcCosh`, `ArcTanh` | Hyperbolic operators |
| `Relu`, `Sigmoid`, `Softmax`, `LayerNorm`, `RoPE` | Activations, normalization and rotary position embeddings |
| `Equal`, `NotEqual`, `Less`, `LessEqual`, `Greater`, `GreaterEqual` | Comparisons, including the MLX equal-NaN flag |
| `LogicalAnd`, `LogicalOr`, `LogicalNot`, `Select` | `And`, `Or`, `Not` and `Where` |
| `BitwiseBinary` | AND, OR, XOR and shifts with sign extension on signed right shifts |
| `AsType`, `View` | Explicit bfloat16 casts preserve rounding through a bfloat16 intermediate from opset 13. Graph inputs, outputs and arithmetic stay in float32 for this dtype. Integer views can change width with aligned last dimensions. Floating-point views require `BitCast` in opset 26. |
| `Copy`, `StopGradient`, `Depends`, `Full` | Forward tensor values, preserving data dependencies needed by the outputs |
| `Arange`, `RandomBits` | Typed sequences and deterministic keyed Threefry bits. Random bits use standard integer operations in opset 18 or newer. |
| `Reduce`, `ArgReduce` | All, any, sum, product, min, max, argmin and argmax, including MLX result dtype promotion |
| `Scan`, `NumberOfElements` | Forward or reverse, inclusive or exclusive prefix reductions and shape products |
| `Hadamard` | Transform stages for supported widths including the 12, 20 and 28 factorizations |

## Layout, indexing and updates

| MLX graph operations | ONNX implementation |
| --- | --- |
| `Reshape`, `Flatten`, `Unflatten` | `Reshape` with inferred dimensions resolved from known shapes |
| `Transpose`, `Squeeze`, `ExpandDims`, `Broadcast` | Axis permutation, singleton dimensions and `Expand` |
| `AsStrided` | Computed offsets and gathers |
| `Concatenate`, `Split`, `Pad` | Concatenation, split sizes or indices, and padding |
| `Gather`, `GatherAxis` | `Gather`, `GatherND` or `GatherElements`, depending on axes and window sizes |
| `Slice`, `DynamicSlice` | Static or runtime starts and axis-specific slicing |
| `SliceUpdate`, `DynamicSliceUpdate`, `Scatter`, `ScatterAxis`, `MaskedScatter` | Scatter, reduction and mask subgraphs. Negative strides and dynamic windows are handled explicitly. |
| `SearchSorted` | Parallel binary searches with left or right insertion, including duplicates, empty sequences and NaNs |
| `Sort`, `ArgSort`, `Partition`, `ArgPartition` | `TopK` and indexed gathers. Indices use `uint32`. A full sort satisfies the partition contract. For an isolated leading `ArgPartition` slice, only the requested prefix is selected. |

## Matrix and convolution primitives

| MLX graph operations | ONNX implementation |
| --- | --- |
| `Matmul`, `AddMM`, `GatherMM` | Matrix products, scaled accumulation and batch selection |
| `BlockMaskedMM` | Boolean or weighted operand and output masks expanded over 32- or 64-element blocks, including partial edge tiles |
| `Convolution`, `ConvolutionTranspose` | `Conv` or `ConvTranspose` with MLX layout conversions |
| `Quantize`, `QuantizedMatmul`, `GatherQMM` | Packed integer operations, scale and bias application, optional indexed weight selection, and matrix multiplication |

Affine quantization supports 1, 2, 3, 4, 5, 6 and 8 bits with group sizes
32, 64 and 128. The floating-point formats are `mxfp4` and `mxfp8` in
groups of 32 and `nvfp4` in groups of 16. Exported graphs use ordinary
ONNX operations and can take packed weights as runtime inputs. The graph
may use more memory than a fused MLX kernel.

## Operations expanded during tracing

The native capture path replaces some primitives before MLX serializes
them. Consequently these names may be absent from the saved graph.

- `GroupedMM` and `SegmentedMM` select rows or ranges from runtime indices.
  Empty groups and segments are supported.
- `QQMatmul` and `GatherQQMM` expand to quantization, dequantization and
  products. `ToFP8` and `FromFP8` use the MLX FP8 codebook.
- `CrossEntropy`, `GatedDeltaUpdate`, `RMSNorm`, `ScaledDotProductAttention`
  and their vector-Jacobian products can use MLX's unfused implementations.
  This path also handles `LayerNormVJP` and fused floating-point quantization.
- `CumLogAddExp` becomes a stable prefix of pairwise log-additions.
  `Contiguous` preserves logical values and `BitwiseInvert` uses XOR.

## Precision and edge cases in 0.33.0.0

- Integer floor division by zero produces a quotient of zero and a remainder equal to the dividend. For the minimum signed integer divided by `-1`, the quotient wraps to the minimum and the remainder is zero. `divmod` returns the same pair.
- When a bfloat16 result is represented in float32, a conversion can still need an intermediate rounding step. Explicit bfloat16 cast round trips preserve this rounding from opset 13 onward.
- A bit reinterpretation preserves the bit pattern, while a numeric cast converts the value. A graph requiring ONNX `BitCast` needs opset 26 and a runtime that implements it. See the [two-opset example](python-interface.md#tracing-a-callable).

## Limits and validation

MLX tracing and ONNX execution are separate stages. Arbitrary custom
kernels, complex-valued FFT graphs and several matrix decompositions
lack a conversion. A callable can also fail during MLX tracing, before
a compatibility report is available. Use a representative input shape
for each export. `shapeless=True` controls MLX tracing and the exported
model still records concrete input dimensions.

See [the native architecture](native-architecture.md) for implementation
files and [the Python tests](../python/tests/unit) for executable examples.

Use the [end-to-end comparison](export-and-check.md) to check a fresh input, inspect runtime metadata and diagnose numerical differences.
