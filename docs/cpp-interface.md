# C++ Interface

The [public header](../include/mlx/ir.hpp) declares the following functions
in `mlx::onnx`. See [the build instructions](../README.md#consuming-from-cmake)
for a C++20 application using MLX 0.33.0.

- `export_ir_json`
- `export_onnx_compatibility_report_json`
- `export_onnx_json`
- `export_onnx`
- `ir_to_onnx_json`
- `ir_to_onnx`
- `ir_compatibility_report_json`
- `build_onnx_binary_artifact_from_onnx_json`
- `write_onnx_binary_artifact_to_path`
- `ir_is_unsupported_error_message`

## Shared types

- `using IrCaptureFunction = std::function<std::vector<mlx::core::array>(const mlx::core::Args&, const mlx::core::Kwargs&)>;`
- `struct OnnxBinaryWriteOptions { bool external_data; std::string external_data_file; int64_t external_data_size_threshold; };`
  The defaults are `external_data=false`, `external_data_file="weights.bin"` and `external_data_size_threshold=1024`.
- `struct OnnxBinaryArtifact { std::string model_bytes; std::string external_data_bytes; bool has_external_data; };`

## Choosing a writer

For a single file, pass the callable and its sample inputs to `export_onnx`.
For repeated conversions, capture the callable once with `export_ir_json`
and pass the resulting string to `ir_compatibility_report_json` and
`ir_to_onnx`. Use the same opset in both calls.

Set `external_data` when you want to move large initializers out of the
protobuf. Set `external_data_file` explicitly if several models share a
directory, since the C++ default is `weights.bin` for every model.
`external_data_size_threshold` is measured in bytes. When writing a
prebuilt artifact, preserve the tensor file name encoded in the model
and keep both files together. The [validation walkthrough](export-and-check.md#write-the-model-and-check-it)
also applies to binary files written by C++.

## Function signatures

- `std::string ir_to_onnx_json(const std::string& ir_json, int64_t opset, const std::string& model_name)`
  Supply the IR JSON, a positive ONNX opset and a nonempty model name.
  Returns ONNX JSON string.

- `std::string ir_to_onnx(const std::string& target_path, const std::string& ir_json, int64_t opset, const std::string& model_name, const OnnxBinaryWriteOptions& options)`
  Same IR/metadata inputs as above plus output path and write options.
  Returns the written ONNX artifact path.

- `std::string ir_compatibility_report_json(const std::string& ir_json, int64_t opset)`
  Returns a JSON report for the requested ONNX opset. The overload without
  `opset` checks opset 18. Unsupported entries in `nodes` include a `reason`.

- `std::string export_ir_json(const IrCaptureFunction& fun, const mlx::core::Args& args, const mlx::core::Kwargs& kwargs, bool shapeless)`
  Supply a callable and concrete positional and keyword inputs.
  `shapeless=true` enables MLX shapeless tracing where supported. ONNX input dimensions remain concrete.
  Returns traced MLX IR JSON string.

- `std::string export_onnx_compatibility_report_json(const IrCaptureFunction& fun, const mlx::core::Args& args, const mlx::core::Kwargs& kwargs, bool shapeless, int64_t opset)`
  Checks the callable directly with metadata-only capture. The overload
  without `opset` checks opset 18. Use the same opset when writing the model.

- `std::string export_onnx_json(const IrCaptureFunction& fun, const mlx::core::Args& args, const mlx::core::Kwargs& kwargs, bool shapeless, int64_t opset, const std::string& model_name)`
  Traces and directly emits ONNX JSON.
  Returns ONNX JSON string.

- `std::string export_onnx(const std::string& target_path, const IrCaptureFunction& fun, const mlx::core::Args& args, const mlx::core::Kwargs& kwargs, bool shapeless, int64_t opset, const std::string& model_name, const OnnxBinaryWriteOptions& options)`
  Same tracing and conversion inputs as above plus output path and write options.
  Returns the written ONNX artifact path.

- `OnnxBinaryArtifact build_onnx_binary_artifact_from_onnx_json(const std::string& onnx_json, const OnnxBinaryWriteOptions& options)`
  Supply the ONNX JSON text and write options.
  Returns `OnnxBinaryArtifact` containing serialized model bytes and optional external tensor bytes.

- `std::string write_onnx_binary_artifact_to_path(const std::string& target_path, const OnnxBinaryArtifact& artifact, const OnnxBinaryWriteOptions& options)`
  Writes a binary ONNX artifact plus optional external tensor file(s) as configured.
  Returns final written ONNX path.

- `bool ir_is_unsupported_error_message(const std::string& message)`
  Returns `true` when `message` represents an unsupported-operator IR export error.
