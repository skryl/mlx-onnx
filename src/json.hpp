#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include <nlohmann/json.hpp>

#include "mlx/ir.hpp"

namespace mlx::onnx {

using OrderedJson = nlohmann::ordered_json;

// Shared by language bindings that consume the IR without a JSON round trip.
enum class ConstantFormat { Json, Binary, Metadata };

struct IrCaptureStats {
  double export_function_ms = 0;
  double constants_capture_ms = 0;
  size_t constants_count = 0;
  size_t constant_elements = 0;
};

MLX_API OrderedJson export_ir_payload(
    const IrCaptureFunction& fun,
    const mlx::core::Args& args,
    const mlx::core::Kwargs& kwargs,
    bool shapeless,
    ConstantFormat format = ConstantFormat::Json,
    IrCaptureStats* stats = nullptr);

MLX_API OrderedJson ir_to_onnx_json_payload(
    const OrderedJson& payload,
    int64_t opset,
    const std::string& model_name);

MLX_API OrderedJson ir_compatibility_report_payload(
    const OrderedJson& payload, int64_t opset = 18);

MLX_API OnnxBinaryArtifact build_onnx_binary_artifact_from_stub(
    const OrderedJson& onnx_stub,
    const OnnxBinaryWriteOptions& options);

} // namespace mlx::onnx
