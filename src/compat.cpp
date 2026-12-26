#include "detail.hpp"

#include <exception>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

namespace mlx::onnx::detail {

namespace {

template <typename Map>
void copy_facts(const Map& source, Map& target, const OrderedJson& tensors) {
  for (const auto& name : tensors) {
    if (auto it = source.find(name.get_ref<const std::string&>());
        it != source.end()) {
      target.insert_or_assign(it->first, it->second);
    }
  }
}

} // namespace

OrderedJson ir_compatibility_report_payload_impl(
    const OrderedJson& payload,
    int64_t opset) {
  if (opset <= 0) {
    throw std::invalid_argument("[ir.compat] opset must be positive");
  }
  auto probe_used_tensor_names = collect_payload_tensor_names(payload);
  auto probe_known_shapes = collect_known_tensor_shapes(payload);
  auto probe_known_dtypes = collect_known_tensor_dtypes(payload);

  OrderedJson node_support = OrderedJson::array();
  size_t unsupported_nodes = 0;
  std::set<std::string> unsupported_ops;

  const auto& source_nodes = payload.at("nodes");
  for (size_t index = 0; index < source_nodes.size(); ++index) {
    const auto& node = source_nodes.at(index);
    const auto op = node.at("op").get<std::string>();

    bool supported = false;
    std::optional<std::string> mapped;
    std::string reason;

    try {
      // Only node inputs and declared output constraints can be read by the
      // lowering. Keep auxiliary metadata and initializers local instead of
      // copying every previous tensor for each node in a large model.
      auto trial_initializers = OrderedJson::array();
      ShapeMap trial_known_shapes;
      DtypeMap trial_known_dtypes;
      for (const auto* key : {"inputs", "outputs"}) {
        copy_facts(probe_known_shapes, trial_known_shapes, node.at(key));
        copy_facts(probe_known_dtypes, trial_known_dtypes, node.at(key));
      }
      LoweringContext trial_lowering{
          trial_initializers,
          probe_used_tensor_names,
          trial_known_shapes,
          trial_known_dtypes,
          opset,
          &source_nodes};

      auto lowered = lower_onnx_node_default(node, index, trial_lowering);
      if (!lowered.empty() && lowered.front().contains("op_type") &&
          lowered.front().at("op_type").is_string()) {
        mapped = lowered.front().at("op_type").get<std::string>();
      } else {
        mapped = onnx_op_type_for_node(node, false, &trial_known_shapes);
      }

      // Commit only successful output facts. Failed probes must not leak
      // partially inferred information to downstream nodes.
      copy_facts(trial_known_shapes, probe_known_shapes, node.at("outputs"));
      copy_facts(trial_known_dtypes, probe_known_dtypes, node.at("outputs"));
      supported = true;
    } catch (const std::exception& error) {
      reason = error.what();
      try {
        mapped = onnx_op_type_for_node(node, false, &probe_known_shapes);
      } catch (const std::exception&) {
        mapped = std::nullopt;
      }
    }

    OrderedJson entry = OrderedJson::object();
    entry["index"] = index;
    entry["op"] = op;
    entry["supported"] = supported;
    if (mapped.has_value()) {
      entry["onnx_op_type"] = mapped.value();
    } else {
      entry["onnx_op_type"] = nullptr;
    }
    if (!supported)
      entry["reason"] = std::move(reason);
    node_support.push_back(std::move(entry));

    if (!supported) {
      ++unsupported_nodes;
      unsupported_ops.insert(op);
    }
  }

  int64_t ir_version = kGraphIrVersion;
  if (payload.contains("ir_version")) {
    const auto& value = payload.at("ir_version");
    if (value.is_number_integer()) {
      ir_version = value.get<int64_t>();
    } else if (value.is_number_unsigned()) {
      const auto raw = value.get<uint64_t>();
      if (raw <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        ir_version = static_cast<int64_t>(raw);
      }
    }
  }

  OrderedJson unsupported_ops_json = OrderedJson::array();
  for (const auto& unsupported_op : unsupported_ops) {
    unsupported_ops_json.push_back(unsupported_op);
  }

  OrderedJson report = OrderedJson::object();
  report["format"] = "webgpu_compat_report_v1";
  report["ir_version"] = ir_version;
  report["total_nodes"] = source_nodes.size();
  report["supported_nodes"] = source_nodes.size() - unsupported_nodes;
  report["unsupported_nodes"] = unsupported_nodes;
  report["unsupported_ops"] = std::move(unsupported_ops_json);
  report["ready_for_stub_conversion"] = unsupported_nodes == 0;
  report["nodes"] = std::move(node_support);
  return report;
}

} // namespace mlx::onnx::detail
