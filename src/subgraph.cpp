#include "subgraph.hpp"

#include <stdexcept>
#include <utility>

namespace mlx::onnx::detail {

void Subgraph::unsupported(const std::string& reason) const {
  throw std::runtime_error(
      "[ir.lowering] unsupported " + node.op + " " + reason);
}

void Subgraph::check_arity(size_t inputs, size_t outputs) const {
  if (node.inputs.size() != inputs || node.outputs.size() != outputs) {
    unsupported(
        "arity: expected " + std::to_string(inputs) + " inputs and " +
        std::to_string(outputs) + " outputs");
  }
}

const Shape& Subgraph::shape(size_t input) const {
  const auto& name = node.inputs.at(input);
  auto it = context.known_shapes.find(name);
  if (it == context.known_shapes.end()) {
    unsupported("without a known shape for " + name);
  }
  return it->second;
}

const std::string& Subgraph::dtype(size_t input) const {
  const auto& name = node.inputs.at(input);
  auto it = context.known_dtypes.find(name);
  if (it == context.known_dtypes.end()) {
    unsupported("without a known dtype for " + name);
  }
  return it->second;
}

std::string Subgraph::is_inf(
    const std::string& value,
    const std::string& dtype) {
  // IsInf did not accept float16 or bfloat16 until opset 20.
  const bool widen =
      context.opset < 20 && (dtype == "float16" || dtype == "bfloat16");
  return apply("IsInf", {widen ? cast(value, "float32") : value});
}

std::string Subgraph::aux(const std::string& label) {
  return unique_aux_tensor_name(context.used_tensor_names, index, label);
}

std::string Subgraph::constant(
    const std::string& dtype,
    const Shape& shape,
    const OrderedJson& values) {
  const auto name = aux("const_" + std::to_string(context.initializers.size()));
  context.initializers.push_back(onnx_initializer_info(
      OrderedJson::object(
          {{"name", name},
           {"dtype", dtype},
           {"shape", shape},
           {"values", values}})));
  return name;
}

std::string Subgraph::scalar(
    const std::string& dtype,
    const OrderedJson& value) {
  return constant(dtype, {}, value);
}

std::string Subgraph::ints(const std::vector<int64_t>& values) {
  return constant("int64", {static_cast<int64_t>(values.size())}, values);
}

void Subgraph::emit(
    const std::string& op,
    const std::vector<std::string>& inputs,
    const std::vector<std::string>& outputs,
    OrderedJson attributes) {
  const auto name = "node_" + std::to_string(index) + "_" + node.op + "_" +
      std::to_string(nodes.size()) + "_" + op;
  nodes.push_back(
      build_onnx_node_spec(name, op, inputs, outputs, std::move(attributes)));
}

std::string Subgraph::apply(
    const std::string& op,
    const std::vector<std::string>& inputs,
    OrderedJson attributes) {
  const auto out = aux(op + "_" + std::to_string(nodes.size()));
  emit(op, inputs, {out}, std::move(attributes));
  return out;
}

std::string Subgraph::cast(const std::string& input, const std::string& dtype) {
  return apply("Cast", {input}, {{"to", onnx_dtype_symbol(dtype)}});
}

std::string Subgraph::input_as(size_t i, const std::string& target) {
  const auto& name = node.inputs.at(i);
  return dtype(i) == target ? name : cast(name, target);
}

void Subgraph::output(
    const std::string& tensor,
    const Shape& shape,
    const std::string& dtype,
    size_t position) {
  const auto& name = node.outputs.at(position);
  // Replace a private result name in place when it has no other consumers.
  if (!nodes.empty() &&
      nodes.back().at("outputs") == OrderedJson::array({tensor})) {
    nodes.back()["outputs"] = OrderedJson::array({name});
  } else if (tensor != name) {
    emit("Identity", {tensor}, {name});
  }
  context.known_shapes[name] = shape;
  context.known_dtypes[name] = dtype;
}

} // namespace mlx::onnx::detail
