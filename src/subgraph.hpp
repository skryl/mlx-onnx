#pragma once

#include "detail.hpp"

namespace mlx::onnx::detail {

struct ParsedLoweringNode {
  std::string op;
  std::string op_type;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  OrderedJson attributes;
  OrderedJson arguments;
};

std::string unique_aux_tensor_name(
    NameSet& used_tensor_names,
    size_t node_index,
    const std::string& label);
OrderedJson build_onnx_node_spec(
    const std::string& name,
    const std::string& op_type,
    const std::vector<std::string>& inputs,
    const std::vector<std::string>& outputs,
    OrderedJson attributes);
OrderedJson onnx_initializer_info(const OrderedJson& tensor);
std::optional<Shape> infer_elementwise_output_shape(
    const std::optional<Shape>& lhs_shape,
    const std::optional<Shape>& rhs_shape);
std::optional<std::string> promote_binary_dtype(
    const std::optional<std::string>& lhs_dtype,
    const std::optional<std::string>& rhs_dtype);
bool is_floating_dtype(const std::string& dtype);
bool is_integer_dtype(const std::string& dtype);
int64_t normalize_axis(int64_t axis, size_t rank, const std::string& label);
OrderedJson scatter_reduction_attributes(int64_t mode, int64_t opset);

// Build an ONNX subgraph for one MLX primitive. Auxiliary tensors stay local;
// only MLX output names and their inferred metadata flow to subsequent nodes.
class Subgraph {
 public:
  Subgraph(
      const ParsedLoweringNode& node,
      size_t index,
      LoweringContext& context)
      : node(node), index(index), context(context) {}

  const ParsedLoweringNode& node;
  size_t index;
  LoweringContext& context;
  std::vector<OrderedJson> nodes;

  [[noreturn]] void unsupported(const std::string& reason) const;
  void check_arity(size_t inputs, size_t outputs = 1) const;
  const Shape& shape(size_t input = 0) const;
  const std::string& dtype(size_t input = 0) const;
  std::string is_inf(const std::string& value, const std::string& dtype);
  std::string aux(const std::string& label);
  std::string constant(
      const std::string& dtype,
      const Shape& shape,
      const OrderedJson& values);
  std::string scalar(const std::string& dtype, const OrderedJson& value);
  std::string ints(const std::vector<int64_t>& values);
  void emit(
      const std::string& op,
      const std::vector<std::string>& inputs,
      const std::vector<std::string>& outputs,
      OrderedJson attributes = OrderedJson::object());
  std::string apply(
      const std::string& op,
      const std::vector<std::string>& inputs,
      OrderedJson attributes = OrderedJson::object());
  std::string cast(const std::string& input, const std::string& dtype);
  std::string input_as(size_t index, const std::string& dtype);
  void output(
      const std::string& tensor,
      const Shape& shape,
      const std::string& dtype,
      size_t position = 0);
};

void lower_random_bits(Subgraph& graph);
bool lower_reductions(Subgraph& graph);
bool lower_layout(Subgraph& graph);
bool lower_quantization(Subgraph& graph);
bool lower_math(Subgraph& graph);
bool lower_indexing(Subgraph& graph);
bool lower_scatter_or_slice(Subgraph& graph);

} // namespace mlx::onnx::detail
