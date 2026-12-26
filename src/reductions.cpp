#include "subgraph.hpp"

#include <limits>

namespace mlx::onnx::detail {
namespace {

// Subtracting the larger argument avoids overflow. If it is infinite, the
// subtraction inf - inf would give NaN even though the result is known.
std::string logaddexp(
    Subgraph& graph,
    const std::string& a,
    const std::string& b,
    const std::string& dtype) {
  const auto maximum = graph.apply("Max", {a, b});
  const auto diff = graph.apply("Abs", {graph.apply("Sub", {a, b})});
  const auto exp = graph.apply("Exp", {graph.apply("Neg", {diff})});
  const auto log =
      graph.apply("Log", {graph.apply("Add", {exp, graph.scalar(dtype, 1)})});
  const auto sum = graph.apply("Add", {maximum, log});
  return graph.apply("Where", {graph.is_inf(maximum, dtype), maximum, sum});
}

enum class Mode { Max, Min, Sum, Prod, LogAddExp };

OrderedJson identity(Mode mode, const std::string& dtype) {
  if (dtype == "bool") {
    return mode != Mode::Max;
  }
  if (mode == Mode::Prod) {
    return 1;
  }
  const bool minimum = mode == Mode::Min;
  if (is_floating_dtype(dtype)) {
    return minimum ? "Infinity" : "-Infinity";
  }
  const bool is_unsigned = dtype.starts_with("uint");
  const auto width = std::stoi(dtype.substr(is_unsigned ? 4 : 3));
  if (is_unsigned) {
    return minimum ? std::numeric_limits<uint64_t>::max() >> (64 - width)
                   : uint64_t{0};
  }
  const auto max = std::numeric_limits<int64_t>::max() >> (64 - width);
  return minimum ? max : -max - 1;
}

void lower_scan(Subgraph& graph) {
  graph.check_arity(1);
  const auto& args = graph.node.arguments;
  if (args.size() != 4 || !args[2].is_boolean() || !args[3].is_boolean()) {
    graph.unsupported("expected [reduce_type, axis, reverse, inclusive]");
  }
  const auto reduce = normalized_integer_scalar(args[0], "Scan reduce_type");
  if (reduce < 0 || reduce > 4) {
    graph.unsupported("reduce_type " + std::to_string(reduce));
  }
  const auto mode = static_cast<Mode>(reduce);
  const auto& shape = graph.shape();
  const auto axis = normalize_axis(
      normalized_integer_scalar(args[1], "Scan axis"),
      shape.size(),
      "Scan axis");
  const bool reverse = args[2], inclusive = args[3];
  const auto& input = graph.dtype();
  const bool boolean = input == "bool";
  if (!boolean && !is_integer_dtype(input) && !is_floating_dtype(input)) {
    graph.unsupported("input dtype " + input);
  }
  if (mode == Mode::LogAddExp && !is_floating_dtype(input)) {
    graph.unsupported("logcumsumexp requires floating point input");
  }
  const std::string dtype = boolean && mode == Mode::Sum ? "int32" : input;
  auto compute = dtype;
  const bool extrema = mode == Mode::Min || mode == Mode::Max;
  if (!(extrema && dtype == "uint32") && is_integer_dtype(dtype) &&
      dtype != "int32" && dtype != "int64" &&
      (dtype != "uint64" || mode == Mode::Sum)) {
    compute = "int64";
  }
  auto value = graph.input_as(0, compute);
  const auto length = shape[axis];
  if (length == 0 || (length == 1 && inclusive)) {
    graph.output(graph.input_as(0, dtype), shape, dtype);
    return;
  }
  const auto axes = graph.ints({axis});
  if (mode == Mode::Sum) {
    auto attrs = OrderedJson::object();
    if (reverse)
      attrs["reverse"] = 1;
    if (!inclusive)
      attrs["exclusive"] = 1;
    value = graph.apply("CumSum", {value, axes}, attrs);
  } else {
    // Combine neighboring prefixes at distances 1, 2, 4, ... . Only O(log n)
    // stages are needed, with no loop subgraphs or triangular n-by-n matrices.
    const auto slice = [&](int64_t start, int64_t stop) {
      return graph.apply(
          "Slice", {value, graph.ints({start}), graph.ints({stop}), axes});
    };
    const auto concat = [&](const std::string& edge, const std::string& rest) {
      std::vector<std::string> pieces{edge, rest};
      if (reverse)
        std::swap(pieces[0], pieces[1]);
      return graph.apply("Concat", pieces, {{"axis", axis}});
    };
    if (!inclusive) {
      auto edge_shape = shape;
      edge_shape[axis] = 1;
      const auto edge = graph.apply(
          "Expand",
          {graph.scalar(compute, identity(mode, dtype)),
           graph.ints(edge_shape)});
      value = length == 1
          ? edge
          : concat(edge, reverse ? slice(1, length) : slice(0, length - 1));
    }
    for (int64_t d = 1; d < length; d *= 2) {
      const auto left = slice(0, length - d);
      const auto right = slice(d, length);
      const auto edge = reverse ? slice(length - d, length) : slice(0, d);
      const auto op = mode == Mode::Max ? (boolean ? "Or" : "Max")
          : mode == Mode::Min           ? (boolean ? "And" : "Min")
                                        : (boolean ? "And" : "Mul");
      std::string rest;
      if (mode == Mode::LogAddExp) {
        rest = logaddexp(graph, left, right, dtype);
      } else if (extrema && dtype == "int64") {
        // Older ORT Min and Max kernels can misorder the low 32 bits.
        const auto take_left =
            graph.apply(mode == Mode::Min ? "Less" : "Greater", {left, right});
        rest = graph.apply("Where", {take_left, left, right});
      } else {
        rest = graph.apply(op, {left, right});
      }
      value = concat(edge, rest);
    }
  }
  graph.output(
      dtype == compute ? value : graph.cast(value, dtype), shape, dtype);
}

void lower_size(Subgraph& graph) {
  graph.check_arity(1);
  const auto& args = graph.node.arguments;
  if (args.size() != 3 || !args[1].is_boolean() || !args[2].is_string()) {
    graph.unsupported("expected [axes, inverted, dtype]");
  }
  auto axes = normalize_integer_vector(args[0], "NumberOfElements axes");
  for (auto& axis : axes) {
    axis = normalize_axis(axis, graph.shape().size(), "NumberOfElements axis");
  }
  const auto dtype = onnx_effective_dtype(args[2].get<std::string>());
  if (!is_integer_dtype(dtype) && !is_floating_dtype(dtype)) {
    graph.unsupported("output dtype " + dtype);
  }
  if (axes.empty()) {
    graph.output(graph.scalar(dtype, 1), {}, dtype);
    return;
  }
  const auto shape = graph.apply("Shape", graph.node.inputs);
  const auto dims = graph.apply("Gather", {shape, graph.ints(axes)});
  auto count = graph.apply("ReduceProd", {dims}, {{"keepdims", 0}});
  if (dtype != "int64")
    count = graph.cast(count, dtype);
  if (args[1].get<bool>()) {
    count = graph.apply("Div", {graph.scalar(dtype, 1), count});
  }
  graph.output(count, {}, dtype);
}

} // namespace

bool lower_reductions(Subgraph& graph) {
  const auto& op = graph.node.op;
  if (op == "NumberOfElements") {
    lower_size(graph);
  } else if (op == "Scan") {
    lower_scan(graph);
  } else if (op == "LogAddExp") {
    graph.check_arity(2);
    const auto shape =
        infer_elementwise_output_shape(graph.shape(), graph.shape(1));
    if (!shape)
      graph.unsupported("incompatible input shapes");
    const auto promoted =
        promote_binary_dtype(graph.dtype(), graph.dtype(1)).value();
    const std::string dtype =
        is_floating_dtype(promoted) ? promoted : "float32";
    const auto result = logaddexp(
        graph, graph.input_as(0, dtype), graph.input_as(1, dtype), dtype);
    graph.output(result, *shape, dtype);
  } else {
    return false;
  }
  return true;
}

} // namespace mlx::onnx::detail
