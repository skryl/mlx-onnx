#include "subgraph.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>

namespace mlx::onnx::detail {
namespace {

void lower_searchsorted(Subgraph& graph) {
  graph.check_arity(2);
  const auto& args = graph.node.arguments;
  if (args.size() != 1 || !args[0].is_boolean() || graph.shape().size() != 1 ||
      graph.shape()[0] < 0) {
    graph.unsupported("expected a 1-D sequence and a boolean right flag");
  }
  const auto right = args.at(0).get<bool>();
  const auto n = graph.shape()[0];
  const auto dtype =
      promote_binary_dtype(graph.dtype(), graph.dtype(1)).value();
  const auto compute = dtype == "bool" ? "int32" : dtype;
  const auto sequence = graph.input_as(0, compute);
  const auto values = graph.input_as(1, compute);
  auto position = graph.scalar("int64", 0);

  if (n == 0) {
    position =
        graph.apply("Expand", {position, graph.apply("Shape", {values})});
  } else {
    // Binary search over every query in parallel. Intermediate tensors scale
    // with the number of queries, never the product of both input sizes.
    const auto limit = graph.scalar("int64", n - 1);
    const bool floating = is_floating_dtype(compute);
    const auto value_nan = floating ? graph.apply("IsNaN", {values}) : "";
    for (int64_t step = std::bit_floor(static_cast<uint64_t>(n)); step;
         step /= 2) {
      const auto probe =
          graph.apply("Add", {position, graph.scalar("int64", step - 1)});
      const auto index = graph.apply("Min", {probe, limit});
      const auto pivot = graph.apply("Gather", {sequence, index});
      auto below = right ? graph.apply("Less", {values, pivot})
                         : graph.apply("Less", {pivot, values});
      if (floating) {
        // MLX sorts NaNs after all other numbers, including +infinity.
        const auto pivot_nan = graph.apply("IsNaN", {pivot});
        const auto ordered_nan = graph.apply(
            "And",
            {right ? pivot_nan : value_nan,
             graph.apply("Not", {right ? value_nan : pivot_nan})});
        below = graph.apply("Or", {below, ordered_nan});
      }
      if (right) {
        below = graph.apply("Not", {below});
      }
      const auto advance = graph.apply(
          "And", {below, graph.apply("LessOrEqual", {probe, limit})});
      position = graph.apply(
          "Where",
          {advance,
           graph.apply("Add", {position, graph.scalar("int64", step)}),
           position});
    }
  }
  graph.output(graph.cast(position, "uint32"), graph.shape(1), "uint32");
}

// Top-k routing only reads the leading partition. Truncating it is safe
// when every consumer slices that exact prefix and it is not a graph output.
bool only_partition_prefix(const Subgraph& graph, int64_t axis, int64_t k) {
  if (!graph.context.source_nodes) {
    return false;
  }
  const auto& name = graph.node.outputs.front();
  bool found = false;
  for (const auto& consumer : *graph.context.source_nodes) {
    const auto& inputs = consumer.at("inputs");
    if (std::find(inputs.begin(), inputs.end(), name) == inputs.end()) {
      continue;
    }
    if (consumer.at("op") != "Slice" || !consumer.contains("arguments")) {
      return false;
    }
    const auto& args = consumer.at("arguments");
    if (args.size() != 3 || args[0].size() <= axis || args[1].size() <= axis ||
        args[2].size() <= axis || args[0][axis] != 0 || args[1][axis] != k ||
        args[2][axis] != 1) {
      return false;
    }
    found = true;
  }
  return found;
}

void lower_sort(Subgraph& graph) {
  graph.check_arity(1);
  const auto& op = graph.node.op;
  const auto& args = graph.node.arguments;
  const bool partition = op == "Partition" || op == "ArgPartition";
  const bool indices = op == "ArgSort" || op == "ArgPartition";
  if (args.size() != (partition ? 2 : 1)) {
    graph.unsupported("arguments " + args.dump());
  }
  Shape shape = graph.shape();
  const auto axis = normalize_axis(
      normalized_integer_scalar(args.back(), op + " axis"),
      shape.size(),
      op + " axis");
  const auto n = shape[axis];
  if (n < 0) {
    graph.unsupported("unknown axis length");
  }
  bool prefix = false;
  if (partition) {
    const auto kth = normalized_integer_scalar(args.at(0), op + " kth");
    if (kth < 0 || kth >= n) {
      graph.unsupported("kth " + std::to_string(kth));
    }
    // A full sort satisfies the partition contract and preserves the tail.
    // Earlier hand-written routing graphs explicitly declared a shorter output.
    auto it = graph.context.known_shapes.find(graph.node.outputs[0]);
    if (op == "ArgPartition") {
      prefix = it == graph.context.known_shapes.end()
          ? only_partition_prefix(graph, axis, kth + 1)
          : it->second.size() == shape.size() && it->second[axis] == kth + 1 &&
              kth + 1 < n;
      if (prefix) {
        shape[axis] = kth + 1;
      }
    }
  }

  const auto& dtype = graph.dtype();
  const auto& source = graph.node.inputs.at(0);
  if (n == 0) {
    graph.output(
        indices ? graph.cast(source, "uint32") : source,
        shape,
        indices ? "uint32" : dtype);
    return;
  }
  std::string keys = source;
  if (is_floating_dtype(dtype)) {
    const auto compute = dtype == "float16" ? "float32" : dtype;
    keys = graph.input_as(0, compute);
    const auto nan = graph.apply("IsNaN", {keys});
    keys = graph.apply("Where", {nan, graph.scalar(compute, "Infinity"), keys});
  } else if (dtype == "uint64") {
    // Flipping the top bit makes unsigned ordering match signed ordering.
    const auto high = graph.scalar(dtype, uint64_t{1} << 63);
    keys = graph.cast(graph.apply("BitwiseXor", {source, high}), "int64");
  } else {
    keys = graph.input_as(0, "int64");
  }
  const auto order = graph.aux("order");
  graph.emit(
      "TopK",
      {keys, graph.ints({shape[axis]})},
      {graph.aux("sorted"), order},
      {{"axis", axis}, {"largest", 0}, {"sorted", prefix ? 0 : 1}});
  if (indices) {
    graph.output(graph.cast(order, "uint32"), shape, "uint32");
  } else {
    graph.output(
        graph.apply("GatherElements", {source, order}, {{"axis", axis}}),
        shape,
        dtype);
  }
}

} // namespace

bool lower_indexing(Subgraph& graph) {
  const auto& op = graph.node.op;
  if (op == "SearchSorted") {
    lower_searchsorted(graph);
  } else if (
      op == "Sort" || op == "ArgSort" || op == "Partition" ||
      op == "ArgPartition") {
    lower_sort(graph);
  } else {
    return false;
  }
  return true;
}

} // namespace mlx::onnx::detail
