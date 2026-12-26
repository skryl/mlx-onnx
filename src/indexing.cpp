#include "subgraph.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <unordered_map>

namespace mlx::onnx::detail {
namespace {

void lower_block_masked_mm(Subgraph& graph) {
  // MLX has already broadcast the inputs, including any default all-true
  // operand mask. Three inputs means output only, four means operands only.
  const auto& inputs = graph.node.inputs;
  const auto& args = graph.node.arguments;
  if (inputs.size() < 3 || inputs.size() > 5 ||
      graph.node.outputs.size() != 1 || args.size() != 1 ||
      (args[0] != 32 && args[0] != 64)) {
    graph.unsupported("expected block size 32 or 64 and one to three masks");
  }
  const int64_t block = args[0].get<int64_t>();
  const auto& a = graph.shape();
  const auto& b = graph.shape(1);
  const auto rank = a.size();
  const auto& dtype = graph.dtype();
  if (rank < 2 || rank != b.size() ||
      !std::equal(a.begin(), a.end() - 2, b.begin()) ||
      a.back() != b[rank - 2] || !is_floating_dtype(dtype) ||
      dtype != graph.dtype(1)) {
    graph.unsupported("incompatible matrix shapes or dtypes");
  }

  // Gather a tile for each row and column. The last tile can be partial.
  std::unordered_map<int64_t, std::string> indices;
  const auto tiles = [&](int64_t length) {
    auto [it, added] = indices.try_emplace(length);
    if (added) {
      auto range = graph.apply(
          "Range",
          {graph.scalar("int64", 0),
           graph.scalar("int64", length),
           graph.scalar("int64", 1)});
      it->second = graph.apply("Div", {range, graph.scalar("int64", block)});
    }
    return it->second;
  };
  const auto masked = [&](const std::string& x, const Shape& shape, size_t i) {
    auto mask = inputs[i];
    auto expected = shape;
    for (auto axis : {rank - 2, rank - 1}) {
      auto length = shape[axis];
      if (length < 0)
        graph.unsupported("unknown matrix dimensions");
      expected[axis] = length / block + (length % block != 0);
      mask = graph.apply("Gather", {mask, tiles(length)}, {{"axis", axis}});
    }
    if (graph.shape(i) != expected ||
        (graph.dtype(i) != "bool" && graph.dtype(i) != dtype)) {
      graph.unsupported("incompatible block mask shape or dtype");
    }
    return graph.dtype(i) == "bool"
        ? graph.apply("Where", {mask, x, graph.scalar(dtype, 0)})
        : graph.apply("Mul", {mask, x});
  };
  const auto n = inputs.size();
  const auto lhs = n >= 4 ? masked(inputs[0], a, n - 2) : inputs[0];
  const auto rhs = n >= 4 ? masked(inputs[1], b, n - 1) : inputs[1];
  auto shape = a;
  shape.back() = b.back();
  auto result = graph.apply("MatMul", {lhs, rhs});
  if (n != 4)
    result = masked(result, shape, 2);
  graph.output(result, shape, dtype);
}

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
  std::string keys = source, nan, infinity;
  if (is_floating_dtype(dtype)) {
    const auto compute = dtype == "float16" ? "float32" : dtype;
    keys = graph.input_as(0, compute);
    nan = graph.apply("IsNaN", {keys});
    infinity = graph.scalar(compute, "Infinity");
    keys = graph.apply("Where", {nan, infinity, keys});
  } else if (dtype == "uint64") {
    // Flipping the top bit makes unsigned ordering match signed ordering.
    const auto high = graph.scalar(dtype, uint64_t{1} << 63);
    keys = graph.cast(graph.apply("BitwiseXor", {source, high}), "int64");
  } else {
    keys = graph.input_as(0, "int64");
  }
  const auto k = graph.ints({shape[axis]});
  const auto select = [&](const std::string& values) {
    const auto index = graph.aux("order");
    graph.emit(
        "TopK",
        {values, k},
        {graph.aux("sorted"), index},
        {{"axis", axis}, {"largest", 0}, {"sorted", prefix ? 0 : 1}});
    return index;
  };
  auto order = select(keys);
  if (!nan.empty()) {
    // MLX places NaNs strictly after +infinity. TopK breaks ties by source
    // index, so a stable second pass separates the two without losing bits.
    const auto zero = graph.scalar("float32", 0);
    const auto one = graph.scalar("float32", 1);
    const auto flags = graph.apply("Where", {nan, one, zero});
    const auto selected =
        graph.apply("GatherElements", {flags, order}, {{"axis", axis}});
    if (prefix) {
      // When any selected value is NaN, all finite values fit in k. Reselect
      // by category to include any +infinities left outside the prefix.
      const auto high = graph.apply("Equal", {keys, infinity});
      const auto category =
          graph.apply("Add", {flags, graph.apply("Where", {high, one, zero})});
      const auto any_nan = graph.context.opset >= 18
          ? graph.apply("ReduceMax", {selected, graph.ints({axis})})
          : graph.apply("ReduceMax", {selected}, {{"axes", {axis}}});
      order = graph.apply(
          "Where",
          {graph.apply("Greater", {any_nan, zero}), select(category), order});
    } else {
      order = graph.apply(
          "GatherElements", {order, select(selected)}, {{"axis", axis}});
    }
  }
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
  if (op == "BlockMaskedMM") {
    lower_block_masked_mm(graph);
  } else if (op == "SearchSorted") {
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
