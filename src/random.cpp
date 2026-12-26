#include "subgraph.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>

namespace mlx::onnx::detail {
namespace {

int64_t element_count(Subgraph& graph, const Shape& shape) {
  int64_t result = 1;
  for (auto dim : shape) {
    if (dim < 0 ||
        (dim && result > std::numeric_limits<int64_t>::max() / dim)) {
      graph.unsupported("shape");
    }
    result *= dim;
  }
  return result;
}

// MLX generates two 32-bit words per counter using Threefry2x32. Keep the key
// as an ONNX tensor so the exported function still depends on its input key.
std::string random_words(Subgraph& graph, int64_t words) {
  const auto key = graph.node.inputs.front();
  const auto left =
      graph.apply("Gather", {key, graph.ints({0})}, {{"axis", -1}});
  const auto right =
      graph.apply("Gather", {key, graph.ints({1})}, {{"axis", -1}});
  const auto parity = graph.scalar("uint32", 0x1BD11BDA);
  const std::array keys{
      left,
      right,
      graph.apply(
          "BitwiseXor", {graph.apply("BitwiseXor", {left, right}), parity})};

  const auto count = (words + 1) / 2;
  const auto zero = graph.scalar("int64", 0);
  const auto limit = graph.scalar("int64", count);
  const auto first =
      graph.apply("Range", {zero, limit, graph.scalar("int64", 1)});
  auto second = graph.apply("Add", {first, limit});
  if (words % 2) {
    const auto tail =
        graph.apply("Equal", {first, graph.scalar("int64", words / 2)});
    second = graph.apply("Where", {tail, zero, second});
  }
  auto x = graph.apply("Add", {graph.cast(first, "uint32"), keys[0]});
  auto y = graph.apply("Add", {graph.cast(second, "uint32"), keys[1]});
  constexpr int rotations[][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};
  for (int i = 0; i < 5; ++i) {
    for (auto r : rotations[i % 2]) {
      x = graph.apply("Add", {x, y});
      const auto hi = graph.apply(
          "BitShift", {y, graph.scalar("uint32", r)}, {{"direction", "LEFT"}});
      const auto lo = graph.apply(
          "BitShift",
          {y, graph.scalar("uint32", 32 - r)},
          {{"direction", "RIGHT"}});
      y = graph.apply("BitwiseXor", {graph.apply("BitwiseOr", {hi, lo}), x});
    }
    x = graph.apply("Add", {x, keys[(i + 1) % 3]});
    y = graph.apply("Add", {y, keys[(i + 2) % 3]});
    y = graph.apply("Add", {y, graph.scalar("uint32", i + 1)});
  }
  return graph.apply("Concat", {x, y}, {{"axis", -1}});
}

} // namespace

void lower_random_bits(Subgraph& graph) {
  graph.check_arity(1);
  const auto& args = graph.node.arguments;
  if (args.size() != 2 || graph.context.opset < 18) {
    graph.unsupported("requires [shape, width] and opset 18 or newer");
  }
  const auto shape = normalize_integer_vector(args[0], "RandomBits shape");
  const auto width = normalized_integer_scalar(args[1], "RandomBits width");
  if (width != 1 && width != 2 && width != 4) {
    graph.unsupported("width " + std::to_string(width));
  }
  const auto dtype = "uint" + std::to_string(width * 8);
  const auto& key_shape = graph.shape();
  if (graph.dtype() != "uint32" || key_shape.empty() || key_shape.back() != 2 ||
      key_shape.size() - 1 > shape.size() ||
      !std::equal(key_shape.begin(), key_shape.end() - 1, shape.begin())) {
    graph.unsupported("expected uint32 key(s) of shape [..., 2]");
  }

  const auto total = element_count(graph, shape);
  if (total == 0) {
    graph.output(
        graph.apply("Expand", {graph.scalar(dtype, 0), graph.ints(shape)}),
        shape,
        dtype);
    return;
  }
  const int64_t batch = element_count(graph, key_shape) / 2;
  const auto size = total / batch;
  const auto per_word = 4 / width;
  const auto words = 1 + (size - 1) / per_word;
  if (words > std::numeric_limits<uint32_t>::max()) {
    graph.unsupported("more than 2^32 - 1 words per key");
  }
  auto bits = random_words(graph, words);
  if (width < 4) {
    // MLX packs subword results in little-endian order.
    Shape shifts;
    for (int i = 0; i < per_word; ++i) {
      shifts.push_back(i * width * 8);
    }
    const auto packed = graph.apply("Unsqueeze", {bits, graph.ints({-1})});
    bits = graph.apply(
        "BitShift",
        {packed, graph.constant("uint32", {per_word}, shifts)},
        {{"direction", "RIGHT"}});
    bits = graph.cast(bits, dtype);
  }
  bits = graph.apply("Reshape", {bits, graph.ints({batch, -1})});
  bits = graph.apply(
      "Slice", {bits, graph.ints({0}), graph.ints({size}), graph.ints({1})});
  graph.output(graph.apply("Reshape", {bits, graph.ints(shape)}), shape, dtype);
}

} // namespace mlx::onnx::detail
