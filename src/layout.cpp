#include "subgraph.hpp"

#include <bit>
#include <limits>

#include "mlx/backend/common/hadamard.h"

namespace mlx::onnx::detail {
namespace {

int width(Subgraph& graph, const std::string& dtype) {
  if (is_floating_dtype(dtype) || is_integer_dtype(dtype)) {
    for (int bits : {8, 16, 32, 64}) {
      if (dtype.ends_with(std::to_string(bits)))
        return bits;
    }
  }
  graph.unsupported("view dtype " + dtype);
}

// MLX views are little endian and adjust the final dimension when changing
// element size. ONNX BitCast is restricted to equal-width types.
void lower_view(Subgraph& graph) {
  graph.check_arity(1);
  const auto& args = graph.node.arguments;
  if (args.size() != 1 || !args[0].is_string()) {
    graph.unsupported("expected a destination dtype");
  }
  const auto& input = graph.dtype();
  const auto target = canonical_dtype(args[0].get<std::string>());
  const auto src_bits = width(graph, input);
  const auto dst_bits = width(graph, target);
  auto shape = graph.shape();
  if (src_bits != dst_bits && shape.empty()) {
    graph.unsupported("resizing scalar");
  }
  if ((is_floating_dtype(input) || is_floating_dtype(target)) &&
      (graph.context.opset < 26 || target == "bfloat16")) {
    graph.unsupported(
        "floating point views require opset 26 and a native ONNX dtype");
  }
  const auto src_unsigned = "uint" + std::to_string(src_bits);
  const auto dst_unsigned = "uint" + std::to_string(dst_bits);
  auto bits = is_floating_dtype(input)
      ? graph.apply(
            "BitCast",
            graph.node.inputs,
            {{"to", onnx_dtype_symbol(src_unsigned)}})
      : graph.input_as(0, src_unsigned);
  if (src_bits > dst_bits) {
    const int64_t ratio = src_bits / dst_bits;
    Shape shifts;
    for (int i = 0; i < ratio; ++i)
      shifts.push_back(i * dst_bits);
    // ONNX Runtime before 1.32 lacks a uint16 BitShift kernel.
    const auto shift_type = src_bits == 16 ? "uint32" : src_unsigned;
    if (src_bits == 16) {
      bits = graph.cast(bits, shift_type);
    }
    const auto words = graph.apply("Unsqueeze", {bits, graph.ints({-1})});
    const auto bytes = graph.apply(
        "BitShift",
        {words, graph.constant(shift_type, {ratio}, shifts)},
        {{"direction", "RIGHT"}});
    shape.back() *= ratio;
    bits = graph.apply(
        "Reshape",
        {graph.cast(bytes, dst_unsigned), graph.ints(shape)},
        {{"allowzero", 1}});
  } else if (dst_bits > src_bits) {
    const int64_t ratio = dst_bits / src_bits;
    if (shape.back() % ratio)
      graph.unsupported("misaligned last dimension");
    shape.back() /= ratio;
    auto parts = shape;
    parts.push_back(ratio);
    const auto words =
        graph.apply("Reshape", {bits, graph.ints(parts)}, {{"allowzero", 1}});
    Shape shifts;
    for (int i = 0; i < ratio; ++i)
      shifts.push_back(i * src_bits);
    const auto shifted = graph.apply(
        "BitShift",
        {graph.cast(words, "uint64"),
         graph.constant("uint64", {ratio}, shifts)},
        {{"direction", "LEFT"}});
    // Some runtimes accumulate int64 reductions in double. Combine the
    // disjoint words bitwise so that all 64 bits survive a round trip.
    const auto part = [&](int index) {
      return graph.apply(
          "Gather", {shifted, graph.scalar("int64", index)}, {{"axis", -1}});
    };
    auto packed = part(0);
    for (int i = 1; i < ratio; ++i) {
      packed = graph.apply("BitwiseOr", {packed, part(i)});
    }
    bits = graph.cast(packed, dst_unsigned);
  }
  if (is_floating_dtype(target)) {
    bits = graph.apply("BitCast", {bits}, {{"to", onnx_dtype_symbol(target)}});
  } else if (target != dst_unsigned) {
    bits = graph.cast(bits, target);
  }
  graph.output(bits, shape, target);
}

void lower_hadamard(Subgraph& graph) {
  graph.check_arity(1);
  const auto& shape = graph.shape();
  const auto& dtype = graph.dtype();
  const auto& args = graph.node.arguments;
  if (shape.empty() || shape.back() < 1 ||
      shape.back() > std::numeric_limits<int>::max() ||
      !is_floating_dtype(dtype) || args.size() != 1 ||
      !json_is_numeric(args[0])) {
    graph.unsupported("expected a nonempty input and a scale");
  }
  const auto [n, m] = core::decompose_hadamard(static_cast<int>(shape.back()));
  if (!std::has_single_bit(static_cast<unsigned>(n))) {
    graph.unsupported(
        "last dimension must be m * 2^k with m = 1, 12, 20 or 28");
  }
  auto value = graph.input_as(0, "float32");
  // Factor the transform into butterfly stages, using only a small fixed
  // matrix for MLX's non-power-of-two factors.
  for (int step = 1; step < n; step *= 2) {
    const auto pair =
        graph.apply("Reshape", {value, graph.ints({-1, 2, step})});
    const auto left = graph.aux("left"), right = graph.aux("right");
    graph.emit(
        "Split", {pair, graph.ints({1, 1})}, {left, right}, {{"axis", 1}});
    const auto sum = graph.apply("Add", {left, right});
    const auto diff = graph.apply("Sub", {left, right});
    value = graph.apply("Concat", {sum, diff}, {{"axis", 1}});
  }
  if (m != 1) {
    auto signs = OrderedJson::array();
    const auto pattern = core::hadamard_matrices().at(m);
    for (const auto ch : pattern) {
      if (ch == '+' || ch == '-')
        signs.push_back(ch == '+' ? 1 : -1);
    }
    const auto matrix = graph.constant("float32", {m, m}, signs);
    value = graph.apply("Reshape", {value, graph.ints({-1, m, n})});
    value = graph.apply("MatMul", {matrix, value});
  }
  value = graph.apply("Reshape", {value, graph.ints(shape)});
  value = graph.apply("Mul", {value, graph.scalar("float32", args[0])});
  graph.output(
      dtype == "float32" ? value : graph.cast(value, dtype), shape, dtype);
}

} // namespace

bool lower_layout(Subgraph& graph) {
  if (graph.node.op == "View") {
    lower_view(graph);
  } else if (graph.node.op == "Hadamard") {
    lower_hadamard(graph);
  } else {
    return false;
  }
  return true;
}

} // namespace mlx::onnx::detail
