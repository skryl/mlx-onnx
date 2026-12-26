#include "fp8.hpp"
#include "subgraph.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace mlx::onnx::detail {
namespace {

enum class Mode { Affine, MXFP4, MXFP8, NVFP4 };

struct Format {
  int64_t group;
  int64_t bits;
  Mode mode;
};

Format format(Subgraph& graph) {
  const auto& args = graph.node.arguments;
  if (args.size() < 4 || !args[3].is_boolean()) {
    graph.unsupported("expected group size, bits, mode and a boolean flag");
  }
  const auto group = normalized_integer_scalar(args[0], "group_size");
  const auto bits = normalized_integer_scalar(args[1], "bits");
  const auto code = normalized_integer_scalar(args[2], "mode");
  if (code < 0 || code > 3)
    graph.unsupported("quantization mode");
  const auto mode = static_cast<Mode>(code);
  if (mode == Mode::Affine) {
    if ((group != 32 && group != 64 && group != 128) || bits < 1 || bits > 8 ||
        bits == 7) {
      graph.unsupported("affine group size or bit width");
    }
  } else if (
      group != (mode == Mode::NVFP4 ? 16 : 32) ||
      bits != (mode == Mode::MXFP8 ? 8 : 4)) {
    graph.unsupported("floating point group size or bit width");
  }
  return {group, bits, mode};
}

std::string shifts(Subgraph& graph, int64_t count, int64_t step) {
  Shape positions;
  for (int i = 0; i < count; ++i)
    positions.push_back(i * step);
  return graph.constant("uint32", {count}, positions);
}

// Each group occupies an integral number of little-endian uint32 words. A
// 3-, 5- or 6-bit field can cross a word boundary, so split these into bits
// before packing. Power-of-two widths can be shifted directly.
std::string
pack(Subgraph& graph, std::string codes, int64_t bits, const Shape& shape) {
  auto axis = graph.ints({-1});
  if (32 % bits) {
    auto split = graph.apply(
        "BitShift",
        {graph.apply("Unsqueeze", {codes, axis}), shifts(graph, bits, 1)},
        {{"direction", "RIGHT"}});
    codes = graph.apply("BitwiseAnd", {split, graph.scalar("uint32", 1)});
    bits = 1;
  }
  auto fields = shape;
  fields.push_back(32 / bits);
  codes =
      graph.apply("Reshape", {codes, graph.ints(fields)}, {{"allowzero", 1}});
  auto shifted = graph.apply(
      "BitShift",
      {codes, shifts(graph, 32 / bits, bits)},
      {{"direction", "LEFT"}});
  auto packed = graph.apply(
      "ReduceSum", {graph.cast(shifted, "int64"), axis}, {{"keepdims", 0}});
  return graph.cast(packed, "uint32");
}

void quantize(Subgraph& graph, Format fmt) {
  graph.check_arity(1, 3);
  const auto& dtype = graph.dtype();
  auto shape = graph.shape();
  if (fmt.mode != Mode::Affine || !is_floating_dtype(dtype) ||
      shape.size() < 2 || shape.back() % fmt.group) {
    graph.unsupported("expected an affine matrix with complete groups");
  }
  const auto packed_width = shape.back() / 32 * fmt.bits;
  shape.back() /= fmt.group;
  auto grouped = shape;
  grouped.push_back(fmt.group);
  const auto axis = graph.ints({-1});
  const auto x = graph.apply(
      "Reshape",
      {graph.input_as(0, "float32"), graph.ints(grouped)},
      {{"allowzero", 1}});
  const auto low = graph.apply("ReduceMin", {x, axis});
  const auto high = graph.apply("ReduceMax", {x, axis});
  const auto zero = graph.scalar("float32", 0);
  const auto levels = graph.scalar("float32", (1 << fmt.bits) - 1);
  const auto step =
      graph.apply("Div", {graph.apply("Sub", {high, low}), levels});
  auto scale = graph.apply("Max", {step, graph.scalar("float32", 1e-7)});
  auto bias = low;
  if (fmt.bits != 1) {
    // MLX chooses the endpoint with larger magnitude and makes zero
    // exactly representable when possible.
    const auto use_min = graph.apply(
        "Greater", {graph.apply("Abs", {low}), graph.apply("Abs", {high})});
    const auto edge = graph.apply("Where", {use_min, low, high});
    scale = graph.apply("Where", {use_min, scale, graph.apply("Neg", {scale})});
    const auto q = graph.apply("Round", {graph.apply("Div", {edge, scale})});
    const auto is_zero = graph.apply("Equal", {q, zero});
    scale =
        graph.apply("Where", {is_zero, scale, graph.apply("Div", {edge, q})});
    bias = graph.apply("Where", {is_zero, zero, edge});
  }
  const auto normalized =
      graph.apply("Div", {graph.apply("Sub", {x, bias}), scale});
  const auto clipped =
      graph.apply("Clip", {graph.apply("Round", {normalized}), zero, levels});
  auto word_shape = shape;
  word_shape.back() = packed_width;
  const auto words =
      pack(graph, graph.cast(clipped, "uint32"), fmt.bits, word_shape);
  graph.output(words, word_shape, "uint32");
  const auto store = [&](const std::string& tensor, size_t position) {
    const auto value = graph.apply("Squeeze", {tensor, axis});
    graph.output(
        dtype == "float32" ? value : graph.cast(value, dtype),
        shape,
        dtype,
        position);
  };
  store(scale, 1);
  store(bias, 2);
}

std::string unpack(
    Subgraph& graph,
    const std::string& input,
    int64_t bits,
    const Shape& shape) {
  const int64_t width = 32 % bits == 0 ? bits : 1;
  const auto axis = graph.ints({-1});
  const auto words = graph.apply("Unsqueeze", {input, axis});
  const auto shifted = graph.apply(
      "BitShift",
      {words, shifts(graph, 32 / width, width)},
      {{"direction", "RIGHT"}});
  auto codes = graph.apply(
      "BitwiseAnd", {shifted, graph.scalar("uint32", (1 << width) - 1)});
  if (width == bits) {
    return graph.apply(
        "Reshape", {codes, graph.ints(shape)}, {{"allowzero", 1}});
  }
  auto fields = shape;
  fields.push_back(bits);
  codes =
      graph.apply("Reshape", {codes, graph.ints(fields)}, {{"allowzero", 1}});
  codes = graph.apply(
      "BitShift", {codes, shifts(graph, bits, 1)}, {{"direction", "LEFT"}});
  return graph.apply(
      "ReduceSum", {graph.cast(codes, "int64"), axis}, {{"keepdims", 0}});
}

std::string fp8_table(Subgraph& graph) {
  auto values = OrderedJson::array();
  for (int i = 0; i < 256; ++i) {
    const auto value = fp8_value(i);
    if (std::isnan(value))
      values.push_back("NaN");
    else
      values.push_back(value);
  }
  return graph.constant("float32", {256}, values);
}

std::pair<std::string, Shape> dequantize(
    Subgraph& graph,
    Format fmt,
    size_t first,
    size_t count,
    const std::string& dtype) {
  auto shape = graph.shape(first);
  const auto& scales_shape = graph.shape(first + 1);
  const auto& inputs = graph.node.inputs;
  if (shape.size() < 2 || shape.size() != scales_shape.size() ||
      graph.dtype(first) != "uint32" || !is_floating_dtype(dtype) ||
      !std::equal(shape.begin(), shape.end() - 1, scales_shape.begin()) ||
      shape.back() != scales_shape.back() * (fmt.group * fmt.bits / 32)) {
    graph.unsupported("incompatible packed weights or scales");
  }
  if ((fmt.mode == Mode::Affine &&
       (count != 3 || graph.shape(first + 2) != scales_shape)) ||
      (fmt.mode != Mode::Affine &&
       (count != 2 && (fmt.mode != Mode::NVFP4 || count != 3)))) {
    graph.unsupported("unexpected scale or bias inputs");
  }
  shape.back() = scales_shape.back() * fmt.group;
  auto groups = scales_shape;
  groups.push_back(fmt.group);
  const auto codes = unpack(graph, inputs[first], fmt.bits, groups);
  const auto axis = graph.ints({-1});
  std::string values, scales;
  if (fmt.mode == Mode::Affine) {
    scales = graph.input_as(first + 1, "float32");
    values = graph.cast(codes, "float32");
  } else {
    const auto table = fmt.mode == Mode::MXFP4 ? "" : fp8_table(graph);
    const auto codebook = fmt.bits == 8 ? table
                                        : graph.constant(
                                              "float32",
                                              {16},
                                              {0.0,
                                               0.5,
                                               1.0,
                                               1.5,
                                               2.0,
                                               3.0,
                                               4.0,
                                               6.0,
                                               -0.0,
                                               -0.5,
                                               -1.0,
                                               -1.5,
                                               -2.0,
                                               -3.0,
                                               -4.0,
                                               -6.0});
    values = graph.apply("Gather", {codebook, graph.cast(codes, "int64")});
    if (fmt.mode == Mode::NVFP4) {
      scales =
          graph.apply("Gather", {table, graph.input_as(first + 1, "int64")});
      if (count == 3) {
        const auto factor = graph.apply(
            "Div",
            {graph.input_as(first + 2, "float32"),
             graph.scalar("float32", 448 * 6)});
        scales = graph.apply("Mul", {scales, factor});
      }
    } else {
      const auto encoded = graph.input_as(first + 1, "float32");
      const auto exponent =
          graph.apply("Sub", {encoded, graph.scalar("float32", 127)});
      const auto missing =
          graph.apply("Equal", {encoded, graph.scalar("float32", 255)});
      const auto decoded =
          graph.apply("Pow", {graph.scalar("float32", 2), exponent});
      scales = graph.apply(
          "Where", {missing, graph.scalar("float32", "NaN"), decoded});
    }
  }
  values =
      graph.apply("Mul", {values, graph.apply("Unsqueeze", {scales, axis})});
  if (fmt.mode == Mode::Affine) {
    const auto bias =
        graph.apply("Unsqueeze", {graph.input_as(first + 2, "float32"), axis});
    values = graph.apply("Add", {values, bias});
  }
  values =
      graph.apply("Reshape", {values, graph.ints(shape)}, {{"allowzero", 1}});
  return {dtype == "float32" ? values : graph.cast(values, dtype), shape};
}

void matmul(Subgraph& graph, Format fmt, bool gather) {
  const auto& inputs = graph.node.inputs;
  const auto& args = graph.node.arguments;
  if (graph.node.outputs.size() != 1 || inputs.size() < (gather ? 5 : 3) ||
      args.size() != (gather ? 6 : 4)) {
    graph.unsupported(
        "expected activations, weights, scales and optional biases or indices");
  }
  const auto& dtype = graph.dtype();
  auto [matrix, shape] =
      dequantize(graph, fmt, 1, inputs.size() - (gather ? 3 : 1), dtype);
  if (args[3].get<bool>()) {
    Shape permutation(shape.size());
    std::iota(permutation.begin(), permutation.end(), 0);
    std::iter_swap(permutation.end() - 1, permutation.end() - 2);
    std::iter_swap(shape.end() - 1, shape.end() - 2);
    matrix = graph.apply("Transpose", {matrix}, {{"perm", permutation}});
  }
  graph.context.known_shapes[matrix] = shape;
  graph.context.known_dtypes[matrix] = dtype;
  OrderedJson op = {
      {"op", gather ? "GatherMM" : "Matmul"},
      {"inputs", {inputs[0], matrix}},
      {"outputs", graph.node.outputs},
      {"arguments", OrderedJson::array()}};
  if (gather) {
    op["inputs"].push_back(inputs[inputs.size() - 2]);
    op["inputs"].push_back(inputs.back());
    op["arguments"] = {args[4], args[5]};
  }
  auto nodes = lower_onnx_node_default(op, graph.index, graph.context);
  graph.nodes.insert(
      graph.nodes.end(),
      std::make_move_iterator(nodes.begin()),
      std::make_move_iterator(nodes.end()));
}

} // namespace

bool lower_quantization(Subgraph& graph) {
  const auto& op = graph.node.op;
  if (op == "Quantize") {
    const auto fmt = format(graph);
    if (graph.node.arguments[3].get<bool>()) {
      if (graph.node.outputs.size() != 1 || graph.node.inputs.size() < 2)
        graph.unsupported("dequantize arity");
      const auto& args = graph.node.arguments;
      const auto dtype = args.size() > 4
          ? onnx_effective_dtype(args[4].get<std::string>())
          : fmt.mode == Mode::Affine ? graph.dtype(1)
                                     : "float32";
      const auto [value, shape] =
          dequantize(graph, fmt, 0, graph.node.inputs.size(), dtype);
      graph.output(value, shape, dtype);
    } else {
      quantize(graph, fmt);
    }
  } else if (op == "QuantizedMatmul" || op == "GatherQMM") {
    matmul(graph, format(graph), op == "GatherQMM");
  } else {
    return false;
  }
  return true;
}
} // namespace mlx::onnx::detail
