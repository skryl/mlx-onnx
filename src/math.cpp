#include "subgraph.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <string>

namespace mlx::onnx::detail {
namespace {

std::string
sign_bit(Subgraph& graph, const std::string& x, const std::string& dtype) {
  if (is_floating_dtype(dtype) && graph.context.opset >= 26) {
    const auto bits =
        dtype == "float16" ? "int16" : (dtype == "float32" ? "int32" : "int64");
    auto raw = graph.apply("BitCast", {x}, {{"to", onnx_dtype_symbol(bits)}});
    return graph.apply("Less", {raw, graph.scalar(bits, 0)});
  }
  const auto zero = graph.scalar(dtype, 0);
  const auto negative = graph.apply("Less", {x, zero});
  if (!is_floating_dtype(dtype)) {
    return negative;
  }
  // Before opset 26, distinguish signed zeros via their signed reciprocals.
  const auto reciprocal = graph.apply("Reciprocal", {x});
  const auto negative_zero = graph.apply(
      "And",
      {graph.apply("Equal", {x, zero}),
       graph.apply("Less", {reciprocal, zero})});
  return graph.apply("Or", {negative, negative_zero});
}

void lower_division(Subgraph& graph) {
  const auto& op = graph.node.op;
  graph.check_arity(2, op == "DivMod" ? 2 : 1);
  const auto shape =
      infer_elementwise_output_shape(graph.shape(), graph.shape(1));
  if (!shape) {
    graph.unsupported("input shapes");
  }
  const auto dtype =
      promote_binary_dtype(graph.dtype(), graph.dtype(1)).value();
  const bool floating = is_floating_dtype(dtype);
  if (!floating && !is_integer_dtype(dtype) && dtype != "bool") {
    graph.unsupported("dtype " + dtype);
  }
  const auto compute = floating || dtype == "uint64" ? dtype : "int64";
  const auto a = graph.input_as(0, compute);
  const auto b = graph.input_as(1, compute);
  std::string quotient, remainder;
  if (floating) {
    if (op != "Remainder") {
      quotient = graph.apply("Floor", {graph.apply("Div", {a, b})});
    }
    if (op != "FloorDivide") {
      const auto zero = graph.scalar(compute, 0);
      const auto r = graph.apply("Mod", {a, b}, {{"fmod", 1}});
      const auto different_signs = graph.apply(
          "Xor",
          {graph.apply("Less", {r, zero}), graph.apply("Less", {b, zero})});
      const auto nonzero =
          graph.apply("Not", {graph.apply("Equal", {r, zero})});
      const auto adjust = graph.apply("And", {different_signs, nonzero});
      remainder = graph.apply("Where", {adjust, graph.apply("Add", {r, b}), r});
    }
  } else {
    // Integer Div truncates towards zero. Keep all arithmetic integral, even
    // for values above 2^53, and never pass a zero divisor to a runtime.
    const auto zero = graph.scalar(compute, 0);
    const auto div_zero = graph.apply("Equal", {b, zero});
    const auto safe_b = graph.apply("Add", {b, graph.cast(div_zero, compute)});
    auto dividend = a;
    if (dtype == "int64") {
      // Avoid the machine division trap at INT64_MIN / -1.
      const auto min =
          graph.scalar(compute, std::numeric_limits<int64_t>::min());
      const auto overflow = graph.apply(
          "And",
          {graph.apply("Equal", {a, min}),
           graph.apply("Equal", {b, graph.scalar(compute, -1)})});
      dividend = graph.apply("Where", {overflow, zero, a});
      quotient = graph.apply(
          "Where", {overflow, min, graph.apply("Div", {dividend, safe_b})});
    } else {
      quotient = graph.apply("Div", {dividend, safe_b});
    }
    const auto valid = graph.cast(graph.apply("Not", {div_zero}), compute);
    quotient = graph.apply("Mul", {quotient, valid});
    if (dtype.starts_with("int")) {
      const auto r = graph.apply("Mod", {dividend, safe_b}, {{"fmod", 1}});
      const auto nonzero =
          graph.apply("Not", {graph.apply("Equal", {r, zero})});
      const auto signs = graph.apply(
          "Xor",
          {graph.apply("Less", {a, zero}), graph.apply("Less", {b, zero})});
      const auto adjust =
          graph.cast(graph.apply("And", {nonzero, signs}), compute);
      quotient = graph.apply("Sub", {quotient, adjust});
    }
    if (op != "FloorDivide") {
      remainder = graph.apply("Sub", {a, graph.apply("Mul", {quotient, b})});
    }
  }
  auto result = [&](const std::string& value) {
    return dtype == compute ? value : graph.cast(value, dtype);
  };
  if (op != "Remainder") {
    graph.output(result(quotient), *shape, dtype);
  }
  if (op != "FloorDivide") {
    graph.output(result(remainder), *shape, dtype, op == "DivMod" ? 1 : 0);
  }
}

void lower_log(Subgraph& graph) {
  graph.check_arity(1);
  const auto& x = graph.node.inputs[0];
  const auto& dtype = graph.dtype();
  std::string result;
  if (graph.node.op == "Log1p") {
    const auto one = graph.scalar(dtype, 1);
    const auto sum = graph.apply("Add", {x, one});
    const auto log_sum = graph.apply("Log", {sum});
    // Compensate for the rounding of 1 + x when x is close to zero.
    const auto rounded = graph.apply("Sub", {sum, one});
    const auto scale = graph.apply("Div", {x, rounded});
    const auto corrected = graph.apply("Mul", {log_sum, scale});
    const auto small =
        graph.apply("Where", {graph.apply("Equal", {sum, one}), x, corrected});
    result = graph.apply("Where", {graph.apply("IsInf", {x}), log_sum, small});
  } else {
    const auto& args = graph.node.arguments;
    const auto base = normalized_integer_scalar(args.at(0), "Log base");
    if (base != 0 && base != 1) {
      graph.unsupported("base " + std::to_string(base));
    }
    const auto divisor = graph.scalar(dtype, std::log(base == 0 ? 2.0 : 10.0));
    result = graph.apply("Div", {graph.apply("Log", {x}), divisor});
  }
  graph.output(result, graph.shape(), dtype);
}

void lower_atan2(Subgraph& graph) {
  graph.check_arity(2);
  const auto shape =
      infer_elementwise_output_shape(graph.shape(), graph.shape(1));
  const auto dtype =
      promote_binary_dtype(graph.dtype(), graph.dtype(1)).value();
  if (!shape || !is_floating_dtype(dtype)) {
    graph.unsupported("shape or dtype");
  }
  const auto y = graph.input_as(0, dtype);
  const auto x = graph.input_as(1, dtype);
  const auto zero = graph.scalar(dtype, 0);
  const auto one = graph.scalar(dtype, 1);
  const auto pi = graph.scalar(dtype, std::numbers::pi);
  const auto ax = graph.apply("Abs", {x});
  const auto ay = graph.apply("Abs", {y});
  const auto both_zero = graph.apply(
      "And",
      {graph.apply("Equal", {ax, zero}), graph.apply("Equal", {ay, zero})});
  const auto both_inf = graph.apply(
      "And", {graph.apply("IsInf", {ax}), graph.apply("IsInf", {ay})});
  const auto ratio =
      graph.apply("Where", {both_inf, one, graph.apply("Div", {ay, ax})});
  const auto angle =
      graph.apply("Where", {both_zero, zero, graph.apply("Atan", {ratio})});
  const auto quadrant = graph.apply(
      "Where",
      {sign_bit(graph, x, dtype), graph.apply("Sub", {pi, angle}), angle});
  const auto result = graph.apply(
      "Where",
      {sign_bit(graph, y, dtype), graph.apply("Neg", {quadrant}), quadrant});
  graph.output(result, *shape, dtype);
}

} // namespace

bool lower_math(Subgraph& graph) {
  const auto& op = graph.node.op;
  const auto& args = graph.node.arguments;
  if (op == "FloorDivide" || op == "Remainder" || op == "DivMod") {
    lower_division(graph);
  } else if (op == "SignBit") {
    graph.check_arity(1);
    const auto result = sign_bit(graph, graph.node.inputs[0], graph.dtype());
    graph.output(result, graph.shape(), "bool");
  } else if (op == "ArcTan2") {
    lower_atan2(graph);
  } else if (
      op == "Log1p" || (op == "Log" && !args.empty() && args.at(0) != 2)) {
    lower_log(graph);
  } else {
    return false;
  }
  return true;
}

} // namespace mlx::onnx::detail
