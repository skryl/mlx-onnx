#include "detail.hpp"

#include "mlx/array.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

#include <limits>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace mx = mlx::core;
namespace mlx::onnx::detail {
namespace {

using Arrays = std::vector<mx::array>;

mx::array grouped_mm(const Arrays& inputs, mx::Stream stream) {
  const auto& x = inputs.at(0);
  const auto& weights = inputs.at(1);
  const auto& offsets = inputs.at(2);
  const auto groups = weights.shape(0);
  if (groups == 0 || offsets.size() != groups) {
    throw std::invalid_argument(
        "[export_ir] expected one starting offset per group");
  }
  // The first offset is always zero. An upper bound over the other starts
  // maps each row to its group, skipping any consecutive empty groups.
  const auto starts =
      mx::slice(mx::reshape(offsets, {groups}, stream), {1}, {groups}, stream);
  const auto rows = mx::arange(x.shape(0), stream);
  const auto indices = mx::searchsorted(starts, rows, "right", stream);
  const auto batch = mx::take(weights, indices, 0, stream);
  return mx::squeeze(
      mx::matmul(mx::expand_dims(x, 1, stream), batch, stream), 1, stream);
}

mx::array segmented_mm(const Arrays& inputs, mx::Stream stream) {
  const auto& a = inputs.at(0);
  const auto& b = inputs.at(1);
  const auto& segments = inputs.at(2);
  const auto k = mx::arange(a.shape(1), stream);
  const auto bound = [&](int i) {
    auto column = mx::take(segments, i, -1, stream);
    return mx::expand_dims(mx::astype(column, mx::int32, stream), -1, stream);
  };
  const auto mask = mx::logical_and(
      mx::greater_equal(k, bound(0), stream),
      mx::less(k, bound(1), stream),
      stream);
  const auto zero = mx::array(0, a.dtype());
  const auto lhs =
      mx::where(mx::expand_dims(mask, -2, stream), a, zero, stream);
  const auto rhs =
      mx::where(mx::expand_dims(mask, -1, stream), b, zero, stream);
  return mx::matmul(lhs, rhs, stream);
}

// 0.33 registers the scan name "CumLogaddexp" but emits "CumLogAddExp".
// Use serializable pairwise LogAddExp nodes so export does not depend on that
// spelling or on an unstable cumsum(exp(x)) computation.
mx::array
logcumsumexp(mx::array value, const mx::Scan& scan, mx::Stream stream) {
  const auto [mode, axis, reverse, inclusive] = scan.state();
  const auto n = value.shape(axis);
  if (!n)
    return value;
  const auto slice = [&](int lo, int hi) {
    auto start = mx::Shape(value.ndim(), 0);
    auto end = value.shape();
    start[axis] = lo;
    end[axis] = hi;
    return mx::slice(value, start, end, stream);
  };
  const auto combine = [&](const mx::array& edge, const mx::array& rest) {
    return mx::concatenate(
        reverse ? Arrays{rest, edge} : Arrays{edge, rest}, axis, stream);
  };
  if (!inclusive) {
    auto shape = value.shape();
    shape[axis] = 1;
    const auto edge = mx::full(
        shape,
        mx::array(-std::numeric_limits<float>::infinity()),
        value.dtype(),
        stream);
    value =
        n == 1 ? edge : combine(edge, reverse ? slice(1, n) : slice(0, n - 1));
  }
  for (int64_t d = 1; d < n; d *= 2) {
    const auto rest = mx::logaddexp(slice(0, n - d), slice(d, n), stream);
    value = combine(reverse ? slice(n - d, n) : slice(0, d), rest);
  }
  return value;
}

} // namespace

// MLX 0.33's native exporter cannot serialize some built-in primitives.
// Rewrite those nodes before its tracing pass finishes. Rebuild only consumers
// of replaced tensors, preserving shared subgraphs and multi-output ordering.
// This must not call the user's function again or mutate any of its arrays.
Arrays normalize_trace(Arrays outputs) {
  std::unordered_map<uintptr_t, mx::array> replaced;
  std::unordered_set<uintptr_t> seen;
  std::vector<std::pair<const mx::array*, bool>> stack;
  for (const auto& output : outputs)
    stack.emplace_back(&output, false);
  while (!stack.empty()) {
    const auto [ptr, visited] = stack.back();
    stack.pop_back();
    const auto& a = *ptr;
    if (!visited) {
      if (!a.has_primitive() || !seen.insert(a.id()).second)
        continue;
      for (const auto& sibling : a.siblings()) {
        seen.insert(sibling.id());
      }
      stack.emplace_back(&a, true);
      for (const auto& input : a.inputs())
        stack.emplace_back(&input, false);
      continue;
    }
    auto& primitive = a.primitive();
    const std::string_view name = primitive.name();
    const bool rewrite =
        name == "GroupedMM" || name == "SegmentedMM" || name == "CumLogAddExp";
    if (!rewrite && replaced.empty())
      continue;
    Arrays inputs = a.inputs();
    bool changed = false;
    for (auto& input : inputs) {
      if (auto it = replaced.find(input.id()); it != replaced.end()) {
        input = it->second;
        changed = true;
      }
    }
    if (name == "GroupedMM") {
      replaced.emplace(a.id(), grouped_mm(inputs, primitive.stream()));
    } else if (name == "SegmentedMM") {
      replaced.emplace(a.id(), segmented_mm(inputs, primitive.stream()));
    } else if (name == "CumLogAddExp") {
      replaced.emplace(
          a.id(),
          logcumsumexp(
              inputs.at(0),
              static_cast<const mx::Scan&>(primitive),
              primitive.stream()));
    } else if (changed) {
      const auto original = a.outputs();
      std::vector<mx::Shape> shapes;
      std::vector<mx::Dtype> dtypes;
      for (const auto& result : original) {
        shapes.push_back(result.shape());
        dtypes.push_back(result.dtype());
      }
      auto results = mx::array::make_arrays(
          std::move(shapes), dtypes, a.primitive_ptr(), inputs);
      for (size_t i = 0; i < original.size(); ++i) {
        replaced.emplace(original[i].id(), std::move(results[i]));
      }
    }
  }
  for (auto& output : outputs) {
    if (auto it = replaced.find(output.id()); it != replaced.end())
      output = it->second;
  }
  return outputs;
}

} // namespace mlx::onnx::detail
