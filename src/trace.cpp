#include "detail.hpp"
#include "fp8.hpp"

#include "mlx/array.h"
#include "mlx/fast_primitives.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

#include <array>
#include <cmath>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace mx = mlx::core;
namespace mlx::onnx::detail {
namespace {

using Arrays = std::vector<mx::array>;

mx::array from_fp8(const mx::array& x, mx::Dtype dtype, mx::Stream stream) {
  std::array<float, 256> values;
  for (int code = 0; code < values.size(); ++code) {
    values[code] = fp8_value(code);
  }
  const mx::array table(values.begin(), {256}, mx::float32);
  return mx::astype(mx::take(table, x, 0, stream), dtype, stream);
}

mx::array to_fp8(const mx::array& x, mx::Stream stream) {
  // Using midpoints avoids floating point bitcasts on ONNX opsets below 26.
  // At a tie select the even code, exactly as MLX does.
  std::array<float, 126> boundaries;
  for (int i = 0; i < boundaries.size(); ++i) {
    boundaries[i] = (fp8_value(i) + fp8_value(i + 1)) * 0.5f;
  }
  const mx::array midpoints(boundaries.begin(), {126}, mx::float32);
  const auto magnitude = mx::abs(x, stream);
  const auto low = mx::searchsorted(midpoints, magnitude, "left", stream);
  const auto high = mx::searchsorted(midpoints, magnitude, "right", stream);
  const auto odd = mx::bitwise_and(low, mx::array(1, mx::uint32), stream);
  const auto rounded =
      mx::where(mx::astype(odd, mx::bool_, stream), high, low, stream);
  const auto code = mx::where(
      mx::isnan(x, stream), mx::array(127, mx::uint32), rounded, stream);
  const auto sign = mx::multiply(
      mx::astype(mx::signbit(x, stream), mx::uint32, stream),
      mx::array(128, mx::uint32),
      stream);
  return mx::astype(mx::add(code, sign, stream), mx::uint8, stream);
}

std::string mode_name(mx::QuantizationMode mode) {
  using Mode = mx::QuantizationMode;
  switch (mode) {
    case Mode::Mxfp4:
      return "mxfp4";
    case Mode::Mxfp8:
      return "mxfp8";
    case Mode::Nvfp4:
      return "nvfp4";
    case Mode::Affine:
      return "affine";
  }
  throw std::invalid_argument("[export_ir] unknown quantization mode");
}

// The portable MLX implementation builds a graph of arithmetic, lookups and
// bit operations. Selecting the CPU stream here only affects tracing, not the
// device used to run the exported ONNX model.
mx::array
qqmm(const Arrays& inputs, const mx::Primitive& primitive, bool gather) {
  const auto& x = inputs.at(0);
  const auto& w = inputs.at(1);
  const auto metadata = gather ? 4 : 2;
  const bool packed = w.dtype() == mx::uint32;
  const auto global = metadata + (packed ? 1 : 0);
  const bool has_scales = inputs.size() == global + 2;
  if (!has_scales && inputs.size() != global) {
    throw std::invalid_argument("[export_ir] unexpected QQMM input count");
  }
  const auto format = [&] {
    if (gather) {
      const auto [group, bits, mode, lhs_sorted, rhs_sorted] =
          static_cast<const mx::GatherQQMM&>(primitive).state();
      return std::make_tuple(group, bits, mode);
    }
    return static_cast<const mx::QQMatmul&>(primitive).state();
  }();
  const auto [group, bits, quant_mode] = format;
  const auto mode = mode_name(quant_mode);
  const mx::Device cpu(mx::Device::cpu);
  const auto decode = [&](mx::array a, int index) {
    std::optional<mx::array> scale, encoded;
    if (has_scales)
      scale = inputs.at(global + index);
    if (index == 1 && packed) {
      encoded = inputs.at(metadata);
    } else {
      // Accumulation and quantization scales in QQMM are single precision.
      auto parts = mx::quantize(
          mx::astype(a, mx::float32, cpu), group, bits, mode, scale, cpu);
      a = parts.at(0);
      encoded = parts.at(1);
    }
    return mx::dequantize(
        a, *encoded, std::nullopt, group, bits, mode, scale, mx::float32, cpu);
  };
  const auto lhs = decode(x, 0);
  const auto rhs = mx::swapaxes(decode(w, 1), -1, -2, cpu);
  auto result = gather
      ? mx::gather_mm(lhs, rhs, inputs[2], inputs[3], false, cpu)
      : mx::matmul(lhs, rhs, cpu);
  return mx::astype(result, x.dtype(), cpu);
}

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

// For fused MLX kernels, the public vmap transform invokes MLX's own
// unfused implementation. A singleton mapped dimension keeps the original
// shapes and preserves settings (e.g. state_at) absent from the IR state.
bool expand_fused(std::string_view name) {
  return name == "CrossEntropy" || name == "CrossEntropyVJP" ||
      name == "GatedDeltaUpdate" || name == "GatedDeltaUpdateVJP" ||
      name == "RMSNorm" || name == "RMSNormVJP" || name == "LayerNormVJP" ||
      name == "ScaledDotProductAttention" ||
      name == "ScaledDotProductAttentionVJP";
}

Arrays expand_kernel(mx::Primitive& op, const Arrays& inputs) {
  if (std::string_view(op.name()) == "Quantize") {
    const auto [_, group, bits, mode, dequantize] =
        static_cast<const mx::fast::Quantize&>(op).state();
    std::optional<mx::array> global_scale;
    if (inputs.size() == 2) {
      global_scale = inputs[1];
    }
    return mx::quantize(
        inputs.at(0),
        group,
        bits,
        mode_name(mode),
        global_scale,
        mx::Device(mx::Device::cpu));
  }
  if (std::string_view(op.name()) == "GatedDeltaUpdateVJP") {
    if (inputs.size() != 8) {
      throw std::invalid_argument(
          "[export_ir] unexpected GatedDeltaUpdateVJP input count");
    }
    // The fused VJP carries the forward fallback. Differentiate it with
    // respect to its six primals using the two upstream cotangents.
    return op.vjp(
        Arrays(inputs.begin(), inputs.begin() + 6),
        {inputs.at(6), inputs.at(7)},
        {0, 1, 2, 3, 4, 5},
        {});
  }
  Arrays mapped;
  for (const auto& input : inputs) {
    mapped.push_back(mx::expand_dims(input, 0, op.stream()));
  }
  auto [values, axes] = op.vmap(mapped, std::vector<int>(mapped.size(), 0));
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = mx::squeeze(values[i], axes.at(i), op.stream());
  }
  return values;
}

// MLX 0.33's native exporter cannot serialize some built-in primitives.
// Rewrite those nodes before its tracing pass finishes. Rebuild only consumers
// of replaced tensors, preserving shared subgraphs and multi-output ordering.
// This must not call the user's function again or mutate any of its arrays.
Arrays normalize_subgraph(Arrays outputs, const Arrays& boundaries) {
  std::unordered_map<uintptr_t, mx::array> replaced;
  std::unordered_set<uintptr_t> seen;
  for (const auto& input : boundaries)
    seen.insert(input.id());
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
    // FP4/FP8 quantization is fused on Metal/CUDA and decomposed on CPU.
    const bool fused =
        expand_fused(name) || (name == "Quantize" && a.siblings().size() == 1);
    const bool rewrite = fused || name == "Contiguous" ||
        name == "BitwiseInvert" || name == "QQMatmul" || name == "GatherQQMM" ||
        name == "ToFP8" || name == "FromFP8" || name == "GroupedMM" ||
        name == "SegmentedMM" || name == "CumLogAddExp";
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
    if (fused) {
      const auto original = a.outputs();
      auto results = expand_kernel(primitive, inputs);
      if (name == "Quantize") {
        results = normalize_subgraph(std::move(results), inputs);
      }
      // The extra training-only logsumexp is consumed only by the fused
      // attention VJP. MLX's fallback recomputes it during differentiation.
      if (results.size() != original.size() &&
          !(name == "ScaledDotProductAttention" && results.size() == 1 &&
            original.size() == 2)) {
        throw std::runtime_error(
            "[export_ir] unexpected output count in " + std::string(name));
      }
      for (size_t i = 0; i < results.size(); ++i) {
        if (results[i].shape() != original[i].shape() ||
            results[i].dtype() != original[i].dtype()) {
          throw std::runtime_error(
              "[export_ir] incompatible fallback output in " +
              std::string(name));
        }
        replaced.emplace(original[i].id(), std::move(results[i]));
      }
    } else if (name == "QQMatmul" || name == "GatherQQMM") {
      auto product = qqmm(inputs, primitive, name == "GatherQQMM");
      // The expansion itself can contain FP8 conversions. Never traverse
      // the already normalized inputs of a large model a second time.
      replaced.emplace(a.id(), normalize_subgraph({product}, inputs).front());
    } else if (name == "Contiguous") {
      // ONNX tensors have no observable physical layout.
      replaced.emplace(a.id(), mx::copy(inputs.at(0), primitive.stream()));
    } else if (name == "BitwiseInvert") {
      replaced.emplace(
          a.id(),
          mx::bitwise_xor(
              inputs.at(0), mx::array(-1, a.dtype()), primitive.stream()));
    } else if (name == "ToFP8") {
      replaced.emplace(a.id(), to_fp8(inputs.at(0), primitive.stream()));
    } else if (name == "FromFP8") {
      replaced.emplace(
          a.id(), from_fp8(inputs.at(0), a.dtype(), primitive.stream()));
    } else if (name == "GroupedMM") {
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

} // namespace

Arrays normalize_trace(Arrays outputs) {
  return normalize_subgraph(std::move(outputs), {});
}

} // namespace mlx::onnx::detail
