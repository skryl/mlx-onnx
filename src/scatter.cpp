#include "subgraph.hpp"

#include <algorithm>
#include <set>
#include <utility>

namespace mlx::onnx::detail {
namespace {

Shape parse_axes(Subgraph& graph, const OrderedJson& value) {
  Shape axes = normalize_integer_vector(value, graph.node.op + " axes");
  std::set<int64_t> seen;
  for (auto& axis : axes) {
    axis = normalize_axis(axis, graph.shape().size(), graph.node.op);
    if (!seen.insert(axis).second) {
      graph.unsupported("repeated axis");
    }
  }
  return axes;
}

void check_window(Subgraph& graph, const Shape& window) {
  const auto& shape = graph.shape();
  if (window.size() != shape.size()) {
    graph.unsupported("update rank");
  }
  for (size_t i = 0; i < window.size(); ++i) {
    if (window[i] < 0 || window[i] > shape[i]) {
      graph.unsupported("window outside the input shape");
    }
  }
}

// MLX updates a window per index. ScatterND can copy complete trailing
// dimensions directly, so only build coordinates up to the last partial axis.
void scatter_windows(
    Subgraph& graph,
    const std::vector<std::string>& starts,
    const Shape& batch,
    size_t update_index,
    const OrderedJson& attrs) {
  const auto& shape = graph.shape();
  const auto& update_shape = graph.shape(update_index);
  if (update_shape.size() != batch.size() + shape.size() ||
      !std::equal(batch.begin(), batch.end(), update_shape.begin())) {
    graph.unsupported("updates must have index dimensions followed by a slice");
  }
  Shape window(update_shape.begin() + batch.size(), update_shape.end());
  check_window(graph, window);
  size_t depth = shape.size();
  while (depth && starts[depth - 1].empty() &&
         window[depth - 1] == shape[depth - 1]) {
    --depth;
  }
  if (depth == 0) {
    graph.unsupported("empty index axes");
  }
  // Drop size-one dimensions of each window to keep row and point updates
  // cheap.
  Shape outer = batch;
  Shape squeeze;
  for (size_t axis = 0; axis < depth; ++axis) {
    if (window[axis] == 1) {
      squeeze.push_back(batch.size() + axis);
    } else {
      outer.push_back(window[axis]);
    }
  }
  auto updates = graph.input_as(update_index, graph.dtype());
  if (!squeeze.empty()) {
    updates = graph.apply("Squeeze", {updates, graph.ints(squeeze)});
  }
  const auto expand_to = outer.size() == batch.size() ? "" : graph.ints(outer);
  const auto append_axis = graph.ints({-1});
  Shape added_axes;
  for (size_t i = batch.size(); i < outer.size(); ++i) {
    added_axes.push_back(i);
  }
  const auto new_axes = added_axes.empty() ? "" : graph.ints(added_axes);
  size_t next_axis = batch.size();
  std::vector<std::string> coords;
  for (size_t axis = 0; axis < depth; ++axis) {
    auto coordinate = starts[axis];
    if (coordinate.empty()) {
      coordinate = graph.scalar("int64", 0);
    } else if (!new_axes.empty()) {
      coordinate = graph.apply("Unsqueeze", {coordinate, new_axes});
    }
    if (window[axis] != 1) {
      Shape offset_shape(outer.size(), 1);
      offset_shape[next_axis++] = window[axis];
      const auto range = graph.apply(
          "Range",
          {graph.scalar("int64", 0),
           graph.scalar("int64", window[axis]),
           graph.scalar("int64", 1)});
      const auto offset = graph.apply(
          "Reshape", {range, graph.ints(offset_shape)}, {{"allowzero", 1}});
      coordinate = graph.apply("Add", {coordinate, offset});
    }
    if (!expand_to.empty() || (starts[axis].empty() && !batch.empty())) {
      coordinate = graph.apply(
          "Expand",
          {coordinate, expand_to.empty() ? graph.ints(outer) : expand_to});
    }
    coords.push_back(graph.apply("Unsqueeze", {coordinate, append_axis}));
  }
  const auto indices = coords.size() == 1
      ? coords.front()
      : graph.apply("Concat", coords, {{"axis", -1}});
  const auto result =
      graph.apply("ScatterND", {graph.node.inputs[0], indices, updates}, attrs);
  graph.output(result, shape, graph.dtype());
}

void lower_masked_scatter(Subgraph& graph) {
  graph.check_arity(3);
  const auto& shape = graph.shape();
  if (shape.empty() || graph.shape(1) != shape || graph.dtype(1) != "bool" ||
      graph.shape(2).empty() || graph.shape(2)[0] != shape[0]) {
    graph.unsupported("incompatible batch, mask or update shape");
  }
  const auto& dtype = graph.dtype();
  const auto& source = graph.node.inputs[0];
  if (std::find(shape.begin(), shape.end(), 0) != shape.end() ||
      std::find(graph.shape(2).begin(), graph.shape(2).end(), 0) !=
          graph.shape(2).end()) {
    graph.output(source, shape, dtype);
    return;
  }

  // Each batch starts consuming values at index zero. Unselected positions
  // must use a safe index even when all the updates have already been used.
  const auto flat = graph.ints({shape[0], -1});
  const auto& mask = graph.node.inputs[1];
  const auto mask_flat = graph.apply("Reshape", {mask, flat});
  const auto indices = graph.apply(
      "CumSum",
      {graph.cast(mask_flat, "int64"), graph.scalar("int64", 1)},
      {{"exclusive", 1}});
  const auto safe =
      graph.apply("Where", {mask_flat, indices, graph.scalar("int64", 0)});
  const auto compute = dtype == "bool" ? "int32" : dtype;
  const auto values =
      graph.apply("Reshape", {graph.input_as(2, compute), flat});
  const auto selected =
      graph.apply("GatherElements", {values, safe}, {{"axis", 1}});
  const auto updates = graph.apply("Reshape", {selected, graph.ints(shape)});
  const auto result =
      graph.apply("Where", {mask, updates, graph.input_as(0, compute)});
  graph.output(
      compute == dtype ? result : graph.cast(result, dtype), shape, dtype);
}

void lower_scatter(Subgraph& graph) {
  const auto& args = graph.node.arguments;
  if (args.size() != 2 || graph.node.inputs.size() < 3) {
    graph.unsupported("expected [reduction, axes], data, indices and updates");
  }
  const auto mode = normalized_integer_scalar(args[0], "Scatter mode");
  const auto attrs = scatter_reduction_attributes(mode, graph.context.opset);
  const auto axes = parse_axes(graph, args[1]);
  graph.check_arity(axes.size() + 2);
  std::vector<std::string> starts(graph.shape().size());
  for (size_t i = 0; i < axes.size(); ++i) {
    if (graph.shape(i + 1) != graph.shape(1) ||
        !is_integer_dtype(graph.dtype(i + 1))) {
      graph.unsupported("index shapes or dtypes");
    }
    starts[axes[i]] = graph.input_as(i + 1, "int64");
  }
  scatter_windows(graph, starts, graph.shape(1), axes.size() + 1, attrs);
}

void lower_dynamic_slice(Subgraph& graph, bool update) {
  graph.check_arity(update ? 3 : 2);
  const auto& args = graph.node.arguments;
  if (args.size() != (update ? 1 : 2)) {
    graph.unsupported("arguments");
  }
  const auto axes = parse_axes(graph, args[0]);
  const auto rank = graph.shape().size();
  const auto start = update ? 2 : 1;
  const auto& shape = graph.shape(start);
  if (!is_integer_dtype(graph.dtype(start)) || shape.size() > 1 ||
      (shape.empty() ? 1 : shape[0]) != axes.size()) {
    graph.unsupported("start indices");
  }
  auto indices = graph.input_as(start, "int64");
  if (shape.empty()) {
    indices = graph.apply("Unsqueeze", {indices, graph.ints({0})});
  }
  if (update) {
    std::vector<std::string> starts(rank);
    for (size_t i = 0; i < axes.size(); ++i) {
      starts[axes[i]] =
          graph.apply("Gather", {indices, graph.scalar("int64", i)});
    }
    scatter_windows(graph, starts, {}, 1, OrderedJson::object());
    return;
  }
  const auto window = normalize_integer_vector(args[1], "slice size");
  check_window(graph, window);
  const auto starts = graph.apply(
      "ScatterElements",
      {graph.ints(Shape(rank, 0)), graph.ints(axes), indices});
  const auto ends = graph.apply("Add", {starts, graph.ints(window)});
  graph.output(
      graph.apply("Slice", {graph.node.inputs[0], starts, ends}),
      window,
      graph.dtype());
}

} // namespace

bool lower_scatter_or_slice(Subgraph& graph) {
  if (graph.node.op == "Scatter") {
    lower_scatter(graph);
  } else if (graph.node.op == "MaskedScatter") {
    lower_masked_scatter(graph);
  } else if (
      graph.node.op == "DynamicSlice" ||
      graph.node.op == "DynamicSliceUpdate") {
    lower_dynamic_slice(graph, graph.node.op == "DynamicSliceUpdate");
  } else {
    return false;
  }
  return true;
}

} // namespace mlx::onnx::detail
