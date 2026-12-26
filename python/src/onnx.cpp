#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "mlx/array.h"
#include "mlx/export.h"
#include "mlx/ops.h"
#include "mlx/ir.hpp"
#include "json.hpp"

namespace mx = mlx::core;
namespace nb = nanobind;
using namespace nb::literals;
using OrderedJson = nlohmann::ordered_json;

namespace {

std::pair<mx::Args, mx::Kwargs> validate_and_extract_trace_inputs(
    const nb::args& args,
    const nb::kwargs& kwargs,
    const std::string& prefix) {
  auto maybe_throw = [&prefix](bool valid) {
    if (!valid) {
      throw std::invalid_argument(
          prefix +
          " Inputs can either be a variable "
          "number of positional and keyword arrays or a single tuple "
          "and/or dictionary of arrays.");
    }
  };

  mx::Args args_;
  mx::Kwargs kwargs_;

  if (args.size() == 0) {
    maybe_throw(nb::try_cast(kwargs, kwargs_));
  } else if (args.size() > 0 && nb::isinstance<mx::array>(args[0])) {
    maybe_throw(nb::try_cast(args, args_));
    maybe_throw(nb::try_cast(kwargs, kwargs_));
  } else if (args.size() == 1) {
    maybe_throw(kwargs.size() == 0);
    if (!nb::try_cast(args[0], args_)) {
      maybe_throw(nb::try_cast(args[0], kwargs_));
    }
  } else if (args.size() == 2) {
    maybe_throw(kwargs.size() == 0);
    maybe_throw(nb::try_cast(args[0], args_));
    maybe_throw(nb::try_cast(args[1], kwargs_));
  } else {
    maybe_throw(false);
  }

  return {args_, kwargs_};
}

auto wrap_ir_callable(nb::callable fun) {
  return [fun = std::move(fun)](const mx::Args& args_, const mx::Kwargs& kwargs_) {
    nb::gil_scoped_acquire gil;

    auto kwargs = nb::dict();
    kwargs.update(nb::cast(kwargs_));

    auto args = nb::tuple(nb::cast(args_));
    auto outputs = fun(*args, **kwargs);

    std::vector<mx::array> outputs_;
    if (nb::isinstance<mx::array>(outputs)) {
      outputs_.push_back(nb::cast<mx::array>(outputs));
    } else if (!nb::try_cast(outputs, outputs_)) {
      throw std::invalid_argument(
          "[ir] Outputs can be either a single array "
          "or a tuple/list of arrays.");
    }

    return outputs_;
  };
}

OrderedJson ordered_json_integer_from_python(nb::handle value) {
  const std::string text = nb::cast<std::string>(nb::str(value));
  if (text.empty()) {
    throw std::invalid_argument(
        "[ir.api] failed to convert Integer to JSON number");
  }

  const bool negative = text.front() == '-';
  try {
    if (negative) {
      return static_cast<int64_t>(std::stoll(text));
    }

    const auto raw = std::stoull(text);
    if (raw <= static_cast<unsigned long long>(std::numeric_limits<int64_t>::max())) {
      return static_cast<int64_t>(raw);
    }
    return static_cast<uint64_t>(raw);
  } catch (const std::out_of_range&) {
    try {
      return static_cast<double>(std::stold(text));
    } catch (const std::exception&) {
      throw std::invalid_argument(
          "[ir.api] Integer is too large to convert into JSON numeric range");
    }
  } catch (const std::invalid_argument&) {
    throw std::invalid_argument(
        "[ir.api] failed to parse Integer while converting to JSON");
  }
}

OrderedJson ordered_json_from_python(nb::handle value);

OrderedJson ordered_json_array_from_python(nb::handle value) {
  OrderedJson out = OrderedJson::array();

  if (nb::isinstance<nb::list>(value)) {
    nb::list list = nb::borrow<nb::list>(value);
    for (nb::handle item : list) {
      out.push_back(ordered_json_from_python(item));
    }
    return out;
  }

  nb::tuple tuple = nb::borrow<nb::tuple>(value);
  for (nb::handle item : tuple) {
    out.push_back(ordered_json_from_python(item));
  }
  return out;
}

OrderedJson ordered_json_object_from_python_dict(nb::handle value) {
  OrderedJson out = OrderedJson::object();
  nb::dict dict = nb::borrow<nb::dict>(value);
  for (auto item : dict) {
    const std::string key = nb::cast<std::string>(nb::str(item.first));
    out[key] = ordered_json_from_python(item.second);
  }
  return out;
}

OrderedJson ordered_json_from_python(nb::handle value) {
  if (value.is_none()) {
    return nullptr;
  }

  if (PyBool_Check(value.ptr())) {
    return OrderedJson(nb::cast<bool>(value));
  }

  if (PyLong_Check(value.ptr())) {
    return ordered_json_integer_from_python(value);
  }

  if (PyFloat_Check(value.ptr())) {
    return OrderedJson(nb::cast<double>(value));
  }

  if (nb::isinstance<nb::str>(value)) {
    return OrderedJson(nb::cast<std::string>(value));
  }

  if (nb::isinstance<nb::dict>(value)) {
    return ordered_json_object_from_python_dict(value);
  }

  if (nb::isinstance<nb::list>(value) || nb::isinstance<nb::tuple>(value)) {
    return ordered_json_array_from_python(value);
  }

  throw std::invalid_argument(
      "[ir.api] unsupported graph ir value; expected JSON-compatible value");
}

nb::object python_value_from_ordered_json(const OrderedJson& value) {
  if (value.is_null()) {
    return nb::none();
  }
  if (value.is_boolean()) {
    return nb::cast(value.get<bool>());
  }
  if (value.is_number_integer()) {
    return nb::cast(value.get<int64_t>());
  }
  if (value.is_number_unsigned()) {
    return nb::cast(value.get<uint64_t>());
  }
  if (value.is_number_float()) {
    return nb::cast(value.get<double>());
  }
  if (value.is_string()) {
    return nb::cast(value.get<std::string>());
  }
  if (value.is_array()) {
    nb::list out;
    for (const auto& item : value) {
      out.append(python_value_from_ordered_json(item));
    }
    return std::move(out);
  }
  if (value.is_object()) {
    nb::dict out;
    for (auto it = value.begin(); it != value.end(); ++it) {
      out[nb::str(it.key().c_str())] = python_value_from_ordered_json(it.value());
    }
    return std::move(out);
  }

  throw std::runtime_error("unsupported ordered_json value type");
}

std::string read_file_to_string(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input.good()) {
    std::ostringstream out;
    out << "[ir.api] failed to read file: " << path;
    throw std::runtime_error(out.str());
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
}

OrderedJson parse_json_payload_from_string(
    const std::string& raw,
    const std::string& label) {
  try {
    return OrderedJson::parse(raw);
  } catch (const std::exception& error) {
    std::ostringstream out;
    out << "[ir.api] failed to parse " << label << ": " << error.what();
    throw std::invalid_argument(out.str());
  }
}

std::string python_path_string(nb::handle value, const char* label) {
  if (nb::hasattr(value, "write") && !nb::hasattr(value, "__fspath__") &&
      !nb::isinstance<nb::str>(value)) {
    std::ostringstream out;
    out << "[ir.api] " << label
        << " requires a path-like target, not an IO-like target";
    throw std::invalid_argument(out.str());
  }

  if (nb::hasattr(value, "__fspath__")) {
    nb::object fs_path = value.attr("__fspath__")();
    const std::string out = nb::cast<std::string>(fs_path);
    if (out.empty()) {
      std::ostringstream msg;
      msg << "[ir.api] " << label
          << " target must be a non-empty path-like value";
      throw std::invalid_argument(msg.str());
    }
    return out;
  }

  if (nb::isinstance<nb::str>(value)) {
    const std::string out = nb::cast<std::string>(value);
    if (out.empty()) {
      std::ostringstream msg;
      msg << "[ir.api] " << label
          << " target must be a non-empty path-like value";
      throw std::invalid_argument(msg.str());
    }
    return out;
  }

  std::ostringstream msg;
  msg << "[ir.api] " << label
      << " target must be a String or path-like value";
  throw std::invalid_argument(msg.str());
}

OrderedJson parse_ir_source_payload(nb::handle source) {
  if (nb::isinstance<nb::dict>(source) || nb::isinstance<nb::list>(source) ||
      nb::isinstance<nb::tuple>(source)) {
    return ordered_json_from_python(source);
  }

  if (nb::isinstance<nb::str>(source)) {
    const std::string raw = nb::cast<std::string>(source);

    bool treat_as_file = false;
    try {
      treat_as_file = std::filesystem::is_regular_file(raw);
    } catch (const std::filesystem::filesystem_error&) {
      treat_as_file = false;
    }

    if (treat_as_file) {
      return parse_json_payload_from_string(
          read_file_to_string(raw), "graph ir file");
    }

    return parse_json_payload_from_string(raw, "graph ir string");
  }

  if (nb::hasattr(source, "__fspath__")) {
    const std::string path = python_path_string(source, "ir_source");
    if (!std::filesystem::is_regular_file(path)) {
      std::ostringstream out;
      out << "[ir.api] graph ir path does not exist: " << path;
      throw std::invalid_argument(out.str());
    }
    return parse_json_payload_from_string(read_file_to_string(path), "graph ir file");
  }

  if (nb::hasattr(source, "read")) {
    nb::object raw = source.attr("read")();
    return parse_json_payload_from_string(
        nb::cast<std::string>(raw), "graph ir IO");
  }

  throw std::invalid_argument(
      "[ir.api] graph ir source must be a dict/list/tuple, JSON string, "
      "file path, or IO-like object");
}

int64_t normalize_positive_integer(int64_t value, const char* label) {
  if (value <= 0) {
    std::ostringstream out;
    out << "[ir.api] " << label << " must be a positive integer";
    throw std::invalid_argument(out.str());
  }
  return value;
}

std::string non_empty_model_name(std::string value) {
  if (value.empty()) {
    throw std::invalid_argument("[ir.api] model_name must not be empty");
  }
  return value;
}

mlx::onnx::OnnxBinaryWriteOptions normalize_onnx_binary_write_options(
    const std::string& target_path,
    bool external_data,
    const std::optional<std::string>& external_data_file,
    int64_t external_data_size_threshold) {
  mlx::onnx::OnnxBinaryWriteOptions options;
  options.external_data = external_data;
  options.external_data_size_threshold = 1024;
  options.external_data_file = "weights.bin";

  if (!external_data) {
    return options;
  }

  if (external_data_size_threshold < 0) {
    throw std::invalid_argument(
        "[ir.api] external_data_size_threshold must be non-negative");
  }
  options.external_data_size_threshold = external_data_size_threshold;

  if (external_data_file.has_value()) {
    if (external_data_file->empty()) {
      throw std::invalid_argument(
          "[ir.api] external_data_file must not be empty when provided");
    }
    options.external_data_file = *external_data_file;
    return options;
  }

  std::filesystem::path path(target_path);
  std::string base = path.stem().string();
  if (base.empty()) {
    base = path.filename().string();
  }
  if (base.empty()) {
    base = "model";
  }
  options.external_data_file = base + ".data";
  return options;
}

template <typename T, typename Callable>
T with_ir_exception_translation(Callable&& callable) {
  try {
    return callable();
  } catch (const std::exception& error) {
    const std::string message = error.what();
    if (mlx::onnx::ir_is_unsupported_error_message(message)) {
      PyErr_SetString(PyExc_NotImplementedError, message.c_str());
      throw nb::python_error();
    }
    throw;
  }
}

std::string write_onnx_binary_from_payload(
    const std::string& target_path,
    const OrderedJson& payload,
    int64_t opset,
    const std::string& model_name,
    const mlx::onnx::OnnxBinaryWriteOptions& options) {
  const auto onnx_payload =
      mlx::onnx::ir_to_onnx_json_payload(payload, opset, model_name);
  const auto artifact =
      mlx::onnx::build_onnx_binary_artifact_from_stub(onnx_payload, options);
  return mlx::onnx::write_onnx_binary_artifact_to_path(
      target_path, artifact, options);
}

} // namespace

void init_onnx(nb::module_& m) {
  m.def(
      "export_ir",
      [](const nb::callable& fun,
         const nb::args& args,
         bool shapeless,
         const nb::kwargs& kwargs) {
        return with_ir_exception_translation<nb::object>([&]() {
          auto [args_, kwargs_] = validate_and_extract_trace_inputs(
              args, kwargs, "[export_ir]");
          const auto payload = mlx::onnx::export_ir_payload(
              wrap_ir_callable(fun), args_, kwargs_, shapeless);
          return python_value_from_ordered_json(payload);
        });
      },
      "fun"_a,
      "args"_a,
      nb::kw_only(),
      "shapeless"_a = false,
      "kwargs"_a,
      nb::sig(
          "def export_ir(fun: Callable, *args, shapeless: bool = False, **kwargs) -> dict"));

  m.def(
      "export_ir_json",
      [](const nb::callable& fun,
         const nb::args& args,
         bool shapeless,
         const nb::kwargs& kwargs) {
        return with_ir_exception_translation<std::string>([&]() {
          auto [args_, kwargs_] = validate_and_extract_trace_inputs(
              args, kwargs, "[export_ir_json]");
          return mlx::onnx::export_ir_json(
              wrap_ir_callable(fun), args_, kwargs_, shapeless);
        });
      },
      "fun"_a,
      "args"_a,
      nb::kw_only(),
      "shapeless"_a = false,
      "kwargs"_a,
      nb::sig(
          "def export_ir_json(fun: Callable, *args, shapeless: bool = False, **kwargs) -> str"));

  m.def(
      "export_onnx_compatibility_report",
      [](const nb::callable& fun,
         const nb::args& args,
         bool shapeless,
         int64_t opset,
         const nb::kwargs& kwargs) {
        return with_ir_exception_translation<nb::object>([&]() {
          auto [args_, kwargs_] = validate_and_extract_trace_inputs(
              args, kwargs, "[export_onnx_compatibility_report]");
          const auto report_json =
              mlx::onnx::export_onnx_compatibility_report_json(
                  wrap_ir_callable(fun), args_, kwargs_, shapeless,
                  normalize_positive_integer(opset, "opset"));
          const auto report = OrderedJson::parse(report_json);
          return python_value_from_ordered_json(report);
        });
      },
      "fun"_a,
      "args"_a,
      nb::kw_only(),
      "shapeless"_a = false,
      "opset"_a = 18,
      "kwargs"_a,
      nb::sig(
          "def export_onnx_compatibility_report(fun: Callable, *args, shapeless: bool = False, opset: int = 18, **kwargs) -> dict"));

  m.def(
      "export_onnx_json",
      [](const nb::callable& fun,
         const nb::args& args,
         bool shapeless,
         int64_t opset,
         std::string model_name,
         const nb::kwargs& kwargs) {
        return with_ir_exception_translation<std::string>([&]() {
          auto [args_, kwargs_] = validate_and_extract_trace_inputs(
              args, kwargs, "[export_onnx_json]");
          return mlx::onnx::export_onnx_json(
              wrap_ir_callable(fun),
              args_,
              kwargs_,
              shapeless,
              normalize_positive_integer(opset, "opset"),
              non_empty_model_name(std::move(model_name)));
        });
      },
      "fun"_a,
      "args"_a,
      nb::kw_only(),
      "shapeless"_a = false,
      "opset"_a = 18,
      "model_name"_a = std::string("mlx_graph"),
      "kwargs"_a,
      nb::sig(
          "def export_onnx_json(fun: Callable, *args, shapeless: bool = False, opset: int = 18, model_name: str = 'mlx_graph', **kwargs) -> str"));

  m.def(
      "export_onnx",
      [](nb::handle target_path,
         const nb::callable& fun,
         const nb::args& args,
         bool shapeless,
         int64_t opset,
         std::string model_name,
         bool external_data,
         std::optional<std::string> external_data_file,
         int64_t external_data_size_threshold,
         const nb::kwargs& kwargs) {
        return with_ir_exception_translation<std::string>([&]() {
          auto [args_, kwargs_] =
              validate_and_extract_trace_inputs(args, kwargs, "[export_onnx]");

          const auto target = python_path_string(target_path, "export_onnx");
          const auto options = normalize_onnx_binary_write_options(
              target,
              external_data,
              external_data_file,
              external_data_size_threshold);

          return mlx::onnx::export_onnx(
              target,
              wrap_ir_callable(fun),
              args_,
              kwargs_,
              shapeless,
              normalize_positive_integer(opset, "opset"),
              non_empty_model_name(std::move(model_name)),
              options);
        });
      },
      "target_path"_a,
      "fun"_a,
      "args"_a,
      nb::kw_only(),
      "shapeless"_a = false,
      "opset"_a = 18,
      "model_name"_a = std::string("mlx_graph"),
      "external_data"_a = false,
      "external_data_file"_a = nb::none(),
      "external_data_size_threshold"_a = 1024,
      "kwargs"_a,
      nb::sig(
          "def export_onnx(target_path: Union[str, PathLike], fun: Callable, *args, shapeless: bool = False, opset: int = 18, model_name: str = 'mlx_graph', external_data: bool = False, external_data_file: Optional[str] = None, external_data_size_threshold: int = 1024, **kwargs) -> str"));

  m.def(
      "ir_to_onnx_json",
      [](nb::handle ir_source, int64_t opset, std::string model_name) {
        return with_ir_exception_translation<std::string>([&]() {
          const auto payload = parse_ir_source_payload(ir_source);
          return mlx::onnx::ir_to_onnx_json(
              payload.dump(),
              normalize_positive_integer(opset, "opset"),
              non_empty_model_name(std::move(model_name)));
        });
      },
      "ir_source"_a,
      nb::kw_only(),
      "opset"_a = 18,
      "model_name"_a = std::string("mlx_graph"),
      nb::sig(
          "def ir_to_onnx_json(ir_source: Union[dict, list, tuple, str, PathLike], *, opset: int = 18, model_name: str = 'mlx_graph') -> str"));

  m.def(
      "ir_to_onnx",
      [](nb::handle target_path,
         nb::handle ir_source,
         int64_t opset,
         std::string model_name,
         bool external_data,
         std::optional<std::string> external_data_file,
         int64_t external_data_size_threshold) {
        return with_ir_exception_translation<std::string>([&]() {
          const auto payload = parse_ir_source_payload(ir_source);

          const auto target = python_path_string(target_path, "ir_to_onnx");
          const auto options = normalize_onnx_binary_write_options(
              target,
              external_data,
              external_data_file,
              external_data_size_threshold);

          return mlx::onnx::ir_to_onnx(
              target,
              payload.dump(),
              normalize_positive_integer(opset, "opset"),
              non_empty_model_name(std::move(model_name)),
              options);
        });
      },
      "target_path"_a,
      "ir_source"_a,
      nb::kw_only(),
      "opset"_a = 18,
      "model_name"_a = std::string("mlx_graph"),
      "external_data"_a = false,
      "external_data_file"_a = nb::none(),
      "external_data_size_threshold"_a = 1024,
      nb::sig(
          "def ir_to_onnx(target_path: Union[str, PathLike], ir_source: Union[dict, list, tuple, str, PathLike], *, opset: int = 18, model_name: str = 'mlx_graph', external_data: bool = False, external_data_file: Optional[str] = None, external_data_size_threshold: int = 1024) -> str"));

  m.def(
      "ir_compatibility_report_json",
      [](nb::handle ir_source, int64_t opset) {
        return with_ir_exception_translation<std::string>([&]() {
          const auto payload = parse_ir_source_payload(ir_source);
          return mlx::onnx::ir_compatibility_report_payload(
              payload, normalize_positive_integer(opset, "opset")).dump();
        });
      },
      "ir_source"_a,
      nb::kw_only(),
      "opset"_a = 18,
      nb::sig(
          "def ir_compatibility_report_json(ir_source: Union[dict, list, tuple, str, PathLike], *, opset: int = 18) -> str"));
}
