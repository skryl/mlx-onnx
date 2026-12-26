# Prepare MLX 0.33.0 in the build tree. The Ruby and Python bindings use
# the same sources, including the headers embedded by the kernel compilers.
# Never edit the upstream checkout or depend on Git at package install time.
cmake_minimum_required(VERSION 3.25)

function(mlx_replace original replacement)
  string(FIND "${code}" "${original}" location)
  if(location EQUAL -1)
    message(FATAL_ERROR "Review the MLX 0.33.0 fix for ${path} before upgrading")
  endif()
  string(REPLACE "${original}" "${replacement}" code "${code}")
  set(code "${code}" PARENT_SCOPE)
endfunction()

function(mlx_prepare_runtime source output)
  if(NOT EXISTS "${source}/mlx/version.h" OR "${source}" STREQUAL "${output}")
    message(FATAL_ERROR "Expected an MLX source tree and a separate build directory")
  endif()
  file(GLOB_RECURSE files RELATIVE "${source}"
       "${source}/cmake/*" "${source}/mlx/*" "${source}/python/src/*")
  foreach(path IN ITEMS CMakeLists.txt mlx.pc.in LICENSE ACKNOWLEDGMENTS.md ${files})
    if(path STREQUAL "mlx/export.cpp")
      # .mlxfn stores shapes and dtypes without strides. The reader expects
      # row-major bytes even for transposed or sliced constants.
      file(READ "${source}/${path}" code)
      mlx_replace("os.write(arr.data<char>(), arr.nbytes());" [=[auto value = arr;
          value.eval();
          if (!value.flags().row_contiguous) {
            value = contiguous(value, false, Device::cpu);
            value.eval();
          }
          os.write(value.data<char>(), value.nbytes());]=])
      set(code "#include \"mlx/ops.h\"\n${code}")
    elseif(path STREQUAL "mlx/backend/cpu/binary.cpp")
      # Match MLX's scalar floor_divide and remainder for a zero divisor.
      # Signed minimum / -1 also traps on x86. Wrap to the input width.
      file(READ "${source}/${path}" code)
      mlx_replace("auto q = x / y;" [=[using T = decltype(x);
      using R = decltype(x / y);
      if (y == 0) {
        return std::make_pair(R(0), R(x));
      }
      if constexpr (std::is_signed_v<T>) {
        if (y == -1 && x == std::numeric_limits<T>::min()) {
          return std::make_pair(R(x), R(0));
        }
      }
      auto q = x / y;]=])
      set(code "#include <limits>\n${code}")
    elseif(path STREQUAL "mlx/backend/cpu/simd/base_simd.h")
      file(READ "${source}/${path}" code)
      mlx_replace("T q = a / b;" [=[if constexpr (is_signed_v<T>) {
      if (b == -1 && a == std::numeric_limits<T>::min()) return a;
    }
    T q = a / b;]=])
      mlx_replace("r = a % b;" [=[if constexpr (is_signed_v<T>) {
      if (b == -1 && a == std::numeric_limits<T>::min()) return T(0);
    }
    r = a % b;]=])
      set(code "#include <limits>\n${code}")
    elseif(path STREQUAL "mlx/backend/cpu/simd/accelerate_simd.h")
      file(READ "${source}/${path}" code)
      set(wrap [=[if constexpr (is_signed_v<T>) {
      auto overflow = (b == Simd<T, N>(-1)) &&
          (a == Simd<T, N>(std::numeric_limits<T>::min()));
      b = select(overflow, Simd<T, N>(1), b);
    }]=])
      mlx_replace("auto q = a / select(zero," "${wrap}\n    auto q = a / select(zero,")
      mlx_replace("r = a - b * (a / b);"
                  "${wrap}\n    auto safe = select(b == Simd<T, N>(0), Simd<T, N>(1), b);\n    r = a - b * (a / safe);")
    elseif(path STREQUAL "mlx/backend/metal/kernels/binary_ops.h")
      # Native Metal integer division by zero is undefined. Keep the same
      # result as the CPU and ONNX on both signed and unsigned inputs.
      file(READ "${source}/${path}" code)
      mlx_replace("operator()(T x, T y) thread {\n    return x / y;\n  }\n  template"
                  "operator()(T x, T y) thread {\n    return y == 0 ? T(0) : x / y;\n  }\n  template")
      mlx_replace("operator()(T x, T y) thread {\n    return x % y;"
                  "operator()(T x, T y) thread {\n    return y == 0 ? x : x % y;")
      mlx_replace("auto q = x / y;" [=[if (y == 0) return T(0);
    if (y == -1 && x == metal::numeric_limits<T>::min()) return x;
    auto q = x / y;]=])
      mlx_replace("auto r = x % y;" [=[if (y == 0) return x;
    if (y == -1) return T(0);
    auto r = x % y;]=])
    else()
      configure_file("${source}/${path}" "${output}/${path}" COPYONLY)
      continue()
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}/${path}")
    file(CONFIGURE OUTPUT "${output}/${path}" CONTENT "${code}" @ONLY)
  endforeach()
endfunction()

# The Ruby gem configures MLX as a standalone CMake project.
if(CMAKE_SCRIPT_MODE_FILE)
  mlx_prepare_runtime("${MLX_SOURCE}" "${MLX_OUTPUT}")
endif()
