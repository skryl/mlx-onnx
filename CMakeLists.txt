cmake_minimum_required(VERSION 3.25)

project(mlx_onnx VERSION 0.33.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(MLX_ONNX_USE_EXTERNAL_MLX "Build against an externally provided MLX install" OFF)
option(MLX_ONNX_BUILD_PYTHON_BINDINGS "Build Python IR bindings" OFF)
option(MLX_ONNX_INSTALL_CPP_ARTIFACTS "Install C++ library and headers" ON)

include(FetchContent)

if(MLX_ONNX_USE_EXTERNAL_MLX AND MLX_ONNX_BUILD_PYTHON_BINDINGS)
  message(
    FATAL_ERROR
      "MLX_ONNX_BUILD_PYTHON_BINDINGS requires bundled mlx sources; set MLX_ONNX_USE_EXTERNAL_MLX=OFF")
endif()

if(MLX_ONNX_USE_EXTERNAL_MLX)
  set(MLX_ONNX_EXTERNAL_MLX_INCLUDE_DIR "" CACHE PATH "Path to MLX include root")
  set(MLX_ONNX_EXTERNAL_MLX_LIB_DIR "" CACHE PATH "Path to MLX library directory")

  if(MLX_ONNX_EXTERNAL_MLX_INCLUDE_DIR STREQUAL "")
    message(FATAL_ERROR "MLX_ONNX_EXTERNAL_MLX_INCLUDE_DIR must be set when MLX_ONNX_USE_EXTERNAL_MLX=ON")
  endif()
  if(MLX_ONNX_EXTERNAL_MLX_LIB_DIR STREQUAL "")
    message(FATAL_ERROR "MLX_ONNX_EXTERNAL_MLX_LIB_DIR must be set when MLX_ONNX_USE_EXTERNAL_MLX=ON")
  endif()

  find_library(
    MLX_EXTERNAL_LIBRARY
    NAMES mlx
    PATHS ${MLX_ONNX_EXTERNAL_MLX_LIB_DIR}
    NO_DEFAULT_PATH)

  if(NOT MLX_EXTERNAL_LIBRARY)
    message(FATAL_ERROR "Could not find libmlx in ${MLX_ONNX_EXTERNAL_MLX_LIB_DIR}")
  endif()

  add_library(mlx SHARED IMPORTED GLOBAL)
  set_target_properties(
    mlx
    PROPERTIES
      IMPORTED_LOCATION ${MLX_EXTERNAL_LIBRARY}
      INTERFACE_INCLUDE_DIRECTORIES ${MLX_ONNX_EXTERNAL_MLX_INCLUDE_DIR})
else()
  set(MLX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(MLX_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(MLX_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
  set(MLX_BUILD_PYTHON_BINDINGS ${MLX_ONNX_BUILD_PYTHON_BINDINGS} CACHE BOOL "" FORCE)
  set(MLX_BUILD_PYTHON_STUBS OFF CACHE BOOL "" FORCE)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/mlx/CMakeLists.txt")
    message(FATAL_ERROR "Run git submodule update --init mlx before building.")
  endif()
  block()
    if(MLX_ONNX_BUILD_PYTHON_BINDINGS)
      # Both extensions must use the same tracing state, streams and allocator.
      set(BUILD_SHARED_LIBS ON)
      set(CMAKE_INSTALL_LIBDIR lib)
    else()
      set(MLX_BUILD_GGUF OFF)
      set(MLX_BUILD_SAFETENSORS OFF)
    endif()
    include(cmake/MLXRuntime.cmake)
    mlx_prepare_runtime("${CMAKE_CURRENT_SOURCE_DIR}/mlx" "${CMAKE_CURRENT_BINARY_DIR}/mlx-source")
    add_subdirectory("${CMAKE_CURRENT_BINARY_DIR}/mlx-source" mlx)
  endblock()
endif()

if(NOT TARGET nlohmann_json::nlohmann_json)
  # Match bundled MLX's header-only dependency for external MLX builds too.
  FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
    EXCLUDE_FROM_ALL)
  FetchContent_MakeAvailable(nlohmann_json)
endif()

if(MLX_ONNX_BUILD_PYTHON_BINDINGS)
  # Only MLX is shared. Keep the exporter in _core even when configured
  # with BUILD_SHARED_LIBS=ON so the wheel has no uninstalled dependencies.
  set(MLX_ONNX_LIBRARY_TYPE STATIC)
endif()
add_library(
  mlx_onnx
  ${MLX_ONNX_LIBRARY_TYPE}
  src/export.cpp
  src/trace.cpp
  src/api.cpp
  src/compat.cpp
  src/io.cpp
  src/lowering.cpp
  src/subgraph.cpp
  src/indexing.cpp
  src/math.cpp
  src/reductions.cpp
  src/layout.cpp
  src/quantization.cpp
  src/random.cpp
  src/scatter.cpp
  src/mappings.cpp
  src/onnx.cpp
  src/shared.cpp)

set_target_properties(mlx_onnx PROPERTIES OUTPUT_NAME mlx_onnx)

target_include_directories(
  mlx_onnx
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:include>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

if(MLX_ONNX_USE_EXTERNAL_MLX)
  target_include_directories(mlx_onnx PRIVATE ${MLX_ONNX_EXTERNAL_MLX_INCLUDE_DIR})
endif()

target_link_libraries(mlx_onnx PUBLIC mlx nlohmann_json::nlohmann_json)

if(MLX_ONNX_BUILD_PYTHON_BINDINGS)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/python/src)
  install(TARGETS core LIBRARY DESTINATION mlx COMPONENT python)
  # Use upstream's install rules for libmlx, the Metal kernels, public
  # headers and CMake targets. python -m mlx --cmake-dir returns this prefix.
  install(CODE "
    execute_process(
      COMMAND \"${CMAKE_COMMAND}\" --install \"${CMAKE_CURRENT_BINARY_DIR}/mlx\"
              --prefix \"\${CMAKE_INSTALL_PREFIX}/mlx\" --config \"$<CONFIG>\"
      COMMAND_ERROR_IS_FATAL ANY)
    " COMPONENT python)
  install(
    DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/mlx/python/mlx/
    DESTINATION mlx
    COMPONENT python
    PATTERN "__pycache__" EXCLUDE)
  install(
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/python/mlx_onnx/__init__.py
    DESTINATION mlx_onnx
    COMPONENT python)
  set(MLX_ONNX_VENDOR_MLX_ROOT mlx_onnx/_vendor/mlx)
  install(
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/mlx/CMakeLists.txt
          ${CMAKE_CURRENT_SOURCE_DIR}/mlx/mlx.pc.in
          ${CMAKE_CURRENT_SOURCE_DIR}/mlx/LICENSE
          ${CMAKE_CURRENT_SOURCE_DIR}/mlx/ACKNOWLEDGMENTS.md
    DESTINATION ${MLX_ONNX_VENDOR_MLX_ROOT}
    COMPONENT python)
  install(
    DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/mlx/cmake
              ${CMAKE_CURRENT_SOURCE_DIR}/mlx/mlx
    DESTINATION ${MLX_ONNX_VENDOR_MLX_ROOT}
    COMPONENT python)
endif()

if(MLX_ONNX_INSTALL_CPP_ARTIFACTS)
  include(GNUInstallDirs)
  install(
    TARGETS mlx_onnx
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    COMPONENT cpp)

  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT cpp)
endif()
