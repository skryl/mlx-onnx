find_package(
  Python 3.11
  COMPONENTS Interpreter Development.Module
  REQUIRED)

# Use the same nanobind version and domain as the bundled mlx.core.
nanobind_add_module(
  _core
  NB_STATIC
  FREE_THREADED
  LTO
  NOMINSIZE
  NB_DOMAIN
  mlx
  ${CMAKE_CURRENT_SOURCE_DIR}/module.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/onnx.cpp)

target_include_directories(
  _core
  PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)

target_link_libraries(_core PRIVATE mlx_onnx)
target_compile_definitions(_core PRIVATE MLX_ONNX_VERSION="${PROJECT_VERSION}")

if(APPLE)
  set_target_properties(_core PROPERTIES INSTALL_RPATH "@loader_path/../mlx/lib")
else()
  set_target_properties(_core PROPERTIES INSTALL_RPATH "$ORIGIN/../mlx/lib")
endif()

install(TARGETS _core LIBRARY DESTINATION mlx_onnx COMPONENT python)
