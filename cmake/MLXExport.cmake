# MLX 0.33.0 stores the shape and dtype of captured constants in .mlxfn
# files, but no strides. The reader therefore expects row-major bytes.
# Build a corrected copy in the build tree so the pinned MLX checkout
# stays pristine. This hook is shared by the Python and Ruby builds.
function(mlx_fix_export_constants)
  set(source "${CMAKE_CURRENT_SOURCE_DIR}/mlx/export.cpp")
  set(output "${CMAKE_CURRENT_BINARY_DIR}/mlx/export_contiguous.cpp")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
  file(READ "${source}" contents)
  set(original "os.write(arr.data<char>(), arr.nbytes());")
  set(replacement [=[auto value = arr;
          value.eval();
          if (!value.flags().row_contiguous) {
            value = contiguous(value, false, Device::cpu);
            value.eval();
          }
          os.write(value.data<char>(), value.nbytes());]=])
  string(FIND "${contents}" "${original}" location)
  if(location EQUAL -1)
    message(FATAL_ERROR "Review the MLX 0.33.0 export fix for this MLX revision")
  endif()
  string(REPLACE "${original}" "${replacement}" contents "${contents}")
  file(CONFIGURE OUTPUT "${output}" CONTENT "#include \"mlx/ops.h\"\n${contents}" @ONLY)
  set_source_files_properties("${source}" PROPERTIES HEADER_FILE_ONLY TRUE)
  target_sources(mlx PRIVATE "${output}")
endfunction()

# CMAKE_PROJECT_mlx_INCLUDE runs before MLX declares its library target.
cmake_language(DEFER CALL mlx_fix_export_constants)
