# mlx-onnx

[![Tests](https://github.com/skryl/mlx-onnx/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/skryl/mlx-onnx/actions/workflows/tests.yml?query=branch%3Amain)
![Version](https://img.shields.io/badge/version-0.33.0.0-blue)

Export MLX functions to ONNX from Python or C++. Both bindings can also
save a graph as JSON for inspection, check which operations the target
opset supports, and convert the saved graph later. This release targets
[MLX 0.33.0](https://github.com/ml-explore/mlx/tree/v0.33.0).

## Docs Index

- [Python Interface](docs/python-interface.md)
- [C++ Interface](docs/cpp-interface.md)
- [Native Architecture](docs/native-architecture.md)
- [Supported MLX Ops](docs/supported-mlx-ops.md)
- [ONNX WebGPU Demo](https://skryl.github.io/mlx-ruby/demo)

## Install from source

Use Python 3.11 or newer, Git, CMake 3.25 or newer and a C++20 compiler.
On Linux, install OpenBLAS and LAPACKE development packages. On Apple
silicon, use macOS 14 or newer with Xcode and the Metal toolchain.
CMake downloads build dependencies during the first build.

```bash
git clone --recurse-submodules https://github.com/skryl/mlx-onnx.git
cd mlx-onnx
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python -m mlx --version
```

For an existing checkout, run `git submodule update --init --recursive`
first. The Python wheel includes `mlx.core`, `mlx.nn`, `mlx.optimizers`,
the shared MLX library, headers and CMake files. Use a separate environment
for other distributions of `mlx` so the two extensions share one runtime.
`python -m mlx --cmake-dir` prints the SDK prefix.

The bundled runtime also corrects how MLX 0.33.0 writes noncontiguous
constants to `.mlxfn` files. Transposed and sliced weights are stored in
row-major order, which is what the MLX reader expects. The file format is
unchanged. To correct a previously affected export, write a new file from
the original model weights.

For integer floor division, remainder and `divmod`, the bundled CPU and
Metal kernels and the exported ONNX graphs agree at the integer limits.
Division by zero gives a zero quotient and returns the dividend as the
remainder. Dividing the minimum signed value by `-1` wraps to that same
value with zero remainder. These guards prevent a CPU arithmetic trap and
avoid device-dependent results on Metal.

## Python quickstart

```python
import mlx.core as mx
import mlx_onnx as mxonnx

W1 = mx.array([
    [0.2, -0.1, 0.4, 0.0, 0.3, -0.2],
    [-0.3, 0.5, 0.1, -0.4, 0.2, 0.1],
    [0.6, 0.2, -0.5, 0.3, -0.1, 0.2],
    [0.1, -0.2, 0.2, 0.5, 0.4, -0.3],
], dtype=mx.float32)
b1 = mx.array([0.1, -0.1, 0.05, 0.0, 0.2, -0.05], dtype=mx.float32)

W2 = mx.array([
    [0.3, -0.4],
    [0.1, 0.2],
    [-0.2, 0.5],
    [0.4, -0.1],
    [0.2, 0.3],
    [-0.5, 0.2],
], dtype=mx.float32)
b2 = mx.array([0.05, -0.02], dtype=mx.float32)

def tiny_mlp(x):
    h = mx.maximum(x @ W1 + b1, 0.0)
    return h @ W2 + b2

def forward(x):
    return tiny_mlp(x)

x = mx.array([[1.0, -2.0, 0.5, 3.0]], dtype=mx.float32)
mxonnx.export_onnx("tiny_mlp.onnx", forward, x, model_name="tiny_mlp", opset=18)
```

To check compatibility before writing the file, pass the same inputs and opset.

```python
report = mxonnx.export_onnx_compatibility_report(forward, x, opset=18)
for node in report["nodes"]:
    if not node["supported"]:
        print(node["op"], node["reason"])
```


## C++ Quickstart

Save this example as `main.cpp` to export an elementwise product.

```cpp
#include <iostream>

#include "mlx/array.h"
#include "mlx/ir.hpp"
#include "mlx/ops.h"

namespace mx = mlx::core;
namespace ir = mlx::onnx;

std::vector<mx::array> forward(const mx::Args& args, const mx::Kwargs&) {
  auto x = args.at(0);
  auto scale = args.at(1);
  return {x * scale};
}

int main() {
  mx::array input({1.0f, 2.0f, 3.0f});
  mx::array scale({2.0f, 2.0f, 2.0f});
  mx::Args args = {input, scale};
  mx::Kwargs kwargs{};

  ir::OnnxBinaryWriteOptions options;
  options.external_data = false;

  auto onnx_path = ir::export_onnx(
      "model.onnx", forward, args, kwargs, /*shapeless=*/false, 18, "mlx_cpp_model", options);

  std::cout << "Wrote: " << onnx_path << std::endl;
  return 0;
}
```

### Consuming from CMake

The [Ruby extension](https://github.com/skryl/mlx-ruby/blob/main/ext/mlx/extconf.rb)
and C++ applications can link to an existing MLX 0.33.0 installation.
To build both libraries from this checkout, use a common install prefix.

```bash
# 1) Build/install MLX as shared libs
cmake -S mlx -B build/mlx \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$PWD/build/install \
  -DMLX_BUILD_TESTS=OFF \
  -DMLX_BUILD_EXAMPLES=OFF \
  -DMLX_BUILD_BENCHMARKS=OFF \
  -DMLX_BUILD_PYTHON_BINDINGS=OFF \
  -DMLX_BUILD_PYTHON_STUBS=OFF \
  -DMLX_BUILD_GGUF=OFF \
  -DMLX_BUILD_SAFETENSORS=OFF \
  -DBUILD_SHARED_LIBS=ON
cmake --build build/mlx --target install --config Release --parallel 2

# 2) Build/install mlx-onnx against that MLX install
cmake -S . -B build/mlx-onnx \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$PWD/build/install \
  -DMLX_ONNX_USE_EXTERNAL_MLX=ON \
  -DMLX_ONNX_EXTERNAL_MLX_INCLUDE_DIR=$PWD/build/install/include \
  -DMLX_ONNX_EXTERNAL_MLX_LIB_DIR=$PWD/build/install/lib \
  -DMLX_ONNX_BUILD_PYTHON_BINDINGS=OFF
cmake --build build/mlx-onnx --target install --config Release --parallel 2
```

In a downstream `CMakeLists.txt`, link against both installed libraries.

```cmake
cmake_minimum_required(VERSION 3.25)
project(export_example LANGUAGES CXX)
find_package(MLX 0.33.0 EXACT CONFIG REQUIRED)
find_library(MLX_ONNX_LIBRARY NAMES mlx_onnx REQUIRED)
find_path(MLX_ONNX_INCLUDE_DIR mlx/ir.hpp REQUIRED)

add_executable(onnx_exporter main.cpp)
target_include_directories(onnx_exporter PRIVATE "${MLX_ONNX_INCLUDE_DIR}")
target_link_libraries(onnx_exporter PRIVATE "${MLX_ONNX_LIBRARY}" mlx)
```

Pass `-DCMAKE_PREFIX_PATH=/absolute/path/to/build/install` when configuring
the example. Use the same C++ compiler and ABI for MLX, the exporter and
the application.

## Development

With the virtual environment active, install the test dependencies and run
the suite from the repository root.

```bash
python -m pip install -e ".[test]"
python -m invoke test
```

This runs the full suite on CPU and repeats it with the GPU as the default
MLX device when available. The tests compare exported graphs with ONNX
Runtime using its CPU execution provider. MLX uses explicit CPU streams
for float64 and determinant operations. To require GPU execution, run
`python -m invoke test --device gpu`. The command checks the MLX device
and executes a small reduction before starting pytest.
For a focused run, use
`python -m pytest -q python/tests/unit/test_quantization.py`.

To reproduce the package build, run `python -m pip install build` followed
by `python -m build`. This builds the wheel from the source distribution.
Set `CMAKE_BUILD_PARALLEL_LEVEL` to limit parallel compiler jobs.
