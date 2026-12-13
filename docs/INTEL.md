# Intel GPU development (SYCL)

The first target is the Arc Pro B50. The optional build produces a projection library
and a diagnostic executable. It cannot yet serve a model or generate tokens.
The SYCL kernels multiply a GGUF Q8_0 or Q4_K matrix by an FP32 vector, with
one work-group per row and FP32 accumulation. Other tensors in a mixed GGUF
may use unsupported formats.

## Linux build

Use a separate build directory with CMake 3.24+, Intel oneAPI DPC++ (icpx),
a SYCL runtime and Python 3 for the file tests. In a oneAPI shell, check that
the GPU appears in the device list before running the tests.

```sh
sycl-ls
cmake -S . -B build-intel -DCMAKE_CXX_COMPILER=icpx -DTINTERO_ENABLE_SYCL=ON
cmake --build build-intel -j2
ctest --test-dir build-intel -V
```

The checker selects the first visible Intel GPU and prints its name and reported
memory. If several Intel GPUs are installed, restrict visibility with
`ONEAPI_DEVICE_SELECTOR` and verify the printed device name. Missing Intel GPUs
cause an error. The checker never selects a non-Intel GPU.

To test a specific two-dimensional tensor, supply its shard and exact tensor name.
For example, if the shard contains a Q8_0 or Q4_K output projection, run

```sh
build-intel/tintero-sycl-check models/model.gguf output.weight
```

This checks up to 64 rows against a scalar host reference using a deterministic
input. The width limit is 1,048,576 elements. Non-finite results and absolute
errors above `1e-4 * (1 + abs(reference))` fail the check.

## Development without an Intel GPU

With a SYCL CPU runtime visible in `sycl-ls`, configure a separate build
with `-DTINTERO_SYCL_TEST_CPU=ON` in addition to the SYCL flags above.
This adds `--cpu` to CTest commands only. For manual checks use
`tintero-sycl-check --cpu [model.gguf tensor_name]`.

The initial tests ran with icpx 2025.3.3 and the OpenCL CPU runtime. They cover
multi-block projections, generated GGUF files, the row cap and malformed tensors.
GPU execution, memory usage and throughput on the B50 remain unverified.
