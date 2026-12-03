// Entry point for the `cuda` backend kernels: `build.rs` compiles this file to PTX with nvcc.
//
// The kernels are a C++ port of `src/cuda_oxide_kernels.rs`. Each one has `_f32` and `_f64`
// entry points with C linkage (see `INSTANTIATE` in `common.cuh`), loaded by name in
// `src/context/cuda.rs`.
#include "common.cuh"
#include "elementwise.cuh"
#include "matrix.cuh"
#include "reductions.cuh"
