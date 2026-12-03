# Hand-over: align the `cuda` backend with `cuda-oxide`

- Worktree: `/Users/mrobins/.herdr/worktrees/diffsol/cuda-align`
- Branch: `cuda-align` (base: `main` at `bd68ce5`)
- Plan: `~/.claude/plans/there-are-two-cuda-serialized-falcon.md`
- State: all changes are in the working tree. Nothing is committed. Do not commit this file.

## 1. Goal

The `cuda` backend (CUDA C++ kernels, cudarc host code) gets the same kernels and the same
host strategy as the `cuda-oxide` backend (Rust kernels). Then:

- `cuda` is no longer deprecated.
- `cuda` supports `f32` and `f64`.
- `cuda` runs the same generic diffsol-la test suites as `cuda-oxide`.
- On the `lin_alg_ops` benchmark, `cuda` is at parity with `cuda-oxide` (ratio ≤ 1.05).

## 2. Changes, by file

All paths are relative to the worktree root.

### Kernels: `crates/diffsol-la/src/cuda_kernels/`

The 32 old `.cu` files and `cuda_kernels_common.h` are deleted. The new files are:

| File | Contents |
|---|---|
| `common.cuh` | `BLOCK_SIZE` 256, `MAX_SMALL_COLS` 8, the `INSTANTIATE` macro, `split`, `broadcast_src`, `powi`, the warp and block reductions, `atomic_max_into`. |
| `elementwise.cuh` | `vec_fill`, `vec_fill_strided`, the assign and binary ops, `vec_axpy`, `vec_batched_axpy`, the scalar ops, the index ops (`vec_gather`, `vec_scatter`, `vec_copy_from_indices`, `vec_assign_at_indices`). |
| `reductions.cuh` | `vec_norm`, `vec_norm_lk`, `vec_squared_norm`, their `_small` variants, `lane_sum_max`, `vec_root_finding`. |
| `matrix.cuh` | `mat_get_diagonal`, `mat_from_diagonal`, `mat_set_data_with_indices`, `mat_scale_add_assign`, `gemv_cols`, `ger_cols`, `mul_cols_by`, `backward_diff_update`. |
| `all.cu` | Includes the four headers. nvcc compiles only this file. |

- Each kernel is a `template <typename T> __device__ <name>_impl` body. `INSTANTIATE` makes
  the `extern "C"` entry points `<name>_f32` and `<name>_f64`. There are 34 kernels and 68
  entry points.
- The argument order, the launch shapes and the rounding order are the same as in
  `src/cuda_oxide_kernels.rs`.
- The reductions write one `u64` that holds the bits of an `f64`. They use `atomicMax`. This
  works because all values are ≥ 0, and a NaN has a larger bit pattern than every finite value.

### Build: `crates/diffsol-la/build.rs`

- Runs `nvcc -ptx -std=c++17 -O3 -arch=compute_XX -code=sm_XX all.cu` into `$OUT_DIR/diffsol.ptx`.
- `src/context/cuda.rs` embeds the PTX with `include_str!`. A binary does not need the build
  directory at run time.
- `DIFFSOL_CUDA_ARCH=sm_XY` sets the architecture. The default is `sm_86`, which is the same as
  before this change.
- `DIFFSOL_SKIP_NVCC=1` writes an empty PTX file and does not call nvcc. Use it only for type
  checks on a machine without CUDA: the kernels do not load.
- There is a `rerun-if-changed` line for each kernel file.

### Host code (cudarc 0.19)

| File | Change |
|---|---|
| `src/context/cuda.rs` | Rewritten. One cache entry per device: `(CudaContext, Kernels, SM count)`. Event tracking is off. `Kernels { f32, f64 }` holds one `CudaFunction` per kernel, loaded once. A reduction scratch buffer (device `u64`, partials, a pinned 8-byte readback, an event) is reused. `target_blocks = 4 * SMs`. Raw launches go through the `launch!` macro. Helpers: `device_ptr`, `offset_ptr`, `read_at`, `write_at`, `copy_at`. |
| `src/vector/cuda.rs` | Rewritten from `vector/cuda_oxide.rs`. The views (`CudaVecRef`, `CudaVecMut`) have an explicit `stride` (the approved data-model change). It has `Operand`/`OperandMut` windows, the `launch_*` helpers and the same `reduce()` as oxide (small and large paths, `lane_sum_max`). |
| `src/matrix/cuda.rs` | Rewritten from `matrix/cuda_oxide.rs`. gemv goes through the shared `GemvPlan`. It has the `ger_cols` and `fill` overrides. |
| `src/linear_solver/cuda/lu.rs` | Rewritten from `linear_solver/cuda_oxide/lu.rs`. cuBLAS batched LU for small `n`, a per-lane cuSOLVER loop for large `n`, and grouped broadcast. f32 and f64. |
| `src/cuda_common.rs` (new) | Code that both backends share: the thread-local cuBLAS handle (`with_blas`), `GemvPlan` (gemv and gemm strided-batched), the LU thresholds (`BATCHED_*`), `batched_factor`, `batched_solve`, `lane_ptrs`, and the cuSOLVER and cuBLAS LU wrappers for f32 and f64. |
| `src/matrix/cuda_oxide.rs` | Its cuBLAS and `GemvPlan` code is removed. It uses `cuda_common`. |
| `src/linear_solver/cuda_oxide/lu.rs` | Its thresholds and wrappers are removed. It uses `cuda_common`. |
| `src/lib.rs` | Adds `mod cuda_common`. Removes `#[allow(deprecated)]`. Updates the docs. |

### Deprecation, docs, tooling

- All `#[allow(deprecated)]` lines are removed (diffsol-la and diffsol: `lib.rs`,
  `linear_solver/mod.rs`, `bdf.rs`, `sdirk.rs`, `explicit_rk.rs`, `op/init.rs`,
  `benches/lin_alg_ops.rs`, and the four `mod.rs` files in diffsol-la). No `#[deprecated]`
  attribute is left.
- `vector/mod.rs`, `matrix/mod.rs`: the gates `cfg_attr(not(feature = "cuda"), ...)` are now
  `cfg_attr(not(any(feature = "cuda", feature = "cuda-oxide")), ...)`.
- `README.md`, `crates/diffsol-la/README.md`, `book/src/specify/builder.md`: `cuda` is not
  deprecated, and it supports `f32` and `f64`.
- The CHANGELOG files are not changed. release-plz makes them from the commit messages.
- `Justfile`: new recipes `cuda-test`, `cuda-test-diffsol`, `cuda-sanitize`, `cuda-bench` and
  `cuda-compare-bench`. They are at the end of the file.
- `crates/diffsol/benches/compare_ops.py`: rewritten. numpy is not necessary now.
  - It reads the IDs from criterion's `benchmark.json`. All the ID formats work: `<ns>`,
    `<ns>_nbatch<nb>`, `n<ns>_nbatch<nb>x<np>`, `k<k>/...` and `full_gemv/<ns>`.
  - The backend label is the last part of the group name. So `cuda` and `cuda_oxide` are
    different backends.
  - New mode: `--backends cuda,cuda_oxide`. It compares two backends in one run. The ratio is
    cuda / cuda_oxide. `--target` (default 1.05) sets the flag limit.
  - The old mode (`--base main --branch branch`) still works.

### Tests for `cuda`

| File | Tests |
|---|---|
| `src/vector/cuda.rs` | The generic vector suites, nonbatched and batched, for `CudaVec<f64>` (`cuda`) and `CudaVec<f32>` (`cuda_f32`). Ported oxide tests: `nbatch_above_grid_y_limit`, `reductions_across_the_nstates_threshold`, `reduction_with_several_blocks_per_lane`, `reduction_above_grid_y_limit`, `reduction_nan_wins`. |
| `src/matrix/cuda.rs` | The generic matrix and dense-matrix suites, nonbatched and batched, f64 and f32. |
| `src/linear_solver/cuda/lu.rs` | `generate_lu_tests!` for f64 and f32. `test_batched_lu`, `test_cusolver_factor_batched_solve`, `test_getrs_transpose`, each for f64 and f32. The old hand-written tests are replaced. |
| `src/cuda_common.rs` | `test_gemv_plan` (moved from oxide; it runs with either feature). |

The existing `cuda` tests in `crates/diffsol` (bdf, sdirk, explicit_rk, init, linear_solver)
are not changed.

### Cleanup after review (`/simplify`)

These changes make `cuda` different from `cuda-oxide` in a small number of places:

- `CudaContext::clone_with_nbatch` shares the reduction scratch when the new `nbatch` fits in
  it. Oxide allocates a new scratch on each call. A one-lane batch view now costs no
  allocation. The mutex serializes the reductions that share it.
- `cuda_common::with_blas` calls `cublasSetStream` only when the stream changes. This also
  applies to `cuda-oxide`.
- `CudaVecRef::into_owned` uses one strided copy kernel, not one copy per lane.
- `from_element`, `CudaMat::diagonal` and `&CudaMat * Scale` do not zero memory that a kernel
  then writes.
- Code cleanups that do not change the results:
  - `window_ptr` calls `offset_ptr`.
  - Matrix `gather` calls `launch_indexed`.
  - `SmallCols::from_slice` and `SmallColsSq::from_slice` fill the by-value structs.
  - The `INDEXED_COPY` kernel macro gives the same PTX as before.
  - The repeated `nstates == 0` guards are removed: `launch_raw` already skips empty grids.
  - The 146 per-item `allow(dead_code)` gates are now one gate on each `mod tests`.
  - `build.rs` uses one `rerun-if-changed` line for the kernel directory.
  - The Justfile exports `DIFFSOL_CUDA_ARCH` once.

Review findings that I did not apply:

- Make the LU and `ReduceScratch` generic over the buffer type, so that `cuda` and
  `cuda-oxide` share them. This is an architecture change.
- Make views hold `&CudaContext`, so that each launch does not clone an `Arc`. This is a
  data-model change.
- Share `ReducePlan`, the block size constants, the root-finding fold and the triplet helpers
  between the two backends. This needs changes to the oxide files, which cannot compile here.
  Do it on the GPU machine.
- Give the constants to nvcc from Rust with `-D`, so that the C++ and Rust values cannot
  differ.
- Use a cfg flag instead of an empty PTX file when `DIFFSOL_SKIP_NVCC=1`.
- Make the LU pointer tables with a device kernel. Make the pivot broadcast one kernel.
- Remove the event in `reduce`. Add a `broadcast_src` fast path in the kernels. Use one scratch
  buffer in `root_finding`. Oxide does these the same way as `cuda` now, so the two backends
  stay comparable. Do these in both backends after parity is measured.

## 3. Status of each plan step

| Step | Status | Note |
|---|---|---|
| 1. Kernel port | Done | Not compiled with nvcc. clang compiles it (see section 4). |
| 2. build.rs | Done | |
| 3. Host code | Done | |
| 4. Remove the deprecation, docs | Done | The CHANGELOG is not changed (release-plz). |
| 5. Tests | Done | Not run: there is no GPU here. |
| 6. Benchmarks | Done (tooling) | The benchmark is not run. `lin_alg_ops.rs` stays f64 only. |
| 7. CI | No change | See section 6, item 7. |

## 4. What was checked here (macOS, no GPU, no nvcc)

The cudarc build script needs `CUDARC_CUDA_VERSION` when there is no nvcc. So each cargo
command here had `CUDARC_CUDA_VERSION=12080 DIFFSOL_SKIP_NVCC=1` before it.

| Check | Result |
|---|---|
| `cargo clippy -p diffsol-la --features cuda --all-targets -- -D warnings` | Pass |
| `cargo clippy -p diffsol --features cuda --all-targets -- -D warnings` (includes the benches) | Pass |
| `cargo clippy -p diffsol-la --all-targets -- -D warnings` (no GPU feature) | Pass |
| `cargo fmt --all -- --check` | Pass |
| Kernel syntax and template check: Homebrew clang 19, `-x cuda --cuda-device-only --cuda-gpu-arch=sm_86 -std=c++17 -O3 -Wall -Wextra`, with a stub header for the CUDA built-ins | Pass, no warnings. 68 entry points. |
| The 34 kernel names in the PTX are the same as the names in `kernel_set!` (`src/context/cuda.rs`) | Pass |
| Each `launch!` argument list against the PTX parameter list (count, size, order) | Pass (section 4a) |
| `compare_ops.py`, both modes, on a small fake criterion directory | Pass |

### What was not checked

- **nvcc did not compile the kernels.** clang and nvcc are different compilers. Errors that
  only nvcc gives are possible.
- **No test ran on a GPU.** This includes all of the generic suites, the LU tests and the
  diffsol ODE tests.
- **`cuda-oxide` did not compile.** `cuda-bindings` needs the CUDA headers. I changed
  `matrix/cuda_oxide.rs` and `linear_solver/cuda_oxide/lu.rs` to use `cuda_common`, and I
  read the changes, but they are not compiled.
- `cuda` and `cuda-oxide` were not built together.
- No benchmark ran. compute-sanitizer did not run.

### 4a. Launch argument audit

A separate read-only review compared each of the 29 `launch!` calls (20 in
`src/vector/cuda.rs`, 9 in `src/matrix/cuda.rs`) with the PTX parameter lists from the clang
build. It examined the argument count, the size of each argument, the order, the grid shape,
and the meaning against the oxide calls. Result: no mismatch.

- `SmallCols<T>` (64 B / 32 B) and `SmallColsSq<T>` (512 B / 256 B) have the same size and
  alignment as the PTX by-value parameters.
- The `reduce` block counts and the `partials` slots fit the scratch size.
- The stale reference to `cuda_kernels_common.h` in `src/matrix/mod.rs` is fixed.
- Limit (the same in oxide): `vec_root_finding` puts `nbatch` in `grid.y`. If `nbatch > 65535`,
  the launch fails and the code panics. The failure is clear; there is no memory error.

## 5. Commands on the GPU machine, in order

Run from the worktree root. Set the architecture of the GPU if it is not `sm_86`
(for example `export DIFFSOL_CUDA_ARCH=sm_89`). The Justfile recipes use `cuda_arch`, which is
`oxide_arch` (`sm_86`): change it there, or run the cargo commands directly.

1. Build and clippy:

   ```sh
   cargo clippy -p diffsol-la --features cuda --all-targets -- -D warnings
   ```

   Expected: no errors. If nvcc gives template errors, see section 6, item 1.

2. diffsol-la tests (`just cuda-test`):

   ```sh
   cargo test -p diffsol-la --features cuda
   ```

   Expected: all tests pass. The suites are the f64 (`cuda`) and f32 (`cuda_f32`) vector,
   matrix, dense-matrix and LU suites, the reduction tests and the LU path tests. To run one
   group: `cargo test -p diffsol-la --features cuda vector::cuda`.

3. diffsol tests (`just cuda-test-diffsol`):

   ```sh
   cargo test -p diffsol --features cuda
   ```

   Expected: all tests pass, as on `main`.

4. cuda-oxide still works (because of the shared `cuda_common` module). Enable the oxide git
   dependencies first (see the top of the Justfile), then:

   ```sh
   just oxide-test
   ```

   Expected: all tests pass, as on `main`. Then restore `crates/diffsol-la/Cargo.toml`.

5. Sanitizers:

   ```sh
   just cuda-sanitize memcheck
   just cuda-sanitize racecheck
   ```

   Expected: no errors. Do the reduction tests first if time is short:
   `just cuda-sanitize racecheck reduction`.

6. Benchmark comparison (needs the oxide toolchain and the oxide git dependencies):

   ```sh
   just cuda-compare-bench
   python3 crates/diffsol/benches/compare_ops.py --backends cuda,cuda_oxide
   ```

   Expected: `performance_la_report.md`. Each op must have a geomean ratio ≤ 1.05, except the
   closure ops (section 7). Examine the ops over the limit in this order: reductions
   (`squared_norm`, `norm`), `gemv`, the LU ops, then the rest.

   If `cuda` and `cuda-oxide` do not build together (section 6, item 4), do two runs with the
   same profile and save a baseline in each:

   ```sh
   CARGO_PROFILE_DEV_OPT_LEVEL=3 CARGO_PROFILE_DEV_DEBUG=0 \
     cargo bench --profile dev -p diffsol --features cuda --bench lin_alg_ops -- --save-baseline cuda
   just oxide-bench --save-baseline oxide
   ```

   Then compare the two runs by op and size. (`compare_ops.py` baseline mode matches the
   backend label too, so it does not pair `cuda` with `cuda_oxide`. Rename the label or extend
   the script if this case occurs.)

7. CI: push the branch and look at the `gpu-tests` job (section 6, item 7).

## 6. Risks: examine these first

1. **nvcc template errors.** clang accepted the code, but nvcc can be stricter. Places to
   look:
   - the `INSTANTIATE` macro: `extern "C" __global__` inside a `namespace` with a `typedef T`
   - `__restrict__` on template parameters
   - `fabs` and `isnan` on `float` (they need the CUDA C++ overloads)
   - the 64-bit `__shfl_xor_sync` on `double`
2. **f32 tolerances.** The generic suites use the same tolerances for f32 as for oxide f32.
   The oxide f32 suites pass, and the rounding order is the same, so they should pass. If an
   f32 test fails, compare it with the oxide f32 result before you change a tolerance.
3. **The `atomicMax` bit trick** (`atomic_max_into` in `common.cuh`). It is correct only when
   each value is ≥ 0 or NaN. A value of `-0.0` is skipped (`v > 0` is false). This is correct,
   because the output starts at `+0`. The tests `reduction_nan_wins` and
   `reductions_across_the_nstates_threshold` cover it.
4. **`cuda` and `cuda-oxide` in one build** (`just cuda-compare-bench`).
   - Both features use cudarc, and each has a `ScalarCuda` impl. These are shared, so they
     should not conflict.
   - `cuda-oxide` loads the primary context through cuda-core, and `cuda` loads it through
     cudarc. Both use the primary context of the device, so this should work.
   - Not tested.
5. **Reduction scratch.**
   - `partials` is `max(nbatch, target_blocks) * 8` bytes.
   - `with_nbatch` and `clone_with_nbatch` share it when the new `nbatch` fits in it.
     Otherwise they allocate a new one.
   - Contexts that share one `Arc<Mutex<ReduceScratch>>` are serialized by the mutex.
   - Look for a deadlock or a wrong size when a vector with a different `nbatch` (for example
     after `clone_with_nbatch`) runs a reduction.
6. **LU pointer caches** (`a_ptrs_bcast`, `x_ptrs`, `piv_bcast`).
   - `x_ptrs` is keyed on the lane count and on the base address of `x`. If the allocator
     gives a new vector the same address, the cache is still correct, because the pointers
     are the same.
   - `piv_bcast` is filled again after each `set_linearisation`, through `piv_dirty`.
   - The tests `test_cusolver_factor_batched_solve` and `test_getrs_transpose` cover the
     broadcast paths.
7. **CI (`.github/workflows/rust.yml`, `gpu-tests`).**
   - It uses CUDA 11.8 with the default architecture `sm_86`, the same as before.
   - CUDA 11.8 supports `-std=c++17`, `__shfl_xor_sync` and the 64-bit `atomicMax`.
   - The job now also runs the f32 suites.
   - If the CI GPU is not sm_86 or newer, the PTX does not load. This was also true before
     this change. Set `DIFFSOL_CUDA_ARCH` in the job in that case.
8. **Event tracking is off** (`disable_event_tracking` in `src/context/cuda.rs`).
   - cudarc then does not order the work between streams.
   - Each context uses one stream, and cuBLAS and cuSOLVER are bound to that stream. So this
     is correct when a user does not share buffers between contexts that have different
     streams.
   - `CudaContext::new_with_stream` permits a different stream. Examine that use case.

## 7. Known gaps

- **The closure ops stay on the host path for `cuda`.** These are `for_each_batch_mut`,
  `for_each_elem_mut`, `reduce_batch` and `reduce_elem`. In `cuda-oxide` they are Rust
  closures that run on the device. C cannot express them, so `CudaVec` uses the default
  trait implementation (copy to the host, run, copy back). Expect large ratios for the
  `for_each_batch`, `for_each_elem` and `for_each_batch_host` benchmarks. They are not part of
  the parity target.
- `lin_alg_ops.rs` benchmarks f64 only, for both backends. f32 is tested, but it is not
  benchmarked.
- `cuda-oxide`-only tests that were not ported: the timing tests, `ncu_shapes`, and the
  closure tests.

## 8. Benchmark results (fill in on the GPU machine)

GPU: ______  Driver: ______  CUDA: ______  `DIFFSOL_CUDA_ARCH`: ______

| Op | Size | cuda (ns) | cuda_oxide (ns) | Ratio | Note |
|---|---|---|---|---|---|
| axpy | | | | | |
| copy_from | | | | | |
| sub_assign | | | | | |
| add_assign | | | | | |
| squared_norm | | | | | |
| norm | | | | | |
| gemv | | | | | |
| gemv_batched | | | | | |
| gemv_cols | | | | | |
| ger_cols | | | | | |
| stage_accumulate | | | | | |
| update_backward_diff | | | | | |
| lu_factor | | | | | |
| lu_solve | | | | | |
| root_finding | | | | | |
| for_each_batch | | | | | host path (known gap) |

Geometric mean ratio over all points: ______
