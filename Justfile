# Build and test the `cuda-oxide` GPU backend.
#
# Prerequisites (`cargo oxide doctor` checks them): 
# the pinned nightly with `rust-src`/`rustc-dev`/`llvm-tools`,
# CUDA Toolkit 13+, LLVM 21+ with NVPTX, driver 580+, an Ampere+ GPU,
# cuda-oxide git dependencies enabled in crates/diffsol-la/Cargo.toml:
#   sed -i -e '/^cuda-oxide = /d' -e 's/^#oxide# //' crates/diffsol-la/Cargo.toml
#
# RUSTFLAGS works around a rustc ICE on this nightly:
# https://github.com/rust-lang/rust/issues/162323
#
# `oxide_rev` is the commit crates/diffsol-la/Cargo.toml pins for
# cuda-device/cuda-host, and the driver and the codegen backend must come from
# it too, so kernels and the backend that lowers them agree. Install the driver
# with:
#
#   cargo +nightly-2026-08-28 install --locked \
#     --git https://github.com/NVIDIA/cuda-rust.git --rev <oxide_rev> cargo-oxide
#
# and build the backend with `just oxide-backend`. 
#
# cargo-oxide itself uses `cargo metadata --all-features` to find backend,
# but diffsol has conflicting features so use CUDA_OXIDE_BACKEND directly 
# as below.
#
# Bump oxide_nightly/oxide_rev here, in crates/diffsol-la/Cargo.toml and in
# OXIDE_NIGHTLY/OXIDE_REV (.github/workflows/rust.yml) together.
oxide_nightly := "nightly-2026-08-28"
oxide_rev := "ec4aa4797956534578a1af010f86252a0b6d8626"
oxide_flags := "-Znext-solver=coherence"
oxide_arch := "sm_86"
oxide_backend := justfile_directory() / "target/cuda-oxide-backend/librustc_codegen_cuda.so"

# Build the codegen backend from the pinned cuda-oxide rev. Needed once per
# rev/nightly: the .so links that toolchain's librustc_driver.
oxide-backend:
    rm -rf target/cuda-oxide-src
    git clone --filter=blob:none --no-checkout \
        https://github.com/NVIDIA/cuda-rust.git target/cuda-oxide-src
    git -C target/cuda-oxide-src checkout {{oxide_rev}}
    cd target/cuda-oxide-src && cargo +{{oxide_nightly}} oxide setup
    mkdir -p target/cuda-oxide-backend
    cp "$(find target/cuda-oxide-src/crates/rustc-codegen-cuda/target \
        -name librustc_codegen_cuda.so | head -1)" {{oxide_backend}}

# Check the cuda-oxide toolchain is installed and usable.
oxide-doctor:
    CUDA_OXIDE_BACKEND="{{oxide_backend}}" cargo +{{oxide_nightly}} oxide doctor

oxide-test *ARGS:
    CARGO_PROFILE_DEV_DEBUG=0 CUDA_OXIDE_BACKEND="{{oxide_backend}}" \
        RUSTFLAGS="{{oxide_flags}}" \
        cargo +{{oxide_nightly}} oxide test --arch {{oxide_arch}} -- \
        -p diffsol-la --features cuda-oxide {{ARGS}}

# Run the cuda-oxide tests in the `diffsol` crate (the recipe above is pinned to
# `diffsol-la`; `just` would read a leading `--` as a package argument, so this is
# a second recipe rather than a parameter).
#
# `diffsol` monomorphizes the generic lane-closure kernels, so this build needs the
# CARGO_PROFILE_DEV_DEBUG=0 workaround described on `oxide-bench` below.
oxide-test-diffsol *ARGS:
    CARGO_PROFILE_DEV_DEBUG=0 CUDA_OXIDE_BACKEND="{{oxide_backend}}" \
        RUSTFLAGS="{{oxide_flags}}" \
        cargo +{{oxide_nightly}} oxide test --arch {{oxide_arch}} -- \
        -p diffsol --features cuda-oxide {{ARGS}}

# Run the GPU ensemble example (examples/performance-gpu-ensemble) on the device.
#
# `cargo oxide run` takes the package after `--`, and the workspace release profile enables
# thin LTO, which the CUDA codegen backend cannot read bitcode through ("Can't find section
# .llvmbc"). So this builds the dev profile with optimisations turned up instead.
gpu-ensemble *ARGS:
    CARGO_PROFILE_DEV_OPT_LEVEL=3 CARGO_PROFILE_DEV_DEBUG=0 \
        CUDA_OXIDE_BACKEND="{{oxide_backend}}" RUSTFLAGS="{{oxide_flags}}" \
        cargo +{{oxide_nightly}} oxide build --arch {{oxide_arch}} -- \
        -p performance-gpu-ensemble --features cuda-oxide {{ARGS}}
    ./target/debug/performance-gpu-ensemble

oxide-build *ARGS:
    CUDA_OXIDE_BACKEND="{{oxide_backend}}" RUSTFLAGS="{{oxide_flags}}" \
        cargo +{{oxide_nightly}} oxide build --arch {{oxide_arch}} -- \
        -p diffsol --features cuda-oxide {{ARGS}}

# Run the cuda-oxide benchmarks.
#
# `cargo oxide` has no `bench` subcommand, so build the bench target and run it
# with criterion's `--bench` flag.
#
# CARGO_PROFILE_DEV_DEBUG=0: a generic kernel monomorphized in a consuming crate lands in that
# crate's own PTX bundle, and `load_all_ptx_bundles_merged` merges the bundles by stripping only
# `.version`/`.target`/`.address_size`. Debug builds also carry `.file 1..N` line tables, so the
# merged module has duplicate file indices and the driver rejects it ("a PTX JIT compilation
# failed" / ptxas "Duplicate file index #1"). Dropping debug info drops the `.file` directives.
oxide-bench *ARGS:
    CARGO_PROFILE_DEV_DEBUG=0 CUDA_OXIDE_BACKEND="{{oxide_backend}}" \
        RUSTFLAGS="{{oxide_flags}}" \
        cargo +{{oxide_nightly}} oxide build --arch {{oxide_arch}} -- \
        -p diffsol --features cuda-oxide --bench lin_alg_ops
    "$(ls -t target/debug/build/diffsol/*/out/lin_alg_ops-* | grep -v '\.d$' | head -1)" \
        --bench {{ARGS}}

# Run the element-parallel ODE model benchmarks (see the note on `oxide-bench`).
oxide-bench-ode *ARGS:
    CARGO_PROFILE_DEV_DEBUG=0 CUDA_OXIDE_BACKEND="{{oxide_backend}}" \
        RUSTFLAGS="{{oxide_flags}}" \
        cargo +{{oxide_nightly}} oxide build --arch {{oxide_arch}} -- \
        -p diffsol --features cuda-oxide --bench ode_solvers_oxide
    "$(ls -t target/debug/build/diffsol/*/out/ode_solvers_oxide-* | grep -v '\.d$' | head -1)" \
        --bench {{ARGS}}

# Run the cuda-oxide tests under compute-sanitizer (memcheck or racecheck).
#
# `cargo oxide sanitize` only drives executable targets, so build the test
# binary and hand that to compute-sanitizer directly.
oxide-sanitize tool="memcheck" *ARGS:
    CUDA_OXIDE_BACKEND="{{oxide_backend}}" RUSTFLAGS="{{oxide_flags}}" \
        cargo +{{oxide_nightly}} oxide test --arch {{oxide_arch}} -- \
        -p diffsol-la --features cuda-oxide --no-run
    compute-sanitizer --tool {{tool}} --error-exitcode 1 \
        "$(ls -t target/debug/build/diffsol-la/*/out/diffsol_la-* | grep -v '\.d$' | head -1)" \
        --test-threads=1 {{ARGS}}

# ------------------------------------------------------------------------------------------
# `cuda` backend (CUDA C++ kernels, compiled by nvcc in crates/diffsol-la/build.rs).
#
# Needs only the CUDA toolkit (nvcc, cuBLAS, cuSOLVER) and a stable toolchain.
# ------------------------------------------------------------------------------------------

# The GPU architecture for nvcc: the environment value, else `oxide_arch`. Override it with
# `just DIFFSOL_CUDA_ARCH=sm_89 cuda-test`.
export DIFFSOL_CUDA_ARCH := env("DIFFSOL_CUDA_ARCH", oxide_arch)

# Run the `cuda` tests in diffsol-la (the generic suites for f64 and f32, and the kernel tests).
cuda-test *ARGS:
    cargo test -p diffsol-la --features cuda {{ARGS}}

# Run the `cuda` tests in the diffsol crate (the ODE solvers on the GPU).
cuda-test-diffsol *ARGS:
    cargo test -p diffsol --features cuda {{ARGS}}

# Run the `cuda` tests under compute-sanitizer (memcheck or racecheck).
cuda-sanitize tool="memcheck" *ARGS:
    cargo test -p diffsol-la --features cuda --no-run
    compute-sanitizer --tool {{tool}} --error-exitcode 1 \
        "$(ls -t target/debug/deps/diffsol_la-* | grep -v '\.d$' | head -1)" \
        --test-threads=1 {{ARGS}}

# Run the `cuda` linear-algebra benchmarks alone (release profile).
cuda-bench *ARGS:
    cargo bench -p diffsol --features cuda \
        --bench lin_alg_ops -- {{ARGS}}

# Benchmark `cuda` and `cuda-oxide` in one binary, so both backends get the same build
# profile and the same run. Then compare them with
#   python3 crates/diffsol/benches/compare_ops.py --backends cuda,cuda_oxide
#
# Needs the cuda-oxide prerequisites (see the top of this file). The build uses the dev
# profile with opt-level 3 for the reasons on `gpu-ensemble` and `oxide-bench`.
cuda-compare-bench *ARGS:
    CARGO_PROFILE_DEV_OPT_LEVEL=3 CARGO_PROFILE_DEV_DEBUG=0 \
        CUDA_OXIDE_BACKEND="{{oxide_backend}}" RUSTFLAGS="{{oxide_flags}}" \
        cargo +{{oxide_nightly}} oxide build --arch {{oxide_arch}} -- \
        -p diffsol --features cuda,cuda-oxide --bench lin_alg_ops
    "$(ls -t target/debug/build/diffsol/*/out/lin_alg_ops-* | grep -v '\.d$' | head -1)" \
        --bench {{ARGS}}

# Check diffsol-la and diffsol-c for undefined behaviour with Miri, on x86_64 Linux (Miri
# can run this target on any host). Needs `rustup +nightly component add miri`.
#
# `miri` runs the reduced tests of the scheduled Miri CI job (.github/workflows/miri.yml).
# `miri-full` runs all the tests with all their combinations: this takes many hours.
# Extra ARGS go to the test binaries, for example a test name filter.
#
# Miri cannot run foreign or JIT code, so diffsol-c uses `external-dynamic` with no diffsl
# backend. Use `cargo +nightly miri nextest run` (with cargo-nextest installed) in place of
# `cargo +nightly miri test` to run the tests in parallel processes.
#
# As in CI, Miri uses Tree Borrows and strict provenance, unless MIRIFLAGS is set.
# As in CI, the faer sparse LU tests are skipped: dyn-stack 0.13.2 has UB under Tree Borrows
# (TODO: remove the skip when dyn-stack has a fix).
# `miri-threads` runs the thread tests of diffsol-c with 64 thread schedules.
miri_target := "x86_64-unknown-linux-gnu"
miri_flags := env("MIRIFLAGS", "-Zmiri-strict-provenance -Zmiri-tree-borrows")
miri_c_features := "--no-default-features --features external-dynamic"

miri *ARGS:
    MIRIFLAGS="{{miri_flags}}" cargo +nightly miri test --target {{miri_target}} --no-fail-fast -p diffsol-la -- --skip linear_solver::faer::sparse_lu:: {{ARGS}}
    MIRIFLAGS="{{miri_flags}}" cargo +nightly miri test --target {{miri_target}} --no-fail-fast -p diffsol-c {{miri_c_features}} -- {{ARGS}}

miri-full *ARGS:
    DIFFSOL_MIRI_FULL=1 {{just_executable()}} miri {{ARGS}}

miri-threads *ARGS:
    MIRIFLAGS="{{miri_flags}} -Zmiri-many-seeds=0..64" \
        cargo +nightly miri test --target {{miri_target}} -p diffsol-c {{miri_c_features}} \
        --lib -- tensor::tests::tensors_move_to_other_threads tensor::tests::threads_ {{ARGS}}
