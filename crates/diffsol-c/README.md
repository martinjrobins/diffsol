# diffsol-c

A runtime-typed wrapper and C API around [diffsol](https://github.com/martinjrobins/diffsol).

Where the `diffsol` crate selects its scalar, matrix, and solver types at compile
time via generics, `diffsol-c` exposes them as runtime choices behind a C-compatible
interface, making diffsol usable from C and other languages via FFI.

The crate is built as a C dynamic library and a Rust library
(`crate-type = ["cdylib", "rlib"]`). A C static library is made on request (see below).

## What's in this crate

- Runtime selection of scalar / matrix / linear-solver / ODE-solver types.
- A C API for building and solving ODE/DAE problems.
- First-order sensitivities and adjoints (continuous and discrete), and second-order ones (Hessians
  and Hessian-vector products) with the LLVM backend or C callbacks.
- Integration with the [DiffSL](https://martinjrobins.github.io/diffsl/) DSL for
  specifying equations.

## Features

- `diffsl-cranelift`: DiffSL with the Cranelift JIT backend.
- `diffsl-llvm15` … `diffsl-llvm21`: DiffSL with the corresponding LLVM backend, linked
  statically.
- `diffsl-llvm15-prefer-dynamic` … `diffsl-llvm21-prefer-dynamic`: the same, but link the shared
  LLVM library (`libLLVM`) if it is available.
- `diffsl-external-f64` / `diffsl-external-f32` / `diffsl-external-dynamic`:
  externally compiled DiffSL modules.
- `suitesparse`: enable the KLU sparse direct solver (via `diffsol/suitesparse`).
- `cuda`: the `cuda_dense` matrix type, which solves on an NVIDIA GPU with the C callbacks
  (via `diffsol/cuda`; needs `nvcc`). The callbacks get views of device memory, and each view
  has the `device` field `{ DIFFSOL_DEVICE_CUDA, id, stream }`. A callback launches its
  kernel on that stream. In C, pass `DIFFSOL_MATRIX_TYPE_CUDA_DENSE` and the
  device to `diffsol_ode_new_callbacks_f64/f32`; in Rust the matrix type is
  `MatrixType::CudaDense { device }`. The params must be a device
  tensor (`diffsol_tensor_view_col_major` with the same matrix type and device), and the
  outputs are device tensors.
  With an LLVM backend, DiffSL code (`new_jit`) also runs on the GPU with `cuda_dense`. The other
  DiffSL backends do not support it.
- `wasm`: WebAssembly support.

## Use from C

On Debian 12+ and Ubuntu 22.04+, you can install the library as Debian packages
(`libdiffsol<version>` and `libdiffsol-dev`, which install the library as `libdiffsol.so`). See the book chapter
[The C API](https://martinjrobins.github.io/diffsol/use/c_api.html). The packaging is in
`debian/`.

To build the library yourself:

A build of this crate makes these files in `target/<profile>`:

- The dynamic library: `libdiffsol_c.so` (Linux), `libdiffsol_c.dylib` (macOS), or
  `diffsol_c.dll` with the import library `diffsol_c.dll.lib` (Windows).
- `include/diffsol.h`: the C header. The build script makes it with
  [cbindgen](https://github.com/mozilla/cbindgen). The header agrees with the features of the
  build. It defines a macro for each enabled feature, for example `DIFFSOL_DIFFSL_CRANELIFT`.

Link with the dynamic library:

```sh
cargo build -p diffsol-c --release --features diffsl-cranelift
cc main.c -I target/release/include -L target/release -ldiffsol_c -lm \
   -Wl,-rpath,target/release -o main
```

Or make and link the static library `libdiffsol_c.a` (`diffsol_c.lib` on Windows). Then also
link the system libraries that the static library needs. This command makes the static library,
and lists the system libraries for your platform and features:

```sh
cargo rustc -p diffsol-c --release --lib --features diffsl-cranelift --crate-type staticlib \
    -- --print native-static-libs
```

For example, on macOS:

```sh
cc main.c -I target/release/include target/release/libdiffsol_c.a -lc++ -liconv -lm -o main
```

The book chapter [The C API](https://martinjrobins.github.io/diffsol/use/c_api.html) gives
more details. The directory `examples/diffsol-c-logistic/c` of the workspace has three
examples, and the script `run_examples.sh`, which compiles and runs them against a Cargo
build. From the root of the workspace:
`examples/diffsol-c-logistic/c/run_examples.sh target/debug`. The CI runs it on Linux, macOS
and Windows.

- `logistic_callbacks.c`: give the equations as C callbacks (`diffsol_ode_new_callbacks_f64`).
- `logistic_callbacks_second_order.c`: give also the second derivatives as C callbacks, and
  calculate the gradient and the Hessian of a loss.
- `logistic_diffsl_jit.c`: give the equations as DiffSL code, which the library compiles at run
  time (`diffsol_ode_new_jit`). This needs a JIT backend feature.
- `logistic_second_order.c`: calculate the gradient and the Hessian of a loss with DiffSL code
  (`diffsol_ode_solve_adjoint2_fwd` and `diffsol_ode_solve_adjoint2_bkwd`). This needs an LLVM
  backend feature.

## Links

- Main crate: <https://crates.io/crates/diffsol>
- Documentation: <https://docs.rs/diffsol-c>
- Book: <https://martinjrobins.github.io/diffsol/>

## License

Licensed under the MIT license. See the [repository](https://github.com/martinjrobins/diffsol) for details.
