# The C API

The [`diffsol-c`](https://crates.io/crates/diffsol-c) crate wraps the
[dynamic dispatch API](./dynamic_dispatch_api.md) as `extern "C"` functions so that they can be called from C code.
A language that can call C functions (for example with `ctypes`, `cffi` or a foreign
function interface) can also be used.

## Install the Debian packages

On Debian 12 (bookworm) and 13 (trixie), and on Ubuntu 22.04 (jammy) and 24.04 (noble), for
amd64 and arm64, you can install the library with apt. You do not need Rust. There are two
packages:

- `libdiffsol<soversion>`, for example `libdiffsol0.9` for diffsol-c 0.9.x: the shared library `libdiffsol.so`. Before version 1.0, the soversion is the major and minor version of diffsol-c. The
  library has the Cranelift and LLVM JIT backends, and it can load DiffSL code that was compiled
  before. It uses the LLVM library of the distribution: `libllvm19` on Debian 12, Debian 13 and
  Ubuntu 24.04, and `libllvm15` on Ubuntu 22.04. apt installs it as a dependency.
- `libdiffsol-dev`: the header `diffsol.h`, the pkg-config file `diffsol.pc`, and the link to the
  shared library. Install this package to compile programs.

Add the APT repository of diffsol, then install the development package:

```sh
curl -1sLf 'https://dl.cloudsmith.io/public/martinjrobins/diffsol/setup.deb.sh' | sudo -E bash
sudo apt install libdiffsol-dev
```

You can also get the packages from the assets of the diffsol-c
[GitHub release](https://github.com/martinjrobins/diffsol/releases). There are packages for each
distribution: the codename of the distribution is part of the package version, for example
`libdiffsol0.9_0.9.0-1~noble_amd64.deb`. Install the two packages of your distribution and
architecture, for example on Ubuntu 24.04:

```sh
sudo apt install ./libdiffsol0.9_*~noble_amd64.deb ./libdiffsol-dev_*~noble_amd64.deb
```

Then compile and link a program with pkg-config:

```sh
cc main.c $(pkg-config --cflags --libs diffsol) -lm -o main
```

The packages install the library as `libdiffsol.so`, so a program links with `-ldiffsol`. A
library that you build with Cargo has the name `libdiffsol_c.so` (see below), so a program links
with `-ldiffsol_c`. The header and the functions are the same.

## Build the library

Build the crate with Cargo. By default the ODE equations can be supplied as C callbacks.
You can also supply the equations using DiffSL via the additional features:

- `diffsl-cranelift`: compile DiffSL code at runtime with the Cranelift JIT backend.
- `diffsl-llvm15` to `diffsl-llvm21`: compile DiffSL code at runtime with LLVM. LLVM of that
  version must be on the build machine. These features link LLVM statically.
- `diffsl-llvm15-prefer-dynamic` to `diffsl-llvm21-prefer-dynamic`: the same, but link the
  shared LLVM library (`libLLVM`) if it is available. Use these to depend on the LLVM package of
  a Linux distribution. The library is then much smaller, but the LLVM library must be installed
  where the program runs.
- `diffsl-external-dynamic` (default): load DiffSL code that was compiled before, from a dynamic
  library.
- `suitesparse`: add the KLU sparse linear solver.

```sh
cargo build -p diffsol-c --release --features diffsl-cranelift
```

The build makes these files in `target/release`:

| File | Description |
| --- | --- |
| `include/diffsol.h` | The C header. |
| `libdiffsol_c.so` (Linux), `libdiffsol_c.dylib` (macOS) | The dynamic library. |
| `diffsol_c.dll` and `diffsol_c.dll.lib` (Windows) | The dynamic library and its import library. |

The build script makes the header with [cbindgen](https://github.com/mozilla/cbindgen). The
header agrees with the features of the build. It defines a macro for each enabled feature, for
example `DIFFSOL_DIFFSL_CRANELIFT`. The functions of a feature are only in the header when the
macro of that feature is defined. Thus C code can use `#ifdef` to find which features the
library has.

## Compile and link a C program

Link with the dynamic library. On Linux and macOS:

```sh
cc main.c -I target/release/include -L target/release -ldiffsol_c -lm \
   -Wl,-rpath,$PWD/target/release -o main
```

The `-rpath` option tells the program where to find the library at runtime. You can also put
the library in a directory that the system searches, or use `LD_LIBRARY_PATH` (Linux) or
`DYLD_LIBRARY_PATH` (macOS).

On Windows, with MSVC:

```bat
cl main.c /I target\release\include target\release\diffsol_c.dll.lib
```

At runtime, `diffsol_c.dll` must be in the same directory as the program, or in a directory in
`PATH`.

### Static library

A static library is made only on request. This command makes it, and lists the system
libraries that a program must also link with:

```sh
cargo rustc -p diffsol-c --release --lib --features diffsl-cranelift --crate-type staticlib \
    -- --print native-static-libs
```

The static library is `target/release/libdiffsol_c.a` (`diffsol_c.lib` on Windows). Link it,
and the system libraries that the command lists. For example, on macOS:

```sh
cc main.c -I target/release/include target/release/libdiffsol_c.a -lc++ -liconv -lm -o main
```

## How to use the API

All C API functions use the same rules:

- A function that can fail returns an `int32_t` status: `DIFFSOL_OK` (0) on success, or a
  negative value (`DIFFSOL_ERR`, `DIFFSOL_BAD_ARG`) on failure. A constructor returns `NULL` on
  failure.
- After a failure, `diffsol_last_error_message()` gives a description of the error. The error is
  kept for each thread.
- The library owns each object that it returns, for example an `OdeWrapper`, a
  `SolutionWrapper` or a `Tensor`. Free each object with its free function, for example
  `diffsol_ode_free`.
- The enum values are `int32_t` constants in the header, for example
  `DIFFSOL_MATRIX_TYPE_NALGEBRA_DENSE`, `DIFFSOL_LINEAR_SOLVER_TYPE_DEFAULT`,
  `DIFFSOL_ODE_SOLVER_TYPE_BDF` and `DIFFSOL_JIT_BACKEND_TYPE_CRANELIFT`.
- A solution array (`Tensor`) gives a pointer to its data, its dimensions and its strides.
  The strides are in bytes. A `Tensor` shares the data of the solution, with no copy, and stays
  valid after you free the `SolutionWrapper`.
- The arrays use the column-major order of diffsol: the first axis changes fastest.
- An ODE has `nbatch` lanes. The last axis of an array of lanes is
  always the lane, also when `nbatch` is 1. A state or a parameter vector is an `n x nbatch`
  array. The solution values `ys` are an `nout x nt x nbatch` array. The times `ts` are an `nt`
  array, because all the lanes use the same times.
- A function that takes lanes of values (for example `params`) takes a `const TensorView *`
  with the shape `[len, lanes]`. The number of lanes is the `nbatch` of the ODE, or 1.
  If 1, one lane is used for all the lanes of the ODE. Use `diffsol_tensor_view_col_major` to make
  a `TensorView` of a column-major array in the memory of an ODE with a given matrix type, or
  `diffsol_tensor_view` to make a view of a `Tensor` that the library returned. The times
  `t_eval` are a view with the shape `[nt]`, in host or device memory.
- With `DIFFSOL_MATRIX_TYPE_CUDA_DENSE` (the `cuda` feature), pass the CUDA device as the last
  argument of `diffsol_ode_new_callbacks_f64/f32` and `diffsol_tensor_view_col_major`.
  All input/output tensors must be in device memory, except `t_eval`, which can be in either. Include `cuda.h` before `diffsol.h`.

The functions are in these modules of the crate documentation:

- [ode_c](https://docs.rs/diffsol-c/latest/diffsol_c/ode_c/index.html): configure, solve and
  free `OdeWrapper` handles.
- [ode_callbacks_c](https://docs.rs/diffsol-c/latest/diffsol_c/ode_callbacks_c/index.html):
  create an `OdeWrapper` from equations that C callbacks give.
- [ode_diffsl_c](https://docs.rs/diffsol-c/latest/diffsol_c/ode_diffsl_c/index.html): create an
  `OdeWrapper` from DiffSL code (JIT) or from DiffSL code that was compiled before.
- [solution_wrapper_c](https://docs.rs/diffsol-c/latest/diffsol_c/solution_wrapper_c/index.html):
  get the solution data, and free `SolutionWrapper` handles.
- [ode_options_c](https://docs.rs/diffsol-c/latest/diffsol_c/ode_options_c/index.html) and
  [initial_condition_options_c](https://docs.rs/diffsol-c/latest/diffsol_c/initial_condition_options_c/index.html):
  get and set the solver options.
- [matrix_type_c](https://docs.rs/diffsol-c/latest/diffsol_c/matrix_type_c/index.html),
  [scalar_type_c](https://docs.rs/diffsol-c/latest/diffsol_c/scalar_type_c/index.html),
  [linear_solver_type_c](https://docs.rs/diffsol-c/latest/diffsol_c/linear_solver_type_c/index.html),
  [ode_solver_type_c](https://docs.rs/diffsol-c/latest/diffsol_c/ode_solver_type_c/index.html)
  and [jit_c](https://docs.rs/diffsol-c/latest/diffsol_c/jit_c/index.html): the enum values,
  their names, and their checks.
- [adjoint_checkpoint_c](https://docs.rs/diffsol-c/latest/diffsol_c/adjoint_checkpoint_c/index.html):
  free the checkpoint of an adjoint solve.
- [adjoint2_checkpoint_c](https://docs.rs/diffsol-c/latest/diffsol_c/adjoint2_checkpoint_c/index.html):
  free the checkpoint of a second-order adjoint solve.
- [vjp2_checkpoint_c](https://docs.rs/diffsol-c/latest/diffsol_c/vjp2_checkpoint_c/index.html):
  free the checkpoint of a second-order discrete adjoint solve.
- [tensor_c](https://docs.rs/diffsol-c/latest/diffsol_c/tensor_c/index.html): read and
  free `Tensor` data.
- [error_c](https://docs.rs/diffsol-c/latest/diffsol_c/error_c/index.html): get and clear the
  error of the thread.
- [string_c](https://docs.rs/diffsol-c/latest/diffsol_c/string_c/index.html): allocate and free
  strings that Rust owns.

## Example: equations from C callbacks

The example
[logistic_callbacks.c](https://github.com/martinjrobins/diffsol/blob/main/examples/diffsol-c-logistic/c/logistic_callbacks.c)
solves the logistic equation \\(dy/dt = r \cdot y \cdot (1 - y)\\), with equations that C
functions give. It does not need DiffSL.

The library calls each callback one time for all the lanes of the ODE. Each callback gets its
inputs as `const TensorView *` views, writes its output through a `TensorViewMut *` view `y`,
and returns `0` on success. Its last argument is the `user_data` pointer of the descriptor.

Each view has the fields `ptr`, `dtype`, `ndim`, `shape` and `strides` (in bytes), and the shape
`[n, P, B]`. Element `i` of lane `(k, b)` is at `ptr + i * strides[0] + k * strides[1] +
b * strides[2]`. `B` is the number of lanes of the ODE (`nbatch`). `P` is 1, except in
sensitivity and adjoint solves, where the solver can calculate more than one product for each
lane in one call. An input that has the same values for all `k` (or all lanes) has a stride of
0 on that axis, so a callback that uses the strides does not need to know which inputs are
broadcast. The views show the data of the solver with no copy.

The
[ode_callbacks module](https://docs.rs/diffsol-c/latest/diffsol_c/ode_callbacks/index.html)
gives the value of `n` for each argument of each callback, the sign conventions of the adjoint
callbacks, and the ownership rules of `user_data`.

```c
{{#include ../../../examples/diffsol-c-logistic/c/logistic_callbacks.c:callbacks}}
```

Put the callbacks in a `DiffsolOdeCallbacksF64` descriptor, and create the solver. Only `rhs`
and `init` are necessary for an explicit solver like Tsit45. A `NULL` callback is not given. If a solve needs a callback that is
not given, the solve returns an error that gives the name of the callback. For example, the
implicit methods (such as BDF) need `rhs_jac`.

```c
{{#include ../../../examples/diffsol-c-logistic/c/logistic_callbacks.c:create}}
```

Solve, and read the solution:

```c
{{#include ../../../examples/diffsol-c-logistic/c/logistic_callbacks.c:solve}}
```

## Example: equations from C callbacks on a GPU

The example
[logistic_callbacks_cuda.cu](https://github.com/martinjrobins/diffsol/blob/main/examples/diffsol-c-logistic/c/logistic_callbacks_cuda.cu)
solves the same equation on an NVIDIA GPU, for two values of \\(r\\) at the same time (two
lanes). The library must have the `cuda` feature, and the program is compiled with `nvcc`.

With the matrix type `DIFFSOL_MATRIX_TYPE_CUDA_DENSE`, the views that the callbacks get point to
device memory, and each view has the `device` field `{ DIFFSOL_DEVICE_CUDA, id, stream }`. Each
callback launches a kernel on `y->device.stream`, the stream that the solver uses, and returns
without waiting for it: the solver orders its own work after the kernel on the same stream. Use
the strides of the views in the kernel, as in the CPU example. Return a non-zero value if the
launch fails. An error inside the kernel shows up at the next synchronization of the stream.

```cpp
{{#include ../../../examples/diffsol-c-logistic/c/logistic_callbacks_cuda.cu:callbacks}}
```

Create the solver with the CUDA matrix type and the device:

```cpp
{{#include ../../../examples/diffsol-c-logistic/c/logistic_callbacks_cuda.cu:create}}
```

The params must be in the memory of the same device. Make their view with
`diffsol_tensor_view_col_major`, with the CUDA matrix type and the device. The view uses the
legacy default stream of the device, which the solver also uses. Write the data on that
stream, or synchronize the stream that wrote it before the call: the solver does not wait for a
non-blocking stream, and could read the data before it is written.
The library copies the params during the call, so you can free them after it. The times can
be in host or device memory. The solution arrays are in device memory: copy them to the host
to read them. Work on their stream (`device.stream` of the array) may still be writing them, so
read them on that stream or synchronize it first.

```cpp
{{#include ../../../examples/diffsol-c-logistic/c/logistic_callbacks_cuda.cu:solve}}
```

You can also give the equations as DiffSL code with the CUDA matrix type (see the next example). The
library must also have an LLVM backend (`diffsl-llvm*`), and it compiles the model for the GPU.
A solver from this code can be serialized. A library with the `cuda` feature but no LLVM backend can load it
again, on any device with compute capability 7.0 or later.

## Example: DiffSL code with the JIT

The example
[logistic_diffsl_jit.c](https://github.com/martinjrobins/diffsol/blob/main/examples/diffsol-c-logistic/c/logistic_diffsl_jit.c)
solves the same equation from DiffSL code. The library compiles the code at runtime. Thus the
library must have a JIT backend (`diffsl-cranelift` or `diffsl-llvm*`).

```c
{{#include ../../../examples/diffsol-c-logistic/c/logistic_diffsl_jit.c:code}}
```

Select a JIT backend that the library has, and create the solver:

```c
{{#include ../../../examples/diffsol-c-logistic/c/logistic_diffsl_jit.c:create}}
```

The DiffSL constructors (`diffsol_ode_new_jit`, `diffsol_ode_new_external` and `diffsol_ode_new_external_dynamic`) do not have a scalar type argument. They always use `f64`.

The last argument of `diffsol_ode_new_jit` (`nbatch`) is the number of lanes: independent copies of the
system, each with its own parameters, that the solver integrates together. With more than one lane, all
lanes must stop at the same times: the `stop` tensor cannot depend on the state, and the parameters that it
depends on must be the same in every lane. The `reset` tensor can be different in each lane.

The solve is the same as in the callbacks example.

## Example: second derivatives

The example
[logistic_second_order.c](https://github.com/martinjrobins/diffsol/blob/main/examples/diffsol-c-logistic/c/logistic_second_order.c)
calculates the gradient and the Hessian of a loss with respect to the parameters. The library
must have an LLVM backend (`diffsl-llvm*`), because the other backends do not compile second
derivatives. Set the `second_order` argument of `diffsol_ode_new_jit` to 1:

```c
{{#include ../../../examples/diffsol-c-logistic/c/logistic_second_order.c:create}}
```

Then solve forward, and solve backward with the derivatives of the loss with respect to the
outputs:

```c
{{#include ../../../examples/diffsol-c-logistic/c/logistic_second_order.c:solve}}
```

`diffsol_ode_solve_vjp2_fwd` and `diffsol_ode_solve_vjp2_bkwd` have the same arguments and outputs,
but use the [discrete adjoint](../solve/adjoint_sens.md). They are usually faster, but they use more
memory if the solve has many steps. Free their checkpoint with `diffsol_vjp2_checkpoint_free`.

`diffsol_ode_solve_continuous_adjoint2` gives the same for the integral of each output, and
`diffsol_ode_solve_fwd_sens2` gives the second-order sensitivities of the outputs (read them with
`diffsol_solution_wrapper_get_sens2`).

### Second derivatives of C callbacks

Equations from C callbacks can also give second derivatives. This does not need LLVM. The example
[logistic_callbacks_second_order.c](https://github.com/martinjrobins/diffsol/blob/main/examples/diffsol-c-logistic/c/logistic_callbacks_second_order.c)
calculates the same gradient and Hessian. For the right-hand side \\(F(x, p, t)\\), the adjoint needs
the two callbacks below. It also needs `init_sens_hess_adjoint` for the initial state, and the
equivalent callbacks of the `out`, `root` and `reset` functions, if the model has them.

```c
{{#include ../../../examples/diffsol-c-logistic/c/logistic_callbacks_second_order.c:callbacks}}
```

Put them in the descriptor, together with the first derivatives:

```c
{{#include ../../../examples/diffsol-c-logistic/c/logistic_callbacks_second_order.c:create}}
```

The solve is the same as with DiffSL. The second-order forward sensitivities
(`diffsol_ode_solve_fwd_sens2`) need the `*_hess` callbacks. If a solve needs a callback that is
not given, the error gives its name. If a function is linear, its Hessian callbacks must write
zeros.

## Run the examples

Build the library, then compile and run an example. On Linux and macOS:

```sh
cargo build -p diffsol-c --features diffsl-cranelift
cc examples/diffsol-c-logistic/c/logistic_diffsl_jit.c -I target/debug/include \
   -L target/debug -ldiffsol_c -lm -Wl,-rpath,$PWD/target/debug -o logistic_diffsl_jit
./logistic_diffsl_jit
```

The script `examples/diffsol-c-logistic/c/run_examples.sh` compiles and runs the examples
against a Cargo build. It runs the JIT example only if the library has a JIT backend, and also
runs it with LLVM if the library has LLVM. It runs the DiffSL second-order example only if the
library has LLVM. It compiles and runs the CUDA example with `nvcc` if
the library has the `cuda` feature (not on Windows). The CI runs it on Linux, macOS and Windows
(in Git Bash, with MSVC), and on a GPU runner with the `cuda` feature.

```sh
cargo build -p diffsol-c --features diffsl-cranelift
examples/diffsol-c-logistic/c/run_examples.sh target/debug
```

The JIT example uses Cranelift if the library has it. To select the backend, set the environment
variable `DIFFSOL_JIT_BACKEND` to `cranelift` or `llvm`.
