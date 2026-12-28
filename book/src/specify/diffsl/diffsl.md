# DiffSL

Many ODE libraries allow you to specify your ODE system using the host language, for example an ODE library written in C might allow you to write a C function for your RHS equations. However, this has limitations if you want to wrap this library in a higher level language like Python or R, how then do you provide the RHS functions?

For this usecase we have designed a Domain Specific Language (DSL) called DiffSL that can be used to specify the problem. DiffSL is not a general purpose language but is tightly constrained to
the specification of a system of ordinary differential equations. It features a relatively simple syntax that consists of writing a series of tensors (dense or sparse) that represent the equations of the system.

## DiffSL syntax

For more detail on the syntax of DiffSL see the [DiffSL book](https://martinjrobins.github.io/diffsl/). This section will focus on how to use DiffSL to specify a problem in diffsol.

## Creating a DiffSL problem

To create a DiffSL problem, use the [`build_from_diffsl::<CG>`](https://docs.rs/diffsol/latest/diffsol/ode_solver/builder/struct.OdeBuilder.html#method.build_from_diffsl) method on the [`OdeBuilder`](https://docs.rs/diffsol/latest/diffsol/ode_solver/builder/struct.OdeBuilder.html) struct, and give it a `&str` that contains the DiffSL code. The DiffSL code is then parsed and compiled into native machine code using either the LLVM or Cranelift backends. The `CG` type parameter specifies the backend that you want to use to compile the DiffSL code. The `CraneliftJitModule` backend is behind the `diffsl-cranelift` feature flag. The faster [`LlvmModule`](https://docs.rs/diffsl/latest/diffsl/struct.LlvmModule.html) backend is behind one of the `diffsl-llvm*` feature flags (`diffsl-llvm15` to `diffsl-llvm21`, see the diffsol `Cargo.toml` for the full list), depending on the version of LLVM you have installed. Each of these features also has a `-prefer-dynamic` variant (e.g. `diffsl-llvm18-prefer-dynamic`).

To set the compile options ([`DiffSlCompileOptions`](https://docs.rs/diffsol/latest/diffsol/ode_equations/diffsl/struct.DiffSlCompileOptions.html)), call the [`diffsl_options`](https://docs.rs/diffsol/latest/diffsol/ode_solver/builder/struct.OdeBuilder.html#method.diffsl_options) method of the builder before `build_from_diffsl`. For example, set `second_order` to also compile the second derivatives, which the second-order sensitivities and adjoints need (LLVM backend only).

For example, here is an example of specifying a simple logistic equation using DiffSL:

```rust,ignore
{{#include ../../../../examples/intro-logistic-diffsl/src/main.rs}}
```
