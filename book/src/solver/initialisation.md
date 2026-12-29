# Initialisation

Each solver has an internal state that holds information like the current state vector, the gradient of the state vector, the current time, and the current step size. When you create a solver using the `bdf`, `tr_bdf2` or `esdirk34` methods on the `OdeSolverProblem` struct, the solver will be initialised with an initial state based on the initial conditions of the problem as well as satisfying any algebraic constraints. An initial time step will also be chosen based on your provided equations.

A consistent state has these values:

- With no mass matrix, `dy = f(y, t)`.
- With a mass matrix `M` that has no zeros on its diagonal, `dy` is the solution of `M dy = f(y, t)`.
- With algebraic variables (zeros on the diagonal of `M`), a Newton solve gives the algebraic variables. Then a linear solve gives the time derivatives of the differential variables and of the algebraic variables. The time derivative of the algebraic variables is from the time derivative of the algebraic constraints.

If you also calculate sensitivities, the sensitivities and their time derivatives obey the same rules.

Each solver's state struct implements the [`OdeSolverState`](https://docs.rs/diffsol/latest/diffsol/ode_solver/state/trait.OdeSolverState.html) trait, and if you wish to manually create and setup a state, you can use the methods on this trait to do so.

For example, say that you wish to bypass the initialisation of the state as you already have the algebraic constraints and so don't need to solve for them. You can use the `new_without_initialise` method on the `OdeSolverState` trait to create a new state without initialising it. This state assumes that the mass matrix is the identity: `dy = f(y, t)`, and the algebraic constraints are not solved. You can then use the `as_mut` method to get a mutable reference to the state and set the values manually.

If you change the state (for example, with `as_mut` or the `state_mut` method of a solver), call the [`set_consistent`](https://docs.rs/diffsol/latest/diffsol/ode_solver/state/struct.StateRefMut.html#method.set_consistent) method of `StateRefMut` to calculate `dy` again from the new `y`. For sensitivities, call `set_consistent_augmented` after `set_consistent`. You must also do this if you change the problem (for example, its parameters) and continue from the same state. In code for any solver, use the `set_consistent` method of [`OdeMethod`](https://docs.rs/diffsol/latest/diffsol/ode_solver/ode_method/trait.OdeMethod.html), or `set_consistent_sens` of `OdeMethodSens`.

```rust,ignore
{{#include ../../../examples/intro-logistic-closures/src/create_solvers_uninit.rs}}
```

Note that each state struct has a [`as_ref`](https://docs.rs/diffsol/latest/diffsol/ode_solver/state/trait.OdeSolverState.html#tymethod.as_ref) and [`as_mut`](https://docs.rs/diffsol/latest/diffsol/ode_solver/state/trait.OdeSolverState.html#tymethod.as_mut) methods that return a [`StateRef`](https://docs.rs/diffsol/latest/diffsol/ode_solver/state/struct.StateRef.html) or [`StateRefMut`](https://docs.rs/diffsol/latest/diffsol/ode_solver/state/struct.StateRefMut.html) struct respectively. These structs provide a solver-independent way to access the state values so you can use the same code with different solvers.
