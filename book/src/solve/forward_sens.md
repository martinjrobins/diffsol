# Forward Sensitivities

The [`SensitivitiesOdeSolverMethod`](https://docs.rs/diffsol/latest/diffsol/ode_solver/sensitivities/trait.SensitivitiesOdeSolverMethod.html) trait provides a way to compute the forward sensitivities of the solution of an ODE problem, using its `solve_dense_sensitivities` method.

This method computes both the solution and the sensitivities at the same time, at the time-points provided by the user. These are returned as a tuple with three items:

- A matrix of the solution at each time-point, where each column corresponds to a time-point and each row corresponds to a state variable.
- a `Vec` of matrices containing the sensitivities at each time-point. Each element of the outer vector corresponds to the sensitivities for each parameter, and each column of the inner matrix corresponds to a time-point.
- the reason that the solver stopped (an `OdeSolverStopReason`), see [Stopping](./stopping.md).

```rust,ignore
{{#include ../../../examples/intro-logistic-closures/src/solve_fwd_sens.rs}}
```

## Sensitivities in chosen directions

By default, diffsol calculates one sensitivity for each parameter. If you need a Jacobian-vector product, or only a few directions in a model with many parameters, set a seed with [`OdeBuilder::sens_seed`](https://docs.rs/diffsol/latest/diffsol/ode_solver/builder/struct.OdeBuilder.html#method.sens_seed). The seed is a batched vector: each lane \\(p_k\\) is one direction, with one element for each parameter. The sensitivity \\(s_k\\) in direction \\(k\\) then obeys

$$
M \frac{ds_k}{dt} = J s_k + f_p p_k, \quad s_k(0) = \frac{dy_0}{dp} p_k
$$

To calculate the derivative with respect to the initial state, make the initial values parameters of the model. A direction can then select initial values, other parameters, or a mix of the two. The example below has three parameters: \\(r\\), \\(K\\) and the initial value \\(y_0\\). It has two directions: \\(p_0 = (1, 2, 0)\\), which mixes \\(r\\) and \\(K\\), and \\(p_1 = (0, 0, 1)\\), which gives \\(dy/dy_0\\).

```rust,ignore
{{#include ../../../examples/intro-logistic-closures/src/problem_fwd_sens_seed.rs}}
```

If the problem has batches, give all the directions of the first batch, then those of the second batch, and so on: direction \\(k\\) of batch \\(b\\) is lane `b * ndirections + k`.

The `Vec` of sensitivities then has one matrix for each direction. The cost depends on the number of directions, not on the number of parameters.

```rust,ignore
{{#include ../../../examples/intro-logistic-closures/src/solve_fwd_sens_seed.rs}}
```
