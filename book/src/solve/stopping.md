# Stopping

You can stop the solver at a specific time, or when a certain event occurs (a root of the root function). How you do this depends on whether you use the high-level solve methods or manual time-stepping.

## Stopping with high-level solve methods

The high-level `solve` and `solve_dense` methods stop the solver when either the final time `tfinal` is reached, or when one of the elements of the root function returns a value that changes sign. The internal state of the solver (`t`, `y`, `dy` etc.) is set to the time that the zero-crossing occurred.

If the solve stops at a root, `solve_dense` (and `solve_dense_with_checkpointing` and `solve_dense_sensitivities`) gives the solution at the evaluation times before the root, then one more column, the stop column. The stop column is the first evaluation time at or after the root, and it holds the solution at the root time. The matrix has no columns after the stop column. In the stop column, the first-order sensitivities (`solve_dense_sensitivities`) and the second-order sensitivities (`solve_dense_second_order_sensitivities`) include the change of the root time with the parameters.

If a `reset` function is also defined, `solve` and `solve_dense` apply the reset automatically at the root time and continue integrating to the requested final time or final evaluation point. The solution at a time includes the events at that time. So in `solve_dense`, an evaluation time at the event receives the state after the reset. In the same way, `solve` applies a reset that is just after the final time (by no more than the rounding error of the root time), and its last column is then the state after the reset. The sensitivities and the adjoint methods use the same rule.

The public `solve_dense_sensitivities` method also applies resets automatically when the equations provide sensitivity-aware root and reset operators. The checkpointing methods used for adjoint sensitivities, `solve_with_checkpointing` and `solve_dense_with_checkpointing`, also apply the reset and continue. They split the checkpoints into segments at each reset, and the backwards adjoint solve applies the reset to the adjoint state at the boundary between segments.

The lower-level `step` method and the staged solves `solve_soln`, `solve_soln_sensitivities`, `solve_soln_with_checkpointing` and `solve_soln_with_sens_checkpointing` do not apply resets. They stop at a root and return `RootFound`, so that the caller can decide how to resume. The next call writes the evaluation times at the root, so after a root at the last evaluation time, also apply the reset and call the method again. Use them if the equations change at a reset (for example the model index `N` of a DiffSL model). With sensitivities, the jump at such a reset has two stages, one with the equations before the reset and one with the equations after it: see [`StateRefMut`](https://docs.rs/diffsol/latest/diffsol/struct.StateRefMut.html).

## Manual time-stepping

Stopping at a specific time is straightforward, as you can use the `set_stop_time` method on the `OdeSolverMethod` trait and then just check if the return value of the `step` method is `Ok(OdeSolverStopReason::TstopReached)`

Stopping at a certain event requires you to set a root function in your system of equations, see [Root Finding](../specify/closure/root_finding.md) for more information. During time-stepping, you can check if the solver has discovered a root by checking if the return value of the `step` method is `Ok(OdeSolverStopReason::RootFound)`. `RootFound` holds the time at which the root was found, and the index of the root that was found. You can use the `interpolate` method to obtain the solution at the root time.

```rust,ignore
{{#include ../../../examples/intro-logistic-closures/src/solve_match_step.rs}}
```
