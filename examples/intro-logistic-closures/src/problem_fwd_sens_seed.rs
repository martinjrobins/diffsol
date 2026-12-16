use crate::{C, M, T, V};
use diffsol::{OdeBuilder, OdeEquationsImplicitSens, OdeSolverProblem};

pub fn problem_fwd_sens_seed(
) -> OdeSolverProblem<impl OdeEquationsImplicitSens<M = M, V = V, T = T, C = C>> {
    // the parameters are r, K and the initial value y0
    OdeBuilder::<M>::new()
        .p(vec![1.0, 10.0, 0.1])
        // two directions, one after the other: 1 * r + 2 * K, and y0
        .sens_seed(vec![1.0, 2.0, 0.0, 0.0, 0.0, 1.0], 2)
        .rhs_sens_implicit(
            |x, p, _t, y| y[0] = p[0] * x[0] * (1.0 - x[0] / p[1]),
            |x, p, _t, v, y| y[0] = p[0] * v[0] * (1.0 - 2.0 * x[0] / p[1]),
            |x, p, _t, v, y| {
                y[0] = v[0] * x[0] * (1.0 - x[0] / p[1]) + v[1] * p[0] * x[0] * x[0] / (p[1] * p[1])
            },
        )
        .init_sens(|p, _t, y| y[0] = p[2], |_p, _t, v, y| y[0] = v[2], 1)
        .build()
        .unwrap()
}
