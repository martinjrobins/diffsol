use super::exact_solution;
use crate::{
    ode_solver::problem::OdeSolverSolution, DenseMatrix, OdeBuilder, OdeEquationsImplicit,
    OdeSolverProblem,
};
use num_traits::{FromPrimitive, One};

// dy/dt = y^2
fn rhs<M: DenseMatrix>(x: &[M::T], _p: &[M::T], _t: M::T, y: &mut [M::T]) {
    for (y, x) in y.iter_mut().zip(x.iter()) {
        *y = *x * *x;
    }
}

// Jv = 2yv
fn rhs_jac<M: DenseMatrix>(x: &[M::T], _p: &[M::T], _t: M::T, v: &[M::T], y: &mut [M::T]) {
    let two = M::T::from_f64(2.).unwrap();
    for ((y, x), v) in y.iter_mut().zip(x.iter()).zip(v.iter()) {
        *y = two * *x * *v;
    }
}

#[allow(clippy::type_complexity)]
pub fn dydt_y2_problem<M: DenseMatrix + 'static>(
    use_coloring: bool,
    size: usize,
) -> (
    OdeSolverProblem<impl OdeEquationsImplicit<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let y0 = -200.;
    let problem = OdeBuilder::<M>::new()
        .use_coloring(use_coloring)
        .rtol(1e-4)
        .rhs_implicit(rhs::<M>, rhs_jac::<M>)
        .init(move |_p, _t, y| y.fill(M::T::from_f64(y0).unwrap()), size)
        .build()
        .unwrap();
    // y = y0 / (1 - y0 * t)
    let soln = exact_solution(&problem, (0..=10).map(|i| 2.0 * i as f64), |_, t| {
        let y0 = M::T::from_f64(y0).unwrap();
        vec![y0 / (M::T::one() - y0 * t); size]
    });
    (problem, soln)
}
