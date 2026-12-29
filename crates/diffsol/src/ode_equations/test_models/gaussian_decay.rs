use super::exact_solution;
use crate::{
    ode_solver::problem::OdeSolverSolution, scalar::Scalar, DenseMatrix, OdeBuilder,
    OdeEquationsImplicit, OdeSolverProblem,
};
use num_traits::{FromPrimitive, One};

// dy/dt = -aty (p = [a])
fn gaussian_decay<M: DenseMatrix>(x: &[M::T], p: &[M::T], t: M::T, y: &mut [M::T]) {
    for ((y, x), p) in y.iter_mut().zip(x.iter()).zip(p.iter()) {
        *y = -t * *p * *x;
    }
}

// Jv = -atv
fn gaussian_decay_jacobian<M: DenseMatrix>(
    _x: &[M::T],
    p: &[M::T],
    t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    for ((y, p), v) in y.iter_mut().zip(p.iter()).zip(v.iter()) {
        *y = -t * *p * *v;
    }
}

#[allow(clippy::type_complexity)]
pub fn gaussian_decay_problem<M: DenseMatrix + 'static>(
    size: usize,
) -> (
    OdeSolverProblem<impl OdeEquationsImplicit<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let problem = OdeBuilder::<M>::new()
        .p([0.1].repeat(size))
        .rhs_implicit(gaussian_decay::<M>, gaussian_decay_jacobian::<M>)
        .init(move |_p, _t, y| y.fill(M::T::one()), size)
        .build()
        .unwrap();
    let soln = exact_solution(&problem, (0..10).map(f64::from), |p, t| {
        let two = M::T::from_f64(2.0).unwrap();
        p.iter().map(|&p| (-p * t * t / two).exp()).collect()
    });
    (problem, soln)
}
