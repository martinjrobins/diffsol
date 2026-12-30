//! Models for the tests and benchmarks. A constructor gives the problem, and its reference solution
//! if it has one. The tests of the solvers are in `crates/diffsol/tests`.

use crate::{
    ode_solver::problem::OdeSolverSolution, Context, OdeEquations, OdeSolverProblem, Vector,
};
use num_traits::{FromPrimitive, Zero};

pub mod ad_test_model;
pub mod dydt_y2;
pub mod exponential_decay;
pub mod exponential_decay_with_algebraic;
pub mod foodweb;
pub mod gaussian_decay;
pub mod heat1d;
pub mod heat2d;
#[cfg(test)]
pub(crate) mod hessian_check;
pub mod hessian_models;
pub mod logistic;
#[cfg(feature = "cuda")]
pub mod logistic_cuda;
pub mod nonlinear_algebraic;
pub mod nonlinear_failure;
pub mod robertson;
pub mod robertson_ode;

/// The reference solution `y(p, t)` of `problem` at `times`, where `p` are the parameters of each
/// batch lane.
fn exact_solution<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    times: impl IntoIterator<Item = f64>,
    y: impl Fn(&[Eqn::T], Eqn::T) -> Vec<Eqn::T>,
) -> OdeSolverSolution<Eqn::V> {
    let ctx = problem.context();
    let np = problem.eqn.nparams();
    let mut p = Eqn::V::zeros(np, ctx.clone());
    problem.eqn.get_params(&mut p);
    let p = p.clone_as_vec();
    let mut soln = OdeSolverSolution {
        atol: problem.atol.clone(),
        rtol: problem.rtol,
        negative_time: problem.h0 < Eqn::T::zero(),
        ..Default::default()
    };
    for t in times {
        let t = Eqn::T::from_f64(t).unwrap();
        let values = (0..ctx.nbatch())
            .flat_map(|lane| y(&p[lane * np..(lane + 1) * np], t))
            .collect();
        soln.push(Eqn::V::from_vec(values, ctx.clone()), t);
    }
    soln
}
