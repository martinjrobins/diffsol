use crate::{problem_implicit, LS, T, V};
use diffsol::{
    error::DiffsolError, BdfMethod, ExplicitRkMethod, OdeEquations, OdeMethod, OdeSolverMethod,
    OdeSolverProblem, SdirkMethod, Vector,
};

/// Solve to `t = 1` with any method, change the parameters, then solve to `t = 2`
fn solve_two_stages<Eqn, M>(
    method: &M,
    mut problem: OdeSolverProblem<Eqn>,
    p: &V,
) -> Result<T, DiffsolError>
where
    Eqn: OdeEquations<T = T, V = V>,
    M: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem)?;
    solver.solve(1.0)?;
    let mut state = solver.into_state();

    // the derivatives in the state are for the old parameters
    problem.eqn_mut().set_params(p);
    method.set_consistent(&problem, &mut state)?;

    let mut solver = method.solver_from_state(&problem, state)?;
    solver.solve(2.0)?;
    Ok(solver.state().y.get_index(0))
}

pub fn create_solvers_generic() {
    let p = V::from_vec(vec![0.5, 10.0], Default::default());
    let bdf = solve_two_stages(&BdfMethod::<LS>::new(), problem_implicit(), &p).unwrap();
    let tr_bdf2 =
        solve_two_stages(&SdirkMethod::<LS, _>::tr_bdf2(), problem_implicit(), &p).unwrap();
    let tsit45 = solve_two_stages(&ExplicitRkMethod::tsit45(), problem_implicit(), &p).unwrap();
    assert!((bdf - tsit45).abs() < 1e-3);
    assert!((tr_bdf2 - tsit45).abs() < 1e-3);
}
