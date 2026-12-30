use super::*;
use crate::{
    ode_equations::test_models::hessian_models::{model_problem, Logistic, ModelEqn},
    Checkpointing, HermiteInterpolator, NalgebraLU, NalgebraMat,
};

type M = NalgebraMat<f64>;
type LS = NalgebraLU<f64>;

const P: [f64; 3] = [1.0, 2.0, 0.3];

/// With a fixed step size, the backward solves take the steps of the forward solve, which can be
/// set on the state.
fn check_fixed_step<Method>(method: &Method)
where
    Method: OdeMethodSens<ModelEqn<Logistic, M>> + OdeMethodAdjoint2<ModelEqn<Logistic, M>>,
{
    let mut problem = model_problem::<Logistic, M>(&P, 1e-6, 1e-6);
    problem.ode_options.fixed_step = true;
    // a stop time cannot be set, so make the checkpoints from single steps
    let forward = || {
        let mut state = method.state_sens(&problem).unwrap();
        *state.as_mut().h = 0.1;
        let mut solver = method.solver_sens_from_state(&problem, state).unwrap();
        let mut segment = HermiteInterpolator::empty(true);
        let start = solver.state_clone();
        segment.push(&solver.state());
        for _ in 0..3 {
            solver.step().unwrap();
            segment.push(&solver.state());
        }
        let checkpoints = vec![start, solver.state_clone()];
        let path = Checkpointing::new(Some(&mut solver), 0, checkpoints, Some(segment));
        (vec![path], Some(solver))
    };

    let (path, solver) = forward();
    let mut adjoint = method.solver_adjoint(&problem, path, solver, None).unwrap();
    assert_eq!(adjoint.state().h, -0.1);
    adjoint.step().unwrap();
    assert_eq!(adjoint.state().h, -0.1);

    let (path, solver) = forward();
    let mut adjoint2 = method
        .solver_adjoint2(&problem, path, solver, None)
        .unwrap();
    assert_eq!(adjoint2.state().h, -0.1);
    adjoint2.step().unwrap();
    assert_eq!(adjoint2.state().h, -0.1);
}

#[test]
fn fixed_step() {
    check_fixed_step(&BdfMethod::<LS>::new());
    check_fixed_step(&SdirkMethod::<LS, _>::tr_bdf2());
    check_fixed_step(&SdirkMethod::<LS, _>::esdirk34());
    check_fixed_step(&ExplicitRkMethod::tsit45());
}
