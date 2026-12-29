use super::*;
use crate::{
    error::OdeSolverError,
    ode_equations::test_models::{
        exponential_decay::{exponential_decay_problem, exponential_decay_problem_sens},
        hessian_models::{model_problem, Logistic, LogisticDaeReset, LogisticResetMass, ModelEqn},
    },
    ode_solver::adjoint_stop::terminal_root_tests::assert_close,
    Checkpointing, DenseMatrix, HermiteInterpolator, Matrix, NalgebraLU, NalgebraMat, NalgebraVec,
    OdeSolverStopReason, Vector, VectorView,
};

type M = NalgebraMat<f64>;
type V = NalgebraVec<f64>;
type C = <V as crate::VectorCommon>::C;
type LS = NalgebraLU<f64>;

fn step_to<'a, Eqn, S>(mut solver: S, t: f64) -> S::State
where
    Eqn: OdeEquations<M = M, V = V, T = f64> + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    solver.set_stop_time(t).unwrap();
    while solver.step().unwrap() != OdeSolverStopReason::TstopReached {}
    solver.into_state()
}

fn set_params<Eqn>(problem: &mut OdeSolverProblem<Eqn>, p: &[f64])
where
    Eqn: OdeEquations<M = M, V = V, T = f64, C = C>,
{
    let p = V::from_vec(p.to_vec(), *problem.context());
    problem.eqn_mut().set_params(&p);
}

/// Solve to t = 1, change the decay rate, then solve to t = 2 with a new solver.
fn check_staged<Eqn, Method>(method: &Method, mut problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<M = M, V = V, T = f64, C = C>,
    Method: OdeMethod<Eqn>,
{
    let mut state = step_to(method.solver(&problem).unwrap(), 1.0);
    set_params(&mut problem, &[0.5, 1.0]);
    method.set_consistent(&problem, &mut state).unwrap();
    let state = step_to(method.solver_from_state(&problem, state).unwrap(), 2.0);
    let y = (-0.1_f64 - 0.5).exp();
    assert_close("y", state.as_ref().y.batch_as_slice(0), &[y, y], 1e-4);
}

/// As [check_staged], with the sensitivities of `y = y0 exp(-k t)` to `k` and `y0`. The second
/// stage continues the sensitivities of the first with the new `k`.
fn check_staged_sens<Eqn, Method>(method: &Method, mut problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitSens<M = M, V = V, T = f64, C = C>,
    Method: OdeMethodSens<Eqn>,
{
    let mut state = step_to(method.solver_sens(&problem).unwrap(), 1.0);
    set_params(&mut problem, &[0.5, 1.0]);
    method.set_consistent_sens(&problem, &mut state).unwrap();
    let state = step_to(method.solver_sens_from_state(&problem, state).unwrap(), 2.0);
    let y = (-0.1_f64 - 0.5).exp();
    let s = state.as_ref().s;
    assert_close("dy/dk", s.batch_as_slice(0), &[-2.0 * y, -2.0 * y], 1e-3);
    assert_close("dy/dy0", s.batch_as_slice(1), &[y, y], 1e-3);
}

const P: [f64; 3] = [1.0, 2.0, 0.3];
const T: f64 = 3.0;

/// The first and second derivatives of the output at [T] with all the capabilities of `method`.
fn check_derivatives<Method>(method: &Method)
where
    Method: OdeMethodSens2<ModelEqn<Logistic, M>>
        + OdeMethodAdjoint2<ModelEqn<Logistic, M>>
        + OdeMethodVjp<ModelEqn<Logistic, M>>
        + OdeMethodVjp2<ModelEqn<Logistic, M>>,
{
    const TOL: f64 = 1e-4;
    let mut problem = model_problem::<Logistic, M>(&P, 1e-10, 1e-10);
    // all the entries of the Hessian
    problem.sens_pairs = Some((0..3).flat_map(|k| (0..3).map(move |l| (k, l))).collect());
    let (grad, hess) = Logistic::output_derivatives(&P, T);
    let ctx = *problem.context();
    let t_eval = [T];
    // the loss is the output
    let dgdu = M::from_vec(1, 1, vec![1.0], ctx);
    let d2gdu2 = M::zeros(1, 1, ctx);

    let (_, sens, sens2, _) = method
        .solver_sens2(&problem)
        .unwrap()
        .solve_dense_second_order_sensitivities(&t_eval)
        .unwrap();
    let last = |m: &Vec<M>| -> Vec<f64> {
        m.iter()
            .map(|m| m.column(0).into_owned().batch_as_slice(0)[0])
            .collect()
    };
    assert_close("sens", &last(&sens), &grad, TOL);
    assert_close("sens2", &last(&sens2), &hess.concat(), TOL);

    let mut forward = method.solver(&problem).unwrap();
    let (path, ..) = forward
        .solve_dense_with_checkpointing(&t_eval, None)
        .unwrap();
    let (state, _) = method
        .solver_adjoint(&problem, path, Some(forward), None)
        .unwrap()
        .solve_adjoint_backwards_pass(&t_eval, &[&dgdu])
        .unwrap();
    assert_close("adjoint", state.as_ref().sg.batch_as_slice(0), &grad, TOL);

    let mut forward = method.solver_sens(&problem).unwrap();
    let (path, ..) = forward
        .solve_dense_with_sens_checkpointing(&t_eval, None)
        .unwrap();
    let (state, _) = method
        .solver_adjoint2(&problem, path, Some(forward), None)
        .unwrap()
        .solve_adjoint2_backwards_pass(&t_eval, &[&dgdu], &[&d2gdu2])
        .unwrap();
    assert_close(
        "adjoint2 grad",
        state.as_ref().sg.batch_as_slice(0),
        &grad,
        TOL,
    );
    let products = state.as_ref().sg2.clone_as_vec();
    assert_close("adjoint2 hess", &products, &hess.concat(), TOL);

    let mut solver = method.solver_vjp(&problem).unwrap();
    let (_, tape) = solver.solve_dense_vjp_fwd(&t_eval).unwrap();
    let gradient = solver.solve_dense_vjp_bkwd(&tape, &dgdu).unwrap();
    assert_close("vjp", gradient.batch_as_slice(0), &grad, TOL);

    let mut solver = method.solver_vjp2(&problem).unwrap();
    let (_, dys, tape) = solver.solve_dense_vjp2_fwd(&t_eval).unwrap();
    let d2gdu = M::zeros(1, 1, *dys.context());
    let (gradient, products) = solver.solve_dense_vjp2_bkwd(&tape, &dgdu, &d2gdu).unwrap();
    assert_close("vjp2 grad", gradient.batch_as_slice(0), &grad, TOL);
    assert_close("vjp2 hess", &products.clone_as_vec(), &hess.concat(), TOL);
}

/// After a change to the algebraic state and the derivatives of a DAE, the state is made the same
/// as a new consistent state.
fn check_consistent_dae<Method>(method: &Method)
where
    Method: OdeMethodSens2<ModelEqn<LogisticDaeReset, M>>,
{
    let problem = model_problem::<LogisticDaeReset, M>(&P, 1e-10, 1e-10);
    let expected = method.state_sens2(&problem).unwrap();
    let mut state = expected.clone();
    let s = state.as_mut();
    s.y.set_index(1, s.y.get_index(1) + 0.1);
    for v in [s.dy, s.ds, s.ds2] {
        v.fill(7.0);
    }
    method.set_consistent_sens2(&problem, &mut state).unwrap();
    let (a, e) = (state.as_ref(), expected.as_ref());
    for (name, a, e) in [
        ("y", a.y, e.y),
        ("dy", a.dy, e.dy),
        ("s", a.s, e.s),
        ("ds", a.ds, e.ds),
        ("s2", a.s2, e.s2),
        ("ds2", a.ds2, e.ds2),
    ] {
        assert_close(name, &a.clone_as_vec(), &e.clone_as_vec(), 1e-8);
    }
}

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

/// `h0 = 0` has no direction, so the backward solves take theirs from the forward solve.
fn check_zero_h0<Method>(method: &Method)
where
    Method: OdeMethodSens<ModelEqn<Logistic, M>> + OdeMethodAdjoint2<ModelEqn<Logistic, M>>,
{
    let mut problem = model_problem::<Logistic, M>(&P, 1e-6, 1e-6);
    problem.h0 = 0.0;
    problem.integrate_out = true;

    let mut solver = method.solver(&problem).unwrap();
    let (path, ..) = solver.solve_dense_with_checkpointing(&[0.5], None).unwrap();
    let adjoint = method
        .solver_adjoint(&problem, path, Some(solver), None)
        .unwrap();
    assert!(adjoint.state().h < 0.0);
    let (state, _) = adjoint.solve_adjoint_backwards_pass(&[], &[]).unwrap();
    assert_eq!(state.as_ref().t, 0.0);

    let mut solver = method.solver_sens(&problem).unwrap();
    let (path, ..) = solver
        .solve_dense_with_sens_checkpointing(&[0.5], None)
        .unwrap();
    let adjoint2 = method
        .solver_adjoint2(&problem, path, Some(solver), None)
        .unwrap();
    assert!(adjoint2.state().h < 0.0);
}

#[test]
fn explicit_with_mass_is_an_error() {
    fn assert_mass_error<R>(result: Result<R, DiffsolError>) {
        assert!(matches!(
            result,
            Err(DiffsolError::OdeSolverError(
                OdeSolverError::MassMatrixNotSupported
            ))
        ));
    }
    let problem = model_problem::<LogisticResetMass, M>(&P, 1e-6, 1e-6);
    let method = ExplicitRkMethod::tsit45();
    let mut state = method.state(&problem).unwrap();
    assert_mass_error(method.set_consistent(&problem, &mut state));

    let mut forward = BdfMethod::<LS>::new().solver_sens(&problem).unwrap();
    let (path, ..) = forward
        .solve_dense_with_sens_checkpointing(&[1.0], None)
        .unwrap();
    let (mut adjoint_eqn, mut adjoint2_eqn) = problem
        .adjoint2_equations(path, Some(forward), None)
        .unwrap();
    assert_mass_error(method.state_adjoint(&problem, &mut adjoint_eqn));
    assert_mass_error(method.state_adjoint2(&problem, &mut adjoint_eqn, &mut adjoint2_eqn));
}

macro_rules! method_tests {
    ($($name:ident: $method:expr $(, dae: $dae:ident)?;)+) => {$(
        mod $name {
            use super::*;

            #[test]
            fn staged() {
                check_staged(&$method, exponential_decay_problem::<M>(false).0);
                check_staged_sens(&$method, exponential_decay_problem_sens::<M>(false).0);
            }

            #[test]
            fn derivatives() {
                check_derivatives(&$method);
            }

            #[test]
            fn fixed_step() {
                check_fixed_step(&$method);
            }

            #[test]
            fn zero_h0() {
                check_zero_h0(&$method);
            }

            $(#[test]
            fn $dae() {
                check_consistent_dae(&$method);
            })?
        }
    )+};
}

method_tests! {
    bdf: BdfMethod::<LS>::new(), dae: consistent_dae;
    tr_bdf2: SdirkMethod::<LS, _>::tr_bdf2(), dae: consistent_dae;
    esdirk34: SdirkMethod::<LS, _>::esdirk34(), dae: consistent_dae;
    tsit45: ExplicitRkMethod::tsit45();
}
