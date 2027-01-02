//! Tests of the forward sensitivities, with [OdeMethodSens].
//!
//! The references are central differences of the closed-form solutions of the models, or of
//! accurate solves for the models that have none.

mod common;

use common::*;
use diffsol::{
    error::OdeSolverError,
    ode_equations::test_models::{
        ad_test_model::ad_test_problem, exponential_decay::*, exponential_decay_with_algebraic::*,
        hessian_models::*, robertson::robertson_sens, robertson_ode::robertson_ode,
    },
    ode_solver::{problem::OdeSolverSolution, OdeSolverStatistics},
    BdfMethod, Context, DefaultDenseMatrix, DefaultSolver, ExplicitRkMethod, FaerLU, FaerMat,
    FaerSparseLU, FaerSparseMat, Matrix, NalgebraLU, NalgebraMat, OdeBuilder, OdeEquationsImplicit,
    OdeEquationsImplicitSens, OdeMethodSens, OdeSolverMethod, OdeSolverProblem, OdeSolverState,
    OdeSolverStopReason, SensitivitiesOdeSolverMethod, Solution, Vector, VectorRef,
};
use diffsol_la::{scale, MatrixRef};

// ---------------------------------------------------------------------------------------------
// Closed-form solutions of the exponential decay models, for `p = (k, y0)`
// ---------------------------------------------------------------------------------------------

/// As [decay], with the mass matrix `diag(2, 1)`.
fn decay_with_mass(p: &[f64], t: f64) -> Vec<f64> {
    [0.5, 1.0].map(|m| p[1] * (-p[0] * m * t).exp()).to_vec()
}

/// As [decay], with the reset `y + 2` each time that `y = 0.6` or `y = 2`.
fn decay_with_resets<const N: usize>(p: &[f64], t: f64) -> Vec<f64> {
    let (mut t0, mut y0, mut root) = (0.0, p[1], 0.6);
    loop {
        let t_root = t0 + f64::ln(y0 / root) / p[0];
        if t <= t_root {
            return vec![y0 * (-p[0] * (t - t0)).exp(); N];
        }
        (t0, y0, root) = (t_root, root + 2.0, 2.0);
    }
}

/// As [decay], with the reset to 0.4 at t = 5.
fn decay_with_time_reset(p: &[f64], t: f64) -> Vec<f64> {
    if t < 5.0 {
        decay::<2>(p, t)
    } else {
        vec![0.4 * (-p[0] * (t - 5.0)).exp(); 2]
    }
}

/// [diffsol::ode_equations::test_models::logistic_cuda], for `p = (r)`.
#[cfg(feature = "cuda")]
fn logistic_kernels_exact(p: &[f64], t: f64) -> Vec<f64> {
    let e = 0.1 * (p[0] * t).exp();
    vec![e / (0.9 + e)]
}

/// The times of the dense solves. The resets of [decay_with_resets] are at t = 5.1 and 7.7.
const T_EVAL: [f64; 7] = [0.0, 1.0, 3.5, 5.5, 7.0, 8.0, 10.0];

// ---------------------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------------------

/// As [FACTOR], after resets.
const RESETS_FACTOR: Limit = Limit::new(30.0, 15.0);
/// As [RESETS_FACTOR], for the logistic models, with tolerances of 1e-8. The largest error is that
/// of tr_bdf2 (490), which has the lowest order.
const GROWTH_FACTOR: Limit = Limit::new(700.0, 60.0);
/// As [FACTOR], for [check_against_solves]. The largest error is that of tr_bdf2 (47).
const SOLVES_FACTOR: Limit = Limit::new(60.0, 20.0);

/// The columns of a dense solve at `t_eval`: the solution, and the sensitivities in each
/// direction. `exact(p, t)` is the solution of one lane.
fn assert_dense<Eqn: OdeEquationsImplicitSens<T = f64, V: DefaultDenseMatrix>>(
    problem: &OdeSolverProblem<Eqn>,
    what: &str,
    ys: &<Eqn::V as DefaultDenseMatrix>::M,
    sens: &[<Eqn::V as DefaultDenseMatrix>::M],
    t_eval: &[f64],
    exact: impl Fn(&[f64], f64) -> Vec<f64>,
    factor: Limit,
) {
    let (ys, sens): (_, Vec<_>) = (columns(ys), sens.iter().map(columns).collect());
    assert_eq!(sens.len(), problem.nsens_directions(), "{what}");
    assert!(sens.iter().chain([&ys]).all(|m| m.len() == t_eval.len()));
    for (j, &t) in t_eval.iter().enumerate() {
        let what = format!("{what}, t = {t}");
        let y = all_lanes(problem, |p| exact(p, t));
        assert_solution(problem, &what, &ys[j], &y, factor);
        let expected = sensitivities_of(problem, |p| exact(p, t));
        for (k, (sens, expected)) in sens.iter().zip(&expected).enumerate() {
            assert_sens(problem, &what, k, &sens[j], expected, factor);
        }
    }
}

/// Free steps, with the sensitivities interpolated at [T_EVAL].
fn check_steps<Eqn, Method>(
    method: &Method,
    problem: OdeSolverProblem<Eqn>,
    exact: impl Fn(&[f64], f64) -> Vec<f64>,
) where
    Eqn: OdeEquationsImplicitSens<T = f64>,
    Method: OdeMethodSens<Eqn>,
{
    let mut solver = method.solver_sens(&problem).unwrap();
    for t in T_EVAL {
        step_past(&mut solver, t);
        let y = all_lanes(&problem, |p| exact(p, t));
        assert_state(&problem, "y", &solver.interpolate(t).unwrap(), &y, FACTOR);
        let expected = sensitivities_of(&problem, |p| exact(p, t));
        let sens = channels(&solver.interpolate_sens(t).unwrap(), expected.len());
        for (k, (sens, expected)) in sens.iter().zip(&expected).enumerate() {
            assert_sens(&problem, &format!("t = {t}"), k, sens, expected, FACTOR);
        }
    }
}

/// `solve_dense_sensitivities` applies the resets and continues. `solve_soln_sensitivities` stops
/// at each of them, and a caller that applies the reset and makes a new solver gets the same
/// solution. `exact(p, t)` is the solution of one lane.
fn check_solve<Eqn, Method>(
    method: &Method,
    problem: OdeSolverProblem<Eqn>,
    t_eval: &[f64],
    exact: impl Fn(&[f64], f64) -> Vec<f64>,
    factor: Limit,
) where
    Eqn: OdeEquationsImplicitSens<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodSens<Eqn>,
{
    let mut solver = method.solver_sens(&problem).unwrap();
    let (ys, sens, reason) = solver.solve_dense_sensitivities(t_eval).unwrap();
    assert_eq!(reason, OdeSolverStopReason::TstopReached);
    assert_dense(&problem, "dense", &ys, &sens, t_eval, &exact, factor);

    let mut soln = Solution::new_dense(t_eval.to_vec()).unwrap();
    let mut state = method.state_sens(&problem).unwrap();
    for nresets in 0.. {
        assert!(nresets < 10, "the solve does not finish");
        let mut solver = method
            .solver_sens_from_state(&problem, state)
            .unwrap()
            .solve_soln_sensitivities(&mut soln)
            .unwrap();
        if soln.is_complete() {
            break;
        }
        let Some(OdeSolverStopReason::RootFound(t, root)) = soln.stop_reason else {
            panic!("the solve stopped with no root");
        };
        assert_eq!(solver.state().t, t);
        solver.apply_reset_with_sens(root).unwrap();
        state = solver.into_state();
    }
    assert_eq!(soln.ts, t_eval);
    assert_dense(
        &problem,
        "staged",
        &soln.ys,
        &soln.y_sens,
        t_eval,
        &exact,
        factor,
    );
}

/// As [check_solve], for one of the models with the solution [logistic_at], in the directions of
/// `seed`, or for each parameter.
fn check_logistic<D, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
    seed: &[f64],
) where
    D: HessModel,
    Method: OdeMethodSens<ModelEqn<D, NalgebraMat<f64>>>,
{
    set_seed(&mut problem, seed);
    let exact = logistic_at::<D>;
    check_solve(method, problem, &LOGISTIC_T_EVAL, exact, GROWTH_FACTOR);
}

/// The sensitivities at a time exactly at a reset are those after it, for a small error of the time
/// of the root to each side. They agree with differences of solves.
fn check_time_at_reset<const N: usize, Method>(method: &Method, _: TimeReset<N>)
where
    Method: OdeMethodSens<ModelEqn<TimeReset<N>, NalgebraMat<f64>>>,
{
    for (e, t_eval) in time_reset_cases(N) {
        let problem = time_reset::<N, NalgebraMat<f64>>(e);
        check_solve(method, problem, t_eval, time_reset_at::<N>, GROWTH_FACTOR);

        let problem = time_reset::<N, NalgebraMat<f64>>(e);
        let p = params(&problem).remove(0);
        let solve = |p: &[f64]| {
            let mut problem = time_reset_with_params::<N, NalgebraMat<f64>>(p);
            problem.rtol = 1e-11;
            problem.atol *= scale(1e-3);
            let mut solver = method.solver(&problem).unwrap();
            let (ys, _) = solver.solve_dense(t_eval).unwrap();
            to_vec(&columns(&ys)[1])
        };
        // (not `e`, whose derivative is not the one of the solution)
        let mut solver = method.solver_sens(&problem).unwrap();
        let (_, sens, _) = solver.solve_dense_sensitivities(t_eval).unwrap();
        for (k, sens) in sens.iter().enumerate().take(3) {
            let expected = derivative_of_solve(solve, &p, &unit(4, k));
            let what = format!("difference of solves, e = {e:e}");
            assert_sens(
                &problem,
                &what,
                k,
                &columns(sens)[1],
                &expected,
                GROWTH_FACTOR,
            );
        }
    }
}

/// A solve that ends at a reset just after its last time, and then a solve from that last time.
fn check_solve_after_reset<Method>(method: &Method)
where
    Method: OdeMethodSens<ModelEqn<TimeReset<1>, NalgebraMat<f64>>>,
{
    let problem = time_reset::<1, NalgebraMat<f64>>(1e-9);
    let mut solver = method.solver_sens(&problem).unwrap();
    solver.solve_dense_sensitivities(&[0.3, 1.0]).unwrap();
    let t_eval = [1.0, 1.5];
    let (ys, sens, _) = solver.solve_dense_sensitivities(&t_eval).unwrap();
    let exact = time_reset_at::<1>;
    assert_dense(&problem, "after", &ys, &sens, &t_eval, exact, GROWTH_FACTOR);
}

/// The sensitivities of a solve that stops at a root include the change of the stop time, in the
/// last column.
fn check_stops_on_root<D, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
    seed: &[f64],
) where
    D: HessModel,
    Method: OdeMethodSens<ModelEqn<D, NalgebraMat<f64>>>,
{
    set_seed(&mut problem, seed);
    let (t_root, _) = logistic_stop::<D>(&LOGISTIC_P);
    let exact = logistic_to_stop::<D>;
    let mut solver = method.solver_sens(&problem).unwrap();
    let (ys, sens, reason) = solver.solve_dense_sensitivities(&STOP_T_EVAL).unwrap();
    assert!(matches!(reason, OdeSolverStopReason::RootFound(_, 0)));
    let t = solver.state().t;
    assert_close("root", t, t_root, 1e-6);
    let times = [0.2, 0.4, t];
    assert_dense(&problem, "dense", &ys, &sens, &times, exact, GROWTH_FACTOR);

    // the solution has no column for the root until it is truncated there
    let mut soln = Solution::new_dense(STOP_T_EVAL.to_vec()).unwrap();
    let solver = method
        .solver_sens(&problem)
        .unwrap()
        .solve_soln_sensitivities(&mut soln)
        .unwrap();
    assert!(!soln.is_complete());
    assert_eq!(soln.ts, STOP_T_EVAL);
    soln.truncate_sens(&problem, solver.state()).unwrap();
    assert!(soln.is_complete());
    assert_eq!(soln.ts, times);
    assert_dense(
        &problem,
        "truncated",
        &soln.ys,
        &soln.y_sens,
        &times,
        exact,
        GROWTH_FACTOR,
    );
}

/// The sensitivities, multiplied by the parameters, against differences of accurate solves.
fn check_against_solves<Eqn, Ref, Method>(
    method: &Method,
    problem: OdeSolverProblem<Eqn>,
    mut reference: OdeSolverProblem<Ref>,
    t_eval: &[f64],
) where
    Eqn: OdeEquationsImplicitSens<T = f64, V: DefaultDenseMatrix>,
    Ref: OdeEquationsImplicit<T = f64, V: DefaultDenseMatrix, M: DefaultSolver>,
    Method: OdeMethodSens<Eqn>,
    for<'b> &'b Ref::V: VectorRef<Ref::V>,
    for<'b> &'b Ref::M: MatrixRef<Ref::M>,
{
    let p = params(&problem).remove(0);
    let expected: Vec<_> = (0..p.len())
        .map(|k| relative_derivative_of_solve(&mut reference, k, t_eval))
        .collect();
    let mut solver = method.solver_sens(&problem).unwrap();
    let (_, sens, _) = solver.solve_dense_sensitivities(t_eval).unwrap();
    assert_eq!(sens.len(), p.len());
    for (k, (sens, expected)) in sens.iter().zip(&expected).enumerate() {
        for ((s, expected), t) in columns(sens).iter().zip(expected).zip(t_eval) {
            let s = s.clone() * diffsol::scale(p[k]);
            assert_sens(
                &problem,
                &format!("t = {t}"),
                k,
                &s,
                expected,
                SOLVES_FACTOR,
            );
        }
    }
}

/// An identity seed takes the same steps as no seed, and gives the same sensitivities.
fn check_identity_seed<Eqn, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<Eqn>,
    t_eval: &[f64],
) where
    Eqn: OdeEquationsImplicitSens<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodSens<Eqn>,
{
    let solve = |problem: &OdeSolverProblem<Eqn>| -> Vec<Vec<f64>> {
        let mut solver = method.solver_sens(problem).unwrap();
        let (_, sens, _) = solver.solve_dense_sensitivities(t_eval).unwrap();
        sens.iter().flat_map(columns).map(|s| to_vec(&s)).collect()
    };
    let expected = solve(&problem);
    let n = problem.nsens_directions();
    let identity: Vec<f64> = (0..n).flat_map(|k| unit(n, k)).collect();
    set_seed(&mut problem, &identity);
    assert_eq!(solve(&problem), expected);
}

/// A solve with the sensitivity checkpoints applies the resets and continues, with one segment
/// for each side of a reset. The segments interpolate the sensitivities of the states.
fn check_checkpointing<Eqn, Method>(
    method: &Method,
    problem: OdeSolverProblem<Eqn>,
    exact: impl Fn(&[f64], f64) -> Vec<f64>,
    nresets: usize,
) where
    Eqn: OdeEquationsImplicitSens<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodSens<Eqn>,
{
    let mut s = method.state_sens(&problem).unwrap().as_ref().s.clone();
    for max_steps in [None, Some(2)] {
        let mut solver = method.solver_sens(&problem).unwrap();
        let (path, ys, reason) = solver
            .solve_dense_with_sens_checkpointing(&T_EVAL, max_steps)
            .unwrap();
        assert_eq!(reason, OdeSolverStopReason::TstopReached);
        for (y, t) in columns(&ys).iter().zip(T_EVAL) {
            let expected = all_lanes(&problem, |p| exact(p, t));
            assert_solution(&problem, "ys", y, &expected, RESETS_FACTOR);
        }
        assert_eq!(path.len(), nresets + 1);
        assert!(path.iter().all(|segment| segment.records_sens()));
        for (i, segment) in path.iter().enumerate() {
            assert_eq!(segment.terminal_reset_root_idx().is_some(), i < nresets);
        }

        // backwards, as the adjoint pass, so the replay solver makes the segments again
        for t in T_EVAL.into_iter().rev() {
            let segment = path.iter().find(|segment| t <= segment.last_t()).unwrap();
            segment
                .interpolate_sens(Some(&mut solver), t, &mut s)
                .unwrap();
            let expected = sensitivities_of(&problem, |p| exact(p, t));
            for (k, (s, expected)) in channels(&s, expected.len())
                .iter()
                .zip(&expected)
                .enumerate()
            {
                let what = format!("max_steps {max_steps:?}, t = {t}");
                assert_sens(&problem, &what, k, s, expected, FACTOR);
            }
        }
    }

    let mut solver = method.solver(&problem).unwrap();
    let (path, ..) = solver
        .solve_dense_with_checkpointing(&T_EVAL, None)
        .unwrap();
    assert!(!path[0].records_sens());
    assert!(path[0]
        .interpolate_sens(Some(&mut solver), 1.0, &mut s)
        .is_err());
}

/// The sensitivities are available between the start and the end of the last step.
fn check_interpolate<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitSens<T = f64>,
    Method: OdeMethodSens<Eqn>,
{
    let mut s = method.solver_sens(&problem).unwrap();
    assert_eq!(s.interpolate_sens(0.0).unwrap().len(), 2);
    assert!(s.interpolate_sens(1e6).is_err());
    s.step().unwrap();
    s.step().unwrap();
    let t1 = s.state().t;
    let tmid = t1 - 0.5 * s.state().h.min(t1);
    assert!(s.interpolate_sens(tmid).is_ok());
    assert!(s.interpolate_sens(t1 + 1e6).is_err());

    // the length and the number of lanes must match
    let ctx = s.state().s.context().clone();
    let more_lanes = ctx.clone_with_nbatch(ctx.nbatch() + 1).unwrap();
    for (len, ctx, is_ok) in [(2, &ctx, true), (3, &ctx, false), (2, &more_lanes, false)] {
        let mut sens = ctx.vector_zeros::<Eqn::V>(len);
        assert_eq!(s.interpolate_sens_inplace(t1, &mut sens).is_ok(), is_ok);
    }

    // after a change of the state, only the state itself is available
    s.state_mut().y.fill(3.0);
    assert!(s.interpolate_sens(t1).is_ok());
    assert!(s.interpolate_sens(tmid).is_err());

    // with no sensitivities there is nothing to interpolate
    let s = method.solver(&problem).unwrap();
    assert!(s.interpolate_sens(1e6).unwrap().is_empty());
}

/// The values of [OdeMethodSens::state_sens], for all the parameters in turn.
fn check_consistent_state<Eqn, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<Eqn>,
    dy: &[f64],
    s: &[&[f64]],
    ds: &[&[f64]],
) where
    Eqn: OdeEquationsImplicitSens<T = f64>,
    Method: OdeMethodSens<Eqn>,
{
    for line_search in [false, true] {
        problem.ic_options.use_linesearch = line_search;
        let state = method.state_sens(&problem).unwrap();
        let state = state.as_ref();
        assert_state(&problem, "y", state.y, &vec![1.0; dy.len()], 1.0);
        assert_state(&problem, "dy", state.dy, dy, 1.0);
        for (what, actual, expected) in [("s", state.s, s), ("ds", state.ds, ds)] {
            for (k, v) in channels(actual, expected.len()).iter().enumerate() {
                assert_sens(&problem, what, k, v, expected[k], 1.0);
            }
        }
    }
}

/// The state before each reset is consistent: to make it consistent again changes nothing. So
/// `ds` is not the derivative of the interpolant, and `s` satisfies the constraints.
fn check_state_at_reset_is_consistent<D, Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethodSens<ModelEqn<D, NalgebraMat<f64>>>,
{
    let mut solver = method.solver_sens(&problem).unwrap();
    let (path, ..) = solver
        .solve_dense_with_sens_checkpointing(&LOGISTIC_T_EVAL, None)
        .unwrap();
    assert_eq!(path.len(), 3);
    for segment in &path[..2] {
        let state = segment.last_checkpoint();
        let mut consistent = state.clone();
        method
            .set_consistent_sens(&problem, &mut consistent)
            .unwrap();
        let (state, consistent) = (state.as_ref(), consistent.as_ref());
        for (what, a, e) in [
            ("s", state.s, consistent.s),
            ("ds", state.ds, consistent.ds),
        ] {
            for (k, (a, e)) in channels(a, 3).iter().zip(channels(e, 3)).enumerate() {
                assert_sens(&problem, what, k, a, &to_vec(&e), 1e-2);
            }
        }
    }
}

/// Solve to t = 1, change the decay rate, then solve to t = 2 with a new solver, which continues
/// the sensitivities.
fn check_param_change_between_solvers<Eqn, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<Eqn>,
) where
    Eqn: OdeEquationsImplicitSens<T = f64>,
    Method: OdeMethodSens<Eqn>,
{
    let mut solver = method.solver_sens(&problem).unwrap();
    step_to(&mut solver, 1.0);
    let mut state = solver.into_state();
    let p = problem.context().vector_from_vec(vec![0.5, 1.0]);
    problem.eqn_mut().set_params(&p);
    method.set_consistent_sens(&problem, &mut state).unwrap();
    let mut solver = method.solver_sens_from_state(&problem, state).unwrap();
    step_to(&mut solver, 2.0);
    let y = (-0.1_f64 - 0.5).exp();
    let sens = channels(solver.state().s, 2);
    assert_sens(&problem, "k", 0, &sens[0], &[-2.0 * y; 2], FACTOR);
    assert_sens(&problem, "y0", 1, &sens[1], &[y; 2], FACTOR);
}

/// With the sensitivities out of the error control, a solver takes the same steps as one with no
/// sensitivities, if none of the sensitivity solves fail.
fn check_same_steps_as_without_sens<Eqn, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<Eqn>,
) where
    Eqn: OdeEquationsImplicitSens<T = f64>,
    Method: OdeMethodSens<Eqn>,
{
    fn steps<'a, Eqn: OdeEquationsImplicitSens<T = f64> + 'a>(
        mut solver: impl OdeSolverMethod<'a, Eqn>,
    ) -> (Vec<f64>, Vec<f64>) {
        solver.set_stop_time(5.0).unwrap();
        let mut times = Vec::new();
        while solver.step().unwrap() != OdeSolverStopReason::TstopReached {
            times.push(solver.state().t);
        }
        assert_eq!(solver.get_statistics().number_of_nonlinear_solver_fails, 0);
        (times, to_vec(solver.state().y))
    }
    problem.ode_options.derivative_solve_tolerance = 1e-6;
    let (times, y) = steps(method.solver(&problem).unwrap());
    let (times_sens, y_sens) = steps(method.solver_sens(&problem).unwrap());
    assert_eq!(times_sens, times);
    // to the error of the Newton solves: the two solvers can make their Newton matrix at
    // different times
    let y_sens = problem.context().vector_from_vec(y_sens);
    assert_state(&problem, "y", &y_sens, &y, 1e-2);
}

/// One lane of tolerances is the same as that lane for every batch and parameter.
fn check_single_lane_sens_atol<Eqn, Method>(method: &Method, mut problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitSens<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodSens<Eqn>,
{
    let mut solve = |nlanes| {
        let ctx = problem.context().clone_with_nbatch(nlanes).unwrap();
        problem.sens_atol = Some(Eqn::V::from_element(2, 1e-6, ctx));
        let mut solver = method.solver_sens(&problem).unwrap();
        solver.solve_dense_sensitivities(&T_EVAL).unwrap();
        to_vec(solver.state().s)
    };
    assert_eq!(solve(1), solve(4));
}

/// The scales of the parameters keep the sensitivity solves of a very small parameter accurate.
fn check_small_parameter<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitSens<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodSens<Eqn>,
{
    let mut solver = method.solver_sens(&problem).unwrap();
    let (ys, sens, _) = solver.solve_dense_sensitivities(&[0.0, 1e-3]).unwrap();
    // y is linear in p, and y(1e-3) = (sin 1 - cos 1 + exp(-1)) / 2
    let y = 0.5 * (1.0_f64.sin() - 1.0_f64.cos() + (-1.0_f64).exp());
    assert_state(&problem, "y", &columns(&ys)[1], &[y], RESETS_FACTOR);
    let expected = [y / SMALL_P];
    let s = &columns(&sens[0])[1];
    assert_sens(&problem, "s", 0, s, &expected, RESETS_FACTOR);
}

// ---------------------------------------------------------------------------------------------
// Problems used only here
// ---------------------------------------------------------------------------------------------

const SMALL_P: f64 = 3.3e-14;

/// `y' = 1000 (p / SMALL_P sin(1000 t) - y)`
fn small_parameter<M: Matrix<T = f64> + 'static>(
) -> OdeSolverProblem<impl OdeEquationsImplicitSens<M = M, V = M::V, T = f64, C = M::C>> {
    OdeBuilder::<M>::new()
        .p([SMALL_P])
        .rtol(1e-7)
        .atol([1e-7])
        .sens_rtol(1e-7)
        .sens_atol([1e-7])
        .param_scales([SMALL_P])
        .rhs_sens_implicit(
            |x, p, t, y| y[0] = 1e3 * ((p[0] / SMALL_P) * (1e3 * t).sin() - x[0]),
            |_, _, _, v, y| y[0] = -1e3 * v[0],
            |_, _, t, v, y| y[0] = (1e3 / SMALL_P) * (1e3 * t).sin() * v[0],
        )
        .init_sens(|_, _, y| y[0] = 0.0, |_, _, _, y| y[0] = 0.0, 1)
        .build()
        .unwrap()
}

/// Three directions of `(k, y0)` for each of two lanes.
const DECAY_SEED_BATCHED: [f64; 12] =
    [1.0, 0.0, 0.3, -2.0, 0.5, 0.5, 0.0, 1.0, 4.0, 0.1, -1.0, 2.0];

// ---------------------------------------------------------------------------------------------
// The test matrix
// ---------------------------------------------------------------------------------------------

#[rustfmt::skip]
solver_tests! {
    mod nalgebra<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        steps: check_steps(exponential_decay_problem_sens::<M>(1, false).0, decay::<2>);
        steps_batched: check_steps(exponential_decay_problem_sens::<M>(2, false).0, decay::<2>);
        solve: check_solve(exponential_decay_problem_sens::<M>(1, false).0, &T_EVAL, decay::<2>, FACTOR);
        solve_out: check_solve(exponential_decay_problem_sens_with_out::<M>(), &T_EVAL, decay_out, FACTOR);
        solve_batched: check_solve(exponential_decay_problem_sens::<M>(2, false).0, &T_EVAL, decay::<2>, FACTOR);
        nonlinear: check_logistic(logistic::<Logistic, M>(), &[]);
        against_solves: check_against_solves(controlled(ad_test_problem::<M>(AD_TEST_P, false, 1e-8)), controlled(ad_test_problem::<Dense>(AD_TEST_P, false, 1e-8)), &[0.5, 2.0, 5.0]);

        resets: check_solve(exponential_decay_with_shift_reset_problem::<M>(), &T_EVAL, decay_with_resets::<2>, RESETS_FACTOR);
        resets_batched: check_solve(exponential_decay_with_time_reset_problem::<M>(2).0, &T_EVAL, decay_with_time_reset, RESETS_FACTOR);
        resets_nonlinear: check_logistic(logistic::<LogisticReset, M>(), &[]);
        state_at_reset_is_consistent: check_state_at_reset_is_consistent(logistic::<LogisticReset, M>());
        stops_on_root: check_stops_on_root(logistic::<LogisticRoot, M>(), &[]);

        seed: check_solve(seeded(exponential_decay_problem_sens::<M>(1, false).0, &[0.3, -2.0]), &T_EVAL, decay::<2>, FACTOR);
        seed_more_directions_than_parameters: check_solve(seeded(exponential_decay_problem_sens::<M>(1, false).0, &[1.0, 0.0, 0.3, -2.0, 0.0, 0.0]), &T_EVAL, decay::<2>, FACTOR);
        seed_batched: check_solve(seeded(exponential_decay_problem_sens::<M>(2, false).0, &DECAY_SEED_BATCHED), &T_EVAL, decay::<2>, FACTOR);
        seed_out: check_solve(seeded(exponential_decay_problem_sens_with_out::<M>(), &[0.3, -2.0, 1.0, 0.5, 0.0, 1.0]), &T_EVAL, decay_out, FACTOR);
        seed_identity: check_identity_seed(exponential_decay_problem_sens::<M>(1, false).0, &T_EVAL);
        time_at_reset: check_time_at_reset(TimeReset::<1>);
        solve_after_reset: check_solve_after_reset();
        time_at_two_resets: check_time_at_reset(TimeReset::<2>);
        seed_resets: check_logistic(logistic::<LogisticReset, M>(), &SEED);
        seed_resets_batched: check_logistic(logistic_batched::<LogisticReset, M>(), &SEED_BATCHED);
        seed_stops_on_root: check_stops_on_root(logistic::<LogisticRoot, M>(), &SEED);

        checkpointing: check_checkpointing(exponential_decay_problem_sens::<M>(1, false).0, decay::<2>, 0);
        checkpointing_resets: check_checkpointing(exponential_decay_with_shift_reset_problem::<M>(), decay_with_resets::<2>, 2);

        interpolate: check_interpolate(exponential_decay_problem_sens::<M>(1, false).0);
        param_change_between_solvers: check_param_change_between_solvers(exponential_decay_problem_sens::<M>(1, false).0);
        same_steps_as_without_sens: check_same_steps_as_without_sens(ad_test_problem::<M>(AD_TEST_P, false, 1e-8));
        single_lane_sens_atol: check_single_lane_sens_atol(exponential_decay_problem_sens::<M>(2, false).0);
        small_parameter_with_scale: check_small_parameter(small_parameter::<M>());

        #[cfg(feature = "diffsl-llvm")]
        solve_llvm: check_solve(exponential_decay_problem_diffsl::<M, diffsol::LlvmModule>(1, false).0, &T_EVAL, decay::<2>, FACTOR);
        #[cfg(feature = "diffsl-llvm")]
        solve_llvm_batched: check_solve(exponential_decay_problem_diffsl::<M, diffsol::LlvmModule>(2, false).0, &T_EVAL, decay::<2>, FACTOR);
    }

    // stiff problems and mass matrices
    mod nalgebra_implicit<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        mass: check_solve(exponential_decay_problem_with_mass::<M>().0, &T_EVAL, decay_with_mass, FACTOR);
        dae: check_solve(exponential_decay_with_algebraic_problem_sens::<M>().0, &T_EVAL, decay::<3>, FACTOR);
        dae_against_solves: check_against_solves(controlled(ad_test_problem::<M>(AD_TEST_P, true, 1e-8)), controlled(ad_test_problem::<Dense>(AD_TEST_P, true, 1e-8)), &[0.5, 2.0, 5.0]);
        robertson_dae: check_against_solves(robertson_sens::<M>().0, robertson_sens::<Dense>().0, &ROBERTSON_T_EVAL);
        robertson_ode_batched: check_against_solves(robertson_ode::<M>(2).0, robertson_ode::<Dense>(2).0, &ROBERTSON_T_EVAL);

        resets_mass: check_logistic(logistic::<LogisticResetMass, M>(), &[]);
        resets_dae: check_logistic(logistic::<LogisticDaeReset, M>(), &[]);
        resets_dae_batched: check_logistic(logistic_batched::<LogisticDaeReset, M>(), &SEED_BATCHED);
        resets_dae_decay: check_solve(exponential_decay_with_algebraic_with_shift_reset_problem::<M>(), &T_EVAL, decay_with_resets::<3>, RESETS_FACTOR);
        state_at_reset_is_consistent_dae: check_state_at_reset_is_consistent(logistic::<LogisticDaeReset, M>());
        stops_on_root_mass: check_stops_on_root(logistic::<NoReset<LogisticResetMass>, M>(), &[]);
        stops_on_root_dae: check_stops_on_root(logistic::<LogisticDaeRoot, M>(), &[]);

        seed_dae: check_solve(seeded(exponential_decay_with_algebraic_problem_sens::<M>().0, &[2.0, -0.5]), &T_EVAL, decay::<3>, FACTOR);
        seed_identity_robertson: check_identity_seed(robertson_sens::<M>().0, &ROBERTSON_T_EVAL);

        checkpointing_dae: check_checkpointing(exponential_decay_with_algebraic_with_shift_reset_problem::<M>(), decay_with_resets::<3>, 2);
        same_steps_as_without_sens_dae: check_same_steps_as_without_sens(ad_test_problem::<M>(AD_TEST_P, true, 1e-8));

        consistent_state_dae: check_consistent_state(exponential_decay_with_algebraic_problem_sens::<M>().0, &[-0.1; 3], &[&[0.0; 3]], &[&[-1.0; 3]]);
        consistent_state_mass: check_consistent_state(exponential_decay_problem_with_mass::<M>().0, &[-0.05, -0.1], &[&[0.0; 2], &[1.0; 2]], &[&[-0.5, -1.0], &[-0.05, -0.1]]);

        #[cfg(feature = "diffsl-llvm")]
        dae_llvm: check_solve(exponential_decay_with_algebraic_problem_diffsl::<M, diffsol::LlvmModule>(false), &T_EVAL, decay::<3>, FACTOR);
    }

    mod faer<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        solve: check_solve(exponential_decay_problem_sens::<M>(1, false).0, &T_EVAL, decay::<2>, FACTOR);
        resets_batched: check_solve(exponential_decay_with_time_reset_problem::<M>(2).0, &T_EVAL, decay_with_time_reset, RESETS_FACTOR);
    }

    mod faer_implicit<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        robertson_dae: check_against_solves(robertson_sens::<M>().0, robertson_sens::<Dense>().0, &ROBERTSON_T_EVAL);
    }

    mod faer_sparse<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        solve: check_solve(exponential_decay_problem_sens::<M>(1, true).0, &T_EVAL, decay::<2>, FACTOR);
        seed: check_solve(seeded(exponential_decay_problem_sens::<M>(1, true).0, &[0.3, -2.0]), &T_EVAL, decay::<2>, FACTOR);
        resets: check_solve(exponential_decay_with_shift_reset_problem::<M>(), &T_EVAL, decay_with_resets::<2>, RESETS_FACTOR);
        resets_batched: check_solve(exponential_decay_with_time_reset_problem::<M>(2).0, &T_EVAL, decay_with_time_reset, RESETS_FACTOR);

        #[cfg(feature = "diffsl-llvm")]
        solve_llvm: check_solve(exponential_decay_problem_diffsl::<M, diffsol::LlvmModule>(1, false).0, &T_EVAL, decay::<2>, FACTOR);
        #[cfg(feature = "diffsl-llvm")]
        solve_llvm_batched: check_solve(exponential_decay_problem_diffsl::<M, diffsol::LlvmModule>(2, false).0, &T_EVAL, decay::<2>, FACTOR);
    }

    mod faer_sparse_implicit<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        dae: check_solve(exponential_decay_with_algebraic_problem_sens::<M>().0, &T_EVAL, decay::<3>, FACTOR);
        resets_dae: check_solve(exponential_decay_with_algebraic_with_shift_reset_problem::<M>(), &T_EVAL, decay_with_resets::<3>, RESETS_FACTOR);
        robertson_dae: check_against_solves(robertson_sens::<M>().0, robertson_sens::<Dense>().0, &ROBERTSON_T_EVAL);

        consistent_state_dae: check_consistent_state(exponential_decay_with_algebraic_problem_sens::<M>().0, &[-0.1; 3], &[&[0.0; 3]], &[&[-1.0; 3]]);
        consistent_state_mass: check_consistent_state(exponential_decay_problem_with_mass::<M>().0, &[-0.05, -0.1], &[&[0.0; 2], &[1.0; 2]], &[&[-0.5, -1.0], &[-0.05, -0.1]]);
    }

    #[cfg(feature = "suitesparse")]
    mod klu<FaerSparseMat<f64>, diffsol::KLU<FaerSparseMat<f64>>> for [bdf, tr_bdf2, esdirk34] {
        robertson_dae: check_against_solves(robertson_sens::<M>().0, robertson_sens::<Dense>().0, &ROBERTSON_T_EVAL);
    }

    #[cfg(feature = "cuda")]
    mod cuda<diffsol::CudaMat<f64>, diffsol::CudaLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        #[cfg(feature = "diffsl-llvm")]
        solve_llvm_batched: check_solve(exponential_decay_problem_diffsl::<M, diffsol::LlvmModule>(2, false).0, &T_EVAL, decay::<2>, FACTOR);
        solve_batched: check_solve(exponential_decay_problem_sens::<M>(2, false).0, &T_EVAL, decay::<2>, FACTOR);
        resets_batched: check_solve(exponential_decay_with_time_reset_problem::<M>(2).0, &T_EVAL, decay_with_time_reset, RESETS_FACTOR);
        logistic_kernels: check_solve(diffsol::ode_equations::test_models::logistic_cuda::logistic_cuda_problem::<f64>(&[1.0]).0, &T_EVAL, logistic_kernels_exact, FACTOR);
    }

    #[cfg(feature = "cuda")]
    mod cuda_implicit<diffsol::CudaMat<f64>, diffsol::CudaLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        dae: check_solve(exponential_decay_with_algebraic_problem_sens::<M>().0, &T_EVAL, decay::<3>, FACTOR);
    }

    #[cfg(feature = "cuda-oxide")]
    mod cuda_oxide<diffsol::OxideMat<f64>, diffsol::OxideLU<f64>> for [bdf] {
        steps_batched: check_steps(exponential_decay_problem_sens::<M>(2, false).0, decay::<2>);
    }
}

mod errors {
    use super::*;

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;

    fn method() -> BdfMethod<LS> {
        BdfMethod::new()
    }

    #[test]
    fn integrate_out() {
        let mut problem = exponential_decay_problem_sens_with_out::<M>();
        problem.integrate_out = true;
        let mut solver = method().solver_sens(&problem).unwrap();
        assert_solver_error!(
            solver.solve_dense_sensitivities(&T_EVAL),
            OdeSolverError::Other(_)
        );
    }

    #[test]
    fn solution_without_evaluation_times() {
        let (problem, _) = exponential_decay_problem_sens::<M>(1, false);
        let solver = method().solver_sens(&problem).unwrap();
        assert_solver_error!(
            solver.solve_soln_sensitivities(&mut Solution::new(1.0)),
            OdeSolverError::Other(_)
        );
    }

    #[test]
    fn explicit_method_with_mass() {
        let (problem, _) = exponential_decay_with_algebraic_problem_sens::<M>();
        assert_solver_error!(
            ExplicitRkMethod::tsit45().solver_sens(&problem),
            OdeSolverError::MassMatrixNotSupported
        );
    }

    #[test]
    fn invalid_seed() {
        let mut problem = exponential_decay_problem_sens::<M>(2, false).0;
        problem.sens_atol = None;
        // one parameter too many
        set_seed(&mut problem, &[0.0; 6]);
        assert!(method().solver_sens(&problem).is_err());
        // 3 lanes for 2 batches
        let ctx = problem.context().clone_with_nbatch(3).unwrap();
        problem.sens_seed = Some(ctx.vector_zeros(2));
        assert!(method().solver_sens(&problem).is_err());
        set_seed(&mut problem, &[0.0; 4]);
        assert!(method().solver_sens(&problem).is_ok());
    }

    /// The tolerances have a lane for each parameter, not for each direction.
    #[test]
    fn sens_atol_of_other_directions() {
        let (mut problem, _) = exponential_decay_problem_sens::<M>(1, false);
        set_seed(&mut problem, &[0.3, -2.0]);
        assert!(method().solver_sens(&problem).is_err());
    }

    /// A state made before the seed has a lane for each parameter, not for each direction.
    #[test]
    fn reset_of_state_with_other_directions() {
        let mut problem = logistic::<LogisticReset, M>();
        let mut state = method().state_sens(&problem).unwrap();
        set_seed(&mut problem, &SEED[..3]);
        let before = state.clone();
        assert_solver_error!(
            state.as_mut().apply_reset_with_sens(&problem, 0),
            OdeSolverError::StateProblemMismatch
        );
        let (state, before) = (state.as_ref(), before.as_ref());
        assert_eq!(to_vec(state.y), to_vec(before.y));
        assert_eq!(to_vec(state.s), to_vec(before.s));
    }
}

/// The statistics of a solve with free steps to the last time of the reference solution.
mod statistics {
    use super::*;

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;

    fn run<Eqn, Method>(
        method: &Method,
        problem: &OdeSolverProblem<Eqn>,
        soln: &OdeSolverSolution<Eqn::V>,
    ) -> OdeSolverStatistics
    where
        Eqn: OdeEquationsImplicitSens<T = f64>,
        Method: OdeMethodSens<Eqn>,
    {
        let mut solver = method.solver_sens(problem).unwrap();
        step_past(&mut solver, soln.solution_points.last().unwrap().t);
        solver.get_statistics().clone()
    }

    #[test]
    fn decay() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            exponential_decay_problem_sens::<M>(1, false), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          54        0     114       0     13      1      0      0     0    12    57    64     2     0
        tr_bdf2      90        0     418       0     10      1      0      0     0     9   209   216     2     0
        esdirk34     33        0     236       0      6      1      0      0     0     5   119   122     1     0
        tsit45       10        0       0       0      0      0      0      0     0     0    62    61     0     0
        "###);
    }

    /// DiffSL does not count the calls of the right-hand side.
    #[test]
    #[cfg(feature = "diffsl-llvm")]
    fn decay_llvm() {
        use diffsol::LlvmModule;
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            exponential_decay_problem_diffsl::<M, LlvmModule>(1, false), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          54        0     114       0     13      1      0      0     0    12     0     0     0     0
        tr_bdf2      90        0     418       0     10      1      0      0     0     9     0     0     0     0
        esdirk34     33        0     236       0      6      1      0      0     0     5     0     0     0     0
        tsit45       10        0       0       0      0      0      0      0     0     0     0     0     0     0
        "###);
    }

    #[test]
    fn decay_with_algebraic() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            exponential_decay_with_algebraic_problem_sens::<M>(), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          36        0      73       0     11      1      0      0     0    10    43    58     5     0
        tr_bdf2      20        0      99       0      6      1      0      0     0     5    56    71     5     0
        esdirk34      8        0      61       0      5      1      0      0     0     4    37    52     5     0
        "###);
    }

    #[test]
    fn robertson_dae() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            robertson_sens::<M>(), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         311        2    1202       9     81      1     17      1     2    60   581   699    22     0
        tr_bdf2     286        0    3024       3     55      1      7      0     0    47  1563  1518    15     0
        esdirk34    237        0    3906       8     67      1     14      2     0    50  1988  1987    19     0
        "###);
    }

    #[test]
    fn robertson_ode_one_lane() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            robertson_ode::<M>(1), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         541       17    1979       0    107      1      4      0    17    85     0     0     0     0
        tr_bdf2     777        8    6389       0    104      1      5      0     8    90     0     0     0     0
        esdirk34    481        4    7143       2     93      1      9      0     4    79     0     0     0     0
        "###);
    }

    /// To t = 10, with two resets.
    #[test]
    fn resets() {
        fn run<Eqn, Method>(
            method: &Method,
            problem: &OdeSolverProblem<Eqn>,
            _: &(),
        ) -> OdeSolverStatistics
        where
            Eqn: OdeEquationsImplicitSens<T = f64, V: DefaultDenseMatrix>,
            Method: OdeMethodSens<Eqn>,
        {
            let mut solver = method.solver_sens(problem).unwrap();
            solver.solve_dense_sensitivities(&T_EVAL).unwrap();
            solver.get_statistics().clone()
        }
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            (exponential_decay_with_shift_reset_problem::<M>(), ()), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          85       11     243       0     35      1      0      0    11    23   126   132     2     0
        tr_bdf2     103        0     479       0     12      1      0      0     0    11   243   253     3     0
        esdirk34     36        0     262       0      7      1      0      0     0     6   136   139     1     0
        tsit45       12        0       0       0      0      0      0      0     0     0    78    77     0     0
        "###);
    }
}
