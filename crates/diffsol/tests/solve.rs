//! Tests of the forward solve of the states and the integrated output, with [OdeMethod].
//!
//! The references are the solutions of the models, or closed-form solutions of exponential decay.

mod common;

use common::*;
use diffsol::{
    error::{DiffsolError, NonLinearSolverError, OdeSolverError},
    ode_equations::test_models::{
        dydt_y2::dydt_y2_problem, exponential_decay::*, exponential_decay_with_algebraic::*,
        foodweb::foodweb_problem, gaussian_decay::gaussian_decay_problem, heat2d::heat2d_problem,
        hessian_models::*, logistic::logistic_problem_adjoint_no_out, nonlinear_algebraic::*,
        nonlinear_failure::nonlinear_failure_problem, robertson::robertson,
        robertson_ode::robertson_ode,
    },
    ode_solver::{problem::OdeSolverSolution, OdeSolverStatistics},
    BdfMethod, Checkpointing, Context, DefaultDenseMatrix, ExplicitRkMethod, FaerLU, FaerMat,
    FaerSparseLU, FaerSparseMat, HermiteInterpolator, Matrix, NalgebraContext, NalgebraLU,
    NalgebraMat, NoCheckpointingSolver, NonLinearOpJacobian, OdeBuilder, OdeEquations,
    OdeEquationsImplicit, OdeMethod, OdeSolverConfig, OdeSolverMethod, OdeSolverProblem,
    OdeSolverState, OdeSolverStopReason, Op, Solution, Vector,
};

type Model<Eqn> = (OdeSolverProblem<Eqn>, OdeSolverSolution<<Eqn as Op>::V>);

// ---------------------------------------------------------------------------------------------
// Closed-form solutions of the exponential decay models: `y' = -0.1 y`, two equal states
// ---------------------------------------------------------------------------------------------

const K: f64 = 0.1;

fn exact_decay(t: f64) -> Vec<f64> {
    decay::<2>(&[K], t)
}

/// The integral of [exact_decay].
fn decay_integral(t: f64) -> Vec<f64> {
    vec![(1.0 - (-K * t).exp()) / K; 2]
}

/// The first reset of [exponential_decay_with_reset_problem], where `y = 0.6`.
fn first_reset() -> f64 {
    -0.6_f64.ln() / K
}

/// [exponential_decay_with_reset_problem]: the reset to 0.4 is at `y = 0.6`, and then each time
/// that `y = 0.3`.
fn decay_with_resets(t: f64) -> Vec<f64> {
    if t <= first_reset() {
        return exact_decay(t);
    }
    let period = (4.0_f64 / 3.0).ln() / K;
    vec![0.4 * (-K * ((t - first_reset()) % period)).exp(); 2]
}

/// `t` is too near a reset of [decay_with_resets] to know its side of it.
fn near_reset(t: f64) -> bool {
    (decay_with_resets(t - 1e-2)[0] - decay_with_resets(t + 1e-2)[0]).abs() > 0.05
}

// ---------------------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------------------

/// As [FACTOR], after resets: each adds the error of its time, from the interpolant of the step.
const RESETS_FACTOR: Limit = Limit::new(35.0, 25.0);

/// Free steps, interpolated at the times of the reference solution.
fn check_steps<Eqn, Method>(method: &Method, (problem, soln): Model<Eqn>)
where
    Eqn: OdeEquations,
    Method: OdeMethod<Eqn>,
{
    solve_by_steps(method, &problem, &soln);
}

/// As [check_steps], and return the statistics.
fn solve_by_steps<Eqn, Method>(
    method: &Method,
    problem: &OdeSolverProblem<Eqn>,
    soln: &OdeSolverSolution<Eqn::V>,
) -> OdeSolverStatistics
where
    Eqn: OdeEquations,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(problem).unwrap();
    assert_steps(&mut solver, problem, soln);
    solver.get_statistics().clone()
}

/// The free steps of `solver`, interpolated at the times of the reference solution.
fn assert_steps<'a, Eqn: OdeEquations + 'a>(
    solver: &mut impl OdeSolverMethod<'a, Eqn>,
    problem: &OdeSolverProblem<Eqn>,
    soln: &OdeSolverSolution<Eqn::V>,
) {
    for (i, point) in soln.solution_points.iter().enumerate() {
        step_past(solver, point.t);
        let y = solver.interpolate(point.t).unwrap();
        assert_matches_reference(problem, soln, &y, i, FACTOR);
    }
}

/// A stop time at each time of the reference solution.
fn check_stop_times<Eqn, Method>(method: &Method, (problem, soln): Model<Eqn>)
where
    Eqn: OdeEquations,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    for (i, point) in soln.solution_points.iter().enumerate() {
        if point.t != solver.state().t {
            step_to(&mut solver, point.t);
        }
        assert_eq!(solver.state().t, point.t);
        assert_matches_reference(&problem, &soln, solver.state().y, i, FACTOR);
    }
}

/// `solve`, `solve_dense`, and `solve_soln` in both modes agree with the solution `exact`.
fn check_solve<Eqn, Method>(
    method: &Method,
    problem: OdeSolverProblem<Eqn>,
    exact: impl Fn(f64) -> Vec<f64>,
) where
    Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<Eqn>,
{
    let t_final = 10.0;
    let t_eval: Vec<f64> = (0..=10).map(f64::from).collect();
    let solver = || method.solver(&problem).unwrap();
    let check = |what: &str, ys: Vec<Eqn::V>, ts: &[f64]| {
        assert_eq!(ys.len(), ts.len(), "{what}");
        assert_eq!((ts[0], ts[ts.len() - 1]), (0.0, t_final), "{what}");
        for (y, &t) in ys.iter().zip(ts) {
            assert_solution(&problem, &format!("{what}, t = {t}"), y, &exact(t), FACTOR);
        }
    };

    let (ys, ts, reason) = solver().solve(t_final).unwrap();
    assert_eq!(reason, OdeSolverStopReason::TstopReached);
    check("solve", columns(&ys), &ts);

    let (ys, reason) = solver().solve_dense(&t_eval).unwrap();
    assert_eq!(reason, OdeSolverStopReason::TstopReached);
    check("solve_dense", columns(&ys), &t_eval);

    for (what, mut soln) in [
        ("solve_soln", Solution::new(t_final)),
        (
            "dense solve_soln",
            Solution::new_dense(t_eval.clone()).unwrap(),
        ),
    ] {
        assert!(!soln.is_complete());
        solver().solve_soln(&mut soln).unwrap();
        assert!(soln.is_complete());
        check(what, columns(&soln.ys), &soln.ts);
    }
}

/// All the ways to solve stop at the root `y = 0.6` of [exponential_decay_problem_with_root],
/// whose output is `y`, and give the state (or the integral of the output) there.
fn check_stops_on_root<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<Eqn>,
{
    const TOL: f64 = 1e-4;
    let t_root = first_reset();
    let expected = |t| {
        if problem.integrate_out {
            decay_integral(t)
        } else {
            exact_decay(t)
        }
    };
    let is_root = |reason| matches!(reason, OdeSolverStopReason::RootFound(_, 0));

    let mut solver = method.solver(&problem).unwrap();
    let (t, index) = step_to_root(&mut solver);
    assert_eq!(index, 0);
    assert_close("root", t, t_root, TOL);
    let y = solver.interpolate(t).unwrap();
    assert_state(&problem, "y", &y, &[0.6; 2], FACTOR);
    if problem.integrate_out {
        let g = solver.interpolate_out(t).unwrap();
        assert_out(&problem, "g", &g, &decay_integral(t), FACTOR);
    }

    let mut solver = method.solver(&problem).unwrap();
    let (ys, ts, reason) = solver.solve(10.0).unwrap();
    assert!(is_root(reason));
    let t = *ts.last().unwrap();
    assert_eq!(solver.state().t, t);
    assert_close("solve, t", t, t_root, TOL);
    let y = columns(&ys).pop().unwrap();
    assert_solution(&problem, "solve", &y, &expected(t), FACTOR);

    // the columns are the times before the root, and then the root
    let t_eval: Vec<f64> = (0..=10).map(f64::from).collect();
    let mut solver = method.solver(&problem).unwrap();
    let (ys, reason) = solver.solve_dense(&t_eval).unwrap();
    assert!(is_root(reason));
    let t = solver.state().t;
    assert_close("solve_dense, t", t, t_root, TOL);
    let times: Vec<f64> = t_eval
        .into_iter()
        .filter(|&t| t < t_root)
        .chain([t])
        .collect();
    let ys = columns(&ys);
    assert_eq!(ys.len(), times.len());
    for (y, t) in ys.iter().zip(times) {
        assert_solution(
            &problem,
            &format!("solve_dense, t = {t}"),
            y,
            &expected(t),
            FACTOR,
        );
    }
}

/// The index of a root function with two outputs.
fn check_root_index<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    solver.set_stop_time(100.0).unwrap();
    let (t, index) = step_to_root(&mut solver);
    assert_eq!(index, 0);
    assert_close("root", t, first_reset(), 1e-4);
}

/// After a root, a caller that does not change the state can continue to the stop time.
fn check_stop_time_after_root<Method>(method: &Method)
where
    Method: OdeMethod<ModelEqn<LogisticRoot, NalgebraMat<f64>>>,
{
    // the root is at t = 0.7
    let problem = model_problem::<LogisticRoot, _>(&[2.0, 2.0, 1.0], 1e-6, 1e-6);
    for tstop in [0.71, 0.75, 0.8, 0.9, 1.0, 1.2, 1.5] {
        let mut solver = method.solver(&problem).unwrap();
        solver.set_stop_time(tstop).unwrap();
        step_to_root(&mut solver);
        step_to(&mut solver, tstop);
        assert_eq!(solver.state().t, tstop);
    }
}

/// Times that the solver has passed, or has not reached, are errors.
fn check_times_out_of_range<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    step_past(&mut solver, 1.0);
    let (t, h) = (solver.state().t, solver.state().h);
    assert_solver_error!(
        solver.set_stop_time(t),
        OdeSolverError::StopTimeAtCurrentTime
    );
    assert_solver_error!(
        solver.set_stop_time(0.5),
        OdeSolverError::StopTimeBeforeCurrentTime { .. }
    );
    assert!(solver.state_mut_back(t + h).is_err());

    // a state that is moved back has no step to interpolate
    solver.state_mut_back(t).unwrap();
    solver.state_mut_back(t).unwrap();
    assert_solver_error!(
        solver.state_mut_back(0.99 * t),
        OdeSolverError::InterpolationTimeOutsideCurrentStep
    );
    assert_eq!(solver.state().t, t);
    assert_state(&problem, "y", solver.state().y, &exact_decay(t), FACTOR);
}

/// Runge-Kutta solvers have the interpolant of the last step only.
fn check_times_before_the_step<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    step_past(&mut solver, 1.0);
    assert_solver_error!(
        solver.interpolate(0.0),
        OdeSolverError::InterpolationTimeOutsideCurrentStep
    );
    assert_solver_error!(
        solver.state_mut_back(0.0),
        OdeSolverError::InterpolationTimeOutsideCurrentStep
    );
}

/// A solver does not keep a stop time that it rejects, or that a change of the state passes.
fn check_step_after_rejected_stop_time<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    step_past(&mut solver, 1.0);
    assert!(solver.set_stop_time(0.5).is_err());
    step_past(&mut solver, 2.0);

    let t = solver.state().t;
    solver.set_stop_time(t + 1.0).unwrap();
    *solver.state_mut().t = t + 2.0;
    assert_solver_error!(
        solver.step(),
        OdeSolverError::StopTimeBeforeCurrentTime { .. }
    );
    step_past(&mut solver, t + 3.0);
}

/// A root found on the step that also reaches the stop time is reported first, and the stop time
/// on the next call to step, without stepping past it.
fn check_root_on_the_step_to_a_stop_time<Eqn, Method>(
    method: &Method,
    problem: OdeSolverProblem<Eqn>,
) where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    solver.set_stop_time(1.0).unwrap();
    let (t, _) = step_to_root(&mut solver);
    assert_close("root", t, 0.999, 1e-8);
    assert_eq!(solver.state().t, 1.0);
    assert_eq!(solver.step().unwrap(), OdeSolverStopReason::TstopReached);
    assert_eq!(solver.state().t, 1.0);
    step_to(&mut solver, 2.0);
    assert_eq!(solver.state().t, 2.0);
}

/// The solves with [exponential_decay_with_reset_problem] apply the resets and continue. The
/// checkpoints have one segment for each reset, and give the same solution.
fn check_resets<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<Eqn>,
{
    const TOL: f64 = 1e-3;
    let (t_reset, t_final) = (first_reset(), 20.0);
    let nresets = 6;
    let check = |what: &str, y: &Eqn::V, t: f64, expected: &[f64]| {
        let what = format!("{what}, t = {t}");
        assert_solution(&problem, &what, y, expected, RESETS_FACTOR);
    };
    let check_all_times = |what: &str, ys: Vec<Eqn::V>, ts: &[f64]| {
        for (y, &t) in ys.iter().zip(ts).filter(|(_, &t)| !near_reset(t)) {
            check(what, y, t, &decay_with_resets(t));
        }
        // the solution has the state after the reset
        let after_reset = ys
            .iter()
            .zip(ts)
            .find(|(y, &t)| (t - t_reset).abs() < TOL && (y.get_index(0) - 0.4).abs() < TOL);
        assert!(after_reset.is_some(), "{what}: no state after the reset");
    };

    let mut solver = method.solver(&problem).unwrap();
    let (ys, ts, reason) = solver.solve(t_final).unwrap();
    assert_eq!(reason, OdeSolverStopReason::TstopReached);
    assert_eq!(solver.state().t, t_final);
    check_all_times("solve", columns(&ys), &ts);

    let mut solver = method.solver(&problem).unwrap();
    let (path, ys, ts, reason) = solver.solve_with_checkpointing(t_final, None).unwrap();
    assert_eq!(reason, OdeSolverStopReason::TstopReached);
    assert_eq!(path.len(), nresets + 1);
    check_all_times("solve_with_checkpointing", columns(&ys), &ts);

    // a time at the reset gives the state after it
    let t_reset = path[0].last_t();
    let before_reset = path[0].last_checkpoint();
    check(
        "last checkpoint",
        before_reset.as_ref().y,
        t_reset,
        &[0.6; 2],
    );
    let t_eval = [0.0, t_reset, t_reset + 1e-6, t_reset + 1.0, t_final];
    let expected = [
        exact_decay(0.0),
        vec![0.4; 2],
        vec![0.4; 2],
        vec![0.4 * (-K).exp(); 2],
        decay_with_resets(t_final),
    ];
    let mut solver = method.solver(&problem).unwrap();
    let (ys, reason) = solver.solve_dense(&t_eval).unwrap();
    assert_eq!(reason, OdeSolverStopReason::TstopReached);
    for ((y, t), expected) in columns(&ys).iter().zip(t_eval).zip(&expected) {
        check("solve_dense", y, t, expected);
    }

    let mut solver = method.solver(&problem).unwrap();
    let (path, ys, reason) = solver
        .solve_dense_with_checkpointing(&t_eval, None)
        .unwrap();
    assert_eq!(reason, OdeSolverStopReason::TstopReached);
    assert_eq!(path.len(), nresets + 1);
    for ((y, t), expected) in columns(&ys).iter().zip(t_eval).zip(&expected) {
        check("solve_dense_with_checkpointing", y, t, expected);
    }
}

/// Solve with `solve_soln`, and apply the reset at each root. Returns the number of resets.
fn solve_stages<Eqn, Method>(
    method: &Method,
    problem: &OdeSolverProblem<Eqn>,
    soln: &mut Solution<Eqn::V>,
) -> usize
where
    Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<Eqn>,
{
    let mut state = method.state(problem).unwrap();
    for nresets in 0..10 {
        let solver = method.solver_from_state(problem, state).unwrap();
        let mut solver = solver.solve_soln(soln).unwrap();
        if soln.is_complete() {
            return nresets;
        }
        let reason = soln.stop_reason;
        assert!(matches!(reason, Some(OdeSolverStopReason::RootFound(..))));
        solver.apply_reset().unwrap();
        state = solver.into_state();
    }
    panic!("the solve does not finish");
}

/// `solve_soln` stops at each root. A caller that applies the reset and makes a new solver gets
/// the same solution as [check_resets].
fn check_staged_resets<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<Eqn>,
{
    let t_final = 20.0;
    let t_eval: Vec<f64> = (0..=20).map(f64::from).collect();
    for mut soln in [Solution::new(t_final), Solution::new_dense(t_eval).unwrap()] {
        assert_eq!(solve_stages(method, &problem, &mut soln), 6);
        let ys = columns(&soln.ys);
        assert_eq!(ys.len(), soln.ts.len());
        assert_eq!(soln.ts.last(), Some(&t_final));
        for (y, &t) in ys.iter().zip(&soln.ts).filter(|(_, &t)| !near_reset(t)) {
            let what = format!("t = {t}");
            assert_solution(&problem, &what, y, &decay_with_resets(t), RESETS_FACTOR);
        }
    }
}

/// A reset applied directly after `step` returns a root, with no `state_mut_back`, changes the
/// state at the end of the step. The next step must start from the state after the reset, and
/// not from the history of the step before it.
fn check_reset_after_step<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    step_to_root(&mut solver);
    solver.apply_reset().unwrap();
    assert_eq!(to_vec(solver.state().y), [0.4; 2]);
    let t = solver.state().t;
    step_to(&mut solver, t + 1.0);
    let expected = [0.4 * (-K).exp(); 2];
    assert_state(&problem, "y", solver.state().y, &expected, FACTOR);
}

/// [exponential_decay_with_time_reset_problem]: lane `b` decays from `b + 1` with the rate
/// `0.1 (b + 1)`, and all the lanes reset to 0.4 at t = 5.
fn check_batched_reset<Eqn, Method>(method: &Method, (problem, soln): Model<Eqn>)
where
    Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<Eqn>,
{
    let t_eval: Vec<f64> = soln.solution_points.iter().map(|point| point.t).collect();
    let mut solver = method.solver(&problem).unwrap();
    let (ys, reason) = solver.solve_dense(&t_eval).unwrap();
    assert_eq!(reason, OdeSolverStopReason::TstopReached);
    for (i, y) in columns(&ys).iter().enumerate() {
        assert_matches_reference(&problem, &soln, y, i, FACTOR);
    }
}

/// As [RESETS_FACTOR], with tolerances of 1e-8: the error of a method of low order, in tolerances,
/// is larger for small tolerances. The largest error is that of tr_bdf2 (87).
const GROWTH_FACTOR: Limit = Limit::new(120.0, 25.0);

/// A nonlinear root and reset that depend on the state, the parameters and the time.
fn check_logistic_resets<D, M, Method>(method: &Method, problem: OdeSolverProblem<ModelEqn<D, M>>)
where
    D: HessModel,
    M: Matrix<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<ModelEqn<D, M>>,
{
    let mut solver = method.solver(&problem).unwrap();
    let (ys, _) = solver.solve_dense(&LOGISTIC_T_EVAL).unwrap();
    if D::HAS_RESET || D::NROOT == 0 {
        assert_eq!(solver.state().t, LOGISTIC_T_EVAL[3]);
    }
    for (y, t) in columns(&ys).iter().zip(LOGISTIC_T_EVAL) {
        let expected = all_lanes(&problem, |p| logistic_at::<D>(p, t));
        assert_solution(&problem, &format!("t = {t}"), y, &expected, GROWTH_FACTOR);
    }
}

/// A reset before the last time by no more than the roundoff is at the last time, whose column is
/// the state after the reset.
fn check_reset_at_last_time<D, Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethod<ModelEqn<D, NalgebraMat<f64>>>,
{
    let new_solver = || method.solver(&problem).unwrap();
    for last in last_times_at_root(new_solver) {
        let mut solver = new_solver();
        let (ys, reason) = solver.solve_dense(&[0.3, last]).unwrap();
        assert_eq!(reason, OdeSolverStopReason::TstopReached);
        assert!((solver.state().t - last).abs() < 1e-14);
        let after = logistic_after_reset::<D>(&LOGISTIC_P, last);
        assert_solution(&problem, "last", &columns(&ys)[1], &after, GROWTH_FACTOR);
    }
    for last in last_times_at_root(new_solver) {
        let (.., reason) = new_solver().solve(last).unwrap();
        assert_eq!(reason, OdeSolverStopReason::TstopReached);

        // a loop over the steps, with or without the stop time set again
        for set_again in [true, false] {
            let mut solver = new_solver();
            solver.set_stop_time(last).unwrap();
            let mut nresets = 0;
            loop {
                match solver.step().unwrap() {
                    OdeSolverStopReason::RootFound(t, _) => {
                        solver.state_mut_back(t).unwrap();
                        solver.apply_reset().unwrap();
                        nresets += 1;
                        if set_again && t < last {
                            solver.set_stop_time(last).unwrap();
                        }
                    }
                    OdeSolverStopReason::TstopReached => break,
                    OdeSolverStopReason::InternalTimestep => {}
                }
            }
            assert_eq!((nresets, solver.state().t), (1, last));
        }
    }
}

/// As [GROWTH_FACTOR], for [check_time_at_reset]. The largest error of the solvers that are not
/// tr_bdf2 is that of esdirk34 (26).
const TIME_AT_RESET_FACTOR: Limit = Limit::new(120.0, 40.0);

/// A time exactly at a reset gives the solution after it in all the ways to solve, for a small error
/// of the time of the root to each side.
fn check_time_at_reset<const N: usize, Method>(method: &Method, _: TimeReset<N>)
where
    Method: OdeMethod<ModelEqn<TimeReset<N>, NalgebraMat<f64>>>,
{
    for (e, t_eval) in time_reset_cases(N) {
        let problem = time_reset::<N, NalgebraMat<f64>>(e);
        let check = |what: &str, ys: Vec<_>, ts: &[f64]| {
            assert_eq!(ys.len(), ts.len());
            for (y, &t) in ys.iter().zip(ts) {
                let what = format!("{what}, e = {e:e}, t = {t}");
                let expected = all_lanes(&problem, |p| time_reset_at::<N>(p, t));
                let limit = TIME_AT_RESET_FACTOR.for_resets(N);
                assert_solution(&problem, &what, y, &expected, limit);
            }
        };
        let solver = || method.solver(&problem).unwrap();
        let (ys, reason) = solver().solve_dense(t_eval).unwrap();
        assert_eq!(reason, OdeSolverStopReason::TstopReached);
        check("solve_dense", columns(&ys), t_eval);

        let (path, ys, _) = (solver().solve_dense_with_checkpointing(t_eval, None)).unwrap();
        assert_eq!(path.len(), N + 1);
        check("with checkpointing", columns(&ys), t_eval);

        // `solve` has a column at the root, which is the solution after the reset
        let (ys, ts, _) = solver().solve(1.5).unwrap();
        let col = ts.iter().rposition(|t| (t - 1.0).abs() < 1e-8).unwrap();
        check("solve", columns(&ys)[col..=col].to_vec(), &[1.0]);

        // the final time can be at the root
        let (path, ys, _, reason) = solver().solve_with_checkpointing(1.0, None).unwrap();
        assert_eq!(reason, OdeSolverStopReason::TstopReached);
        assert_eq!(path.len(), N + 1);
        let last = columns(&ys).pop().unwrap();
        check("solve to the root", vec![last], &[1.0]);

        let mut soln = Solution::new_dense(t_eval.to_vec()).unwrap();
        assert_eq!(solve_stages(method, &problem, &mut soln), N);
        check("staged", columns(&soln.ys), t_eval);
    }
}

/// A root after the window of the last time is not an event of the solve: the solver is at the last
/// time, and the next solve finds the root.
fn check_reset_after_window<Method>(method: &Method)
where
    Method: OdeMethod<ModelEqn<TimeReset<1>, NalgebraMat<f64>>>,
{
    let problem = time_reset::<1, NalgebraMat<f64>>(1e-7);
    let mut solver = method.solver(&problem).unwrap();
    for (t_eval, t_exact) in [([0.3, 1.0], 1.0 - 1e-9), ([1.2, 1.5], 1.5)] {
        let (ys, reason) = solver.solve_dense(&t_eval).unwrap();
        assert_eq!(reason, OdeSolverStopReason::TstopReached);
        assert_eq!(solver.state().t, t_eval[1]);
        let expected = all_lanes(&problem, |p| time_reset_at::<1>(p, t_exact));
        let y = &columns(&ys)[1];
        assert_solution(&problem, "last", y, &expected, TIME_AT_RESET_FACTOR);
    }
}

/// A root in the window of the last time, which the solver reaches only after many steps.
fn check_reset_after_small_steps<Method>(method: &Method)
where
    Method: OdeMethod<ModelEqn<TimeReset<1>, NalgebraMat<f64>>>,
{
    let problem = time_reset_small_steps::<NalgebraMat<f64>>(1.2e-8);
    let solver = || method.solver(&problem).unwrap();
    let t_eval = [1.0 - 5e-8, 1.0];
    // (the solution changes only at the reset)
    let (ys, _) = solver().solve_dense(&[1.0 + 1.4e-8]).unwrap();
    let expected = to_vec(&columns(&ys)[0]);
    let check = |what: &str, solver: &Method::Solver<'_>, last: &_| {
        assert!((solver.state().t - 1.0 - 1.2e-8).abs() < 1e-12, "{what}");
        assert_solution(&problem, what, last, &expected, 1.0);
    };

    let mut s = solver();
    let (ys, reason) = s.solve_dense(&t_eval).unwrap();
    assert_eq!(reason, OdeSolverStopReason::TstopReached);
    check("solve_dense", &s, &columns(&ys)[1]);

    let mut s = solver();
    let (path, ys, _) = s.solve_dense_with_checkpointing(&t_eval, Some(2)).unwrap();
    assert_eq!(path.len(), 2);
    check("with checkpointing", &s, &columns(&ys)[1]);
    // the replay makes the same steps
    let mut y = problem.context().vector_zeros(1);
    for t in [1.0 - 9e-8, 1.0, 1.0 + 1e-8] {
        path[0].interpolate(Some(&mut s), t, &mut y).unwrap();
    }

    let mut s = solver();
    let (ys, ts, reason) = s.solve(1.0).unwrap();
    assert_eq!(reason, OdeSolverStopReason::TstopReached);
    assert_eq!(ts.iter().filter(|&&t| t > 1.0).count(), 1);
    check("solve", &s, columns(&ys).last().unwrap());
}

/// The search for a root after the last time fails, because of the limit on the number of steps: the
/// solve is that to the last time, with no trace of the search.
fn check_error_after_last_time<Method>(method: &Method)
where
    Method: OdeMethod<ModelEqn<TimeReset<1>, NalgebraMat<f64>>>,
{
    // (a root after the window, so there is no search)
    let no_search = time_reset_small_steps::<NalgebraMat<f64>>(1e-6);
    let mut solver = method.solver(&no_search).unwrap();
    solver.solve_dense(&[1.0]).unwrap();
    let nsteps = solver.get_statistics().number_of_steps;

    // the first step of the search fails, or a later one
    for search_steps in [0, 3] {
        let mut problem = time_reset_small_steps::<NalgebraMat<f64>>(1.2e-8);
        problem.ode_options.max_number_timesteps = nsteps + search_steps;
        let check = |what: &str, mut solver: Method::Solver<'_>, reason: OdeSolverStopReason<_>| {
            assert_eq!(reason, OdeSolverStopReason::TstopReached, "{what}");
            assert_eq!(solver.state().t, 1.0, "{what}");
            // the solver has no stop time: if it did, a time after it would be an error
            let config = solver.config_mut().as_base_mut();
            *config.maximum_number_timesteps = 10_000;
            *solver.state_mut().t = 2.0;
            let reason = solver.step().unwrap();
            assert_eq!(reason, OdeSolverStopReason::InternalTimestep, "{what}");
        };
        let solver = || method.solver(&problem).unwrap();

        let mut s = solver();
        let (_, reason) = s.solve_dense(&[1.0]).unwrap();
        check("solve_dense", s, reason);

        let mut s = solver();
        let (_, ts, reason) = s.solve(1.0).unwrap();
        assert_eq!(ts.last(), Some(&1.0));
        check("solve", s, reason);

        let mut s = solver();
        let (path, _, reason) = s.solve_dense_with_checkpointing(&[1.0], None).unwrap();
        assert_eq!(
            (path.len(), path[0].last_t(), path[0].end_t()),
            (1, 1.0, 1.0)
        );
        check("solve_dense_with_checkpointing", s, reason);

        let mut s = solver();
        let (path, .., reason) = s.solve_with_checkpointing(1.0, None).unwrap();
        assert_eq!(
            (path.len(), path[0].last_t(), path[0].end_t()),
            (1, 1.0, 1.0)
        );
        check("solve_with_checkpointing", s, reason);
    }
}

/// A solve backwards in time keeps its checkpoints.
fn check_checkpointing_backwards<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    let (path, _, ts, _) = solver.solve_with_checkpointing(-1.0, None).unwrap();
    assert!(ts.len() > 2);
    assert_eq!((path[0].first_t(), path[0].end_t()), (0.0, -1.0));
}

/// Solves that each start at the last time of the one before, the last one just before a root: the
/// outputs are those of one solve, and the next solve finds the root.
fn check_chained_solves<D, M, Method>(method: &Method, problem: OdeSolverProblem<ModelEqn<D, M>>)
where
    D: HessModel,
    M: Matrix<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<ModelEqn<D, M>>,
{
    let (t_root, _) = logistic_stop::<D>(&LOGISTIC_P);
    // (the last one is before the root by more than its window)
    let times = [0.0, 0.2, 0.4, t_root - 1e-6];
    let mut solver = method.solver(&problem).unwrap();
    for t_eval in times.windows(2) {
        let (ys, reason) = solver.solve_dense(t_eval).unwrap();
        assert_eq!(reason, OdeSolverStopReason::TstopReached);
        assert_eq!(solver.state().t, t_eval[1]);
        let mut with_checkpoints = method.solver(&problem).unwrap();
        with_checkpoints
            .solve_dense_with_checkpointing(&t_eval[1..], None)
            .unwrap();
        assert_eq!(with_checkpoints.state().t, t_eval[1]);
        for (y, &t) in columns(&ys).iter().zip(t_eval) {
            let expected = all_lanes(&problem, |p| logistic_at::<D>(p, t));
            assert_solution(&problem, &format!("t = {t}"), y, &expected, GROWTH_FACTOR);
        }
    }
    let (_, reason) = solver.solve_dense(&[times[3], 2.0]).unwrap();
    assert!(matches!(reason, OdeSolverStopReason::RootFound(t, 0) if (t - t_root).abs() < 1e-5));
}

/// A solve that ends at a reset just after its last time, and then a solve from that last time.
fn check_solve_after_reset<Method>(method: &Method)
where
    Method: OdeMethod<ModelEqn<TimeReset<1>, NalgebraMat<f64>>>,
{
    let problem = time_reset::<1, NalgebraMat<f64>>(1e-9);
    let mut solver = method.solver(&problem).unwrap();
    solver.solve_dense(&[0.3, 1.0]).unwrap();
    assert!(solver.state().t > 1.0);
    let t_eval = [1.0, 1.5];
    let (ys, _) = solver.solve_dense(&t_eval).unwrap();
    for (y, t) in columns(&ys).iter().zip(t_eval) {
        let expected = all_lanes(&problem, |p| time_reset_at::<1>(p, t));
        assert_solution(
            &problem,
            &format!("t = {t}"),
            y,
            &expected,
            TIME_AT_RESET_FACTOR,
        );
    }
    // a time before the window of the reset
    assert!(solver.solve_dense(&[1.4, 2.0]).is_err());
}

/// A step that ends exactly at the last time: the checkpoints hold the solution there.
fn check_step_to_last_time<Method>(method: &Method)
where
    Method: OdeMethod<ModelEqn<TimeReset<1>, NalgebraMat<f64>>>,
{
    // (the root is at t = 2)
    let problem = time_reset::<1, NalgebraMat<f64>>(1.0);
    let solver = || method.solver(&problem).unwrap();
    let (_, ts, _) = solver().solve(1.9).unwrap();
    for &last in &ts[2..ts.len() - 2] {
        let mut solver = solver();
        let t_eval = [0.5 * last, last];
        let (path, ..) = solver
            .solve_dense_with_checkpointing(&t_eval, None)
            .unwrap();
        assert_eq!(solver.state().t, last);
        let mut y = problem.context().vector_from_vec(vec![0.0; 2]);
        path[0]
            .interpolate(Some(&mut solver), last, &mut y)
            .unwrap();
        let expected = path[0].last_checkpoint().as_ref().y;
        assert_state(&problem, "last", &y, &to_vec(expected), 1e-3);
    }
}

/// A stop just after the last time: the solution has all the columns, and the last one is the stop
/// column.
fn check_stop_after_last_time<D, Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethod<ModelEqn<D, NalgebraMat<f64>>>,
{
    let new_solver = || method.solver(&problem).unwrap();
    let t_root = last_times_at_root(new_solver)[0];
    for t_eval in [
        vec![0.3, t_root - 1e-9],
        vec![0.3, t_root - 2e-9, t_root - 1e-9],
    ] {
        let n = t_eval.len();
        let check = |what: &str, ys: Vec<_>, t: f64| {
            assert_eq!(ys.len(), n, "{what}");
            assert!(t > t_eval[n - 1] && t < t_root + 1e-9, "{what}");
            for (y, &t) in ys.iter().zip(&t_eval) {
                let expected = logistic_to_stop::<D>(&LOGISTIC_P, t);
                assert_solution(&problem, what, y, &expected, GROWTH_FACTOR);
            }
        };
        let mut solver = new_solver();
        let (ys, reason) = solver.solve_dense(&t_eval).unwrap();
        let t = solver.state().t;
        assert_eq!(reason, OdeSolverStopReason::RootFound(t, 0));
        check("dense", columns(&ys), t);

        let mut soln = Solution::new_dense(t_eval.clone()).unwrap();
        let solver = new_solver().solve_soln(&mut soln).unwrap();
        soln.truncate(&problem, solver.state()).unwrap();
        check("staged", columns(&soln.ys), solver.state().t);
    }
}

/// The state at the end of each segment before a reset is consistent: to make it consistent
/// again changes nothing. So `dy = f(y)`, and is not the derivative of the interpolant, and the
/// algebraic states satisfy the constraints.
fn check_state_at_reset_is_consistent<D, Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethod<ModelEqn<D, NalgebraMat<f64>>>,
{
    let mut solver = method.solver(&problem).unwrap();
    let (path, ..) = solver
        .solve_dense_with_checkpointing(&LOGISTIC_T_EVAL, None)
        .unwrap();
    assert_eq!(path.len(), 3);
    for segment in &path[..2] {
        let state = segment.last_checkpoint();
        let mut consistent = state.clone();
        method.set_consistent(&problem, &mut consistent).unwrap();
        let (state, consistent) = (state.as_ref(), consistent.as_ref());
        assert_state(&problem, "y", state.y, &to_vec(consistent.y), 1e-2);
        assert_state(&problem, "dy", state.dy, &to_vec(consistent.dy), 1e-2);
    }
}

/// A change of the parameters of the problem changes the solution of the next solver.
fn check_param_sweep<Eqn, Method>(method: &Method, mut problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<Eqn>,
{
    for y0 in (1..10).map(f64::from) {
        let p = problem.context().vector_from_vec(vec![K, y0]);
        problem.eqn_mut().set_params(&p);
        let mut solver = method.solver(&problem).unwrap();
        solver.solve(10.0).unwrap();
        let expected = exact_decay(10.0).iter().map(|y| y * y0).collect::<Vec<_>>();
        assert_state(&problem, "y", solver.state().y, &expected, FACTOR);
    }
}

/// Solve to t = 1, change the decay rate, then solve to t = 2 with a new solver.
fn check_param_change_between_solvers<Eqn, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<Eqn>,
) where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    step_to(&mut solver, 1.0);
    let mut state = solver.into_state();
    let p = problem.context().vector_from_vec(vec![0.5, 1.0]);
    problem.eqn_mut().set_params(&p);
    method.set_consistent(&problem, &mut state).unwrap();
    let mut solver = method.solver_from_state(&problem, state).unwrap();
    step_to(&mut solver, 2.0);
    let expected = [(-0.1_f64 - 0.5).exp(); 2];
    assert_state(&problem, "y", solver.state().y, &expected, FACTOR);
}

/// The interpolants are available only in the last step, with vectors of the right length.
fn check_interpolate<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let out = problem.integrate_out;
    let mut s = method.solver(&problem).unwrap();
    let y0 = s.interpolate(0.0).unwrap();
    assert_state(&problem, "y0", &y0, &exact_decay(0.0), 1e-3);
    assert!(s.interpolate(1e6).is_err());
    assert!(s.interpolate_out(1e6).is_err());
    assert!(s.interpolate_dy(1e6).is_err());

    s.step().unwrap();
    let t0 = s.state().t;
    s.step().unwrap();
    let t1 = s.state().t;
    let tmid = 0.5 * (t0 + t1);
    for t in [tmid, t1] {
        let y = s.interpolate(t).unwrap();
        assert_state(&problem, "y", &y, &exact_decay(t), FACTOR);
        assert_eq!(s.interpolate_out(t).is_ok(), out);
        if out {
            let g = s.interpolate_out(t).unwrap();
            assert_out(&problem, "g", &g, &decay_integral(t), FACTOR);
        }
    }
    assert!(s.interpolate(t1 + 1e6).is_err());
    assert!(s.interpolate_out(t1 + 1e6).is_err());
    assert!(s.interpolate_dy(t1 + 1e6).is_err());

    // the derivative is that of the interpolant
    let eps = (t1 - t0) * 1e-5;
    let [plus, minus] = [tmid + eps, tmid - eps].map(|t| to_vec(&s.interpolate(t).unwrap()));
    let fd: Vec<f64> = (plus.iter().zip(&minus))
        .map(|(p, m)| (p - m) / (2.0 * eps))
        .collect();
    let dy = s.interpolate_dy(tmid).unwrap();
    assert_state(&problem, "dy", &dy, &fd, 1e-2);

    let mut wrong_length = problem.context().vector_zeros(3);
    assert!(s.interpolate_inplace(t1, &mut wrong_length).is_err());
    assert!(s.interpolate_out_inplace(t1, &mut wrong_length).is_err());
    assert!(s.interpolate_dy_inplace(t1, &mut wrong_length).is_err());

    // after a change of the state, only the state itself is available
    s.state_mut().y.fill(3.0);
    assert_state(&problem, "y", &s.interpolate(t1).unwrap(), &[3.0; 2], 1e-6);
    assert!(s.interpolate(tmid).is_err());
    assert_eq!(s.interpolate_out(t1).is_ok(), out);
    assert!(s.interpolate_out(tmid).is_err());
}

/// The solve starts again from its first state, written with `state_mut`.
fn check_restart_with_state_mut<Eqn, Method>(method: &Method, (problem, soln): Model<Eqn>)
where
    Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    let first = solver.checkpoint();
    solver.solve(1.0).unwrap();
    let state = solver.state_mut();
    state.y.copy_from(first.as_ref().y);
    state.dy.copy_from(first.as_ref().dy);
    *state.t = first.as_ref().t;
    assert_steps(&mut solver, &problem, &soln);
}

/// A copy of the state that is changed and then given to another solver with
/// [OdeSolverMethod::set_state] gives the same solution as a change of the solver's own state
/// with [OdeSolverMethod::state_mut]: the old history is not used.
fn check_set_state_after_change<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    // the decay is linear, so the doubled state and derivative are consistent
    let mut solver = method.solver(&problem).unwrap();
    step_to(&mut solver, 1.0);
    let mut copy = solver.state_clone();
    let state = solver.state_mut();
    *state.y *= diffsol::scale(2.0);
    *state.dy *= diffsol::scale(2.0);
    step_to(&mut solver, 2.0);

    let state = copy.as_mut();
    *state.y *= diffsol::scale(2.0);
    *state.dy *= diffsol::scale(2.0);
    let mut other = method.solver(&problem).unwrap();
    step_to(&mut other, 0.5);
    other.set_state(copy);
    step_to(&mut other, 2.0);
    let y = other.state().y;
    assert_state(&problem, "y", y, &to_vec(solver.state().y), 1.0);
    let exact = [2.0 * exact_decay(2.0)[0]; 2];
    assert_state(&problem, "exact", y, &exact, FACTOR);
}

/// A second solver that starts from a checkpoint takes the same steps as the first.
fn check_restart_from_checkpoint<Eqn, Method>(method: &Method, (problem, soln): Model<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let half = soln.solution_points.len() / 2;
    let mut first = method.solver(&problem).unwrap();
    step_past(&mut first, soln.solution_points[half].t);
    let checkpoint = first.checkpoint();
    let t = checkpoint.as_ref().t;
    let mut second = method.solver(&problem).unwrap();
    second.set_state(checkpoint);
    let points = soln.solution_points.iter().enumerate();
    for (i, point) in points.filter(|(_, point)| point.t >= t) {
        while second.state().t < point.t {
            first.step().unwrap();
            second.step().unwrap();
            assert_close("t", second.state().t, first.state().t, 1e-4);
        }
        for solver in [&first, &second] {
            let y = solver.interpolate(point.t).unwrap();
            assert_matches_reference(&problem, &soln, &y, i, FACTOR);
        }
    }
}

/// The checkpoints of `solve_with_checkpointing` give the solution at all times. With one
/// segment in memory (the default here) they do not need a solver.
fn check_checkpointing<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<Eqn>,
{
    let t_eval = [0.0, 0.7, 3.3, 9.0];
    let mut y = problem.context().vector_zeros(2);

    let mut solver = method.solver(&problem).unwrap();
    let (path, ys, ts, _) = solver.solve_with_checkpointing(9.0, None).unwrap();
    for (y, &t) in columns(&ys).iter().zip(&ts) {
        assert_solution(&problem, "ys", y, &exact_decay(t), FACTOR);
    }
    assert_eq!(path.len(), 1);
    assert!(!path[0].needs_solver());
    for t in t_eval {
        path[0]
            .interpolate::<NoCheckpointingSolver<_, _>>(None, t, &mut y)
            .unwrap();
        assert_state(&problem, "one segment", &y, &exact_decay(t), FACTOR);
    }

    // the replay solver makes the other segments again
    let mut solver = method.solver(&problem).unwrap();
    let (path, ..) = solver.solve_with_checkpointing(9.0, Some(2)).unwrap();
    assert!(path[0].needs_solver());
    for t in t_eval.into_iter().rev() {
        path[0].interpolate(Some(&mut solver), t, &mut y).unwrap();
        assert_state(&problem, "many segments", &y, &exact_decay(t), FACTOR);
    }
}

/// Checkpoints made by hand from single steps.
fn check_checkpoints_from_steps<Eqn, Method>(method: &Method, (problem, soln): Model<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let t_final = soln.solution_points.last().unwrap().t;
    let mut solver = method.solver(&problem).unwrap();
    let mut checkpoints = vec![solver.checkpoint()];
    let (mut ys, mut dys, mut ts) = (Vec::new(), Vec::new(), Vec::new());
    for i in 1.. {
        ts.push(solver.state().t);
        ys.push(solver.state().y.clone());
        dys.push(solver.state().dy.clone());
        solver.step().unwrap();
        if solver.state().t >= t_final {
            break;
        }
        if i % 30 == 0 {
            checkpoints.push(solver.checkpoint());
            ts.clear();
            ys.clear();
            dys.clear();
        }
    }
    checkpoints.push(solver.checkpoint());
    let segment = HermiteInterpolator::new(ys, dys, ts);
    let last = checkpoints.len() - 2;
    let checkpointer = Checkpointing::new(Some(&mut solver), last, checkpoints, Some(segment));
    assert!(checkpointer.needs_solver());

    let mut y = soln.solution_points[0].state.clone();
    checkpointer
        .interpolate::<NoCheckpointingSolver<_, _>>(None, checkpointer.last_t(), &mut y)
        .unwrap();
    let err = checkpointer
        .interpolate::<NoCheckpointingSolver<_, _>>(None, soln.solution_points[0].t, &mut y)
        .unwrap_err();
    assert!(err
        .to_string()
        .contains("solver is required to rebuild checkpoint interpolation segments"));
    for (i, point) in soln.solution_points.iter().enumerate().rev() {
        checkpointer
            .interpolate(Some(&mut solver), point.t, &mut y)
            .unwrap();
        assert_matches_reference(&problem, &soln, &y, i, FACTOR);
    }
}

/// A change of the configuration of a solver is used by the next step.
fn check_config<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    *solver.config_mut().as_base_mut().minimum_timestep = 1e8;
    assert_eq!(*solver.config().as_base_ref().minimum_timestep, 1e8);
    // force a step size reduction
    *solver.state_mut().h = 0.1;
    let result = (0..10).try_for_each(|_| solver.step().map(|_| ()));
    assert_solver_error!(result, OdeSolverError::StepSizeTooSmall { .. });
}

fn check_max_number_of_timesteps<Eqn, Method>(method: &Method, mut problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<Eqn>,
{
    problem.ode_options.max_number_timesteps = 2;
    let mut solver = method.solver(&problem).unwrap();
    let result = solver.solve(10.0);
    assert_solver_error!(
        result,
        OdeSolverError::TooManyTimesteps { num_steps: 2, .. }
    );
    let time = solver.state().t;
    let result = solver.step();
    assert_solver_error!(
        result,
        OdeSolverError::TooManyTimesteps { num_steps: 2, .. }
    );
    assert_eq!(solver.state().t, time);
}

/// A step that fails the error test the maximum number of times is an error, which does not count
/// the failures of the steps before.
fn check_max_error_test_failures<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    // much too large for the tolerances
    *solver.state_mut().h = 1e3;
    solver.step().unwrap();
    let before = solver.get_statistics().number_of_error_test_failures;
    assert!(before > 0);

    *solver
        .config_mut()
        .as_base_mut()
        .maximum_error_test_failures = 2;
    *solver.state_mut().h = 1e3;
    assert_solver_error!(
        solver.step(),
        OdeSolverError::TooManyErrorTestFailures {
            num_failures: 2,
            ..
        }
    );
    let after = solver.get_statistics().number_of_error_test_failures;
    assert_eq!(after - before, 2);
}

/// The maximum time step limits the steps in both directions of time, also when the state or the
/// stop time asks for more.
fn check_max_timestep<Eqn, Method>(method: &Method, mut problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let cap = 0.001;
    problem.ode_options.max_timestep = cap;
    for direction in [1.0, -1.0] {
        problem.h0 = direction;
        let mut solver = method.solver(&problem).unwrap();
        for _ in 0..12 {
            assert!(solver.state().h.abs() <= cap);
            let t = solver.state().t;
            solver.step().unwrap();
            let dt = direction * (solver.state().t - t);
            assert!(dt > 0.0 && dt <= cap * (1.0 + 1e-10));
        }
        let stop_step = 2.0 * cap * direction;
        *solver.state_mut().h = 2.0 * stop_step;
        solver.set_stop_time(solver.state().t + stop_step).unwrap();
        assert!((solver.state().h / stop_step - 1.0).abs() < 1e-12);
    }
}

/// A fixed step size does not change, also if it is more than the maximum, and does not permit a
/// stop time.
fn check_fixed_step<Eqn, Method>(method: &Method, mut problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let h = 0.1;
    problem.h0 = h;
    problem.ode_options.fixed_step = true;
    problem.ode_options.max_timestep = h / 2.0;
    let mut solver = method.solver(&problem).unwrap();
    for i in 1..=3 {
        solver.step().unwrap();
        assert_eq!(solver.state().h, h);
        assert_close("t", solver.state().t, i as f64 * h, 1e-14);
    }
    assert_solver_error!(
        solver.set_stop_time(1.0),
        OdeSolverError::StopTimeWithFixedStep
    );
}

/// A NaN of the right-hand side in one lane (for t > 1) is an error near that time.
fn check_nan_lane<Method, Eqn>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    solver.set_stop_time(2.0).unwrap();
    let result = loop {
        match solver.step() {
            Ok(OdeSolverStopReason::InternalTimestep) => {}
            result => break result,
        }
    };
    assert!(result.is_err(), "NaN accepted");
    assert_close("t", solver.state().t, 1.0, 1e-6);
}

/// Time scales of 1e-12 are solved, unless the minimum time step is too large.
fn check_fast_timescale<Eqn, Method>(method: &Method, mut problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<Eqn>,
{
    let p = problem.context().vector_from_vec(vec![1e12, 1.0]);
    problem.eqn_mut().set_params(&p);
    method.solver(&problem).unwrap().solve(5e-12).unwrap();
    problem.ode_options.min_timestep = 1e-13;
    let result = method.solver(&problem).unwrap().solve(5e-12);
    assert_solver_error!(result, OdeSolverError::StepSizeTooSmall { .. });
}

/// A final time just past the end of a step must not force a tiny rescale of the history, which
/// would ruin interpolation within the step before it (issue #421).
fn check_final_time_just_past_a_step<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethod<Eqn>,
{
    // the tolerances are 1e-10 and 1e-12: the error of many small steps of a low order method
    const LONG_FACTOR: Limit = Limit::new(250.0, 20.0);
    // find a step boundary without a stop time
    let mut probe = method.solver(&problem).unwrap();
    let mut previous_t = 0.0;
    while probe.state().t < 2.0 {
        previous_t = probe.state().t;
        probe.step().unwrap();
    }
    let midpoint = (previous_t + probe.state().t) / 2.0;
    for gap in [1e-6, 1e-10] {
        let t_eval = [midpoint, probe.state().t + gap];
        let mut solver = method.solver(&problem).unwrap();
        let (ys, _) = solver.solve_dense(&t_eval).unwrap();
        for (y, t) in columns(&ys).iter().zip(t_eval) {
            let what = format!("gap {gap:e}, t = {t}");
            assert_solution(&problem, &what, y, &[(-0.2 * t).exp()], LONG_FACTOR);
        }
    }
}

/// The step fails after a number of convergence failures, and does not try for ever.
fn check_unrecoverable_step<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    let result = solver.step();
    let nfails = solver.get_statistics().number_of_nonlinear_solver_fails;
    assert_solver_error!(
        result,
        OdeSolverError::TooManyNonlinearSolverFailures { num_failures, .. }
            if num_failures == nfails
    );
}

/// The initial state is consistent, with and without a line search, from a guess that needs many
/// Newton iterations.
fn check_consistent_state<Eqn, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<Eqn>,
    y: &[f64],
    dy: &[f64],
) where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    for line_search in [false, true] {
        problem.ic_options.use_linesearch = line_search;
        check_default_consistent_state(method, &problem, y, dy);
    }
}

/// As [check_consistent_state], with only the options of `problem`.
fn check_default_consistent_state<Eqn, Method>(
    method: &Method,
    problem: &OdeSolverProblem<Eqn>,
    y: &[f64],
    dy: &[f64],
) where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let state = method.state(problem).unwrap();
    assert_state(problem, "y", state.as_ref().y, y, FACTOR);
    assert_state(problem, "dy", state.as_ref().dy, dy, FACTOR);
}

/// Algebraic equations with no solution are an error, with and without a line search.
fn check_no_consistent_state<Eqn, Method>(method: &Method, mut problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    for line_search in [false, true] {
        problem.ic_options.use_linesearch = line_search;
        match method.state(&problem) {
            Err(DiffsolError::NonLinearSolverError(
                NonLinearSolverError::InitialConditionDidNotConverge,
            )) => {}
            Err(e) => panic!("unexpected error: {e}"),
            Ok(_) => panic!("expected an error"),
        }
    }
}

/// The `dy` of the state after each step is the derivative of the solution: the interpolation of
/// the checkpoints uses it.
fn check_dy_after_steps<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    while solver.state().t < 10.0 {
        solver.step().unwrap();
        let state = solver.state();
        let expected: Vec<_> = exact_decay(state.t).iter().map(|y| -K * y).collect();
        assert_state(&problem, "dy", state.dy, &expected, FACTOR);
    }
}

/// #481: with no mass matrix, `set_consistent` sets `dy = f(y)` after a change to `y`.
fn check_set_consistent<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut state = method.state(&problem).unwrap();
    state.as_mut().y.fill(2.0);
    method.set_consistent(&problem, &mut state).unwrap();
    assert_state(&problem, "dy", state.as_ref().dy, &[-0.2; 2], 1.0);
}

/// [nonlinear_algebraic_time_dependent_mass_problem] at t = 2.
fn check_set_consistent_time_dependent_mass<Eqn, Method>(
    method: &Method,
    problem: OdeSolverProblem<Eqn>,
) where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let mut state = Method::State::new_without_initialise(&problem).unwrap();
    *state.as_mut().t = 2.0;
    method.set_consistent(&problem, &mut state).unwrap();
    assert_state(&problem, "y", state.as_ref().y, &[2.0, 1.0], 1.0);
    assert_state(&problem, "dy", state.as_ref().dy, &[-1.0, -0.25], 1.0);
}

/// #490: a non-zero mass entry in the row or column of an algebraic state is an error.
fn check_off_diagonal_mass<Eqn, Method>(
    method: &Method,
    problem: impl Fn(f64, f64) -> OdeSolverProblem<Eqn>,
) where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let accepted = problem(0.0, 0.0);
    let state = method.state(&accepted).unwrap();
    assert_state(&accepted, "y", state.as_ref().y, &[1.0; 2], 1e-4);
    // the position is that of the first off-diagonal entry found
    for (m01, m10, position) in [(1.0, 0.0, (0, 1)), (0.0, 1.0, (1, 0))] {
        assert_solver_error!(
            method.state(&problem(m01, m10)),
            OdeSolverError::MassMatrixAlgebraicOffDiagonal { row, col } if (row, col) == position
        );
    }
}

/// The Jacobian of the solver is calculated at its state.
fn check_jacobian_at_state<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicit<T = f64, M = NalgebraMat<f64>>,
    Method: OdeMethod<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    for _ in 0..5 {
        solver.step().unwrap();
    }
    let expected = problem
        .eqn
        .rhs()
        .jacobian(solver.state().y, solver.state().t);
    let jacobian = solver.jacobian().unwrap();
    let entries = |m: &NalgebraMat<f64>| columns(m).iter().map(to_vec).collect::<Vec<_>>();
    assert_eq!(entries(&jacobian), entries(&expected));
}

/// A caller finds the event with a root and changes the state with `state_mut`: a ball that falls
/// from 10 and bounces with 0.8 of its speed.
#[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
fn check_ball_bounce<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquations<T = f64>,
    Method: OdeMethod<Eqn>,
{
    let (g, h, e) = (9.81_f64, 10.0_f64, 0.8_f64);
    let t_bounce = (2.0 * h / g).sqrt();
    let v_bounce = e * g * t_bounce;

    let mut solver = method.solver(&problem).unwrap();
    solver.set_stop_time(2.5).unwrap();
    let (t, _) = step_to_root(&mut solver);
    assert_close("t", t, t_bounce, 1e-6);
    let mut y = solver.interpolate(t).unwrap();
    // make sure that the ball is above the ground
    y.set_index(0, y.get_index(0).max(f64::EPSILON));
    y.set_index(1, y.get_index(1) * -e);
    let state = solver.state_mut();
    state.y.copy_from(&y);
    state.dy.set_index(0, y.get_index(1));
    *state.t = t;

    for _ in 0..3 {
        let reason = solver.step().unwrap();
        let dt = solver.state().t - t_bounce;
        assert!(dt > 0.0);
        let expected = [v_bounce * dt - 0.5 * g * dt * dt, v_bounce - g * dt];
        assert_state(&problem, "(x, v)", solver.state().y, &expected, FACTOR);
        if reason == OdeSolverStopReason::TstopReached {
            break;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Problems used only here
// ---------------------------------------------------------------------------------------------

/// `y' = -k y`, `y(0) = 1`.
fn scalar_decay<M: Matrix<T = f64> + 'static>(
    k: f64,
    rtol: f64,
    atol: f64,
) -> OdeSolverProblem<impl OdeEquationsImplicit<M = M, V = M::V, T = f64, C = M::C>> {
    OdeBuilder::<M>::new()
        .rtol(rtol)
        .atol([atol])
        .h0(1e-3)
        .p([k])
        .rhs_implicit(
            |y, p, _, dy| dy[0] = -p[0] * y[0],
            |_, p, _, v, jv| jv[0] = -p[0] * v[0],
        )
        .init(|_, _, y| y[0] = 1.0, 1)
        .build()
        .unwrap()
}

/// As [exponential_decay_with_reset_problem], with a root and a reset that have no derivatives.
fn decay_with_reset_no_derivatives<M: Matrix<T = f64> + 'static>(
) -> OdeSolverProblem<impl OdeEquationsImplicit<M = M, V = M::V, T = f64, C = M::C>> {
    OdeBuilder::<M>::new()
        .rhs_implicit(
            |y, _, _, dy| {
                dy[0] = -K * y[0];
                dy[1] = -K * y[1];
            },
            |_, _, _, v, jv| {
                jv[0] = -K * v[0];
                jv[1] = -K * v[1];
            },
        )
        .init(|_, _, y| y.fill(1.0), 2)
        .root(
            |y, _, _, g| {
                g[0] = y[0] - 0.6;
                g[1] = y[0] - 0.3;
            },
            2,
        )
        .reset(|_, _, _, y| y.fill(0.4))
        .build()
        .unwrap()
}

/// `u' = -u`, `0 = v^2 + 1`, which has no solution.
fn dae_with_no_solution<M: Matrix<T = f64> + 'static>(
) -> OdeSolverProblem<impl OdeEquationsImplicit<M = M, V = M::V, T = f64, C = M::C>> {
    OdeBuilder::<M>::new()
        .rhs_implicit(
            |x, _, _, y| {
                y[0] = -x[0];
                y[1] = x[1] * x[1] + 1.0;
            },
            |x, _, _, v, y| {
                y[0] = -v[0];
                y[1] = 2.0 * x[1] * v[1];
            },
        )
        .mass(|v, _, _, beta, y| {
            y[0] = v[0] + beta * y[0];
            y[1] *= beta;
        })
        .init(|_, _, y| y.fill(0.5), 2)
        .build()
        .unwrap()
}

/// `y' = -0.1 y` with a root at t = 0.999.
fn decay_with_time_root<M: Matrix<T = f64> + 'static>(
) -> OdeSolverProblem<impl OdeEquationsImplicit<M = M, V = M::V, T = f64, C = M::C>> {
    OdeBuilder::<M>::new()
        .rhs_implicit(
            |y, _, _, dy| dy[0] = -0.1 * y[0],
            |_, _, _, v, jv| jv[0] = -0.1 * v[0],
        )
        .init(|_, _, y| y[0] = 1.0, 1)
        .root(|_, _, t, g| g[0] = t - 0.999, 1)
        .build()
        .unwrap()
}

/// `y' = -y`, where the right-hand side of the last lane is NaN for t > 1.
fn nan_lane_problem(
    nbatch: usize,
) -> OdeSolverProblem<
    impl OdeEquationsImplicit<
        M = NalgebraMat<f64>,
        V = diffsol::NalgebraVec<f64>,
        T = f64,
        C = NalgebraContext,
    >,
> {
    let mut p = vec![0.0; nbatch];
    p[nbatch - 1] = 1.0;
    OdeBuilder::<NalgebraMat<f64>>::new()
        .context(NalgebraContext::with_nbatch(nbatch))
        .p(p)
        .rhs_implicit(
            |y, p, t, dy| {
                dy[0] = if p[0] == 1.0 && t > 1.0 {
                    f64::NAN
                } else {
                    -y[0]
                }
            },
            |_, _, _, v, jv| jv[0] = -v[0],
        )
        .init(|_, _, y| y[0] = 1.0, 1)
        .build()
        .unwrap()
}

/// `u' = -u`, `0 = v - u` with the mass matrix `[[1, m01], [m10, 0]]`.
fn dae_with_mass<M: Matrix<T = f64> + 'static>(
    m01: f64,
    m10: f64,
) -> OdeSolverProblem<impl OdeEquationsImplicit<M = M, V = M::V, T = f64, C = M::C>> {
    OdeBuilder::<M>::new()
        .rhs_implicit(
            |x, _, _, y| {
                y[0] = -x[0];
                y[1] = x[1] - x[0];
            },
            |_, _, _, v, y| {
                y[0] = -v[0];
                y[1] = v[1] - v[0];
            },
        )
        .mass(move |v, _, _, beta, y| {
            y[0] = v[0] + m01 * v[1] + beta * y[0];
            y[1] = m10 * v[0] + beta * y[1];
        })
        .init(|_, _, y| y.fill(1.0), 2)
        .build()
        .unwrap()
}

#[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
fn ball_problem<CG: diffsol::DiffSlCompile<diffsol::NalgebraVec<f64>>>(
) -> OdeSolverProblem<diffsol::DiffSl<NalgebraMat<f64>, CG>> {
    OdeBuilder::<NalgebraMat<f64>>::new()
        .build_from_diffsl(
            "
            g { 9.81 } h { 10.0 }
            u_i { x = h, v = 0 }
            F_i { v, -g }
            stop { x }
            ",
        )
        .unwrap()
}

// ---------------------------------------------------------------------------------------------
// The matrix of tests
// ---------------------------------------------------------------------------------------------

solver_tests! {
    mod nalgebra<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        decay: check_steps(exponential_decay_problem::<M>(1));
        decay_batched: check_steps(exponential_decay_problem::<M>(2));
        decay_backwards_in_time: check_steps(negative_exponential_decay_problem::<M>());
        logistic_no_out: check_steps(logistic_problem_adjoint_no_out::<M>());

        stop_times: check_stop_times(exponential_decay_problem::<M>(1));
        solve: check_solve(exponential_decay_problem::<M>(1).0, exact_decay);
        solve_out: check_solve(exponential_decay_problem_adjoint::<M>(1, true, false).0, |t| decay_out(&[K], t));
        solve_integrate_out: check_solve(exponential_decay_problem_adjoint::<M>(1, true, true).0, |t| decay_out_integral(&[K], t));
        solve_integrate_out_no_out: check_solve({
            let mut problem = exponential_decay_problem::<M>(1).0;
            assert!(problem.eqn.out().is_none());
            problem.integrate_out = true;
            problem
        }, decay_integral);

        step_after_rejected_stop_time: check_step_after_rejected_stop_time(exponential_decay_problem::<M>(1).0);
        times_out_of_range: check_times_out_of_range(exponential_decay_problem::<M>(1).0);
        stops_on_root: check_stops_on_root(exponential_decay_problem_with_root::<M>(false));
        stops_on_root_integrate_out: check_stops_on_root(exponential_decay_problem_with_root::<M>(true));
        root_index: check_root_index(exponential_decay_with_reset_problem::<M>());
        stop_time_after_root: check_stop_time_after_root();
        root_on_the_step_to_a_stop_time: check_root_on_the_step_to_a_stop_time(decay_with_time_root::<M>());

        resets: check_resets(exponential_decay_with_reset_problem::<M>());
        resets_no_derivatives: check_resets(decay_with_reset_no_derivatives::<M>());
        resets_staged: check_staged_resets(exponential_decay_with_reset_problem::<M>());
        resets_batched: check_batched_reset(exponential_decay_with_time_reset_problem::<M>(2));
        reset_after_step: check_reset_after_step(exponential_decay_with_reset_problem::<M>());

        resets_nonlinear: check_logistic_resets(logistic::<LogisticReset, M>());
        resets_nonlinear_batched: check_logistic_resets(logistic_batched::<LogisticReset, M>());
        reset_at_last_time: check_reset_at_last_time(logistic::<LogisticReset, M>());
        time_at_reset: check_time_at_reset(TimeReset::<1>);
        time_at_two_resets: check_time_at_reset(TimeReset::<2>);
        reset_after_window: check_reset_after_window();
        reset_after_small_steps: check_reset_after_small_steps();
        checkpointing_backwards: check_checkpointing_backwards(negative_exponential_decay_problem::<M>().0);
        error_after_last_time: check_error_after_last_time();
        solve_after_reset: check_solve_after_reset();
        step_to_last_time: check_step_to_last_time();
        stop_after_last_time: check_stop_after_last_time(logistic::<LogisticRoot, M>());
        chained_solves: check_chained_solves(logistic::<LogisticRoot, M>());
        state_at_reset_is_consistent: check_state_at_reset_is_consistent(logistic::<LogisticReset, M>());

        param_sweep: check_param_sweep(exponential_decay_problem::<M>(1).0);
        param_change_between_solvers: check_param_change_between_solvers(exponential_decay_problem::<M>(1).0);
        set_consistent: check_set_consistent(exponential_decay_problem::<M>(1).0);
        dy_after_steps: check_dy_after_steps(exponential_decay_problem::<M>(1).0);

        interpolate: check_interpolate(exponential_decay_problem::<M>(1).0);
        interpolate_out: check_interpolate(exponential_decay_problem_with_root::<M>(true));
        final_time_just_past_a_step: check_final_time_just_past_a_step(scalar_decay::<M>(0.2, 1e-10, 1e-12));

        restart_with_state_mut: check_restart_with_state_mut(exponential_decay_problem::<M>(1));
        restart_from_checkpoint: check_restart_from_checkpoint(exponential_decay_problem::<M>(1));
        set_state_after_change: check_set_state_after_change(exponential_decay_problem::<M>(1).0);
        checkpointing: check_checkpointing(exponential_decay_problem::<M>(1).0);

        config: check_config(robertson_ode::<M>(1).0);
        max_number_of_timesteps: check_max_number_of_timesteps(exponential_decay_problem::<M>(1).0);
        max_error_test_failures: check_max_error_test_failures(exponential_decay_problem::<M>(1).0);
        max_timestep: check_max_timestep(exponential_decay_problem::<M>(1).0);
        fixed_step: check_fixed_step(exponential_decay_problem::<M>(1).0);
        nan: check_nan_lane(nan_lane_problem(1));
        nan_in_one_lane: check_nan_lane(nan_lane_problem(2));

        #[cfg(feature = "diffsl-cranelift")]
        ball_bounce_cranelift: check_ball_bounce(ball_problem::<diffsol::CraneliftJitModule>());
        #[cfg(feature = "diffsl-llvm")]
        ball_bounce_llvm: check_ball_bounce(ball_problem::<diffsol::LlvmModule>());
    }

    mod nalgebra_runge_kutta<NalgebraMat<f64>, NalgebraLU<f64>> for [tr_bdf2, esdirk34, tsit45] {
        times_before_the_step: check_times_before_the_step(exponential_decay_problem::<M>(1).0);
    }

    // stiff problems and mass matrices
    mod nalgebra_implicit<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        mass: check_steps(exponential_decay_problem_with_mass::<M>());
        dae: check_steps(exponential_decay_with_algebraic_problem::<M>(1));
        dae_batched: check_steps(exponential_decay_with_algebraic_problem::<M>(2));
        dae_stop_times: check_stop_times(exponential_decay_with_algebraic_problem::<M>(1));
        robertson_dae: check_steps(robertson::<M>(false));
        robertson_dae_colored: check_steps(robertson::<M>(true));
        robertson_ode_batched: check_steps(robertson_ode::<M>(3));
        dydt_y2: check_steps(dydt_y2_problem::<M>(false, 10));
        dydt_y2_colored: check_steps(dydt_y2_problem::<M>(true, 10));
        gaussian_decay: check_steps(gaussian_decay_problem::<M>(10));
        #[cfg(feature = "diffsl-llvm")]
        robertson_llvm: check_steps(diffsol::ode_equations::test_models::robertson::robertson_diffsl_problem::<M, diffsol::LlvmModule>());
        #[cfg(feature = "diffsl-llvm")]
        robertson_ode_llvm: check_stop_times(diffsol::ode_equations::test_models::robertson_ode::robertson_ode_diffsl_problem::<M, diffsol::LlvmModule>());

        resets_mass: check_logistic_resets(logistic::<LogisticResetMass, M>());
        resets_dae: check_logistic_resets(logistic::<LogisticDaeReset, M>());
        resets_dae_batched: check_logistic_resets(logistic_batched::<LogisticDaeReset, M>());
        reset_at_last_time_dae: check_reset_at_last_time(logistic::<LogisticDaeReset, M>());
        state_at_reset_is_consistent_dae: check_state_at_reset_is_consistent(logistic::<LogisticDaeReset, M>());

        checkpoints_from_steps: check_checkpoints_from_steps(robertson::<M>(false));
        fast_timescale: check_fast_timescale(exponential_decay_problem::<M>(1).0);
        unrecoverable_step: check_unrecoverable_step(nonlinear_failure_problem::<M>());
        jacobian_at_state: check_jacobian_at_state(robertson_ode::<M>(1).0);
        jacobian_at_state_dae: check_jacobian_at_state(robertson::<M>(false).0);

        consistent_state: check_consistent_state(nonlinear_algebraic_problem::<M>(), &[2.0, 1.0], &[-2.0, -0.5]);
        consistent_state_line_search: check_default_consistent_state(&power_algebraic_problem::<M>(), &[1.0, 1.0], &[-1.0, -0.1]);
        consistent_state_dae: check_consistent_state(exponential_decay_with_algebraic_problem_sens::<M>().0, &[1.0; 3], &[-0.1; 3]);
        consistent_state_mass: check_consistent_state(exponential_decay_problem_with_mass::<M>().0, &[1.0; 2], &[-0.05, -0.1]);
        consistent_state_off_diagonal_mass: check_off_diagonal_mass(dae_with_mass::<M>);
        no_consistent_state: check_no_consistent_state(dae_with_no_solution::<M>());
        set_consistent_time_dependent_mass: check_set_consistent_time_dependent_mass(nonlinear_algebraic_time_dependent_mass_problem::<M>());
    }

    mod nalgebra_f32<NalgebraMat<f32>, NalgebraLU<f32>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        decay: check_steps(exponential_decay_problem::<M>(1));
    }

    #[cfg(feature = "diffsl-llvm")]
    mod nalgebra_heat1d<NalgebraMat<f64>, NalgebraLU<f64>> for [tsit45] {
        heat1d_llvm: check_steps(diffsol::ode_equations::test_models::heat1d::heat1d_diffsl_problem::<M, diffsol::LlvmModule, 10>());
    }

    // batched partial differential equations are slow with dense matrices
    mod nalgebra_heat2d<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf] {
        heat2d_batched: check_steps(heat2d_problem::<M, 10>(2));
    }

    mod faer<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        decay: check_steps(exponential_decay_problem::<M>(1));
        resets: check_resets(exponential_decay_with_reset_problem::<M>());
        resets_batched: check_batched_reset(exponential_decay_with_time_reset_problem::<M>(2));
    }

    mod faer_implicit<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        resets_dae: check_logistic_resets(logistic::<LogisticDaeReset, M>());
        robertson_dae: check_steps(robertson::<M>(false));
    }

    mod faer_sparse<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        decay: check_steps(exponential_decay_problem::<M>(1));
        resets: check_resets(exponential_decay_with_reset_problem::<M>());
        resets_batched: check_batched_reset(exponential_decay_with_time_reset_problem::<M>(2));
    }

    mod faer_sparse_implicit<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        dae: check_steps(exponential_decay_with_algebraic_problem::<M>(1));
        robertson_dae: check_steps(robertson::<M>(false));
        robertson_ode_one_lane: check_steps(robertson_ode::<M>(1));
        heat2d: check_steps(heat2d_problem::<M, 10>(1));
        foodweb: check_steps(foodweb_problem::<M, 10>(1));

        consistent_state: check_consistent_state(nonlinear_algebraic_problem::<M>(), &[2.0, 1.0], &[-2.0, -0.5]);
        consistent_state_line_search: check_default_consistent_state(&power_algebraic_problem::<M>(), &[1.0, 1.0], &[-1.0, -0.1]);
        consistent_state_dae: check_consistent_state(exponential_decay_with_algebraic_problem_sens::<M>().0, &[1.0; 3], &[-0.1; 3]);
        consistent_state_mass: check_consistent_state(exponential_decay_problem_with_mass::<M>().0, &[1.0; 2], &[-0.05, -0.1]);
        consistent_state_off_diagonal_mass: check_off_diagonal_mass(dae_with_mass::<M>);
        set_consistent_time_dependent_mass: check_set_consistent_time_dependent_mass(nonlinear_algebraic_time_dependent_mass_problem::<M>());
    }

    #[cfg(feature = "diffsl-llvm")]
    mod faer_sparse_llvm<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf] {
        heat2d: check_steps(diffsol::ode_equations::test_models::heat2d::heat2d_diffsl_problem::<M, diffsol::LlvmModule, 10>());
        foodweb: check_steps(diffsol::ode_equations::test_models::foodweb::foodweb_diffsl_problem::<M, diffsol::LlvmModule, 10>());
    }

    #[cfg(feature = "suitesparse")]
    mod klu<FaerSparseMat<f64>, diffsol::KLU<FaerSparseMat<f64>>> for [bdf, tr_bdf2, esdirk34] {
        robertson_dae: check_steps(robertson::<M>(false));
        heat2d: check_steps(heat2d_problem::<M, 10>(1));
    }

    #[cfg(feature = "cuda")]
    mod cuda<diffsol::CudaMat<f64>, diffsol::CudaLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        #[cfg(feature = "diffsl-llvm")]
        decay_llvm_batched: check_steps(diffsol::ode_equations::test_models::exponential_decay::exponential_decay_problem_diffsl::<M, diffsol::LlvmModule>(2, false));
        #[cfg(feature = "diffsl-llvm")]
        heat1d_llvm: check_steps(diffsol::ode_equations::test_models::heat1d::heat1d_diffsl_problem::<M, diffsol::LlvmModule, 10>());
        decay: check_steps(exponential_decay_problem::<M>(1));
        decay_batched: check_steps(exponential_decay_problem::<M>(2));
        resets_batched: check_batched_reset(exponential_decay_with_time_reset_problem::<M>(2));
        logistic_kernels: check_steps(diffsol::ode_equations::test_models::logistic_cuda::logistic_cuda_problem::<f64>(&[1.0]));
        logistic_kernels_batched: check_steps(diffsol::ode_equations::test_models::logistic_cuda::logistic_cuda_problem::<f64>(&[1.0, 0.5]));
    }

    #[cfg(feature = "cuda")]
    mod cuda_implicit<diffsol::CudaMat<f64>, diffsol::CudaLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        #[cfg(feature = "diffsl-llvm")]
        robertson_llvm: check_steps(diffsol::ode_equations::test_models::robertson::robertson_diffsl_problem::<M, diffsol::LlvmModule>());
        dae_batched: check_steps(exponential_decay_with_algebraic_problem::<M>(2));
    }

    #[cfg(feature = "cuda")]
    mod cuda_f32<diffsol::CudaMat<f32>, diffsol::CudaLU<f32>> for [bdf] {
        logistic_kernels_batched: check_steps(diffsol::ode_equations::test_models::logistic_cuda::logistic_cuda_problem::<f32>(&[1.0, 0.5]));
    }

    #[cfg(feature = "cuda-oxide")]
    mod cuda_oxide<diffsol::OxideMat<f64>, diffsol::OxideLU<f64>> for [bdf, tr_bdf2] {
        decay: check_steps(exponential_decay_problem::<M>(1));
        decay_batched: check_steps(exponential_decay_problem::<M>(2));
        robertson_ode_one_lane: check_steps(robertson_ode::<M>(1));
        robertson_ode_batched: check_steps(robertson_ode::<M>(4));
        heat2d: check_steps(heat2d_problem::<M, 10>(1));
        heat2d_batched: check_steps(heat2d_problem::<M, 10>(2));
        foodweb: check_steps(foodweb_problem::<M, 10>(1));
        foodweb_batched: check_steps(foodweb_problem::<M, 10>(2));
    }
}

/// Output times near a reset, in a solve much shorter than one unit of time: they are on the side of
/// the reset where they are, and the time of the reset is after it.
#[test]
fn short_solve_with_reset() {
    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;
    for scale in [1.0, 1e-3, 1e-6] {
        let problem = OdeBuilder::<M>::new()
            .rtol(1e-8)
            .atol([1e-8])
            .h0(1e-3 * scale)
            .rhs_implicit(
                move |x, _p, _t, y| y[0] = -x[0] / scale,
                move |_x, _p, _t, v, y| y[0] = -v[0] / scale,
            )
            .init(|_p, _t, y| y[0] = 1.0, 1)
            .root(move |_x, _p, t, y| y[0] = t - 0.5 * scale, 1)
            .reset(|_x, _p, _t, y| y[0] = 10.0)
            .build()
            .unwrap();
        let times = [0.1, 0.499, 0.5, 0.501, 1.0];
        let t_eval = times.map(|t| t * scale);
        macro_rules! check {
            ($($solver:tt)+) => {{
                let (ys, _) = problem.$($solver)+().unwrap().solve_dense(&t_eval).unwrap();
                for (y, t) in columns(&ys).iter().zip(times) {
                    let expected = if t < 0.5 { f64::exp(-t) } else { 10.0 * f64::exp(0.5 - t) };
                    let what = format!("{}, scale {scale:e}, t = {t}", stringify!($($solver)+));
                    assert_solution(&problem, &what, y, &[expected], 100.0);
                }
            }};
        }
        check!(bdf::<LS>);
        check!(tr_bdf2::<LS>);
        check!(esdirk34::<LS>);
        check!(tsit45);
    }
}

/// A dose at `t = 0`, which the model finds with a clock that starts at `t = -24`. The error of the
/// time of the root is that of the clock, and not relative to the time of the root.
#[test]
fn dose_after_run_in() {
    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;
    let problem = OdeBuilder::<M>::new()
        .t0(-24.0)
        .rtol(1e-8)
        .atol([1e-8])
        .rhs_implicit(
            |x, _p, _t, y| (y[0], y[1]) = (-x[0], 1.0),
            |_x, _p, _t, v, y| (y[0], y[1]) = (-v[0], 0.0),
        )
        .init(|_p, t, y| (y[0], y[1]) = (1.0, t), 2)
        .root(|x, _p, _t, y| y[0] = x[1], 1)
        .reset(|x, _p, _t, y| (y[0], y[1]) = (10.0, x[1] + 100.0))
        .build()
        .unwrap();
    let t_eval = [-1.0, 0.0, 1.0];
    let expected = [f64::exp(-23.0), 10.0, 10.0 * f64::exp(-1.0)];
    macro_rules! check {
        ($($solver:tt)+) => {{
            let (ys, _) = problem.$($solver)+().unwrap().solve_dense(&t_eval).unwrap();
            for (y, x) in columns(&ys).iter().zip(expected) {
                let x = [x, y[1]];
                assert_solution(&problem, stringify!($($solver)+), y, &x, 100.0);
            }
        }};
    }
    check!(bdf::<LS>);
    check!(tr_bdf2::<LS>);
    check!(esdirk34::<LS>);
    check!(tsit45);
}

mod errors {
    use super::*;

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;

    #[test]
    fn t_eval_not_increasing() {
        let (problem, _) = exponential_decay_problem::<M>(1);
        let mut solver = BdfMethod::<LS>::new().solver(&problem).unwrap();
        assert_solver_error!(
            solver.solve_dense(&[0.0, 1.0, 0.5, 2.0]),
            OdeSolverError::InvalidTEval
        );
    }

    #[test]
    fn solution_of_other_equations() {
        let method = BdfMethod::<LS>::new();
        let one_state = scalar_decay::<M>(0.1, 1e-6, 1e-6);
        let (two_states, _) = exponential_decay_problem::<M>(1);
        let mut soln = Solution::new_dense(vec![0.0, 1.0]).unwrap();
        method
            .solver(&one_state)
            .unwrap()
            .solve_soln(&mut soln)
            .unwrap();
        assert_solver_error!(
            method.solver(&two_states).unwrap().solve_soln(&mut soln),
            OdeSolverError::Other(_)
        );
    }

    #[test]
    fn explicit_method_with_mass() {
        let (problem, _) = exponential_decay_problem_with_mass::<M>();
        let method = ExplicitRkMethod::tsit45();
        let mut state = method.state(&problem).unwrap();
        assert_solver_error!(
            method.set_consistent(&problem, &mut state),
            OdeSolverError::MassMatrixNotSupported
        );
        assert_solver_error!(
            method.solver(&problem),
            OdeSolverError::MassMatrixNotSupported
        );
    }
}

/// The statistics of [solve_by_steps]. A change here is a change in the cost of the solvers.
mod statistics {
    use super::*;

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;

    #[test]
    fn decay() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            exponential_decay_problem::<M>(1), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          43        0      46       0     12      1      0      0     0    11    48     2     1     0
        tr_bdf2      46        0     110       0      8      1      0      0     0     7   112     2     1     0
        esdirk34     18        0      66       0      6      1      0      0     0     5    68     2     1     0
        tsit45        9        0       0       0      0      0      0      0     0     0    56     0     0     0
        "###);
    }

    #[test]
    fn decay_faer() {
        insta::assert_snapshot!(stats_table!(FaerLU<f64>, [bdf, tr_bdf2, esdirk34, tsit45],
            exponential_decay_problem::<FaerMat<f64>>(1), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          43        0      46       0     12      1      0      0     0    11    48     2     1     0
        tr_bdf2      46        0     110       0      8      1      0      0     0     7   112     2     1     0
        esdirk34     18        0      66       0      6      1      0      0     0     5    68     2     1     0
        tsit45        9        0       0       0      0      0      0      0     0     0    56     0     0     0
        "###);
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn decay_cuda() {
        insta::assert_snapshot!(stats_table!(diffsol::CudaLU<f64>, [bdf, tr_bdf2, esdirk34, tsit45],
            exponential_decay_problem::<diffsol::CudaMat<f64>>(1), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          43        0      46       0     12      1      0      0     0    11    48     2     1     0
        tr_bdf2      46        0     110       0      8      1      0      0     0     7   112     2     1     0
        esdirk34     18        0      66       0      6      1      0      0     0     5    68     2     1     0
        tsit45        9        0       0       0      0      0      0      0     0     0    56     0     0     0
        "###);
    }

    #[test]
    fn decay_with_algebraic() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            exponential_decay_with_algebraic_problem::<M>(1), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          30        0      31       0     11      1      0      0     0    10    38     9     3     0
        tr_bdf2      10        0      28       0      7      1      0      0     0     6    35     9     3     0
        esdirk34      7        0      27       0      6      1      0      0     0     5    34     9     3     0
        "###);
    }

    #[test]
    fn robertson_dae() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            robertson::<M>(false), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         306        7     638      10     78      1     10      0     7    60   644    42    14     0
        tr_bdf2     290        0    1606       7     56      1      7      0     0    48  1612    36    12     0
        esdirk34    232        0    2013      14     66      1     12      2     0    51  2019    48    16     0
        "###);
    }

    #[test]
    fn robertson_dae_colored() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            robertson::<M>(true), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         306        7     638      10     78      1     10      0     7    60   644    43    14     0
        tr_bdf2     290        0    1606       7     56      1      7      0     0    48  1612    37    12     0
        esdirk34    232        0    2013      14     66      1     12      2     0    51  2019    49    16     0
        "###);
    }

    #[test]
    fn robertson_ode_one_lane() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            robertson_ode::<M>(1), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         391        2     812       5     81      1      5      0     2    73     0     0     0     0
        tr_bdf2     378        1    2130       7     76      1      7      0     1    67     0     0     0     0
        esdirk34    252        0    2708       9     76      1      9      0     0    66     0     0     0     0
        "###);
    }

    #[test]
    fn robertson_ode_batched() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            robertson_ode::<M>(3), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         391        2     812       5     81      1      5      0     2    73     0     0     0     0
        tr_bdf2     378        1    2130       7     76      1      7      0     1    67     0     0     0     0
        esdirk34    252        0    2708       9     76      1      9      0     0    66     0     0     0     0
        "###);
    }

    #[test]
    fn dydt_y2() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            dydt_y2_problem::<M>(false, 10), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         157        4     275       0     32      1      0      0     4    27   277    40     4     0
        tr_bdf2     172        0     862       0     17      1      0      0     0    16   864    40     4     0
        esdirk34    100        2    1346       3     18      1      3      0     2    12  1348    40     4     0
        "###);
    }

    #[test]
    fn dydt_y2_colored() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            dydt_y2_problem::<M>(true, 10), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         157        4     275       0     32      1      0      0     4    27   277     5     4     0
        tr_bdf2     172        0     862       0     17      1      0      0     0    16   864     5     4     0
        esdirk34    100        2    1346       3     18      1      3      0     2    12  1348     5     4     0
        "###);
    }

    #[test]
    fn gaussian_decay() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            gaussian_decay_problem::<M>(10), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          64        6      97       0     22      1      0      0     6    15    99    20     2     0
        tr_bdf2      94        1     362       0     17      1      0      0     1    15   364    20     2     0
        esdirk34     52        1     434       0     16      1      0      0     1    14   436    20     2     0
        "###);
    }

    #[test]
    fn heat2d_sparse() {
        insta::assert_snapshot!(stats_table!(FaerSparseLU<f64>, [bdf, tr_bdf2, esdirk34],
            heat2d_problem::<FaerSparseMat<f64>, 10>(1), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         158        0     176       0     28      1      0      0     0    27     0     0     0     0
        tr_bdf2     298        0     692       0     31      1      0      0     0    30     0     0     0     0
        esdirk34    137        1     485       0     20      1      0      0     1    18     0     0     0     0
        "###);
    }

    #[test]
    fn foodweb_sparse() {
        insta::assert_snapshot!(stats_table!(FaerSparseLU<f64>, [bdf, tr_bdf2, esdirk34],
            foodweb_problem::<FaerSparseMat<f64>, 10>(1), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         146        0     297      13     40      1     13      0     0    26     0     0     0     0
        tr_bdf2     165        0     659       8     27      1      8      0     0    18     0     0     0     0
        esdirk34     92        1     577       7     22      1      7      0     1    13     0     0     0     0
        "###);
    }

    /// DiffSL does not count the calls of the right-hand side.
    #[test]
    #[cfg(feature = "diffsl-llvm")]
    fn heat1d_llvm() {
        use diffsol::{ode_equations::test_models::heat1d::heat1d_diffsl_problem, LlvmModule};
        insta::assert_snapshot!(stats_table!(LS, [tsit45],
            heat1d_diffsl_problem::<M, LlvmModule, 10>(), solve_by_steps), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        tsit45       93       11       0       0      0      0      0      0     0     0     0     0     0     0
        "###);
    }

    /// To t = 20, with six resets.
    #[test]
    fn resets() {
        fn run<Eqn, Method>(
            method: &Method,
            problem: &OdeSolverProblem<Eqn>,
            _: &(),
        ) -> OdeSolverStatistics
        where
            Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>,
            Method: OdeMethod<Eqn>,
        {
            let mut solver = method.solver(problem).unwrap();
            solver.solve(20.0).unwrap();
            solver.get_statistics().clone()
        }
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            (exponential_decay_with_reset_problem::<M>(), ()), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         120       24     202       0     65      1      0      0    24    40   216     6     3     0
        tr_bdf2      75        0     177       0     10      1      0      0     0     9   191     4     2     0
        esdirk34     38        0     138       0      8      1      0      0     0     7   152     2     1     0
        tsit45       13        0       0       0      0      0      0      0     0     0    92     0     0     0
        "###);
    }
}
