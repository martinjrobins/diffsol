//! Tests of the second-order forward sensitivities, with [OdeMethodSens2].
//!
//! The references are second central differences of the closed-form solutions of the models, or
//! central differences of accurate first-order sensitivities for the models that have none.

mod common;

use common::*;
use diffsol::{
    error::OdeSolverError,
    ode_equations::test_models::{ad_test_model::ad_test_problem, hessian_models::*},
    ode_solver::OdeSolverStatistics,
    BdfMethod, DefaultDenseMatrix, DefaultSolver, ExplicitRkMethod, FaerLU, FaerMat, FaerSparseLU,
    FaerSparseMat, Matrix, NalgebraLU, NalgebraMat, OdeBuilder, OdeEquations,
    OdeEquationsImplicitHessian, OdeEquationsImplicitSens, OdeMethodSens2, OdeSolverMethod,
    OdeSolverProblem, OdeSolverState, OdeSolverStopReason, Sensitivities2OdeSolverMethod,
    SensitivitiesOdeSolverMethod, Solution, Vector, VectorRef,
};
use diffsol_la::MatrixRef;

// ---------------------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------------------

/// The error of the first-order sensitivities that is permitted. The largest error is that of
/// tr_bdf2 (164).
const SENS_FACTOR: Limit = Limit::new(250.0, 40.0);
/// As [SENS_FACTOR], for the second-order sensitivities, which are not in the error control. The
/// largest error is that of tr_bdf2 (1270), a relative error of 1e-5.
const SENS2_FACTOR: Limit = Limit::new(2000.0, 600.0);
/// The limits of [assert_dense]: [SENS_FACTOR] and [SENS2_FACTOR].
const FACTORS: [Limit; 2] = [SENS_FACTOR, SENS2_FACTOR];

/// The columns of a dense solve at `t_eval`: the solution, and the first- and second-order
/// sensitivities. `exact(p, t)` is the solution of one lane.
#[allow(clippy::too_many_arguments)]
fn assert_dense<Eqn: OdeEquationsImplicitHessian<T = f64, V: DefaultDenseMatrix>>(
    problem: &OdeSolverProblem<Eqn>,
    what: &str,
    ys: &<Eqn::V as DefaultDenseMatrix>::M,
    sens: &[<Eqn::V as DefaultDenseMatrix>::M],
    sens2: &[<Eqn::V as DefaultDenseMatrix>::M],
    t_eval: &[f64],
    exact: impl Fn(&[f64], f64) -> Vec<f64>,
    [factor, factor2]: [Limit; 2],
) {
    let ys = columns(ys);
    let [sens, sens2] = [sens, sens2].map(|m| m.iter().map(columns).collect::<Vec<_>>());
    assert_eq!(sens.len(), problem.nsens_directions(), "{what}");
    assert_eq!(sens2.len(), problem.sens2_pairs().len(), "{what}");
    let mut all = sens.iter().chain(&sens2).chain([&ys]);
    assert!(all.all(|m| m.len() == t_eval.len()));
    for (j, &t) in t_eval.iter().enumerate() {
        let what = format!("{what}, t = {t}");
        let y = all_lanes(problem, |p| exact(p, t));
        assert_solution(problem, &what, &ys[j], &y, factor);
        let expected = sensitivities_of(problem, |p| exact(p, t));
        for (k, (sens, expected)) in sens.iter().zip(&expected).enumerate() {
            assert_sens(problem, &what, k, &sens[j], expected, factor);
        }
        let expected = second_order_sensitivities_of(problem, |p| exact(p, t));
        for (i, (sens2, expected)) in sens2.iter().zip(&expected).enumerate() {
            let what = format!("{what}, pair {i}");
            assert_solution(problem, &what, &sens2[j], expected, factor2);
        }
    }
}

/// The interpolant of the second-order sensitivities at the end of a step, and in it.
fn check_interpolate<M, Method>(method: &Method, problem: OdeSolverProblem<ModelEqn<Logistic, M>>)
where
    M: Matrix<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodSens2<ModelEqn<Logistic, M>>,
{
    let mut solver = method.solver_sens2(&problem).unwrap();
    step_past(&mut solver, 1.0);
    for t in [solver.state().t, 1.0] {
        let sens2 = channels(
            &solver.interpolate_sens2(t).unwrap(),
            problem.sens2_pairs().len(),
        );
        let expected = second_order_sensitivities_of(&problem, |p| vec![Logistic::solution(p, t)]);
        assert_eq!(sens2.len(), expected.len());
        for (sens2, expected) in sens2.iter().zip(&expected) {
            assert_state(&problem, "s2", sens2, expected, SENS2_FACTOR);
        }
    }
    assert!(solver.interpolate_sens2(1e6).is_err());
}

/// `solve_dense_second_order_sensitivities` applies the resets and continues.
/// `solve_soln_second_order_sensitivities` stops at each of them, and a caller that applies the
/// reset and makes a new solver gets the same solution.
fn check_solve<D, M, Method>(method: &Method, problem: OdeSolverProblem<ModelEqn<D, M>>)
where
    D: HessModel,
    M: Matrix<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodSens2<ModelEqn<D, M>>,
{
    let nresets = if D::HAS_RESET { 2 } else { 0 };
    check_solve_at(
        method,
        problem,
        &LOGISTIC_T_EVAL,
        logistic_at::<D>,
        nresets,
        FACTORS,
    );
}

/// The values at a time exactly at a reset are those after it, for a small error of the time of the
/// root to each side.
fn check_time_at_reset<const N: usize, Method>(method: &Method, _: TimeReset<N>)
where
    Method: OdeMethodSens2<ModelEqn<TimeReset<N>, NalgebraMat<f64>>>,
{
    for (e, t_eval) in time_reset_cases(N) {
        check_solve_at(
            method,
            time_reset::<N, NalgebraMat<f64>>(e),
            t_eval,
            time_reset_at::<N>,
            N,
            FACTORS.map(|f| f.for_resets(N)),
        );
    }
}

/// [check_solve] at the times `t_eval`, for the solution `exact(p, t)` with `expected_nresets` resets.
fn check_solve_at<D, M, Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<D, M>>,
    t_eval: &[f64],
    exact: fn(&[f64], f64) -> Vec<f64>,
    expected_nresets: usize,
    factors: [Limit; 2],
) where
    D: HessModel,
    M: Matrix<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodSens2<ModelEqn<D, M>>,
{
    let mut solver = method.solver_sens2(&problem).unwrap();
    let (ys, sens, sens2, reason) = solver
        .solve_dense_second_order_sensitivities(t_eval)
        .unwrap();
    assert_eq!(reason, OdeSolverStopReason::TstopReached);
    assert_dense(
        &problem, "dense", &ys, &sens, &sens2, t_eval, exact, factors,
    );

    let mut soln = Solution::new_dense(t_eval.to_vec()).unwrap();
    let mut state = method.state_sens2(&problem).unwrap();
    let mut nresets = 0;
    loop {
        let mut solver = method
            .solver_sens2_from_state(&problem, state)
            .unwrap()
            .solve_soln_second_order_sensitivities(&mut soln)
            .unwrap();
        if soln.is_complete() {
            break;
        }
        let Some(OdeSolverStopReason::RootFound(_, root)) = soln.stop_reason else {
            panic!("the solve stopped with no root");
        };
        solver.apply_reset_with_sens2(root).unwrap();
        state = solver.into_state();
        nresets += 1;
        assert!(nresets < 10, "the solve does not finish");
    }
    assert_eq!(nresets, expected_nresets);
    assert_eq!(soln.ts, t_eval);
    assert_dense(
        &problem,
        "staged",
        &soln.ys,
        &soln.y_sens[..],
        &soln.y_sens2[..],
        t_eval,
        exact,
        factors,
    );
}

/// The sensitivities of a solve that stops at a root include the change of the stop time, in the
/// last column.
fn check_stops_on_root<D, M, Method>(method: &Method, problem: OdeSolverProblem<ModelEqn<D, M>>)
where
    D: HessModel,
    M: Matrix<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodSens2<ModelEqn<D, M>>,
{
    let (t_root, _) = logistic_stop::<D>(&LOGISTIC_P);
    let exact = logistic_to_stop::<D>;
    let mut solver = method.solver_sens2(&problem).unwrap();
    let (ys, sens, sens2, reason) = solver
        .solve_dense_second_order_sensitivities(&STOP_T_EVAL)
        .unwrap();
    assert!(matches!(reason, OdeSolverStopReason::RootFound(_, 0)));
    let t = solver.state().t;
    assert_close("root", t, t_root, 1e-6);
    let times = [0.2, 0.4, t];
    assert_dense(
        &problem, "dense", &ys, &sens, &sens2, &times, exact, FACTORS,
    );

    // a time at the root is the stop column
    let mut solver = method.solver_sens2(&problem).unwrap();
    let (ys, sens, sens2, _) = solver
        .solve_dense_second_order_sensitivities(&[0.2, 0.4, t, 2.0])
        .unwrap();
    let what = "time at the stop";
    assert_dense(&problem, what, &ys, &sens, &sens2, &times, exact, FACTORS);

    let mut soln = Solution::new_dense(STOP_T_EVAL.to_vec()).unwrap();
    let solver = method
        .solver_sens2(&problem)
        .unwrap()
        .solve_soln_second_order_sensitivities(&mut soln)
        .unwrap();
    assert!(!soln.is_complete());
    soln.truncate_sens2(&solver).unwrap();
    assert!(soln.is_complete());
    assert_eq!(soln.ts, times);
    assert_dense(
        &problem,
        "truncated",
        &soln.ys,
        &soln.y_sens[..],
        &soln.y_sens2[..],
        &times,
        exact,
        FACTORS,
    );
}

/// The second-order sensitivities, multiplied by the parameters, against differences of accurate
/// first-order sensitivities.
fn check_against_sens<Eqn, Ref, Method>(
    method: &Method,
    problem: OdeSolverProblem<Eqn>,
    mut reference: OdeSolverProblem<Ref>,
    t_eval: &[f64],
) where
    Eqn: OdeEquationsImplicitHessian<T = f64, V: DefaultDenseMatrix>,
    Ref: OdeEquationsImplicitSens<T = f64, V: DefaultDenseMatrix, M: DefaultSolver>,
    Method: OdeMethodSens2<Eqn>,
    for<'b> &'b Ref::V: VectorRef<Ref::V>,
    for<'b> &'b Ref::M: MatrixRef<Ref::M>,
{
    let p = params(&problem).concat();
    let expected: Vec<_> = (0..p.len())
        .map(|k| relative_derivative_of_sensitivities(&mut reference, k, t_eval))
        .collect();
    let mut solver = method.solver_sens2(&problem).unwrap();
    let (_, _, sens2, _) = solver
        .solve_dense_second_order_sensitivities(t_eval)
        .unwrap();
    let pairs = problem.sens2_pairs();
    assert_eq!(sens2.len(), pairs.len());
    for ((k, l), sens2) in pairs.into_iter().zip(&sens2) {
        for ((s, expected), t) in columns(sens2).iter().zip(&expected[l][k]).zip(t_eval) {
            let s = s.clone() * diffsol::scale(p[k] * p[l]);
            let what = format!("t = {t}, pair {k} {l}");
            assert_state(&problem, &what, &s, expected, SENS2_FACTOR);
        }
    }
}

/// The second-order sensitivities are not in the error control, so a solve with them takes almost
/// the same number of steps as one with the first-order sensitivities only: to
/// `max_difference`, relative. The solves of the second-order sensitivities of an implicit solver
/// can cause more updates of the Newton matrix.
fn check_steps_near_first_order<Eqn, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<Eqn>,
    t_eval: &[f64],
    max_difference: f64,
) where
    Eqn: OdeEquationsImplicitHessian<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodSens2<Eqn>,
{
    let sens_atol = problem.atol.clone();
    for tolerances in [None, Some((problem.rtol, sens_atol))] {
        (problem.sens_rtol, problem.sens_atol) = tolerances.unzip();
        let mut solver = method.solver_sens2(&problem).unwrap();
        solver
            .solve_dense_second_order_sensitivities(t_eval)
            .unwrap();
        let steps2 = solver.get_statistics().number_of_steps as f64;
        let mut solver = method.solver_sens(&problem).unwrap();
        solver.solve_dense_sensitivities(t_eval).unwrap();
        let steps = solver.get_statistics().number_of_steps as f64;
        assert!(
            (steps2 - steps).abs() <= max_difference * steps,
            "{steps2} and {steps} steps"
        );
    }
}

/// A state for the second-order sensitivities can start a solver of the first-order
/// sensitivities.
fn check_first_order_solver_accepts_state<Eqn, Method>(
    method: &Method,
    problem: OdeSolverProblem<Eqn>,
) where
    Eqn: OdeEquationsImplicitHessian<T = f64>,
    Method: OdeMethodSens2<Eqn>,
{
    let state = method.state_sens2(&problem).unwrap();
    let mut solver = method.solver_sens_from_state(&problem, state).unwrap();
    solver.step().unwrap();
    let t0 = solver.state().t;
    solver.step().unwrap();
    let t = 0.5 * (t0 + solver.state().t);
    solver.state_mut_back(t).unwrap();
    assert_eq!(solver.state().t, t);
}

/// The first-order reset does not change the second-order sensitivities, so it is an error on a
/// solver that has them.
fn check_first_order_reset_is_an_error<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitHessian<T = f64>,
    Method: OdeMethodSens2<Eqn>,
{
    let mut solver = method.solver_sens2(&problem).unwrap();
    let (t, root) = step_to_root(&mut solver);
    solver.state_mut_back(t).unwrap();
    let err = solver.apply_reset_with_sens(root).unwrap_err();
    assert!(err.to_string().contains("apply_reset_with_sens2"), "{err}");
    solver.apply_reset_with_sens2(root).unwrap();
}

/// After a change to the algebraic state and the derivatives of a DAE, `set_consistent_sens2`
/// gives the first state again.
fn check_set_consistent<Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<LogisticDaeReset, NalgebraMat<f64>>>,
) where
    Method: OdeMethodSens2<ModelEqn<LogisticDaeReset, NalgebraMat<f64>>>,
{
    let expected = method.state_sens2(&problem).unwrap();
    let mut state = expected.clone();
    let s = state.as_mut();
    s.y.set_index(1, s.y.get_index(1) + 0.1);
    for v in [s.dy, s.ds, s.ds2] {
        v.fill(7.0);
    }
    method.set_consistent_sens2(&problem, &mut state).unwrap();
    let (a, e) = (state.as_ref(), expected.as_ref());
    for (what, a, e, nchannels) in [
        ("y", a.y, e.y, 1),
        ("dy", a.dy, e.dy, 1),
        ("s", a.s, e.s, 3),
        ("ds", a.ds, e.ds, 3),
        ("s2", a.s2, e.s2, 6),
        ("ds2", a.ds2, e.ds2, 6),
    ] {
        for (a, e) in channels(a, nchannels).iter().zip(channels(e, nchannels)) {
            assert_state(&problem, what, a, &to_vec(&e), 1.0);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Staged solves with a model index for each segment
// ---------------------------------------------------------------------------------------------

#[cfg(feature = "diffsl-llvm")]
mod staged {
    use super::{
        model_index::{restart, Eqn, Problem, P, STOP_ROOT, T_FIXED},
        *,
    };
    use diffsol::{Op, SdirkMethod};

    type LS = NalgebraLU<f64>;

    /// Solve to `t_final`, to the stop, or to just after `max_resets` resets, with the model index
    /// of the last root. The event is calculated with the model before the reset, and applied
    /// with the one after it. Returns `y`, `s` and `s2`.
    fn solve<Method: OdeMethodSens2<Eqn>>(
        method: &Method,
        problem: &mut Problem,
        p: &[f64],
        t_final: f64,
        max_resets: usize,
    ) -> [Vec<f64>; 3] {
        restart(problem, p);
        let mut state = method.state_sens2(problem).unwrap();
        for _ in 0..max_resets {
            let mut solver = method.solver_sens2_from_state(problem, state).unwrap();
            solver.set_stop_time(t_final).unwrap();
            let root = loop {
                match solver.step().unwrap() {
                    OdeSolverStopReason::InternalTimestep => {}
                    OdeSolverStopReason::TstopReached => break None,
                    OdeSolverStopReason::RootFound(t, root) => {
                        solver.state_mut_back(t).unwrap();
                        break Some(root);
                    }
                }
            };
            state = solver.into_state();
            let Some(root) = root.filter(|&root| root != STOP_ROOT) else {
                break;
            };
            let mut s = state.as_mut();
            if problem.eqn.mass().is_some() {
                let event = s.reset_event_sens2_mass::<LS, _>(problem, root).unwrap();
                problem.eqn_mut().set_model_index(root);
                s.apply_reset_event_with_sens2_mass::<LS, _>(problem, event)
                    .unwrap();
            } else {
                let event = s.reset_event_sens2(problem, root).unwrap();
                problem.eqn_mut().set_model_index(root);
                s.apply_reset_event_with_sens2(problem, event).unwrap();
            }
        }
        let state = state.as_ref();
        [to_vec(state.y), to_vec(state.s), to_vec(state.s2)]
    }

    /// The states, and the first- and second-order sensitivities, for each channel.
    fn assert_states(problem: &Problem, actual: &[Vec<f64>; 3], expected: &[Vec<f64>; 3]) {
        let n = problem.eqn.nstates();
        for ((what, factor), (a, e)) in
            [("y", SENS_FACTOR), ("s", SENS_FACTOR), ("s2", SENS2_FACTOR)]
                .into_iter()
                .zip(actual.iter().zip(expected))
        {
            assert_eq!(a.len(), e.len());
            for (i, (a, e)) in a.chunks(n).zip(e.chunks(n)).enumerate() {
                let a = Vector::from_vec(a.to_vec(), *problem.context());
                assert_state(problem, &format!("{what} {i}"), &a, e, factor);
            }
        }
    }

    /// All the functions of the model `code` use the model index. The reference is differences of
    /// accurate ESDIRK34 solves.
    pub fn check_model_index<Method: OdeMethodSens2<Eqn>>(method: &Method, code: &str) {
        let expected: [Vec<f64>; 3] = shared(code.to_string(), || {
            let esdirk34 = SdirkMethod::<LS, _>::esdirk34();
            let mut accurate = model_index::problem(code, &P, 1e-10);
            let nstates = accurate.eqn.nstates();
            // `y` and `s`
            let mut reference =
                |p: &[f64]| solve(&esdirk34, &mut accurate, p, T_FIXED, usize::MAX)[..2].concat();
            let nparams = P.len();
            let y = reference(&P)[..nstates].to_vec();
            let (mut s, mut s2) = (Vec::new(), Vec::new());
            for k in 0..nparams {
                let derivative = derivative(&mut reference, &P, &unit(nparams, k), 1e-4);
                s.extend_from_slice(&derivative[..nstates]);
                // the pairs `(k, l)` with `l >= k`
                s2.extend_from_slice(&derivative[(k + 1) * nstates..]);
            }
            [y, s, s2]
        });

        let mut problem = model_index::problem(code, &P, 1e-8);
        let actual = solve(method, &mut problem, &P, T_FIXED, usize::MAX);
        assert_states(&problem, &actual, &expected);
    }

    /// `y' = in_i[N] y`, with the root `y = 2` and the reset `y / 2`: after the reset the solution
    /// is `exp(b (t - ln 2 / a))`.
    pub fn check_growth_after_reset<Method: OdeMethodSens2<Eqn>>(method: &Method) {
        const CODE: &str = "
            in_i { a = 1, b = 3 }
            u_i { y = 1 }
            F_i { in_i[N] * y }
            stop_i { 1, y - 2 }
            reset_i { y / 2 }
        ";
        let p = [1.0, 3.0];
        let mut problem = model_index::problem(CODE, &p, 1e-8);
        // the state just after the reset
        let actual = solve(method, &mut problem, &p, 2.0, 1);
        let ln2 = 2.0_f64.ln();
        let s2 = vec![-6.0 * ln2 + 9.0 * ln2 * ln2, ln2, 0.0];
        assert_states(&problem, &actual, &[vec![1.0], vec![3.0 * ln2, 0.0], s2]);
    }

    /// The time of the reset changes with the input of the model before the reset (`c0`), and not
    /// with that of the model after it (`c1`).
    pub fn check_root_uses_old_model<Method: OdeMethodSens2<Eqn>>(method: &Method) {
        const CODE: &str = "
            in_i { c0 = 2, c1 = 5 }
            u_i { y = 1 }
            F_i { y }
            stop_i { 1, y - in_i[N] }
            reset_i { 1 }
        ";
        let p = [2.0, 5.0];
        let mut problem = model_index::problem(CODE, &p, 1e-8);
        let actual = solve(method, &mut problem, &p, 1.0, usize::MAX);
        // y = exp(t - ln c0) after the reset
        let y = 1.0_f64.exp() / 2.0;
        let expected = [vec![y], vec![-y / 2.0, 0.0], vec![y / 2.0, 0.0, 0.0]];
        assert_states(&problem, &actual, &expected);
    }

    /// The model `LogisticReset` in DiffSL.
    pub fn check_logistic_resets<Method: OdeMethodSens2<Eqn>>(method: &Method) {
        let problem = model_index::problem(model_index::LOGISTIC_RESET, &LOGISTIC_P, 1e-8);
        let mut solver = method.solver_sens2(&problem).unwrap();
        let (ys, sens, sens2, _) = solver
            .solve_dense_second_order_sensitivities(&LOGISTIC_T_EVAL)
            .unwrap();
        let exact = logistic_at::<LogisticReset>;
        assert_dense(
            &problem,
            "dense",
            &ys,
            &sens[..],
            &sens2[..],
            &LOGISTIC_T_EVAL,
            exact,
            FACTORS,
        );
    }

    /// The event of one order cannot be used for the reset of the other order.
    #[test]
    fn event_of_the_other_order() {
        let method = ExplicitRkMethod::tsit45();
        let problem = model_index::problem(model_index::ODE, &P, 1e-8);
        let mut state = method.state_sens2(&problem).unwrap();
        let mut state = state.as_mut();
        let event = state.reset_event_sens(&problem, 1).unwrap();
        let err = state
            .apply_reset_event_with_sens2(&problem, event)
            .unwrap_err();
        assert!(err.to_string().contains("reset_event_sens2"), "{err}");
        let event = state.reset_event_sens2(&problem, 1).unwrap();
        let err = state
            .apply_reset_event_with_sens(&problem, event)
            .unwrap_err();
        assert!(err.to_string().contains("apply_reset_with_sens2"), "{err}");
    }
}

// ---------------------------------------------------------------------------------------------
// Problems used only here
// ---------------------------------------------------------------------------------------------

/// `problem` with pairs of directions that are not in order.
fn with_pairs<Eqn: OdeEquations>(mut problem: OdeSolverProblem<Eqn>) -> OdeSolverProblem<Eqn> {
    problem.sens_pairs = Some(vec![(0, 1), (1, 0), (2, 1), (1, 2)]);
    problem
}

const AD_TEST_T_EVAL: [f64; 3] = [0.5, 2.0, 5.0];

// ---------------------------------------------------------------------------------------------
// The test matrix
// ---------------------------------------------------------------------------------------------

#[rustfmt::skip]
solver_tests! {
    mod nalgebra<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        solve: check_solve(logistic::<Logistic, M>());
        against_sens: check_against_sens(controlled(ad_test_problem::<M>(AD_TEST_P, false, 1e-8)), controlled(ad_test_problem::<Dense>(AD_TEST_P, false, 1e-8)), &AD_TEST_T_EVAL);
        pairs: check_solve(with_pairs(logistic::<Logistic, M>()));
        seed: check_solve(seeded(logistic::<Logistic, M>(), &SEED));
        seed_batched: check_solve(seeded(logistic_batched::<Logistic, M>(), &SEED_BATCHED));
        interpolate: check_interpolate(logistic::<Logistic, M>());

        resets: check_solve(logistic::<LogisticReset, M>());
        time_at_reset: check_time_at_reset(TimeReset::<1>);
        time_at_two_resets: check_time_at_reset(TimeReset::<2>);
        resets_fd_time_terms: check_solve(logistic::<LogisticResetFd, M>());
        resets_pairs: check_solve(with_pairs(logistic::<LogisticReset, M>()));
        resets_seed_batched: check_solve(seeded(logistic_batched::<LogisticReset, M>(), &SEED_BATCHED));
        stops_on_root: check_stops_on_root(logistic::<LogisticRoot, M>());
        stops_on_root_fd_time_terms: check_stops_on_root(logistic::<NoReset<LogisticResetFd>, M>());
        stops_on_root_pairs: check_stops_on_root(with_pairs(logistic::<LogisticRoot, M>()));
        stops_on_root_seed_batched: check_stops_on_root(seeded(logistic_batched::<LogisticRoot, M>(), &SEED_BATCHED));

        first_order_solver_accepts_state: check_first_order_solver_accepts_state(logistic::<Logistic, M>());
        first_order_reset_is_an_error: check_first_order_reset_is_an_error(logistic::<LogisticReset, M>());

        #[cfg(feature = "diffsl-llvm")]
        resets_llvm: staged::check_logistic_resets();
        #[cfg(feature = "diffsl-llvm")]
        model_index_ode: staged::check_model_index(model_index::ODE);
        #[cfg(feature = "diffsl-llvm")]
        model_index_ode_tensor: staged::check_model_index(model_index::ODE_TENSOR);
        #[cfg(feature = "diffsl-llvm")]
        model_index_growth_after_reset: staged::check_growth_after_reset();
        #[cfg(feature = "diffsl-llvm")]
        model_index_root_uses_old_model: staged::check_root_uses_old_model();
    }

    // stiff problems and mass matrices
    mod nalgebra_implicit<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        dae: check_against_sens(controlled(ad_test_problem::<M>(AD_TEST_P, true, 1e-8)), controlled(ad_test_problem::<Dense>(AD_TEST_P, true, 1e-8)), &AD_TEST_T_EVAL);
        robertson_ode: check_against_sens(robertson_model::<false, M>(1e-8, 1e-12), robertson_model::<false, Dense>(1e-8, 1e-12), &ROBERTSON_T_EVAL[..4]);
        robertson_dae: check_against_sens(robertson_model::<true, M>(1e-8, 1e-12), robertson_model::<true, Dense>(1e-8, 1e-12), &ROBERTSON_T_EVAL[..4]);

        resets_mass: check_solve(logistic::<LogisticResetMass, M>());
        resets_dae: check_solve(logistic::<LogisticDaeReset, M>());
        resets_dae_seed_batched: check_solve(seeded(logistic_batched::<LogisticDaeReset, M>(), &SEED_BATCHED));
        stops_on_root_mass: check_stops_on_root(logistic::<NoReset<LogisticResetMass>, M>());
        stops_on_root_dae: check_stops_on_root(logistic::<LogisticDaeRoot, M>());

        steps_near_first_order_ode: check_steps_near_first_order(robertson_model::<false, M>(1e-6, 1e-10), &ROBERTSON_T_EVAL[..4], 0.1);
        steps_near_first_order_dae: check_steps_near_first_order(robertson_model::<true, M>(1e-6, 1e-10), &ROBERTSON_T_EVAL[..4], 0.1);
        set_consistent: check_set_consistent(logistic::<LogisticDaeReset, M>());

        #[cfg(feature = "diffsl-llvm")]
        model_index_dae: staged::check_model_index(model_index::DAE);
        #[cfg(feature = "diffsl-llvm")]
        model_index_dae_tensor: staged::check_model_index(model_index::DAE_TENSOR);
    }

    mod nalgebra_explicit<NalgebraMat<f64>, NalgebraLU<f64>> for [tsit45] {
        same_steps_as_first_order: check_steps_near_first_order(logistic::<Logistic, M>(), &[1.0, 5.0, 10.0], 0.0);
    }

    mod faer<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        solve: check_solve(logistic::<Logistic, M>());
        resets_seed_batched: check_solve(seeded(logistic_batched::<LogisticReset, M>(), &SEED_BATCHED));
    }

    mod faer_implicit<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        resets_dae: check_solve(logistic::<LogisticDaeReset, M>());
    }

    mod faer_sparse<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        against_sens: check_against_sens(controlled(ad_test_problem::<M>(AD_TEST_P, false, 1e-8)), controlled(ad_test_problem::<Dense>(AD_TEST_P, false, 1e-8)), &AD_TEST_T_EVAL);
    }

    mod faer_sparse_implicit<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        dae: check_against_sens(controlled(ad_test_problem::<M>(AD_TEST_P, true, 1e-8)), controlled(ad_test_problem::<Dense>(AD_TEST_P, true, 1e-8)), &AD_TEST_T_EVAL);
    }

    #[cfg(feature = "cuda")]
    mod cuda<diffsol::CudaMat<f64>, diffsol::CudaLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        solve: check_solve(logistic::<Logistic, M>());
        resets_seed_batched: check_solve(seeded(logistic_batched::<LogisticReset, M>(), &SEED_BATCHED));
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
    fn invalid_pairs() {
        for (pairs, is_ok) in [(vec![(0, 2)], true), (vec![(0, 3)], false), (vec![], false)] {
            let mut problem = logistic::<Logistic, M>();
            problem.sens_pairs = Some(pairs);
            assert_eq!(method().solver_sens2(&problem).is_ok(), is_ok);
        }
    }

    #[test]
    fn integrate_out() {
        let mut problem = logistic::<Logistic, M>();
        problem.integrate_out = true;
        assert!(method().solver_sens2(&problem).is_err());
    }

    #[test]
    fn explicit_method_with_mass() {
        let problem = logistic::<LogisticResetMass, M>();
        assert_solver_error!(
            ExplicitRkMethod::tsit45().solver_sens2(&problem),
            OdeSolverError::MassMatrixNotSupported
        );
    }

    #[test]
    fn solution_without_evaluation_times() {
        let problem = logistic::<Logistic, M>();
        let solver = method().solver_sens2(&problem).unwrap();
        assert_solver_error!(
            solver.solve_soln_second_order_sensitivities(&mut Solution::new(1.0)),
            OdeSolverError::Other(message) if message.contains("new_dense")
        );
    }

    /// At a grazing root the root function is constant in time along the solution.
    #[test]
    fn grazing_root() {
        let problem = logistic::<LogisticReset, M>();
        let mut solver = method().solver_sens2(&problem).unwrap();
        // at y = 0 and t = 0: f = 0 and r_t = 0
        let state = solver.state_mut();
        state.y.fill(0.0);
        state.dy.fill(0.0);
        let err = solver.apply_reset_with_sens2(0).unwrap_err();
        assert!(err.to_string().contains("zero"), "{err}");
    }

    #[test]
    fn builder_validates_pairs() {
        let builder = || {
            OdeBuilder::<M>::new()
                .p([0.1, 1.0])
                .rhs_sens_implicit(
                    |x, p, _t, y| y[0] = -p[0] * x[0],
                    |_x, p, _t, v, y| y[0] = -p[0] * v[0],
                    |x, _p, _t, v, y| y[0] = -v[0] * x[0],
                )
                .init_sens(|p, _t, y| y[0] = p[1], |_p, _t, v, y| y[0] = v[1], 1)
        };
        assert!(builder().sens_pairs(vec![(0, 1)]).build().is_ok());
        assert!(builder().sens_pairs(vec![(0, 2)]).build().is_err());
        assert!(builder().sens_pairs(vec![]).build().is_err());
        let one_direction = || builder().sens_seed([1.0, 1.0], 1);
        assert!(one_direction().sens_pairs(vec![(0, 1)]).build().is_err());
        let problem = one_direction().sens_pairs(vec![(0, 0)]).build().unwrap();
        assert_eq!(problem.sens2_pairs(), vec![(0, 0)]);
    }
}

/// The statistics of a dense solve.
mod statistics {
    use super::*;

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;

    fn run<Eqn, Method>(
        method: &Method,
        problem: &OdeSolverProblem<Eqn>,
        t_eval: &&[f64],
    ) -> OdeSolverStatistics
    where
        Eqn: OdeEquationsImplicitHessian<T = f64, V: DefaultDenseMatrix>,
        Method: OdeMethodSens2<Eqn>,
    {
        let mut solver = method.solver_sens2(problem).unwrap();
        solver
            .solve_dense_second_order_sensitivities(t_eval)
            .unwrap();
        solver.get_statistics().clone()
    }

    #[test]
    fn ad_test() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            (ad_test_problem::<M>(AD_TEST_P, false, 1e-6), &AD_TEST_T_EVAL[..]), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          90        0     367       0     14      1      0      0     0    13     0     0     0     0
        tr_bdf2     147        0    1678       0     13      1      0      0     0    12     0     0     0     0
        esdirk34     73        0    1556       0      9      1      0      0     0     8     0     0     0     0
        tsit45       22        1       0       0      0      0      0      0     0     0     0     0     0     0
        "###);
    }

    #[test]
    fn robertson_dae() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            (robertson_model::<true, M>(1e-6, 1e-10), &ROBERTSON_T_EVAL[..4]), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         225        1    1561       2     37      1      3      0     1    32     0     0     0     0
        tr_bdf2     374        3    6155       0     38      1      1      0     3    33     0     0     0     0
        esdirk34    156        2    4871       3     33      1      6      1     2    23     0     0     0     0
        "###);
    }

    #[test]
    fn resets() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            (logistic::<LogisticReset, M>(), &LOGISTIC_T_EVAL[..]), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         172       14     694       0     47      1      0      0    14    32     0     0     0     0
        tr_bdf2     657        1    6492       0     45      1      0      0     1    43     0     0     0     0
        esdirk34    116        0    2394       0      9      1      0      0     0     8     0     0     0     0
        tsit45       26        0       0       0      0      0      0      0     0     0     0     0     0     0
        "###);
    }

    #[test]
    fn resets_dae() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            (logistic::<LogisticDaeReset, M>(), &LOGISTIC_T_EVAL[..]), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         177       15     887       0     52      1      0      0    15    36     0     0     0     0
        tr_bdf2     466        0    7686       0     34      1      1      0     0    32     0     0     0     0
        esdirk34    105        0    3010       0     11      1      2      0     0     8     0     0     0     0
        "###);
    }
}
