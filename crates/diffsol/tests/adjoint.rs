//! Tests of the continuous adjoint, with [OdeMethodAdjoint].
//!
//! The references are the derivatives of losses of the closed-form solutions of the models, or of
//! accurate solves for the models that have none. Each check of a gradient uses data losses (one
//! channel for each loss), the integrals of the outputs (one channel for each output), and both.

mod common;

use common::*;
use diffsol::{
    error::{DiffsolError, OdeSolverError},
    ode_equations::test_models::{
        ad_test_model::ad_test_problem, exponential_decay::*, exponential_decay_with_algebraic::*,
        hessian_models::*, robertson::robertson_adjoint, robertson_ode::robertson_ode,
    },
    ode_solver::{
        checkpointing::CheckpointingPath, problem::OdeSolverSolution, OdeSolverStatistics,
    },
    AdjointOdeSolverMethod, AugmentedOdeSolverMethod, BdfMethod, Checkpointing, DefaultDenseMatrix,
    DefaultSolver, ExplicitRkMethod, FaerLU, FaerMat, FaerSparseLU, FaerSparseMat, Matrix,
    NalgebraLU, NalgebraMat, OdeEquationsImplicit, OdeEquationsImplicitAdjoint, OdeMethod,
    OdeMethodAdjoint, OdeSolverConfig, OdeSolverMethod, OdeSolverProblem, OdeSolverState,
    OdeSolverStopReason, Op, SegmentEnd, Solution, Vector, VectorRef,
};
use diffsol_la::MatrixRef;

/// The error that is permitted for the decay models: the backward solve adds its error to that of
/// the forward solve. The largest error is that of tr_bdf2 (22).
const FACTOR: Limit = Limit::new(30.0, 20.0);
/// As [FACTOR], for the models with resets, with tolerances of 1e-8. The largest error is that of
/// tr_bdf2 (196).
const GROWTH_FACTOR: Limit = Limit::new(300.0, 60.0);
/// As [FACTOR], for [check_against_solves].
const SOLVES_FACTOR: Limit = Limit::new(60.0, 30.0);

// ---------------------------------------------------------------------------------------------
// Closed-form solutions of the exponential decay models, for `p = (k, y0)`
// ---------------------------------------------------------------------------------------------

/// As [decay_out], with the reset to 0.4 at t = 5.
fn decay_out_with_time_reset(p: &[f64], t: f64) -> Vec<f64> {
    if t < 5.0 {
        decay_out(p, t)
    } else {
        decay_out(&[p[0], 0.4], t - 5.0)
    }
}

fn decay_out_with_time_reset_integral(p: &[f64], t: f64) -> Vec<f64> {
    let before = decay_out_integral(p, t.min(5.0));
    let after = decay_out_integral(&[p[0], 0.4], (t - 5.0).max(0.0));
    before.iter().zip(after).map(|(a, b)| a + b).collect()
}

/// The output `k z` of the model with an algebraic state `z`, for `p = (k)`.
fn algebraic_out(p: &[f64], t: f64) -> Vec<f64> {
    vec![p[0] * decay::<1>(p, t)[0]]
}

fn algebraic_out_integral(p: &[f64], t: f64) -> Vec<f64> {
    vec![1.0 - decay::<1>(p, t)[0]]
}

const T_EVAL: [f64; 5] = [1.0, 3.5, 5.5, 7.0, 9.0];

// ---------------------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------------------

/// The gradients of the losses from a backward pass over `path`, one for each channel.
fn backward<'a, Eqn, Method>(
    method: &Method,
    problem: &'a OdeSolverProblem<Eqn>,
    path: CheckpointingPath<Eqn, Method::State>,
    replay: Option<Method::Solver<'a>>,
    t_eval: &[f64],
    loss: Loss,
) -> Vec<Eqn::V>
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodAdjoint<Eqn>,
{
    let nlosses = loss.nlosses(problem.eqn.nout());
    let dgdu = data_loss_gradients(problem, nlosses, t_eval.len(), 1.0);
    let dgdu: Vec<_> = dgdu.iter().collect();
    let adjoint = method
        .solver_adjoint(problem, path, replay, Some(nlosses))
        .unwrap();
    let (t_eval, dgdu) = if loss.has_data() {
        (t_eval, &dgdu[..])
    } else {
        (&[][..], &[][..])
    };
    let (state, _) = adjoint.solve_adjoint_backwards_pass(t_eval, dgdu).unwrap();
    assert_eq!(state.as_ref().t, problem.t0);
    channels(state.as_ref().sg, nlosses)
}

/// The gradients of the losses, for the output `out(p, t)` of one lane and its integral.
fn exact_gradients<Eqn: OdeEquationsImplicitAdjoint<T = f64>>(
    problem: &OdeSolverProblem<Eqn>,
    t_eval: &[f64],
    loss: Loss,
    t_final: f64,
    out: impl Fn(&[f64], f64) -> Vec<f64>,
    integral: impl Fn(&[f64], f64) -> Vec<f64>,
) -> Vec<Vec<f64>> {
    gradients_of(problem, loss.nlosses(problem.eqn.nout()), |lane, k, p| {
        let mut value = 0.0;
        if loss.has_data() {
            value += data_loss(lane, k, t_eval.len(), |j| out(p, t_eval[j]));
        }
        if loss.has_integral() {
            value += integral(p, t_final).get(k).unwrap_or(&0.0);
        }
        value
    })
}

/// The gradients of `loss` after a dense solve, which applies the resets, with all the steps in
/// memory, and with a solver that makes them again from the checkpoints.
fn check_loss<Eqn, Method>(
    method: &Method,
    problem: &mut OdeSolverProblem<Eqn>,
    loss: Loss,
    t_eval: &[f64],
    out: impl Fn(&[f64], f64) -> Vec<f64>,
    integral: impl Fn(&[f64], f64) -> Vec<f64>,
    factor: Limit,
) where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodAdjoint<Eqn>,
{
    problem.integrate_out = loss.has_integral();
    let t_final = *t_eval.last().unwrap();
    let expected = exact_gradients(problem, t_eval, loss, t_final, out, integral);
    for (replay, max_steps) in [(false, 100_000), (true, 5)] {
        let mut solver = method.solver(problem).unwrap();
        let (path, ..) = solver
            .solve_dense_with_checkpointing(t_eval, Some(max_steps))
            .unwrap();
        assert_eq!(path.iter().any(|segment| segment.needs_solver()), replay);
        let solver = replay.then_some(solver);
        let actual = backward(method, problem, path, solver, t_eval, loss);
        let what = format!("{loss:?}, replay {replay}");
        assert_gradients(problem, &what, &actual, &expected, factor);
    }
}

/// [check_loss] for data, for integrals, and for both.
fn check_gradients<Eqn, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<Eqn>,
    t_eval: &[f64],
    out: impl Fn(&[f64], f64) -> Vec<f64>,
    integral: impl Fn(&[f64], f64) -> Vec<f64>,
    factor: Limit,
) where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodAdjoint<Eqn>,
{
    for loss in Loss::ALL {
        check_loss(method, &mut problem, loss, t_eval, &out, &integral, factor);
    }
}

/// As [check_gradients], for one of the models with the solution [logistic_at].
fn check_logistic<D, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethodAdjoint<ModelEqn<D, NalgebraMat<f64>>>,
{
    let t_eval = logistic_t_eval::<D>();
    {
        let mut solver = method.solver(&problem).unwrap();
        let (path, _, reason) = solver.solve_dense_with_checkpointing(t_eval, None).unwrap();
        assert_eq!(path.len(), if D::HAS_RESET { 3 } else { 1 });
        let stops = matches!(reason, OdeSolverStopReason::RootFound(..));
        assert_eq!(stops, stops_at_root::<D>());
    }
    let (out, integral) = (logistic_at::<D>, logistic_integral::<D>);
    let loss = Loss::MoreThanOutputs;
    check_loss(
        method,
        &mut problem,
        loss,
        t_eval,
        out,
        integral,
        GROWTH_FACTOR,
    );
    check_gradients(method, problem, t_eval, out, integral, GROWTH_FACTOR);
}

/// The stop column is the first time at or after the stop. The data after it is not used, and
/// data before it has no change of the stop time.
fn check_stop_column<D, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethodAdjoint<ModelEqn<D, NalgebraMat<f64>>>,
{
    for loss in [Loss::Data, Loss::Both] {
        problem.integrate_out = loss.has_integral();
        let mut solver = method.solver(&problem).unwrap();
        let (path, ..) = solver
            .solve_dense_with_checkpointing(&STOP_T_EVAL, None)
            .unwrap();
        let end = path[0].end();
        assert!(matches!(end, SegmentEnd::Stop { root_idx: 0, .. }));
        let t_stop = path[0].end_t();
        let gradients =
            |t_eval: &[f64]| backward(method, &problem, path.clone(), None, t_eval, loss);

        let expected: Vec<_> = gradients(&STOP_T_EVAL).iter().map(to_vec).collect();
        for t_eval in [
            vec![0.2, 0.4, t_stop],
            vec![0.2, 0.4, t_stop * (1.0 - 8.0 * f64::EPSILON)],
            vec![0.2, 0.4, t_stop * (1.0 + 8.0 * f64::EPSILON)],
            vec![0.2, 0.4, 2.0, 3.0],
        ] {
            let what = format!("{loss:?}, {t_eval:?}");
            assert_gradients(&problem, &what, &gradients(&t_eval), &expected, 1e-3);
        }

        let t_eval = &STOP_T_EVAL[..2];
        let (out, integral) = (logistic_at::<D>, logistic_integral::<D>);
        let expected = exact_gradients(&problem, t_eval, loss, 2.0, out, integral);
        let what = format!("{loss:?}, data before the stop");
        assert_gradients(
            &problem,
            &what,
            &gradients(t_eval),
            &expected,
            GROWTH_FACTOR,
        );
    }
}

/// A stop just after the last time, whose data is that of the stop column.
fn check_stop_after_last_time<D, Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethodAdjoint<ModelEqn<D, NalgebraMat<f64>>>,
{
    let t_root = last_times_at_root(|| method.solver(&problem).unwrap())[0];
    let t_eval = [0.3, t_root - 1e-9];
    let mut solver = method.solver(&problem).unwrap();
    let (path, ..) = solver
        .solve_dense_with_checkpointing(&t_eval, None)
        .unwrap();
    assert!(path[0].end_t() > t_eval[1]);
    let (loss, out) = (Loss::Data, logistic_to_stop::<D>);
    let actual = backward(method, &problem, path, Some(solver), &t_eval, loss);
    let expected = exact_gradients(&problem, &t_eval, loss, t_eval[1], out, out);
    assert_gradients(&problem, "data", &actual, &expected, GROWTH_FACTOR);
}

/// Solve with `solve_soln_with_checkpointing`, and apply the reset at each root. Returns the path and
/// the last solver.
fn solve_stages<'a, Eqn, Method>(
    method: &Method,
    problem: &'a OdeSolverProblem<Eqn>,
    t_eval: &[f64],
) -> (CheckpointingPath<Eqn, Method::State>, Method::Solver<'a>)
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodAdjoint<Eqn>,
{
    let mut soln = Solution::new_dense(t_eval.to_vec()).unwrap();
    let mut path = Vec::new();
    let mut state = method.state(problem).unwrap();
    loop {
        let mut solver = method
            .solver_from_state(problem, state)
            .unwrap()
            .solve_soln_with_checkpointing(&mut soln, &mut path, None)
            .unwrap();
        if soln.is_complete() {
            return (path, solver);
        }
        let end = path.last().unwrap().end();
        assert!(matches!(end, SegmentEnd::Stop { root_idx: 0, .. }));
        solver.apply_reset().unwrap();
        state = solver.into_state();
    }
}

/// `solve_soln_with_checkpointing` stops at each root. A caller that applies the resets and
/// continues on the same path gets the gradients of the dense solve.
fn check_staged<D, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethodAdjoint<ModelEqn<D, NalgebraMat<f64>>>,
{
    let t_eval = &LOGISTIC_T_EVAL;
    for loss in Loss::ALL {
        problem.integrate_out = loss.has_integral();
        let (path, solver) = solve_stages(method, &problem, t_eval);
        assert_eq!(path.len(), 3);
        let is_reset = |i: usize| path[i].terminal_reset_root_idx() == Some(0);
        assert!(is_reset(0) && is_reset(1) && !is_reset(2));
        let actual = backward(method, &problem, path, Some(solver), t_eval, loss);
        let (out, integral) = (logistic_at::<D>, logistic_integral::<D>);
        let expected = exact_gradients(&problem, t_eval, loss, t_eval[3], out, integral);
        let what = format!("{loss:?}");
        assert_gradients(&problem, &what, &actual, &expected, GROWTH_FACTOR);
    }
}

/// The dense solve writes the output at the time of a reset after it applies the reset, so the
/// adjoint uses the data there on the same side.
fn check_data_at_reset<D, Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethodAdjoint<ModelEqn<D, NalgebraMat<f64>>>,
{
    // the solve takes the same steps for the same final time
    let t_final = 0.9;
    let mut solver = method.solver(&problem).unwrap();
    let (path, ..) = solver
        .solve_dense_with_checkpointing(&[t_final], None)
        .unwrap();
    let t_reset = path[0].end_t();

    let t_eval = [t_reset, t_final];
    let mut solver = method.solver(&problem).unwrap();
    let (path, ys, _) = solver
        .solve_dense_with_checkpointing(&t_eval, None)
        .unwrap();
    assert_eq!(path.len(), 2);
    assert_eq!(path[0].end_t(), t_reset);
    let out = logistic_with_time_at_reset::<D>(t_reset);
    let after = out(&LOGISTIC_P, t_reset);
    assert_solution(&problem, "output", &columns(&ys)[0], &after, GROWTH_FACTOR);

    let loss = Loss::Data;
    let actual = backward(method, &problem, path, Some(solver), &t_eval, loss);
    let expected = exact_gradients(&problem, &t_eval, loss, t_final, out, out);
    assert_gradients(&problem, "data", &actual, &expected, GROWTH_FACTOR);
}

/// A reset at the last time within the roundoff: the last time is fixed, so the gradient is that of
/// the solution after the reset. The last segment has no length.
fn check_reset_at_last_time<D, Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethodAdjoint<ModelEqn<D, NalgebraMat<f64>>>,
{
    let lasts = last_times_at_root(|| method.solver(&problem).unwrap());
    let loss = Loss::Data;
    for last in lasts {
        let t_eval = [0.3, last];
        let out = logistic_with_time_at_reset::<D>(last);
        let expected = exact_gradients(&problem, &t_eval, loss, last, out, out);
        let mut solver = method.solver(&problem).unwrap();
        let (path, ..) = solver
            .solve_dense_with_checkpointing(&t_eval, None)
            .unwrap();
        let actual = backward(method, &problem, path, Some(solver), &t_eval, loss);
        assert_gradients(&problem, "dense", &actual, &expected, GROWTH_FACTOR);

        let (path, mut solver) = solve_stages(method, &problem, &t_eval);
        assert_eq!(path.len(), 2);
        // the last step of a replay can end before the last time by the roundoff
        let checkpoints = vec![
            path[0].first_checkpoint().clone(),
            path[0].last_checkpoint().clone(),
        ];
        let replay = Checkpointing::new(Some(&mut solver), 0, checkpoints, None);
        assert!((replay.last_t() - last).abs() < 1e-14);
        let actual = backward(method, &problem, path, Some(solver), &t_eval, loss);
        assert_gradients(&problem, "staged", &actual, &expected, GROWTH_FACTOR);
    }
}

/// Data at a time exactly at a reset, for a small error of the time of the root to each side.
fn check_time_at_reset<Eqn, Method>(
    method: &Method,
    nresets: usize,
    problem: fn(f64) -> OdeSolverProblem<Eqn>,
    out: fn(&[f64], f64) -> Vec<f64>,
) where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodAdjoint<Eqn>,
{
    for (e, t_eval) in time_reset_cases(nresets) {
        let loss = Loss::Data;
        check_loss(
            method,
            &mut problem(e),
            loss,
            t_eval,
            out,
            out,
            GROWTH_FACTOR,
        );
    }
}

/// The gradient of a data loss from the start of `path`.
fn data_gradient<'a, Eqn, Method>(
    method: &Method,
    problem: &'a OdeSolverProblem<Eqn>,
    path: CheckpointingPath<Eqn, Method::State>,
    t_eval: &[f64],
) -> Result<Eqn::V, DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodAdjoint<Eqn>,
{
    let dgdu = data_loss_gradients(problem, 1, t_eval.len(), 1.0);
    let dgdu: Vec<_> = dgdu.iter().collect();
    let adjoint = method
        .solver_adjoint(problem, path, None::<Method::Solver<'a>>, Some(1))
        .unwrap();
    let result = adjoint.solve_adjoint_backwards_pass(t_eval, &dgdu);
    result.map(|(state, _)| channels(state.as_ref().sg, 1).remove(0))
}

/// A last data time just after the end of the forward solve: it is at the end.
fn check_data_after_end<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodAdjoint<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    let (path, ..) = solver.solve_with_checkpointing(1.0, None).unwrap();
    let gradient = |t| data_gradient(method, &problem, path.clone(), &[0.3, t]).unwrap();
    let expected = to_vec(&gradient(1.0));
    for t in [1.0 + 1e-12, 1.0 + 1e-9] {
        assert_eq!(to_vec(&gradient(t)), expected);
    }
}

/// A solve from a reset just after its first time: the data there is used.
fn check_solve_after_reset<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodAdjoint<Eqn>,
{
    let mut solver = method.solver(&problem).unwrap();
    solver.solve_dense(&[0.3, 1.0]).unwrap();
    let state = solver.into_state();
    let t_reset = state.as_ref().t;
    assert!(t_reset > 1.0);
    let gradient = |t: f64| {
        let t_eval = [t, 1.5];
        let mut solver = method.solver_from_state(&problem, state.clone()).unwrap();
        let (path, ..) = solver
            .solve_dense_with_checkpointing(&t_eval, None)
            .unwrap();
        to_vec(&data_gradient(method, &problem, path, &t_eval).unwrap())
    };
    for (a, b) in gradient(1.0).into_iter().zip(gradient(t_reset)) {
        assert_close("gradient", a, b, 1e-6);
    }
}

/// A staged solve that stops at a reset at its last time, and does not continue.
fn check_reset_not_applied<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodAdjoint<Eqn>,
{
    let t_eval = [0.3, 1.0];
    let mut soln = Solution::new_dense(t_eval.to_vec()).unwrap();
    let mut path = Vec::new();
    let solver = method.solver(&problem).unwrap();
    solver
        .solve_soln_with_checkpointing(&mut soln, &mut path, None)
        .unwrap();
    assert!(!soln.is_complete());
    let e = data_gradient(method, &problem, path, &t_eval).unwrap_err();
    assert!(e.to_string().contains("apply the reset"), "{e}");
}

/// The reset of the adjoint state changes `s`, and makes `ds` and `dsg` consistent with it.
fn check_state_after_reset_is_consistent<D, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethodAdjoint<ModelEqn<D, NalgebraMat<f64>>>,
{
    problem.integrate_out = true;
    let mut solver = method.solver(&problem).unwrap();
    let (mut path, ..) = solver.solve_dense_with_checkpointing(&[0.9], None).unwrap();
    let after = path.pop().unwrap().first_checkpoint().clone();
    let before = path[0].last_checkpoint().clone();
    let mut adjoint = method
        .solver_adjoint(&problem, path, Some(solver), None)
        .unwrap();
    let s = to_vec(adjoint.state().s);
    adjoint
        .apply_reset_with_adjoint(0, before.as_ref(), after.as_ref())
        .unwrap();
    assert_ne!(to_vec(adjoint.state().s), s);

    let after_reset = adjoint.state_clone();
    let (mut state, eqn) = adjoint.state_and_augmented_eqn_mut().unwrap();
    state
        .set_consistent_augmented::<NalgebraLU<f64>, _, _>(&problem, eqn)
        .unwrap();
    let (a, e) = (after_reset.as_ref(), adjoint.state());
    let nout = problem.eqn.nout();
    for (what, a, e) in [("s", a.s, e.s), ("ds", a.ds, e.ds)] {
        for (a, e) in channels(a, nout).iter().zip(channels(e, nout)) {
            assert_state(&problem, what, a, &to_vec(&e), 1e-2);
        }
    }
    for (k, (a, e)) in channels(a.dsg, nout)
        .iter()
        .zip(channels(e.dsg, nout))
        .enumerate()
    {
        assert_gradient(&problem, "dsg", k, a, &to_vec(&e), 1e-2);
    }
}

/// The gradients of the data losses, multiplied by the parameters, against differences of accurate
/// solves. The model must have no output function.
fn check_against_solves<Eqn, Ref, Method>(
    method: &Method,
    problem: OdeSolverProblem<Eqn>,
    mut reference: OdeSolverProblem<Ref>,
    t_eval: &[f64],
) where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Ref: OdeEquationsImplicit<T = f64, V: DefaultDenseMatrix, M: DefaultSolver>,
    Method: OdeMethodAdjoint<Eqn>,
    for<'b> &'b Ref::V: VectorRef<Ref::V>,
    for<'b> &'b Ref::M: MatrixRef<Ref::M>,
{
    let expected = relative_gradients_of_solve(&mut reference, t_eval);
    let mut solver = method.solver(&problem).unwrap();
    let (path, ..) = solver.solve_dense_with_checkpointing(t_eval, None).unwrap();
    let actual = backward(method, &problem, path, Some(solver), t_eval, Loss::Data);
    let actual = relative_gradients(&problem, actual);
    assert_gradients(&problem, "data", &actual, &expected, SOLVES_FACTOR);
}

/// A backward pass from an adjoint state that is not zero, as when each segment is its own pass,
/// adds the gradient of the state at the end.
fn check_nonzero_start<Eqn, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<Eqn>,
    t_eval: &[f64],
) where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix, M: DefaultSolver>,
    Method: OdeMethodAdjoint<Eqn>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    let expected = relative_gradients_of_solve(&mut problem, t_eval).swap_remove(0);
    let mut solver = method.solver(&problem).unwrap();
    let (path, ..) = solver.solve_dense_with_checkpointing(t_eval, None).unwrap();
    let mut eqn = problem
        .adjoint_equations(path, Some(solver), Some(1))
        .unwrap();
    let mut state = method.state_adjoint(&problem, &mut eqn).unwrap();
    // the data at the last time is in the start state in place of the loss
    let last = t_eval.len() - 1;
    let ctx = problem.context().clone();
    let s = (0..problem.eqn.nstates()).map(|i| weight(0, 0, i, last));
    let sg0 = 0.5;
    let state_mut = state.as_mut();
    state_mut.s.copy_from(&Eqn::V::from_vec(s.collect(), ctx));
    state_mut.sg.fill(sg0);
    state
        .as_mut()
        .set_consistent_augmented::<<Eqn::M as DefaultSolver>::LS, _, _>(&problem, &mut eqn)
        .unwrap();

    let dgdu = data_loss_gradients(&problem, 1, last, 1.0);
    let (state, _) = method
        .solver_adjoint_from_state(&problem, state, eqn)
        .unwrap()
        .solve_adjoint_backwards_pass(&t_eval[..last], &[&dgdu[0]])
        .unwrap();
    let mut gradient = state.as_ref().sg.clone();
    let sg0 = Eqn::V::from_element(gradient.len(), sg0, gradient.context().clone());
    gradient -= &sg0;
    let actual = relative_gradients(&problem, vec![gradient]);
    assert_gradients(&problem, "gradient", &actual, &[expected], SOLVES_FACTOR);
}

/// The tolerance of the adjoint state scales with the loss, so a pass takes the same steps for each
/// scale.
fn check_loss_scale<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>, t_eval: &[f64])
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodAdjoint<Eqn>,
{
    let gradient = |scale: f64| {
        let mut solver = method.solver(&problem).unwrap();
        let (path, ..) = solver.solve_dense_with_checkpointing(t_eval, None).unwrap();
        let dgdu = data_loss_gradients(&problem, 1, t_eval.len(), scale);
        let (state, _) = method
            .solver_adjoint(&problem, path, Some(solver), Some(1))
            .unwrap()
            .solve_adjoint_backwards_pass(t_eval, &[&dgdu[0]])
            .unwrap();
        let gradient = to_vec(state.as_ref().sg);
        gradient.into_iter().map(|g| g / scale).collect::<Vec<_>>()
    };
    let expected = gradient(1.0);
    for scale in [1e-6, 1e4, 1e8] {
        for (a, e) in gradient(scale).iter().zip(&expected) {
            // rounding can change a step
            assert!((a - e).abs() <= 1e-8 * e.abs(), "{scale:e}: {a} != {e}");
        }
    }
}

/// With 600 data points of spacing 0.015, the backward pass sets its step size near t = 9, where
/// `tstop - t` has a rounding error of about `9 eps`, and keeps it to t = 0. The rounding tolerance
/// of the stop time must accept the last step. [backward] checks the time at the end.
fn check_many_data_points<Eqn, Method>(
    method: &Method,
    problem: OdeSolverProblem<Eqn>,
    out: impl Fn(&[f64], f64) -> Vec<f64>,
) where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodAdjoint<Eqn>,
{
    let t_eval: Vec<_> = (1..=600).map(|i| 9.0 * i as f64 / 600.0).collect();
    let mut solver = method.solver(&problem).unwrap();
    let (path, ..) = solver
        .solve_dense_with_checkpointing(&t_eval, None)
        .unwrap();
    let loss = Loss::Data;
    let actual = backward(method, &problem, path, Some(solver), &t_eval, loss);
    let expected = exact_gradients(&problem, &t_eval, loss, 9.0, &out, &out);
    // BDF starts again at order 1 at each data point
    const RESTARTS_FACTOR: f64 = 80.0;
    assert_gradients(&problem, "data", &actual, &expected, RESTARTS_FACTOR);
}

/// `h0 = 0` has no direction, so the backward solve takes its direction from the forward solve.
fn check_zero_h0<D, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethodAdjoint<ModelEqn<D, NalgebraMat<f64>>>,
{
    problem.h0 = 0.0;
    {
        let mut solver = method.solver(&problem).unwrap();
        let (path, ..) = solver.solve_dense_with_checkpointing(&[0.5], None).unwrap();
        let adjoint = method
            .solver_adjoint(&problem, path, Some(solver), None)
            .unwrap();
        assert!(adjoint.state().h < 0.0);
    }
    check_logistic(method, problem);
}

// ---------------------------------------------------------------------------------------------
// Staged solves with a model index for each segment
// ---------------------------------------------------------------------------------------------

#[cfg(feature = "diffsl-llvm")]
mod staged {
    use super::{
        model_index::{restart, Eqn, Problem, P, STOP_ROOT},
        *,
    };
    use diffsol::OdeEquations;

    type LS = NalgebraLU<f64>;

    /// A staged solve with the model index of the last root: the loss, the checkpoints and the
    /// times of the data.
    fn forward<Method: OdeMethod<Eqn>>(
        method: &Method,
        problem: &mut Problem,
        p: &[f64],
        t_eval: &[f64],
        loss: Loss,
    ) -> (f64, CheckpointingPath<Eqn, Method::State>, Vec<f64>) {
        restart(problem, p);
        let mut soln = if loss.has_data() {
            Solution::new_dense(t_eval.to_vec()).unwrap()
        } else {
            Solution::new(*t_eval.last().unwrap())
        };
        let mut path = Vec::new();
        let mut state = method.state(problem).unwrap();
        loop {
            let solver = method
                .solver_from_state(problem, state)
                .unwrap()
                .solve_soln_with_checkpointing(&mut soln, &mut path, Some(20))
                .unwrap();
            let root = match soln.stop_reason {
                Some(OdeSolverStopReason::RootFound(_, root)) => Some(root),
                _ => None,
            };
            if root == Some(STOP_ROOT) {
                soln.truncate(problem, solver.state()).unwrap();
            }
            let Some(root) = root.filter(|&root| root != STOP_ROOT) else {
                state = solver.into_state();
                break;
            };
            state = solver.into_state();
            // the reset function is that of the model after the reset
            problem.eqn_mut().set_model_index(root);
            state
                .as_mut()
                .apply_reset_with_mass::<LS, _>(problem)
                .unwrap();
        }
        let value = if loss.has_data() {
            let ys = columns(&soln.ys);
            data_loss(0, 0, ys.len(), |j| to_vec(&ys[j]))
        } else {
            state.as_ref().g.get_index(0)
        };
        (value, path, soln.ts)
    }

    /// A backward pass for each segment, with the jump of each reset between them.
    fn backward<Method: OdeMethodAdjoint<Eqn>>(
        method: &Method,
        problem: &mut Problem,
        mut path: CheckpointingPath<Eqn, Method::State>,
        t_eval: &[f64],
        loss: Loss,
    ) -> Vec<f64> {
        let dgdu = data_loss_gradients(problem, 1, t_eval.len(), 1.0);
        let (t_eval, dgdu) = if loss.has_data() {
            (t_eval, vec![&dgdu[0]])
        } else {
            (&[][..], vec![])
        };
        let mut jump = None;
        loop {
            let segment = path.pop().unwrap();
            let root = path.last().and_then(|s| s.terminal_reset_root_idx());
            problem.eqn_mut().set_model_index(root.unwrap_or(0));
            let replay = method.solver(problem).unwrap();
            let mut eqn = problem
                .adjoint_equations(vec![segment], Some(replay), None)
                .unwrap();
            let state = match jump.take() {
                None => method.state_adjoint(problem, &mut eqn).unwrap(),
                Some((mut state, root, minus, plus)) => {
                    let mut s = Method::State::as_mut(&mut state);
                    let minus = Method::State::as_ref(&minus);
                    if problem.eqn.mass().is_some() {
                        s.apply_adjoint_reset_mass::<LS, _, _>(problem, &mut eqn, root, minus, plus)
                    } else {
                        s.apply_adjoint_reset(problem, &mut eqn, root, minus, plus)
                    }
                    .unwrap();
                    state
                }
            };
            let (mut state, later) = method
                .solver_adjoint_from_state(problem, state, eqn)
                .unwrap()
                .solve_adjoint_backwards_pass(t_eval, &dgdu)
                .unwrap();
            let Some(segment) = path.last() else {
                return to_vec(state.as_ref().sg);
            };
            let minus = segment.last_checkpoint().clone();
            let plus = later[0].first_checkpoint().as_ref();
            let plus = state
                .as_mut()
                .adjoint_reset_plus(problem, &minus.as_ref(), &plus)
                .unwrap();
            jump = Some((state, root.unwrap(), minus, plus));
        }
    }

    /// All the functions of the model `code` use the model index. The solve has two resets, and
    /// stops at `end`. The reference is differences of accurate tsit45 solves.
    pub fn check_model_index<Method: OdeMethodAdjoint<Eqn>>(
        method: &Method,
        code: &str,
        t_eval: &[f64],
        end: Option<usize>,
    ) {
        const LOSSES: [Loss; 2] = [Loss::Data, Loss::Integral];
        let expected: [Vec<f64>; 2] = shared(format!("{code} {t_eval:?}"), || {
            let tsit45 = ExplicitRkMethod::tsit45();
            let mut accurate = model_index::problem(model_index::explicit(code), &P, 1e-12);
            LOSSES.map(|loss| {
                accurate.integrate_out = loss.has_integral();
                let mut loss_at =
                    |p: &[f64]| vec![forward(&tsit45, &mut accurate, p, t_eval, loss).0];
                let directions = (0..P.len()).map(|k| unit(P.len(), k));
                directions
                    .flat_map(|dir| derivative_of_solve(&mut loss_at, &P, &dir))
                    .collect()
            })
        });
        let mut problem = model_index::problem(code, &P, 1e-8);
        for (loss, expected) in LOSSES.into_iter().zip(&expected) {
            problem.integrate_out = loss.has_integral();
            let (_, path, times) = forward(method, &mut problem, &P, t_eval, loss);
            let roots: Vec<_> = path.iter().map(|s| s.terminal_reset_root_idx()).collect();
            assert_eq!(roots, [Some(1), Some(2), None]);
            match path[2].end() {
                SegmentEnd::Stop { root_idx, .. } => assert_eq!(Some(root_idx), end),
                end_of_path => assert_eq!((end_of_path, end), (SegmentEnd::Time, None)),
            }
            let gradient = backward(method, &mut problem, path, &times, loss);
            let gradient = Vector::from_vec(gradient, *problem.context());
            let what = format!("{loss:?}");
            assert_gradient(&problem, &what, 0, &gradient, expected, GROWTH_FACTOR);
        }
    }

    /// Data exactly at a reset belongs to the segment after it, so the passes use it one time.
    pub fn check_data_at_reset<Method: OdeMethodAdjoint<Eqn>>(method: &Method) {
        let mut problem = model_index::problem(model_index::LOGISTIC_RESET, &LOGISTIC_P, 1e-8);
        let loss = Loss::Data;
        let (_, path, _) = forward(method, &mut problem, &LOGISTIC_P, &[0.3, 0.9], loss);
        let t_reset = path[0].end_t();
        let t_eval = [0.3, t_reset, 0.9];
        let (_, path, _) = forward(method, &mut problem, &LOGISTIC_P, &t_eval, loss);
        assert_eq!((path.len(), path[0].end_t()), (2, t_reset));
        let gradient = backward(method, &mut problem, path, &t_eval, loss);
        let gradient = Vector::from_vec(gradient, *problem.context());
        let out = logistic_with_time_at_reset::<LogisticReset>(t_reset);
        let expected = gradients_of(&problem, 1, |lane, k, p| {
            data_loss(lane, k, 3, |j| out(p, t_eval[j]))
        });
        assert_gradient(&problem, "data", 0, &gradient, &expected[0], GROWTH_FACTOR);
    }
}

// ---------------------------------------------------------------------------------------------
// The test matrix
// ---------------------------------------------------------------------------------------------

#[rustfmt::skip]
solver_tests! {
    mod nalgebra<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        solve: check_gradients(exponential_decay_problem_adjoint::<M>(1, true, true).0, &T_EVAL, decay_out, decay_out_integral, FACTOR);
        more_losses_than_outputs: check_loss(&mut exponential_decay_problem_adjoint::<M>(1, true, true).0, Loss::MoreThanOutputs, &T_EVAL, decay_out, decay_out_integral, FACTOR);
        solve_without_error_control: check_gradients(exponential_decay_problem_adjoint::<M>(1, false, true).0, &T_EVAL, decay_out, decay_out_integral, Limit::new(100.0, 40.0));
        solve_batched: check_gradients(exponential_decay_problem_adjoint::<M>(2, true, true).0, &T_EVAL, decay_out, decay_out_integral, FACTOR);
        nonlinear: check_logistic(logistic::<Logistic, M>());
        against_solves: check_against_solves(ad_test_problem::<M>(AD_TEST_P, false, 1e-8), ad_test_problem::<Dense>(AD_TEST_P, false, 1e-8), &[0.5, 2.0, 5.0]);

        resets: check_logistic(logistic::<LogisticReset, M>());
        resets_batched: check_logistic(logistic_batched::<LogisticReset, M>());
        resets_at_fixed_time_batched: check_gradients(exponential_decay_with_time_reset_problem_adjoint::<M>(2), &T_EVAL, decay_out_with_time_reset, decay_out_with_time_reset_integral, FACTOR);
        resets_staged: check_staged(logistic::<LogisticReset, M>());
        reset_at_last_time: check_reset_at_last_time(logistic::<LogisticReset, M>());
        data_at_reset: check_data_at_reset(logistic::<LogisticReset, M>());
        time_at_reset: check_time_at_reset(1, time_reset::<1, M>, time_reset_at::<1>);
        data_after_end: check_data_after_end(time_reset::<1, M>(1.0));
        solve_after_reset: check_solve_after_reset(time_reset::<1, M>(1e-9));
        reset_before_last_time_not_applied: check_reset_not_applied(time_reset::<1, M>(-1e-9));
        reset_after_last_time_not_applied: check_reset_not_applied(time_reset::<1, M>(1e-9));
        time_at_two_resets: check_time_at_reset(2, time_reset::<2, M>, time_reset_at::<2>);
        state_after_reset_is_consistent: check_state_after_reset_is_consistent(logistic::<LogisticReset, M>());
        stops_on_root: check_logistic(logistic::<LogisticRoot, M>());
        stop_column: check_stop_column(logistic::<LogisticRoot, M>());
        stop_after_last_time: check_stop_after_last_time(logistic::<LogisticRoot, M>());

        nonzero_start: check_nonzero_start(ad_test_problem::<M>(AD_TEST_P, false, 1e-8), &[0.5, 2.0, 5.0]);
        loss_scale: check_loss_scale(ad_test_problem::<M>(AD_TEST_P, false, 1e-6), &[0.5, 2.0, 5.0]);
        many_data_points: check_many_data_points(exponential_decay_problem_adjoint::<M>(1, true, false).0, decay_out);
        zero_h0: check_zero_h0(logistic::<Logistic, M>());

        #[cfg(feature = "diffsl-llvm")]
        solve_llvm: check_gradients(exponential_decay_problem_diffsl::<M, diffsol::LlvmModule>(1, true).0, &T_EVAL, decay_out, decay_out_integral, FACTOR);
        #[cfg(feature = "diffsl-llvm")]
        solve_llvm_batched: check_gradients(exponential_decay_problem_diffsl::<M, diffsol::LlvmModule>(2, true).0, &T_EVAL, decay_out, decay_out_integral, FACTOR);
        #[cfg(feature = "diffsl-llvm")]
        model_index: staged::check_model_index(model_index::ODE, model_index::TO_FIXED_TIME, None);
        #[cfg(feature = "diffsl-llvm")]
        model_index_stops_on_root: staged::check_model_index(model_index::ODE, model_index::TO_STOP, Some(model_index::STOP_ROOT));
        #[cfg(feature = "diffsl-llvm")]
        data_at_reset_staged: staged::check_data_at_reset();
    }

    // stiff problems and mass matrices
    mod nalgebra_implicit<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        dae: check_gradients(exponential_decay_with_algebraic_problem_adjoint::<M>(true).0, &T_EVAL, algebraic_out, algebraic_out_integral, FACTOR);
        dae_against_solves: check_against_solves(ad_test_problem::<M>(AD_TEST_P, true, 1e-8), ad_test_problem::<Dense>(AD_TEST_P, true, 1e-8), &[0.5, 2.0, 5.0]);
        robertson_dae: check_against_solves(robertson_adjoint::<M>().0, robertson_adjoint::<Dense>().0, &ROBERTSON_T_EVAL);
        robertson_ode_batched: check_against_solves(robertson_ode::<M>(2).0, robertson_ode::<Dense>(2).0, &ROBERTSON_T_EVAL);

        resets_mass: check_logistic(logistic::<LogisticResetMass, M>());
        resets_dae: check_logistic(logistic::<LogisticDaeReset, M>());
        resets_dae_batched: check_logistic(logistic_batched::<LogisticDaeReset, M>());
        resets_dae_staged: check_staged(logistic::<LogisticDaeReset, M>());
        reset_at_last_time_dae: check_reset_at_last_time(logistic::<LogisticDaeReset, M>());
        data_at_reset_dae: check_data_at_reset(logistic::<LogisticDaeReset, M>());
        state_after_reset_is_consistent_dae: check_state_after_reset_is_consistent(logistic::<LogisticDaeReset, M>());
        stops_on_root_mass: check_logistic(logistic::<NoReset<LogisticResetMass>, M>());
        stops_on_root_dae: check_logistic(logistic::<LogisticDaeRoot, M>());
        stop_column_dae: check_stop_column(logistic::<LogisticDaeRoot, M>());

        nonzero_start_robertson: check_nonzero_start(robertson_ode::<M>(1).0, &ROBERTSON_T_EVAL);
        loss_scale_robertson: check_loss_scale(robertson_ode::<M>(1).0, &ROBERTSON_T_EVAL);
        many_data_points_dae: check_many_data_points(exponential_decay_with_algebraic_problem_adjoint::<M>(false).0, algebraic_out);

        #[cfg(feature = "diffsl-llvm")]
        dae_llvm: check_gradients(exponential_decay_with_algebraic_problem_diffsl::<M, diffsol::LlvmModule>(true), &T_EVAL, algebraic_out, algebraic_out_integral, FACTOR);
        #[cfg(feature = "diffsl-llvm")]
        model_index_dae: staged::check_model_index(model_index::DAE, model_index::TO_FIXED_TIME, None);
        #[cfg(feature = "diffsl-llvm")]
        model_index_dae_stops_on_root: staged::check_model_index(model_index::DAE, model_index::TO_STOP, Some(model_index::STOP_ROOT));
    }

    mod faer<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        solve: check_gradients(exponential_decay_problem_adjoint::<M>(1, true, true).0, &T_EVAL, decay_out, decay_out_integral, FACTOR);
        more_losses_than_outputs: check_loss(&mut exponential_decay_problem_adjoint::<M>(1, true, true).0, Loss::MoreThanOutputs, &T_EVAL, decay_out, decay_out_integral, FACTOR);
        resets_batched: check_gradients(exponential_decay_with_time_reset_problem_adjoint::<M>(2), &T_EVAL, decay_out_with_time_reset, decay_out_with_time_reset_integral, FACTOR);
    }

    mod faer_implicit<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        robertson_dae: check_against_solves(robertson_adjoint::<M>().0, robertson_adjoint::<Dense>().0, &ROBERTSON_T_EVAL);
    }

    mod faer_sparse<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        solve: check_gradients(exponential_decay_problem_adjoint::<M>(1, true, true).0, &T_EVAL, decay_out, decay_out_integral, FACTOR);
        more_losses_than_outputs: check_loss(&mut exponential_decay_problem_adjoint::<M>(1, true, true).0, Loss::MoreThanOutputs, &T_EVAL, decay_out, decay_out_integral, FACTOR);
        resets_batched: check_gradients(exponential_decay_with_time_reset_problem_adjoint::<M>(2), &T_EVAL, decay_out_with_time_reset, decay_out_with_time_reset_integral, FACTOR);

        #[cfg(feature = "diffsl-llvm")]
        solve_llvm: check_gradients(exponential_decay_problem_diffsl::<M, diffsol::LlvmModule>(1, true).0, &T_EVAL, decay_out, decay_out_integral, FACTOR);
        #[cfg(feature = "diffsl-llvm")]
        solve_llvm_batched: check_gradients(exponential_decay_problem_diffsl::<M, diffsol::LlvmModule>(2, true).0, &T_EVAL, decay_out, decay_out_integral, FACTOR);
    }

    mod faer_sparse_implicit<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        dae: check_gradients(exponential_decay_with_algebraic_problem_adjoint::<M>(true).0, &T_EVAL, algebraic_out, algebraic_out_integral, FACTOR);
        robertson_dae: check_against_solves(robertson_adjoint::<M>().0, robertson_adjoint::<Dense>().0, &ROBERTSON_T_EVAL);
    }

    #[cfg(feature = "suitesparse")]
    mod klu<FaerSparseMat<f64>, diffsol::KLU<FaerSparseMat<f64>>> for [bdf, tr_bdf2, esdirk34] {
        robertson_dae: check_against_solves(robertson_adjoint::<M>().0, robertson_adjoint::<Dense>().0, &ROBERTSON_T_EVAL);
    }

    #[cfg(feature = "cuda")]
    mod cuda<diffsol::CudaMat<f64>, diffsol::CudaLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        #[cfg(feature = "diffsl-llvm")]
        solve_llvm_batched: check_gradients(exponential_decay_problem_diffsl::<M, diffsol::LlvmModule>(2, true).0, &T_EVAL, decay_out, decay_out_integral, FACTOR);
        solve_batched: check_gradients(exponential_decay_problem_adjoint::<M>(2, true, true).0, &T_EVAL, decay_out, decay_out_integral, FACTOR);
        resets_batched: check_gradients(exponential_decay_with_time_reset_problem_adjoint::<M>(2), &T_EVAL, decay_out_with_time_reset, decay_out_with_time_reset_integral, FACTOR);
        logistic_kernels: check_against_solves(diffsol::ode_equations::test_models::logistic_cuda::logistic_cuda_problem::<f64>(&[1.0, 0.5]).0, diffsol::ode_equations::test_models::logistic_cuda::logistic_cuda_problem::<f64>(&[1.0, 0.5]).0, &T_EVAL);
    }

    #[cfg(feature = "cuda")]
    mod cuda_implicit<diffsol::CudaMat<f64>, diffsol::CudaLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        dae: check_gradients(exponential_decay_with_algebraic_problem_adjoint::<M>(true).0, &T_EVAL, algebraic_out, algebraic_out_integral, FACTOR);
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
    fn integral_without_integrate_out() {
        let problem = logistic::<Logistic, M>();
        let mut solver = method().solver(&problem).unwrap();
        let (path, ..) = solver.solve_dense_with_checkpointing(&[1.0], None).unwrap();
        let adjoint = method()
            .solver_adjoint(&problem, path, Some(solver), None)
            .unwrap();
        assert_solver_error!(
            adjoint.solve_adjoint_backwards_pass(&[], &[]),
            OdeSolverError::Other(e) if e.contains("integrate_out")
        );
    }

    #[test]
    fn fewer_losses_than_integrated_outputs() {
        fn check<M: Matrix<T = f64, V: DefaultDenseMatrix> + DefaultSolver>()
        where
            for<'b> &'b M::V: VectorRef<M::V>,
            for<'b> &'b M: MatrixRef<M>,
        {
            let problem = exponential_decay_problem_adjoint::<M>(1, true, true).0;
            assert!(problem.integrate_out && problem.eqn.nout() > 1);
            let method = BdfMethod::<M::LS>::new();
            let mut solver = method.solver(&problem).unwrap();
            let (path, ..) = solver.solve_with_checkpointing(1.0, None).unwrap();
            assert_solver_error!(
                method.solver_adjoint(&problem, path, Some(solver), Some(1)),
                OdeSolverError::Other(e) if e.contains("adjoint channels")
            );
        }
        check::<NalgebraMat<f64>>();
        check::<FaerSparseMat<f64>>();
    }

    #[test]
    fn shapes_of_loss_gradients() {
        let problem = logistic::<Logistic, M>();
        let nout = problem.eqn.nout();
        let zeros = |nrows, ncols| <M as diffsol::Matrix>::zeros(nrows, ncols, Default::default());
        let good = zeros(nout, 2);
        for (t_eval, dgdu, message) in [
            ([1.0, 0.5], vec![&good], "increasing order"),
            ([0.5, 1.0], vec![&good, &good], "in dgdu_eval"),
            ([0.5, 1.0], vec![&zeros(nout + 1, 2)], "number of rows"),
            ([0.5, 1.0], vec![&zeros(nout, 1)], "number of columns"),
        ] {
            let mut solver = method().solver(&problem).unwrap();
            let (path, ..) = solver
                .solve_dense_with_checkpointing(&[0.5, 1.0], None)
                .unwrap();
            let adjoint = method()
                .solver_adjoint(&problem, path, Some(solver), Some(1))
                .unwrap();
            assert_solver_error!(
                adjoint.solve_adjoint_backwards_pass(&t_eval, &dgdu),
                OdeSolverError::Other(e) if e.contains(message)
            );
        }
    }

    #[test]
    fn time_dependent_mass() {
        let problem = exponential_decay_problem_adjoint_with_time_dependent_mass::<M>();
        let mut solver = method().solver(&problem).unwrap();
        let (path, ..) = solver.solve_dense_with_checkpointing(&[1.0], None).unwrap();
        let adjoint = method()
            .solver_adjoint(&problem, path, Some(solver), Some(1))
            .unwrap();
        let dgdu = data_loss_gradients(&problem, 1, 1, 1.0);
        let Err(e) = adjoint.solve_adjoint_backwards_pass(&[1.0], &[&dgdu[0]]) else {
            panic!("expected an error");
        };
        assert!(e.to_string().contains("depends on time"), "{e}");
    }

    #[test]
    fn explicit_method_with_mass() {
        let problem = logistic::<LogisticResetMass, M>();
        let mut solver = method().solver(&problem).unwrap();
        let (path, ..) = solver.solve_dense_with_checkpointing(&[0.5], None).unwrap();
        let mut eqn = problem.adjoint_equations(path, Some(solver), None).unwrap();
        assert_solver_error!(
            ExplicitRkMethod::tsit45().state_adjoint(&problem, &mut eqn),
            OdeSolverError::MassMatrixNotSupported
        );
    }

    /// Segments that a caller makes from the checkpoints do not have the root of the reset.
    #[test]
    fn segments_without_reset_root() {
        let mut problem = logistic::<LogisticReset, M>();
        problem.integrate_out = true;
        let mut solver = method().solver(&problem).unwrap();
        let (path, ..) = solver.solve_dense_with_checkpointing(&[0.9], None).unwrap();
        let mut segment = |i: usize| {
            let ends = [path[i].first_checkpoint(), path[i].last_checkpoint()];
            Checkpointing::new(Some(&mut solver), 0, ends.map(Clone::clone).to_vec(), None)
        };
        let path = vec![segment(0), segment(1)];
        let adjoint = method()
            .solver_adjoint(&problem, path, Some(solver), None)
            .unwrap();
        assert_solver_error!(
            adjoint.solve_adjoint_backwards_pass(&[], &[]),
            OdeSolverError::Other(e) if e.contains("Missing reset root metadata")
        );
    }
}

mod statistics {
    use super::*;

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;

    /// The statistics of the backward solve for the integrals of the outputs. The counts of the
    /// right-hand side include the forward solve.
    fn run<Eqn, Method>(
        method: &Method,
        problem: &OdeSolverProblem<Eqn>,
        soln: &OdeSolverSolution<Eqn::V>,
    ) -> OdeSolverStatistics
    where
        Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
        Method: OdeMethodAdjoint<Eqn>,
    {
        let t_final = soln.solution_points.last().unwrap().t;
        let mut solver = method.solver(problem).unwrap();
        let (path, ..) = solver.solve_with_checkpointing(t_final, None).unwrap();
        let mut adjoint = method
            .solver_adjoint(problem, path, Some(solver), None)
            .unwrap();
        step_to(&mut adjoint, problem.t0);
        adjoint.get_statistics().clone()
    }

    /// The statistics of the forward solve, because the backward pass for data and resets does not
    /// return its own. The counts of the right-hand side include the backward pass.
    fn run_data<Eqn, Method>(
        method: &Method,
        problem: &OdeSolverProblem<Eqn>,
        t_eval: &[f64],
    ) -> OdeSolverStatistics
    where
        Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
        Method: OdeMethodAdjoint<Eqn>,
    {
        let mut solver = method.solver(problem).unwrap();
        let (path, ..) = solver.solve_dense_with_checkpointing(t_eval, None).unwrap();
        let statistics = solver.get_statistics().clone();
        backward(method, problem, path, Some(solver), t_eval, Loss::Data);
        statistics
    }

    /// The algebraic adjoint is `y` times a differential one, so its stages have a lower order: if
    /// its error is in the error test, about one step in three fails.
    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn algebraic_adjoint_does_not_fail_error_tests() {
        let problem = diffsol::OdeBuilder::<M>::new()
            .rtol(1e-8)
            .atol([1e-8])
            .p([1.0, 0.5])
            .integrate_out(true)
            .build_from_diffsl::<diffsol::LlvmModule>(
                "
                in_i { k = 1.0, q = 0.5 }
                u_i { y = 1, z = 1.05 }
                dudt_i { dydt = 0, dzdt = 0 }
                M_i { dydt, 0 }
                F_i { k * y * (1 - 0.3 * z), z - y - 0.1 * q * y * y }
                out_i { y * z }
                ",
            )
            .unwrap();
        let mut solver = problem.esdirk34::<LS>().unwrap();
        let (path, ..) = solver.solve_with_checkpointing(3.0, None).unwrap();
        let mut adjoint = problem
            .esdirk34_solver_adjoint::<LS, _>(path, Some(solver), None)
            .unwrap();
        step_to(&mut adjoint, 0.0);
        let stats = adjoint.get_statistics();
        assert!(stats.number_of_steps > 50);
        assert!(stats.number_of_error_test_failures < 5, "{stats:?}");
    }

    #[test]
    fn decay_integral() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            exponential_decay_problem_adjoint::<M>(1, true, true), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          49        0      56       0     12      1      0      0     0    11   106     2     1    59
        tr_bdf2     135        0     312       0     10      1      0      0     0     9   438     4     2   319
        esdirk34     37        0     134       0      7      1      0      0     0     6   212     2     1   137
        tsit45       12        0       0       0      0      0      0      0     0     0   119     0     0    73
        "###);
    }

    #[test]
    fn decay_with_algebraic_integral() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            exponential_decay_with_algebraic_problem_adjoint::<M>(true), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          46        0      50       0     13      1      0      0     0    12   117    15     5    66
        tr_bdf2      40        0      97       0      9      1      0      0     0     8   215    15     5   113
        esdirk34     25        0      90       0      7      1      0      0     0     6   181    15     5   106
        "###);
    }

    #[test]
    fn decay_data() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            exponential_decay_problem_adjoint::<M>(1, true, false),
            |method: &_, problem: &_, _: &_| run_data(method, problem, &T_EVAL)), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          43        0      47       0     13      1      0      0     0    12   169     2     1   167
        tr_bdf2      46        0     110       0      8      1      0      0     0     7   207     2     1   130
        esdirk34     19        1      75       0      9      1      0      0     1     7   179     2     1   167
        tsit45        9        0       0       0      0      0      0      0     0     0   124     0     0    84
        "###);
    }

    #[test]
    fn decay_with_algebraic_data() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            exponential_decay_with_algebraic_problem_adjoint::<M>(false),
            |method: &_, problem: &_, _: &_| run_data(method, problem, &T_EVAL)), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          47        0      52       0     14      1      0      0     0    13   162    15     5   195
        tr_bdf2      49        0     117       0     10      1      0      0     0     9   208    15     5   163
        esdirk34     18        1      74       0     10      1      0      0     1     8   188    15     5   193
        "###);
    }

    #[test]
    fn robertson_dae_data() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            robertson_adjoint::<M>(),
            |method: &_, problem: &_, _: &_| run_data(method, problem, &ROBERTSON_T_EVAL)), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         118        1     211       6     37      1      6      0     1    29   923    33    11  1142
        tr_bdf2     105        0     538       4     24      1      4      0     0    19  1363    27     9  1471
        esdirk34     90        0     626       8     30      1      6      2     0    21  1579    33    11  1787
        "###);
    }

    /// Three resets
    #[test]
    fn resets_data() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            (logistic::<LogisticReset, M>(), ()),
            |method: &_, problem: &_, _: &_| run_data(method, problem, &LOGISTIC_T_EVAL)), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         119       17     188       0     47      3      0      0    17    27     0     0     0     0
        tr_bdf2     251        5     967       0     26      3      0      0     5    18     0     0     0     0
        esdirk34     59        1     479       0      8      3      0      0     1     4     0     0     0     0
        tsit45       19        4       0       0      0      0      0      0     0     0     0     0     0     0
        "###);
    }

    /// After each data jump of a DAE, the algebraic part of `ds` must be consistent. With an
    /// incorrect algebraic part, each rejected step starts again from the same state, and the pass
    /// takes more than twice the steps.
    fn check_step_limit<Method>(method: &Method, max_steps: usize)
    where
        Method: OdeMethodAdjoint<ModelEqn<LogisticDaeReset, M>>,
    {
        let mut problem = model_problem::<LogisticDaeReset, M>(&LOGISTIC_P, 1e-11, 1e-11);
        problem.ode_options.max_number_timesteps = 100_000;
        let t_eval: Vec<_> = (1..=42).map(|i| 0.05 * i as f64).collect();
        let mut solver = method.solver(&problem).unwrap();
        let (path, ..) = solver
            .solve_dense_with_checkpointing(&t_eval, None)
            .unwrap();
        let mut adjoint = method
            .solver_adjoint(&problem, path, Some(solver), Some(1))
            .unwrap();
        *adjoint.config_mut().as_base_mut().maximum_number_timesteps = max_steps;
        let dgdu = data_loss_gradients(&problem, 1, t_eval.len(), 1.0);
        adjoint
            .solve_adjoint_backwards_pass(&t_eval, &[&dgdu[0]])
            .unwrap();
    }

    #[test]
    fn step_limit_bdf() {
        check_step_limit(&method!(bdf, LS), 6000);
    }

    #[test]
    fn step_limit_esdirk34() {
        check_step_limit(&method!(esdirk34, LS), 1500);
    }
}
