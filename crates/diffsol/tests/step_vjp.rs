//! Tests of the discrete adjoint, with [OdeMethodVjp]: the derivatives of the steps of a solver, and
//! the gradients of losses of its dense solutions.
//!
//! The references are the forward sensitivities of the same solver, which differentiate the same
//! steps, so the limits are much smaller than those of the continuous adjoint. The sensitivities
//! are not in the error control, because this changes the steps. The other references are
//! differences of single steps, or of accurate solves.

mod common;

use common::*;
use diffsol::{
    error::OdeSolverError,
    ode_equations::test_models::{
        ad_test_model::AdTestEqn, hessian_models::*, robertson::robertson_adjoint,
        robertson_ode::robertson_ode,
    },
    ode_solver::OdeSolverStatistics,
    scale, Context, DefaultDenseMatrix, DefaultSolver, DenseVjpTape, FaerLU, FaerMat, FaerSparseLU,
    FaerSparseMat, Matrix, MatrixCommon, NalgebraLU, NalgebraMat, OdeEquations,
    OdeEquationsImplicit, OdeEquationsImplicitAdjoint, OdeEquationsImplicitSens, OdeMethodSens,
    OdeMethodVjp, OdeSolverMethod, OdeSolverProblem, OdeSolverState, OdeSolverStopReason,
    SensitivitiesOdeSolverMethod, Solution, StepVjp, Vector, VectorRef, VjpPass,
};
use diffsol_la::MatrixRef;

/// The error of the gradients of dense solves that is permitted. The largest error is that of BDF
/// (6).
const DENSE_FACTOR: f64 = 10.0;
/// As [DENSE_FACTOR], if the sensitivities change the steps: a solve for them that fails makes the
/// step smaller. The largest error is that of esdirk34 (660).
const OTHER_STEPS_FACTOR: f64 = 1000.0;
/// As [OTHER_STEPS_FACTOR], for staged solves. The largest error is that of tr_bdf2 (540).
const STAGED_FACTOR: f64 = 1000.0;
/// As [FACTOR], for a cotangent that is pulled back through all the steps to t = 5.
const TRAJECTORY_FACTOR: f64 = 20.0;

/// The solve stops at the root, t = 0.605, before the last time.
const STOP_T_EVAL: [f64; 3] = [0.2, 0.4, 2.0];
const ROBERTSON_T_EVAL: [f64; 4] = [0.4, 4.0, 40.0, 400.0];
const T_FINAL: f64 = 5.0;
/// The fraction of a step at which its interpolant is differentiated.
const THETA: f64 = 0.37;

/// `problem` with only the states in the error control.
fn uncontrolled<Eqn: OdeEquationsImplicitSens<T = f64>>(
    mut problem: OdeSolverProblem<Eqn>,
) -> OdeSolverProblem<Eqn> {
    (problem.sens_rtol, problem.sens_atol) = (None, None);
    problem
}

/// Zeros like `end`, with `y` and `dy` set.
fn cotangent<V: Vector<T = f64>, S: OdeSolverState<V>>(end: &S, y: &V, dy: &V) -> S {
    let nlanes = y.context().nbatch() / end.as_ref().y.context().nbatch();
    let mut cotangent = end.zeros_like_with_directions(nlanes).unwrap();
    cotangent.as_mut().y.copy_from(y);
    cotangent.as_mut().dy.copy_from(dy);
    cotangent
}

// ---------------------------------------------------------------------------------------------
// Checks of steps
// ---------------------------------------------------------------------------------------------

/// The directions `(y, dy, p)` in which the inputs of a step are perturbed: each entry on its own
/// for the ODE. For the DAE, `y2` and `dy2` follow the other entries, to keep the constraint
/// `y0 + y1 + y2 = p2`: a step from a state that is not consistent jumps.
fn input_directions<V: Vector<T = f64>>(dae: bool) -> Vec<[V; 3]> {
    let free = if dae { 2 } else { 3 };
    let entries = (0..free).chain(3..3 + free).chain(6..9);
    let direction = |k| {
        let mut x = unit(9, k);
        if dae {
            x[2] = x[8] - x[0] - x[1];
            x[5] = -x[3] - x[4];
        }
        [0, 3, 6].map(|i| V::from_vec(x[i..i + 3].to_vec(), Default::default()))
    };
    entries.map(direction).collect()
}

/// One step, from the state after `after` steps, to a stop time at the fraction `stop` of it if
/// given. The Jacobian of the step, from `(y, dy, p)` to `(y, h dy, y(t))` with `t` in the step, is
/// checked against central differences. (`dy` has rounding errors of `|y| / h` epsilons.)
fn check_step<M, Method>(method: &Method, dae: bool, after: usize, stop: Option<f64>)
where
    M: Matrix<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodVjp<AdTestEqn<M>>,
{
    // the error of the Newton solves is divided by the perturbation
    let problem_at = |p: &M::V| {
        let mut problem = ad_test::<M>(dae);
        problem.ode_options.nonlinear_solver_tolerance = 1e-8;
        problem.eqn_mut().set_params(p);
        problem
    };
    let p0 = M::V::from_vec(vec![1.5, 3.0, 1.0], Default::default());
    let problem = problem_at(&p0);
    let mut solver = method.solver_vjp(&problem).unwrap();
    solver.set_stop_time(T_FINAL).unwrap();
    for _ in 0..after {
        solver.step().unwrap();
    }
    let mut start = solver.state_clone();
    let (t0, y0, dy0) = {
        let start = start.as_ref();
        (start.t, start.y.clone(), start.dy.clone())
    };
    // a change of `y` or `dy` makes the history of the state again
    let perturbed = |start: &Method::State, [y, dy, p]: &[M::V; 3], e: f64| {
        let mut state = start.clone();
        let s = state.as_mut();
        s.y.copy_from(&(y0.clone() + y.clone() * scale(e)));
        s.dy.copy_from(&(dy0.clone() + dy.clone() * scale(e)));
        (problem_at(&(p0.clone() + p.clone() * scale(e))), state)
    };
    let directions = input_directions::<M::V>(dae);
    let zero = M::V::zeros(3, Default::default());
    let no_direction = [zero.clone(), zero.clone(), zero.clone()];

    // a step size that all the steps accept at the first try: that of a second try depends on the
    // error estimate
    // TODO: turn off the error control (https://github.com/martinjrobins/diffsol/issues/394)
    let eps = 1e-4;
    let mut h = f64::INFINITY;
    for (d, e) in directions
        .iter()
        .flat_map(|d| [(d, 0.0), (d, eps), (d, -eps)])
    {
        let (problem, state) = perturbed(&start, d, e);
        let mut solver = method.solver_vjp_from_state(&problem, state).unwrap();
        solver.set_stop_time(T_FINAL).unwrap();
        solver.step().unwrap();
        h = h.min(solver.state().t - t0);
    }
    *start.as_mut().h = 0.9 * h;
    let t_stop = stop.map_or(T_FINAL, |f| t0 + f * 0.9 * h);

    let (problem, state) = perturbed(&start, &no_direction, 0.0);
    let mut solver = method.solver_vjp_from_state(&problem, state).unwrap();
    solver.set_stop_time(t_stop).unwrap();
    solver.step().unwrap();
    let end = solver.state_clone();
    let t_end = end.as_ref().t;
    assert!(stop.is_none() || t_end < t0 + 0.9 * h);
    let (h, t_mid) = (t_end - t0, t0 + THETA * (t_end - t0));

    let outputs = |direction: &[M::V; 3], e: f64| {
        let (problem, state) = perturbed(&start, direction, e);
        let mut solver = method.solver_vjp_from_state(&problem, state).unwrap();
        solver.set_stop_time(t_stop).unwrap();
        solver.step().unwrap();
        assert_eq!(solver.state().t, t_end, "the size of the step changed");
        let (y, dy) = (to_vec(solver.state().y), to_vec(solver.state().dy));
        let y_mid = to_vec(&solver.interpolate(t_mid).unwrap());
        [y, dy.iter().map(|x| h * x).collect(), y_mid].concat()
    };
    let (mut actual, mut expected) = (Vec::new(), Vec::new());
    for direction in &directions {
        let (plus, minus) = (outputs(direction, eps), outputs(direction, -eps));
        let differences = plus.iter().zip(&minus);
        expected.extend(differences.map(|(a, b)| (a - b) / (2.0 * eps)));
    }
    let rows: Vec<_> = (0..9)
        .map(|k| {
            let unit = M::V::from_vec(unit(3, k % 3), Default::default());
            let mut cot = match k / 3 {
                0 => cotangent(&end, &unit, &zero),
                1 => cotangent(&end, &zero, &(unit * scale(h))),
                _ => {
                    let mut cot = end.zeros_like();
                    solver
                        .interpolate_vjp(&end, t_mid, &unit, &mut cot)
                        .unwrap();
                    cot
                }
            };
            let mut p_bar = zero.clone();
            solver.step_vjp(&end, &mut cot, &mut p_bar).unwrap();
            (cot, p_bar)
        })
        .collect();
    for [y, dy, p] in &directions {
        actual
            .extend(rows.iter().map(|(cot, p_bar)| {
                cot.as_ref().y.dot(y) + cot.as_ref().dy.dot(dy) + p_bar.dot(p)
            }));
    }
    let what = format!("dae {dae}, after {after} steps, stop {stop:?}");
    assert_values(&problem, &what, &actual, &expected, 1.0);
}

/// [check_step] for the first step, for steps after changes of the order and the step size, and for
/// one that a stop time makes shorter.
fn check_steps<M, Method>(
    method: &Method,
    problem: fn(bool) -> OdeSolverProblem<AdTestEqn<M>>,
    dae: bool,
) where
    M: Matrix<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodVjp<AdTestEqn<M>>,
{
    let problem = problem(dae);
    let mut solver = method.solver_vjp(&problem).unwrap();
    step_to(&mut solver, T_FINAL);
    // not the last step, which the stop time makes shorter
    let last = solver.get_statistics().number_of_steps - 2;
    for after in [0, 5, 40, 100] {
        check_step::<M, _>(method, dae, after.min(last), None);
    }
    check_step::<M, _>(method, dae, 40.min(last), Some(0.4));
}

/// The states after each step of `solver` to its stop time, and the sensitivities at the time
/// `THETA` of the way through each step.
#[allow(clippy::type_complexity)]
fn trajectory<'a, Eqn, S>(solver: &mut S) -> (Vec<S::State>, Vec<(f64, Eqn::V)>)
where
    Eqn: OdeEquationsImplicitSens<T = f64> + 'a,
    S: SensitivitiesOdeSolverMethod<'a, Eqn>,
{
    let (mut states, mut interpolated) = (Vec::new(), Vec::new());
    loop {
        let t0 = solver.state().t;
        let reason = solver.step().unwrap();
        states.push(solver.state_clone());
        let t = t0 + THETA * (solver.state().t - t0);
        interpolated.push((t, solver.interpolate_sens(t).unwrap()));
        if reason == OdeSolverStopReason::TstopReached {
            return (states, interpolated);
        }
    }
}

/// `<c, (s, ds)>` of the sensitivities at the end of `steps` is `<c0, (s0, ds0)> + p_bar`, with
/// `c0` the cotangent `c` pulled back to `start`. With `interpolated`, `(t, s(t))` in the last
/// step, it is the same for `<c, s(t)>`.
fn assert_pull_back<Eqn, Method>(
    method: &Method,
    problem: &OdeSolverProblem<Eqn>,
    start: &Method::State,
    steps: &[Method::State],
    interpolated: Option<&(f64, Eqn::V)>,
) where
    Eqn: OdeEquationsImplicitAdjoint<T = f64> + OdeEquationsImplicitSens,
    Method: OdeMethodVjp<Eqn>,
{
    let mut solver = method.solver_vjp(problem).unwrap();
    let ctx = problem.context();
    let (n, nparams) = (problem.eqn.nstates(), problem.eqn.nparams());
    let c_y = Eqn::V::rand(n, 1.3, ctx.clone());
    let c_dy = Eqn::V::rand(n, 2.1, ctx.clone());
    let products = |s: &Eqn::V, c: &Eqn::V| -> Vec<f64> {
        channels(s, nparams).iter().map(|s| s.dot(c)).collect()
    };
    let end = steps.last().unwrap();
    let (mut cot, expected) = match interpolated {
        Some((t, s)) => {
            let mut cot = end.zeros_like();
            solver.interpolate_vjp(end, *t, &c_y, &mut cot).unwrap();
            (cot, products(s, &c_y))
        }
        None => {
            let y = products(end.as_ref().s, &c_y);
            let dy = products(end.as_ref().ds, &c_dy);
            let expected = y.iter().zip(dy).map(|(a, b)| a + b).collect();
            (cotangent(end, &c_y, &c_dy), expected)
        }
    };
    let mut p_bar = Eqn::V::zeros(nparams, ctx.clone());
    for step in steps.iter().rev() {
        solver.step_vjp(step, &mut cot, &mut p_bar).unwrap();
    }
    let y = products(start.as_ref().s, cot.as_ref().y);
    let dy = products(start.as_ref().ds, cot.as_ref().dy);
    let actual: Vec<_> = (y.iter().zip(dy).zip(to_vec(&p_bar)))
        .map(|((a, b), p)| a + b + p)
        .collect();
    let what = format!(
        "{} steps, interpolated {}",
        steps.len(),
        interpolated.is_some()
    );
    assert_values(problem, &what, &actual, &expected, TRAJECTORY_FACTOR);
}

/// Cotangents pulled back from many steps of a solve, and from the interpolants of these steps,
/// against the forward sensitivities.
fn check_pull_back<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64> + OdeEquationsImplicitSens,
    Method: OdeMethodVjp<Eqn> + OdeMethodSens<Eqn>,
{
    let mut solver = method.solver_sens(&problem).unwrap();
    let start = solver.state_clone();
    solver.set_stop_time(T_FINAL).unwrap();
    let (steps, interpolated) = trajectory(&mut solver);
    let n = steps.len();
    for end in (1..n).step_by(n.div_ceil(10)).chain([n]) {
        for interpolated in [None, Some(&interpolated[end - 1])] {
            assert_pull_back(method, &problem, &start, &steps[..end], interpolated);
        }
    }
}

/// A stop time that is set between steps rescales the history of the solver, after the state of the
/// step before it was saved. BDF divides the distance to a stop time in the next two steps into two
/// equal steps.
fn check_stop_time_between_steps<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64> + OdeEquationsImplicitSens,
    Method: OdeMethodVjp<Eqn> + OdeMethodSens<Eqn>,
{
    for (steps_before, steps_to_stop) in [(0, 0.3), (10, 0.3), (10, 1.5)] {
        let mut solver = method.solver_sens(&problem).unwrap();
        let start = solver.state_clone();
        let mut steps = Vec::new();
        for _ in 0..steps_before {
            solver.step().unwrap();
            steps.push(solver.state_clone());
        }
        let (t, h) = (solver.state().t, solver.state().h);
        solver.set_stop_time(t + steps_to_stop * h).unwrap();
        assert!(solver.state().h != h || steps_to_stop > 1.0);
        steps.extend(trajectory(&mut solver).0);
        assert_pull_back(method, &problem, &start, &steps, None);
    }
}

/// A cotangent with a lane for each of three directions, against each direction on its own.
fn check_directions<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64> + OdeEquationsImplicitSens,
    Method: OdeMethodVjp<Eqn> + OdeMethodSens<Eqn>,
{
    let mut solver = method.solver_sens(&problem).unwrap();
    solver.set_stop_time(T_FINAL).unwrap();
    let (steps, _) = trajectory(&mut solver);
    let mut solver = method.solver_vjp(&problem).unwrap();
    let mut pull_back = |c_y: &Eqn::V, c_dy: &Eqn::V| {
        let mut cot = cotangent(steps.last().unwrap(), c_y, c_dy);
        let mut p_bar = Eqn::V::zeros(problem.eqn.nparams(), c_y.context().clone());
        for step in steps.iter().rev() {
            solver.step_vjp(step, &mut cot, &mut p_bar).unwrap();
        }
        [cot.as_ref().y.clone(), cot.as_ref().dy.clone(), p_bar]
    };
    let ctx = problem.context().clone_with_nbatch(3).unwrap();
    let n = problem.eqn.nstates();
    let c_y = Eqn::V::rand(n, 2.3, ctx.clone());
    let c_dy = Eqn::V::rand(n, 2.9, ctx);
    let all = pull_back(&c_y, &c_dy).map(|v| channels(&v, 3));
    let (c_y, c_dy) = (channels(&c_y, 3), channels(&c_dy, 3));
    for k in 0..3 {
        let one = pull_back(&c_y[k], &c_dy[k]);
        for ((what, all), one) in ["y", "dy", "p"].iter().zip(&all).zip(&one) {
            // a solve for all the lanes stops when the last one converges
            let what = format!("{what}, direction {k}");
            let (all, one) = (to_vec(&all[k]), to_vec(one));
            assert_values(&problem, &what, &all, &one, TRAJECTORY_FACTOR);
        }
    }
}

/// The derivatives do not change the next steps, or the statistics other than the number of updates
/// of the Newton matrix.
fn check_solver_not_affected<Eqn, Method>(method: &Method, mut problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64>,
    Method: OdeMethodVjp<Eqn>,
{
    let ctx = problem.context().clone();
    let (n, nparams) = (problem.eqn.nstates(), problem.eqn.nparams());
    let c_y = Eqn::V::rand(n, 1.3, ctx.clone());
    let c_dy = Eqn::V::rand(n, 2.1, ctx.clone());
    let mut p_bar = Eqn::V::zeros(nparams, ctx);
    {
        let mut plain = method.solver_vjp(&problem).unwrap();
        let mut solver = method.solver_vjp(&problem).unwrap();
        for _ in 0..20 {
            plain.step().unwrap();
            solver.step().unwrap();
            let end = solver.state_clone();
            let mut cot = cotangent(&end, &c_y, &c_dy);
            solver.step_vjp(&end, &mut cot, &mut p_bar).unwrap();
        }
        let (y, plain) = (solver.state().y, to_vec(plain.state().y));
        assert_state(&problem, "y", y, &plain, TRAJECTORY_FACTOR);
    }

    // so that some solves fail, and update the matrix
    problem.ode_options.derivative_solve_max_iter = 1;
    let mut solver = method.solver_vjp(&problem).unwrap();
    solver.set_stop_time(T_FINAL).unwrap();
    let mut steps = Vec::new();
    while solver.step().unwrap() != OdeSolverStopReason::TstopReached {
        steps.push(solver.state_clone());
    }
    let expected = solver.get_statistics().clone();
    let mut cot = cotangent(steps.last().unwrap(), &c_y, &c_dy);
    for step in steps.iter().rev() {
        let _ = solver.step_vjp(step, &mut cot, &mut p_bar);
    }
    let mut actual = solver.get_statistics().clone();
    let implicit = expected.number_of_linear_solver_setups > 0;
    let more = actual.number_of_linear_solver_setups > expected.number_of_linear_solver_setups;
    assert_eq!(more, implicit);
    macro_rules! ignore {
        ($($field:ident),+) => { $(actual.$field = expected.$field;)+ };
    }
    ignore!(
        number_of_linear_solver_setups,
        number_of_linear_solver_setups_from_checkpoint,
        number_of_linear_solver_setups_from_first_convergence_fail,
        number_of_linear_solver_setups_from_second_convergence_fail,
        number_of_linear_solver_setups_from_step_success
    );
    assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
}

/// The derivative of the consistent initial `y` and `dy`, against the initial sensitivities.
fn check_initial_state<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64> + OdeEquationsImplicitSens,
    Method: OdeMethodVjp<Eqn> + OdeMethodSens<Eqn>,
{
    let start = method.state_sens(&problem).unwrap();
    let ctx = problem.context().clone();
    let (n, nparams) = (problem.eqn.nstates(), problem.eqn.nparams());
    let c_y = Eqn::V::rand(n, 1.3, ctx.clone());
    let c_dy = Eqn::V::rand(n, 2.1, ctx.clone());
    let s = channels(start.as_ref().s, nparams).into_iter();
    let expected: Vec<_> = (s.zip(channels(start.as_ref().ds, nparams)))
        .map(|(s, ds)| s.dot(&c_y) + ds.dot(&c_dy))
        .collect();

    let mut solver = method.solver_vjp(&problem).unwrap();
    let start = solver.state_clone();
    let mut p_bar = Eqn::V::zeros(nparams, ctx);
    let mut cot = cotangent(&start, &c_y, &c_dy);
    solver
        .initial_state_vjp(&start, &mut cot, &mut p_bar)
        .unwrap();
    assert_values(&problem, "p", &to_vec(&p_bar), &expected, FACTOR);

    // a state after a step is not the initial state
    solver.step().unwrap();
    let end = solver.state_clone();
    let result = solver.initial_state_vjp(&end, &mut end.zeros_like(), &mut p_bar);
    assert!(result.is_err());
}

// ---------------------------------------------------------------------------------------------
// Checks of dense solves
// ---------------------------------------------------------------------------------------------

const NLOSSES: usize = 2;

/// The gradients of [NLOSSES] data losses of a dense solve against its forward sensitivities. The
/// dense solution and the state at the end are those of `solve_dense`. `near_root`: a time of
/// `t_eval` is near a root.
fn check_dense<Eqn, Method>(
    method: &Method,
    problem: &OdeSolverProblem<Eqn>,
    t_eval: &[f64],
    near_root: bool,
) -> DenseVjpTape<Eqn::V, Method::State>
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix> + OdeEquationsImplicitSens,
    Method: OdeMethodVjp<Eqn> + OdeMethodSens<Eqn>,
{
    let what = format!("t_eval {t_eval:?}");
    let mut solver = method.solver_vjp(problem).unwrap();
    let (ys, tape) = solver.solve_dense_vjp_fwd(t_eval).unwrap();
    let mut dense = method.solver(problem).unwrap();
    let (dense_ys, reason) = dense.solve_dense(t_eval).unwrap();
    assert_eq!(tape.t_eval().len(), ys.ncols(), "{what}");
    assert_eq!(ys.ncols(), dense_ys.ncols(), "{what}");
    for (a, b) in columns(&ys).iter().zip(columns(&dense_ys)) {
        assert_solution(problem, &what, a, &to_vec(&b), 1e-4);
    }
    let (state, dense_state) = (solver.state(), dense.state());
    assert_eq!(state.t, dense_state.t, "{what}");
    assert_state(problem, &what, state.y, &to_vec(dense_state.y), 1e-4);
    assert_state(problem, &what, state.dy, &to_vec(dense_state.dy), 1e-4);
    match reason {
        OdeSolverStopReason::RootFound(t, i) => {
            assert_eq!(tape.stop(), Some((t, i)), "{what}");
            assert_eq!(*tape.t_eval().last().unwrap(), t, "{what}");
        }
        _ => assert_eq!((tape.stop(), tape.t_eval()), (None, t_eval), "{what}"),
    }

    let mut sens_solver = method.solver_sens(problem).unwrap();
    let (_, sens, _) = sens_solver.solve_dense_sensitivities(t_eval).unwrap();
    let sens: Vec<Vec<_>> = (sens.iter())
        .map(|s| columns(s).iter().map(to_vec).collect())
        .collect();
    let nout = problem.eqn.nout();
    let expected = (0..problem.context().nbatch()).flat_map(|lane| {
        let sens = &sens;
        (0..NLOSSES).map(move |loss| -> Vec<f64> {
            let entry = |s: &Vec<Vec<f64>>| {
                let out = |j: usize| s[j][lane * nout..(lane + 1) * nout].to_vec();
                data_loss(lane, loss, s.len(), out)
            };
            sens.iter().map(entry).collect()
        })
    });

    let gradients = data_loss_gradients(problem, NLOSSES, ys.ncols(), 1.0);
    let dgdu = in_lanes(problem, &gradients);
    let gradient = to_vec(&solver.solve_dense_vjp_bkwd(&tape, &dgdu).unwrap());
    let same_steps = sens_solver.get_statistics().number_of_steps == tape.nsteps();
    let factor = if same_steps {
        DENSE_FACTOR
    } else {
        OTHER_STEPS_FACTOR
    };
    let gradient = gradient.chunks(problem.eqn.nparams());
    // with other steps the root is at another time, which can be on the other side of a column
    let compare = same_steps || !near_root;
    for (lane, (actual, expected)) in (gradient.zip(expected).enumerate()).filter(|_| compare) {
        let what = format!("{what}, same steps {same_steps}, lane {lane}");
        assert_values(problem, &what, actual, &expected, factor);
    }

    // `solve_dense_vjp` is the two passes, with the loss given by functions
    let split = |m: usize| (m / NLOSSES, m % NLOSSES);
    let (loss, gradient) = method
        .solver_vjp(problem)
        .unwrap()
        .solve_dense_vjp(
            t_eval,
            NLOSSES,
            |j, _, u, loss| {
                loss.for_each_batch_host([u], |loss, [u], m| {
                    let (lane, k) = split(m);
                    for (i, u) in u.iter().enumerate() {
                        loss[0] += weight(lane, k, i, j) * u;
                    }
                })
            },
            |j, _, _, d| {
                d.for_each_batch_host([], |d, [], m| {
                    let (lane, k) = split(m);
                    for (i, d) in d.iter_mut().enumerate() {
                        *d = weight(lane, k, i, j);
                    }
                })
            },
        )
        .unwrap();
    let expected = solver.solve_dense_vjp_bkwd(&tape, &dgdu).unwrap();
    let (gradient, expected) = (to_vec(&gradient), to_vec(&expected));
    let what = "gradient of functions";
    assert_values(problem, what, &gradient, &expected, DENSE_FACTOR);
    let ys: Vec<_> = columns(&ys).iter().map(to_vec).collect();
    let expected: Vec<_> = (0..loss.context().nbatch())
        .map(split)
        .map(|(lane, k)| {
            let out = |j: usize| ys[j][lane * nout..(lane + 1) * nout].to_vec();
            data_loss(lane, k, ys.len(), out)
        })
        .collect();
    assert_values(problem, "loss", &to_vec(&loss), &expected, 1e-4);
    tape
}

/// The number of segments between resets that a backward pass has.
fn nsegments<Eqn, S>(problem: &OdeSolverProblem<Eqn>, tape: &DenseVjpTape<Eqn::V, S>) -> usize
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    S: OdeSolverState<Eqn::V>,
{
    let dgdu = &data_loss_gradients(problem, 1, tape.t_eval().len(), 1.0)[0];
    let pass = VjpPass::new(problem, tape, dgdu).unwrap();
    pass.next_segment().unwrap() + 1
}

/// [check_dense] for a solve with no root.
fn check_solve<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>, t_eval: &[f64])
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix> + OdeEquationsImplicitSens,
    Method: OdeMethodVjp<Eqn> + OdeMethodSens<Eqn>,
{
    let problem = uncontrolled(problem);
    let tape = check_dense(method, &problem, t_eval, false);
    assert_eq!(nsegments(&problem, &tape), 1);
}

/// [check_dense] for a solve with three resets.
fn check_resets<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix> + OdeEquationsImplicitSens,
    Method: OdeMethodVjp<Eqn> + OdeMethodSens<Eqn>,
{
    let problem = uncontrolled(problem);
    let tape = check_dense(method, &problem, &LOGISTIC_T_EVAL, false);
    assert_eq!(nsegments(&problem, &tape), 4);
}

/// [check_dense] for a solve that stops at a root, with the stop at each column.
fn check_stops_on_root<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix> + OdeEquationsImplicitSens,
    Method: OdeMethodVjp<Eqn> + OdeMethodSens<Eqn>,
{
    let problem = uncontrolled(problem);
    for (t_eval, ncols) in [
        (&STOP_T_EVAL[..], 3),
        (&[0.2, 1.0, 1.5, 2.0], 2),
        (&[1.0, 2.0], 1),
        (&[0.0, 2.0], 2),
    ] {
        let tape = check_dense(method, &problem, t_eval, false);
        assert!(tape.stop().is_some());
        assert_eq!(tape.t_eval().len(), ncols);
    }
}

/// [check_dense] with times at a root, between a root and the end of its step, and with a root at
/// the last time. `reset` and `stop` are forms of the model `D` that reset and stop at the root.
fn check_times_near_roots<D, Stop, Method>(
    method: &Method,
    reset: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
    stop: OdeSolverProblem<ModelEqn<Stop, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Stop: HessModel,
    Method: OdeMethodVjp<ModelEqn<D, NalgebraMat<f64>>>
        + OdeMethodSens<ModelEqn<D, NalgebraMat<f64>>>
        + OdeMethodVjp<ModelEqn<Stop, NalgebraMat<f64>>>
        + OdeMethodSens<ModelEqn<Stop, NalgebraMat<f64>>>,
{
    let (reset, stop) = (uncontrolled(reset), uncontrolled(stop));
    let new_solver = || OdeMethodVjp::<ModelEqn<D, _>>::solver_vjp(method, &reset).unwrap();
    let mut solver = new_solver();
    solver.set_stop_time(2.1).unwrap();
    let (tau, _) = step_to_root(&mut solver);
    let step_end = solver.state().t;
    assert!(step_end > tau);
    let between = 0.5 * (tau + step_end);
    check_dense(method, &reset, &[0.3, tau, between, 2.1], true);
    for t_eval in [[0.2, tau, between, 2.1], [0.2, between, step_end, 2.1]] {
        let tape = check_dense(method, &stop, &t_eval, true);
        assert_eq!(tape.t_eval().len(), 2);
    }
    for last in [tau * (1.0 - 1e-9), tau, tau * (1.0 + 1e-9)] {
        check_dense(method, &reset, &[0.3, last], true);
        check_dense(method, &stop, &[0.3, last], true);
    }

    // a root at the last time within the roundoff: there is no reset, and a stop is at the root
    let lasts = last_times_at_root(new_solver);
    assert!(!lasts.is_empty());
    for last in lasts {
        let tape = check_dense(method, &reset, &[0.3, last], true);
        assert_eq!(nsegments(&reset, &tape), 1);
        assert_gradients_of(method, &reset, &tape, |p, j| {
            logistic_before_reset::<D>(p, [0.3, last][j])
        });
        let tape = check_dense(method, &stop, &[0.3, last], true);
        assert_eq!(tape.stop().unwrap().0, last);
        assert_gradients_of(method, &stop, &tape, |p, j| match j {
            0 => logistic_at::<Stop>(p, 0.3),
            _ => logistic_stop::<Stop>(p).1,
        });
    }
}

/// The gradients of the data losses against those of the exact output `out(p, j)` of column `j`.
fn assert_gradients_of<Eqn, Method>(
    method: &Method,
    problem: &OdeSolverProblem<Eqn>,
    tape: &DenseVjpTape<Eqn::V, Method::State>,
    out: impl Fn(&[f64], usize) -> Vec<f64>,
) where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodVjp<Eqn>,
{
    let ncols = tape.t_eval().len();
    let dgdu = data_loss_gradients(problem, NLOSSES, ncols, 1.0);
    let mut solver = method.solver_vjp(problem).unwrap();
    let actual = solver
        .solve_dense_vjp_bkwd(tape, &in_lanes(problem, &dgdu))
        .unwrap();
    let expected = gradients_of(problem, NLOSSES, |lane, k, p| {
        data_loss(lane, k, ncols, |j| out(p, j))
    });
    let actual = channels(&actual, NLOSSES);
    for (k, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert_gradient(problem, "exact", k, actual, expected, STAGED_FACTOR);
    }
}

/// Stages of a solve, and a backward pass with a new solver for each segment, against one solver
/// for all of them. The stages apply the resets.
fn check_staged<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>, t_eval: &[f64])
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodVjp<Eqn>,
{
    let mut full = method.solver_vjp(&problem).unwrap();
    let (ys, full_tape) = full.solve_dense_vjp_fwd(t_eval).unwrap();
    let gradients = data_loss_gradients(&problem, NLOSSES, ys.ncols(), 1.0);
    let dgdu = in_lanes(&problem, &gradients);
    let expected = to_vec(&full.solve_dense_vjp_bkwd(&full_tape, &dgdu).unwrap());
    let pull_back = |tape: &DenseVjpTape<Eqn::V, Method::State>| {
        let mut pass = VjpPass::new(&problem, tape, &dgdu).unwrap();
        while let Some(segment) = pass.next_segment() {
            assert_eq!(tape.reset_root_idx(segment).is_some(), segment > 0);
            let end = tape.segment_end(segment).clone();
            let mut solver = method.solver_vjp_from_state(&problem, end).unwrap();
            solver.solve_dense_vjp_bkwd_segment(&mut pass).unwrap();
        }
        to_vec(&pass.into_gradient().unwrap())
    };
    let what = "a solver for each segment";
    assert_values(
        &problem,
        what,
        &pull_back(&full_tape),
        &expected,
        DENSE_FACTOR,
    );

    for new_solver in [true, false] {
        let mut soln = Solution::new_dense(t_eval.to_vec()).unwrap();
        let mut solver = method.solver_vjp(&problem).unwrap();
        let mut tape = DenseVjpTape::new(&solver);
        while !soln.is_complete() {
            solver = solver.solve_soln_vjp(&mut soln, &mut tape).unwrap();
            if tape.stop().is_none() {
                break;
            }
            if problem.eqn.reset().is_none() {
                soln.truncate(&problem, solver.state()).unwrap();
                break;
            }
            if new_solver {
                let state = solver.into_state();
                solver = method.solver_vjp_from_state(&problem, state).unwrap();
            }
        }
        assert_eq!(soln.ts, tape.t_eval());
        assert_eq!(tape.t_eval().len(), full_tape.t_eval().len());
        assert_eq!(tape.stop().is_some(), full_tape.stop().is_some());
        assert_eq!(nsegments(&problem, &tape), nsegments(&problem, &full_tape));
        let what = format!("new solver {new_solver}");
        for (a, b) in columns(&soln.ys).iter().zip(columns(&ys)) {
            assert_solution(&problem, &what, a, &to_vec(&b), STAGED_FACTOR);
        }
        assert_values(&problem, &what, &pull_back(&tape), &expected, STAGED_FACTOR);
    }
}

/// The gradients of the data losses, multiplied by the parameters, against differences of accurate
/// solves. A new solver does the backward pass. The model must have no output function.
fn check_against_solves<Eqn, Ref, Method>(
    method: &Method,
    problem: OdeSolverProblem<Eqn>,
    mut reference: OdeSolverProblem<Ref>,
    t_eval: &[f64],
) where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Ref: OdeEquationsImplicit<T = f64, V: DefaultDenseMatrix, M: DefaultSolver>,
    Method: OdeMethodVjp<Eqn>,
    for<'b> &'b Ref::V: VectorRef<Ref::V>,
    for<'b> &'b Ref::M: MatrixRef<Ref::M>,
{
    let expected = relative_gradients_of_solve(&mut reference, t_eval);
    let mut solver = method.solver_vjp(&problem).unwrap();
    let (ys, tape) = solver.solve_dense_vjp_fwd(t_eval).unwrap();
    let gradients = data_loss_gradients(&problem, expected.len(), ys.ncols(), 1.0);
    let dgdu = in_lanes(&problem, &gradients);
    let mut solver = method.solver_vjp(&problem).unwrap();
    let actual = solver.solve_dense_vjp_bkwd(&tape, &dgdu).unwrap();
    let actual = relative_gradients(&problem, channels(&actual, expected.len()));
    for (k, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert_gradient(&problem, "data", k, actual, expected, DENSE_FACTOR);
    }
}

/// The solves are relative to the size of the loss, so the gradient is in proportion to it.
fn check_loss_scale<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>, t_eval: &[f64])
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodVjp<Eqn>,
{
    let gradient = |scale: f64| -> Vec<f64> {
        // each backward pass starts with the same Newton matrix
        let mut solver = method.solver_vjp(&problem).unwrap();
        let (_, tape) = solver.solve_dense_vjp_fwd(t_eval).unwrap();
        let dgdu = &data_loss_gradients(&problem, 1, t_eval.len(), scale)[0];
        let gradient = solver.solve_dense_vjp_bkwd(&tape, dgdu).unwrap();
        to_vec(&gradient).iter().map(|x| x / scale).collect()
    };
    let expected = gradient(1.0);
    for scale in [1e-6, 1e8] {
        let what = format!("scale {scale:e}");
        assert_values(&problem, &what, &gradient(scale), &expected, 1e-3);
    }
}

/// All the functions of the model `code` use the model index of the segment. The reference is
/// differences of accurate ESDIRK34 solves.
#[cfg(feature = "diffsl-llvm")]
fn check_model_index<Method: OdeMethodVjp<model_index::Eqn>>(method: &Method, code: &str) {
    use model_index::{data_loss_of_solve, restart, P, T_EVAL};

    let t_eval = &T_EVAL[..6];
    let expected: Vec<f64> = shared(format!("{code} {t_eval:?}"), || {
        let mut accurate = model_index::problem(code, &P, 1e-10);
        let mut loss = |p: &[f64]| vec![data_loss_of_solve(&mut accurate, p, t_eval)];
        (0..P.len())
            .flat_map(|k| derivative(&mut loss, &P, &unit(P.len(), k), 1e-5))
            .collect()
    });

    let mut problem = model_index::problem(code, &P, 1e-8);
    restart(&mut problem, &P);
    let mut soln = Solution::new_dense(t_eval.to_vec()).unwrap();
    let mut solver = method.solver_vjp(&problem).unwrap();
    let mut tape = DenseVjpTape::new(&solver);
    loop {
        solver = solver.solve_soln_vjp(&mut soln, &mut tape).unwrap();
        if soln.is_complete() {
            break;
        }
        let (_, root) = tape.stop().unwrap();
        let state = solver.into_state();
        problem.eqn_mut().set_model_index(root);
        solver = method.solver_vjp_from_state(&problem, state).unwrap();
    }
    drop(solver);
    let dgdu = &data_loss_gradients(&problem, 1, t_eval.len(), 1.0)[0];
    let mut pass = VjpPass::new(&problem, &tape, dgdu).unwrap();
    assert_eq!(pass.next_segment(), Some(2));
    while let Some(segment) = pass.next_segment() {
        let root = tape.reset_root_idx(segment).unwrap_or(0);
        assert_eq!(root, segment);
        problem.eqn_mut().set_model_index(root);
        let end = tape.segment_end(segment).clone();
        let mut solver = method.solver_vjp_from_state(&problem, end).unwrap();
        solver.solve_dense_vjp_bkwd_segment(&mut pass).unwrap();
    }
    let gradient = pass.into_gradient().unwrap();
    assert_gradient(&problem, "data", 0, &gradient, &expected, STAGED_FACTOR);
}

/// `z = p1 x² + p2 t`: the initial `dz` depends on the second derivatives of the constraint and on
/// the time.
#[cfg(feature = "diffsl-llvm")]
const NONLINEAR_CONSTRAINT: &str = "
    in_i { p0 = 0.5, p1 = 2, p2 = 0.3 }
    u_i { x = p0, z = p1 * p0 * p0 }
    dudt_i { dxdt = 0, dzdt = 0 }
    M_i { dxdt, 0 }
    F_i { z - p0 * x, p1 * x * x + p2 * t - z }
    out_i { x, z }
";

/// The mass matrix is not symmetric, so its transpose is different.
#[cfg(feature = "diffsl-llvm")]
const NON_SYMMETRIC_MASS: &str = "
    in_i { p0 = 0.5, p1 = 2 }
    u_i { x = p0, y = 1 }
    dudt_i { dxdt = 0, dydt = 0 }
    M_i { 2 * dxdt + dydt, 3 * dydt }
    F_i { -p0 * x, p1 * x - y }
    out_i { x, y }
";

// ---------------------------------------------------------------------------------------------
// The test matrix
// ---------------------------------------------------------------------------------------------

#[rustfmt::skip]
solver_tests! {
    mod nalgebra<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        steps: check_steps(ad_test::<M>, false);
        pull_back: check_pull_back(ad_test::<M>(false));
        stop_time_between_steps: check_stop_time_between_steps(ad_test::<M>(false));
        several_directions: check_directions(ad_test::<M>(false));
        solver_not_affected: check_solver_not_affected(ad_test::<M>(false));
        initial_state: check_initial_state(ad_test::<M>(false));

        solve: check_solve(logistic::<Logistic, M>(), &LOGISTIC_T_EVAL);
        solve_batched: check_solve(logistic_batched::<Logistic, M>(), &LOGISTIC_T_EVAL);
        solve_from_first_time: check_solve(ad_test::<M>(false), &[0.0, 1.0, 5.0]);
        against_solves: check_against_solves(ad_test::<M>(false), ad_test::<Dense>(false), &[1.0, 2.0, 5.0]);
        loss_scale: check_loss_scale(ad_test::<M>(false), &[1.0, 2.0, 5.0]);

        resets: check_resets(logistic::<LogisticReset, M>());
        resets_batched: check_resets(logistic_batched::<LogisticReset, M>());
        resets_staged: check_staged(logistic::<LogisticReset, M>(), &LOGISTIC_T_EVAL);
        stops_on_root: check_stops_on_root(logistic::<LogisticRoot, M>());
        stops_on_root_batched: check_stops_on_root(logistic_batched::<LogisticRoot, M>());
        stops_on_root_staged: check_staged(logistic::<LogisticRoot, M>(), &STOP_T_EVAL);
        times_near_roots: check_times_near_roots(logistic::<LogisticReset, M>(), logistic::<LogisticRoot, M>());

        #[cfg(feature = "diffsl-llvm")]
        model_index_ode: check_model_index(model_index::ODE);
    }

    // stiff problems and mass matrices
    mod nalgebra_implicit<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        steps_dae: check_steps(ad_test::<M>, true);
        pull_back_dae: check_pull_back(ad_test::<M>(true));
        several_directions_dae: check_directions(ad_test::<M>(true));
        solver_not_affected_dae: check_solver_not_affected(ad_test::<M>(true));
        initial_state_dae: check_initial_state(ad_test::<M>(true));
        initial_state_logistic_dae: check_initial_state(logistic::<LogisticDaeReset, M>());
        initial_state_mass: check_initial_state(logistic::<LogisticResetMass, M>());
        #[cfg(feature = "diffsl-llvm")]
        initial_state_nonlinear_constraint: check_initial_state(model_index::problem(NONLINEAR_CONSTRAINT, &[0.5, 2.0, 0.3], 1e-8));
        #[cfg(feature = "diffsl-llvm")]
        initial_state_non_symmetric_mass: check_initial_state(model_index::problem(NON_SYMMETRIC_MASS, &[0.5, 2.0], 1e-8));

        solve_dae: check_solve(ad_test::<M>(true), &[1.0, 2.0, 5.0]);
        dae_against_solves: check_against_solves(ad_test::<M>(true), ad_test::<Dense>(true), &[1.0, 2.0, 5.0]);
        robertson_dae: check_against_solves(robertson_adjoint::<M>().0, robertson_adjoint::<Dense>().0, &ROBERTSON_T_EVAL);
        robertson_ode_batched: check_against_solves(robertson_ode::<M>(2).0, robertson_ode::<Dense>(2).0, &ROBERTSON_T_EVAL);
        robertson_to_steady_state: check_solve(model_problem::<Robertson<true>, M>(&[0.04, 1e4, 3e7], 1e-6, 1e-10), &[0.4, 4e2, 4e5, 4e8]);
        loss_scale_robertson: check_loss_scale(robertson_ode::<M>(1).0, &ROBERTSON_T_EVAL);

        resets_mass: check_resets(logistic::<LogisticResetMass, M>());
        resets_mass_staged: check_staged(logistic::<LogisticResetMass, M>(), &LOGISTIC_T_EVAL);
        resets_dae: check_resets(logistic::<LogisticDaeReset, M>());
        resets_dae_batched: check_resets(logistic_batched::<LogisticDaeReset, M>());
        resets_dae_staged: check_staged(logistic::<LogisticDaeReset, M>(), &LOGISTIC_T_EVAL);
        stops_on_root_mass: check_stops_on_root(logistic::<NoReset<LogisticResetMass>, M>());
        stops_on_root_dae: check_stops_on_root(logistic::<LogisticDaeRoot, M>());
        stops_on_root_dae_batched: check_stops_on_root(logistic_batched::<LogisticDaeRoot, M>());
        stops_on_root_dae_staged: check_staged(logistic::<LogisticDaeRoot, M>(), &STOP_T_EVAL);
        times_near_roots_dae: check_times_near_roots(logistic::<LogisticDaeReset, M>(), logistic::<LogisticDaeRoot, M>());

        #[cfg(feature = "diffsl-llvm")]
        model_index_dae: check_model_index(model_index::DAE);
        #[cfg(feature = "diffsl-llvm")]
        model_index_dae_tensor: check_model_index(model_index::DAE_TENSOR);
    }

    mod faer<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        pull_back: check_pull_back(ad_test::<M>(false));
        resets_batched: check_resets(logistic_batched::<LogisticReset, M>());
    }

    mod faer_implicit<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        resets_dae: check_resets(logistic::<LogisticDaeReset, M>());
    }

    // the logistic models have no sparsity pattern
    mod faer_sparse<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        steps: check_steps(ad_test::<M>, false);
        pull_back: check_pull_back(ad_test::<M>(false));
        solve: check_solve(ad_test::<M>(false), &[1.0, 2.0, 5.0]);
    }

    mod faer_sparse_implicit<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        steps_dae: check_steps(ad_test::<M>, true);
        pull_back_dae: check_pull_back(ad_test::<M>(true));
        solver_not_affected_dae: check_solver_not_affected(ad_test::<M>(true));
        initial_state_dae: check_initial_state(ad_test::<M>(true));
        solve_dae: check_solve(ad_test::<M>(true), &[1.0, 2.0, 5.0]);
        robertson_dae: check_against_solves(robertson_adjoint::<M>().0, robertson_adjoint::<Dense>().0, &ROBERTSON_T_EVAL);
    }

    #[cfg(feature = "suitesparse")]
    mod klu<FaerSparseMat<f64>, diffsol::KLU<FaerSparseMat<f64>>> for [bdf, tr_bdf2, esdirk34] {
        solve_dae: check_solve(ad_test::<M>(true), &[1.0, 2.0, 5.0]);
    }

    #[cfg(feature = "cuda")]
    mod cuda<diffsol::CudaMat<f64>, diffsol::CudaLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        solve: check_solve(logistic::<Logistic, M>(), &LOGISTIC_T_EVAL);
        resets_batched: check_resets(logistic_batched::<LogisticReset, M>());
    }

    #[cfg(feature = "cuda")]
    mod cuda_implicit<diffsol::CudaMat<f64>, diffsol::CudaLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        resets_dae: check_resets(logistic::<LogisticDaeReset, M>());
    }
}

mod errors {
    use super::*;
    use diffsol::{error::DiffsolError, BdfMethod, ExplicitRkMethod};

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;
    type V = <M as MatrixCommon>::V;

    fn method() -> BdfMethod<LS> {
        BdfMethod::new()
    }

    #[test]
    fn no_step() {
        let problem = ad_test::<M>(false);
        let mut solver = method().solver_vjp(&problem).unwrap();
        let start = solver.state_clone();
        let y_bar = V::from_element(3, 1.0, Default::default());
        assert_solver_error!(
            solver.interpolate_vjp(&start, 0.0, &y_bar, &mut start.zeros_like()),
            OdeSolverError::NoStepToDifferentiate
        );
        fn step_vjp<'a, S: StepVjp<'a, AdTestEqn<M>>>(solver: &mut S) -> Result<(), DiffsolError> {
            let end = solver.state_clone();
            let mut p_bar = V::zeros(3, Default::default());
            solver.step_vjp(&end, &mut end.zeros_like(), &mut p_bar)
        }
        assert!(step_vjp(&mut solver).is_err());
        // a state that is changed or moved back after the step
        solver.step().unwrap();
        step_vjp(&mut solver).unwrap();
        solver.state_mut();
        assert!(step_vjp(&mut solver).is_err());
        solver.step().unwrap();
        // the next step is at most twice the last one, so this is in the last one
        let t = solver.state().t - 0.25 * solver.state().h;
        solver.state_mut_back(t).unwrap();
        assert!(step_vjp(&mut solver).is_err());
    }

    #[test]
    fn sizes_of_cotangents() {
        let problem = ad_test::<M>(false);
        let mut solver = method().solver_vjp(&problem).unwrap();
        solver.step().unwrap();
        let end = solver.state_clone();
        let t = end.as_ref().t;
        let zeros = |n: usize, nlanes: usize| {
            let ctx = problem.context().clone_with_nbatch(nlanes).unwrap();
            V::zeros(n, ctx)
        };
        let mut three = end.zeros_like_with_directions(3).unwrap();
        assert_solver_error!(
            solver.step_vjp(&end, &mut three, &mut zeros(3, 1)),
            OdeSolverError::StepDifferentiationBatchMismatch { .. }
        );
        assert_solver_error!(
            solver.interpolate_vjp(&end, t, &zeros(3, 1), &mut three),
            OdeSolverError::StepDifferentiationBatchMismatch { .. }
        );
        solver.step_vjp(&end, &mut three, &mut zeros(3, 3)).unwrap();
        let mut one = end.zeros_like();
        assert_solver_error!(
            solver.step_vjp(&end, &mut one, &mut zeros(2, 1)),
            OdeSolverError::StepDifferentiationSizeMismatch { .. }
        );
        assert_solver_error!(
            solver.interpolate_vjp(&end, t, &zeros(2, 1), &mut one),
            OdeSolverError::StepDifferentiationSizeMismatch { .. }
        );
    }

    /// `interpolate_vjp` accepts the times that `interpolate` accepts, with the same errors.
    #[test]
    fn time_of_interpolation() {
        let problem = ad_test::<M>(false);
        let mut solver = method().solver_vjp(&problem).unwrap();
        solver.step().unwrap();
        let end = solver.state_clone();
        let t1 = end.as_ref().t;
        let y_bar = V::from_element(3, 1.0, Default::default());
        for t in [-0.1, 0.0, 0.5, 1.0, 1.1].map(|theta| theta * t1) {
            let forward = solver.interpolate(t).map(|_| ()).map_err(|e| e.to_string());
            let vjp = solver
                .interpolate_vjp(&end, t, &y_bar, &mut end.zeros_like())
                .map_err(|e| e.to_string());
            assert_eq!(vjp, forward, "t = {t} in the step to {t1}");
        }
    }

    #[test]
    fn dense_inputs() {
        let mut problem = ad_test::<M>(false);
        let solve = |problem: &OdeSolverProblem<_>, t_eval: &[f64], ndirections: usize| {
            let mut solver = method().solver_vjp(problem).unwrap();
            let result =
                solver.solve_dense_vjp(t_eval, ndirections, |_, _, _, _| {}, |_, _, _, _| {});
            result.map(|_| ())
        };
        solve(&problem, &[0.5, 1.0], 1).unwrap();
        assert!(solve(&problem, &[1.0, 0.5], 1).is_err());
        assert_solver_error!(
            solve(&problem, &[1.0], 0),
            OdeSolverError::Other(e) if e.contains("ndirections")
        );
        let mut solver = method().solver_vjp(&problem).unwrap();
        let (_, tape) = solver.solve_dense_vjp_fwd(&[0.5, 1.0]).unwrap();
        for (nrows, ncols) in [(4, 2), (3, 1)] {
            let dgdu = M::zeros(nrows, ncols, Default::default());
            assert_solver_error!(
                solver.solve_dense_vjp_bkwd(&tape, &dgdu),
                OdeSolverError::Other(e) if e.contains("dgdu_eval should have")
            );
        }
        drop(solver);
        problem.integrate_out = true;
        assert_solver_error!(
            solve(&problem, &[1.0], 1),
            OdeSolverError::Other(e) if e.contains("integrating the output")
        );
    }

    #[test]
    fn staged_misuse() {
        let method = ExplicitRkMethod::tsit45();
        let t_eval = &LOGISTIC_T_EVAL;
        let new_soln = |t_eval: &[f64]| Solution::new_dense(t_eval.to_vec()).unwrap();
        let reset = logistic::<LogisticReset, M>();
        let mut solver = method.solver_vjp(&reset).unwrap();
        let (_, tape) = solver.solve_dense_vjp_fwd(t_eval).unwrap();
        let dgdu = &data_loss_gradients(&reset, 1, t_eval.len(), 1.0)[0];
        let mut pass = VjpPass::new(&reset, &tape, dgdu).unwrap();
        solver.solve_dense_vjp_bkwd_segment(&mut pass).unwrap();
        assert_solver_error!(
            pass.into_gradient(),
            OdeSolverError::Other(e) if e.contains("not pulled back")
        );
        let mut pass = VjpPass::new(&reset, &tape, dgdu).unwrap();
        while pass.next_segment().is_some() {
            solver.solve_dense_vjp_bkwd_segment(&mut pass).unwrap();
        }
        assert_solver_error!(
            solver.solve_dense_vjp_bkwd_segment(&mut pass),
            OdeSolverError::Other(e) if e.contains("no segment")
        );

        // no stage after a reset, and a stage from another state
        let mut soln = new_soln(t_eval);
        let solver = method.solver_vjp(&reset).unwrap();
        let mut tape = DenseVjpTape::new(&solver);
        let mut solver = solver.solve_soln_vjp(&mut soln, &mut tape).unwrap();
        let dgdu = &data_loss_gradients(&reset, 1, tape.t_eval().len(), 1.0)[0];
        assert_solver_error!(
            VjpPass::new(&reset, &tape, dgdu),
            OdeSolverError::Other(e) if e.contains("did not continue")
        );
        let other = method.solver_vjp(&reset).unwrap();
        assert_solver_error!(
            other.solve_soln_vjp(&mut new_soln(t_eval), &mut tape),
            OdeSolverError::Other(e) if e.contains("end of the tape")
        );
        // a reset applied by the caller
        solver.apply_reset().unwrap();
        assert_solver_error!(
            solver.solve_soln_vjp(&mut soln, &mut tape),
            OdeSolverError::Other(e) if e.contains("do not apply it")
        );

        // a stage after a stop, and a solution with no times
        let stop = logistic::<LogisticRoot, M>();
        let mut soln = new_soln(&STOP_T_EVAL);
        let solver = method.solver_vjp(&stop).unwrap();
        let mut tape = DenseVjpTape::new(&solver);
        let solver = solver.solve_soln_vjp(&mut soln, &mut tape).unwrap();
        assert_solver_error!(
            solver.solve_soln_vjp(&mut soln, &mut tape),
            OdeSolverError::Other(e) if e.contains("cannot continue")
        );
        let solver = method.solver_vjp(&stop).unwrap();
        assert_solver_error!(
            solver.solve_soln_vjp(&mut Solution::new(1.0), &mut tape),
            OdeSolverError::Other(e) if e.contains("new_dense")
        );
    }
}

/// The statistics of a dense solve and its backward pass. (The models do not count the calls of the
/// right-hand side.)
mod statistics {
    use super::*;

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;

    fn run<D, Method>(
        method: &Method,
        problem: &OdeSolverProblem<ModelEqn<D, M>>,
        _: &(),
    ) -> OdeSolverStatistics
    where
        D: HessModel,
        Method: OdeMethodVjp<ModelEqn<D, M>>,
    {
        let mut solver = method.solver_vjp(problem).unwrap();
        let (_, tape) = solver.solve_dense_vjp_fwd(&LOGISTIC_T_EVAL).unwrap();
        let dgdu = &data_loss_gradients(problem, 1, LOGISTIC_T_EVAL.len(), 1.0)[0];
        solver.solve_dense_vjp_bkwd(&tape, dgdu).unwrap();
        solver.get_statistics().clone()
    }

    #[test]
    fn logistic_solve() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            (logistic::<Logistic, M>(), ()), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf          82        1     109       0     31      1      0      0     1    29     0     0     0     0
        tr_bdf2     280        3    1050       0     48      1      0      0     3    44     0     0     0     0
        esdirk34     75        1     595       0     18      1      0      0     1    16     0     0     0     0
        tsit45       22        1       0       0      0      0      0      0     0     0     0     0     0     0
        "###);
    }

    #[test]
    fn logistic_resets() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            (logistic::<LogisticReset, M>(), ()), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         147       23     243       0     93      1      0      0    23    69     0     0     0     0
        tr_bdf2     297        7    1159       0     58      1      0      0     7    50     0     0     0     0
        esdirk34     74        3     616       0     21      1      0      0     3    17     0     0     0     0
        tsit45       23        4       0       0      0      0      0      0     0     0     0     0     0     0
        "###);
    }

    #[test]
    fn logistic_resets_dae() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            (logistic::<LogisticDaeReset, M>(), ()), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         186       21     297       0    104      1      2      0    21    80     0     0     0     0
        tr_bdf2     354        3    2000       0     67      1      1      0     3    62     0     0     0     0
        esdirk34     87        0    1157       4     28      1      3      1     0    23     0     0     0     0
        "###);
    }
}
