//! Tests of the second-order discrete adjoint, with [OdeMethodVjp2]: the second derivatives of the
//! steps of a solver, and the gradients and Hessian-vector products of losses of its dense
//! solutions.
//!
//! The references are the second-order forward sensitivities of the same solver, which
//! differentiate the same steps. The sensitivities are not in the error control, as in the tests of
//! the first-order discrete adjoint. The data losses are quadratic in the outputs.

mod common;

use common::*;
use diffsol::{
    error::OdeSolverError, ode_equations::test_models::hessian_models::*,
    ode_solver::OdeSolverStatistics, Context, DefaultDenseMatrix, DenseVjpTape, FaerLU, FaerMat,
    FaerSparseLU, FaerSparseMat, Matrix, MatrixCommon, NalgebraLU, NalgebraMat, OdeEquations,
    OdeEquationsImplicitHessian, OdeEquationsImplicitSecondOrderAdjoint, OdeMethodSens2,
    OdeMethodVjp, OdeMethodVjp2, OdeSolverMethod, OdeSolverProblem, OdeSolverState,
    OdeSolverStopReason, Sensitivities2OdeSolverMethod, Solution, StepVjp, StepVjp2, Vector,
    VjpPass2,
};

/// The error that is permitted for staged solves, which can have other steps. The largest error is
/// that of tr_bdf2 (690).
const STAGED_FACTOR: Limit = Limit::new(1000.0, 400.0);

/// `problem` with only the states in the error control, and accurate Newton solves. The iteration
/// limit is one that no derivative solve reaches: a failed one updates the Newton matrix, and the
/// solves that are compared would then have different steps.
fn accurate_uncontrolled<Eqn: OdeEquations<T = f64>>(
    problem: OdeSolverProblem<Eqn>,
) -> OdeSolverProblem<Eqn> {
    let mut problem = uncontrolled(problem);
    problem.ode_options.nonlinear_solver_tolerance = 1e-6;
    problem.ode_options.derivative_solve_tolerance = 1e-5;
    problem.ode_options.derivative_solve_max_iter = 50;
    problem
}

// ---------------------------------------------------------------------------------------------
// Checks of steps
// ---------------------------------------------------------------------------------------------

/// For the pairs `(k, l)` of the unit directions, the derivative of
/// `<lambda, w_kl> + <mu_k, s_l> + <p_bar2_k, v_l>` of the cotangents `lambda` and `mu` at `state`,
/// where `w_kl` is `s2` and `ds2`.
fn pair_products<V: Vector<T = f64>, S: OdeSolverState<V>>(
    state: &S,
    lambda: &S,
    mu: &S,
    p_bar2: &V,
    pairs: &[(usize, usize)],
) -> Vec<f64> {
    let nparams = p_bar2.len();
    let (x, lambda, mu) = (state.as_ref(), lambda.as_ref(), mu.as_ref());
    let [s, ds, mu_y, mu_dy, p_bar2] =
        [x.s, x.ds, mu.y, mu.dy, p_bar2].map(|v| channels(v, nparams));
    let [s2, ds2] = [x.s2, x.ds2].map(|v| channels(v, pairs.len()));
    let pairs = pairs.iter().enumerate().map(|(i, &(k, l))| {
        lambda.y.dot(&s2[i])
            + lambda.dy.dot(&ds2[i])
            + mu_y[k].dot(&s[l])
            + mu_dy[k].dot(&ds[l])
            + p_bar2[k].get_index(l)
    });
    pairs.collect()
}

/// Pull `lambda` and `mu` back through `steps`, and return `p_bar` and `p_bar2`.
fn pull_back<'a, Eqn, S>(
    solver: &mut S,
    steps: &[S::State],
    lambda: &mut S::State,
    mu: &mut S::State,
) -> (Eqn::V, Eqn::V)
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64> + 'a,
    S: StepVjp2<'a, Eqn>,
{
    let nparams = solver.problem().eqn.nparams();
    let mut p_bar = Eqn::V::zeros(nparams, lambda.as_ref().y.context().clone());
    let mut p_bar2 = Eqn::V::zeros(nparams, mu.as_ref().y.context().clone());
    for step in steps.iter().rev() {
        solver
            .step_vjp2(step, lambda, mu, &mut p_bar, &mut p_bar2)
            .unwrap();
    }
    (p_bar, p_bar2)
}

/// Cotangents pulled back from many steps of a solve, and from the interpolants of these steps,
/// against the second-order forward sensitivities. The first-order parts are those of `step_vjp`.
fn check_pull_back<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64> + OdeEquationsImplicitHessian,
    Method: OdeMethodVjp2<Eqn> + OdeMethodVjp<Eqn> + OdeMethodSens2<Eqn>,
{
    let problem = accurate_uncontrolled(problem);
    let pairs = problem.sens2_pairs();
    let mut forward = method.solver_sens2(&problem).unwrap();
    forward.set_stop_time(T_FINAL).unwrap();
    let start = forward.state_clone();
    let (mut steps, mut interpolated) = (Vec::new(), Vec::new());
    loop {
        let t0 = forward.state().t;
        let reason = forward.step().unwrap();
        steps.push(forward.state_clone());
        let t = t0 + THETA * (forward.state().t - t0);
        let mut s2 = forward.state().s2.clone();
        forward.interpolate_sens2_inplace(t, &mut s2).unwrap();
        interpolated.push((t, channels(&s2, pairs.len())));
        if reason == OdeSolverStopReason::TstopReached {
            break;
        }
    }

    let mut solver = method.solver_vjp2(&problem).unwrap();
    let mut first_order = method.solver_vjp(&problem).unwrap();
    let ctx = problem.context().clone();
    let (nstates, nparams) = (problem.eqn.nstates(), problem.eqn.nparams());
    let c_y = Eqn::V::rand(nstates, 0.3, ctx.clone());
    let c_dy = Eqn::V::rand(nstates, 0.9, ctx.clone());
    let n = steps.len();
    for nsteps in (1..n).step_by(n.div_ceil(6)).chain([n]) {
        let end = &steps[nsteps - 1];
        for in_step in [false, true] {
            let what = format!("{nsteps} steps, in the step {in_step}");
            let mut mu = end.zeros_like_with_directions(nparams).unwrap();
            let zero = Eqn::V::zeros(nparams, mu.as_ref().y.context().clone());
            let (mut lambda, expected) = if in_step {
                let (t, s2) = &interpolated[nsteps - 1];
                let mut lambda = end.zeros_like();
                solver.interpolate_vjp(end, *t, &c_y, &mut lambda).unwrap();
                (lambda, s2.iter().map(|s2| c_y.dot(s2)).collect())
            } else {
                let lambda = cotangent(end, &c_y, &c_dy);
                let expected = pair_products(end, &lambda, &mu, &zero, &pairs);
                (lambda, expected)
            };
            let mut first = lambda.clone();
            let steps = &steps[..nsteps];
            let (p_bar, p_bar2) = pull_back(&mut solver, steps, &mut lambda, &mut mu);
            let actual = pair_products(&start, &lambda, &mu, &p_bar2, &pairs);
            assert_values(&problem, &what, &actual, &expected, FACTOR);

            let mut p_first = Eqn::V::zeros(nparams, ctx.clone());
            for step in steps.iter().rev() {
                first_order
                    .step_vjp(step, &mut first, &mut p_first)
                    .unwrap();
            }
            let what = format!("{what}, first order");
            let (p_bar, p_first) = (to_vec(&p_bar), to_vec(&p_first));
            assert_values(&problem, &what, &p_bar, &p_first, FACTOR);
        }
    }
}

/// Two losses and three directions in one pass, against a pass for each loss and direction.
fn check_lanes<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64> + OdeEquationsImplicitHessian,
    Method: OdeMethodVjp2<Eqn>,
{
    let mut problem = accurate_uncontrolled(problem);
    let run = |problem: &mut OdeSolverProblem<Eqn>, seed: &Eqn::V, c: &Eqn::V, c2: &Eqn::V| {
        problem.sens_seed = Some(seed.clone());
        let mut solver = method.solver_vjp2(problem).unwrap();
        solver.set_stop_time(1.0).unwrap();
        let mut steps = Vec::new();
        loop {
            let reason = solver.step().unwrap();
            steps.push(solver.state_clone());
            if reason == OdeSolverStopReason::TstopReached {
                break;
            }
        }
        let end = steps.last().unwrap();
        let mut lambda = cotangent(end, c, c);
        let mut mu = cotangent(end, c2, c2);
        pull_back(&mut solver, &steps, &mut lambda, &mut mu)
    };
    let (nstates, nparams) = (problem.eqn.nstates(), problem.eqn.nparams());
    let lanes = |n: usize, nlanes: usize, seed: f64| {
        Eqn::V::rand(
            n,
            seed,
            problem.context().clone_with_nbatch(nlanes).unwrap(),
        )
    };
    let (seed, c, c2) = (
        lanes(nparams, 3, 0.5),
        lanes(nstates, 2, 0.3),
        lanes(nstates, 6, 0.9),
    );
    let (p_bar, p_bar2) = run(&mut problem, &seed, &c, &c2);
    let (p_bar, p_bar2) = (channels(&p_bar, 2), channels(&p_bar2, 6));
    let (seed, c, c2) = (channels(&seed, 3), channels(&c, 2), channels(&c2, 6));
    for i in 0..2 {
        for k in 0..3 {
            let (p, p2) = run(&mut problem, &seed[k], &c[i], &c2[i * 3 + k]);
            let what = format!("loss {i}, direction {k}");
            for (all, one) in [(&p_bar[i], p), (&p_bar2[i * 3 + k], p2)] {
                assert_values(&problem, &what, &to_vec(all), &to_vec(&one), FACTOR);
            }
        }
    }
}

/// The derivatives do not change the next steps.
fn check_solver_not_affected<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64>,
    Method: OdeMethodVjp2<Eqn>,
{
    let mut plain = method.solver_vjp2(&problem).unwrap();
    let mut solver = method.solver_vjp2(&problem).unwrap();
    let nparams = problem.eqn.nparams();
    for _ in 0..20 {
        plain.step().unwrap();
        solver.step().unwrap();
        let step = [solver.state_clone()];
        let c = Eqn::V::rand(problem.eqn.nstates(), 0.3, problem.context().clone());
        let mut lambda = cotangent(&step[0], &c, &c);
        let mut mu = step[0].zeros_like_with_directions(nparams).unwrap();
        pull_back(&mut solver, &step, &mut lambda, &mut mu);
    }
    assert_eq!(solver.state().t, plain.state().t);
    let (y, plain) = (solver.state().y, to_vec(plain.state().y));
    assert_state(&problem, "y", y, &plain, 1.0);
}

/// The second derivative of the consistent initial `y` and `dy`, each on its own because the scales
/// are different, against the initial sensitivities.
fn check_initial_state<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>)
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64> + OdeEquationsImplicitHessian,
    Method: OdeMethodVjp2<Eqn> + OdeMethodSens2<Eqn>,
{
    let start = method.state_sens2(&problem).unwrap();
    let pairs = problem.sens2_pairs();
    let solver = method.solver_vjp2(&problem).unwrap();
    let (nstates, nparams) = (problem.eqn.nstates(), problem.eqn.nparams());
    let ctx = problem.context().clone();
    let zero = Eqn::V::zeros(nstates, ctx.clone());
    let c = Eqn::V::rand(nstates, 0.3, ctx.clone());
    for (what, c_y, c_dy) in [("y", &c, &zero), ("dy", &zero, &c)] {
        let mut lambda = cotangent(&start, c_y, c_dy);
        let mut mu = start.zeros_like_with_directions(nparams).unwrap();
        let mut p_bar = Eqn::V::zeros(nparams, ctx.clone());
        let mut p_bar2 = Eqn::V::zeros(nparams, mu.as_ref().y.context().clone());
        let expected = pair_products(&start, &lambda, &mu, &p_bar2, &pairs);
        solver
            .initial_state_vjp2(&start, &mut lambda, &mut mu, &mut p_bar, &mut p_bar2)
            .unwrap();
        let p_bar2 = channels(&p_bar2, nparams);
        let actual: Vec<_> = pairs.iter().map(|&(k, l)| p_bar2[k].get_index(l)).collect();
        assert_values(&problem, what, &actual, &expected, FACTOR);
    }
}

// ---------------------------------------------------------------------------------------------
// Checks of dense solves
// ---------------------------------------------------------------------------------------------

/// The derivatives of [NLOSSES] losses of a dense solve against its second-order forward
/// sensitivities. The gradients and the products `H_i v_k` are compared along each direction.
fn check_dense<Eqn, Method>(
    method: &Method,
    problem: &OdeSolverProblem<Eqn>,
    t_eval: &[f64],
) -> DenseVjpTape<Eqn::V, Method::State>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64, V: DefaultDenseMatrix>
        + OdeEquationsImplicitHessian,
    Method: OdeMethodVjp2<Eqn> + OdeMethodSens2<Eqn>,
{
    let what = format!("t_eval {t_eval:?}");
    let mut solver = method.solver_vjp2(problem).unwrap();
    let (ys, dys, tape) = solver.solve_dense_vjp2_fwd(t_eval).unwrap();
    let mut forward = method.solver_sens2(problem).unwrap();
    let (forward_ys, sens, sens2, reason) = forward
        .solve_dense_second_order_sensitivities(t_eval)
        .unwrap();
    assert_eq!(tape.t_eval().len(), ys.ncols(), "{what}");
    assert_eq!(forward_ys.ncols(), ys.ncols(), "{what}");
    let stops = matches!(reason, OdeSolverStopReason::RootFound(..));
    assert_eq!(tape.stop().is_some(), stops, "{what}");

    let (nbatch, nout) = (problem.context().nbatch(), problem.eqn.nout());
    let directions = directions(problem);
    let nk = directions.len();
    for (j, dy) in columns(&dys).iter().enumerate() {
        for (k, dy) in channels(dy, nk).iter().enumerate() {
            let expected = to_vec(&columns(&sens[k])[j]);
            assert_solution(problem, &format!("{what}, dy {k}"), dy, &expected, FACTOR);
        }
    }

    let gradients = quadratic_loss_gradients(problem, NLOSSES, &ys);
    let dgdu = in_lanes(problem, &gradients);
    let d2gdu = quadratic_loss_products(problem, NLOSSES, &dys);
    let two_passes = solver.solve_dense_vjp2_bkwd(&tape, &dgdu, &d2gdu).unwrap();
    let values = |m: &<Eqn::V as DefaultDenseMatrix>::M, lane: usize| -> Vec<f64> {
        let column = |y: &Eqn::V| to_vec(y)[lane * nout..(lane + 1) * nout].to_vec();
        columns(m).iter().flat_map(column).collect()
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let gradient = channels(&two_passes.0, NLOSSES);
    let products = channels(&two_passes.1, NLOSSES * nk);
    let nparams = problem.eqn.nparams();
    for (lane, i) in (0..nbatch).flat_map(|b| (0..NLOSSES).map(move |i| (b, i))) {
        let what = format!("{what}, lane {lane}, loss {i}");
        let along = |v: &Eqn::V, l: usize| {
            dot(
                &to_vec(v)[lane * nparams..(lane + 1) * nparams],
                &directions[l][lane],
            )
        };
        let dgdu = values(&gradients[i], lane);
        let dys: Vec<_> = sens.iter().map(|s| values(s, lane)).collect();
        let actual: Vec<_> = (0..nk).map(|l| along(&gradient[i], l)).collect();
        let expected: Vec<_> = dys.iter().map(|dy| dot(&dgdu, dy)).collect();
        assert_values(
            problem,
            &format!("{what}, gradient"),
            &actual,
            &expected,
            FACTOR,
        );

        let (mut actual, mut expected) = (Vec::new(), Vec::new());
        for ((k, l), d2y) in problem.sens2_pairs().into_iter().zip(&sens2) {
            let mut value = dot(&dgdu, &values(d2y, lane));
            for (a, b) in dys[k].chunks(nout).zip(dys[l].chunks(nout)) {
                for (r, a) in a.iter().enumerate() {
                    let c_b = b.iter().enumerate().map(|(c, b)| curvature(i, r, c) * b);
                    value += a * c_b.sum::<f64>();
                }
            }
            // the Hessian is symmetric
            for (k, l) in [(k, l), (l, k)] {
                actual.push(along(&products[i * nk + k], l));
                expected.push(value);
            }
        }
        assert_values(
            problem,
            &format!("{what}, Hessian"),
            &actual,
            &expected,
            FACTOR,
        );
    }

    // `solve_dense_vjp2` is the two passes, with the loss given by functions
    let c_dot = |i: usize, r: usize, u: &[f64]| -> f64 {
        let c_u = u.iter().enumerate().map(|(c, u)| curvature(i, r, c) * u);
        c_u.sum()
    };
    let (loss, gradient, products) = method
        .solver_vjp2(problem)
        .unwrap()
        .solve_dense_vjp2(
            t_eval,
            NLOSSES,
            |j, _, u, loss| {
                loss.for_each_batch_host([u], |loss, [u], m| {
                    let (lane, i) = (m / NLOSSES, m % NLOSSES);
                    for (r, x) in u.iter().enumerate() {
                        loss[0] += x * (weight(lane, i, r, j) + 0.5 * c_dot(i, r, u));
                    }
                })
            },
            |j, _, u, d| {
                d.for_each_batch_host([u], |d, [u], m| {
                    let (lane, i) = (m / NLOSSES, m % NLOSSES);
                    for (r, d) in d.iter_mut().enumerate() {
                        *d = weight(lane, i, r, j) + c_dot(i, r, u);
                    }
                })
            },
            |_, _, _, du, d| {
                d.for_each_batch_host([du], |d, [du], m| {
                    for (r, d) in d.iter_mut().enumerate() {
                        *d = c_dot((m / nk) % NLOSSES, r, du);
                    }
                })
            },
        )
        .unwrap();
    for (what, actual, expected) in [
        ("gradient of functions", &gradient, &two_passes.0),
        ("products of functions", &products, &two_passes.1),
    ] {
        assert_values(problem, what, &to_vec(actual), &to_vec(expected), 1.0);
    }
    let expected: Vec<_> = (0..nbatch * NLOSSES)
        .map(|m| {
            let (lane, i) = (m / NLOSSES, m % NLOSSES);
            let ys = values(&ys, lane);
            let out = |j: usize| ys[j * nout..(j + 1) * nout].to_vec();
            let ncols = tape.t_eval().len();
            data_loss(lane, i, ncols, out) + quadratic_loss(i, ncols, out)
        })
        .collect();
    assert_values(problem, "loss", &to_vec(&loss), &expected, 1e-4);
    tape
}

/// [check_dense] in the directions of `seed`, or for each parameter. The solve has `nresets` resets.
fn check_solve<Eqn, Method>(
    method: &Method,
    problem: OdeSolverProblem<Eqn>,
    seed: &[f64],
    t_eval: &[f64],
    nresets: usize,
) where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64, V: DefaultDenseMatrix>
        + OdeEquationsImplicitHessian,
    Method: OdeMethodVjp2<Eqn> + OdeMethodSens2<Eqn>,
{
    let mut problem = accurate_uncontrolled(problem);
    set_seed(&mut problem, seed);
    let tape = check_dense(method, &problem, t_eval);
    let dgdu = in_lanes(
        &problem,
        &data_loss_gradients(&problem, 1, t_eval.len(), 1.0),
    );
    let nk = problem.nsens_directions();
    let ctx = problem
        .context()
        .clone_with_nbatch(problem.context().nbatch() * nk)
        .unwrap();
    let d2gdu = <Eqn::V as DefaultDenseMatrix>::M::zeros(problem.eqn.nout(), t_eval.len(), ctx);
    let pass = VjpPass2::new(&problem, &tape, &dgdu, &d2gdu).unwrap();
    assert_eq!(pass.next_segment(), Some(nresets));
}

/// [check_solve] for a solve that stops at a root, with the stop at the last or the first column.
fn check_stops_on_root<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>, seed: &[f64])
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64, V: DefaultDenseMatrix>
        + OdeEquationsImplicitHessian,
    Method: OdeMethodVjp2<Eqn> + OdeMethodSens2<Eqn>,
{
    let mut problem = accurate_uncontrolled(problem);
    set_seed(&mut problem, seed);
    for (t_eval, ncols) in [(&STOP_T_EVAL[..], 3), (&[1.0, 2.0], 1)] {
        let tape = check_dense(method, &problem, t_eval);
        assert!(tape.stop().is_some());
        assert_eq!(tape.t_eval().len(), ncols);
    }
}

/// [check_dense] with times at a reset, between a reset and the end of its step, and with a root at
/// the last time.
fn check_times_near_reset<D, Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethodVjp2<ModelEqn<D, NalgebraMat<f64>>>
        + OdeMethodSens2<ModelEqn<D, NalgebraMat<f64>>>,
{
    let problem = accurate_uncontrolled(problem);
    let new_solver = || method.solver_vjp2(&problem).unwrap();
    let [tau, between, _] = times_near_first_root(new_solver());
    check_dense(method, &problem, &[0.3, tau, between, 1.7]);
    // a root at the last time within the roundoff: the last column is after the reset
    for last in last_times_at_root(new_solver, dense_stop_time) {
        let tape = check_dense(method, &problem, &[0.3, last]);
        assert_eq!(tape.reset_root_idx(1), Some(0));
    }
}

/// [check_dense] with a time exactly at a reset, for a small error of the time of the root to each
/// side.
fn check_time_at_reset<const N: usize, Method>(method: &Method, _: TimeReset<N>)
where
    Method: OdeMethodVjp2<ModelEqn<TimeReset<N>, NalgebraMat<f64>>>
        + OdeMethodSens2<ModelEqn<TimeReset<N>, NalgebraMat<f64>>>,
{
    for (e, t_eval) in time_reset_cases(N) {
        check_solve(method, time_reset::<N, NalgebraMat<f64>>(e), &[], t_eval, N);
        check_staged(method, time_reset::<N, NalgebraMat<f64>>(e), t_eval);
    }
}

/// As [check_times_near_reset], for a model that stops at the root.
fn check_times_near_stop<D, Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethodVjp2<ModelEqn<D, NalgebraMat<f64>>>
        + OdeMethodSens2<ModelEqn<D, NalgebraMat<f64>>>,
{
    let problem = accurate_uncontrolled(problem);
    let new_solver = || method.solver_vjp2(&problem).unwrap();
    let [tau, between, step_end] = times_near_first_root(new_solver());
    for t_eval in [[0.2, tau, between, 1.7], [0.2, between, step_end, 1.7]] {
        let tape = check_dense(method, &problem, &t_eval);
        assert_eq!(tape.t_eval().len(), 2);
    }
    // a root just after the last time: all the times have a column
    let t_root = last_times_at_root(new_solver, dense_stop_time)[0];
    let t_eval = [0.3, t_root - 2e-9, t_root - 1e-9];
    let tape = check_dense(method, &problem, &t_eval);
    assert_eq!(tape.t_eval().len(), 3);
    assert!(tape.stop().is_some());
    // a root at the last time within the roundoff: the stop is at the root
    for last in last_times_at_root(new_solver, dense_stop_time) {
        let tape = check_dense(method, &problem, &[0.3, last]);
        assert!((tape.stop().unwrap().0 - last).abs() < 1e-14);
    }
}

/// Stages of a solve, and a backward pass with a new solver for each segment, against one solver
/// for all of them. The stages apply the resets.
fn check_staged<Eqn, Method>(method: &Method, problem: OdeSolverProblem<Eqn>, t_eval: &[f64])
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64, V: DefaultDenseMatrix>
        + OdeEquationsImplicitHessian,
    Method: OdeMethodVjp2<Eqn>,
{
    let problem = accurate_uncontrolled(problem);
    let mut full = method.solver_vjp2(&problem).unwrap();
    let (ys, dys, full_tape) = full.solve_dense_vjp2_fwd(t_eval).unwrap();
    let dgdu = in_lanes(&problem, &quadratic_loss_gradients(&problem, NLOSSES, &ys));
    let d2gdu = quadratic_loss_products(&problem, NLOSSES, &dys);
    let expected = full
        .solve_dense_vjp2_bkwd(&full_tape, &dgdu, &d2gdu)
        .unwrap();
    let assert_pull_back = |what: &str, tape: &DenseVjpTape<Eqn::V, Method::State>| {
        let mut pass = VjpPass2::new(&problem, tape, &dgdu, &d2gdu).unwrap();
        while let Some(segment) = pass.next_segment() {
            assert_eq!(tape.reset_root_idx(segment).is_some(), segment > 0);
            let end = tape.segment_end(segment).clone();
            let mut solver = method.solver_vjp2_from_state(&problem, end).unwrap();
            solver.solve_dense_vjp2_bkwd_segment(&mut pass).unwrap();
        }
        let actual = pass.into_derivatives().unwrap();
        for (actual, expected) in [(&actual.0, &expected.0), (&actual.1, &expected.1)] {
            let (actual, expected) = (to_vec(actual), to_vec(expected));
            assert_values(&problem, what, &actual, &expected, STAGED_FACTOR);
        }
    };
    assert_pull_back("a solver for each segment", &full_tape);

    for new_solver in [true, false] {
        let mut soln = Solution::new_dense(t_eval.to_vec()).unwrap();
        let mut solver = method.solver_vjp2(&problem).unwrap();
        let mut tape = DenseVjpTape::new(&solver);
        while !soln.is_complete() {
            solver = solver.solve_soln_vjp2(&mut soln, &mut tape).unwrap();
            if tape.stop().is_none() {
                break;
            }
            if problem.eqn.reset().is_none() {
                soln.truncate_sens(&problem, solver.state()).unwrap();
                break;
            }
            if new_solver {
                let state = solver.into_state();
                solver = method.solver_vjp2_from_state(&problem, state).unwrap();
            }
        }
        assert_eq!(soln.ts, tape.t_eval());
        assert_eq!(tape.t_eval().len(), full_tape.t_eval().len());
        assert_eq!(tape.stop().is_some(), full_tape.stop().is_some());
        let what = format!("new solver {new_solver}");
        let nk = problem.nsens_directions();
        assert_eq!(soln.y_sens.len(), nk);
        for (j, dy) in columns(&dys).iter().enumerate() {
            let y = to_vec(&columns(&ys)[j]);
            assert_solution(&problem, &what, &columns(&soln.ys)[j], &y, STAGED_FACTOR);
            for (y_sens, dy) in soln.y_sens.iter().zip(channels(dy, nk)) {
                let y_sens = &columns(y_sens)[j];
                assert_solution(&problem, &what, y_sens, &to_vec(&dy), STAGED_FACTOR);
            }
        }
        assert_pull_back(&what, &tape);
    }
}

/// Staged solves and backward passes with a model index for each segment.
#[cfg(feature = "diffsl-llvm")]
mod staged {
    use super::{
        model_index::{restart, Eqn, Problem, DIRECTION, P, TO_FIXED_TIME},
        *,
    };
    use diffsol::{NalgebraVec, SdirkMethod};

    type Tape<State> = DenseVjpTape<NalgebraVec<f64>, State>;

    /// A staged solve at the parameters `p`, with the model index of the last root.
    fn forward<Method: OdeMethodVjp2<Eqn>>(
        method: &Method,
        problem: &mut Problem,
        p: &[f64],
        t_eval: &[f64],
    ) -> (Solution<NalgebraVec<f64>>, Tape<Method::State>) {
        restart(problem, p);
        let mut soln = Solution::new_dense(t_eval.to_vec()).unwrap();
        let mut solver = method.solver_vjp2(problem).unwrap();
        let mut tape = DenseVjpTape::new(&solver);
        loop {
            solver = solver.solve_soln_vjp2(&mut soln, &mut tape).unwrap();
            if soln.is_complete() {
                return (soln, tape);
            }
            let (_, root) = tape.stop().unwrap();
            let state = solver.into_state();
            problem.eqn_mut().set_model_index(root);
            solver = method.solver_vjp2_from_state(problem, state).unwrap();
        }
    }

    /// The gradient of the loss and its Hessian-vector product. `roots` are the roots of the resets.
    fn solve<Method: OdeMethodVjp2<Eqn>>(
        method: &Method,
        problem: &mut Problem,
        p: &[f64],
        t_eval: &[f64],
        roots: &[usize],
    ) -> [Vec<f64>; 2] {
        let (soln, tape) = forward(method, problem, p, t_eval);
        let dgdu = &quadratic_loss_gradients(problem, 1, &soln.ys)[0];
        let d2gdu = quadratic_loss_products(problem, 1, &soln.y_sens[0]);
        let mut pass = VjpPass2::new(problem, &tape, dgdu, &d2gdu).unwrap();
        assert_eq!(pass.next_segment(), Some(roots.len()));
        while let Some(segment) = pass.next_segment() {
            let root = tape.reset_root_idx(segment);
            assert_eq!(root, segment.checked_sub(1).map(|i| roots[i]));
            problem.eqn_mut().set_model_index(root.unwrap_or(0));
            let end = tape.segment_end(segment).clone();
            let mut solver = method.solver_vjp2_from_state(problem, end).unwrap();
            solver.solve_dense_vjp2_bkwd_segment(&mut pass).unwrap();
        }
        let (gradient, product) = pass.into_derivatives().unwrap();
        [to_vec(&gradient), to_vec(&product)]
    }

    fn check<Method: OdeMethodVjp2<Eqn>>(
        method: &Method,
        code: &str,
        p: &[f64],
        t_eval: &[f64],
        roots: &[usize],
    ) {
        let direction = &DIRECTION[..p.len()];
        let problem = |tol| {
            let mut problem = uncontrolled(model_index::problem(code, p, tol));
            set_seed(&mut problem, direction);
            problem
        };
        let key = format!("{code} {p:?} {t_eval:?}");
        let [gradient, product]: [Vec<f64>; 2] = shared(key, || {
            let esdirk34 = SdirkMethod::<NalgebraLU<f64>, _>::esdirk34();
            let mut accurate = problem(1e-10);
            let loss = |p: &[f64]| {
                let ys = columns(&forward(&esdirk34, &mut accurate, p, t_eval).0.ys);
                let out = |j: usize| to_vec(&ys[j]);
                data_loss(0, 0, ys.len(), out) + quadratic_loss(0, ys.len(), out)
            };
            let gradient = gradient(loss, p);
            let gradient_at = |p: &[f64]| {
                let [gradient, _] = solve(&esdirk34, &mut accurate, p, t_eval, roots);
                gradient
            };
            let product = derivative(gradient_at, p, direction, 1e-4);
            [gradient, product]
        });
        let mut problem = problem(1e-8);
        let [a, a2] = solve(method, &mut problem, p, t_eval, roots);
        assert_values(&problem, "gradient", &a, &gradient, STAGED_FACTOR);
        assert_values(&problem, "Hessian", &a2, &product, STAGED_FACTOR);
    }

    /// All the functions of the model `code` use the model index of the segment. The reference is
    /// differences of accurate ESDIRK34 solves: of the loss, and of its gradient.
    pub fn check_model_index<Method: OdeMethodVjp2<Eqn>>(method: &Method, code: &str) {
        check(method, code, &P, TO_FIXED_TIME, &[1, 2]);
    }

    /// The solver of the second segment starts at the state before the reset, where the equations
    /// after the reset are not finite.
    pub fn check_not_finite_before_reset<Method: OdeMethodVjp2<Eqn>>(method: &Method) {
        const CODE: &str = "
            in_i { k = 1, q = 0.5 }
            c_i { 10, 0.8 }
            u_i { y = 0.5 }
            F_i { k * (y + log(c_i[N] - y)) }
            stop_i { 1, y - 0.9 }
            reset_i { q * y }
        ";
        check(method, CODE, &[1.0, 0.5], &[0.1, 0.3, 0.5], &[1]);
    }
}

// ---------------------------------------------------------------------------------------------
// The test matrix
// ---------------------------------------------------------------------------------------------

#[rustfmt::skip]
solver_tests! {
    mod nalgebra<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        steps: check_pull_back(ad_test::<M>(false));
        lanes: check_lanes(ad_test::<M>(false));
        solver_not_affected: check_solver_not_affected(ad_test::<M>(false));
        initial_state: check_initial_state(ad_test::<M>(false));

        solve: check_solve(logistic::<Logistic, M>(), &[], &LOGISTIC_T_EVAL, 0);
        solve_batched: check_solve(logistic_batched::<Logistic, M>(), &SEED_BATCHED, &LOGISTIC_T_EVAL, 0);
        solve_from_first_time: check_solve(ad_test::<M>(false), &[], &[0.0, 0.33, 1.0, 2.0], 0);

        resets: check_solve(logistic::<LogisticReset, M>(), &[], &LOGISTIC_T_EVAL, 2);
        resets_batched: check_solve(logistic_batched::<LogisticReset, M>(), &SEED_BATCHED, &LOGISTIC_T_EVAL, 2);
        resets_staged: check_staged(logistic::<LogisticReset, M>(), &LOGISTIC_T_EVAL);
        stops_on_root: check_stops_on_root(logistic::<LogisticRoot, M>(), &[]);
        stops_on_root_batched: check_stops_on_root(logistic_batched::<LogisticRoot, M>(), &SEED_BATCHED);
        stops_on_root_staged: check_staged(logistic::<LogisticRoot, M>(), &STOP_T_EVAL);
        times_near_reset: check_times_near_reset(logistic::<LogisticReset, M>());
        time_at_reset: check_time_at_reset(TimeReset::<1>);
        time_at_two_resets: check_time_at_reset(TimeReset::<2>);
        times_near_stop: check_times_near_stop(logistic::<LogisticRoot, M>());

        #[cfg(feature = "diffsl-llvm")]
        model_index_ode: staged::check_model_index(model_index::ODE);
        #[cfg(feature = "diffsl-llvm")]
        not_finite_before_reset: staged::check_not_finite_before_reset();
    }

    // stiff problems and mass matrices
    mod nalgebra_implicit<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        steps_dae: check_pull_back(ad_test::<M>(true));
        lanes_dae: check_lanes(ad_test::<M>(true));
        solver_not_affected_dae: check_solver_not_affected(ad_test::<M>(true));
        initial_state_dae: check_initial_state(ad_test::<M>(true));
        initial_state_logistic_dae: check_initial_state(logistic::<LogisticDaeReset, M>());
        initial_state_mass: check_initial_state(logistic::<LogisticResetMass, M>());

        solve_dae: check_solve(ad_test::<M>(true), &[], &[0.0, 0.33, 1.0, 2.0], 0);
        robertson_ode: check_solve(robertson_model::<false, M>(1e-6, 1e-8), &[], &[0.4, 4.0, 40.0], 0);
        robertson_dae: check_solve(robertson_model::<true, M>(1e-6, 1e-8), &[], &[0.4, 4.0, 40.0], 0);

        resets_mass: check_solve(logistic::<LogisticResetMass, M>(), &[], &LOGISTIC_T_EVAL, 2);
        resets_mass_staged: check_staged(logistic::<LogisticResetMass, M>(), &LOGISTIC_T_EVAL);
        resets_dae: check_solve(logistic::<LogisticDaeReset, M>(), &[], &LOGISTIC_T_EVAL, 2);
        resets_dae_batched: check_solve(logistic_batched::<LogisticDaeReset, M>(), &SEED_BATCHED, &LOGISTIC_T_EVAL, 2);
        resets_dae_staged: check_staged(logistic::<LogisticDaeReset, M>(), &LOGISTIC_T_EVAL);
        stops_on_root_mass: check_stops_on_root(logistic::<NoReset<LogisticResetMass>, M>(), &[]);
        stops_on_root_dae: check_stops_on_root(logistic::<LogisticDaeRoot, M>(), &[]);
        stops_on_root_dae_batched: check_stops_on_root(logistic_batched::<LogisticDaeRoot, M>(), &SEED_BATCHED);
        stops_on_root_dae_staged: check_staged(logistic::<LogisticDaeRoot, M>(), &STOP_T_EVAL);
        times_near_reset_dae: check_times_near_reset(logistic::<LogisticDaeReset, M>());
        times_near_stop_dae: check_times_near_stop(logistic::<LogisticDaeRoot, M>());

        #[cfg(feature = "diffsl-llvm")]
        model_index_dae: staged::check_model_index(model_index::DAE);
        #[cfg(feature = "diffsl-llvm")]
        model_index_dae_tensor: staged::check_model_index(model_index::DAE_TENSOR);
    }

    mod faer<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        steps: check_pull_back(ad_test::<M>(false));
        resets_batched: check_solve(logistic_batched::<LogisticReset, M>(), &SEED_BATCHED, &LOGISTIC_T_EVAL, 2);
    }

    mod faer_implicit<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        resets_dae: check_solve(logistic::<LogisticDaeReset, M>(), &[], &LOGISTIC_T_EVAL, 2);
    }

    // the logistic models have no sparsity pattern
    mod faer_sparse<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        steps: check_pull_back(ad_test::<M>(false));
        solve: check_solve(ad_test::<M>(false), &[], &[0.33, 1.0, 2.0], 0);
    }

    mod faer_sparse_implicit<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        steps_dae: check_pull_back(ad_test::<M>(true));
        solver_not_affected_dae: check_solver_not_affected(ad_test::<M>(true));
        lanes_dae: check_lanes(ad_test::<M>(true));
        solve_dae: check_solve(ad_test::<M>(true), &[], &[0.33, 1.0, 2.0], 0);
    }

    #[cfg(feature = "suitesparse")]
    mod klu<FaerSparseMat<f64>, diffsol::KLU<FaerSparseMat<f64>>> for [bdf, tr_bdf2, esdirk34] {
        solve_dae: check_solve(ad_test::<M>(true), &[], &[0.33, 1.0, 2.0], 0);
    }

    #[cfg(feature = "cuda")]
    mod cuda<diffsol::CudaMat<f64>, diffsol::CudaLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        solve: check_solve(logistic::<Logistic, M>(), &[], &LOGISTIC_T_EVAL, 0);
        resets_batched: check_solve(logistic_batched::<LogisticReset, M>(), &SEED_BATCHED, &LOGISTIC_T_EVAL, 2);
    }

    #[cfg(feature = "cuda")]
    mod cuda_implicit<diffsol::CudaMat<f64>, diffsol::CudaLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        resets_dae: check_solve(logistic::<LogisticDaeReset, M>(), &[], &LOGISTIC_T_EVAL, 2);
    }
}

mod errors {
    use super::*;
    use diffsol::{
        error::DiffsolError, ode_equations::test_models::ad_test_model::AdTestEqn, BdfMethod,
        ExplicitRkMethod,
    };

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;
    type V = <M as MatrixCommon>::V;

    /// `step_vjp2` of zeros, with `nlanes` lanes of the second-order cotangent, with a new solver.
    fn step_vjp2<Method: OdeMethodVjp2<AdTestEqn<M>>>(
        method: &Method,
        problem: &OdeSolverProblem<AdTestEqn<M>>,
        end: &Method::State,
        nlanes: usize,
    ) -> Result<(), DiffsolError> {
        let mut mu = end.zeros_like_with_directions(nlanes).unwrap();
        let mut p_bar = V::zeros(3, Default::default());
        let mut p_bar2 = V::zeros(3, *mu.as_ref().y.context());
        let mut lambda = end.zeros_like();
        method.solver_vjp2(problem).unwrap().step_vjp2(
            end,
            &mut lambda,
            &mut mu,
            &mut p_bar,
            &mut p_bar2,
        )
    }

    fn check_steps<Method>(method: &Method)
    where
        Method: OdeMethodVjp2<AdTestEqn<M>> + OdeMethodVjp<AdTestEqn<M>>,
    {
        let problem = ad_test::<M>(false);
        let mut solver = method.solver_vjp2(&problem).unwrap();
        let start = solver.state_clone();
        solver.step().unwrap();
        let end = solver.state_clone();
        step_vjp2(method, &problem, &end, 3).unwrap();
        assert_solver_error!(
            step_vjp2(method, &problem, &end, 2),
            OdeSolverError::StepDifferentiationBatchMismatch { .. }
        );
        assert_solver_error!(
            step_vjp2(method, &problem, &start, 3),
            OdeSolverError::NoStepToDifferentiate
        );
        // a solver without sensitivities, also if its first state has some
        let plain = method.solver_vjp(&problem).unwrap();
        let stale = method.solver_vjp_from_state(&problem, end).unwrap();
        for mut solver in [plain, stale] {
            solver.step().unwrap();
            assert_solver_error!(
                step_vjp2(method, &problem, &solver.state_clone(), 3),
                OdeSolverError::NoStepSensitivities
            );
        }
    }

    #[test]
    fn steps() {
        check_steps(&BdfMethod::<LS>::new());
        check_steps(&diffsol::SdirkMethod::<LS, _>::tr_bdf2());
        check_steps(&ExplicitRkMethod::tsit45());
    }

    /// Only [OdeSolverProblem::bdf] and similar constructors give a solver with no sensitivities
    /// that has [StepVjp2].
    #[test]
    fn solver_without_sensitivities() {
        let problem = logistic::<Logistic, M>();
        let state = problem.bdf_sens::<LS>().unwrap().into_state();
        for mut solver in [
            problem.bdf::<LS>().unwrap(),
            problem.bdf_solver::<LS>(state).unwrap(),
        ] {
            assert_solver_error!(
                solver.solve_dense_vjp2_fwd(&[0.5]),
                OdeSolverError::NoStepSensitivities
            );
        }
        let solver = problem.tsit45().unwrap();
        let mut tape = DenseVjpTape::new(&solver);
        assert_solver_error!(
            solver.solve_soln_vjp2(&mut Solution::new_dense(vec![0.5]).unwrap(), &mut tape),
            OdeSolverError::NoStepSensitivities
        );
    }

    #[test]
    fn dense_inputs() {
        let problem = logistic::<Logistic, M>();
        let method = BdfMethod::<LS>::new();
        let t_eval = [0.5, 1.0];
        let mut solver = method.solver_vjp2(&problem).unwrap();
        let (ys, dys, tape) = solver.solve_dense_vjp2_fwd(&t_eval).unwrap();
        solver.solve_dense_vjp2_bkwd(&tape, &ys, &dys).unwrap();
        assert_solver_error!(
            solver.solve_dense_vjp2_bkwd(&tape, &ys, &ys),
            OdeSolverError::Other(e) if e.contains("d2gdu_eval should have")
        );
        // the tape of a first-order solve
        let mut solver = method.solver_vjp2(&problem).unwrap();
        let (_, tape) = solver.solve_dense_vjp_fwd(&t_eval).unwrap();
        assert_solver_error!(
            solver.solve_dense_vjp2_bkwd(&tape, &ys, &dys),
            OdeSolverError::Other(e) if e.contains("solve_dense_vjp2_fwd")
        );
    }

    #[test]
    fn staged_misuse() {
        let method = ExplicitRkMethod::tsit45();
        let problem = logistic::<LogisticReset, M>();
        let mut solver = method.solver_vjp2(&problem).unwrap();
        let (ys, dys, tape) = solver.solve_dense_vjp2_fwd(&LOGISTIC_T_EVAL).unwrap();
        let mut pass = VjpPass2::new(&problem, &tape, &ys, &dys).unwrap();
        solver.solve_dense_vjp2_bkwd_segment(&mut pass).unwrap();
        assert_solver_error!(
            pass.into_derivatives(),
            OdeSolverError::Other(e) if e.contains("not pulled back")
        );
        let mut pass = VjpPass2::new(&problem, &tape, &ys, &dys).unwrap();
        while pass.next_segment().is_some() {
            solver.solve_dense_vjp2_bkwd_segment(&mut pass).unwrap();
        }
        assert_solver_error!(
            solver.solve_dense_vjp2_bkwd_segment(&mut pass),
            OdeSolverError::Other(e) if e.contains("no segment")
        );

        let new_soln = || Solution::new_dense(LOGISTIC_T_EVAL.to_vec()).unwrap();
        // a reset applied by the caller: of the state, and also of the sensitivities
        for with_sens in [false, true] {
            let mut soln = new_soln();
            let solver = method.solver_vjp2(&problem).unwrap();
            let mut tape = DenseVjpTape::new(&solver);
            let mut solver = solver.solve_soln_vjp2(&mut soln, &mut tape).unwrap();
            // no stage after the reset
            let ncols = tape.t_eval().len();
            let dgdu = M::zeros(1, ncols, *ys.context());
            let d2gdu = M::zeros(1, ncols, *dys.context());
            assert_solver_error!(
                VjpPass2::new(&problem, &tape, &dgdu, &d2gdu),
                OdeSolverError::Other(e) if e.contains("did not continue")
            );
            if with_sens {
                solver.apply_reset_with_sens(0).unwrap();
            } else {
                solver.apply_reset().unwrap();
            }
            assert_solver_error!(
                solver.solve_soln_vjp2(&mut soln, &mut tape),
                OdeSolverError::Other(e) if e.contains("do not apply it")
            );
        }

        // stages of both orders
        let stage = |second_order: bool| {
            let mut soln = new_soln();
            let solver = method.solver_vjp2(&problem).unwrap();
            let mut tape = DenseVjpTape::new(&solver);
            let solver = if second_order {
                solver.solve_soln_vjp2(&mut soln, &mut tape).unwrap()
            } else {
                solver.solve_soln_vjp(&mut soln, &mut tape).unwrap()
            };
            (soln, tape, solver)
        };
        let (mut soln, mut tape, solver) = stage(true);
        assert_solver_error!(
            solver.solve_soln_vjp(&mut soln, &mut tape),
            OdeSolverError::Other(e) if e.contains("of both")
        );
        let (mut soln, mut tape, solver) = stage(false);
        assert_solver_error!(
            solver.solve_soln_vjp2(&mut soln, &mut tape),
            OdeSolverError::Other(e) if e.contains("of both")
        );

        let solver = method.solver_vjp2(&problem).unwrap();
        let mut tape = DenseVjpTape::new(&solver);
        assert_solver_error!(
            solver.solve_soln_vjp2(&mut Solution::new(1.0), &mut tape),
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
        Method: OdeMethodVjp2<ModelEqn<D, M>>,
    {
        let mut solver = method.solver_vjp2(problem).unwrap();
        let (ys, dys, tape) = solver.solve_dense_vjp2_fwd(&LOGISTIC_T_EVAL).unwrap();
        solver.solve_dense_vjp2_bkwd(&tape, &ys, &dys).unwrap();
        solver.get_statistics().clone()
    }

    #[test]
    fn logistic_solve() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            (logistic::<Logistic, M>(), ()), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         120        0     258       0     31      1      0      0     0    30     0     0     0     0
        tr_bdf2     511        0    3237       0     68      1      0      0     0    67     0     0     0     0
        esdirk34    115        0    1492       0     20      1      0      0     0    19     0     0     0     0
        tsit45       25        0       0       0      0      0      0      0     0     0     0     0     0     0
        "###);
    }

    #[test]
    fn logistic_resets() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            (logistic::<LogisticReset, M>(), ()), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         172       14     452       0     76      1      0      0    14    61     0     0     0     0
        tr_bdf2     657        1    4005       0     88      1      0      0     1    86     0     0     0     0
        esdirk34    116        0    1475       0     18      1      0      0     0    17     0     0     0     0
        tsit45       26        0       0       0      0      0      0      0     0     0     0     0     0     0
        "###);
    }

    #[test]
    fn logistic_resets_dae() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            (logistic::<LogisticDaeReset, M>(), ()), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         177       15     536       0     89      1      7      0    15    66     0     0     0     0
        tr_bdf2     466        0    5006       0     67      1      0      0     0    66     0     0     0     0
        esdirk34    105        0    1939       1     24      1      2      0     0    21     0     0     0     0
        "###);
    }
}
