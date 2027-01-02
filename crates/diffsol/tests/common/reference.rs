//! Reference solutions, and their derivatives with respect to the parameters by finite
//! differences.

use std::{
    any::{type_name, Any},
    collections::HashMap,
    sync::{Arc, LazyLock, Mutex, OnceLock},
};

use diffsol::{
    ode_equations::test_models::hessian_models::{HessModel, Logistic, LogisticReset, TimeReset},
    Context, DefaultDenseMatrix, DefaultSolver, OdeEquations, OdeEquationsImplicit,
    OdeEquationsImplicitSens, OdeMethod, OdeMethodSens, OdeSolverMethod, OdeSolverProblem, Op,
    SdirkMethod, SensitivitiesOdeSolverMethod, VectorRef,
};

use diffsol_la::MatrixRef;

use super::{columns, to_vec};

/// The value of `compute`, which runs one time for each `key`. The tests of all the solvers and
/// backends use it for the reference solutions that take a long time.
pub fn shared<T: Clone + Send + Sync + 'static>(key: String, compute: impl FnOnce() -> T) -> T {
    type Value = Arc<OnceLock<Box<dyn Any + Send + Sync>>>;
    static VALUES: LazyLock<Mutex<HashMap<String, Value>>> = LazyLock::new(Mutex::default);
    let value = VALUES.lock().unwrap().entry(key).or_default().clone();
    let value = value.get_or_init(|| Box::new(compute()));
    value.downcast_ref::<T>().unwrap().clone()
}

/// `p + e dir`
pub fn shift(p: &[f64], dir: &[f64], e: f64) -> Vec<f64> {
    p.iter().zip(dir).map(|(p, d)| p + e * d).collect()
}

/// The unit vector `k` of length `n`.
pub fn unit(n: usize, k: usize) -> Vec<f64> {
    (0..n).map(|i| f64::from(u8::from(i == k))).collect()
}

/// The derivative of `f` at `p` along `dir`, by central differences.
pub fn derivative(
    mut f: impl FnMut(&[f64]) -> Vec<f64>,
    p: &[f64],
    dir: &[f64],
    h: f64,
) -> Vec<f64> {
    let (plus, minus) = (f(&shift(p, dir, h)), f(&shift(p, dir, -h)));
    let difference = plus.iter().zip(&minus).map(|(a, b)| (a - b) / (2.0 * h));
    difference.collect()
}

/// The gradient of `f` at `p`, by central differences.
pub fn gradient(mut f: impl FnMut(&[f64]) -> f64, p: &[f64]) -> Vec<f64> {
    (0..p.len())
        .flat_map(|k| derivative(|p| vec![f(p)], p, &unit(p.len(), k), 1e-5))
        .collect()
}

/// One step of Richardson extrapolation of the central differences `difference(h)`.
fn extrapolate(mut difference: impl FnMut(f64) -> Vec<f64>, h: f64) -> Vec<f64> {
    let (coarse, fine) = (difference(h), difference(0.5 * h));
    let extrapolated = fine.iter().zip(&coarse).map(|(f, c)| (4.0 * f - c) / 3.0);
    extrapolated.collect()
}

/// As [derivative], for an `f` that solves the model. The extrapolation permits a large `h`, so the
/// error of the solves has a small effect.
pub fn derivative_of_solve(
    mut f: impl FnMut(&[f64]) -> Vec<f64>,
    p: &[f64],
    dir: &[f64],
) -> Vec<f64> {
    extrapolate(|h| derivative(&mut f, p, dir, h), 1e-3)
}

/// The second derivative of `f` at `p` along `dir1` and `dir2`, by central differences with
/// extrapolation: the higher derivatives through the resets are large.
pub fn second_derivative(
    f: impl Fn(&[f64]) -> Vec<f64>,
    p: &[f64],
    dir1: &[f64],
    dir2: &[f64],
    h: f64,
) -> Vec<f64> {
    extrapolate(
        |h| derivative(|p| derivative(&f, p, dir1, h), p, dir2, h),
        h,
    )
}

/// The parameters of the [LogisticReset] models. Their resets are at t = 0.605, 1.222 and 1.827.
/// The derivatives of the time of the third reset are very large (`d²x/dy0²` goes from -4 to 1049),
/// so the tests of the errors stop before it.
pub const LOGISTIC_P: [f64; 3] = [2.0, 2.0, 1.0];
/// Times between the resets.
pub const LOGISTIC_T_EVAL: [f64; 4] = [0.3, 0.9, 1.5, 1.7];
/// Times for the models that stop at the root, t = 0.605, before the last time.
pub const STOP_T_EVAL: [f64; 3] = [0.2, 0.4, 2.0];

/// `D` stops at its first root.
pub fn stops_at_root<D: HessModel>() -> bool {
    D::NROOT > 0 && !D::HAS_RESET
}

/// The times of a dense solve of `D`.
pub fn logistic_t_eval<D: HessModel>() -> &'static [f64] {
    if stops_at_root::<D>() {
        &STOP_T_EVAL
    } else {
        &LOGISTIC_T_EVAL
    }
}

/// The first root of [LogisticReset] before `t_max`, and the state there, for a solution that is
/// `x0` at `t0`.
fn logistic_root(p: &[f64], t0: f64, x0: f64, t_max: f64) -> Option<(f64, f64)> {
    let start = [p[0], p[1], x0];
    let x = |t: f64| Logistic::solution(&start, t - t0);
    let root = |t: f64| {
        let mut g = [0.0];
        LogisticReset::root(&[x(t)], p, t, &mut g);
        g[0]
    };
    // the first sign change, then bisection
    let dt = 1e-2;
    let mut lo = t0;
    while lo < t_max && root(lo) * root(lo + dt) > 0.0 {
        lo += dt;
    }
    let mut hi = lo + dt;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if root(lo) * root(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (hi < t_max).then(|| (hi, x(hi)))
}

/// The state, or the output if there is one, of the model `D` for the solution `x` of [Logistic].
fn logistic_solution<D: HessModel>(p: &[f64], x: f64) -> Vec<f64> {
    let state = if D::N == 2 {
        vec![x, x * x / p[1]]
    } else {
        vec![x]
    };
    if D::NOUT == 0 {
        return state;
    }
    let mut out = vec![0.0; D::NOUT];
    D::out(&state, p, &mut out);
    out
}

/// The state after the reset of [LogisticReset] at `t_root`, with the state `x` before it.
fn logistic_reset(p: &[f64], t_root: f64, x: f64) -> f64 {
    let mut reset = [0.0];
    LogisticReset::reset(&[x], p, t_root, &mut reset);
    reset[0]
}

/// The parts of the solution of the model `D` to `t`: the start, the state there, and the end. A
/// model with a root and no reset ends at the root.
fn logistic_segments<D: HessModel>(p: &[f64], t: f64) -> Vec<(f64, f64, f64)> {
    let mut segments = Vec::new();
    let (mut t0, mut x0) = (0.0, p[2]);
    while let Some((t_root, x)) = logistic_root(p, t0, x0, t).filter(|_| D::NROOT > 0) {
        segments.push((t0, x0, t_root));
        if !D::HAS_RESET {
            return segments;
        }
        (t0, x0) = (t_root, logistic_reset(p, t_root, x));
    }
    segments.push((t0, x0, t));
    segments
}

/// The solution at `t` of the model `D`: [Logistic], or one of the models with the root and the
/// reset of [LogisticReset], for `p = (r, k, y0)`. `t` must not be at a reset. With no reset, the
/// solution does not change after the root.
pub fn logistic_at<D: HessModel>(p: &[f64], t: f64) -> Vec<f64> {
    let (t0, x0, t1) = logistic_segments::<D>(p, t).pop().unwrap();
    let x = Logistic::solution(&[p[0], p[1], x0], t1 - t0);
    logistic_solution::<D>(p, x)
}

/// The solution of `D` after a reset at `t_root`, with the state `x` before it. `t` can be before
/// `t_root`, for the derivatives at a fixed time near a reset whose time changes.
fn logistic_from_reset<D: HessModel>(p: &[f64], (t_root, x): (f64, f64), t: f64) -> Vec<f64> {
    let x0 = logistic_reset(p, t_root, x);
    let x = Logistic::solution(&[p[0], p[1], x0], t - t_root);
    logistic_solution::<D>(p, x)
}

/// As [logistic_at], for a time at the first reset: the solution after it.
pub fn logistic_after_reset<D: HessModel>(p: &[f64], t: f64) -> Vec<f64> {
    let event = logistic_root(p, 0.0, p[2], 10.0).unwrap();
    logistic_from_reset::<D>(p, event, t)
}

/// The solution of [TimeReset] at `t`. The solution at the time of the reset is that after it.
pub fn time_reset_at<const N: usize>(p: &[f64], t: f64) -> Vec<f64> {
    if t < 1.0 {
        logistic_solution::<TimeReset<N>>(p, Logistic::solution(&p[..3], t))
    } else {
        let x = Logistic::solution(&p[..3], 1.0);
        let x = (1..N).fold(x, |x, _| logistic_reset(p, 1.0, x));
        logistic_from_reset::<TimeReset<N>>(p, (1.0, x), t)
    }
}

/// The integral of [logistic_at] from 0 to `t`, by Simpson's rule.
pub fn logistic_integral<D: HessModel>(p: &[f64], t: f64) -> Vec<f64> {
    const N: usize = 200;
    let mut integral = vec![0.0; logistic_solution::<D>(p, p[2]).len()];
    for (t0, x0, t1) in logistic_segments::<D>(p, t) {
        let h = (t1 - t0) / N as f64;
        for i in 0..=N {
            let weight = match i {
                0 | N => 1.0,
                _ if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            let x = Logistic::solution(&[p[0], p[1], x0], i as f64 * h);
            for (integral, y) in integral.iter_mut().zip(logistic_solution::<D>(p, x)) {
                *integral += weight * h / 3.0 * y;
            }
        }
    }
    integral
}

/// The time of the first root of `D`, and its solution there.
pub fn logistic_stop<D: HessModel>(p: &[f64]) -> (f64, Vec<f64>) {
    let (t, x) = logistic_root(p, 0.0, p[2], 10.0).unwrap();
    (t, logistic_solution::<D>(p, x))
}

/// The columns of a dense solve of `D` that stops at the root: [logistic_at], and then the solution
/// at the root, whose time is not fixed.
pub fn logistic_to_stop<D: HessModel>(p: &[f64], t: f64) -> Vec<f64> {
    if t < logistic_stop::<D>(&LOGISTIC_P).0 - 1e-3 {
        logistic_at::<D>(p, t)
    } else {
        logistic_stop::<D>(p).1
    }
}

/// The columns of a dense solve of `D` with a time at the first reset: [logistic_at], and the
/// solution after the reset at `t_reset`.
pub fn logistic_with_time_at_reset<D: HessModel>(
    t_reset: f64,
) -> impl Fn(&[f64], f64) -> Vec<f64> + Copy {
    move |p, t| {
        if t == t_reset {
            logistic_after_reset::<D>(p, t)
        } else {
            logistic_at::<D>(p, t)
        }
    }
}

/// The solution of the exponential decay models, for `p = (k, y0)` or `p = (k)`: `y' = -k y`,
/// `y(0) = y0`, with `N` equal states.
pub fn decay<const N: usize>(p: &[f64], t: f64) -> Vec<f64> {
    let y0 = p.get(1).unwrap_or(&1.0);
    vec![y0 * (-p[0] * t).exp(); N]
}

/// The output `(y0 + 2 y1, 3 y0 + 4 y1)` of [decay].
pub fn decay_out(p: &[f64], t: f64) -> Vec<f64> {
    let y = decay::<1>(p, t)[0];
    vec![3.0 * y, 7.0 * y]
}

/// The integral of [decay_out].
pub fn decay_out_integral(p: &[f64], t: f64) -> Vec<f64> {
    let integral = (decay::<1>(p, 0.0)[0] - decay::<1>(p, t)[0]) / p[0];
    vec![3.0 * integral, 7.0 * integral]
}

/// The parameters of `problem`, for each lane.
pub fn params<Eqn: OdeEquations<T = f64>>(problem: &OdeSolverProblem<Eqn>) -> Vec<Vec<f64>> {
    let nparams = problem.eqn.nparams();
    let mut p = problem.context().vector_zeros(nparams);
    problem.eqn.get_params(&mut p);
    to_vec(&p).chunks(nparams).map(<[f64]>::to_vec).collect()
}

/// The directions of the sensitivities of `problem`, `[direction][lane][param]`: the seed, or each
/// parameter.
pub fn directions<Eqn: OdeEquations<T = f64>>(
    problem: &OdeSolverProblem<Eqn>,
) -> Vec<Vec<Vec<f64>>> {
    let (nparams, nbatch) = (problem.eqn.nparams(), problem.context().nbatch());
    let Some(seed) = &problem.sens_seed else {
        return (0..nparams)
            .map(|k| vec![unit(nparams, k); nbatch])
            .collect();
    };
    let seed = to_vec(seed);
    let seed: Vec<_> = seed.chunks(nparams).collect();
    let ndirections = seed.len() / nbatch;
    (0..ndirections)
        .map(|k| {
            (0..nbatch)
                .map(|b| seed[b * ndirections + k].to_vec())
                .collect()
        })
        .collect()
}

/// `exact(p)`, for all the lanes of `problem`.
pub fn all_lanes<Eqn: OdeEquations<T = f64>>(
    problem: &OdeSolverProblem<Eqn>,
    exact: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    params(problem).iter().flat_map(|p| exact(p)).collect()
}

/// The derivative of `exact(p)` along each direction of the sensitivities of `problem`, for all
/// the lanes.
pub fn sensitivities_of<Eqn: OdeEquations<T = f64>>(
    problem: &OdeSolverProblem<Eqn>,
    exact: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<Vec<f64>> {
    let p = params(problem);
    let directions = directions(problem);
    let lanes = directions.iter().map(|lanes| {
        let lanes = p.iter().zip(lanes);
        lanes
            .flat_map(|(p, dir)| derivative(&exact, p, dir, 1e-5))
            .collect()
    });
    lanes.collect()
}

/// The second derivative of `exact(p)` for each pair of the second-order sensitivities of
/// `problem`, for all the lanes.
pub fn second_order_sensitivities_of<Eqn: OdeEquations<T = f64>>(
    problem: &OdeSolverProblem<Eqn>,
    exact: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<Vec<f64>> {
    let p = params(problem);
    let directions = directions(problem);
    let pairs = problem.sens2_pairs().into_iter().map(|(k, l)| {
        let lanes = p.iter().zip(directions[k].iter().zip(&directions[l]));
        lanes
            .flat_map(|(p, (dir1, dir2))| second_derivative(&exact, p, dir1, dir2, 2e-4))
            .collect()
    });
    pairs.collect()
}

/// The derivatives of the solution at `t_eval` with respect to parameter `k`, multiplied by that
/// parameter, for all the lanes: `[time][state]`. These are central differences of accurate
/// ESDIRK34 solves, because the steps of BDF are not smooth in the parameters.
pub fn relative_derivative_of_solve<Eqn>(
    problem: &mut OdeSolverProblem<Eqn>,
    k: usize,
    t_eval: &[f64],
) -> Vec<Vec<f64>>
where
    Eqn: OdeEquationsImplicit<T = f64, V: DefaultDenseMatrix, M: DefaultSolver>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    let derivative = relative_derivative(problem, k, t_eval, "solution", |problem| {
        let method = SdirkMethod::<<Eqn::M as DefaultSolver>::LS, _>::esdirk34();
        let (ys, _) = method.solver(problem).unwrap().solve_dense(t_eval).unwrap();
        columns(&ys).iter().flat_map(to_vec).collect()
    });
    let n = derivative.len() / t_eval.len();
    derivative.chunks(n).map(<[f64]>::to_vec).collect()
}

/// As [relative_derivative_of_solve], for the second derivatives, multiplied by both parameters:
/// `[j][time][state]` for the parameters `j` and `k` of a problem with one lane. These are
/// differences of the first-order sensitivities, which have tests of their own.
pub fn relative_derivative_of_sensitivities<Eqn>(
    problem: &mut OdeSolverProblem<Eqn>,
    k: usize,
    t_eval: &[f64],
) -> Vec<Vec<Vec<f64>>>
where
    Eqn: OdeEquationsImplicitSens<T = f64, V: DefaultDenseMatrix, M: DefaultSolver>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    let p = params(problem).concat();
    let derivative = relative_derivative(problem, k, t_eval, "sensitivities", |problem| {
        let method = SdirkMethod::<<Eqn::M as DefaultSolver>::LS, _>::esdirk34();
        let mut solver = method.solver_sens(problem).unwrap();
        let (_, sens, _) = solver.solve_dense_sensitivities(t_eval).unwrap();
        let scaled = sens.iter().zip(&p).flat_map(|(sens, p)| {
            let values = columns(sens).into_iter().flat_map(|s| to_vec(&s));
            values.map(move |s| s * p)
        });
        scaled.collect()
    });
    let n = derivative.len() / t_eval.len() / p.len();
    let columns: Vec<_> = derivative.chunks(n).map(<[f64]>::to_vec).collect();
    columns.chunks(t_eval.len()).map(<[_]>::to_vec).collect()
}

/// The derivative of `solve(problem)` with respect to parameter `k` of each lane, multiplied by
/// that parameter, for accurate solves. `solve` gives `what` at `t_eval`.
fn relative_derivative<Eqn: OdeEquations<T = f64>>(
    problem: &mut OdeSolverProblem<Eqn>,
    k: usize,
    t_eval: &[f64],
    what: &str,
    solve: impl Fn(&OdeSolverProblem<Eqn>) -> Vec<f64>,
) -> Vec<f64> {
    let lanes = params(problem);
    let dir: Vec<f64> = lanes
        .iter()
        .flat_map(|p| unit(p.len(), k).into_iter().zip(p).map(|(d, p)| d * p))
        .collect();
    let p = lanes.concat();
    let (rtol, atol) = (problem.rtol, problem.atol.clone());
    let key = format!(
        "{what} {k} {t_eval:?} {} {} {p:?} {rtol} {:?} {:?} {:?}",
        type_name::<Eqn>(),
        problem.eqn.mass().is_some(),
        to_vec(&atol),
        problem.sens_rtol,
        problem.sens_atol.as_ref().map(to_vec),
    );
    problem.rtol = 1e-10;
    problem.atol *= diffsol::scale(1e-10 / rtol);
    let mut at = |q: &[f64]| {
        let q = problem.context().vector_from_vec(q.to_vec());
        problem.eqn_mut().set_params(&q);
        solve(problem)
    };
    // a smaller step makes the error of the solves dominate the differences
    let derivative = shared(key, || derivative(&mut at, &p, &dir, 1e-3));
    let p = problem.context().vector_from_vec(p);
    problem.eqn_mut().set_params(&p);
    (problem.rtol, problem.atol) = (rtol, atol);
    derivative
}
