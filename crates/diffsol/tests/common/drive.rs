//! Ways to run a solver.

use std::cmp::Ordering;

use diffsol::{
    Context, OdeEquations, OdeSolverMethod, OdeSolverProblem, OdeSolverState, OdeSolverStopReason,
    Vector,
};

/// Step to the stop time `t`. Panics if there is a root before it.
#[track_caller]
pub fn step_to<'a, Eqn, S>(solver: &mut S, t: Eqn::T)
where
    Eqn: OdeEquations + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    solver.set_stop_time(t).unwrap();
    loop {
        match solver.step().unwrap() {
            OdeSolverStopReason::InternalTimestep => {}
            OdeSolverStopReason::TstopReached => break,
            OdeSolverStopReason::RootFound(t, i) => panic!("unexpected root {i} at t = {t}"),
        }
    }
}

/// Step with no stop time until there is a root, and return its time and index. The state is at
/// the end of the step.
#[track_caller]
pub fn step_to_root<'a, Eqn, S>(solver: &mut S) -> (Eqn::T, usize)
where
    Eqn: OdeEquations + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    loop {
        match solver.step().unwrap() {
            OdeSolverStopReason::InternalTimestep => {}
            OdeSolverStopReason::TstopReached => panic!("stop time before a root"),
            OdeSolverStopReason::RootFound(t, i) => return (t, i),
        }
    }
}

/// Step with no stop time until the solver is at or after `t`, forwards or backwards in time.
#[track_caller]
pub fn step_past<'a, Eqn, S>(solver: &mut S, t: Eqn::T)
where
    Eqn: OdeEquations + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    use num_traits::Signed;
    while solver.state().t.abs() < t.abs() {
        let reason = solver.step().unwrap();
        assert_eq!(reason, OdeSolverStopReason::InternalTimestep);
    }
}

/// Set the directions of the sensitivities: `seed[b][direction][param]`, flat. With no `seed`, the
/// directions do not change.
pub fn set_seed<Eqn: OdeEquations<T = f64>>(problem: &mut OdeSolverProblem<Eqn>, seed: &[f64]) {
    if seed.is_empty() {
        return;
    }
    let ctx = problem.context();
    let ndirections = seed.len() / (ctx.nbatch() * problem.eqn.nparams());
    let ctx = ctx.clone_with_nbatch(ctx.nbatch() * ndirections).unwrap();
    problem.sens_seed = Some(Eqn::V::from_vec(seed.to_vec(), ctx));
}

/// The final time of the solves of the step tests.
pub const T_FINAL: f64 = 5.0;
/// The fraction of a step at which its interpolant is differentiated.
pub const THETA: f64 = 0.37;

/// Zeros like `end`, with `y` and `dy` set.
pub fn cotangent<V: Vector<T = f64>, S: OdeSolverState<V>>(end: &S, y: &V, dy: &V) -> S {
    let nlanes = y.context().nbatch() / end.as_ref().y.context().nbatch();
    let mut cotangent = end.zeros_like_with_directions(nlanes).unwrap();
    cotangent.as_mut().y.copy_from(y);
    cotangent.as_mut().dy.copy_from(dy);
    cotangent
}

/// The time of the first root, the middle of the time from it to the end of its step, and that end.
pub fn times_near_first_root<'a, Eqn, S>(mut solver: S) -> [f64; 3]
where
    Eqn: OdeEquations<T = f64> + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    solver.set_stop_time(1.7).unwrap();
    let (tau, _) = step_to_root(&mut solver);
    let step_end = solver.state().t;
    assert!(step_end > tau);
    [tau, 0.5 * (tau + step_end), step_end]
}

/// The stop time of a dense solve from `t = 0` with the last time `last`: the end of the window of a root there.
pub fn dense_stop_time(last: f64) -> f64 {
    last + f64::EPSILON.sqrt() * last
}

/// Last times that are at the first root within the roundoff. The last time changes the steps and
/// so the root: bisect with whether a solve ends before, at or after the root, and then try the
/// times a few ulps around the result. `solver` makes a new solver, and `stop_time(last)` is the
/// stop time of a solve with the last time `last`.
pub fn last_times_at_root<'a, Eqn, S>(
    solver: impl Fn() -> S,
    stop_time: impl Fn(f64) -> f64,
) -> Vec<f64>
where
    Eqn: OdeEquations<T = f64> + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    let end = |last: f64| {
        let mut solver = solver();
        solver.set_stop_time(stop_time(last)).unwrap();
        loop {
            match solver.step().unwrap() {
                OdeSolverStopReason::RootFound(t, _) if (t - last).abs() < 1e-14 => {
                    break Ordering::Equal
                }
                OdeSolverStopReason::RootFound(t, _) if t > last => break Ordering::Less,
                OdeSolverStopReason::RootFound(..) => break Ordering::Greater,
                OdeSolverStopReason::TstopReached => break Ordering::Less,
                OdeSolverStopReason::InternalTimestep => {}
            }
        }
    };
    let (mut before, mut after) = (0.3, 1.7);
    let last = loop {
        let last = 0.5 * (before + after);
        assert!(before < last && last < after, "no last time at the root");
        match end(last) {
            Ordering::Less => before = last,
            Ordering::Equal => break last,
            Ordering::Greater => after = last,
        }
    };
    (-20..20)
        .map(|i| last * (1.0 + f64::from(i) * f64::EPSILON))
        .filter(|&last| end(last) == Ordering::Equal)
        .collect()
}
