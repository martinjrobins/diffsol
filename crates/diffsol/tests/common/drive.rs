//! Ways to run a solver.

use std::cmp::Ordering;

use diffsol::{
    Context, OdeEquations, OdeSolverMethod, OdeSolverProblem, OdeSolverStopReason, Vector,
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

/// Set the directions of the sensitivities: `seed[b][direction][param]`, flat.
pub fn set_seed<Eqn: OdeEquations<T = f64>>(
    problem: &mut OdeSolverProblem<Eqn>,
    seed: &[f64],
    ndirections: usize,
) {
    let ctx = problem.context();
    let ctx = ctx.clone_with_nbatch(ctx.nbatch() * ndirections).unwrap();
    problem.sens_seed = Some(Eqn::V::from_vec(seed.to_vec(), ctx));
}

/// Last times that are at the first root within the roundoff. The last time changes the steps and
/// so the root: bisect with whether a solve ends before, at or after the root, and then try the
/// times a few ulps around the result. `solver` makes a new solver.
pub fn last_times_at_root<'a, Eqn, S>(solver: impl Fn() -> S) -> Vec<f64>
where
    Eqn: OdeEquations<T = f64> + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    let end = |last: f64| {
        let mut solver = solver();
        solver.set_stop_time(last).unwrap();
        loop {
            match solver.step().unwrap() {
                OdeSolverStopReason::RootFound(t, _) if t == last => break Ordering::Equal,
                OdeSolverStopReason::RootFound(..) => break Ordering::Greater,
                OdeSolverStopReason::TstopReached => break Ordering::Less,
                OdeSolverStopReason::InternalTimestep => {}
            }
        }
    };
    let (mut before, mut after) = (0.3, 2.1);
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
