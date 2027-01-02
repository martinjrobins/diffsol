//! Comparison of results with reference values, in the norm that the solver uses for its error
//! control ([Vector::assert_eq_norm]). `factor` is the error that is permitted, in tolerances.

use std::cell::Cell;

use diffsol::{
    ode_solver::problem::OdeSolverSolution, Context, DenseMatrix, NonLinearOp, OdeEquations,
    OdeEquationsImplicitSens, OdeSolverProblem, Op, Vector, VectorIndex, VectorView,
};
use num_traits::{FromPrimitive, ToPrimitive};

/// The error that is permitted, in tolerances. tr_bdf2 has its own value: its error is several
/// times that of the other solvers.
#[derive(Clone, Copy)]
pub struct Limit {
    pub tr_bdf2: f64,
    pub others: f64,
}

impl Limit {
    pub const fn new(tr_bdf2: f64, others: f64) -> Self {
        Self { tr_bdf2, others }
    }

    /// The limit at the last of `n` resets at one time, if each reset doubles the error.
    pub fn for_resets(self, n: usize) -> Self {
        Self::new(self.tr_bdf2 * n as f64, self.others * n as f64)
    }

    /// The value for the solver of the test.
    fn get(self) -> f64 {
        if IS_TR_BDF2.get() {
            self.tr_bdf2
        } else {
            self.others
        }
    }
}

impl From<f64> for Limit {
    fn from(limit: f64) -> Self {
        Self::new(limit, limit)
    }
}

thread_local! {
    /// The tests that do not use [SolverScope] have the limits of tr_bdf2.
    static IS_TR_BDF2: Cell<bool> = const { Cell::new(true) };
}

/// Selects the limits of a solver until it is dropped: tests can run one after the other on the
/// same thread.
pub struct SolverScope;

impl SolverScope {
    pub fn new(solver: &str) -> Self {
        IS_TR_BDF2.set(solver == "tr_bdf2");
        Self
    }
}

impl Drop for SolverScope {
    fn drop(&mut self) {
        IS_TR_BDF2.set(true);
    }
}

/// The error that is permitted by default.
pub const FACTOR: Limit = Limit::new(30.0, 10.0);

/// The entries of all the lanes of `v`, one lane after the other.
pub fn to_vec<V: Vector>(v: &V) -> Vec<f64> {
    v.clone_as_vec()
        .into_iter()
        .map(|x| x.to_f64().unwrap())
        .collect()
}

pub fn columns<M: DenseMatrix>(m: &M) -> Vec<M::V> {
    (0..m.ncols()).map(|j| m.column(j).into_owned()).collect()
}

/// A scalar that has no tolerance in the solver, such as the time of a root.
#[track_caller]
pub fn assert_close(what: &str, actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol * (1.0 + expected.abs()),
        "{what}: {actual} != {expected} (tolerance {tol:e})"
    );
}

fn assert_eq_norm<V: Vector>(
    what: &str,
    actual: &V,
    expected: &[f64],
    atol: &V,
    rtol: V::T,
    factor: impl Into<Limit>,
) {
    // the last line of the output of a failed test is the comparison that failed
    println!("{what}");
    let expected = expected.iter().map(|&x| V::T::from_f64(x).unwrap());
    let expected = V::from_vec(expected.collect(), actual.context().clone());
    assert_eq!(actual.len(), expected.len());
    actual.assert_eq_norm(
        &expected,
        atol,
        rtol,
        V::T::from_f64(factor.into().get()).unwrap(),
    );
}

/// Values with no tolerances of their own, with the relative tolerance and the first absolute
/// tolerance of the states.
pub fn assert_values<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    what: &str,
    actual: &[f64],
    expected: &[f64],
    factor: impl Into<Limit>,
) {
    let ctx = problem.context().clone_with_nbatch(1).unwrap();
    let actual = actual.iter().map(|&x| Eqn::T::from_f64(x).unwrap());
    let actual = Eqn::V::from_vec(actual.collect(), ctx.clone());
    let atol = Eqn::V::from_element(actual.len(), problem.atol.clone_as_vec()[0], ctx);
    assert_eq_norm(what, &actual, expected, &atol, problem.rtol, factor);
}

/// A state, or its derivative, with the tolerances of the states.
pub fn assert_state<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    what: &str,
    actual: &Eqn::V,
    expected: &[f64],
    factor: impl Into<Limit>,
) {
    assert_eq_norm(what, actual, expected, &problem.atol, problem.rtol, factor);
}

/// An output or its integral, with the tolerances of the output. If the problem has none, these
/// are the relative tolerance and the first absolute tolerance of the states.
pub fn assert_out<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    what: &str,
    actual: &Eqn::V,
    expected: &[f64],
    factor: impl Into<Limit>,
) {
    let (atol, rtol) = match (&problem.out_atol, problem.out_rtol) {
        (Some(atol), Some(rtol)) => (atol.clone(), rtol),
        _ => {
            let atol = problem.atol.clone_as_vec()[0];
            let atol = Eqn::V::from_element(actual.len(), atol, actual.context().clone());
            (atol, problem.rtol)
        }
    };
    assert_eq_norm(what, actual, expected, &atol, rtol, factor);
}

/// A column of the solution of `solve`: the integral of the output, the output, or the state.
pub fn assert_solution<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    what: &str,
    actual: &Eqn::V,
    expected: &[f64],
    factor: impl Into<Limit>,
) {
    if problem.integrate_out || problem.eqn.out().is_some() {
        assert_out(problem, what, actual, expected, factor);
    } else {
        assert_state(problem, what, actual, expected, factor);
    }
}

/// The channels of a vector of `nchannels` sensitivities, where channel `k` of the problem batch
/// `b` is the lane `b * nchannels + k`.
pub fn channels<V: Vector>(v: &V, nchannels: usize) -> Vec<V> {
    let nbatch = v.context().nbatch() / nchannels;
    let ctx = v.context().clone_with_nbatch(nbatch).unwrap();
    let channel = |k| {
        let lanes = (0..nbatch).map(|b| b * nchannels + k).collect();
        let mut channel = V::zeros(v.len(), ctx.clone());
        channel.gather_batches(v, &V::Index::from_vec(lanes, ctx.clone()));
        channel
    };
    (0..nchannels).map(channel).collect()
}

/// The sensitivity in direction `k` of a state or an output, with the tolerances of the
/// sensitivities. If the problem has none, these are the tolerances of the states. An output has
/// the absolute tolerance of the first state.
pub fn assert_sens<Eqn: OdeEquationsImplicitSens>(
    problem: &OdeSolverProblem<Eqn>,
    what: &str,
    k: usize,
    actual: &Eqn::V,
    expected: &[f64],
    factor: impl Into<Limit>,
) {
    let mut atol = match &problem.sens_atol {
        Some(atol) if atol.context().nbatch() > problem.context().nbatch() => {
            channels(atol, problem.nsens_directions()).swap_remove(k)
        }
        Some(atol) => atol.clone(),
        None => problem.atol.clone(),
    };
    if problem.eqn.out().is_some() {
        let first = atol.clone_as_vec()[0];
        atol = Eqn::V::from_element(actual.len(), first, actual.context().clone());
    }
    let rtol = problem.sens_rtol.unwrap_or(problem.rtol);
    let what = format!("{what}, direction {k}");
    assert_eq_norm(&what, actual, expected, &atol, rtol, factor);
}

/// The gradient of loss `k`, with the tolerances of the gradients. If the problem has none, these
/// are the relative tolerance and the first absolute tolerance of the states.
pub fn assert_gradient<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    what: &str,
    k: usize,
    actual: &Eqn::V,
    expected: &[f64],
    factor: impl Into<Limit>,
) {
    let atol = problem.param_atol.clone().unwrap_or_else(|| {
        let first = problem.atol.clone_as_vec()[0];
        Eqn::V::from_element(actual.len(), first, actual.context().clone())
    });
    let rtol = problem.param_rtol.unwrap_or(problem.rtol);
    let what = format!("{what}, loss {k}");
    assert_eq_norm(&what, actual, expected, &atol, rtol, factor);
}

/// [assert_gradient] for all the losses.
pub fn assert_gradients<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    what: &str,
    actual: &[Eqn::V],
    expected: &[Vec<f64>],
    factor: impl Into<Limit>,
) {
    let factor = factor.into();
    assert_eq!(actual.len(), expected.len(), "{what}");
    for (k, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_gradient(problem, what, k, actual, expected, factor);
    }
}

/// The state `y`, or its output if the problem has an output function, and the point `index` of
/// the reference solution of the model.
pub fn assert_matches_reference<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    soln: &OdeSolverSolution<Eqn::V>,
    y: &Eqn::V,
    index: usize,
    factor: impl Into<Limit>,
) {
    let point = &soln.solution_points[index];
    println!("t = {}", point.t);
    let factor = Eqn::T::from_f64(factor.into().get()).unwrap();
    // the tolerances of the problem are those of the state, not of the output
    match problem.eqn.out() {
        Some(out) => {
            out.call(y, point.t)
                .assert_eq_norm(&point.state, &soln.atol, soln.rtol, factor)
        }
        None => y.assert_eq_norm(&point.state, &problem.atol, problem.rtol, factor),
    }
}

/// `result` is an error of the given kind.
macro_rules! assert_solver_error {
    ($result:expr, $pattern:pat $(if $guard:expr)?) => {
        match $result {
            Err(diffsol::DiffsolError::OdeSolverError($pattern)) $(if $guard)? => {}
            Err(e) => panic!("unexpected error: {e}"),
            Ok(_) => panic!("expected an error"),
        }
    };
}
pub(crate) use assert_solver_error;
