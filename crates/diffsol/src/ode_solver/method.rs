use std::{cell::Ref, marker::PhantomData};

use num_traits::{abs, One, Zero};

use diffsol_la::error::LaError;

use crate::{
    error::{DiffsolError, OdeSolverError},
    ode_equations::OdeEquationsImplicitSens,
    ode_solver::sensitivities_reset::RESET_NEEDS_SENS2,
    ode_solver::solution::{SolutionMode, INITIAL_NCOLS},
    ode_solver_error,
    scalar::Scalar,
    AugmentedOdeEquations, Checkpointing, CheckpointingPath, Context, DefaultDenseMatrix,
    DenseMatrix, HermiteInterpolator, LinearSolver, MatrixCommon, NonLinearOp, OdeEquations,
    OdeSolverConfig, OdeSolverProblem, OdeSolverState, Op, SegmentEnd, SegmentStart, Solution,
    StateRef, StateRefMut, Vector, VectorViewMut,
};
#[derive(Debug, PartialEq, Clone, Copy)]
pub enum OdeSolverStopReason<T: Scalar> {
    InternalTimestep,
    RootFound(T, usize),
    TstopReached,
}

/// The roundoff tolerance to find if the time of a solver is at `tstop`, for a step size `h`.
/// The tolerance uses `tstop` and not the time of the solver, so it is the same before and after
/// a step.
pub(crate) fn tstop_roundoff<T: Scalar>(tstop: T, h: T) -> T {
    T::from_f64(100.0).unwrap() * T::EPSILON * (abs(tstop) + abs(h))
}

/// True if `t` is at `tstop` within the roundoff. An error if `tstop` is before `t`, in the
/// direction of the step size `h`.
pub(crate) fn at_stop_time<T: Scalar>(t: T, h: T, tstop: T) -> Result<bool, DiffsolError> {
    let troundoff = tstop_roundoff(tstop, h);
    if abs(t - tstop) <= troundoff {
        return Ok(true);
    }
    if (h > T::zero() && tstop < t - troundoff) || (h < T::zero() && tstop > t + troundoff) {
        return Err(DiffsolError::from(
            OdeSolverError::StopTimeBeforeCurrentTime {
                stop_time: tstop.to_f64().unwrap(),
                state_time: t.to_f64().unwrap(),
            },
        ));
    }
    Ok(false)
}

/// `tstop`, if the root `t_root` of a step is within the roundoff of it. The solver then moves the root
/// and its own time to `tstop`, as [OdeSolverMethod::set_stop_time] does not accept a stop time so near.
pub(crate) fn root_at_tstop<T: Scalar>(t_root: T, tstop: Option<T>, h: T) -> Option<T> {
    tstop.filter(|tstop| abs(t_root - *tstop) <= tstop_roundoff(*tstop, h))
}

/// The half-width of the window around the time of a root in which an output time is at the root, for
/// a problem with the initial time `t0`. The time of a root has the error of the root finder, and that
/// of a time that the model integrates as a state from `t0`.
fn root_window<T: Scalar>(t_root: T, t0: T) -> T {
    T::EPSILON.sqrt() * abs(t_root).max(abs(t0))
}

/// True if the output at `t_eval` does not include the event at `t_root`. The output at a time
/// includes the event at that time, so an output time within [root_window] of the root gets the
/// values after the reset (or those of the stop column, if there is no reset).
///
/// All the forward and backward passes must use this function and [after_root], so that an output
/// and its derivatives are on the same side of a reset.
pub(crate) fn before_root<T: Scalar>(t_eval: T, t_root: T, t0: T) -> bool {
    t_eval < t_root - root_window(t_root, t0)
}

/// True if `t_eval` is after the window of the root at `t_root`, see [before_root].
pub(crate) fn after_root<T: Scalar>(t_eval: T, t_root: T, t0: T) -> bool {
    t_eval > t_root + root_window(t_root, t0)
}

/// Set the stop time `tstop`. Returns `false` if the solver is already there.
pub(crate) fn continue_to<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    s: &mut S,
    tstop: Eqn::T,
) -> Result<bool, DiffsolError> {
    match s.set_stop_time(tstop) {
        Ok(()) => Ok(true),
        Err(DiffsolError::OdeSolverError(OdeSolverError::StopTimeAtCurrentTime)) => Ok(false),
        Err(e) => Err(e),
    }
}

/// The number of columns of `t_eval` that a dense solve writes before the event at `t_root`. With no
/// reset, the next column is the stop column: the last one at the root that is not after it, or the
/// first one at or after the root.
pub(crate) fn columns_before_event<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    t_eval: &[Eqn::T],
    t_root: Eqn::T,
) -> usize {
    let before = t_eval.partition_point(|&t| before_root(t, t_root, problem.t0));
    if problem.eqn.reset().is_some() {
        return before;
    }
    let reached = t_eval.partition_point(|&t| t <= t_root);
    before.max(reached.saturating_sub(1))
}

/// An error if `t_eval` is not in increasing order, or starts before the time of the solver. The time
/// of the solver can be after the first time by no more than the window of a root: the last solve
/// ended at a root just after its last time.
pub(crate) fn check_t_eval<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    s: &S,
    t_eval: &[Eqn::T],
) -> Result<(), DiffsolError> {
    let (t, t0) = (s.state().t, s.problem().t0);
    if t_eval
        .windows(2)
        .any(|w| w[0] > w[1] || before_root(w[0], t, t0))
    {
        return Err(ode_solver_error!(InvalidTEval));
    }
    Ok(())
}

/// The end of the window of a root at `t_last`: a dense solve with this last time includes the events
/// up to this time.
pub(crate) fn window_end<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    t_last: Eqn::T,
) -> Eqn::T {
    t_last + root_window(t_last, problem.t0)
}

/// The solver is at the last time `t_last`, or `after_event` near it: if a root changes sign before
/// [window_end], set the stop time to this and return the current state, else return `None`. This
/// uses the derivative of the state, and so takes no step if there is no event.
pub(crate) fn search_after_last<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    s: &mut S,
    t_last: Eqn::T,
    after_event: bool,
) -> Result<Option<S::State>, DiffsolError> {
    let problem = s.problem();
    let Some(root) = problem.eqn.root() else {
        return Ok(None);
    };
    // (only `solve` can go backwards in time, and it has no window)
    if s.state().h < Eqn::T::zero() {
        return Ok(None);
    }
    let (state, tstop) = (s.state(), window_end(problem, t_last));
    if at_stop_time(state.t, state.h, tstop)? {
        return Ok(None);
    }
    let mut y = state.y.clone();
    let mut roots_at = |t: Eqn::T| {
        y.copy_from(state.y);
        y.axpy(t - state.t, state.dy, Eqn::T::one());
        let mut g = Eqn::V::zeros(root.nout(), root.context().clone());
        root.call_inplace(&y, t, &mut g);
        g.clone_as_vec()
    };
    // the root of the event can still be after its time by the roundoff
    let t_from = if after_event {
        state.t + tstop_roundoff(state.t, state.h)
    } else {
        state.t
    };
    let zero = Eqn::T::zero();
    // (a root that is zero at `t_from` was not found yet)
    let has_root = (roots_at(t_from).into_iter().zip(roots_at(tstop)))
        .any(|(g0, g1)| g0 * g1 <= zero && g0 != g1);
    if !has_root {
        return Ok(None);
    }
    let end = s.state_clone();
    match s.set_stop_time(tstop) {
        Ok(()) => Ok(Some(end)),
        Err(_) => {
            end_search(s, end);
            Ok(None)
        }
    }
}

/// Discard the steps of a search that found no root (see [search_after_last]): go back to the state
/// `end` from before it, with no stop time.
pub(crate) fn end_search<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    s: &mut S,
    end: S::State,
) {
    let t = end.as_ref().t;
    s.set_state(end);
    // a stop time at the current time is an error, and unsets the stop time
    let _ = s.set_stop_time(t);
}

/// Start a dense solve that does not start at a root: call `write` for each column of `t_eval` from
/// `col` that is just before the time of the solver (see [check_t_eval]), and set the stop time. An error if the solver is already at the last time or after it.
pub(crate) fn start_dense<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    s: &mut S,
    t_eval: &[Eqn::T],
    col: &mut usize,
    mut write: impl FnMut(&S, Eqn::T, usize) -> Result<(), DiffsolError>,
) -> Result<(), DiffsolError> {
    let (t, h, t0) = (s.state().t, s.state().h, s.problem().t0);
    let t_last = t_eval[t_eval.len() - 1];
    if at_stop_time(t, h, t_last)? {
        return Err(ode_solver_error!(StopTimeAtCurrentTime));
    }
    while t_eval[*col] < t && !before_root(t_eval[*col], t, t0) {
        write(s, t, *col)?;
        *col += 1;
    }
    s.set_stop_time(t_last)
}

/// Continue a dense solve from a root, after its reset: call `write` for each column of `t_eval` from
/// `col` that is at the root, and set the stop time. If this writes the last column, the solve ends
/// here, unless there can be another event in the window: the result is then the result
/// of [search_after_last].
pub(crate) fn resume_dense<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    s: &mut S,
    t_eval: &[Eqn::T],
    col: &mut usize,
    mut write: impl FnMut(&S, Eqn::T, usize) -> Result<(), DiffsolError>,
) -> Result<Option<S::State>, DiffsolError> {
    let (t, t0) = (s.state().t, s.problem().t0);
    while *col < t_eval.len() && !after_root(t_eval[*col], t, t0) {
        write(s, t, *col)?;
        *col += 1;
    }
    let t_last = t_eval[t_eval.len() - 1];
    if *col == t_eval.len() {
        return search_after_last(s, t_last, true);
    }
    s.set_stop_time(t_last)?;
    Ok(None)
}

/// After a step of a dense solve that ended with `reason`, call `write` for each column of `t_eval`
/// from `col` that the solver has passed, or that is before the root. `col` is then the first column
/// that is not written. At a root this can be a column that was written before: the root is then the
/// second one in the window of its time, or an earlier step ended between its time and the root.
pub(crate) fn write_columns<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    s: &S,
    t_eval: &[Eqn::T],
    col: &mut usize,
    reason: OdeSolverStopReason<Eqn::T>,
    mut write: impl FnMut(&S, Eqn::T, usize) -> Result<(), DiffsolError>,
) -> Result<(), DiffsolError> {
    let t = s.state().t;
    let end = match reason {
        OdeSolverStopReason::RootFound(t_root, _) => {
            columns_before_event(s.problem(), t_eval, t_root)
        }
        OdeSolverStopReason::InternalTimestep => t_eval.partition_point(|&t_i| t_i <= t),
        OdeSolverStopReason::TstopReached => t_eval.len(),
    };
    while *col < end {
        // the last time can be after the solver by the roundoff
        let t_i = t_eval[*col];
        write(s, if t_i > t { t } else { t_i }, *col)?;
        *col += 1;
    }
    if matches!(reason, OdeSolverStopReason::RootFound(..)) {
        *col = end;
    }
    Ok(())
}

/// Take a step of a solve. If `is_search`, the step only searches the window for a root (see
/// [search_after_last]). The solution is then already complete, so if the solver cannot make the step
/// the result is `None`, and the search ends with no root. Other errors are errors of the solve, for
/// example batches with different root times.
pub(crate) fn step_or_search<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    s: &mut S,
    is_search: bool,
) -> Result<Option<OdeSolverStopReason<Eqn::T>>, DiffsolError> {
    match s.step() {
        Err(
            DiffsolError::OdeSolverError(_)
            | DiffsolError::NonLinearSolverError(_)
            | DiffsolError::LaError(LaError::LinearSolverError(_)),
        ) if is_search => Ok(None),
        result => result.map(Some),
    }
}

/// Default for `max_steps_between_checkpoints` when the caller gives `None`.
pub(crate) const DEFAULT_MAX_STEPS_BETWEEN_CHECKPOINTS: usize = 500;

/// Check that a vector handed to one of the `interpolate_*_inplace` methods has the same shape
/// (batch count and length) as the state vector it is interpolating.
pub(crate) fn check_interpolate_shape<V: Vector>(
    ret: &V,
    state_val: &V,
) -> Result<(), DiffsolError> {
    if ret.context().nbatch() != state_val.context().nbatch() {
        return Err(DiffsolError::from(OdeSolverError::BatchCountMismatch {
            expected: state_val.context().nbatch(),
            found: ret.context().nbatch(),
        }));
    }
    if ret.len() != state_val.len() {
        return Err(DiffsolError::from(
            OdeSolverError::InterpolationVectorWrongSize {
                expected: state_val.len(),
                found: ret.len(),
            },
        ));
    }
    Ok(())
}

/// Check that `t` is a time the solver can interpolate at, and deal with the case where the state
/// has been mutated since the last step (in which case only the current time can be served, by
/// copying `state_val` straight into `ret`).
///
/// `old_t` is the start of the last step, for solvers whose interpolant is only valid within that
/// step (Runge-Kutta). Pass `None` for solvers whose interpolant is valid arbitrarily far back
/// (BDF), which only bounds `t` from above.
///
/// Returns `false` if `ret` has already been filled from `state_val` and the caller has nothing
/// left to do, `true` if the caller should go on to interpolate.
pub(crate) fn check_interpolate_time<V: Vector>(
    t: V::T,
    ret: &mut V,
    state_val: &V,
    state_t: V::T,
    state_h: V::T,
    old_t: Option<V::T>,
    is_state_mutated: bool,
) -> Result<bool, DiffsolError> {
    if is_state_mutated {
        if t == state_t {
            ret.copy_from(state_val);
            return Ok(false);
        }
        return Err(ode_solver_error!(InterpolationTimeOutsideCurrentStep));
    }
    check_interpolate_bounds(t, state_t, state_h, old_t)?;
    Ok(true)
}

/// Check that `t` is within the range a solver can interpolate over after a step that ended at
/// `state_t`, integrating in the direction of `state_h`: up to `state_t`, and back to `old_t`,
/// the start of the step, if given (see [check_interpolate_time]).
pub(crate) fn check_interpolate_bounds<T: Scalar>(
    t: T,
    state_t: T,
    state_h: T,
    old_t: Option<T>,
) -> Result<(), DiffsolError> {
    // check that t is within the interpolable range, which depends on the direction of integration
    let is_forward = state_h > T::zero();
    if (is_forward && t > state_t) || (!is_forward && t < state_t) {
        return Err(match old_t {
            Some(_) => ode_solver_error!(InterpolationTimeOutsideCurrentStep),
            None => ode_solver_error!(InterpolationTimeAfterCurrentTime),
        });
    }
    if let Some(old_t) = old_t {
        if (is_forward && t < old_t) || (!is_forward && t > old_t) {
            return Err(ode_solver_error!(InterpolationTimeOutsideCurrentStep));
        }
    }
    Ok(())
}

/// Trait for ODE solver methods. This is the main user interface for the ODE solvers.
///
/// The solver is responsible for stepping the solution (given in the `OdeSolverState`), and interpolating the solution at a given time.
/// However, the solver does not own the state, so the user is responsible for creating and managing the state. If the user
/// wants to change the state, they should call `set_problem` again.
///
/// # Example
///
/// ```
/// use diffsol::{ OdeSolverMethod, OdeSolverProblem, OdeSolverState, OdeEquationsImplicit, DefaultSolver };
///
/// fn solve_ode<'a, Eqn>(solver: &mut impl OdeSolverMethod<'a, Eqn>, t: Eqn::T) -> Eqn::V
/// where
///    Eqn: OdeEquationsImplicit + 'a,
///    Eqn::M: DefaultSolver,
/// {
///     while solver.state().t <= t {
///         solver.step().unwrap();
///     }
///     solver.interpolate(t).unwrap()
/// }
/// ```
pub trait OdeSolverMethod<'a, Eqn: OdeEquations>: Clone
where
    Self: Sized,
    Eqn: 'a,
{
    /// The state type used by the solver
    type State: OdeSolverState<Eqn::V>;

    /// The configuration type used by the solver
    type Config: OdeSolverConfig<Eqn::T>;

    /// The linear solver type used by the solver. The resets, the stops and the backward passes also
    /// use it, for the consistent states and the jumps of a problem with a mass matrix. An explicit
    /// solver, which cannot have a mass matrix, uses [crate::NoLinearSolver].
    type LS: LinearSolver<Eqn::M>;

    /// Get the current problem
    fn problem(&self) -> &'a OdeSolverProblem<Eqn>;

    /// Take a checkpoint of the current state of the solver, returning it to the user. This is useful if you want to use this
    /// state in another solver or problem but want to keep this solver active. If you don't need to use this solver again, you can use `take_state` instead.
    /// Note that this will force a reinitialisation of the internal Jacobian for the solver, if it has one.
    fn checkpoint(&mut self) -> Self::State;

    /// Clone the current state of the solver without triggering any internal Jacobian reset.
    fn state_clone(&self) -> Self::State;

    /// Replace the current state of the solver with a new state.
    fn set_state(&mut self, state: Self::State);

    /// Take the current state of the solver, if it exists, returning it to the user. This is useful if you want to use this
    /// state in another solver or problem. Note that this will unset the current problem and solver state, so you will need to call
    /// `set_problem` again before calling `step` or `solve`.
    fn into_state(self) -> Self::State;

    /// Get the current state of the solver
    fn state(&self) -> StateRef<'_, Eqn::V>;

    /// Get a mutable reference to the current state of the solver
    /// Note that calling this will cause the next call to `step` to perform some reinitialisation to take into
    /// account the mutated state, this could be expensive for multi-step methods.
    fn state_mut(&mut self) -> StateRefMut<'_, Eqn::V>;

    /// Get a reference to the current configuration of the solver
    fn config(&self) -> &Self::Config;

    /// Get a mutable reference to the current configuration of the solver
    fn config_mut(&mut self) -> &mut Self::Config;

    /// Get the statistics of the solver so far
    fn get_statistics(&self) -> &crate::ode_solver::OdeSolverStatistics;

    /// Returns the current jacobian matrix of the solver, if it has one
    /// Note that this will force a full recalculation of the Jacobian.
    fn jacobian(&self) -> Option<Ref<'_, Eqn::M>>;

    /// Returns the current mass matrix of the solver, if it has one
    /// Note that this will force a full recalculation of the mass matrix.
    fn mass(&self) -> Option<Ref<'_, Eqn::M>>;

    /// Step the solution forward by one step, altering the internal state of the solver.
    /// The return value is a `Result` containing the reason for stopping the solver, possible reasons are:
    /// - `InternalTimestep`: The solver has taken a step forward in time, the internal state of the solver is at time self.state().t
    /// - `RootFound(t_root)`: The solver has found a root at time `t_root`. Note that the internal state of the solver is at the internal time step `self.state().t`, *not* at time `t_root`.
    ///   A root within roundoff of the stop time is returned at the stop time, and the next call returns `TstopReached`.
    /// - `TstopReached`: The solver has reached the stop time set by [Self::set_stop_time], the internal state of the solver is at time `tstop`, which is the same as `self.state().t`
    ///
    /// If this returns an error, the internal state of the solver (for example its step size)
    /// may have changed and is not valid to step from. Before you call this method again, set a
    /// valid state with [Self::set_state] or restore one from [Self::checkpoint].
    fn step(&mut self) -> Result<OdeSolverStopReason<Eqn::T>, DiffsolError>;

    /// Set a stop time for the solver. The solver will stop when the internal time reaches this time.
    /// Once it stops, the stop time is unset. If `tstop` is at or before the current internal time, an error is returned:
    /// after a root, set the stop time again only if the current time is before it.
    /// Note that a `tstop` much less than one step past the current time forces a very small step, which for multistep methods
    /// (BDF) degrades the accuracy of interpolation. Set the stop time early to avoid this.
    fn set_stop_time(&mut self, tstop: Eqn::T) -> Result<(), DiffsolError>;

    /// Interpolate the solution at a given time. This time should be between the current time and the last solver time step
    fn interpolate(&self, t: Eqn::T) -> Result<Eqn::V, DiffsolError> {
        let nstates = self.problem().eqn.rhs().nstates();
        let mut y = Eqn::V::zeros(nstates, self.problem().context().clone());
        self.interpolate_inplace(t, &mut y)?;
        Ok(y)
    }

    /// Interpolate the solution at a given time and place in `y`. This time should be between the current time and the last solver time step
    fn interpolate_inplace(&self, t: Eqn::T, y: &mut Eqn::V) -> Result<(), DiffsolError>;

    /// Interpolate the time derivative dy/dt at a given time. This time should be between the current time and the last solver time step
    fn interpolate_dy(&self, t: Eqn::T) -> Result<Eqn::V, DiffsolError> {
        let nstates = self.problem().eqn.rhs().nstates();
        let mut dy = Eqn::V::zeros(nstates, self.problem().context().clone());
        self.interpolate_dy_inplace(t, &mut dy)?;
        Ok(dy)
    }

    /// Interpolate the time derivative dy/dt at a given time and place in `dy`. This time should be between the current time and the last solver time step
    fn interpolate_dy_inplace(&self, t: Eqn::T, dy: &mut Eqn::V) -> Result<(), DiffsolError>;

    /// Interpolate the integral of the output function at a given time. This time should be between the current time and the last solver time step
    fn interpolate_out(&self, t: Eqn::T) -> Result<Eqn::V, DiffsolError> {
        let nout = if let Some(out) = self.problem().eqn.out() {
            out.nout()
        } else {
            self.problem().eqn.rhs().nstates()
        };
        let mut g = Eqn::V::zeros(nout, self.problem().context().clone());
        self.interpolate_out_inplace(t, &mut g)?;
        Ok(g)
    }

    /// Interpolate the integral of the output function at a given time and place in `g`. This time should be between the current time and the last solver time step
    fn interpolate_out_inplace(&self, t: Eqn::T, g: &mut Eqn::V) -> Result<(), DiffsolError>;

    /// Interpolate the sensitivity vectors at a given time. This time should be between the
    /// current time and the last solver time step.
    ///
    /// The returned vector holds one sensitivity per augmented channel in its batch lanes, laid
    /// out as `lane = b * nchannels + i` (see [`crate::AugmentedOdeEquations`]); for forward
    /// sensitivities the channels are the parameters, so batch `b`'s sensitivity wrt parameter
    /// `i` is `sens.get_batch(b * nparams + i)`.
    fn interpolate_sens(&self, t: Eqn::T) -> Result<Eqn::V, DiffsolError> {
        let state = self.state();
        let mut sens = Eqn::V::zeros(state.s.len(), state.s.context().clone());
        self.interpolate_sens_inplace(t, &mut sens)?;
        Ok(sens)
    }

    /// Interpolate the sensitivity vectors at a given time and place in `sens`. This time should
    /// be between the current time and the last solver time step. See [`Self::interpolate_sens`]
    /// for the batch layout of `sens`.
    fn interpolate_sens_inplace(&self, t: Eqn::T, sens: &mut Eqn::V) -> Result<(), DiffsolError>;

    /// Interpolate the state of the second augmented equations (see
    /// [`crate::AugmentedOdeEquations2`]), for example the second-order sensitivities, at a given
    /// time. This time should be between the current time and the last solver time step.
    fn interpolate_sens2(&self, t: Eqn::T) -> Result<Eqn::V, DiffsolError> {
        let state = self.state();
        let mut sens2 = Eqn::V::zeros(state.s2.len(), state.s2.context().clone());
        self.interpolate_sens2_inplace(t, &mut sens2)?;
        Ok(sens2)
    }

    /// Interpolate the state of the second augmented equations at a given time and place in
    /// `sens2`. See [`Self::interpolate_sens2`]. With no second augmented equations, the state
    /// is empty, and `sens2` must be empty too.
    fn interpolate_sens2_inplace(&self, t: Eqn::T, sens2: &mut Eqn::V) -> Result<(), DiffsolError>;

    /// Move the solver state back to time `t` by interpolating `y`, `dy`, and (if
    /// `integrate_out` is set) `g` to that time and writing them into the current state.
    /// If the state contains sensitivity vectors they are also interpolated to time `t`.
    /// This is typically called after a root is found to pin the state to the root time.
    ///
    /// If the solver integrates the main equations, the state is then made consistent (see
    /// [`StateRefMut::set_consistent`] and [`StateRefMut::set_consistent_augmented`]): the
    /// solver restarts from this state, and a reset or a stop at a root reads it. Thus `dy` (and
    /// `ds`) are the values of the equations at the interpolated `y` (and `s`), not the
    /// derivatives of the interpolant, and for a DAE the algebraic states are solved again.
    fn state_mut_back(&mut self, t: Eqn::T) -> Result<(), DiffsolError>;

    /// Apply the problem's configured reset operator to the current state.
    ///
    /// This is typically used after [`Self::state_mut_back`] has moved the solver to a root time.
    /// Applies the reset operator to update `y`, then recomputes `dy`. If the equations have no
    /// mass matrix, `dy` is set directly from `rhs(y, t)`. If a mass matrix is present,
    /// [`StateRefMut::set_consistent`] is called to ensure `y` and `dy` satisfy algebraic
    /// constraints.
    fn apply_reset(&mut self) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquations,
    {
        let problem = self.problem();
        self.state_mut().apply_reset(problem)
    }

    /// Apply the problem's configured reset operator to the current state and
    /// propagate forward sensitivities through the active root event.
    ///
    /// This is typically used after [`Self::state_mut_back`] has moved the solver to a root time.
    /// The helper recomputes `dy` from the problem RHS after updating the state vector and
    /// applies the root-time correction to each sensitivity vector.
    fn apply_reset_with_sens(&mut self, root_idx: usize) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens,
    {
        if !self.state().s2.is_empty() {
            return Err(ode_solver_error!(Other, RESET_NEEDS_SENS2));
        }
        let problem = self.problem();
        self.state_mut()
            .apply_reset_with_sens_mass::<Self::LS, _>(problem, root_idx)
    }

    /// Apply the problem's configured reset operator to the current state and propagate the
    /// first- and the second-order forward sensitivities (see [`crate::Sens2Equations`])
    /// through the active root event.
    ///
    /// This is typically used after [`Self::state_mut_back`] has moved the solver to a root time.
    /// See [`StateRefMut::apply_reset_with_sens2_mass`] for the jump of the second-order
    /// sensitivities.
    fn apply_reset_with_sens2(&mut self, root_idx: usize) -> Result<(), DiffsolError>
    where
        Eqn: crate::OdeEquationsImplicitHessian,
    {
        let problem = self.problem();
        self.state_mut()
            .apply_reset_with_sens2_mass::<Self::LS, _>(problem, root_idx)
    }

    /// Get the current order of accuracy of the solver (e.g. explict euler method is first-order)
    fn order(&self) -> usize;

    /// Solve the ODE from the current time to `final_time`.
    ///
    /// This method integrates the system and returns the solution at adaptive timepoints chosen by the solver's
    /// internal error control mechanism. This is useful when you want the minimal number of timepoints for a given accuracy.
    ///
    /// If a root function is provided, the solver will stop if any of the root function elements change sign.
    /// The internal state of the solver is set to the time that the zero-crossing occured.
    /// If both a root function and a reset operator are configured, roots are handled internally by
    /// applying the reset and continuing the integration to `final_time`.
    ///
    /// # Arguments
    /// - `final_time`: The time to integrate to
    ///
    /// # Returns
    /// A tuple of `(solution_matrix, times, stop_reason)` where:
    /// - `solution_matrix` is a dense matrix with one column per solution time and one row per state variable
    /// - `times` is a vector of times at which the solution was evaluated
    /// - `stop_reason` indicates whether the solve reached `final_time` or stopped on a root
    ///
    /// # Post-condition
    /// After the solver finishes, the internal state of the solver is at time `final_time`.
    /// If a root is found and no reset operator is configured, the solver stops early. The
    /// internal state is moved to the root time, and the root time/value are returned as the
    /// last entry.
    /// If a reset operator is configured, the solver writes out the reset state at the root time
    /// and continues integrating. As in [`Self::solve_dense`], this includes a root just after
    /// `final_time`: the last entry and the internal state are then at the root time.
    #[allow(clippy::type_complexity)]
    fn solve(
        &mut self,
        final_time: Eqn::T,
    ) -> Result<
        (
            <Eqn::V as DefaultDenseMatrix>::M,
            Vec<Eqn::T>,
            OdeSolverStopReason<Eqn::T>,
        ),
        DiffsolError,
    >
    where
        Eqn: OdeEquations,
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        let mut ret_t = Vec::new();
        let (mut ret_y, mut tmp_nout) = allocate_return(self)?;
        let (stop_reason, _) = solve(
            &mut ret_y,
            &mut ret_t,
            &mut tmp_nout,
            self,
            final_time,
            true,
            reset_state,
            CheckpointMode::Off,
            0,
        )?;
        let ntimes = ret_t.len();
        ret_y.resize_cols(ntimes);
        Ok((ret_y, ret_t, stop_reason))
    }

    /// Continue solving into an existing [`Solution`], appending newly computed output.
    ///
    /// This method is intended for multi-stage integrations where the caller may need to
    /// inspect [`Solution::stop_reason`], mutate the equations or state, and then resume the
    /// solve by calling `solve_soln` again with the returned solver state.
    ///
    /// The behavior depends on how the [`Solution`] was created:
    /// - If created with [`Solution::new`], this method behaves like [`Self::solve`], appending
    ///   solution values at the solver's adaptive internal timesteps until the target time is
    ///   reached or a root is found.
    /// - If created with [`Solution::new_dense`], this method behaves like [`Self::solve_dense`],
    ///   filling the remaining evaluation points and updating internal tracking to resume at the
    ///   next point on a subsequent call.
    ///
    /// On return, `soln.stop_reason` contains the reason this stage stopped. If a root is found,
    /// the solver state is moved back to the root time in the same way as [`Self::solve`] and
    /// [`Self::solve_dense`], so the caller can apply resets or parameter changes before resuming.
    /// Evaluation times at the root are not written yet: the next call writes them, with the state
    /// that it starts from. This is also so for a root at the last time, so apply the reset and
    /// call this again until [`Solution::is_complete`].
    ///
    /// # Example
    /// ```
    /// use diffsol::{
    ///     OdeBuilder, OdeEquations, OdeSolverMethod, OdeSolverStopReason, Solution,
    ///     NalgebraLU, NalgebraMat, NalgebraVec, Vector,
    /// };
    /// type M = NalgebraMat<f64>;
    /// type V = NalgebraVec<f64>;
    /// type LS = NalgebraLU<f64>;
    ///
    /// let mut problem = OdeBuilder::<M>::new()
    ///     .p([0.1])
    ///     .rhs_implicit(
    ///         |x, p, _t, y| { y[0] = -p[0] * x[0]; },
    ///         |_x, p, _t, v, y| { y[0] = -p[0] * v[0]; },
    ///     )
    ///     .root(|x, _p, _t, y| { y[0] = x[0] - 0.1; }, 1)
    ///     .init(|_p, _t, y| { y[0] = 1.0; }, 1)
    ///     .build()
    ///     .unwrap();
    ///
    /// let t_final = 10.0_f64;
    /// let mut state = problem.bdf_state::<LS>().unwrap();
    /// let mut soln = Solution::<V>::new(t_final);
    ///
    /// while !soln.is_complete() {
    ///     state = problem.bdf_solver::<LS>(state).unwrap()
    ///         .solve_soln(&mut soln).unwrap()
    ///         .into_state();
    ///     if let Some(OdeSolverStopReason::RootFound(_, _)) = &soln.stop_reason {
    ///         let p_new = V::from_vec(vec![0.2], *problem.context());
    ///         problem.eqn_mut().set_params(&p_new);
    ///     }
    /// }
    /// ```
    ///
    /// # Returns
    /// The updated solver, allowing ownership of the solver state to be threaded through repeated
    /// calls to `solve_soln`.
    fn solve_soln(mut self, soln: &mut Solution<Eqn::V>) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations,
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        let nrows = if let Some(out) = self.problem().eqn.out() {
            out.nout()
        } else {
            self.problem().eqn.rhs().nstates()
        };
        // the integrated output is the state when there is no output function
        let nout = self.problem().eqn.nout();
        let nstates = self.problem().eqn.rhs().nstates();
        soln.ensure_ode_allocation(self.problem().context(), nrows, nout, nstates)?;

        match soln.mode {
            SolutionMode::Tfinal(t_final) => {
                let (stop_reason, _) = solve(
                    &mut soln.ys,
                    &mut soln.ts,
                    &mut soln.tmp_nout,
                    &mut self,
                    t_final,
                    false,
                    reset_state,
                    CheckpointMode::Off,
                    0,
                )?;
                // if we've finished then need to set ys to the right length
                if let OdeSolverStopReason::TstopReached = stop_reason {
                    soln.ys.resize_cols(soln.ts.len());
                }
                soln.stop_reason = Some(stop_reason);
            }
            SolutionMode::Tevals(start_col) => {
                let at_root = soln.stopped_at(self.state().t);
                let (stop_reason, col, _) = solve_dense(
                    &mut soln.ys,
                    &soln.ts,
                    &mut soln.tmp_nout,
                    &mut soln.tmp_nstates,
                    &mut self,
                    start_col,
                    at_root,
                    false,
                    reset_state,
                    CheckpointMode::Off,
                    0,
                )?;
                soln.stop_reason = Some(stop_reason);
                soln.mode = SolutionMode::Tevals(col);
            }
        }
        Ok(self)
    }

    /// Continue solving into an existing [`Solution`], appending newly computed
    /// output and checkpointing segments.
    ///
    /// This has the same staged-solve behavior as [`Self::solve_soln`], but also
    /// records a checkpointing segment for the call and appends it to the
    /// caller-owned checkpointing path. A segment that ends at a root has the end
    /// [crate::SegmentEnd::Stop]: if the last segment of `checkpointing` has this end, this call
    /// changes it to [crate::SegmentEnd::Reset], as the solve continues after that root. A
    /// segment that ends at the configured stop time has the end [crate::SegmentEnd::Time].
    fn solve_soln_with_checkpointing(
        mut self,
        soln: &mut Solution<Eqn::V>,
        checkpointing: &mut CheckpointingPath<Eqn, Self::State>,
        max_steps_between_checkpoints: Option<usize>,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations,
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        solve_soln_checkpointed(
            &mut self,
            soln,
            checkpointing,
            CheckpointMode::States,
            max_steps_between_checkpoints,
        )?;
        Ok(self)
    }

    /// Solve the ODE from the current time to `t_eval[t_eval.len()-1]`, evaluating at specified times.
    ///
    /// This method integrates the system and returns the solution interpolated at the specified times.
    /// The solver uses its own internal timesteps for accuracy, but the output is interpolated to the
    /// requested evaluation times. This is useful when you need the solution at specific timepoints
    /// and want the solver's adaptive stepping for accuracy.
    ///
    /// If a root function is provided, the solver will stop if any of the root function elements change sign.
    /// The internal state of the solver is set to the time that the zero-crossing occured.
    /// If both a root function and a reset operator are configured, roots are handled internally by
    /// applying the reset and continuing the integration until `t_eval[t_eval.len()-1]`.
    ///
    /// # Arguments
    /// - `t_eval`: A slice of times at which to evaluate the solution. Times should be in increasing order.
    ///
    /// # Returns
    /// A tuple of `(solution_matrix, stop_reason)` where:
    /// - `solution_matrix` has one column per evaluation time (in the same order as `t_eval`) and one row per state variable,
    ///   plus one final column at the root time if a root fires before `t_eval` is exhausted and no reset operator is configured.
    /// - `stop_reason` indicates whether the solve reached `t_eval[t_eval.len()-1]` or stopped on a root.
    ///
    /// # Post-condition
    /// In the case that no roots are found that stop the solve early, the internal state is at time `t_eval[t_eval.len()-1]`.
    /// If a root is found and no reset operator is configured, the solver stops early. The internal
    /// state is moved to the root time, and the last column corresponds to the root time (which may
    /// not be in `t_eval`).
    /// If a reset operator is configured, the solver applies the reset and continues through the
    /// remaining evaluation times. The solution at a time includes the events at that time: any
    /// `t_eval` values at the root time, to within `sqrt(EPSILON) * max(|t_root|, |t0|)`, receive the
    /// state after the reset. This includes a root after the last `t_eval` value by no more than this:
    /// the internal state is then at the root time. A following `solve_dense` can still use this
    /// `t_eval` value as its first time: that output is the current state of the solver.
    #[allow(clippy::type_complexity)]
    fn solve_dense(
        &mut self,
        t_eval: &[Eqn::T],
    ) -> Result<
        (
            <Eqn::V as DefaultDenseMatrix>::M,
            OdeSolverStopReason<Eqn::T>,
        ),
        DiffsolError,
    >
    where
        Eqn: OdeEquations,
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        let (mut ret, mut tmp_nout, mut tmp_nstates) = dense_allocate_return(self, t_eval)?;
        let (stop_reason, _, _) = solve_dense(
            &mut ret,
            t_eval,
            &mut tmp_nout,
            &mut tmp_nstates,
            self,
            0,
            false,
            true,
            reset_state,
            CheckpointMode::Off,
            0,
        )?;

        Ok((ret, stop_reason))
    }

    /// Solve the ODE from the current time to `final_time`, saving checkpoints at regular intervals.
    ///
    /// This method is useful for adjoint sensitivity analysis, where you need to store the solution at
    /// intermediate times to efficiently compute gradients.
    ///
    /// # Arguments
    /// - `final_time`: The time to integrate to
    /// - `max_steps_between_checkpoints`: The maximum number of solver steps to take between saving checkpoints (if `None`, defaults to 500)
    ///
    /// # Returns
    /// A tuple of `(checkpointers, output_matrix, output_times, stop_reason)` where:
    /// - `checkpointers` is a path of checkpointing segments, split at reset events, for adjoint integrations
    /// - `output_matrix` a dense matrix containing the solution at each output time
    /// - `output_times` a vector of timepoints corresponding to the columns of `output_matrix`
    /// - `stop_reason` is the reason the solve terminated
    #[allow(clippy::type_complexity)]
    fn solve_with_checkpointing(
        &mut self,
        final_time: Eqn::T,
        max_steps_between_checkpoints: Option<usize>,
    ) -> Result<
        (
            CheckpointingPath<Eqn, Self::State>,
            <Eqn::V as DefaultDenseMatrix>::M,
            Vec<Eqn::T>,
            OdeSolverStopReason<Eqn::T>,
        ),
        DiffsolError,
    >
    where
        Eqn: OdeEquations,
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        let mut ret_t = Vec::new();
        let (mut ret_y, mut tmp_nout) = allocate_return(self)?;
        let max_steps_between_checkpoints =
            max_steps_between_checkpoints.unwrap_or(DEFAULT_MAX_STEPS_BETWEEN_CHECKPOINTS);
        let (stop_reason, checkpointers) = solve(
            &mut ret_y,
            &mut ret_t,
            &mut tmp_nout,
            self,
            final_time,
            true,
            reset_state,
            CheckpointMode::States,
            max_steps_between_checkpoints,
        )?;
        let ntimes = ret_t.len();
        ret_y.resize_cols(ntimes);

        Ok((checkpointers.unwrap(), ret_y, ret_t, stop_reason))
    }

    /// Solve the ODE from the current time to `t_eval[t_eval.len()-1]` with checkpointing, evaluating at specified times.
    ///
    /// This method is similar to [Self::solve_dense] but additionally saves checkpoints of the solver state
    /// at regular intervals. Checkpointing enables efficient adjoint sensitivity analysis by storing the
    /// forward integration state, allowing backward integration to compute gradients without recomputing
    /// the entire forward solution.
    ///
    /// # Arguments
    /// - `t_eval`: A slice of times at which to evaluate the solution. Times should be in increasing order.
    /// - `max_steps_between_checkpoints`: The maximum number of solver steps to take between saving checkpoints.
    ///   If `None`, defaults to 500.
    ///
    /// # Returns
    /// A tuple of `(checkpointers, solution_matrix, stop_reason)` where:
    /// - `checkpointers` is a path of checkpointing segments, split at reset events, storing the forward integration state for use in adjoint integrations
    /// - `solution_matrix` is a dense matrix with one column per evaluation time and one row per state variable
    /// - `stop_reason` is the reason the solve terminated
    ///
    /// If the solve stops at a root (a problem with a root function and no reset operator), the
    /// solution matrix holds the columns before the root time and then one stop column, as with
    /// [Self::solve_dense]: the stop column has the solution at the root time, and the matrix is
    /// truncated after it. The stop column is the first time of `t_eval` at or after the root time
    /// (see [crate::AdjointOdeSolverMethod::solve_adjoint_backwards_pass]).
    ///
    /// # Post-condition
    /// After the solver finishes, the internal state of the solver is at time `t_eval[t_eval.len()-1]`,
    /// or at the root time if the solve stopped at a root.
    ///
    /// # See also
    /// - [Self::solve_dense] for a similar method without checkpointing
    /// - [Self::solve_with_checkpointing] for checkpointing with adaptive output times
    #[allow(clippy::type_complexity)]
    fn solve_dense_with_checkpointing(
        &mut self,
        t_eval: &[Eqn::T],
        max_steps_between_checkpoints: Option<usize>,
    ) -> Result<
        (
            CheckpointingPath<Eqn, Self::State>,
            <Eqn::V as DefaultDenseMatrix>::M,
            OdeSolverStopReason<Eqn::T>,
        ),
        DiffsolError,
    >
    where
        Eqn: OdeEquations,
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        let (mut ret, mut tmp_nout, mut tmp_nstates) = dense_allocate_return(self, t_eval)?;
        let max_steps_between_checkpoints =
            max_steps_between_checkpoints.unwrap_or(DEFAULT_MAX_STEPS_BETWEEN_CHECKPOINTS);
        let (stop_reason, _, checkpointers) = solve_dense(
            &mut ret,
            t_eval,
            &mut tmp_nout,
            &mut tmp_nstates,
            self,
            0,
            false,
            true,
            reset_state,
            CheckpointMode::States,
            max_steps_between_checkpoints,
        )?;

        Ok((checkpointers.unwrap(), ret, stop_reason))
    }
}

/// The reset of the solvers with no sensitivities: [OdeSolverMethod::apply_reset].
pub(crate) fn reset_state<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    s: &mut S,
    _root_idx: usize,
) -> Result<(), DiffsolError> {
    s.apply_reset()
}

/// What a solve records for the adjoint pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CheckpointMode {
    /// no checkpoints
    Off,
    /// checkpoints and the forward solution
    States,
    /// checkpoints, the forward solution and the forward sensitivities
    StatesAndSens,
}

struct CheckpointingRecorder<Eqn, State, Method>
where
    Eqn: OdeEquations,
    State: OdeSolverState<Eqn::V>,
{
    checkpointers: CheckpointingPath<Eqn, State>,
    checkpoints: Vec<State>,
    /// the samples of the current segment
    samples: HermiteInterpolator<Eqn::V>,
    /// how the current segment starts
    start: SegmentStart,
    phantom: PhantomData<Method>,
}

impl<'a, Eqn, Method> CheckpointingRecorder<Eqn, Method::State, Method>
where
    Eqn: OdeEquations + 'a,
    Eqn::V: DefaultDenseMatrix,
    Method: OdeSolverMethod<'a, Eqn>,
{
    /// A recorder for `mode`, or `None` if `mode` is [CheckpointMode::Off].
    fn new(solver: &Method, mode: CheckpointMode) -> Option<Self> {
        if mode == CheckpointMode::Off {
            return None;
        }
        let mut samples = HermiteInterpolator::empty(mode == CheckpointMode::StatesAndSens);
        samples.push(&solver.state());
        Some(Self {
            checkpointers: Vec::new(),
            checkpoints: vec![solver.state_clone()],
            samples,
            start: SegmentStart::Initial,
            phantom: PhantomData,
        })
    }

    fn into_checkpointers(self) -> CheckpointingPath<Eqn, Method::State> {
        self.checkpointers
    }

    /// Record the middle of the last step of `solver`, which ends at `t1`: its end, or a root in
    /// it, before [OdeSolverMethod::state_mut_back] moves the state there.
    fn record_mid(&mut self, solver: &Method, t1: Eqn::T) -> Result<(), DiffsolError> {
        self.samples.push_mid(solver, t1)
    }

    fn record_sample(&mut self, solver: &Method) -> Result<(), DiffsolError> {
        self.record_mid(solver, solver.state().t)?;
        self.samples.push(&solver.state());
        Ok(())
    }

    /// Remove the samples after `t`, from the steps of a search that found no root.
    fn discard_samples_after(&mut self, t: Eqn::T) {
        self.samples.truncate_after(t);
    }

    fn reset_samples_from_current(&mut self, solver: &Method) {
        self.samples.clear();
        self.samples.push(&solver.state());
    }

    /// Start the segment after a reset, from the current state.
    fn start_segment_after_reset(&mut self, solver: &mut Method) {
        self.start = SegmentStart::Reset;
        self.checkpoints.clear();
        // (not `state_clone`: as for the other checkpoints, the replay from a checkpoint starts
        // with a new Jacobian, see [OdeSolverMethod::checkpoint])
        self.checkpoints.push(solver.checkpoint());
        self.reset_samples_from_current(solver);
    }

    fn checkpoint_and_restart_samples(&mut self, solver: &mut Method) {
        self.checkpoints.push(solver.checkpoint());
        self.reset_samples_from_current(solver);
    }

    /// Record the last state of a segment, after [Self::record_mid].
    fn record_terminal_state(&mut self, solver: &Method) {
        self.samples.push(&solver.state());
        self.checkpoints.push(solver.state_clone());
    }

    fn finish_segment(&mut self, end: SegmentEnd<Eqn::T>) {
        let last_segment = self.samples.take();
        let mut checkpointer = Checkpointing::new::<Method>(
            None,
            self.checkpoints.len() - 2,
            self.checkpoints.split_off(0),
            Some(last_segment),
        );
        checkpointer.set_end(end);
        checkpointer.set_start(self.start);
        self.checkpointers.push(checkpointer);
    }

    /// End the last segment at the state of `solver`.
    fn finish_terminal_segment(&mut self, solver: &Method) -> Result<(), DiffsolError> {
        self.record_mid(solver, solver.state().t)?;
        self.record_terminal_state(solver);
        self.finish_segment(SegmentEnd::Time);
        Ok(())
    }
}

pub trait AugmentedOdeSolverMethod<'a, Eqn, AugmentedEqn>: OdeSolverMethod<'a, Eqn>
where
    Eqn: OdeEquations + 'a,
    AugmentedEqn: AugmentedOdeEquations<Eqn>,
{
    fn into_state_and_eqn(self) -> (Self::State, Option<AugmentedEqn>);
    fn augmented_eqn(&self) -> Option<&AugmentedEqn>;
    fn augmented_eqn_mut(&mut self) -> Option<&mut AugmentedEqn>;
    fn state_and_augmented_eqn_mut(
        &mut self,
    ) -> Option<(StateRefMut<'_, Eqn::V>, &mut AugmentedEqn)>;
}

/// The staged solve of [OdeSolverMethod::solve_soln_with_checkpointing], with the checkpoints of
/// `mode`.
pub(crate) fn solve_soln_checkpointed<'a, Eqn, S>(
    s: &mut S,
    soln: &mut Solution<Eqn::V>,
    checkpointing: &mut CheckpointingPath<Eqn, S::State>,
    mode: CheckpointMode,
    max_steps_between_checkpoints: Option<usize>,
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquations + 'a,
    Eqn::V: DefaultDenseMatrix,
    S: OdeSolverMethod<'a, Eqn>,
{
    let nrows = if let Some(out) = s.problem().eqn.out() {
        out.nout()
    } else {
        s.problem().eqn.rhs().nstates()
    };
    // the integrated output is the state when there is no output function
    let nout = s.problem().eqn.nout();
    let nstates = s.problem().eqn.rhs().nstates();
    soln.ensure_ode_allocation(s.problem().context(), nrows, nout, nstates)?;
    let max_steps_between_checkpoints =
        max_steps_between_checkpoints.unwrap_or(DEFAULT_MAX_STEPS_BETWEEN_CHECKPOINTS);

    let mut new_checkpointing = match soln.mode {
        SolutionMode::Tfinal(t_final) => {
            let (stop_reason, checkpointers) = solve(
                &mut soln.ys,
                &mut soln.ts,
                &mut soln.tmp_nout,
                s,
                t_final,
                false,
                reset_state,
                mode,
                max_steps_between_checkpoints,
            )?;
            // if we've finished then need to set ys to the right length
            if let OdeSolverStopReason::TstopReached = stop_reason {
                soln.ys.resize_cols(soln.ts.len());
            }
            soln.stop_reason = Some(stop_reason);
            checkpointers.unwrap()
        }
        SolutionMode::Tevals(start_col) => {
            let at_root = soln.stopped_at(s.state().t);
            let (stop_reason, col, checkpointers) = solve_dense(
                &mut soln.ys,
                &soln.ts,
                &mut soln.tmp_nout,
                &mut soln.tmp_nstates,
                s,
                start_col,
                at_root,
                false,
                reset_state,
                mode,
                max_steps_between_checkpoints,
            )?;
            soln.stop_reason = Some(stop_reason);
            soln.mode = SolutionMode::Tevals(col);
            checkpointers.unwrap()
        }
    };
    // the solve continues after the end of the previous segment
    if let Some(last) = checkpointing.last_mut() {
        last.continue_after_end();
        if last.terminal_reset_root_idx().is_some() {
            new_checkpointing[0].set_start(SegmentStart::Reset);
        }
    }
    checkpointing.append(&mut new_checkpointing);
    Ok(())
}

/// The step loop of the dense solves: write the solution at the times `t_eval` into the columns of
/// `ret`, from column `start_col`. Returns the stop reason, the first column that was not written
/// before a stop, and the checkpoints.
///
/// With `continue_after_reset`, `reset` is applied at each root if the problem has a reset
/// operator. If it has none, the solve stops at the root: this function then writes the solution
/// at the root time into the stop column, and removes the columns after it. A staged solve (no
/// `continue_after_reset`) stops at each root, and its caller writes the stop column.
///
/// The columns at a root (see [before_root]) get the values after the reset. In a staged solve the
/// next stage writes them: `at_root` is true if the stage starts at the root of the last one.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn solve_dense<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    ret: &mut <Eqn::V as DefaultDenseMatrix>::M,
    t_eval: &[Eqn::T],
    tmp_nout: &mut Eqn::V,
    tmp_nstates: &mut Eqn::V,
    s: &mut S,
    start_col: usize,
    mut at_root: bool,
    continue_after_reset: bool,
    mut reset: impl FnMut(&mut S, usize) -> Result<(), DiffsolError>,
    checkpointing: CheckpointMode,
    max_steps_between_checkpoints: usize,
) -> Result<
    (
        OdeSolverStopReason<Eqn::T>,
        usize,
        Option<CheckpointingPath<Eqn, S::State>>,
    ),
    DiffsolError,
>
where
    Eqn::V: DefaultDenseMatrix,
{
    let final_time = t_eval[t_eval.len() - 1];
    let mut col = start_col;
    if !at_root {
        let write = |s: &S, t, col| dense_write_out(s, ret, t, col, tmp_nout, tmp_nstates);
        start_dense(s, t_eval, &mut col, write)?;
    }
    let model_has_reset = s.problem().eqn.reset().is_some();
    let has_reset = continue_after_reset && model_has_reset;
    let mut checkpointing = CheckpointingRecorder::new(&*s, checkpointing);
    let mut nsteps = 0;
    let mut end = None;
    let stop_reason = loop {
        if at_root {
            at_root = false;
            let write = |s: &S, t, col| dense_write_out(s, ret, t, col, tmp_nout, tmp_nstates);
            end = resume_dense(s, t_eval, &mut col, write)?;
            if end.is_none() && col == t_eval.len() {
                break OdeSolverStopReason::TstopReached;
            }
        }
        let reason = step_or_search(s, end.is_some())?;
        let reason = reason.unwrap_or(OdeSolverStopReason::TstopReached);
        let write = |s: &S, t, col| dense_write_out(s, ret, t, col, tmp_nout, tmp_nstates);
        write_columns(s, t_eval, &mut col, reason, write)?;
        match reason {
            OdeSolverStopReason::InternalTimestep => {
                if let Some(checkpointing) = checkpointing.as_mut() {
                    checkpointing.record_sample(&*s)?;
                    nsteps += 1;
                    // (the steps of a search can be discarded, so they have no checkpoint)
                    if nsteps > max_steps_between_checkpoints && end.is_none() {
                        checkpointing.checkpoint_and_restart_samples(s);
                        nsteps = 0;
                    }
                }
            }
            OdeSolverStopReason::TstopReached => {
                if end.is_some() {
                    break OdeSolverStopReason::TstopReached;
                }
                // (before the search, which changes the step size)
                if let Some(checkpointing) = checkpointing.as_mut() {
                    checkpointing.record_sample(&*s)?;
                }
                end = search_after_last(s, final_time, false)?;
                if end.is_none() {
                    break OdeSolverStopReason::TstopReached;
                }
            }
            OdeSolverStopReason::RootFound(t_root, root_idx) => {
                end = None;
                if let Some(checkpointing) = checkpointing.as_mut() {
                    checkpointing.record_mid(&*s, t_root)?;
                }
                s.state_mut_back(t_root)?;
                if let Some(checkpointing) = checkpointing.as_mut() {
                    checkpointing.record_terminal_state(&*s);
                }
                if has_reset {
                    if let Some(checkpointing) = checkpointing.as_mut() {
                        checkpointing.finish_segment(SegmentEnd::Reset {
                            root_idx,
                            tstop: final_time,
                        });
                    }
                    reset(s, root_idx)?;
                    if let Some(checkpointing) = checkpointing.as_mut() {
                        checkpointing.start_segment_after_reset(s);
                        nsteps = 0;
                    }
                    at_root = true;
                } else {
                    if let Some(checkpointing) = checkpointing.as_mut() {
                        checkpointing.finish_segment(SegmentEnd::Stop {
                            root_idx,
                            tstop: final_time,
                        });
                        let t0 = s.problem().t0;
                        if model_has_reset && !after_root(final_time, t_root, t0) {
                            checkpointing
                                .checkpointers
                                .last_mut()
                                .unwrap()
                                .set_reset_pending();
                        }
                    }
                    break OdeSolverStopReason::RootFound(t_root, root_idx);
                }
            }
        }
    };
    if matches!(stop_reason, OdeSolverStopReason::RootFound(_, _)) {
        if continue_after_reset && col < ret.ncols() {
            write_state_out(s.problem(), &s.state(), ret, col, tmp_nout);
            if col + 1 < ret.ncols() {
                ret.resize_cols(col + 1);
            }
        }
    } else {
        if let Some(end) = end {
            end_search(s, end);
            if let Some(checkpointing) = checkpointing.as_mut() {
                checkpointing.discard_samples_after(s.state().t);
            }
        }
        if let Some(checkpointing) = checkpointing.as_mut() {
            checkpointing.finish_terminal_segment(s)?;
        }
    }
    Ok((
        stop_reason,
        col,
        checkpointing.map(CheckpointingRecorder::into_checkpointers),
    ))
}

/// Utility function to write out the solution at a given timepoint
/// This function is used by the `solve_dense` method to write out the solution at a given timepoint.
fn dense_write_out<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    s: &S,
    y_out: &mut <Eqn::V as DefaultDenseMatrix>::M,
    t: Eqn::T,
    i: usize,
    tmp_nout: &mut Eqn::V,
    tmp_nstates: &mut Eqn::V,
) -> Result<(), DiffsolError>
where
    Eqn::V: DefaultDenseMatrix,
{
    if s.problem().integrate_out {
        s.interpolate_out_inplace(t, tmp_nout)?;
        y_out.column_mut(i).copy_from(tmp_nout);
    } else {
        s.interpolate_inplace(t, tmp_nstates)?;
        write_output(&s.problem().eqn, tmp_nstates, t, y_out, i, tmp_nout);
    }
    Ok(())
}

/// Write the output at `(y, t)`, or `y` if the model has no output function, to column `col`.
pub(crate) fn write_output<Eqn>(
    eqn: &Eqn,
    y: &Eqn::V,
    t: Eqn::T,
    y_out: &mut <Eqn::V as DefaultDenseMatrix>::M,
    col: usize,
    tmp_nout: &mut Eqn::V,
) where
    Eqn: OdeEquations,
    Eqn::V: DefaultDenseMatrix,
{
    let mut y_out_col = y_out.column_mut(col);
    match eqn.out() {
        Some(out) => {
            out.call_inplace(y, t, tmp_nout);
            y_out_col.copy_from(tmp_nout);
        }
        None => y_out_col.copy_from(y),
    }
}

pub(crate) fn write_state_out<Eqn>(
    problem: &OdeSolverProblem<Eqn>,
    state: &StateRef<'_, Eqn::V>,
    y_out: &mut <Eqn::V as DefaultDenseMatrix>::M,
    col: usize,
    tmp_nout: &mut Eqn::V,
) where
    Eqn: OdeEquations,
    Eqn::V: DefaultDenseMatrix,
{
    if problem.integrate_out {
        y_out.column_mut(col).copy_from(state.g);
    } else {
        write_output(&problem.eqn, state.y, state.t, y_out, col, tmp_nout);
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn solve<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    ret_y: &mut <Eqn::V as DefaultDenseMatrix>::M,
    ret_t: &mut Vec<Eqn::T>,
    tmp_nout: &mut Eqn::V,
    s: &mut S,
    final_time: Eqn::T,
    continue_after_reset: bool,
    mut reset: impl FnMut(&mut S, usize) -> Result<(), DiffsolError>,
    checkpointing: CheckpointMode,
    max_steps_between_checkpoints: usize,
) -> Result<
    (
        OdeSolverStopReason<Eqn::T>,
        Option<CheckpointingPath<Eqn, S::State>>,
    ),
    DiffsolError,
>
where
    Eqn::V: DefaultDenseMatrix,
{
    write_out(s, ret_y, ret_t, tmp_nout);
    s.set_stop_time(final_time)?;
    let has_reset = continue_after_reset && s.problem().eqn.reset().is_some();
    let mut checkpointing = CheckpointingRecorder::new(&*s, checkpointing);
    let mut nsteps = 0;
    // the state at the final time, during a search for a reset just after it
    let mut end = None;
    let stop_reason = loop {
        let reason = step_or_search(s, end.is_some())?;
        match reason.unwrap_or(OdeSolverStopReason::TstopReached) {
            OdeSolverStopReason::InternalTimestep => {
                if end.is_none() {
                    write_out(s, ret_y, ret_t, tmp_nout);
                }
                if let Some(checkpointing) = checkpointing.as_mut() {
                    checkpointing.record_sample(&*s)?;
                    nsteps += 1;
                    if nsteps > max_steps_between_checkpoints && end.is_none() {
                        checkpointing.checkpoint_and_restart_samples(s);
                        nsteps = 0;
                    }
                }
            }
            OdeSolverStopReason::TstopReached => {
                if end.is_some() {
                    break OdeSolverStopReason::TstopReached;
                }
                write_out(s, ret_y, ret_t, tmp_nout);
                if has_reset {
                    // (before the search, which changes the step size)
                    if let Some(checkpointing) = checkpointing.as_mut() {
                        checkpointing.record_sample(&*s)?;
                    }
                    end = search_after_last(s, final_time, false)?;
                }
                if end.is_none() {
                    break OdeSolverStopReason::TstopReached;
                }
            }
            OdeSolverStopReason::RootFound(t_root, root_idx) => {
                let after_final_time = end.take().is_some();
                if let Some(checkpointing) = checkpointing.as_mut() {
                    checkpointing.record_mid(&*s, t_root)?;
                }
                s.state_mut_back(t_root)?;
                if let Some(checkpointing) = checkpointing.as_mut() {
                    checkpointing.record_terminal_state(&*s);
                }
                if has_reset {
                    if let Some(checkpointing) = checkpointing.as_mut() {
                        checkpointing.finish_segment(SegmentEnd::Reset {
                            root_idx,
                            tstop: final_time,
                        });
                    }
                    reset(s, root_idx)?;
                    write_out(s, ret_y, ret_t, tmp_nout);
                    if let Some(checkpointing) = checkpointing.as_mut() {
                        checkpointing.start_segment_after_reset(s);
                        nsteps = 0;
                    }
                    if after_final_time || !continue_to(s, final_time)? {
                        end = search_after_last(s, final_time, true)?;
                        if end.is_none() {
                            break OdeSolverStopReason::TstopReached;
                        }
                    }
                } else {
                    write_out(s, ret_y, ret_t, tmp_nout);
                    if let Some(checkpointing) = checkpointing.as_mut() {
                        checkpointing.finish_segment(SegmentEnd::Stop {
                            root_idx,
                            tstop: final_time,
                        });
                    }
                    break OdeSolverStopReason::RootFound(t_root, root_idx);
                }
            }
        }
    };
    if !matches!(stop_reason, OdeSolverStopReason::RootFound(_, _)) {
        if let Some(end) = end {
            end_search(s, end);
            if let Some(checkpointing) = checkpointing.as_mut() {
                checkpointing.discard_samples_after(s.state().t);
            }
        }
        if let Some(checkpointing) = checkpointing.as_mut() {
            checkpointing.finish_terminal_segment(s)?;
        }
    }
    Ok((
        stop_reason,
        checkpointing.map(CheckpointingRecorder::into_checkpointers),
    ))
}

/// utility function to write out the solution at a given timepoint
/// This function is used by the `solve` method to write out the solution at a given timepoint.
fn write_out<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    s: &S,
    ret_y: &mut <Eqn::V as DefaultDenseMatrix>::M,
    ret_t: &mut Vec<Eqn::T>,
    tmp_nout: &mut Eqn::V,
) where
    Eqn::V: DefaultDenseMatrix,
{
    let t = s.state().t;
    let y = s.state().y;
    ret_t.push(t);
    let i = ret_t.len() - 1;
    if i >= ret_y.ncols() {
        const GROWTH_FACTOR: usize = 2;
        ret_y.resize_cols(GROWTH_FACTOR * ret_y.ncols());
    }
    let mut ret_y_col = ret_y.column_mut(i);
    match s.problem().eqn.out() {
        Some(out) => {
            if s.problem().integrate_out {
                ret_y_col.copy_from(s.state().g);
            } else {
                out.call_inplace(y, t, tmp_nout);
                ret_y_col.copy_from(tmp_nout);
            }
        }
        None => {
            if s.problem().integrate_out {
                ret_y_col.copy_from(s.state().g);
            } else {
                ret_y_col.copy_from(y);
            }
        }
    }
}

/// Utility function to allocate the return matrix for the `solve`
/// method
pub(crate) fn allocate_return<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    s: &S,
) -> Result<(<Eqn::V as DefaultDenseMatrix>::M, Eqn::V), DiffsolError>
where
    Eqn::V: DefaultDenseMatrix,
{
    let nrows = s.problem().eqn.nout();
    let ret = s
        .problem()
        .context()
        .dense_mat_zeros::<Eqn::V>(nrows, INITIAL_NCOLS);

    let tmp_nout = Eqn::V::zeros(s.problem().eqn.nout(), s.problem().context().clone());
    Ok((ret, tmp_nout))
}

/// Utility function to allocate the return matrix for the `solve_dense`
/// and `solve_dense_sensitivities` methods.
#[allow(clippy::type_complexity)]
pub(crate) fn dense_allocate_return<'a, Eqn: OdeEquations + 'a, S: OdeSolverMethod<'a, Eqn>>(
    s: &S,
    t_eval: &[Eqn::T],
) -> Result<(<Eqn::V as DefaultDenseMatrix>::M, Eqn::V, Eqn::V), DiffsolError>
where
    Eqn::V: DefaultDenseMatrix,
{
    let nrows = s.problem().eqn.nout();
    let ret = s
        .problem()
        .context()
        .dense_mat_zeros::<Eqn::V>(nrows, t_eval.len());

    check_t_eval(s, t_eval)?;
    let tmp_nout = Eqn::V::zeros(s.problem().eqn.nout(), s.problem().context().clone());
    let tmp_nstates = Eqn::V::zeros(
        s.problem().eqn.rhs().nstates(),
        s.problem().context().clone(),
    );
    Ok((ret, tmp_nout, tmp_nstates))
}

#[cfg(test)]
mod tests {
    use super::{after_root, before_root, columns_before_event};
    use crate::{
        matrix::dense_nalgebra_serial::NalgebraMat,
        ode_equations::test_models::hessian_models::{
            model_problem, HessModel, LogisticReset, LogisticRoot,
        },
    };

    #[test]
    fn columns_at_an_event() {
        fn columns<D: HessModel>(t_eval: &[f64], t_root: f64) -> usize {
            let problem = model_problem::<D, NalgebraMat<f64>>(&[2.0, 2.0, 1.0], 1e-8, 1e-8);
            columns_before_event(&problem, t_eval, t_root)
        }
        let t_eval = [0.5, 1.0 - 2e-9, 1.0 - 1e-9, 1.0 + 1e-9, 2.0];
        for (t_root, with_reset, with_stop) in [
            (0.4, 0, 0),
            (1.0 - 3e-9, 1, 1),
            (1.0, 1, 2),
            (1.0 + 2e-9, 1, 3),
            (1.5, 4, 4),
            (3.0, 5, 5),
        ] {
            assert_eq!(columns::<LogisticReset>(&t_eval, t_root), with_reset);
            assert_eq!(columns::<LogisticRoot>(&t_eval, t_root), with_stop);
        }
    }

    #[test]
    fn window_of_a_root() {
        let scales = [
            (0.0, 1e-9),
            (0.0, 1.0),
            (0.0, 1e4),
            (-24.0, 0.0),
            (1.0, 40.0),
        ];
        for (t0, t_root) in scales {
            let w = f64::EPSILON.sqrt() * f64::max(f64::abs(t_root), f64::abs(t0));
            for (offset, before, after) in [
                (-1.01 * w, true, false),
                (-0.99 * w, false, false),
                (0.0, false, false),
                (0.99 * w, false, false),
                (1.01 * w, false, true),
            ] {
                let t = t_root + offset;
                let actual = (before_root(t, t_root, t0), after_root(t, t_root, t0));
                assert_eq!(actual, (before, after));
            }
        }
    }
}
