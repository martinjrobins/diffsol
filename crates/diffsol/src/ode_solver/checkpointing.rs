use num_traits::FromPrimitive;
use std::cell::RefCell;

use crate::{
    error::DiffsolError, other_error, OdeEquations, OdeSolverMethod, OdeSolverState, Scalar, Vector,
};
use num_traits::{abs, One};

/// An interpolation of a [HermiteInterpolator] (of the state or of the sensitivities) at a time.
type InterpolateFn<V, T> = fn(&HermiteInterpolator<V>, T, &mut V) -> Option<()>;

/// Hermite interpolator for ODE solution trajectories.
///
/// This interpolator uses cubic Hermite interpolation based on solution values and
/// derivatives at discrete time points. It provides smooth interpolation between
/// checkpoints and is used internally by the checkpointing system for adjoint
/// sensitivity analysis.
#[derive(Clone)]
pub struct HermiteInterpolator<V>
where
    V: Vector,
{
    ys: Vec<V>,
    ydots: Vec<V>,
    /// the forward sensitivities and their time derivatives at each time point, if
    /// [Self::records_sens]
    ss: Vec<V>,
    sdots: Vec<V>,
    record_sens: bool,
    ts: Vec<V::T>,
}

impl<V> Default for HermiteInterpolator<V>
where
    V: Vector,
{
    fn default() -> Self {
        HermiteInterpolator {
            ys: Vec::new(),
            ydots: Vec::new(),
            ss: Vec::new(),
            sdots: Vec::new(),
            record_sens: false,
            ts: Vec::new(),
        }
    }
}

impl<V> HermiteInterpolator<V>
where
    V: Vector,
{
    /// Create a new Hermite interpolator with the given solution data.
    ///
    /// # Arguments
    /// - `ys`: Vector of solution values at each time point
    /// - `ydots`: Vector of solution derivatives (dy/dt) at each time point
    /// - `ts`: Vector of time points (must be sorted)
    ///
    /// # Notes
    /// All three vectors must have the same length. The time points should be
    /// sorted in increasing or decreasing order for proper interpolation.
    pub fn new(ys: Vec<V>, ydots: Vec<V>, ts: Vec<V::T>) -> Self {
        HermiteInterpolator {
            ys,
            ydots,
            ss: Vec::new(),
            sdots: Vec::new(),
            record_sens: false,
            ts,
        }
    }

    /// An empty interpolator that records the forward sensitivities on [Self::push] if
    /// `record_sens`.
    pub(crate) fn empty(record_sens: bool) -> Self {
        HermiteInterpolator {
            record_sens,
            ..Default::default()
        }
    }

    /// True if the interpolator holds the forward sensitivities.
    pub fn records_sens(&self) -> bool {
        self.record_sens
    }

    /// Get the last time point in the interpolator.
    ///
    /// # Returns
    /// The last time value, or `None` if the interpolator is empty.
    pub fn last_t(&self) -> Option<V::T> {
        if self.ts.is_empty() {
            return None;
        }
        Some(self.ts[self.ts.len() - 1])
    }

    /// Get the last time step size in the interpolator.
    ///
    /// # Returns
    /// The difference between the last two time points, or `None` if there are
    /// fewer than two time points.
    pub fn last_h(&self) -> Option<V::T> {
        let [.., t0, t1] = self.ts[..] else {
            return None;
        };
        // a segment after a reset at the last time has no length, and so no step
        (t0 != t1).then(|| t1 - t0)
    }

    /// Replace the samples with those of a new solve from `state0` to `state1`.
    ///
    /// `tstop` is the stop time of the forward solve that made the two states. Near a stop time a
    /// solver changes its step size, so the replay makes the same steps only with the same stop
    /// time. It is not used if there is nothing to solve, or with a fixed step size (a solver then
    /// does not accept a stop time).
    ///
    /// # Errors
    /// Returns an error if the solver fails.
    fn replay<'a, Eqn, Method, State>(
        &mut self,
        solver: &mut Method,
        state0: &State,
        state1: &State,
        tstop: V::T,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquations<V = V, T = V::T> + 'a,
        Method: OdeSolverMethod<'a, Eqn, State = State>,
        State: OdeSolverState<V>,
    {
        let state1_t = state1.as_ref().t;
        // overwrite the stored vectors in place and allocate only when the segment is longer
        self.clear();
        self.push(&state0.as_ref());

        solver.set_state(state0.clone());
        let fixed_step = solver.problem().ode_options.fixed_step;
        if state0.as_ref().t < state1_t && !fixed_step {
            solver.set_stop_time(tstop)?;
        }
        let mut result = Ok(());
        while solver.state().t < state1_t {
            if let Err(e) = solver.step() {
                result = Err(e);
                break;
            }
            self.push(&solver.state());
        }
        self.truncate_to_samples();
        result
    }

    /// Remove all the samples. The stored vectors stay allocated, and [Self::push] overwrites
    /// them.
    pub(crate) fn clear(&mut self) {
        self.ts.clear();
    }

    /// Add the state (and, if [Self::records_sens], the sensitivities) of `state` as the next
    /// sample.
    pub(crate) fn push(&mut self, state: &crate::StateRef<'_, V>) {
        let i = self.ts.len();
        Self::store_pair(&mut self.ys, &mut self.ydots, i, state.y, state.dy);
        if self.record_sens {
            Self::store_pair(&mut self.ss, &mut self.sdots, i, state.s, state.ds);
        }
        self.ts.push(state.t);
    }

    /// Free the stored vectors that are not samples.
    fn truncate_to_samples(&mut self) {
        let n = self.ts.len();
        self.ys.truncate(n);
        self.ydots.truncate(n);
        self.ss.truncate(n);
        self.sdots.truncate(n);
    }

    /// Take the samples out as an interpolator, and leave an empty interpolator with the same
    /// [Self::records_sens].
    pub(crate) fn take(&mut self) -> Self {
        self.truncate_to_samples();
        std::mem::replace(self, Self::empty(self.record_sens))
    }

    /// Write `x` and `dx` to entry `i` of `xs` and `dxs`, and allocate only if `i` is new.
    fn store_pair(xs: &mut Vec<V>, dxs: &mut Vec<V>, i: usize, x: &V, dx: &V) {
        if i < xs.len() {
            xs[i].copy_from(x);
            dxs[i].copy_from(dx);
        } else {
            xs.push(x.clone());
            dxs.push(dx.clone());
        }
    }

    /// Interpolate the solution at a given time point.
    ///
    /// Uses cubic Hermite interpolation to compute the solution value at time `t`.
    ///
    /// # Arguments
    /// - `t`: The time at which to interpolate
    /// - `y`: Output vector to store the interpolated solution
    ///
    /// # Returns
    /// `Some(())` if the interpolation succeeded (t is within range), `None` if
    /// t is outside the range of stored time points.
    pub fn interpolate(&self, t: V::T, y: &mut V) -> Option<()> {
        Self::hermite(&self.ts, &self.ys, &self.ydots, t, y)
    }

    /// Interpolate the forward sensitivities at a given time point, as [Self::interpolate].
    ///
    /// # Returns
    /// `None` if `t` is outside the range of stored time points, or if the interpolator does not
    /// hold the sensitivities.
    pub fn interpolate_sens(&self, t: V::T, s: &mut V) -> Option<()> {
        if !self.record_sens {
            return None;
        }
        Self::hermite(&self.ts, &self.ss, &self.sdots, t, s)
    }

    /// The cubic Hermite interpolant of the values `us` with derivatives `fs` at the times `ts`.
    fn hermite(ts: &[V::T], us: &[V], fs: &[V], t: V::T, y: &mut V) -> Option<()> {
        if t < ts[0] || t > ts[ts.len() - 1] {
            return None;
        }
        if t == ts[0] {
            y.copy_from(&us[0]);
            return Some(());
        }
        // ts is strictly increasing, so a binary search gives the first t0 > t
        let idx = ts.partition_point(|&t0| t0 <= t).min(ts.len() - 1);
        let t0 = ts[idx - 1];
        let t1 = ts[idx];
        let h = t1 - t0;
        let theta = (t - t0) / h;
        let u0 = &us[idx - 1];
        let u1 = &us[idx];
        let f0 = &fs[idx - 1];
        let f1 = &fs[idx];

        // p(theta) = theta * (theta - 1) * Q(theta) + (1 - theta) * u0 + theta * u1, where
        // Q(theta) = (1 - 2 theta) (u1 - u0) + h (theta - 1) f0 + h theta f1
        let two = V::T::from_f64(2.0).unwrap();
        let c_du = V::T::one() - two * theta;
        let c_f0 = h * (theta - V::T::one());
        let c_f1 = h * theta;
        let c_q = theta * (theta - V::T::one());
        let c_u0 = V::T::one() - theta;
        y.for_each_elem([u0, u1, f0, f1], move |y, [u0, u1, f0, f1], _lane, i| {
            let q = c_f0 * f0[i] + c_du * (u1[i] - u0[i]) + c_f1 * f1[i];
            *y = c_u0 * u0[i] + c_q * q + theta * u1[i];
        });
        Some(())
    }
}

/// How a checkpointing segment starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentStart {
    /// At the first state of a solve.
    Initial,
    /// After a reset: the segment continues the solve of the segment before it. The dense forward
    /// solve writes the output at the time of a reset before it applies the reset, so data exactly
    /// at the start of this segment belongs to the segment before it
    /// ([crate::AdjointOdeSolverMethod::solve_adjoint_backwards_pass]).
    Reset,
}

/// How a checkpointing segment ends. `tstop` is the stop time of the forward solve, at or after
/// the root.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SegmentEnd<T> {
    /// At the stop time of the solve.
    Time,
    /// At root `root_idx`, where a reset was applied. The next segment of the path starts after
    /// the reset ([SegmentStart::Reset]).
    Reset { root_idx: usize, tstop: T },
    /// At root `root_idx`, where the solve stopped (with no reset). The time of the root changes
    /// with the parameters, and the first- and second-order adjoint passes include this change
    /// ([crate::AdjointOdeSolverMethod::solve_adjoint_backwards_pass],
    /// [crate::Adjoint2OdeSolverMethod::solve_adjoint2_backwards_pass]).
    ///
    /// A staged solve ([crate::OdeSolverMethod::solve_soln_with_checkpointing]) stops at each
    /// root and records this end. If the staged solve then continues on the same path, the end
    /// becomes [SegmentEnd::Reset]. If it does not, and the problem has a reset, a root at `tstop`
    /// is the end of the solve at a fixed time, with no change of the stop time.
    Stop { root_idx: usize, tstop: T },
}

/// Checkpointing system for adjoint sensitivity analysis.
///
/// This struct manages checkpoints of an ODE solution for use in adjoint sensitivity
/// computation. It stores solution states at discrete checkpoints and uses Hermite
/// interpolation between them to provide solution values at arbitrary time points
/// during the backward adjoint solve.
///
/// The checkpointing system uses a two-level interpolation strategy:
/// 1. Checkpoints: Discrete saved states of the ODE solution
/// 2. Segments: Hermite interpolators that densely sample between adjacent checkpoints
///
/// When interpolating at a time point, the system first checks if it's in the current
/// segment. If not, it re-solves the ODE between the appropriate checkpoints to create
/// a new segment, then interpolates within that segment.
pub struct Checkpointing<Eqn, State>
where
    Eqn: OdeEquations,
    State: OdeSolverState<Eqn::V>,
{
    checkpoints: Vec<State>,
    segment: RefCell<HermiteInterpolator<Eqn::V>>,
    previous_segment: RefCell<Option<HermiteInterpolator<Eqn::V>>>,
    start: SegmentStart,
    end: SegmentEnd<Eqn::T>,
}

pub type CheckpointingPath<Eqn, State> = Vec<Checkpointing<Eqn, State>>;

impl<Eqn, State> Clone for Checkpointing<Eqn, State>
where
    Eqn: OdeEquations,
    State: OdeSolverState<Eqn::V>,
{
    fn clone(&self) -> Self {
        Checkpointing {
            checkpoints: self.checkpoints.clone(),
            segment: RefCell::new(self.segment.borrow().clone()),
            previous_segment: RefCell::new(self.previous_segment.borrow().clone()),
            start: self.start,
            end: self.end,
        }
    }
}

impl<Eqn, State> Checkpointing<Eqn, State>
where
    Eqn: OdeEquations,
    State: OdeSolverState<Eqn::V>,
{
    /// Create a new checkpointing system.
    ///
    /// # Arguments
    /// - `solver`: The forward solver to use for re-solving segments
    /// - `start_idx`: Index of the checkpoint to start from (must be < checkpoints.len() - 1)
    /// - `checkpoints`: Vector of saved solution states (must have at least 2 elements)
    /// - `segment`: Optional pre-computed Hermite interpolator for the initial segment given by `start_idx`.
    ///   If `None`, the segment between `checkpoints[start_idx]` and `checkpoints[start_idx+1]`
    ///   will be computed automatically, with the time of the last checkpoint as the stop time.
    ///
    /// # Panics
    /// Panics if `checkpoints.len() < 2` or if `start_idx >= checkpoints.len() - 1`.
    ///
    pub fn new<'a, Method>(
        solver: Option<&mut Method>,
        start_idx: usize,
        checkpoints: Vec<State>,
        segment: Option<HermiteInterpolator<Eqn::V>>,
    ) -> Self
    where
        Eqn: 'a,
        Method: OdeSolverMethod<'a, Eqn, State = State>,
    {
        if checkpoints.len() < 2 {
            panic!("Checkpoints must have at least 2 elements");
        }
        if start_idx >= checkpoints.len() - 1 {
            panic!("start_idx must be less than checkpoints.len() - 1");
        }
        let segment = segment.unwrap_or_else(|| {
            let solver =
                solver.expect("solver is required when no initial checkpoint segment is provided");
            let mut segment = HermiteInterpolator::default();
            segment
                .replay(
                    solver,
                    &checkpoints[start_idx],
                    &checkpoints[start_idx + 1],
                    checkpoints[checkpoints.len() - 1].as_ref().t,
                )
                .unwrap();
            segment
        });
        let segment = RefCell::new(segment);
        let previous_segment = RefCell::new(None);
        Checkpointing {
            checkpoints,
            segment,
            previous_segment,
            start: SegmentStart::Initial,
            end: SegmentEnd::Time,
        }
    }

    pub(crate) fn set_end(&mut self, end: SegmentEnd<Eqn::T>) {
        self.end = end;
    }

    pub(crate) fn set_start(&mut self, start: SegmentStart) {
        self.start = start;
    }

    /// The solve continued after the end of this segment: a stop at a root becomes a reset.
    pub(crate) fn continue_after_end(&mut self) {
        if let SegmentEnd::Stop { root_idx, tstop } = self.end {
            self.end = SegmentEnd::Reset { root_idx, tstop };
        }
    }

    /// How this segment starts.
    pub fn start(&self) -> SegmentStart {
        self.start
    }

    /// How this segment ends.
    pub fn end(&self) -> SegmentEnd<Eqn::T> {
        self.end
    }

    /// The stop time of the forward solve that made the checkpoints. The replay uses it.
    pub(crate) fn tstop(&self) -> Eqn::T {
        match self.end {
            SegmentEnd::Time => self.end_t(),
            SegmentEnd::Reset { tstop, .. } | SegmentEnd::Stop { tstop, .. } => tstop,
        }
    }

    /// The root index if this segment ends at a root where a reset was applied.
    pub fn terminal_reset_root_idx(&self) -> Option<usize> {
        match self.end {
            SegmentEnd::Reset { root_idx, .. } => Some(root_idx),
            _ => None,
        }
    }

    /// True if [Self::interpolate] and [Self::interpolate_sens] can need a solver, to rebuild the
    /// solution between two checkpoints.
    ///
    /// The solution between one pair of checkpoints is always in memory. Thus a solver is not
    /// necessary if there are only two checkpoints, for example for a solve with no more steps
    /// than `max_steps_between_checkpoints`.
    pub fn needs_solver(&self) -> bool {
        self.checkpoints.len() > 2
    }

    pub fn first_checkpoint(&self) -> &State {
        &self.checkpoints[0]
    }

    pub fn last_checkpoint(&self) -> &State {
        &self.checkpoints[self.checkpoints.len() - 1]
    }

    /// Get the last (most recent) time point in the current segment.
    ///
    /// # Returns
    /// The last time value in the current interpolation segment.
    ///
    /// # Panics
    /// Panics if the segment is empty (should never happen with valid construction).
    pub fn last_t(&self) -> Eqn::T {
        self.segment
            .borrow()
            .last_t()
            .expect("segment should not be empty")
    }

    pub fn first_t(&self) -> Eqn::T {
        self.checkpoints[0].as_ref().t
    }

    pub fn end_t(&self) -> Eqn::T {
        self.checkpoints[self.checkpoints.len() - 1].as_ref().t
    }

    /// Get the last time step size in the current segment.
    ///
    /// # Returns
    /// The difference between the last two time points in the current segment,
    /// or `None` if the segment has fewer than two points.
    pub fn last_h(&self) -> Option<Eqn::T> {
        self.segment.borrow().last_h()
    }

    /// Interpolate the solution at a given time point.
    ///
    /// This method provides the forward solution value at time `t` for use during
    /// the backward adjoint solve. It first checks if `t` is within the current
    /// or previous segment. If not, it identifies the appropriate checkpoint interval,
    /// re-solves the ODE between those checkpoints to create a new segment, and then
    /// interpolates within that segment.
    ///
    /// # Arguments
    /// - `t`: The time at which to interpolate the solution
    /// - `y`: Output vector to store the interpolated solution
    ///
    /// # Returns
    /// - `Ok(())` if interpolation succeeded
    /// - `Err(...)` if `t` is outside the range of checkpoints (beyond roundoff tolerance)
    ///   or if re-solving the ODE fails
    ///
    /// # Notes
    /// A `t` outside the checkpoint range by no more than [Self::roundoff] moves to the nearest
    /// end of the range, before the search of the cached segments.
    pub fn interpolate<'a, Method>(
        &self,
        solver: Option<&mut Method>,
        t: Eqn::T,
        y: &mut Eqn::V,
    ) -> Result<(), DiffsolError>
    where
        Eqn: 'a,
        Method: OdeSolverMethod<'a, Eqn, State = State>,
    {
        self.interpolate_with(solver, t, y, HermiteInterpolator::interpolate)
    }

    /// True if the segments hold the forward sensitivities (see
    /// [crate::SensitivitiesOdeSolverMethod::solve_with_sens_checkpointing]).
    pub fn records_sens(&self) -> bool {
        self.segment.borrow().records_sens()
    }

    /// Interpolate the forward sensitivities at a given time point, as [Self::interpolate]. To
    /// rebuild a segment, `solver` must solve the forward sensitivities.
    ///
    /// # Errors
    /// As [Self::interpolate], and if the segments do not hold the sensitivities.
    pub fn interpolate_sens<'a, Method>(
        &self,
        solver: Option<&mut Method>,
        t: Eqn::T,
        s: &mut Eqn::V,
    ) -> Result<(), DiffsolError>
    where
        Eqn: 'a,
        Method: OdeSolverMethod<'a, Eqn, State = State>,
    {
        if !self.records_sens() {
            return Err(other_error!(
                "the checkpoints do not hold the forward sensitivities"
            ));
        }
        self.interpolate_with(solver, t, s, HermiteInterpolator::interpolate_sens)
    }

    /// The rounding error allowed in a time `t` at the ends of these checkpoints:
    /// `100 ε (|t| + span)`, with `span` the time between the first and the last checkpoint.
    ///
    /// A solver that stops at an end computes its time from steps that are no longer than the
    /// span, so its rounding error is of order `ε (|t| + span)`, also near `t = 0`. The span
    /// does not change when a segment is rebuilt, so the tolerance does not change either.
    pub fn roundoff(&self, t: Eqn::T) -> Eqn::T {
        let span = abs(self.end_t() - self.first_t());
        Eqn::T::from_f64(100.0).unwrap() * Eqn::T::EPSILON * (abs(t) + span)
    }

    /// Move `t` to the nearest end of the checkpoints if it is outside them by no more than
    /// [Self::roundoff].
    ///
    /// # Errors
    /// Returns an error if `t` is outside the checkpoints by more than [Self::roundoff].
    fn snap(&self, t: Eqn::T) -> Result<Eqn::T, DiffsolError> {
        let (first_t, end_t) = (self.first_t(), self.end_t());
        let tol = self.roundoff(t);
        if t < first_t - tol || t > end_t + tol {
            return Err(other_error!("t is outside of the checkpoints"));
        }
        Ok(if t < first_t {
            first_t
        } else if t > end_t {
            end_t
        } else {
            t
        })
    }

    /// Find (or rebuild) the segment that holds `t`, and interpolate it with `interp`. A `t`
    /// within [Self::roundoff] of an end moves to that end first, so it uses a cached segment
    /// that holds the end.
    fn interpolate_with<'a, Method>(
        &self,
        solver: Option<&mut Method>,
        t: Eqn::T,
        y: &mut Eqn::V,
        interp: InterpolateFn<Eqn::V, Eqn::T>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: 'a,
        Method: OdeSolverMethod<'a, Eqn, State = State>,
    {
        let t = self.snap(t)?;
        {
            let segment = self.segment.borrow();
            if interp(&segment, t, y).is_some() {
                return Ok(());
            }
        }

        {
            let previous_segment = self.previous_segment.borrow();
            if let Some(previous_segment) = previous_segment.as_ref() {
                if interp(previous_segment, t, y).is_some() {
                    return Ok(());
                }
            }
        }

        // else find idx of segment
        let idx = self
            .checkpoints
            .iter()
            .skip(1)
            .position(|state| state.as_ref().t > t)
            .expect("t is not in checkpoints");
        let solver = solver.ok_or_else(|| {
            other_error!("solver is required to rebuild checkpoint interpolation segments")
        })?;
        if self.previous_segment.borrow().is_none() {
            let record_sens = self.records_sens();
            self.previous_segment
                .replace(Some(HermiteInterpolator::empty(record_sens)));
        }
        let mut previous_segment = self.previous_segment.borrow_mut();
        let mut segment = self.segment.borrow_mut();
        previous_segment.as_mut().unwrap().replay(
            solver,
            &self.checkpoints[idx],
            &self.checkpoints[idx + 1],
            self.tstop(),
        )?;
        std::mem::swap(&mut *segment, previous_segment.as_mut().unwrap());
        interp(&segment, t, y).unwrap();
        Ok(())
    }
}

#[cfg(test)]
mod tests {

    use crate::{
        matrix::dense_nalgebra_serial::NalgebraMat,
        ode_equations::test_models::robertson::robertson, NalgebraLU, NoCheckpointingSolver,
        OdeEquations, OdeSolverMethod, Vector,
    };

    use super::{Checkpointing, HermiteInterpolator};

    /// The replay from each checkpoint makes the steps of the forward solve again, so it ends
    /// exactly at the next checkpoint. If not, the interpolated solution has a jump there, and the
    /// error test of the adjoint of a DAE can fail for all step sizes.
    #[test]
    fn replay_ends_at_the_next_checkpoint() {
        use crate::{
            ode_equations::test_models::hessian_models::{
                model_problem, Logistic, LogisticDaeRoot, ModelEqn, Robertson,
            },
            DefaultSolver, OdeSolverState,
        };
        type M = NalgebraMat<f64>;
        type Ls = <M as DefaultSolver>::LS;
        macro_rules! check {
            ($model:ty, $p:expr, $t_final:expr, $($solver:tt)+) => {
                // with and without the proportional term, which uses the error of the last step
                for pi_p in [0.0, 0.4] {
                for tol in [1e-4, 1e-6, 1e-8, 1e-10] {
                    for max_steps in [3, 5, 10, 20, 40] {
                        let mut problem = model_problem::<$model, M>(&$p, tol, tol);
                        problem.ode_options.pi_control_proportional = pi_p;
                        let (path, _, _, _) = problem
                            .$($solver)+()
                            .unwrap()
                            .solve_with_checkpointing($t_final, Some(max_steps))
                            .unwrap();
                        let mut solver = problem.$($solver)+().unwrap();
                        // a new path with no segment replays the one at `start_idx`
                        let checkpoints = path[0].checkpoints.clone();
                        for start_idx in checkpoints.len().saturating_sub(3)..checkpoints.len() - 1 {
                            let new = Checkpointing::<ModelEqn<$model, M>, _>::new(
                                Some(&mut solver),
                                start_idx,
                                checkpoints.clone(),
                                None,
                            );
                            assert_eq!(new.last_t(), checkpoints[start_idx + 1].as_ref().t);
                        }
                        let mut segment = HermiteInterpolator::default();
                        // backwards, as the adjoint pass
                        for pair in path[0].checkpoints.windows(2).rev() {
                            segment
                                .replay(&mut solver, &pair[0], &pair[1], path[0].tstop())
                                .unwrap();
                            let end = pair[1].as_ref();
                            let what = format!(
                                "{} at t = {}, tolerance {tol}, {max_steps} steps, {pi_p}",
                                stringify!($($solver)+),
                                end.t
                            );
                            assert_eq!(segment.last_t(), Some(end.t), "{what}");
                            let y = segment.ys.last().unwrap().clone_as_vec();
                            assert_eq!(y, end.y.clone_as_vec(), "{what}");
                        }
                    }
                }
                }
            };
        }
        let robertson = [0.04, 1e4, 3e7];
        check!(LogisticDaeRoot, [2.0, 2.0, 1.0], 0.6, bdf::<Ls>);
        check!(LogisticDaeRoot, [2.0, 2.0, 1.0], 0.6, tr_bdf2::<Ls>);
        check!(Robertson<false>, robertson, 400.0, bdf::<Ls>);
        check!(Robertson<false>, robertson, 400.0, tr_bdf2::<Ls>);
        check!(Logistic, [2.0, 2.0, 0.3], 3.0, tsit45);
    }

    /// A solve that stops at a root just before its stop time: the stop time changes the last steps,
    /// so the replay of the last interval must use it too.
    #[test]
    fn replay_before_a_root_uses_the_stop_time() {
        use crate::{
            ode_equations::test_models::hessian_models::{model_problem, LogisticRoot},
            DefaultSolver, NalgebraVec, OdeSolverState, SegmentEnd,
        };
        type M = NalgebraMat<f64>;
        type Ls = <M as DefaultSolver>::LS;
        let problem = model_problem::<LogisticRoot, M>(&[2.0, 2.0, 1.0], 1e-10, 1e-10);
        macro_rules! check {
            ($($solver:tt)+) => {
                let mut solver = problem.$($solver)+().unwrap();
                let (path, _, _, _) = solver.solve_with_checkpointing(10.0, None).unwrap();
                let t_final = path[0].end_t() + 1e-4;
                let name = stringify!($($solver)+);
                // the stop time only has an effect if the last interval has more than one step
                for max_steps in 1..=4 {
                    let mut solver = problem.$($solver)+().unwrap();
                    let (path, _, _, _) = solver
                        .solve_with_checkpointing(t_final, Some(max_steps))
                        .unwrap();
                    let path = &path[0];
                    assert!(matches!(path.end(), SegmentEnd::Stop { .. }));
                    let n = path.checkpoints.len();
                    assert!(n >= 4, "{name}: {n} checkpoints");
                    // the first two intervals replace the recorded one, so the last one is a replay
                    let mut y = NalgebraVec::zeros(1, *problem.context());
                    for i in [0, 1, n - 2] {
                        let [t0, t1] = [i, i + 1].map(|i| path.checkpoints[i].as_ref().t);
                        let t = 0.5 * (t0 + t1);
                        path.interpolate(Some(&mut solver), t, &mut y).unwrap();
                    }
                    let last_t = path.last_t();
                    assert!(
                        last_t <= t_final + 1e-12,
                        "{name}, {max_steps} steps: {last_t} > {t_final}"
                    );
                }
            };
        }
        check!(bdf::<Ls>);
        check!(tr_bdf2::<Ls>);
        check!(tsit45);
    }

    #[test]
    fn test_checkpointing() {
        type M = NalgebraMat<f64>;
        type LS = NalgebraLU<f64>;
        let (problem, soln) = robertson::<M>(false);
        let t_final = soln.solution_points.last().unwrap().t;
        let n_steps = 30;
        let mut solver = problem.bdf::<LS>().unwrap();
        let mut checkpoints = vec![solver.checkpoint()];
        let mut i = 0;
        let mut ys = Vec::new();
        let mut ts = Vec::new();
        let mut ydots = Vec::new();
        while solver.state().t < t_final {
            ts.push(solver.state().t);
            ys.push(solver.state().y.clone());
            ydots.push(solver.state().dy.clone());
            solver.step().unwrap();
            i += 1;
            if i % n_steps == 0 && solver.state().t < t_final {
                checkpoints.push(solver.checkpoint());
                ts.clear();
                ys.clear();
                ydots.clear();
            }
        }
        checkpoints.push(solver.checkpoint());
        let segment = HermiteInterpolator::new(ys, ydots, ts);
        let checkpointer = Checkpointing::new(
            Some(&mut solver),
            checkpoints.len() - 2,
            checkpoints,
            Some(segment),
        );
        assert!(checkpointer.needs_solver());
        let mut y = soln.solution_points.last().unwrap().state.clone();
        checkpointer
            .interpolate::<NoCheckpointingSolver<_, _>>(None, checkpointer.last_t(), &mut y)
            .unwrap();
        let err = checkpointer
            .interpolate::<NoCheckpointingSolver<_, _>>(None, soln.solution_points[0].t, &mut y)
            .unwrap_err();
        assert!(err
            .to_string()
            .contains("solver is required to rebuild checkpoint interpolation segments"));
        for point in soln.solution_points.iter().rev() {
            checkpointer
                .interpolate(Some(&mut solver), point.t, &mut y)
                .unwrap();
            y.assert_eq_norm(&point.state, &problem.atol, problem.rtol, 10.0);
        }
    }

    /// With only two checkpoints, all the solution is in memory.
    #[test]
    fn two_checkpoints_do_not_need_a_solver() {
        type M = NalgebraMat<f64>;
        type LS = NalgebraLU<f64>;
        let (problem, soln) = robertson::<M>(false);
        let (path, _, ts, _) = problem
            .bdf::<LS>()
            .unwrap()
            .solve_with_checkpointing(1.0, None)
            .unwrap();
        assert_eq!(path.len(), 1);
        assert!(!path[0].needs_solver());
        let mut y = soln.solution_points[0].state.clone();
        for t in ts {
            path[0]
                .interpolate::<NoCheckpointingSolver<_, _>>(None, t, &mut y)
                .unwrap();
        }
    }

    /// The checkpoints of a solve with the forward sensitivities interpolate the sensitivities,
    /// also in segments that the replay solver rebuilds.
    #[test]
    fn test_sens_checkpointing() {
        use crate::{
            ode_equations::test_models::hessian_models::{model_problem, Logistic},
            SensitivitiesOdeSolverMethod,
        };
        type M = NalgebraMat<f64>;
        type LS = NalgebraLU<f64>;
        let mut problem = model_problem::<Logistic, M>(&[1.2, 2.0, 0.3], 1e-8, 1e-8);
        // the sensitivities in error control, so that two solves with different steps (a
        // checkpoint updates the Jacobian) agree. The Hermite interpolant of the checkpoints and
        // the solver's own interpolant differ by about 2e-5 here, for y as well as for s
        problem.sens_rtol = Some(1e-8);
        problem.sens_atol = Some(Vector::from_element(1, 1e-8, *problem.context()));
        let t_final = 3.0;

        // the reference: the sensitivities at the end and the middle of each step
        let mut reference = Vec::new();
        let mut solver = problem.bdf_sens::<LS>().unwrap();
        solver.set_stop_time(t_final).unwrap();
        loop {
            let t0 = solver.state().t;
            let reason = solver.step().unwrap();
            let t1 = solver.state().t;
            let t_mid = 0.5 * (t0 + t1);
            reference.push((t_mid, solver.interpolate_sens(t_mid).unwrap()));
            reference.push((t1, solver.state().s.clone()));
            if reason == crate::OdeSolverStopReason::TstopReached {
                break;
            }
        }

        let mut solver = problem.bdf_sens::<LS>().unwrap();
        let (path, _, _, _) = solver
            .solve_with_sens_checkpointing(t_final, Some(5))
            .unwrap();
        assert_eq!(path.len(), 1);
        let checkpointer = &path[0];
        assert!(checkpointer.records_sens());
        let mut s = reference[0].1.clone();
        // backwards, as the adjoint pass, so the solver rebuilds the segments
        for (t, s_ref) in reference.iter().rev() {
            checkpointer
                .interpolate_sens(Some(&mut solver), *t, &mut s)
                .unwrap();
            let (got, want) = (s.clone_as_vec(), s_ref.clone_as_vec());
            for (g, w) in got.iter().zip(want.iter()) {
                assert!(
                    (g - w).abs() <= 1e-4 * (1.0 + w.abs()),
                    "t = {t}: {g} != {w}"
                );
            }
        }

        // checkpoints without the sensitivities do not interpolate them
        let mut solver = problem.bdf::<LS>().unwrap();
        let (path, _, _, _) = solver.solve_with_checkpointing(t_final, Some(5)).unwrap();
        assert!(!path[0].records_sens());
        assert!(path[0]
            .interpolate_sens(Some(&mut solver), 1.0, &mut s)
            .is_err());
    }

    #[test]
    #[should_panic(expected = "solver is required when no initial checkpoint segment is provided")]
    fn test_checkpointing_requires_solver_without_initial_segment() {
        fn new_without_solver_panics<'a, Eqn, Method>(
            _solver: &Method,
            checkpoints: Vec<Method::State>,
        ) where
            Eqn: OdeEquations + 'a,
            Method: OdeSolverMethod<'a, Eqn>,
        {
            let _ = Checkpointing::<Eqn, Method::State>::new::<Method>(None, 0, checkpoints, None);
        }

        type M = NalgebraMat<f64>;
        type LS = NalgebraLU<f64>;
        let (problem, _soln) = robertson::<M>(false);
        let mut solver = problem.bdf::<LS>().unwrap();
        let checkpoints = vec![solver.checkpoint(), solver.checkpoint()];
        new_without_solver_panics(&solver, checkpoints);
    }
}
