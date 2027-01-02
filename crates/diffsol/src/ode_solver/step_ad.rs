//! Reverse-mode derivatives of single accepted solver steps.
//!
//! These differentiate what the solver actually computed ("discretise-then-optimise"), in
//! contrast to the continuous adjoint equations of [crate::AdjointOdeSolverMethod]. Error
//! control is not differentiated: the step size, the order and the accept/reject decisions of
//! each step are treated as fixed, and only the accepted attempt contributes.
//!
//! Cotangents have the same type as the solver state, `Self::State`. What they hold, and which
//! of their fields are read, depends on the solver; see its implementation. Allocate them with
//! [crate::OdeSolverState::zeros_like].
//!
//! A cotangent can carry several directions at once in its batch lanes: allocate it with
//! [crate::OdeSolverState::zeros_like_with_directions], which gives it `n` lanes for each lane of
//! the state, with lane `b * n + k` holding direction `k` of batch `b`. The parameter cotangent
//! `p_bar` then has one lane per cotangent lane. Every direction shares the step's linear
//! solves, which iterate until the worst of them has converged.
//!
//! A reverse-mode pass saves a [crate::OdeSolverMethod::state_clone] after every step, then
//! pulls a cotangent back through the steps that ended at them, in reverse:
//! ```ignore
//! for end in checkpoints.iter().rev() {
//!     solver.step_vjp(end, &mut cotangent, &mut p_bar)?;
//! }
//! ```
//! A cotangent of a value interpolated within a step is added to the cotangent at the step's
//! end with [StepVjp::interpolate_vjp], before pulling it back through the step. If the pass
//! started at the problem's initial time, [StepVjp::initial_state_vjp] then adds the
//! derivative of the initial state with respect to the parameters to `p_bar`.
//! [StepVjp::solve_dense_vjp] does all of this for a loss summed over a set of times: the
//! forward solve, the checkpoints, the pull back and the derivative of the initial state. It also
//! differentiates resets and stops at roots.
//!
//! At a root, the time of the event changes with the parameters. This change is differentiated with
//! the formula of the continuous problem, the transpose of the jump of the forward sensitivities at
//! a reset or a stop, while the step sizes stay fixed. So with events the gradient is that of
//! [crate::SensitivitiesOdeSolverMethod::solve_dense_sensitivities], and it agrees with finite
//! differences of the solve only to the solver tolerances.
//!
//! If the equations change at a reset, for example with [crate::OdeEquations::set_model_index], each
//! segment of the solve between two resets needs its own solver. Solve forwards with
//! [StepVjp::solve_soln_vjp], which returns at each root and applies the reset at the start of the
//! next stage:
//! ```ignore
//! let mut solver = problem.bdf::<LS>()?;
//! let mut tape = DenseVjpTape::new(&solver);
//! while !soln.is_complete() {
//!     solver = solver.solve_soln_vjp(&mut soln, &mut tape)?;
//!     let Some((_, root_idx)) = tape.stop() else { break };
//!     let state = solver.into_state();
//!     problem.eqn_mut().set_model_index(root_idx);
//!     solver = problem.bdf_solver::<LS>(state)?;
//! }
//! drop(solver); // it borrows the problem
//! ```
//! Then solve backwards with a [VjpPass]:
//! ```ignore
//! let mut pass = VjpPass::new(&problem, &tape, &dgdu_eval)?;
//! while let Some(segment) = pass.next_segment() {
//!     // the equations of this segment: those after the reset at `tape.reset_root_idx(segment)`
//!     problem.eqn_mut().set_model_index(tape.reset_root_idx(segment).unwrap_or(0));
//!     let mut solver = problem.bdf_solver::<LS>(tape.segment_end(segment).clone())?;
//!     solver.solve_dense_vjp_bkwd_segment(&mut pass)?;
//! }
//! let gradient = pass.into_gradient()?;
//! ```
//!
//! For the forward mode, use the forward sensitivities of
//! [crate::SensitivitiesOdeSolverMethod]. They differentiate the same steps the same way: for
//! [crate::Bdf] and [crate::Sdirk] both are solved to the same `derivative_solve_tolerance` (see
//! [crate::OdeSolverOptions]), so the two agree as closely as that tolerance allows. For
//! [crate::ExplicitRk] neither needs a solve, so they agree to rounding. Leave the
//! sensitivities out of error control (the default, see [crate::OdeBuilder::sens_rtol]) for the
//! steps to be those of a run without them, as long as no sensitivity solve fails. For a
//! Jacobian-vector product in chosen directions, instead of one sensitivity for each parameter, give
//! the directions with [crate::OdeBuilder::sens_seed].
//!
//! For second derivatives, see [crate::StepVjp2].

use crate::linear_solver::solve_with_matrix;
use crate::ode_equations::one_sided_time_derivative;
use crate::ode_solver::adjoint_reset::AdjointResetPlus;
use crate::ode_solver::adjoint_stop::terminal_root_correction;
use crate::ode_solver::method::{before_root, write_output};
use crate::ode_solver::sensitivities::dense_loop;
use crate::ode_solver::sensitivities_reset::ResetEvent;
use crate::ode_solver::solution::{Solution, SolutionMode};
use crate::ode_solver::state::consistent_derivative_matrix;
use crate::{
    error::{DiffsolError, OdeSolverError},
    ode_solver_error, scale, ConstantOpSensAdjoint, Context, DefaultDenseMatrix, DenseMatrix,
    LinearOp, LinearSolver, Matrix, MatrixCommon, NonLinearOpAdjoint, NonLinearOpJacobian,
    NonLinearOpSensAdjoint, OdeEquations, OdeEquationsImplicitAdjoint, OdeSolverMethod,
    OdeSolverProblem, OdeSolverState, OdeSolverStopReason, Op, Vector, VectorIndex, VectorViewMut,
};
use num_traits::{One, Zero};
use std::cell::Cell;
use std::marker::PhantomData;
use std::ops::{AddAssign, Range, SubAssign};

/// What [StepVjp::solve_dense_vjp_fwd] (or the stages of [StepVjp::solve_soln_vjp]) keeps for
/// [StepVjp::solve_dense_vjp_bkwd]: the state the solve started from, the state after every step,
/// and, for each time of `t_eval`, the step that reached it and (for a model with an output
/// function) the state there. It also keeps the states before and after each reset, and the state
/// at a stop.
///
/// `S` is the state type of the solver that made it, which must also do the backward pass.
#[derive(Clone)]
pub struct DenseVjpTape<V: Vector, S> {
    pub(crate) start: S,
    pub(crate) checkpoints: Vec<S>,
    pub(crate) t_eval: Vec<V::T>,
    /// for each time of `t_eval`
    pub(crate) records: Vec<TapeRecord<V>>,
    /// in time order, at most one for each step
    pub(crate) events: Vec<TapeEvent<S>>,
    pub(crate) starts_at_t0: bool,
    /// the steps and the resets differentiated the forward sensitivities of the states: the tape is
    /// from [crate::StepVjp2::solve_dense_vjp2_fwd] or [crate::StepVjp2::solve_soln_vjp2]
    pub(crate) with_sens: bool,
    /// the values before the reset at the last root, which [crate::StepVjp2::solve_soln_vjp2]
    /// applies at the start of its next stage
    pub(crate) pending_reset: Option<ResetEvent<V>>,
}

/// A root at which a [DenseVjpTape] applied a reset or stopped.
#[derive(Clone)]
pub(crate) struct TapeEvent<S> {
    /// the root is within the step that ended at checkpoint `nsteps - 1`
    pub(crate) nsteps: usize,
    pub(crate) root_idx: usize,
    /// the consistent state at the root, before a reset
    pub(crate) minus: S,
    /// the state after the reset, or `None` if the solve stopped at the root, or did not continue
    /// after it yet
    pub(crate) plus: Option<S>,
}

/// What a [DenseVjpTape] keeps for a time `t_i`.
#[derive(Clone)]
pub(crate) struct TapeRecord<V: Vector> {
    /// `t_i`, or the end of the step that reached it if `t_i` is past it by roundoff
    pub(crate) t: V::T,
    /// the number of checkpoints when `t_i` was reached, or `None` if the value at `t_i` is the
    /// state at the start of a segment (the initial state, or that after a reset)
    pub(crate) nsteps: Option<usize>,
    /// `y(t_i)`, if the model has an output function
    pub(crate) y: Option<V>,
    /// the forward sensitivities at `t_i`, if the model has an output function and the tape is
    /// from [crate::StepVjp2::solve_dense_vjp2_fwd] or [crate::StepVjp2::solve_soln_vjp2]
    pub(crate) s: Option<V>,
}

impl<V: Vector, S: OdeSolverState<V>> DenseVjpTape<V, S> {
    /// An empty tape for a forward solve with [StepVjp::solve_soln_vjp] or
    /// [crate::StepVjp2::solve_soln_vjp2] from the state of `solver`.
    pub fn new<'a, Eqn, M>(solver: &M) -> Self
    where
        Eqn: OdeEquations<T = V::T, V = V> + 'a,
        M: OdeSolverMethod<'a, Eqn, State = S>,
    {
        let start = solver.state_clone();
        Self {
            starts_at_t0: start.as_ref().t == solver.problem().t0,
            start,
            checkpoints: Vec::new(),
            t_eval: Vec::new(),
            records: Vec::new(),
            events: Vec::new(),
            with_sens: false,
            pending_reset: None,
        }
    }

    /// The number of segments, the parts of the solve between two resets. Fails if the solve did not
    /// continue after its last reset.
    pub(crate) fn nsegments<Eqn>(&self, eqn: &Eqn) -> Result<usize, DiffsolError>
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
    {
        if self.stop().is_some() && eqn.reset().is_some() {
            return Err(ode_solver_error!(
                Other,
                "the forward solve of the tape did not continue after its last reset"
            ));
        }
        Ok(self.events.iter().filter(|e| e.plus.is_some()).count() + 1)
    }

    /// The state after the last step of `segment`, a part of the solve between two resets (or the
    /// start state if it took no step). Make the solver for the backward pass of the segment from
    /// this state.
    pub fn segment_end(&self, segment: usize) -> &S {
        let end = self.segment_steps(segment).end;
        self.checkpoints[..end].last().unwrap_or(&self.start)
    }

    /// The index of the root of the reset before `segment`, or `None` for the first segment.
    pub fn reset_root_idx(&self, segment: usize) -> Option<usize> {
        self.reset_before(segment).map(|event| event.root_idx)
    }

    /// The reset before `segment`, or `None` for the first segment.
    pub(crate) fn reset_before(&self, segment: usize) -> Option<&TapeEvent<S>> {
        segment.checked_sub(1).map(|i| &self.events[i])
    }

    /// Whether the value of `record` is the state at the start of `segment`.
    pub(crate) fn is_at_start(&self, record: &TapeRecord<V>, segment: usize) -> bool {
        let start = self
            .reset_before(segment)
            .and_then(|event| event.plus.as_ref())
            .unwrap_or(&self.start);
        record.nsteps.is_none() && record.t == start.as_ref().t
    }

    /// The checkpoints of the steps of `segment`.
    pub(crate) fn segment_steps(&self, segment: usize) -> Range<usize> {
        let start = self.reset_before(segment).map_or(0, |event| event.nsteps);
        let end = self
            .events
            .get(segment)
            .map_or(self.checkpoints.len(), |event| event.nsteps);
        start..end
    }

    /// The state the forward solve started from.
    pub fn start(&self) -> &S {
        &self.start
    }

    /// The state after the last step of the forward solve, or the start state if it took no
    /// step. A solver made from this state for [StepVjp::solve_dense_vjp_bkwd] starts with the
    /// Newton matrix of the end of the solve, where the backward pass starts.
    pub fn end(&self) -> &S {
        self.checkpoints.last().unwrap_or(&self.start)
    }

    /// The time and the root index of the stop, if the forward solve stopped at a root before it
    /// reached all the times. The last time of [Self::t_eval] is then the stop time. Between two
    /// stages of [StepVjp::solve_soln_vjp], it is the root at which the last stage returned.
    pub fn stop(&self) -> Option<(V::T, usize)> {
        self.events
            .last()
            .filter(|event| event.plus.is_none())
            .map(|event| (event.minus.as_ref().t, event.root_idx))
    }

    /// The times of the columns of the dense solution: those given to the forward solve or, if it
    /// stopped at a root (see [Self::stop]), those before the stop, and then the stop time.
    pub fn t_eval(&self) -> &[V::T] {
        &self.t_eval
    }

    /// The number of steps of the forward solve.
    pub fn nsteps(&self) -> usize {
        self.checkpoints.len()
    }
}

/// The state of a backward pass over a [DenseVjpTape], one segment between two resets at a time, with
/// [StepVjp::solve_dense_vjp_bkwd_segment]. The segments are pulled back from the last to the first.
/// It keeps no solver and no reference to the equations, so they can change between two segments.
pub struct VjpPass<'t, V: DefaultDenseMatrix, S> {
    tape: &'t DenseVjpTape<V, S>,
    dgdu_eval: &'t <V as DefaultDenseMatrix>::M,
    ndirections: usize,
    p_bar: V,
    tmp_nparams: V,
    /// the values after the reset between the last segment that was pulled back and the next one
    plus: Option<AdjointResetPlus<V>>,
    /// the number of segments to pull back
    nsegments: usize,
    /// the number of columns of `dgdu_eval` to pull back
    ncols: usize,
}

impl<'t, V: DefaultDenseMatrix, S: OdeSolverState<V>> VjpPass<'t, V, S> {
    /// A new pass, for the arguments of [StepVjp::solve_dense_vjp_bkwd]. `problem` gives only the
    /// sizes.
    pub fn new<Eqn>(
        problem: &OdeSolverProblem<Eqn>,
        tape: &'t DenseVjpTape<V, S>,
        dgdu_eval: &'t <V as DefaultDenseMatrix>::M,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
    {
        let eqn = &problem.eqn;
        let nsegments = tape.nsegments(eqn)?;
        let ncols = tape.t_eval.len();
        let state_lanes = tape.start.as_ref().y.context().nbatch();
        let ndirections =
            check_dense_cotangent("dgdu_eval", dgdu_eval, eqn.nout(), ncols, state_lanes)?;
        let p_bar = V::zeros(eqn.rhs().nparams(), dgdu_eval.context().clone());
        Ok(Self {
            tape,
            dgdu_eval,
            ndirections,
            tmp_nparams: p_bar.clone(),
            p_bar,
            plus: None,
            nsegments,
            ncols,
        })
    }

    /// The segment that the next call of [StepVjp::solve_dense_vjp_bkwd_segment] pulls back, or
    /// `None` if the pass is complete.
    pub fn next_segment(&self) -> Option<usize> {
        self.nsegments.checked_sub(1)
    }

    /// The gradient of [StepVjp::solve_dense_vjp_bkwd]. Fails if the pass is not complete.
    pub fn into_gradient(self) -> Result<V, DiffsolError> {
        if self.nsegments > 0 {
            return Err(ode_solver_error!(
                Other,
                "the backward pass has segments that were not pulled back"
            ));
        }
        Ok(self.p_bar)
    }

    /// Whether the last column to pull back was reached after `nsteps` steps.
    fn has_column(&self, nsteps: usize) -> bool {
        self.ncols > 0 && self.tape.records[self.ncols - 1].nsteps == Some(nsteps)
    }

    /// Whether the last column to pull back is at the start of `segment`.
    fn has_start_column(&self, segment: usize) -> bool {
        self.ncols > 0
            && self
                .tape
                .is_at_start(&self.tape.records[self.ncols - 1], segment)
    }

    /// Pull the last column `i` that remains back to `y(t_i)`, whose cotangent is written to `y_bar`,
    /// and to the parameters. `dgdu_i` receives the column. Returns the time of the record.
    fn pull_column<Eqn>(&mut self, eqn: &Eqn, dgdu_i: &mut V, y_bar: &mut V) -> V::T
    where
        Eqn: OdeEquationsImplicitAdjoint<T = V::T, V = V, C = V::C>,
    {
        self.ncols -= 1;
        let record = &self.tape.records[self.ncols];
        dgdu_i.copy_from_view(&self.dgdu_eval.column(self.ncols));
        match (eqn.out(), &record.y) {
            (Some(out), Some(y)) => {
                // the operators give the negated transposes
                out.jac_transpose_mul_inplace(y, record.t, dgdu_i, y_bar);
                y_bar.mul_assign(scale(-V::T::one()));
                out.sens_transpose_mul_inplace(y, record.t, dgdu_i, &mut self.tmp_nparams);
                self.p_bar.sub_assign(&self.tmp_nparams);
            }
            _ => y_bar.copy_from(dgdu_i),
        }
        record.t
    }
}

/// Reverse-mode derivative (vector-Jacobian product) of a checkpointed step.
pub trait StepVjp<'a, Eqn: OdeEquationsImplicitAdjoint + 'a>: OdeSolverMethod<'a, Eqn> {
    /// Pull `cotangent`, a cotangent state at `end`, back through the step that ended there.
    /// `end` is a state the solver had straight after a step, as saved by
    /// [OdeSolverMethod::state_clone]; the solver's own state is not used or changed. On return
    /// `cotangent` is the cotangent state at the start of that step, and the parameter cotangent
    /// has been added to `p_bar` (of length `nparams`).
    ///
    /// Fails with `NoStepToDifferentiate` if `end` is not the end of a step (it is the initial
    /// state, or was modified after the step), with `StepDifferentiationSizeMismatch` if
    /// `cotangent` does not have the sizes of `end` (including the number of stages, for a
    /// Runge-Kutta solver) or `p_bar` does not have `nparams` elements, and with
    /// `StepDifferentiationBatchMismatch` if the lanes of `cotangent` and `p_bar` do not fit
    /// those of `end` (see the [module docs](self)). On any other error, `cotangent` and `p_bar`
    /// are left partly transformed and must not be reused.
    ///
    /// The mass matrix is taken to be independent of the parameters, as for the forward
    /// sensitivities: for a model whose mass matrix depends on them, `p_bar` misses that term.
    fn step_vjp(
        &mut self,
        end: &Self::State,
        cotangent: &mut Self::State,
        p_bar: &mut Eqn::V,
    ) -> Result<(), DiffsolError>;

    /// Add to `cotangent`, a cotangent state at `end`, the cotangent that `y_bar` (of length
    /// `nstates`, with the lanes of `cotangent`) carries back to `end` from the value y(t)
    /// interpolated within the step that ended there, as [OdeSolverMethod::interpolate] computed
    /// it straight after that step. As in [Self::step_vjp], the step size is fixed, so the
    /// interpolation is linear in `end` and its weights are constants: its derivative with
    /// respect to `t` is not included. Call it before pulling `cotangent` back through the step
    /// with [Self::step_vjp].
    ///
    /// It accepts the times [OdeSolverMethod::interpolate] accepted straight after the step, with
    /// the same errors, and fails with `NoStepToDifferentiate` if `end` is not the end of a step
    /// and with `StepDifferentiationSizeMismatch` or `StepDifferentiationBatchMismatch` if
    /// `cotangent` or `y_bar` do not fit `end`, as for [Self::step_vjp].
    fn interpolate_vjp(
        &self,
        end: &Self::State,
        t: Eqn::T,
        y_bar: &Eqn::V,
        cotangent: &mut Self::State,
    ) -> Result<(), DiffsolError>;

    /// Solve forwards to the times `t_eval` and return the loss `G` and its gradient with
    /// respect to the parameters, `dG/dp`, by pulling the loss back through every step with
    /// [Self::step_vjp].
    ///
    /// The loss is a sum of functions `g_i` of the model output `u` (the state `y` if the model
    /// has no output function) at the times `t_eval`:
    ///
    /// $$
    /// G = \sum_{i=0}^{n-1} g_i(u(y(t_i)))
    /// $$
    ///
    /// Both the loss and its gradient are given as closures, called once for each time after
    /// the forward solve as `(i, t_i, u_i, out)`:
    /// - `g` adds `g_i(u_i)` to `out`, the running loss, of length 1 and starting at zero;
    /// - `dgdu` writes the gradient of `g_i` with respect to `u_i` into `out`, of length `nout`
    ///   and zeroed before the call.
    ///
    /// If the solve stops at a root (see [Self::solve_dense_vjp_fwd]), the sum ends with the stop
    /// column: the closures get the stop time and the output there, and are not called for the
    /// later times.
    ///
    /// Several losses can share the backward linear solves: with `ndirections` of them, `out`
    /// has `ndirections` lanes for each lane of the state, with lane `b * ndirections + k` for
    /// loss `k` of batch `b` (see the [module docs](self)); `u_i` has the lanes of the state. The
    /// returned loss and gradient (of length `nparams`) have the lanes of `out`.
    ///
    /// This is [Self::solve_dense_vjp_fwd] followed by [Self::solve_dense_vjp_bkwd]; see them
    /// for the solve and the derivative it calculates. Use the two halves directly to calculate
    /// `dg_i/du` from the forward solution elsewhere, or to pull several losses back through
    /// one forward solve.
    fn solve_dense_vjp<G, Dg>(
        &mut self,
        t_eval: &[Eqn::T],
        ndirections: usize,
        mut g: G,
        mut dgdu: Dg,
    ) -> Result<(Eqn::V, Eqn::V), DiffsolError>
    where
        G: FnMut(usize, Eqn::T, &Eqn::V, &mut Eqn::V),
        Dg: FnMut(usize, Eqn::T, &Eqn::V, &mut Eqn::V),
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        if ndirections == 0 {
            return Err(ode_solver_error!(Other, "ndirections must be at least 1"));
        }
        let (ys, tape) = self.solve_dense_vjp_fwd(t_eval)?;
        let state_ctx = tape.start.as_ref().y.context().clone();
        let ctx = state_ctx.clone_with_nbatch(state_ctx.nbatch() * ndirections)?;
        let nout = ys.nrows();
        let mut loss = Eqn::V::zeros(1, ctx.clone());
        let mut dgdu_eval = ctx.dense_mat_zeros::<Eqn::V>(nout, tape.t_eval.len());
        let mut dgdu_i = Eqn::V::zeros(nout, ctx.clone());
        let mut u = Eqn::V::zeros(nout, ys.context().clone());
        for (i, &t) in tape.t_eval.iter().enumerate() {
            u.copy_from_view(&ys.column(i));
            g(i, t, &u, &mut loss);
            dgdu_i.fill(Eqn::T::zero());
            dgdu(i, t, &u, &mut dgdu_i);
            dgdu_eval.column_mut(i).copy_from(&dgdu_i);
        }
        let p_bar = self.solve_dense_vjp_bkwd(&tape, &dgdu_eval)?;
        Ok((loss, p_bar))
    }

    /// The forward half of [Self::solve_dense_vjp]: solve forwards to the times `t_eval`, and
    /// return the dense solution and a [DenseVjpTape] for [Self::solve_dense_vjp_bkwd].
    ///
    /// The dense solution is a `[nout, nt]` matrix with the lanes of the state, of the model
    /// output `u` (the state `y` if the model has no output function) at each time.
    ///
    /// The solve starts from the solver's current state, at or before `t_eval[0]`, and takes the
    /// steps [OdeSolverMethod::solve_dense] takes: it stops only at the last time, and
    /// interpolates to the others, so the solution is that of [OdeSolverMethod::solve_dense].
    /// The tape keeps the state after every step for the backward pass.
    ///
    /// At a root, the solve does what [OdeSolverMethod::solve_dense] does. If the problem has a
    /// reset, it applies it and continues. If not, it stops: the next column is the stop column,
    /// which holds the output at the root, and there are no columns after it.
    /// [DenseVjpTape::t_eval] gives the times of the columns, and [DenseVjpTape::stop] the stop.
    ///
    /// The solver can have forward sensitivities, but a reset does not change them, so do not use
    /// them after it.
    ///
    /// A problem that integrates its output ([crate::OdeSolverProblem::integrate_out]) is not
    /// supported: its dense solution is the integral of the output, not the output itself.
    #[allow(clippy::type_complexity)]
    fn solve_dense_vjp_fwd(
        &mut self,
        t_eval: &[Eqn::T],
    ) -> Result<
        (
            <Eqn::V as DefaultDenseMatrix>::M,
            DenseVjpTape<Eqn::V, Self::State>,
        ),
        DiffsolError,
    >
    where
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        let problem = self.problem();
        let eqn = &problem.eqn;
        let nout = eqn.nout();
        let state_ctx = self.state().y.context().clone();
        let mut ys = state_ctx.dense_mat_zeros::<Eqn::V>(nout, t_eval.len());
        let mut u = Eqn::V::zeros(nout, state_ctx);
        let on_time = |i, t, y: &Eqn::V, _s: Option<&Eqn::V>| {
            write_output(eqn, y, t, &mut ys, i, &mut u);
        };
        let tape = dense_forward_pass(self, t_eval, false, on_time, |s, _| s.apply_reset())?;
        if tape.t_eval.len() < t_eval.len() {
            ys.resize_cols(tape.t_eval.len());
        }
        Ok((ys, tape))
    }

    /// One stage of the forward half of [Self::solve_dense_vjp], for equations that change at a reset:
    /// as [OdeSolverMethod::solve_soln], and `tape` keeps the steps for the backward pass.
    ///
    /// `soln` must come from [Solution::new_dense], and `tape` from [DenseVjpTape::new] with the
    /// first solver. The solve returns at each root, with [Solution::stop_reason] and the state before
    /// the reset. If the problem has a reset and `soln` is not complete, change the equations and call
    /// this with a new solver from that state (or with the same solver, if the equations do not
    /// change), and the same `soln` and `tape`. It then applies the reset of the new equations; it is
    /// an error if the state was changed. If the problem has no reset, the solve is at its end: write
    /// the stop column with [Solution::truncate].
    ///
    /// After an error, `tape` must not be reused.
    fn solve_soln_vjp(
        mut self,
        soln: &mut Solution<Eqn::V>,
        tape: &mut DenseVjpTape<Eqn::V, Self::State>,
    ) -> Result<Self, DiffsolError>
    where
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        let SolutionMode::Tevals(start_col) = soln.mode else {
            return Err(ode_solver_error!(
                Other,
                "solve_soln_vjp requires Solution::new_dense"
            ));
        };
        if soln.is_complete() {
            return Ok(self);
        }
        let problem = self.problem();
        let eqn = &problem.eqn;
        let nout = eqn.nout();
        soln.ensure_ode_allocation(problem.context(), nout, nout, eqn.rhs().nstates())?;
        let (ys, u) = (&mut soln.ys, &mut soln.tmp_nout);
        let on_time = |i, t, y: &Eqn::V, _s: Option<&Eqn::V>| write_output(eqn, y, t, ys, i, u);
        let (stop_reason, col) = forward_stage(
            &mut self,
            &soln.ts,
            start_col,
            tape,
            false,
            on_time,
            |s, _| {
                s.apply_reset()?;
                // the solver was made for the state before the reset
                s.set_state(s.state_clone());
                Ok(())
            },
        )?;
        soln.stop_reason = Some(stop_reason);
        soln.mode = SolutionMode::Tevals(col);
        Ok(self)
    }

    /// The backward half of [Self::solve_dense_vjp]: return the gradient with respect to the
    /// parameters, `dG/dp`, of a loss `G` of the solution of [Self::solve_dense_vjp_fwd], given
    /// the gradient of the loss with respect to that solution.
    ///
    /// `dgdu_eval` is a `[nout, nt]` matrix, with `nt` the number of columns of that solution (fewer
    /// than the times given to it, if the solve stopped at a root), and column `i` the gradient of
    /// `G` with respect to `u(t_i)`, column `i` of the dense solution. It has `ndirections` lanes
    /// for each lane of the state, with lane `b * ndirections + k` for loss `k` of batch `b` (see
    /// the [module docs](self)); the returned gradient (of length `nparams`) has the same lanes.
    ///
    /// It pulls each `dg_i/du` back through the interpolation with [Self::interpolate_vjp], and
    /// through every step with [Self::step_vjp]. If the forward solve started at the problem's
    /// initial time, the dependence of the initial state (and of its time derivative, through
    /// the consistent initialisation of the solver's constructor) on the parameters is included,
    /// with [Self::initial_state_vjp]; otherwise the derivative with respect to the starting
    /// state is not added.
    ///
    /// As for [Self::step_vjp], this is the derivative of the steps the solver took, and of the
    /// interpolation within them, with their step sizes and orders fixed. The derivatives of resets
    /// and stops include the change of the root time (see the [module docs](self)). An event is an
    /// error if the root function does not change along the solution there. A mass matrix that
    /// depends on the parameters is not differentiated.
    ///
    /// The solver must be of the type that made `tape`, for the same problem and parameters; its
    /// own state is not used or changed. `tape` is not changed, so it can be used again, for
    /// example for another loss. The transposed linear solves of an implicit solver use its
    /// current Newton matrix as a preconditioner and converge to `derivative_solve_tolerance`
    /// (see [crate::OdeSolverOptions]), so with another solver, or a second call, the gradient
    /// agrees to that tolerance, not to rounding. To use a new solver, make it from
    /// [DenseVjpTape::end].
    fn solve_dense_vjp_bkwd(
        &mut self,
        tape: &DenseVjpTape<Eqn::V, Self::State>,
        dgdu_eval: &<Eqn::V as DefaultDenseMatrix>::M,
    ) -> Result<Eqn::V, DiffsolError>
    where
        Eqn::V: DefaultDenseMatrix,
    {
        let mut pass = VjpPass::new(self.problem(), tape, dgdu_eval)?;
        while pass.next_segment().is_some() {
            self.solve_dense_vjp_bkwd_segment(&mut pass)?;
        }
        pass.into_gradient()
    }

    /// One segment of [Self::solve_dense_vjp_bkwd]: pull `pass` back through the part of the forward
    /// solve between two resets that [VjpPass::next_segment] gives.
    ///
    /// The equations of the solver must be those of this segment. The pull back through a reset uses
    /// the equations after it at the start of the later segment, and the equations before it at the
    /// end of the earlier one. Make the solver from [DenseVjpTape::segment_end], or use one solver
    /// for all the segments if the equations do not change. See the [module docs](self) for the
    /// loop over the segments.
    ///
    /// Fails if no segment remains. After any other error, `pass` must not be reused.
    fn solve_dense_vjp_bkwd_segment(
        &mut self,
        pass: &mut VjpPass<'_, Eqn::V, Self::State>,
    ) -> Result<(), DiffsolError>
    where
        Eqn::V: DefaultDenseMatrix,
    {
        let Some(segment) = pass.next_segment() else {
            return Err(ode_solver_error!(
                Other,
                "the backward pass has no segment to pull back"
            ));
        };
        let problem = self.problem();
        let eqn = &problem.eqn;
        let tape = pass.tape;
        let ctx = pass.p_bar.context().clone();
        let mut y_bar = Eqn::V::zeros(eqn.rhs().nstates(), ctx.clone());
        let mut dgdu_i = Eqn::V::zeros(eqn.nout(), ctx);
        let end = tape.segment_end(segment);
        let mut cot = end.zeros_like_with_directions(pass.ndirections)?;

        if let Some(event) = tape.events.get(segment) {
            let (root_idx, minus) = (event.root_idx, &event.minus);
            if event.plus.is_some() {
                let plus = pass.plus.take().ok_or_else(|| {
                    ode_solver_error!(Other, "a backward pass cannot continue after an error")
                })?;
                y_bar = reset_vjp_minus::<Self::LS, _, _>(
                    problem,
                    root_idx,
                    minus,
                    plus,
                    &mut pass.p_bar,
                )?;
            } else {
                pass.pull_column(eqn, &mut dgdu_i, &mut y_bar);
                let p_bar = &mut pass.p_bar;
                stop_vjp::<Self::LS, _, _>(problem, root_idx, minus, &dgdu_i, &mut y_bar, p_bar)?;
            }
            self.interpolate_vjp(end, minus.as_ref().t, &y_bar, &mut cot)?;
        }
        // pull the cotangent back through the steps, adding dg_i/dy through the interpolation
        // of y(t_i) to the step that reached t_i
        for k in tape.segment_steps(segment).rev() {
            let checkpoint = &tape.checkpoints[k];
            while pass.has_column(k + 1) {
                let t = pass.pull_column(eqn, &mut dgdu_i, &mut y_bar);
                self.interpolate_vjp(checkpoint, t, &y_bar, &mut cot)?;
            }
            self.step_vjp(checkpoint, &mut cot, &mut pass.p_bar)?;
        }
        while pass.has_start_column(segment) {
            pass.pull_column(eqn, &mut dgdu_i, &mut y_bar);
            cot.as_mut().y.add_assign(&y_bar);
        }
        if let Some(event) = tape.reset_before(segment) {
            let plus = event.plus.as_ref().expect("a segment follows a reset");
            let p_bar = &mut pass.p_bar;
            pass.plus = Some(reset_vjp_plus::<Self::LS, _, _>(
                problem,
                &event.minus,
                plus,
                &mut cot,
                p_bar,
            )?);
        } else if tape.starts_at_t0 {
            self.initial_state_vjp(&tape.start, &mut cot, &mut pass.p_bar)?;
        }
        pass.nsegments = segment;
        Ok(())
    }

    /// Pull `cotangent`, a cotangent state at the problem's initial state `start`, back to the
    /// parameters, adding the result to `p_bar`: the derivative of the initial state with respect to
    /// the parameters, as the solvers' constructors compute it. That is `y` from the init
    /// operator and `dy = f(y)` (or `M dy = f(y)` with a mass matrix), or, with algebraic
    /// states, the consistent `y` and `dy` of [crate::StateRefMut::set_consistent].
    ///
    /// Use it to finish a reverse-mode pass that started at the problem's initial time: after
    /// pulling the cotangent back through every step with [Self::step_vjp], which leaves it
    /// carried by its `y` and `dy`, the two fields this reads. `start` is the state the solver
    /// started from, as saved by [OdeSolverMethod::state_clone] before the first step.
    /// [Self::solve_dense_vjp] calls it when its solve starts at the initial time. On return,
    /// `cotangent` is partly transformed and must not be reused.
    ///
    /// Fails if `start` is not at the problem's initial time.
    fn initial_state_vjp(
        &self,
        start: &Self::State,
        cotangent: &mut Self::State,
        p_bar: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        let problem = self.problem();
        check_initial_time(problem, start)?;
        let init = ConsistentStateVjp::<_, Self::LS>::new(problem, start);
        init.pull_consistent(cotangent, p_bar)?;
        init.pull_init(cotangent, p_bar);
        Ok(())
    }
}

/// Take the steps of [StepVjp::solve_dense_vjp_fwd] and return their tape, with
/// `on_time(i, t_i, y, s)` called for each time `t_i` of `t_eval`. `s` holds the forward
/// sensitivities at `t_i` if `with_sens`. `reset(solver, root_idx)` applies a reset, and must also
/// change the sensitivities if `with_sens`.
pub(crate) fn dense_forward_pass<'a, Eqn, S>(
    solver: &mut S,
    t_eval: &[Eqn::T],
    with_sens: bool,
    mut on_time: impl FnMut(usize, Eqn::T, &Eqn::V, Option<&Eqn::V>),
    mut reset: impl FnMut(&mut S, usize) -> Result<(), DiffsolError>,
) -> Result<DenseVjpTape<Eqn::V, S::State>, DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    let mut tape = DenseVjpTape::new(solver);
    let mut col = 0;
    loop {
        let (reason, next_col) = forward_stage(
            solver,
            t_eval,
            col,
            &mut tape,
            with_sens,
            &mut on_time,
            &mut reset,
        )?;
        col = next_col;
        let OdeSolverStopReason::RootFound(_, root_idx) = reason else {
            return Ok(tape);
        };
        if solver.problem().eqn.reset().is_none() {
            return Ok(tape);
        }
        if col == t_eval.len() {
            // also at the last time, as in solve_dense
            reset(solver, root_idx)?;
            return Ok(tape);
        }
    }
}

/// Take the steps of [dense_forward_pass] from the solver's state up to the next root or the last
/// time, and add them to `tape`. The columns before `start_col` are already on the tape. At a root,
/// the solver is moved back to it. The reset there is applied at the start of the next stage, with
/// `reset(solver, root_idx)`.
///
/// Returns the stop reason and the first column that was not reached (the stop column at a stop).
pub(crate) fn forward_stage<'a, Eqn, S>(
    solver: &mut S,
    t_eval: &[Eqn::T],
    start_col: usize,
    tape: &mut DenseVjpTape<Eqn::V, S::State>,
    with_sens: bool,
    mut on_time: impl FnMut(usize, Eqn::T, &Eqn::V, Option<&Eqn::V>),
    reset: impl FnOnce(&mut S, usize) -> Result<(), DiffsolError>,
) -> Result<(OdeSolverStopReason<Eqn::T>, usize), DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    if t_eval.windows(2).any(|w| w[0] >= w[1]) {
        return Err(ode_solver_error!(
            Other,
            "t_eval should be in increasing order"
        ));
    }
    let start_t = solver.state().t;
    // a time at the root of the last stage or the last solve can be before it
    let stop = tape.stop();
    let after_reset = stop.is_some();
    let t0 = solver.problem().t0;
    let is_before = |t: Eqn::T| before_root(t, start_t, t0);
    if t_eval.get(start_col).is_some_and(|t| is_before(*t)) {
        return Err(ode_solver_error!(
            Other,
            "t_eval should not start before the solver's current time"
        ));
    }
    if solver.problem().integrate_out {
        return Err(ode_solver_error!(
            Other,
            "the discrete adjoint does not support integrating the output"
        ));
    }
    let has_reset = solver.problem().eqn.reset().is_some();
    if after_reset && !has_reset {
        return Err(ode_solver_error!(
            Other,
            "the solve of the tape stopped at a root, and cannot continue"
        ));
    }
    let tape_t = stop.map_or(tape.end().as_ref().t, |(t, _)| t);
    if tape.records.len() != start_col || tape_t != start_t {
        return Err(ode_solver_error!(
            Other,
            "the solver and the solution should continue from the end of the tape"
        ));
    }
    if tape.checkpoints.is_empty() && tape.records.is_empty() {
        tape.with_sens = with_sens;
    } else if tape.with_sens != with_sens {
        return Err(ode_solver_error!(
            Other,
            "a tape cannot have stages of both solve_soln_vjp and solve_soln_vjp2"
        ));
    }
    let DenseVjpTape {
        start,
        checkpoints,
        t_eval: times,
        records,
        events,
        ..
    } = tape;
    if let Some(event) = events.last_mut().filter(|event| event.plus.is_none()) {
        let (state, minus) = (solver.state(), event.minus.as_ref());
        let differs = |a: &Eqn::V, b: &Eqn::V| {
            let mut d = a.clone();
            d -= b;
            d.norm(2) != Eqn::T::zero()
        };
        if differs(state.y, minus.y) || (with_sens && differs(state.s, minus.s)) {
            return Err(ode_solver_error!(
                Other,
                "the state changed after the last stage: the next stage applies the reset, so do not apply it to the state"
            ));
        }
        reset(solver, event.root_idx)?;
        event.plus = Some(solver.state_clone());
    }

    let has_out = solver.problem().eqn.out().is_some();
    let mut record =
        |i: usize, t: Eqn::T, y: &Eqn::V, s: Option<&Eqn::V>, nsteps: Option<usize>| {
            on_time(i, t, y, s);
            // the stop column can be written already
            records.truncate(i);
            records.push(TapeRecord {
                t,
                nsteps,
                y: has_out.then(|| y.clone()),
                s: s.filter(|_| has_out).cloned(),
            });
        };
    let mut col = start_col;
    while !after_reset && t_eval.get(col).is_some_and(|t| *t <= start_t) {
        let state = solver.state();
        record(col, state.t, state.y, with_sens.then_some(state.s), None);
        col += 1;
    }
    let mut reason = OdeSolverStopReason::TstopReached;
    if t_eval.last().is_some_and(|t| after_reset || start_t < *t) {
        // the steps and the columns are those of solve_dense
        let first_step = checkpoints.len();
        let nsteps = Cell::new(None);
        let on_step = |solver: &S, reason: &OdeSolverStopReason<Eqn::T>| {
            let mut state = solver.state_clone();
            // a solver is made only from the last checkpoint of a segment
            if matches!(reason, OdeSolverStopReason::InternalTimestep) {
                state.drop_sens_history();
            }
            checkpoints.push(state);
            nsteps.set(Some(checkpoints.len()));
        };
        let mut y = start.as_ref().y.clone();
        let mut s = with_sens.then(|| start.as_ref().s.clone());
        let write = |solver: &S, t, col| {
            solver.interpolate_inplace(t, &mut y)?;
            if let Some(s) = s.as_mut() {
                solver.interpolate_sens_inplace(t, s)?;
            }
            record(col, t, &y, s.as_ref(), nsteps.get());
            Ok(())
        };
        let no_reset = None::<fn(&mut S, usize) -> Result<(), DiffsolError>>;
        (reason, col) = dense_loop(solver, t_eval, col, after_reset, on_step, write, no_reset)?;
        if reason == OdeSolverStopReason::TstopReached {
            // remove the steps of a search that found no root
            let end_t = solver.state().t;
            let stage = &checkpoints[first_step..];
            let nsteps = stage.partition_point(|state| state.as_ref().t <= end_t);
            checkpoints.truncate(first_step + nsteps);
        }
    }
    times.truncate(col);
    times.extend_from_slice(&t_eval[times.len()..col]);
    // no time depends on an event after the last one
    if let (OdeSolverStopReason::RootFound(t, root_idx), true) = (reason, col < t_eval.len()) {
        let (nsteps, minus) = (checkpoints.len(), solver.state_clone());
        if !has_reset {
            let state = minus.as_ref();
            record(col, t, state.y, with_sens.then_some(state.s), Some(nsteps));
            times.push(t);
        }
        events.push(TapeEvent {
            nsteps,
            root_idx,
            minus,
            plus: None,
        });
    }
    records.truncate(times.len());
    Ok((reason, col))
}

/// The part of the pull back through a reset that uses the equations after it: `cot`, the cotangent
/// state at the start of the first step after the reset, is pulled back through the consistent
/// initialisation at `plus`, then to the values for [reset_vjp_minus]. `cot` must not be reused.
fn reset_vjp_plus<LS, Eqn, S>(
    problem: &OdeSolverProblem<Eqn>,
    minus: &S,
    plus: &S,
    cot: &mut S,
    p_bar: &mut Eqn::V,
) -> Result<AdjointResetPlus<Eqn::V>, DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint,
    LS: LinearSolver<Eqn::M>,
    S: OdeSolverState<Eqn::V>,
{
    ConsistentStateVjp::<_, LS>::new(problem, plus).pull_consistent(cot, p_bar)?;
    // the cotangent pairs with the sensitivities themselves, so it is `μ = Mᵀλ` and not `λ`
    let mu = cot.as_ref().y;
    let (minus, plus) = (minus.as_ref(), plus.as_ref());
    Ok(AdjointResetPlus::new(&problem.eqn, &minus, &plus, false, mu)?.0)
}

/// The part of the pull back through a reset that uses the equations before it. Returns the
/// cotangent of the value interpolated at the root.
fn reset_vjp_minus<LS, Eqn, S>(
    problem: &OdeSolverProblem<Eqn>,
    root_idx: usize,
    minus: &S,
    plus: AdjointResetPlus<Eqn::V>,
    p_bar: &mut Eqn::V,
) -> Result<Eqn::V, DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint,
    LS: LinearSolver<Eqn::M>,
    S: OdeSolverState<Eqn::V>,
{
    let (mut y_bar, _) = plus.into_jump(&problem.eqn, root_idx, minus.as_ref(), false, p_bar)?;
    ConsistentStateVjp::<_, LS>::new(problem, minus).pull_algebraic(&mut y_bar, p_bar)?;
    Ok(y_bar)
}

/// Pull `y_bar`, the cotangent of the state at a stop, back to the value interpolated at the root, and
/// add the change of the stop time. `dgdu` is the gradient of the losses with respect to the output
/// there.
fn stop_vjp<LS, Eqn, S>(
    problem: &OdeSolverProblem<Eqn>,
    root_idx: usize,
    minus: &S,
    dgdu: &Eqn::V,
    y_bar: &mut Eqn::V,
    p_bar: &mut Eqn::V,
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint,
    LS: LinearSolver<Eqn::M>,
    S: OdeSolverState<Eqn::V>,
{
    let (eqn, state, lanes) = (&problem.eqn, minus.as_ref(), dgdu.context());
    if let Some(corr) = terminal_root_correction(eqn, root_idx, state, false, Some(dgdu), lanes)? {
        y_bar.add_assign(&corr.lambda);
        p_bar.add_assign(&corr.q);
    }
    ConsistentStateVjp::<_, LS>::new(problem, minus).pull_algebraic(y_bar, p_bar)
}

/// Check that `eval`, the cotangent `name` of a dense solution, is `nout x nt` and has a whole
/// number of lanes for each of the `base_lanes` lanes it belongs to, and return that number.
pub(crate) fn check_dense_cotangent<M: Matrix>(
    name: &str,
    eval: &M,
    nout: usize,
    nt: usize,
    base_lanes: usize,
) -> Result<usize, DiffsolError> {
    if eval.nrows() != nout || eval.ncols() != nt {
        return Err(ode_solver_error!(
            Other,
            format!(
                "{name} should have {nout} rows and {nt} columns, got {} rows and {} columns",
                eval.nrows(),
                eval.ncols()
            )
        ));
    }
    let lanes = eval.context().nbatch();
    if lanes == 0 || !lanes.is_multiple_of(base_lanes) {
        return Err(ode_solver_error!(
            Other,
            format!(
                "{name} should have a multiple of {base_lanes} lanes (the lanes of the state), got {lanes}"
            )
        ));
    }
    Ok(lanes / base_lanes)
}

/// Check that `start` is at the initial time of `problem`, for the derivative of the initial state.
pub(crate) fn check_initial_time<Eqn: OdeEquations, S: OdeSolverState<Eqn::V>>(
    problem: &OdeSolverProblem<Eqn>,
    start: &S,
) -> Result<(), DiffsolError> {
    if start.as_ref().t != problem.t0 {
        return Err(ode_solver_error!(
            Other,
            "the derivative of the initial state needs the state at the problem's initial time"
        ));
    }
    Ok(())
}

/// The reverse of [crate::StateRefMut::set_consistent] at a consistent state, in the order the
/// parts are used: the time derivative of a state with algebraic parts
/// ([Self::derivative_adjoint], [Self::pull_derivative]), and the residual `f(y) - M dy`
/// ([Self::residual_adjoint], [Self::pull_residual]). [Self::pull_consistent] does both. At the
/// initial state, the init operator ([Self::pull_init]) follows.
/// [crate::StepVjp2::initial_state_vjp2] adds the second-order terms between them. `LS` solves the
/// linear systems.
pub(crate) struct ConsistentStateVjp<'e, Eqn: OdeEquations, LS> {
    pub(crate) eqn: &'e Eqn,
    pub(crate) y0: &'e Eqn::V,
    pub(crate) dy0: &'e Eqn::V,
    pub(crate) t0: Eqn::T,
    mass: Option<ConsistentMass<Eqn::M>>,
    _ls: PhantomData<LS>,
}

/// The mass matrix, its algebraic and differential indices, and with algebraic states the rhs
/// Jacobian at the state.
struct ConsistentMass<M: Matrix> {
    mass: M,
    algebraic: <M::V as Vector>::Index,
    differential: <M::V as Vector>::Index,
    jac: Option<M>,
}

impl<'e, Eqn, LS> ConsistentStateVjp<'e, Eqn, LS>
where
    Eqn: OdeEquationsImplicitAdjoint,
    LS: LinearSolver<Eqn::M>,
{
    /// `state` must be consistent.
    pub(crate) fn new<S: OdeSolverState<Eqn::V>>(
        problem: &'e OdeSolverProblem<Eqn>,
        state: &'e S,
    ) -> Self {
        let state = state.as_ref();
        let eqn = &problem.eqn;
        let mass = eqn.mass().map(|mass| {
            let mass = mass.matrix(state.t);
            let (algebraic, differential) = mass.partition_indices_by_zero_diagonal();
            let jac = (!algebraic.is_empty()).then(|| eqn.rhs().jacobian(state.y, state.t));
            ConsistentMass {
                jac,
                mass,
                algebraic,
                differential,
            }
        });
        Self {
            eqn,
            y0: state.y,
            dy0: state.dy,
            t0: state.t,
            mass,
            _ls: PhantomData,
        }
    }

    /// Pull the cotangent of `y` and `dy` back to the value of `y` before
    /// [crate::StateRefMut::set_consistent], which the cotangent's `y` then holds, and to the
    /// parameters.
    pub(crate) fn pull_consistent<S: OdeSolverState<Eqn::V>>(
        &self,
        c: &mut S,
        p_bar: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        if let Some(mu) = self.derivative_adjoint(c)? {
            self.pull_derivative(&mu, c, p_bar);
        }
        let lambda = self.residual_adjoint(c)?;
        self.pull_residual(&lambda, c.as_mut().y, p_bar);
        Ok(())
    }

    /// [Self::pull_consistent] for a cotangent `y_bar` of `y` alone: only the algebraic `y` changes
    /// in the consistent initialisation.
    pub(crate) fn pull_algebraic(
        &self,
        y_bar: &mut Eqn::V,
        p_bar: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        if let Some(lambda) = self.algebraic_adjoint(y_bar)? {
            self.pull_residual(&lambda, y_bar, p_bar);
        }
        Ok(())
    }

    /// With algebraic states, the consistent initialisation solves `A dy = b`, with
    /// ```text
    /// A = [M_dd 0; f_ad f_aa] and b = (f_d(y); -f_a,t(y))
    /// ```
    /// (see [crate::StateRefMut::set_consistent]). This gives `mu = A^{-T} dy_bar`, as its
    /// differential and its algebraic part (each with zeros in the other rows), or `None` with no
    /// algebraic states.
    #[allow(clippy::type_complexity)]
    pub(crate) fn derivative_adjoint<S: OdeSolverState<Eqn::V>>(
        &self,
        c: &S,
    ) -> Result<Option<(Eqn::V, Eqn::V)>, DiffsolError> {
        let Some((m, jac)) = self.mass.as_ref().and_then(|m| Some((m, m.jac.as_ref()?))) else {
            return Ok(None);
        };
        let a = consistent_derivative_matrix(&m.mass, jac, &m.algebraic);
        let mut mu = c.as_ref().dy.clone();
        solve_with_matrix::<LS, _>(&a, &mut mu, true)?;
        let mut mu_d = mu.clone();
        mu_d.assign_at_indices(&m.algebraic, Eqn::T::zero());
        let mut mu_a = mu;
        mu_a.assign_at_indices(&m.differential, Eqn::T::zero());
        Ok(Some((mu_d, mu_a)))
    }

    /// Pull `mu` of [Self::derivative_adjoint] back to `y` and the parameters, which uses up the
    /// cotangent of `dy`. With the residual `r(y, p) = b - A dy` at constant `dy`, the cotangents
    /// are `y_bar += r_y^T mu` and `p_bar += r_p^T mu`, where
    /// ```text
    /// r_d = f_d - M_dd dy_d: r_y^T mu_d = f_y^T mu_d (mu_d is mu with zero algebraic rows), and
    ///   the same for p with f_p
    /// r_a = -(f_a,y dy + f_a,t): r_y^T mu_a = -d/de [f_y(y + e dy, t + e)^T mu_a], because the
    ///   second derivatives are symmetric, and the same for p with f_p
    /// ```
    pub(crate) fn pull_derivative<S: OdeSolverState<Eqn::V>>(
        &self,
        (mu_d, mu_a): &(Eqn::V, Eqn::V),
        c: &mut S,
        p_bar: &mut Eqn::V,
    ) {
        let rhs = self.eqn.rhs();
        pull_op(&rhs, self.y0, self.t0, mu_d, c.as_mut().y, p_bar);
        // -d/de [f_y^T mu_a] is the derivative of the rhs operators along (dy, 1)
        self.add_time_derivative(c.as_mut().y, |y, _, t, out| {
            rhs.jac_transpose_mul_inplace(y, t, mu_a, out)
        });
        self.add_time_derivative(p_bar, |y, _, t, out| {
            rhs.sens_transpose_mul_inplace(y, t, mu_a, out)
        });
        c.as_mut().dy.fill(Eqn::T::zero());
    }

    /// Add `d/de eval(y0 + e dy0, e, t0 + e)` to `out`.
    pub(crate) fn add_time_derivative(
        &self,
        out: &mut Eqn::V,
        mut eval: impl FnMut(&Eqn::V, Eqn::T, Eqn::T, &mut Eqn::V),
    ) {
        let one = Eqn::T::one();
        let mut y_eps = self.y0.clone();
        let mut d = Eqn::V::zeros(out.len(), out.context().clone());
        let mut tmp = d.clone();
        one_sided_time_derivative(self.t0, one, &mut d, &mut tmp, |e, r| {
            y_eps.copy_from(self.y0);
            y_eps.axpy(e, self.dy0, one);
            eval(&y_eps, e, self.t0 + e, r);
        });
        out.add_assign(&d);
    }

    /// The cotangent `lambda` of the residual `f(y) - M dy` of the initialisation, once
    /// [Self::pull_derivative] has used up the cotangent of `dy` of a state with algebraic parts.
    pub(crate) fn residual_adjoint<S: OdeSolverState<Eqn::V>>(
        &self,
        c: &S,
    ) -> Result<Eqn::V, DiffsolError> {
        let c = c.as_ref();
        if let Some(lambda) = self.algebraic_adjoint(c.y)? {
            return Ok(lambda);
        }
        // M dy = f(y), so lambda = M^{-T} dy_bar
        let mut lambda = c.dy.clone();
        if let Some(m) = self.mass.as_ref() {
            solve_with_matrix::<LS, _>(&m.mass, &mut lambda, true)?;
        }
        Ok(lambda)
    }

    /// [Self::residual_adjoint] with algebraic states, or `None` with none. The algebraic y is
    /// solved for from `f_a(y) = 0`, and the cotangent of `dy` is zero, so `lambda_d = 0` and
    /// `lambda_a = -f_aa^{-T} y_bar_a`.
    pub(crate) fn algebraic_adjoint(&self, y_bar: &Eqn::V) -> Result<Option<Eqn::V>, DiffsolError> {
        let Some((m, jac)) = self.mass.as_ref().and_then(|m| Some((m, m.jac.as_ref()?))) else {
            return Ok(None);
        };
        let mut lambda_a = Eqn::V::zeros(m.algebraic.len(), y_bar.context().clone());
        lambda_a.gather(y_bar, &m.algebraic);
        lambda_a *= scale(-Eqn::T::one());
        let [_, _, _, (f_aa, _)] = jac.split(&m.algebraic);
        solve_with_matrix::<LS, _>(&f_aa, &mut lambda_a, true)?;
        let mut lambda = Eqn::V::zeros(y_bar.len(), y_bar.context().clone());
        lambda_a.scatter(&m.algebraic, &mut lambda);
        Ok(Some(lambda))
    }

    /// Pull `lambda` of [Self::residual_adjoint] back to `y` and the parameters.
    pub(crate) fn pull_residual(&self, lambda: &Eqn::V, y_bar: &mut Eqn::V, p_bar: &mut Eqn::V) {
        pull_op(&self.eqn.rhs(), self.y0, self.t0, lambda, y_bar, p_bar);
        // the algebraic y is solved for, so its value before the solve does not matter
        if let Some(m) = self.mass.as_ref() {
            y_bar.assign_at_indices(&m.algebraic, Eqn::T::zero());
        }
    }

    /// Pull the cotangent of `y` back through the init operator.
    pub(crate) fn pull_init<S: OdeSolverState<Eqn::V>>(&self, c: &S, p_bar: &mut Eqn::V) {
        // the init operator gives -y0_p^T v
        let mut tmp_p = Eqn::V::zeros(p_bar.len(), p_bar.context().clone());
        self.eqn
            .init()
            .sens_transpose_mul_inplace(self.t0, c.as_ref().y, &mut tmp_p);
        p_bar.sub_assign(&tmp_p);
    }
}

/// Pull `w` back through `op`: `y_bar += op_y^T w` and `p_bar += op_p^T w`.
pub(crate) fn pull_op<O>(op: &O, y: &O::V, t: O::T, w: &O::V, y_bar: &mut O::V, p_bar: &mut O::V)
where
    O: NonLinearOpAdjoint + NonLinearOpSensAdjoint,
{
    let mut tmp = O::V::zeros(y_bar.len(), y_bar.context().clone());
    let mut tmp_p = O::V::zeros(p_bar.len(), p_bar.context().clone());
    // the operators give the negated transposes
    op.jac_transpose_mul_inplace(y, t, w, &mut tmp);
    op.sens_transpose_mul_inplace(y, t, w, &mut tmp_p);
    y_bar.sub_assign(&tmp);
    p_bar.sub_assign(&tmp_p);
}

/// Check the inputs of a [StepVjp::step_vjp] or [StepVjp::interpolate_vjp], with the states
/// given as their `(y, dy, diff)`: that `end`'s `diff` has `diff_cols` columns (a state of
/// another tableau or order may not), that `cotangent` has the sizes of `end` and `extra`, given
/// as `(what, vector, len)` (the parameter cotangent, or the cotangent of an interpolated value),
/// has `len` elements, and that their lanes fit (see the [module docs](self)).
pub(crate) fn check_step_vjp_inputs<M: Matrix>(
    end: (&M::V, &M::V, &M),
    diff_cols: usize,
    cotangent: (&M::V, &M::V, &M),
    extra: (&'static str, &M::V, usize),
) -> Result<(), DiffsolError> {
    let (end_y, end_dy, end_diff) = end;
    let (y, dy, diff) = cotangent;
    let (extra_what, extra, extra_len) = extra;
    // sizes as (rows, columns of a matrix), formatted only on a mismatch
    let shape = |m: &M| (m.nrows(), Some(m.ncols()));
    let vector = |v: &M::V| (v.len(), None);
    for (what, found, expected) in [
        (
            "diff of the state",
            shape(end_diff),
            (end_y.len(), Some(diff_cols)),
        ),
        ("y", vector(y), vector(end_y)),
        ("dy", vector(dy), vector(end_dy)),
        ("diff", shape(diff), shape(end_diff)),
        (extra_what, vector(extra), (extra_len, None)),
    ] {
        if found != expected {
            let size = |(rows, cols): (usize, Option<usize>)| match cols {
                Some(cols) => format!("{rows} x {cols}"),
                None => rows.to_string(),
            };
            return Err(DiffsolError::from(
                OdeSolverError::StepDifferentiationSizeMismatch {
                    what,
                    found: size(found),
                    expected: size(expected),
                },
            ));
        }
    }
    let state_lanes = end_y.context().nbatch();
    let lanes = y.context().nbatch();
    let mismatch = |what, found, expected: String| {
        Err(DiffsolError::from(
            OdeSolverError::StepDifferentiationBatchMismatch {
                what,
                found,
                expected,
                state_lanes,
            },
        ))
    };
    if !lanes.is_multiple_of(state_lanes) {
        return mismatch("y", lanes, format!("a multiple of {state_lanes}"));
    }
    for (what, found) in [
        ("dy", dy.context().nbatch()),
        ("diff", diff.context().nbatch()),
    ] {
        if found != lanes {
            return mismatch(what, found, lanes.to_string());
        }
    }
    let extra_lanes = extra.context().nbatch();
    if extra_lanes != lanes {
        return mismatch(extra_what, extra_lanes, lanes.to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! Tests of the pull back through one event. The tests of the steps and of the solves are in
    //! `tests/step_vjp.rs`.

    use super::{reset_vjp_minus, reset_vjp_plus, stop_vjp};
    use crate::{
        ode_equations::test_models::hessian_models::{
            model_problem, HessModel, LogisticDaeReset, LogisticReset, LogisticResetMass,
            LogisticRoot, ModelEqn,
        },
        ode_solver::step_ad2::tests::{assert_close, cotangent, EVENT_P as P},
        NalgebraLU, NalgebraMat, NalgebraVec, OdeEquations, OdeSolverProblem, OdeSolverState,
        OdeSolverStopReason, SensitivitiesOdeSolverMethod, StepVjp, Vector, VectorView,
    };

    type M = NalgebraMat<f64>;
    type V = NalgebraVec<f64>;
    type LS = NalgebraLU<f64>;

    fn problem<D: HessModel>(p: &[f64]) -> OdeSolverProblem<ModelEqn<D, M>> {
        model_problem::<D, M>(p, 1e-8, 1e-10)
    }

    /// One reset: `<c, (s+, ds+)>` of the sensitivities after it is `<w, s(t*)> + p_bar` of
    /// the cotangent `c` pulled back to the value interpolated at the root.
    fn check_one_reset<'a, D, S>(mut solver: S, what: &str)
    where
        D: HessModel,
        S: SensitivitiesOdeSolverMethod<'a, ModelEqn<D, M>>,
    {
        let (t, root_idx) = loop {
            if let OdeSolverStopReason::RootFound(t, i) = solver.step().unwrap() {
                break (t, i);
            }
        };
        let s_root = solver.interpolate_sens(t).unwrap();
        solver.state_mut_back(t).unwrap();
        let minus = solver.state_clone();
        solver.apply_reset_with_sens(root_idx).unwrap();
        let plus = solver.state_clone();

        let problem = solver.problem();
        let c_y = V::rand(D::N, 0.7, Default::default());
        let c_dy = V::rand(D::N, 1.9, Default::default());
        let mut cot = cotangent(&plus, &c_y, &c_dy);
        let mut p_bar = V::zeros(D::NP, Default::default());
        let after =
            reset_vjp_plus::<LS, _, _>(problem, &minus, &plus, &mut cot, &mut p_bar).unwrap();
        let w = reset_vjp_minus::<LS, _, _>(problem, root_idx, &minus, after, &mut p_bar).unwrap();

        let lane_dot = |v: &V, s: &V, j: usize| v.dot(&s.get_batch(j).into_owned());
        let (forward, backward): (Vec<f64>, Vec<f64>) = (0..D::NP)
            .map(|j| {
                (
                    lane_dot(&c_y, plus.as_ref().s, j) + lane_dot(&c_dy, plus.as_ref().ds, j),
                    lane_dot(&w, &s_root, j) + p_bar.get_index(j),
                )
            })
            .unzip();
        assert_close(&backward, &forward, 1e-7, what);
    }

    #[test]
    fn one_reset() {
        macro_rules! implicit {
            ($($d:ty),+) => {$({
                let problem = problem::<$d>(&P);
                check_one_reset(problem.bdf_sens::<LS>().unwrap(), stringify!($d));
                check_one_reset(problem.esdirk34_sens::<LS>().unwrap(), stringify!($d));
            })+};
        }
        implicit!(LogisticReset, LogisticResetMass, LogisticDaeReset);
        let problem = problem::<LogisticReset>(&P);
        check_one_reset(problem.tsit45_sens().unwrap(), "tsit45");
    }

    /// A root function that does not change along the flow at the root is an error.
    #[test]
    fn grazing_root() {
        use crate::{NonLinearOp, NonLinearOpJacobian};
        let reset = problem::<LogisticReset>(&P);
        let mut solver = reset.bdf::<LS>().unwrap();
        let (_, tape) = solver.solve_dense_vjp_fwd(&[2.0]).unwrap();
        let event = &tape.events[0];
        let plus = event.plus.as_ref().unwrap();
        let mut minus = event.minus.clone();
        let (t, y) = (minus.as_ref().t, minus.as_ref().y.clone());
        let one = V::from_element(1, 1.0, Default::default());
        // the dy with r_y dy + r_t = 0
        let root = reset.eqn.root().unwrap();
        let r_y = root.jac_mul(&y, t, &one).get_index(0);
        let r_t = root.time_partial(&y, t).get_index(0);
        minus.as_mut().dy.set_index(0, -r_t / r_y);

        let mut p_bar = V::zeros(P.len(), Default::default());
        let mut cot = plus.zeros_like();
        let after = reset_vjp_plus::<LS, _, _>(&reset, &minus, plus, &mut cot, &mut p_bar).unwrap();
        let stop = problem::<LogisticRoot>(&P);
        for result in [
            reset_vjp_minus::<LS, _, _>(&reset, 0, &minus, after, &mut p_bar).map(|_| ()),
            stop_vjp::<LS, _, _>(&stop, 0, &minus, &one, &mut one.clone(), &mut p_bar),
        ] {
            let err = result.err().unwrap().to_string();
            assert!(err.contains("along flow is zero"), "{err}");
        }
    }
}
