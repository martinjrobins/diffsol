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
use crate::ode_solver::method::write_output;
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
    /// the number of checkpoints when `t_i` was reached
    pub(crate) nsteps: usize,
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
        self.ncols > 0 && self.tape.records[self.ncols - 1].nsteps == nsteps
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
        } else {
            while pass.has_column(0) {
                pass.pull_column(eqn, &mut dgdu_i, &mut y_bar);
                cot.as_mut().y.add_assign(&y_bar);
            }
            if tape.starts_at_t0 {
                self.initial_state_vjp(&tape.start, &mut cot, &mut pass.p_bar)?;
            }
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
    if t_eval.get(start_col).is_some_and(|t| *t < start_t) {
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
    let stop = tape.stop();
    if stop.is_some() && !has_reset {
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
    let mut record = |i: usize, t: Eqn::T, y: &Eqn::V, s: Option<&Eqn::V>, nsteps: usize| {
        on_time(i, t, y, s);
        records.push(TapeRecord {
            t,
            nsteps,
            y: has_out.then(|| y.clone()),
            s: s.filter(|_| has_out).cloned(),
        });
    };
    let mut col = start_col;
    if checkpoints.is_empty() {
        while col < t_eval.len() && t_eval[col] <= start_t {
            let state = start.as_ref();
            record(col, t_eval[col], state.y, with_sens.then_some(state.s), 0);
            col += 1;
        }
    }
    let mut reason = OdeSolverStopReason::TstopReached;
    if col < t_eval.len() {
        // the steps and the columns are those of solve_dense
        let nsteps = Cell::new(checkpoints.len());
        let on_step = |solver: &S, reason: &OdeSolverStopReason<Eqn::T>| {
            let mut state = solver.state_clone();
            // a solver is made only from the last checkpoint of a segment
            if matches!(reason, OdeSolverStopReason::InternalTimestep) {
                state.drop_sens_history();
            }
            checkpoints.push(state);
            nsteps.set(checkpoints.len());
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
        (reason, col) = dense_loop(solver, t_eval, col, on_step, write, no_reset)?;
    }
    times.extend_from_slice(&t_eval[start_col..col]);
    // no time depends on an event after the last one
    if let (OdeSolverStopReason::RootFound(t, root_idx), true) = (reason, col < t_eval.len()) {
        let (nsteps, minus) = (checkpoints.len(), solver.state_clone());
        if !has_reset {
            let state = minus.as_ref();
            record(col, t, state.y, with_sens.then_some(state.s), nsteps);
            times.push(t);
        }
        events.push(TapeEvent {
            nsteps,
            root_idx,
            minus,
            plus: None,
        });
    }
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
    //! Tests for the step derivatives. The reference derivatives are finite differences of
    //! single steps and, for whole trajectories, the solver's own forward sensitivities.

    //!
    //! Every solve runs at [RTOL] and [ATOL], and every check compares in the solvers' weighted
    //! norm at the same tolerances, scaled by a factor of its own: the checks compare derivatives
    //! over whole steps or trajectories, whose errors exceed the local errors the solvers
    //! control.

    use crate::ode_solver::step_ad2::tests::lane;
    use crate::{OdeEquations, OdeSolverProblem, Vector};

    const P: [f64; 3] = [1.5, 3.0, 1.0];
    const T_FINAL: f64 = 5.0;

    /// The relative tolerance of every solve and check.
    const RTOL: f64 = 1e-6;
    /// The absolute tolerance of every solve and check.
    const ATOL: f64 = 1e-10;

    /// `problem` with its solves at [RTOL] and [ATOL].
    fn with_tolerances<Eqn>(mut problem: OdeSolverProblem<Eqn>) -> OdeSolverProblem<Eqn>
    where
        Eqn: OdeEquations<T = f64>,
    {
        let ctx = problem.atol.context().clone();
        problem.rtol = RTOL;
        problem.atol = Eqn::V::from_element(problem.atol.len(), ATOL, ctx);
        problem
    }

    /// `value` (with a lane for each batch) is `reference` within `factor` in the solvers'
    /// weighted norm at [RTOL] and [ATOL].
    fn assert_close<V: Vector<T = f64>>(value: &V, reference: &V, factor: f64) {
        let atol = V::from_element(reference.len(), ATOL, reference.context().clone());
        value.assert_eq_norm(reference, &atol, RTOL, factor);
    }

    /// A basis of the directions `(y_dot, dy_dot, p_dot)` a step's inputs are perturbed along:
    /// each of `y`, `dy` and `p` on its own for the ODE. For the DAE, the directions keep the
    /// state consistent with the linearised constraint `y0 + y1 + y2 = p2`, and its time
    /// derivative `dy0 + dy1 + dy2 = 0`, as an inconsistent state makes a step jump, whatever
    /// its size: `y2` and `dy2` follow the other components.
    fn input_directions<V: Vector<T = f64>>(dae: bool) -> Vec<(V, V, V)> {
        let unit = |k: usize| {
            let mut e = [0.0; 3];
            e[k] = 1.0;
            e
        };
        let zero = [0.0; 3];
        let consistent = |mut y: [f64; 3], mut dy: [f64; 3], p: [f64; 3]| {
            if dae {
                y[2] = p[2] - y[0] - y[1];
                dy[2] = -dy[0] - dy[1];
            }
            let v = |x: [f64; 3]| V::from_vec(x.to_vec(), Default::default());
            (v(y), v(dy), v(p))
        };
        let free = if dae { 2 } else { 3 };
        let ys = (0..free).map(|k| consistent(unit(k), zero, zero));
        let dys = (0..free).map(|k| consistent(zero, unit(k), zero));
        let ps = (0..3).map(|k| consistent(zero, zero, unit(k)));
        ys.chain(dys).chain(ps).collect()
    }

    /// `$items` if the flag is `true`, nothing if it is `false`.
    macro_rules! if_flag {
        (true, { $($items:tt)* }) => { $($items)* };
        (false, { $($items:tt)* }) => {};
    }

    /// The tests for one solver and linear solver: on matrix type `$M`, for the solver built by
    /// the problem methods `$new`, `$from_state` (from a state of type `$State`, with a config of
    /// type `$Config`) and, with forward sensitivities, `$new_sens`, each given as the method
    /// name with any generic arguments. `dae` is whether the solver supports the DAE form of the
    /// model, and `refreshes` whether its derivatives can update the Newton matrix (an explicit
    /// solver has none). A single step is solved to the tolerances, so its checks allow the
    /// solvers' norm (a factor of 1); `trajectory_factor` is that of the checks over whole
    /// trajectories, whose errors accumulate over the steps.
    macro_rules! step_ad_tests {
        (
            $mod_name:ident,
            M = $M:ty,
            State = $State:ty,
            Config = $Config:ty,
            new = { $($new:tt)* },
            from_state = { $($from_state:tt)* },
            new_sens = { $($new_sens:tt)* },
            dae = $dae:tt,
            refreshes = $refreshes:tt,
            trajectory_factor = $trajectory_factor:expr $(,)?
        ) => {
            mod $mod_name {
                use super::{assert_close, input_directions, lane, with_tolerances, P, RTOL, T_FINAL};

                /// The forms of the model the solver supports: the ODE, and the DAE if `dae`.
                const FORMS: &[bool] = if $dae { &[false, true] } else { &[false] };
                use crate::error::{DiffsolError, OdeSolverError};
                use crate::ode_equations::test_models::ad_test_model::{
                    ad_test_problem, AdTestEqn,
                };
                use crate::ode_solver::OdeSolverStatistics;
                use crate::{
                    scale, Context, MatrixCommon, OdeEquations, OdeSolverMethod, OdeSolverProblem,
                    OdeSolverState, OdeSolverStopReason, StepVjp, Vector,
                };

                type M = $M;
                type V = <M as MatrixCommon>::V;

                /// The factor of the checks over whole trajectories.
                const TRAJECTORY_FACTOR: f64 = $trajectory_factor;
                /// The fraction of a step at which its interpolant is differentiated.
                const INTERPOLATE_THETA: f64 = 0.37;
                type Problem = OdeSolverProblem<AdTestEqn<M>>;

                type E = AdTestEqn<M>;

                fn new_solver(
                    p: &Problem,
                ) -> impl OdeSolverMethod<'_, E, State = $State, Config = $Config> + StepVjp<'_, E>
                {
                    p.$($new)*().unwrap()
                }

                fn solver_from_state(
                    p: &Problem,
                    state: $State,
                ) -> impl OdeSolverMethod<'_, E, State = $State> + StepVjp<'_, E> {
                    p.$($from_state)*(state).unwrap()
                }

                /// A solver with forward sensitivities.
                fn new_sens_solver(
                    p: &Problem,
                ) -> impl OdeSolverMethod<'_, E, State = $State, Config = $Config> + StepVjp<'_, E>
                {
                    p.$($new_sens)*().unwrap()
                }

                /// The test model.
                fn problem(dae: bool) -> Problem {
                    with_tolerances(ad_test_problem::<M>(P, dae, RTOL))
                }

                fn problem_at(p: &V, dae: bool) -> Problem {
                    let mut problem = problem(dae);
                    problem.eqn.set_params(p);
                    problem
                }

                fn params(problem: &Problem) -> V {
                    let mut p = V::zeros(3, Default::default());
                    problem.eqn.get_params(&mut p);
                    p
                }

                /// `x + e d`
                fn axpy(x: &V, e: f64, d: &V) -> V {
                    x.clone() + d.clone() * scale(e)
                }

                /// A copy of `state` with `y` and `dy` set, which also rebuilds its history.
                fn with_y_dy<S: OdeSolverState<V>>(state: &S, y: &V, dy: &V) -> S {
                    let mut s = state.clone();
                    let s_mut = s.as_mut();
                    s_mut.y.copy_from(y);
                    s_mut.dy.copy_from(dy);
                    s
                }

                fn y_dy<S: OdeSolverState<V>>(s: &S) -> (V, V) {
                    (s.as_ref().y.clone(), s.as_ref().dy.clone())
                }

                /// A solver started from `start`, after one step towards `tstop`.
                fn step_from(
                    problem: &Problem,
                    start: $State,
                    tstop: f64,
                ) -> impl OdeSolverMethod<'_, E, State = $State> + StepVjp<'_, E> {
                    let mut solver = solver_from_state(problem, start);
                    solver.set_stop_time(tstop).unwrap();
                    solver.step().unwrap();
                    solver
                }

                /// One step, from the state after `after` steps with its history rebuilt from
                /// `(y, dy)` (as after `state_mut`), and with a stop time at `tstop_fraction` of
                /// the step if given. The step's Jacobian, from its outputs `(y, h dy)` and the
                /// value `y(t_mid)` it interpolates at [INTERPOLATE_THETA] of the way through it
                /// to its inputs `(y, dy, p)`, by `step_vjp` (after `interpolate_vjp` for
                /// `y(t_mid)`, a row for each output) is checked against
                /// central finite differences of `step()` (a column for each input direction).
                /// Each entry is a single partial derivative, so a single step solved to the
                /// tolerances matches them in the solvers' norm. The output `h dy` is the step's
                /// increment, at the scale of `y`: `dy` itself carries rounding errors of
                /// `|y| / h` epsilons, which the finite differences cannot resolve when `h` is
                /// small.
                fn rebuilt_step(dae: bool, after: usize, tstop_fraction: Option<f64>) {
                    // the finite differences are the reference, so the Newton solves of their
                    // steps are converged well below the tolerances: their error is divided by
                    // the perturbation
                    let reference = |mut problem: Problem| {
                        problem.ode_options.nonlinear_solver_tolerance = 1e-8;
                        problem
                    };
                    let problem0 = reference(problem(dae));
                    let mut solver = new_solver(&problem0);
                    solver.set_stop_time(T_FINAL).unwrap();
                    for _ in 0..after {
                        solver.step().unwrap();
                    }
                    let state = solver.state_clone();
                    // restart from the state's (y, dy) with its history rebuilt, as after
                    // state_mut, so that the step's inputs are ones the test can perturb
                    let (y0, dy0) = y_dy(&state);
                    let t0 = state.as_ref().t;
                    let mut start = with_y_dy(&state, &y0, &dy0);

                    // finite differences, on steps that must take the same step size. The Newton
                    // error in dy = (history) / h grows as h shrinks, so eps is not too small
                    let p0 = params(&problem0);
                    let directions = input_directions::<V>(dae);
                    let eps = 1e-4;
                    // a perturbed problem and restart, along direction d: parameters
                    // p + e p_dot, y + e y_dot and dy + e dy_dot
                    let problem_e = |(_, _, p_dot): &(V, V, V), e: f64| {
                        reference(problem_at(&axpy(&p0, e, p_dot), dae))
                    };
                    let restart_e = |start: &$State, (y_dot, dy_dot, _): &(V, V, V), e: f64| {
                        with_y_dy(start, &axpy(&y0, e, y_dot), &axpy(&dy0, e, dy_dot))
                    };

                    // at a step size whose first attempt is accepted, for the step and all the
                    // perturbed ones: the size of a retried step depends on the error estimate,
                    // so it would differ between them. Probe steps find one: a perturbed dy is
                    // not f(y), which a method that takes its first stage from dy sees as error
                    // TODO: once https://github.com/martinjrobins/diffsol/issues/394 is fixed
                    // then we can turn off error control and this test would be simpler
                    let h_accepted = directions
                        .iter()
                        .flat_map(|d| [(d, 0.0), (d, eps), (d, -eps)])
                        .map(|(d, e)| {
                            step_from(&problem_e(d, e), restart_e(&start, d, e), T_FINAL)
                                .state()
                                .t
                                - t0
                        })
                        .fold(f64::INFINITY, f64::min);
                    *start.as_mut().h = 0.9 * h_accepted;
                    let tstop = tstop_fraction
                        .map(|f| t0 + f * start.as_ref().h)
                        .unwrap_or(T_FINAL);

                    let mut solver = step_from(&problem0, start.clone(), tstop);
                    let t_end = solver.state().t;
                    if tstop_fraction.is_some() {
                        assert!(
                            t_end < t0 + start.as_ref().h,
                            "the stop time did not shorten the step"
                        );
                    }

                    // a time within the step, at which the step's interpolant is differentiated
                    let t_mid = t0 + INTERPOLATE_THETA * (t_end - t0);
                    // the outputs (y, dy) after a step perturbed along d, and its interpolated
                    // y(t_mid)
                    let perturbed = |d: &(V, V, V), e: f64| {
                        let problem = problem_e(d, e);
                        let solver = step_from(&problem, restart_e(&start, d, e), tstop);
                        assert_eq!(solver.state().t, t_end, "the perturbed step changed size");
                        let (y, dy) = y_dy(&solver.state_clone());
                        let y_mid = solver.interpolate(t_mid).unwrap();
                        [y.clone_as_vec(), dy.clone_as_vec(), y_mid.clone_as_vec()].concat()
                    };
                    // fd[k][j]: the derivative of output k along direction j
                    let fd_columns: Vec<Vec<f64>> = directions
                        .iter()
                        .map(|d| {
                            let (plus, minus) = (perturbed(d, eps), perturbed(d, -eps));
                            plus.iter().zip(&minus).map(|(a, b)| (a - b) * 0.5 / eps).collect()
                        })
                        .collect();
                    let n_out = fd_columns[0].len();
                    // the rows of the outputs (y, h dy, y(t_mid))
                    let h = t_end - t0;
                    let row_scale = move |k: usize| if (3..6).contains(&k) { h } else { 1.0 };
                    let fd: Vec<f64> = (0..n_out)
                        .flat_map(|k| fd_columns.iter().map(move |column| row_scale(k) * column[k]))
                        .collect();

                    // vjp[k][j]: the cotangent of output k pulled back, against direction j
                    let end = solver.state_clone();
                    let unit = |k: usize| {
                        let mut e = V::zeros(3, Default::default());
                        e.set_index(k, 1.0);
                        e
                    };
                    let zero = V::zeros(3, Default::default());
                    let vjp: Vec<f64> = (0..n_out)
                        .flat_map(|k| {
                            let mut cot = match k {
                                0..3 => with_y_dy(&end.zeros_like(), &unit(k), &zero),
                                3..6 => with_y_dy(&end.zeros_like(), &zero, &unit(k - 3)),
                                _ => {
                                    let mut cot = end.zeros_like();
                                    solver
                                        .interpolate_vjp(&end, t_mid, &unit(k - 6), &mut cot)
                                        .unwrap();
                                    cot
                                }
                            };
                            let mut p_bar = V::zeros(3, Default::default());
                            solver.step_vjp(&end, &mut cot, &mut p_bar).unwrap();
                            directions
                                .iter()
                                .map(|(y_dot, dy_dot, p_dot)| {
                                    row_scale(k)
                                        * (cot.as_ref().y.dot(y_dot)
                                            + cot.as_ref().dy.dot(dy_dot)
                                            + p_bar.dot(p_dot))
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect();
                    assert_close(
                        &V::from_vec(vjp, Default::default()),
                        &V::from_vec(fd, Default::default()),
                        1.0,
                    );
                }

                fn rebuilt_steps(dae: bool) {
                    // the first step, steps partway through after order and step-size changes,
                    // and one whose first attempt is shortened by a stop time. A solver that
                    // takes fewer steps to the stop time has them clamped to the last but one
                    let problem = problem(dae);
                    let mut solver = new_solver(&problem);
                    solver.set_stop_time(T_FINAL).unwrap();
                    let last = solve_to_stop(&mut solver).len() - 2;
                    for after in [0, 5, 40, 100] {
                        rebuilt_step(dae, after.min(last), None);
                    }
                    rebuilt_step(dae, 40.min(last), Some(0.4));
                }

                #[test]
                fn rebuilt_steps_ode() {
                    rebuilt_steps(false);
                }

                if_flag!($dae, {
                    #[test]
                    fn rebuilt_steps_dae() {
                        rebuilt_steps(true);
                    }
                });

                /// Step `solver` until it reaches its stop time with `step`, and return the state
                /// after each step.
                fn solve_to_stop<'a, S: OdeSolverMethod<'a, E, State = $State>>(
                    solver: &mut S,
                ) -> Vec<$State> {
                    let mut checkpoints = Vec::new();
                    loop {
                        let reason = solver.step().unwrap();
                        checkpoints.push(solver.state_clone());
                        if let OdeSolverStopReason::TstopReached = reason {
                            break;
                        }
                    }
                    checkpoints
                }

                /// A cotangent pulled back from the end of `checkpoints[..end]` to `start`, a
                /// trajectory of a solver with forward sensitivities, against those
                /// sensitivities: for each parameter `k`, the derivative of `<c, (y, dy)>` at the
                /// end, `<c, (s_k, ds_k)>`, is the cotangent's at the start against
                /// `(s_k, ds_k)` there, plus `p_bar[k]`. With `interpolated`, `(t, s(t))` within
                /// the last step, it is instead the derivative of `<c, y(t)>`, `<c, s_k(t)>`,
                /// pulled back through the interpolation with `interpolate_vjp`.
                fn assert_vjp_matches_sensitivities<'a, S>(
                    solver: &mut S,
                    start: &$State,
                    checkpoints: &[$State],
                    end: usize,
                    interpolated: Option<&(f64, V)>,
                ) where
                    S: StepVjp<'a, E, State = $State>,
                {
                    let (c_y, c_dy): (V, V) = (
                        V::rand(3, 1.3, Default::default()),
                        V::rand(3, 2.1, Default::default()),
                    );
                    let last = &checkpoints[end - 1];
                    let mut cot = match interpolated {
                        Some((t, _)) => {
                            let mut cot = last.zeros_like();
                            solver.interpolate_vjp(last, *t, &c_y, &mut cot).unwrap();
                            cot
                        }
                        None => with_y_dy(&last.zeros_like(), &c_y, &c_dy),
                    };
                    let mut p_bar = V::zeros(3, Default::default());
                    for checkpoint in checkpoints[..end].iter().rev() {
                        solver.step_vjp(checkpoint, &mut cot, &mut p_bar).unwrap();
                    }
                    let (s_end, ds_end) = (last.as_ref().s, last.as_ref().ds);
                    let (s0, ds0) = (start.as_ref().s, start.as_ref().ds);
                    let (forward, backward): (Vec<f64>, Vec<f64>) = (0..3)
                        .map(|k| {
                            let forward = match interpolated {
                                Some((_, s_t)) => c_y.dot(&lane(s_t, k)),
                                None => c_y.dot(&lane(s_end, k)) + c_dy.dot(&lane(ds_end, k)),
                            };
                            let backward = cot.as_ref().y.dot(&lane(s0, k))
                                + cot.as_ref().dy.dot(&lane(ds0, k))
                                + p_bar.get_index(k);
                            (forward, backward)
                        })
                        .unzip();
                    assert_close(
                        &V::from_vec(backward, Default::default()),
                        &V::from_vec(forward, Default::default()),
                        TRAJECTORY_FACTOR,
                    );
                }

                /// The cotangent pulled back through the checkpoints of a solver with forward
                /// sensitivities matches them, for trajectories ending at many steps along the
                /// way, so that the comparison includes steps whose step size changes at their end,
                /// and for values interpolated within those steps.
                fn sensitivities(dae: bool) {
                    let problem = problem(dae);
                    let mut solver = new_sens_solver(&problem);
                    solver.set_stop_time(T_FINAL).unwrap();
                    let start = solver.state_clone();
                    // the state after each step, and (t, s(t)) interpolated within it
                    let mut checkpoints = Vec::new();
                    let mut interpolated = Vec::new();
                    let mut t_start = start.as_ref().t;
                    loop {
                        let reason = solver.step().unwrap();
                        checkpoints.push(solver.state_clone());
                        let t_end = solver.state().t;
                        let t = t_start + INTERPOLATE_THETA * (t_end - t_start);
                        interpolated.push((t, solver.interpolate_sens(t).unwrap()));
                        t_start = t_end;
                        if let OdeSolverStopReason::TstopReached = reason {
                            break;
                        }
                    }
                    let n = checkpoints.len();
                    // each pull back runs through every step before its end, so a few ends
                    // spread over the trajectory test all the steps, at a cost linear in n
                    for end in (1..n).step_by(n.div_ceil(10)).chain([n]) {
                        for interpolated in [None, Some(&interpolated[end - 1])] {
                            assert_vjp_matches_sensitivities(
                                &mut solver,
                                &start,
                                &checkpoints,
                                end,
                                interpolated,
                            );
                        }
                    }
                }

                #[test]
                fn sensitivities_ode() {
                    sensitivities(false);
                }

                if_flag!($dae, {
                    #[test]
                    fn sensitivities_dae() {
                        sensitivities(true);
                    }
                });

                /// A `set_stop_time` between steps rescales the solver's history after the
                /// checkpoint of the step before was taken: the next step's replay starts from the
                /// history as that checkpoint has it. Before the first step, the stop time
                /// shortens the first step, from the initial history. BDF splits the distance
                /// to a stop time within the next two steps into two equal steps instead.
                #[test]
                fn set_stop_time_between_steps() {
                    for (steps_before, steps_to_stop) in [(0, 0.3), (10, 0.3), (10, 1.5)] {
                        let problem = problem(false);
                        let mut solver = new_sens_solver(&problem);
                        let start = solver.state_clone();
                        let mut checkpoints = Vec::new();
                        for _ in 0..steps_before {
                            solver.step().unwrap();
                            checkpoints.push(solver.state_clone());
                        }
                        let (t, h) = (solver.state().t, solver.state().h);
                        solver.set_stop_time(t + steps_to_stop * h).unwrap();
                        // only BDF balances the steps to a stop time more than a step away
                        assert!(
                            solver.state().h != h || steps_to_stop > 1.0,
                            "the stop time did not rescale the state"
                        );
                        checkpoints.extend(solve_to_stop(&mut solver));
                        let n = checkpoints.len();
                        assert_vjp_matches_sensitivities(&mut solver, &start, &checkpoints, n, None);
                    }
                }

                /// A cotangent carrying three directions in its lanes, pulled back through a
                /// trajectory, against each direction on its own.
                fn batched_directions(dae: bool) {
                    let problem = problem(dae);
                    let mut solver = new_solver(&problem);
                    solver.set_stop_time(T_FINAL).unwrap();
                    let checkpoints = solve_to_stop(&mut solver);
                    let end = checkpoints.last().unwrap();
                    let mut cot = end.zeros_like_with_directions(3).unwrap();
                    let ctx3 = cot.as_ref().y.context().clone();
                    let (c_y, c_dy) =
                        (V::rand(3, 2.3, ctx3.clone()), V::rand(3, 2.9, ctx3.clone()));
                    cot = with_y_dy(&cot, &c_y, &c_dy);
                    let mut p_bar = V::zeros(3, ctx3.clone());
                    let mut cots: Vec<_> = (0..3)
                        .map(|k| with_y_dy(&end.zeros_like(), &lane(&c_y, k), &lane(&c_dy, k)))
                        .collect();
                    let mut p_bars: Vec<_> =
                        (0..3).map(|_| V::zeros(3, Default::default())).collect();
                    for checkpoint in checkpoints.iter().rev() {
                        solver.step_vjp(checkpoint, &mut cot, &mut p_bar).unwrap();
                        for (c, p) in cots.iter_mut().zip(&mut p_bars) {
                            solver.step_vjp(checkpoint, c, p).unwrap();
                        }
                    }
                    // a batched solve iterates until its worst lane converges, so each lane
                    // agrees with its own run to within the solves' tolerance
                    let assert_lanes = |batched: &V, single: &[V]| {
                        for (k, single) in single.iter().enumerate() {
                            assert_close(&lane(batched, k), single, TRAJECTORY_FACTOR);
                        }
                    };
                    let (y, dy): (Vec<_>, Vec<_>) = cots.iter().map(y_dy).unzip();
                    assert_lanes(cot.as_ref().y, &y);
                    assert_lanes(cot.as_ref().dy, &dy);
                    assert_lanes(&p_bar, &p_bars);
                }

                #[test]
                fn batched_directions_ode() {
                    batched_directions(false);
                }

                if_flag!($dae, {
                    #[test]
                    fn batched_directions_dae() {
                        batched_directions(true);
                    }
                });

                /// A parameter cotangent with fewer lanes than the cotangent, or with the wrong
                /// number of elements, is an error.
                #[test]
                fn input_mismatch() {
                    let problem = problem(false);
                    let mut solver = new_solver(&problem);
                    solver.step().unwrap();
                    let end = solver.state_clone();
                    let ctx = end.as_ref().y.context().clone();
                    let with_lanes = |n: usize| V::zeros(3, ctx.clone_with_nbatch(n).unwrap());
                    let mut cot = end.zeros_like_with_directions(3).unwrap();
                    let r = solver.step_vjp(&end, &mut cot.clone(), &mut with_lanes(1));
                    assert!(
                        matches!(
                            r,
                            Err(DiffsolError::OdeSolverError(
                                OdeSolverError::StepDifferentiationBatchMismatch { .. }
                            ))
                        ),
                        "1-lane p_bar, 3-lane cotangent"
                    );
                    let r = solver.step_vjp(&end, &mut end.zeros_like(), &mut V::zeros(2, ctx));
                    assert!(
                        matches!(
                            r,
                            Err(DiffsolError::OdeSolverError(
                                OdeSolverError::StepDifferentiationSizeMismatch { .. }
                            ))
                        ),
                        "p_bar of 2 elements, 3 parameters"
                    );
                    solver.step_vjp(&end, &mut cot, &mut with_lanes(3)).unwrap();
                }

                /// `interpolate_vjp` accepts the times `interpolate` accepted straight after the
                /// step, with the same errors, and rejects a state that is not the end of a step
                /// and a `y_bar` that does not fit the cotangent.
                #[test]
                fn interpolate_vjp_bad_inputs() {
                    let problem = problem(false);
                    let mut solver = new_solver(&problem);
                    let start = solver.state_clone();
                    let t0 = start.as_ref().t;
                    let y_bar = V::from_element(3, 1.0, Default::default());
                    let r = solver.interpolate_vjp(&start, t0, &y_bar, &mut start.zeros_like());
                    assert!(
                        matches!(
                            r,
                            Err(DiffsolError::OdeSolverError(
                                OdeSolverError::NoStepToDifferentiate
                            ))
                        ),
                        "no step"
                    );

                    solver.step().unwrap();
                    let end = solver.state_clone();
                    let t1 = end.as_ref().t;
                    let h = t1 - t0;
                    for t in [t0 - 0.1 * h, t0, t0 + 0.5 * h, t1, t1 + 0.1 * h] {
                        let forward = solver.interpolate(t).map(|_| ()).map_err(|e| e.to_string());
                        let vjp = solver
                            .interpolate_vjp(&end, t, &y_bar, &mut end.zeros_like())
                            .map_err(|e| e.to_string());
                        assert_eq!(vjp, forward, "t = {t} in the step from {t0} to {t1}");
                    }

                    let mut cot = end.zeros_like_with_directions(3).unwrap();
                    let r = solver.interpolate_vjp(&end, t1, &y_bar, &mut cot);
                    assert!(
                        matches!(
                            r,
                            Err(DiffsolError::OdeSolverError(
                                OdeSolverError::StepDifferentiationBatchMismatch { .. }
                            ))
                        ),
                        "1-lane y_bar, 3-lane cotangent"
                    );
                    let short = V::zeros(2, Default::default());
                    let r = solver.interpolate_vjp(&end, t1, &short, &mut end.zeros_like());
                    assert!(
                        matches!(
                            r,
                            Err(DiffsolError::OdeSolverError(
                                OdeSolverError::StepDifferentiationSizeMismatch { .. }
                            ))
                        ),
                        "y_bar of 2 elements, 3 states"
                    );
                    for t in [t0, t1] {
                        solver
                            .interpolate_vjp(&end, t, &y_bar, &mut end.zeros_like())
                            .unwrap();
                    }
                }

                /// `with_vjp` is `plain` with `n` Jacobian updates added, where `updates(n)`: those
                /// a failed solve is retried after, those the schedule makes for each step, and
                /// any for a matrix that was not yet set.
                fn assert_only_jacobian_updates_added(
                    with_vjp: &OdeSolverStatistics,
                    plain: &OdeSolverStatistics,
                    updates: impl Fn(usize) -> bool,
                ) {
                    let mut with_vjp = with_vjp.clone();
                    let n = with_vjp.number_of_linear_solver_setups
                        - plain.number_of_linear_solver_setups;
                    assert!(updates(n), "unexpected number of Jacobian updates: {n}");
                    with_vjp.number_of_linear_solver_setups =
                        plain.number_of_linear_solver_setups;
                    with_vjp.number_of_linear_solver_setups_from_first_convergence_fail =
                        plain.number_of_linear_solver_setups_from_first_convergence_fail;
                    with_vjp.number_of_linear_solver_setups_from_second_convergence_fail =
                        plain.number_of_linear_solver_setups_from_second_convergence_fail;
                    with_vjp.number_of_linear_solver_setups_from_checkpoint =
                        plain.number_of_linear_solver_setups_from_checkpoint;
                    with_vjp.number_of_linear_solver_setups_from_step_success =
                        plain.number_of_linear_solver_setups_from_step_success;
                    assert_eq!(format!("{with_vjp:?}"), format!("{plain:?}"));
                }

                /// Pulling a cotangent back through the checkpoints leaves the solver's statistics
                /// alone, apart from the Jacobian updates it makes.
                #[test]
                fn step_vjp_adds_only_jacobian_updates() {
                    let mut problem = problem($dae);
                    problem.ode_options.derivative_solve_max_iter = 1;
                    let mut solver = new_solver(&problem);
                    solver.set_stop_time(T_FINAL).unwrap();
                    let checkpoints = solve_to_stop(&mut solver);
                    let plain = solver.get_statistics().clone();
                    let end = checkpoints.last().unwrap();
                    let mut cot = with_y_dy(
                        &end.zeros_like(),
                        &V::rand(3, 1.3, Default::default()),
                        &V::rand(3, 2.1, Default::default()),
                    );
                    let mut p_bar = V::zeros(3, Default::default());
                    for checkpoint in checkpoints.iter().rev() {
                        let _ = solver.step_vjp(checkpoint, &mut cot, &mut p_bar);
                    }
                    assert_only_jacobian_updates_added(solver.get_statistics(), &plain, |n| {
                        if $refreshes {
                            n > 0
                        } else {
                            n == 0
                        }
                    });
                }

                /// A `step` after a `step_vjp` takes the step it would have taken anyway: the
                /// derivative leaves nothing behind that changes the forward solve.
                #[test]
                fn step_after_step_vjp() {
                    for &dae in FORMS {
                        let problem = problem(dae);
                        let mut plain = new_solver(&problem);
                        let mut solver = new_solver(&problem);
                        let mut p_bar = V::zeros(3, Default::default());
                        for _ in 0..20 {
                            plain.step().unwrap();
                            solver.step().unwrap();
                            let end = solver.state_clone();
                            let mut cot = with_y_dy(
                                &end.zeros_like(),
                                &V::rand(3, 1.3, Default::default()),
                                &V::rand(3, 2.1, Default::default()),
                            );
                            solver.step_vjp(&end, &mut cot, &mut p_bar).unwrap();
                        }
                        assert_close(solver.state().y, plain.state().y, TRAJECTORY_FACTOR);
                    }
                }

                fn assert_no_step<'a, S>(solver: &mut S, what: &str)
                where
                    S: StepVjp<'a, AdTestEqn<M>>,
                {
                    let end = solver.state_clone();
                    let mut t = end.zeros_like();
                    let mut p_bar = V::zeros(3, Default::default());
                    assert!(
                        solver.step_vjp(&end, &mut t, &mut p_bar).is_err(),
                        "vjp after {what}"
                    );
                }

                /// `step_vjp` needs a state at the end of a step: not one before any step was
                /// taken, nor one modified or moved back within the step since.
                #[test]
                fn no_step() {
                    let problem = problem(false);
                    let mut solver = new_solver(&problem);
                    assert_no_step(&mut solver, "no step");

                    solver.step().unwrap();
                    solver.state_mut();
                    assert_no_step(&mut solver, "state_mut");

                    solver.step().unwrap();
                    // the next step is at most twice the last one, so this is within it
                    let t = solver.state().t - 0.25 * solver.state().h;
                    solver.state_mut_back(t).unwrap();
                    assert_no_step(&mut solver, "state_mut_back");
                }
            }
        };
    }

    step_ad_tests!(
        bdf_dense,
        M = crate::NalgebraMat<f64>,
        State = crate::BdfState<crate::NalgebraVec<f64>>,
        Config = crate::BdfConfig<f64>,
        new = { bdf::<crate::NalgebraLU<f64>> },
        from_state = { bdf_solver::<crate::NalgebraLU<f64>> },
        new_sens = { bdf_sens::<crate::NalgebraLU<f64>> },
        dae = true,
        refreshes = true,
        trajectory_factor = 50.0,
    );
    step_ad_tests!(
        bdf_sparse,
        M = crate::FaerSparseMat<f64>,
        State = crate::BdfState<crate::FaerVec<f64>>,
        Config = crate::BdfConfig<f64>,
        new = { bdf::<crate::FaerSparseLU<f64>> },
        from_state = { bdf_solver::<crate::FaerSparseLU<f64>> },
        new_sens = { bdf_sens::<crate::FaerSparseLU<f64>> },
        dae = true,
        refreshes = true,
        trajectory_factor = 50.0,
    );
    step_ad_tests!(
        tr_bdf2_dense,
        M = crate::NalgebraMat<f64>,
        State = crate::RkState<crate::NalgebraVec<f64>>,
        Config = crate::SdirkConfig<f64>,
        new = { tr_bdf2::<crate::NalgebraLU<f64>> },
        from_state = { tr_bdf2_solver::<crate::NalgebraLU<f64>> },
        new_sens = { tr_bdf2_sens::<crate::NalgebraLU<f64>> },
        dae = true,
        refreshes = true,
        trajectory_factor = 1.0,
    );
    step_ad_tests!(
        tr_bdf2_sparse,
        M = crate::FaerSparseMat<f64>,
        State = crate::RkState<crate::FaerVec<f64>>,
        Config = crate::SdirkConfig<f64>,
        new = { tr_bdf2::<crate::FaerSparseLU<f64>> },
        from_state = { tr_bdf2_solver::<crate::FaerSparseLU<f64>> },
        new_sens = { tr_bdf2_sens::<crate::FaerSparseLU<f64>> },
        dae = true,
        refreshes = true,
        trajectory_factor = 1.0,
    );
    step_ad_tests!(
        esdirk34_dense,
        M = crate::NalgebraMat<f64>,
        State = crate::RkState<crate::NalgebraVec<f64>>,
        Config = crate::SdirkConfig<f64>,
        new = { esdirk34::<crate::NalgebraLU<f64>> },
        from_state = { esdirk34_solver::<crate::NalgebraLU<f64>> },
        new_sens = { esdirk34_sens::<crate::NalgebraLU<f64>> },
        dae = true,
        refreshes = true,
        trajectory_factor = 20.0,
    );
    step_ad_tests!(
        tsit45_dense,
        M = crate::NalgebraMat<f64>,
        State = crate::RkState<crate::NalgebraVec<f64>>,
        Config = crate::ExplicitRkConfig<f64>,
        new = { tsit45 },
        from_state = { tsit45_solver },
        new_sens = { tsit45_sens },
        dae = false,
        refreshes = false,
        trajectory_factor = 1.0,
    );

    /// [crate::StepVjp::solve_dense_vjp] against forward sensitivities, for the loss `G = 1/2 sum_i |u(t_i)|^2`. They are different
    /// discretisations of the same gradient, so they agree to the solver tolerances.
    ///
    mod gradients {
        use super::{assert_close, lane, with_tolerances, P, RTOL};
        use crate::ode_equations::test_models::ad_test_model::ad_test_problem;
        use crate::ode_equations::test_models::{
            exponential_decay::{
                exponential_decay_problem_adjoint, exponential_decay_problem_sens_with_out,
            },
            robertson::{robertson_adjoint, robertson_sens},
            robertson_ode::robertson_ode,
        };
        use crate::{
            Context, DefaultDenseMatrix, DenseMatrix, MatrixCommon, NalgebraLU, NalgebraMat,
            NalgebraVec, StepVjp, Vector, VectorView, VectorViewMut,
        };
        use crate::{OdeEquationsImplicitSens, SensitivitiesOdeSolverMethod};

        type M = NalgebraMat<f64>;
        type V = NalgebraVec<f64>;
        type LS = NalgebraLU<f64>;
        type SparseM = crate::FaerSparseMat<f64>;
        type SparseLS = crate::FaerSparseLU<f64>;

        /// The loss of a dense solution, `1/2 sum_i |u(t_i)|^2`, in each lane.
        fn dense_loss<V: Vector<T = f64> + DefaultDenseMatrix>(soln: &V::M) -> V {
            let ctx = soln.column(0).into_owned().context().clone();
            let mut loss = V::zeros(1, ctx);
            for i in 0..soln.ncols() {
                let u = soln.column(i).into_owned();
                loss.for_each_batch_host([&u], |l, [u], _| {
                    l[0] += 0.5 * u.iter().map(|x| x * x).sum::<f64>()
                });
            }
            loss
        }

        /// `g += 1/2 |u|^2`, in every lane
        fn half_squares<V: Vector<T = f64>>(_i: usize, _t: f64, u: &V, g: &mut V) {
            g.for_each_batch_host([u], |g, [u], _| {
                g[0] += 0.5 * u.iter().map(|x| x * x).sum::<f64>()
            });
        }

        /// `dg/du = u`, in every lane
        fn identity<V: Vector<T = f64>>(_i: usize, _t: f64, u: &V, dgdu: &mut V) {
            dgdu.for_each_batch_host([u], |d, [u], _| d.copy_from_slice(u));
        }

        /// The loss and its gradient by forward sensitivities, from `solver`.
        fn sens_gradient<'a, Eqn, S>(t_eval: &[f64], mut solver: S) -> (Eqn::V, Eqn::V)
        where
            Eqn: OdeEquationsImplicitSens<T = f64> + 'a,
            Eqn::V: DefaultDenseMatrix,
            Eqn::M: crate::DefaultSolver,
            S: SensitivitiesOdeSolverMethod<'a, Eqn>,
        {
            let (soln, sens, _) = solver.solve_dense_sensitivities(t_eval).unwrap();
            let ctx = soln.column(0).into_owned().context().clone();
            // the entries of lane `k` of every column
            let lane_entries = |m: &<Eqn::V as DefaultDenseMatrix>::M, k: usize| {
                (0..m.ncols())
                    .flat_map(|i| lane(&m.column(i).into_owned(), k).clone_as_vec())
                    .collect::<Vec<_>>()
            };
            let lanes = ctx.nbatch();
            let ys: Vec<Vec<f64>> = (0..lanes).map(|k| lane_entries(&soln, k)).collect();
            let loss = dense_loss::<Eqn::V>(&soln);
            let grads: Vec<Vec<f64>> = (0..lanes)
                .map(|k| {
                    sens.iter()
                        .map(|s| {
                            lane_entries(s, k)
                                .iter()
                                .zip(&ys[k])
                                .map(|(s, y)| s * y)
                                .sum()
                        })
                        .collect()
                })
                .collect();
            let mut grad = Eqn::V::zeros(sens.len(), ctx);
            grad.for_each_batch_host([], |g, [], k| g.copy_from_slice(&grads[k]));
            (loss, grad)
        }

        /// Lane `k` of a batched vector.
        fn t_evals(problem_times: impl Iterator<Item = f64>, tmax: f64) -> Vec<f64> {
            problem_times.filter(|t| *t > 0.0 && *t <= tmax).collect()
        }

        // Against forward sensitivities. The continuous adjoint does not yet solve the DAE form
        // of Robertson (its jumps at the output times leave the algebraic adjoint states
        // inconsistent), and with tight tolerances it fails on the ODE form before Robertson's
        // long horizon, which these reach. The AD test model's initial state and its consistent
        // initialisation depend on the parameters, which tests the derivative of the initial
        // state.
        macro_rules! sens_gradient_tests {
            ($($name:ident: $problem:expr, $sens_problem:expr, $t_eval:expr,
               $solver:ident $(::<$ls:ty>)?, $sens:ident $(::<$sls:ty>)?, $factor:expr;)+) => {
                $(
                    #[test]
                    fn $name() {
                        let problem = with_tolerances($problem);
                        let sens_problem = with_tolerances($sens_problem);
                        let t_eval: Vec<f64> = $t_eval;
                        let (loss, grad) = problem
                            .$solver$(::<$ls>)?()
                            .unwrap()
                            .solve_dense_vjp(&t_eval, 1, half_squares, identity)
                            .unwrap();
                        let (sens_loss, sens_grad) =
                            sens_gradient(&t_eval, sens_problem.$sens$(::<$sls>)?().unwrap());
                        assert_close(&loss, &sens_loss, $factor);
                        assert_close(&grad, &sens_grad, $factor);
                    }
                )+
            };
        }

        fn robertson_t_eval() -> Vec<f64> {
            let (_, soln) = robertson_adjoint::<M>();
            t_evals(soln.solution_points.iter().map(|p| p.t), 4e8)
        }

        // Both interpolate to the output times, so they differentiate the same outputs, with
        // linear solves converged to the derivative solves' tolerance (see
        // OdeSolverOptions::derivative_solve_tolerance), whose errors accumulate over
        // Robertson's long horizon.
        sens_gradient_tests! {
            robertson_bdf: robertson_adjoint::<M>().0, robertson_sens::<M>().0,
                robertson_t_eval(), bdf::<LS>, bdf_sens::<LS>, 15.0;
            robertson_esdirk34: robertson_adjoint::<M>().0, robertson_sens::<M>().0,
                robertson_t_eval(), esdirk34::<LS>, esdirk34_sens::<LS>, 10.0;
            robertson_bdf_faer_sparse: robertson_adjoint::<SparseM>().0,
                robertson_sens::<SparseM>().0, robertson_t_eval(), bdf::<SparseLS>,
                bdf_sens::<SparseLS>, 15.0;
            robertson_esdirk34_faer_sparse: robertson_adjoint::<SparseM>().0,
                robertson_sens::<SparseM>().0, robertson_t_eval(), esdirk34::<SparseLS>,
                esdirk34_sens::<SparseLS>, 10.0;
            robertson_ode_bdf: robertson_ode::<M>(2).0,
                robertson_ode::<M>(2).0, robertson_t_eval(), bdf::<LS>, bdf_sens::<LS>, 200.0;
            robertson_ode_esdirk34: robertson_ode::<M>(2).0,
                robertson_ode::<M>(2).0, robertson_t_eval(), esdirk34::<LS>, esdirk34_sens::<LS>,
                20.0;
            ad_test_dae_bdf: ad_test_problem::<M>(P, true, RTOL), ad_test_problem::<M>(P, true, RTOL),
                vec![1.0, 2.0, 5.0], bdf::<LS>, bdf_sens::<LS>, 2.0;
            ad_test_dae_esdirk34: ad_test_problem::<M>(P, true, RTOL),
                ad_test_problem::<M>(P, true, RTOL), vec![1.0, 2.0, 5.0], esdirk34::<LS>, esdirk34_sens::<LS>,
                1.0;
            ad_test_ode_tr_bdf2: ad_test_problem::<M>(P, false, RTOL),
                ad_test_problem::<M>(P, false, RTOL), vec![0.0, 1.0, 5.0], tr_bdf2::<LS>, tr_bdf2_sens::<LS>,
                1.0;
            exponential_decay_tsit45: exponential_decay_problem_adjoint::<M>(false, false).0,
                exponential_decay_problem_sens_with_out::<M>(false).0,
                (1..10).map(f64::from).collect(), tsit45, tsit45_sens, 1.0;
        }

        /// The transposed solves are normalised by the scale of their right-hand side, so
        /// scaling the loss gradient scales the parameter gradient by the same factor, to
        /// rounding, and the solves converge whatever the scale of the loss.
        #[test]
        fn gradient_invariant_to_loss_scale() {
            let t_eval = robertson_t_eval();
            let problem = with_tolerances(robertson_ode::<M>(1).0);
            let grad_at_scale = |scale: f64, esdirk: bool| {
                let dgdu = move |_i: usize, _t: f64, u: &V, dgdu: &mut V| {
                    dgdu.for_each_batch_host([u], |d, [u], _| {
                        d.iter_mut().zip(u).for_each(|(d, u)| *d = scale * u)
                    });
                };
                let (_, grad) = if esdirk {
                    problem.esdirk34::<LS>().unwrap().solve_dense_vjp(
                        &t_eval,
                        1,
                        half_squares,
                        dgdu,
                    )
                } else {
                    problem
                        .bdf::<LS>()
                        .unwrap()
                        .solve_dense_vjp(&t_eval, 1, half_squares, dgdu)
                }
                .unwrap();
                grad.clone_as_vec()
                    .into_iter()
                    .map(|g| g / scale)
                    .collect::<Vec<_>>()
            };
            for esdirk in [false, true] {
                let reference = grad_at_scale(1.0, esdirk);
                for scale in [1e-6, 1e8] {
                    let grad = grad_at_scale(scale, esdirk);
                    for (g, r) in grad.iter().zip(&reference) {
                        assert!(
                            (g - r).abs() <= 1e-10 * r.abs(),
                            "scale {scale:e}: {grad:?} != {reference:?}"
                        );
                    }
                }
            }
        }

        /// `solve_dense_vjp` takes the steps of `solve_dense` and interpolates as it does, so
        /// its loss is that of the dense solution, to rounding.
        #[test]
        fn loss_matches_solve_dense() {
            use crate::OdeSolverMethod;
            let t_eval: Vec<f64> = (1..10).map(f64::from).collect();
            let problem = with_tolerances(exponential_decay_problem_adjoint::<M>(false, false).0);
            let (loss, _) = problem
                .tsit45()
                .unwrap()
                .solve_dense_vjp(&t_eval, 1, half_squares, identity)
                .unwrap();
            let (soln, _) = problem.tsit45().unwrap().solve_dense(&t_eval).unwrap();
            loss.assert_eq_st(&dense_loss(&soln), 1e-14 * loss.get_index(0).abs());

            let t_eval = robertson_t_eval();
            let problem = with_tolerances(robertson_adjoint::<M>().0);
            let (loss, _) = problem
                .bdf::<LS>()
                .unwrap()
                .solve_dense_vjp(&t_eval, 1, half_squares, identity)
                .unwrap();
            let (soln, _) = problem.bdf::<LS>().unwrap().solve_dense(&t_eval).unwrap();
            loss.assert_eq_st(&dense_loss(&soln), 1e-14 * loss.get_index(0).abs());
        }

        /// Two losses carried in the lanes of one solve, `G_0 = 1/2 sum |u|^2` and
        /// `G_1 = sum u_0`, against a solve for each.
        #[test]
        fn two_directions() {
            let problem = with_tolerances(robertson_adjoint::<M>().0);
            let t_eval = robertson_t_eval();
            let first = |_: usize, _: f64, u: &V, g: &mut V| {
                g.for_each_batch_host([u], |g, [u], _| g[0] += u[0])
            };
            let first_grad = |_: usize, _: f64, _u: &V, d: &mut V| {
                d.for_each_batch_host([], |d, [], _| d[0] = 1.0)
            };
            let (loss, grad) = problem
                .bdf::<LS>()
                .unwrap()
                .solve_dense_vjp(
                    &t_eval,
                    2,
                    |_, _, u, g| {
                        g.for_each_batch_host([u], |g, [u], lane| {
                            g[0] += if lane % 2 == 0 {
                                0.5 * u.iter().map(|x| x * x).sum::<f64>()
                            } else {
                                u[0]
                            }
                        })
                    },
                    |_, _, u, d| {
                        d.for_each_batch_host([u], |d, [u], lane| {
                            if lane % 2 == 0 {
                                d.copy_from_slice(u)
                            } else {
                                d[0] = 1.0
                            }
                        })
                    },
                )
                .unwrap();
            assert_eq!(grad.context().nbatch(), 2);
            let singles = [
                problem
                    .bdf::<LS>()
                    .unwrap()
                    .solve_dense_vjp(&t_eval, 1, half_squares, identity)
                    .unwrap(),
                problem
                    .bdf::<LS>()
                    .unwrap()
                    .solve_dense_vjp(&t_eval, 1, first, first_grad)
                    .unwrap(),
            ];
            // a batched solve iterates until its worst lane converges, so each lane agrees with
            // its own solve to within the solves' tolerance
            for (k, (single_loss, single_grad)) in singles.iter().enumerate() {
                assert_close(&lane(&loss, k), single_loss, 1.0);
                assert_close(&lane(&grad, k), single_grad, 1.0);
            }
        }

        /// The derivative of the consistent initial state, against central finite differences,
        /// for a DAE whose consistent `dy` and algebraic `y` depend on the parameters:
        /// `x' = -p0 x + z`, `0 = p1 x + p2 - z`, from `x = p0`.
        #[test]
        fn initial_state_derivative() {
            use crate::{OdeBuilder, OdeSolverMethod, OdeSolverState};
            let problem_at = |p: [f64; 3]| {
                let problem = OdeBuilder::<M>::new()
                    .p(p)
                    .rhs_adjoint_implicit(
                        |x: &[f64], p: &[f64], _t: f64, y: &mut [f64]| {
                            y[0] = -p[0] * x[0] + x[1];
                            y[1] = p[1] * x[0] + p[2] - x[1];
                        },
                        |_x: &[f64], p: &[f64], _t: f64, v: &[f64], y: &mut [f64]| {
                            y[0] = -p[0] * v[0] + v[1];
                            y[1] = p[1] * v[0] - v[1];
                        },
                        // -J^T v
                        |_x: &[f64], p: &[f64], _t: f64, v: &[f64], y: &mut [f64]| {
                            y[0] = p[0] * v[0] - p[1] * v[1];
                            y[1] = -v[0] + v[1];
                        },
                        // -f_p^T v
                        |x: &[f64], _p: &[f64], _t: f64, v: &[f64], y: &mut [f64]| {
                            y[0] = x[0] * v[0];
                            y[1] = -x[0] * v[1];
                            y[2] = -v[1];
                        },
                    )
                    .mass_adjoint(
                        |x: &[f64], _p: &[f64], _t: f64, beta: f64, y: &mut [f64]| {
                            y[0] = x[0] + beta * y[0];
                            y[1] *= beta;
                        },
                        |x: &[f64], _p: &[f64], _t: f64, beta: f64, y: &mut [f64]| {
                            y[0] = x[0] + beta * y[0];
                            y[1] *= beta;
                        },
                    )
                    .init_adjoint(
                        |p: &[f64], _t: f64, y: &mut [f64]| {
                            y[0] = p[0];
                            y[1] = 0.0;
                        },
                        // -y0_p^T v
                        |_p: &[f64], _t: f64, v: &[f64], y: &mut [f64]| {
                            y[0] = -v[0];
                            y[1] = 0.0;
                            y[2] = 0.0;
                        },
                        2,
                    )
                    .build()
                    .unwrap();
                with_tolerances(problem)
            };
            let p = [0.5, 2.0, 0.3];
            let (c_y, c_dy) = ([0.7, -1.3], [1.1, 0.4]);
            let objective = |p: [f64; 3]| {
                let state = problem_at(p).bdf_state::<LS>().unwrap();
                let (y, dy) = (
                    state.as_ref().y.clone_as_vec(),
                    state.as_ref().dy.clone_as_vec(),
                );
                (0..2).map(|i| c_y[i] * y[i] + c_dy[i] * dy[i]).sum::<f64>()
            };

            let problem = problem_at(p);
            let mut solver = problem.bdf::<LS>().unwrap();
            let start = solver.state_clone();
            let mut cot = start.zeros_like();
            cot.as_mut()
                .y
                .copy_from(&V::from_vec(c_y.to_vec(), Default::default()));
            cot.as_mut()
                .dy
                .copy_from(&V::from_vec(c_dy.to_vec(), Default::default()));
            let mut p_bar = V::zeros(3, Default::default());
            solver
                .initial_state_vjp(&start, &mut cot.clone(), &mut p_bar)
                .unwrap();
            // a state after a step is not the initial state
            solver.step().unwrap();
            let after = solver.state_clone();
            assert!(solver
                .initial_state_vjp(&after, &mut cot, &mut p_bar.clone())
                .is_err());

            let eps = 1e-6;
            let fd: Vec<f64> = (0..3)
                .map(|k| {
                    let (mut plus, mut minus) = (p, p);
                    plus[k] += eps;
                    minus[k] -= eps;
                    (objective(plus) - objective(minus)) / (2.0 * eps)
                })
                .collect();
            assert_close(&p_bar, &V::from_vec(fd, Default::default()), 1.0);
        }

        /// As [initial_state_derivative], for a DAE with an algebraic constraint that is not
        /// linear and depends on the time, so that the consistent `dz = 2 p1 x dx + p2` depends
        /// on the parameters through the second derivatives of the rhs:
        /// `x' = -p0 x + z`, `0 = p1 x² + p2 t - z`, from `x = p0`.
        #[test]
        fn initial_state_derivative_nonlinear_algebraic() {
            use crate::{OdeBuilder, OdeSolverMethod, OdeSolverState};
            let problem_at = |p: [f64; 3]| {
                let problem = OdeBuilder::<M>::new()
                    .p(p)
                    .rhs_adjoint_implicit(
                        |x: &[f64], p: &[f64], t: f64, y: &mut [f64]| {
                            y[0] = -p[0] * x[0] + x[1];
                            y[1] = p[1] * x[0] * x[0] + p[2] * t - x[1];
                        },
                        |x: &[f64], p: &[f64], _t: f64, v: &[f64], y: &mut [f64]| {
                            y[0] = -p[0] * v[0] + v[1];
                            y[1] = 2.0 * p[1] * x[0] * v[0] - v[1];
                        },
                        // -J^T v
                        |x: &[f64], p: &[f64], _t: f64, v: &[f64], y: &mut [f64]| {
                            y[0] = p[0] * v[0] - 2.0 * p[1] * x[0] * v[1];
                            y[1] = -v[0] + v[1];
                        },
                        // -f_p^T v
                        |x: &[f64], _p: &[f64], t: f64, v: &[f64], y: &mut [f64]| {
                            y[0] = x[0] * v[0];
                            y[1] = -x[0] * x[0] * v[1];
                            y[2] = -t * v[1];
                        },
                    )
                    .mass_adjoint(
                        |x: &[f64], _p: &[f64], _t: f64, beta: f64, y: &mut [f64]| {
                            y[0] = x[0] + beta * y[0];
                            y[1] *= beta;
                        },
                        |x: &[f64], _p: &[f64], _t: f64, beta: f64, y: &mut [f64]| {
                            y[0] = x[0] + beta * y[0];
                            y[1] *= beta;
                        },
                    )
                    .init_adjoint(
                        |p: &[f64], _t: f64, y: &mut [f64]| {
                            y[0] = p[0];
                            y[1] = 0.0;
                        },
                        // -y0_p^T v
                        |_p: &[f64], _t: f64, v: &[f64], y: &mut [f64]| {
                            y[0] = -v[0];
                            y[1] = 0.0;
                            y[2] = 0.0;
                        },
                        2,
                    )
                    .build()
                    .unwrap();
                with_tolerances(problem)
            };
            let p = [0.5, 2.0, 0.3];
            let (c_y, c_dy) = ([0.7, -1.3], [1.1, 0.4]);
            // the consistent initial state in closed form: the Newton solve for z stops at its
            // tolerance, so central differences of its result are not accurate enough
            let objective = |p: [f64; 3]| {
                let x = p[0];
                let z = p[1] * x * x;
                let dx = -p[0] * x + z;
                let dz = 2.0 * p[1] * x * dx + p[2];
                c_y[0] * x + c_y[1] * z + c_dy[0] * dx + c_dy[1] * dz
            };

            let problem = problem_at(p);
            let solver = problem.bdf::<LS>().unwrap();
            let start = solver.state_clone();
            // z = p1 x² = 0.5, dx = -p0 x + z = 0.25, dz = 2 p1 x dx + p2 = 0.8
            assert_close(
                start.as_ref().dy,
                &V::from_vec(vec![0.25, 0.8], Default::default()),
                1.0,
            );
            let mut cot = start.zeros_like();
            cot.as_mut()
                .y
                .copy_from(&V::from_vec(c_y.to_vec(), Default::default()));
            cot.as_mut()
                .dy
                .copy_from(&V::from_vec(c_dy.to_vec(), Default::default()));
            let mut p_bar = V::zeros(3, Default::default());
            solver
                .initial_state_vjp(&start, &mut cot, &mut p_bar)
                .unwrap();

            let eps = 1e-6;
            let fd: Vec<f64> = (0..3)
                .map(|k| {
                    let (mut plus, mut minus) = (p, p);
                    plus[k] += eps;
                    minus[k] -= eps;
                    (objective(plus) - objective(minus)) / (2.0 * eps)
                })
                .collect();
            assert_close(&p_bar, &V::from_vec(fd, Default::default()), 1.0);
        }

        /// As [initial_state_derivative], for an ODE with a mass matrix that is not singular
        /// and not symmetric, where the initial `dy = M^-1 f(y)`:
        /// `M = [2 1; 0 3]`, `f = (-p0 x0, p1 x0 - x1)`, from `x = (p0, 1)`.
        #[test]
        fn initial_state_derivative_non_unit_mass() {
            use crate::{OdeBuilder, OdeSolverMethod, OdeSolverState};
            let problem_at = |p: [f64; 2]| {
                let problem = OdeBuilder::<M>::new()
                    .p(p)
                    .rhs_adjoint_implicit(
                        |x: &[f64], p: &[f64], _t: f64, y: &mut [f64]| {
                            y[0] = -p[0] * x[0];
                            y[1] = p[1] * x[0] - x[1];
                        },
                        |_x: &[f64], p: &[f64], _t: f64, v: &[f64], y: &mut [f64]| {
                            y[0] = -p[0] * v[0];
                            y[1] = p[1] * v[0] - v[1];
                        },
                        // -J^T v
                        |_x: &[f64], p: &[f64], _t: f64, v: &[f64], y: &mut [f64]| {
                            y[0] = p[0] * v[0] - p[1] * v[1];
                            y[1] = v[1];
                        },
                        // -f_p^T v
                        |x: &[f64], _p: &[f64], _t: f64, v: &[f64], y: &mut [f64]| {
                            y[0] = x[0] * v[0];
                            y[1] = -x[0] * v[1];
                        },
                    )
                    .mass_adjoint(
                        |x: &[f64], _p: &[f64], _t: f64, beta: f64, y: &mut [f64]| {
                            y[0] = 2.0 * x[0] + x[1] + beta * y[0];
                            y[1] = 3.0 * x[1] + beta * y[1];
                        },
                        |x: &[f64], _p: &[f64], _t: f64, beta: f64, y: &mut [f64]| {
                            y[0] = 2.0 * x[0] + beta * y[0];
                            y[1] = x[0] + 3.0 * x[1] + beta * y[1];
                        },
                    )
                    .init_adjoint(
                        |p: &[f64], _t: f64, y: &mut [f64]| {
                            y[0] = p[0];
                            y[1] = 1.0;
                        },
                        // -y0_p^T v
                        |_p: &[f64], _t: f64, v: &[f64], y: &mut [f64]| {
                            y[0] = -v[0];
                            y[1] = 0.0;
                        },
                        2,
                    )
                    .build()
                    .unwrap();
                with_tolerances(problem)
            };
            let p = [0.5, 2.0];
            let (c_y, c_dy) = ([0.7, -1.3], [1.1, 0.4]);
            let objective = |p: [f64; 2]| {
                let state = problem_at(p).bdf_state::<LS>().unwrap();
                let (y, dy) = (
                    state.as_ref().y.clone_as_vec(),
                    state.as_ref().dy.clone_as_vec(),
                );
                (0..2).map(|i| c_y[i] * y[i] + c_dy[i] * dy[i]).sum::<f64>()
            };

            let problem = problem_at(p);
            let solver = problem.bdf::<LS>().unwrap();
            let start = solver.state_clone();
            // dy = M^-1 f: f = (-0.25, 1.0 - 1.0) = (-0.25, 0), so dy = (-0.125, 0)
            assert_close(
                start.as_ref().dy,
                &V::from_vec(vec![-0.125, 0.0], Default::default()),
                1.0,
            );
            let mut cot = start.zeros_like();
            cot.as_mut()
                .y
                .copy_from(&V::from_vec(c_y.to_vec(), Default::default()));
            cot.as_mut()
                .dy
                .copy_from(&V::from_vec(c_dy.to_vec(), Default::default()));
            let mut p_bar = V::zeros(2, Default::default());
            solver
                .initial_state_vjp(&start, &mut cot, &mut p_bar)
                .unwrap();

            let eps = 1e-6;
            let fd: Vec<f64> = (0..2)
                .map(|k| {
                    let (mut plus, mut minus) = (p, p);
                    plus[k] += eps;
                    minus[k] -= eps;
                    (objective(plus) - objective(minus)) / (2.0 * eps)
                })
                .collect();
            assert_close(&p_bar, &V::from_vec(fd, Default::default()), 1.0);
        }

        #[test]
        fn rejects_bad_inputs() {
            let (problem, _) = robertson_adjoint::<M>();
            let mut solver = problem.bdf::<LS>().unwrap();
            assert!(solver
                .solve_dense_vjp(&[1.0, 0.5], 1, half_squares, identity)
                .is_err());
            assert!(solver
                .solve_dense_vjp(&[1.0], 0, half_squares, identity)
                .is_err());

            let (mut problem, _) = robertson_adjoint::<M>();
            problem.integrate_out = true;
            let err = problem
                .bdf::<LS>()
                .unwrap()
                .solve_dense_vjp(&[1.0], 1, half_squares, identity)
                .unwrap_err();
            assert!(err.to_string().contains("integrating the output"), "{err}");
        }

        /// `dg_i/du` of `dgdu` at the columns of `ys`, as a `[nout, nt]` matrix with
        /// `ndirections` lanes for each lane of `ys`.
        fn dgdu_eval_of(
            ys: &M,
            t_eval: &[f64],
            ndirections: usize,
            mut dgdu: impl FnMut(usize, f64, &V, &mut V),
        ) -> M {
            let state_ctx = *ys.column(0).into_owned().context();
            let ctx = state_ctx
                .clone_with_nbatch(state_ctx.nbatch() * ndirections)
                .unwrap();
            let mut dgdu_eval = ctx.dense_mat_zeros::<V>(ys.nrows(), t_eval.len());
            for (i, &t) in t_eval.iter().enumerate() {
                let mut d = V::zeros(ys.nrows(), ctx);
                dgdu(i, t, &ys.column(i).into_owned(), &mut d);
                dgdu_eval.column_mut(i).copy_from(&d);
            }
            dgdu_eval
        }

        /// The forward and backward halves give the dense solution of `solve_dense` and the
        /// gradient of `solve_dense_vjp`, and the tape can be used again.
        macro_rules! split_tests {
            ($($name:ident: $problem:expr, $t_eval:expr, $solver:ident $(::<$ls:ty>)?,
               $factor:expr;)+) => {
                $(
                    #[test]
                    fn $name() {
                        use crate::OdeSolverMethod;
                        let problem = with_tolerances($problem);
                        let t_eval: Vec<f64> = $t_eval;
                        let (_, grad) = problem
                            .$solver$(::<$ls>)?()
                            .unwrap()
                            .solve_dense_vjp(&t_eval, 1, half_squares, identity)
                            .unwrap();
                        let (dense, _) = problem
                            .$solver$(::<$ls>)?()
                            .unwrap()
                            .solve_dense(&t_eval)
                            .unwrap();

                        let mut solver = problem.$solver$(::<$ls>)?().unwrap();
                        let (ys, tape) = solver.solve_dense_vjp_fwd(&t_eval).unwrap();
                        assert_eq!(tape.t_eval(), t_eval.as_slice());
                        assert!(tape.nsteps() > 0);
                        for i in 0..t_eval.len() {
                            ys.column(i)
                                .into_owned()
                                .assert_eq_st(&dense.column(i).into_owned(), 1e-14);
                        }
                        let dgdu_eval = dgdu_eval_of(&ys, &t_eval, 1, identity);
                        // a new solver for the backward pass, as a host that keeps only the tape
                        let mut bkwd_solver = problem.$solver$(::<$ls>)?().unwrap();
                        // its transposed solves have another preconditioner, so they agree to
                        // the derivative solve tolerance
                        let split = bkwd_solver.solve_dense_vjp_bkwd(&tape, &dgdu_eval).unwrap();
                        assert_close(&split, &grad, $factor);
                        let again = bkwd_solver.solve_dense_vjp_bkwd(&tape, &dgdu_eval).unwrap();
                        assert_close(&again, &grad, $factor);
                        // the solver of the forward pass gives the same gradient, to rounding
                        let same = solver.solve_dense_vjp_bkwd(&tape, &dgdu_eval).unwrap();
                        same.assert_eq_st(&grad, 0.0);
                    }
                )+
            };
        }

        split_tests! {
            split_robertson_bdf: robertson_adjoint::<M>().0, robertson_t_eval(), bdf::<LS>, 15.0;
            split_ad_test_dae_esdirk34: ad_test_problem::<M>(P, true, RTOL),
                vec![1.0, 2.0, 5.0], esdirk34::<LS>, 1.0;
            split_ad_test_ode_tr_bdf2: ad_test_problem::<M>(P, false, RTOL),
                vec![0.0, 1.0, 5.0], tr_bdf2::<LS>, 1.0;
            split_exponential_decay_tsit45: exponential_decay_problem_adjoint::<M>(false, false).0,
                (1..10).map(f64::from).collect(), tsit45, 1.0;
        }

        /// Two losses in the lanes of `dgdu_eval` give the gradients of `solve_dense_vjp` with
        /// two directions.
        #[test]
        fn split_two_directions() {
            let problem = with_tolerances(robertson_adjoint::<M>().0);
            let t_eval = robertson_t_eval();
            let dgdu = |_: usize, _: f64, u: &V, d: &mut V| {
                d.for_each_batch_host([u], |d, [u], lane| {
                    if lane % 2 == 0 {
                        d.copy_from_slice(u)
                    } else {
                        d[0] = 1.0
                    }
                })
            };
            let (_, grad) = problem
                .bdf::<LS>()
                .unwrap()
                .solve_dense_vjp(&t_eval, 2, |_, _, _, _| {}, dgdu)
                .unwrap();
            let mut solver = problem.bdf::<LS>().unwrap();
            let (ys, tape) = solver.solve_dense_vjp_fwd(&t_eval).unwrap();
            let dgdu_eval = dgdu_eval_of(&ys, &t_eval, 2, dgdu);
            let split = solver.solve_dense_vjp_bkwd(&tape, &dgdu_eval).unwrap();
            assert_eq!(split.context().nbatch(), 2);
            split.assert_eq_st(&grad, 0.0);
        }

        #[test]
        fn split_rejects_bad_dgdu_eval() {
            let problem = with_tolerances(robertson_adjoint::<M>().0);
            let t_eval = vec![1.0, 10.0];
            let mut solver = problem.bdf::<LS>().unwrap();
            let (ys, tape) = solver.solve_dense_vjp_fwd(&t_eval).unwrap();
            let ctx = *ys.column(0).into_owned().context();
            for (rows, cols) in [(ys.nrows() + 1, 2), (ys.nrows(), 1)] {
                let bad = ctx.dense_mat_zeros::<V>(rows, cols);
                let err = solver.solve_dense_vjp_bkwd(&tape, &bad).unwrap_err();
                assert!(err.to_string().contains("dgdu_eval should have"), "{err}");
            }
        }
    }

    /// Resets and stops. The reference is the forward sensitivities, which take the same steps and
    /// have the same jumps.
    mod events {
        use super::super::{reset_vjp_minus, reset_vjp_plus, stop_vjp};
        use crate::ode_equations::test_models::hessian_models::{
            model_problem, model_problem_batched, HessModel, LogisticDaeReset, LogisticDaeRoot,
            LogisticReset, LogisticResetMass, LogisticRoot, ModelEqn,
        };
        use crate::ode_solver::adjoint::mass_event_tests::{data_loss, dgdu, fd};
        use crate::ode_solver::step_ad2::tests::{
            assert_close, check_err, cotangent, EVENT_P as P, RESET_T_EVAL, STOP_T_EVAL,
        };
        use crate::{
            Context, DenseMatrix, DenseVjpTape, Matrix, MatrixCommon, NalgebraLU, NalgebraMat,
            NalgebraVec, OdeEquations, OdeSolverProblem, OdeSolverState, OdeSolverStopReason,
            SensitivitiesOdeSolverMethod, Solution, StepVjp, StepVjp2, Vector, VectorView, VjpPass,
        };
        use std::cmp::Ordering;

        type M = NalgebraMat<f64>;
        type V = NalgebraVec<f64>;
        type LS = NalgebraLU<f64>;

        fn problem<D: HessModel>(p: &[f64]) -> OdeSolverProblem<ModelEqn<D, M>> {
            model_problem::<D, M>(p, 1e-8, 1e-10)
        }

        /// The derivative of the loss with respect to output `row` at column `col`.
        fn weight(col: usize, row: usize) -> f64 {
            0.4 + 0.3 * col as f64 - 0.7 * row as f64
        }

        fn weights(nout: usize, ncols: usize, w: impl Fn(usize, usize) -> f64) -> M {
            let w = &w;
            let data = (0..ncols)
                .flat_map(|c| (0..nout).map(move |r| w(c, r)))
                .collect();
            M::from_vec(nout, ncols, data, Default::default())
        }

        /// The dense solution, the end state and the gradient of [crate::StepVjp] against those of
        /// `solve_dense` and `solve_dense_sensitivities`, from three new solvers of the same type.
        fn check<'a, D, S, SS>(
            (mut solver, mut dense, mut sens_solver): (S, S, SS),
            t_eval: &[f64],
            w: impl Fn(usize, usize) -> f64,
            what: &str,
        ) -> DenseVjpTape<V, S::State>
        where
            D: HessModel,
            S: StepVjp<'a, ModelEqn<D, M>>,
            SS: SensitivitiesOdeSolverMethod<'a, ModelEqn<D, M>>,
        {
            let (ys, tape) = solver.solve_dense_vjp_fwd(t_eval).unwrap();
            let (dense_ys, reason) = dense.solve_dense(t_eval).unwrap();
            assert_eq!(tape.t_eval().len(), ys.ncols(), "{what}");
            assert_eq!(ys.ncols(), dense_ys.ncols(), "{what}");
            for c in 0..ys.ncols() {
                for r in 0..ys.nrows() {
                    // solve_dense interpolates also to the start
                    let (a, b): (f64, f64) = (ys.get_index(r, c), dense_ys.get_index(r, c));
                    assert!((a - b).abs() <= 1e-14 * b.abs(), "{what}: {a} != {b}");
                }
            }
            assert_eq!(solver.state().t, dense.state().t, "{what}");
            for (a, b) in [
                (solver.state().y, dense.state().y),
                (solver.state().dy, dense.state().dy),
            ] {
                assert_eq!(a.clone_as_vec(), b.clone_as_vec(), "{what}");
            }
            if let Some(stop) = tape.stop() {
                assert!(
                    matches!(reason, OdeSolverStopReason::RootFound(t, i) if (t, i) == stop),
                    "{what}"
                );
                assert_eq!(*tape.t_eval().last().unwrap(), stop.0, "{what}");
            }

            let dgdu = weights(ys.nrows(), ys.ncols(), &w);
            let grad = solver.solve_dense_vjp_bkwd(&tape, &dgdu).unwrap();
            let (sens_ys, sens, _) = sens_solver.solve_dense_sensitivities(t_eval).unwrap();
            assert_eq!(sens_ys.ncols(), ys.ncols(), "{what}");
            let expected: Vec<f64> = sens
                .iter()
                .map(|s| {
                    (0..s.ncols())
                        .flat_map(|c| (0..s.nrows()).map(move |r| (r, c)))
                        .map(|(r, c)| w(c, r) * s.get_index(r, c))
                        .sum()
                })
                .collect();
            // a sensitivity solve that fails reduces the step, and then the two do not differentiate
            // the same steps
            let same_steps = sens_solver.get_statistics().number_of_steps == tape.nsteps();
            let rtol = if same_steps { 1e-7 } else { 5e-5 };
            assert_close(&grad.clone_as_vec(), &expected, rtol, what);
            tape
        }

        /// [check] with new solvers of `$problem`.
        macro_rules! check {
            ($d:ty, $problem:expr, $solver:ident $(::<$ls:ty>)?, $sens:ident, $t_eval:expr, $w:expr) => {{
                let problem = &$problem;
                check::<$d, _, _>(
                    (
                        problem.$solver$(::<$ls>)?().unwrap(),
                        problem.$solver$(::<$ls>)?().unwrap(),
                        problem.$sens$(::<$ls>)?().unwrap(),
                    ),
                    $t_eval,
                    $w,
                    concat!(stringify!($d), " ", stringify!($solver)),
                )
            }};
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
            let w =
                reset_vjp_minus::<LS, _, _>(problem, root_idx, &minus, after, &mut p_bar).unwrap();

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

        #[test]
        fn resets_match_sensitivities() {
            macro_rules! resets {
                ($($d:ty, $solver:ident $(::<$ls:ty>)?, $sens:ident;)+) => {$(
                    let tape = check!(
                        $d, problem::<$d>(&P), $solver$(::<$ls>)?, $sens, &RESET_T_EVAL, weight
                    );
                    assert!(tape.events.len() >= 2, "{} resets", tape.events.len());
                    assert!(tape.stop().is_none());
                )+};
            }
            resets! {
                LogisticReset, bdf::<LS>, bdf_sens;
                LogisticReset, tr_bdf2::<LS>, tr_bdf2_sens;
                LogisticReset, esdirk34::<LS>, esdirk34_sens;
                LogisticReset, tsit45, tsit45_sens;
                LogisticResetMass, bdf::<LS>, bdf_sens;
                LogisticResetMass, esdirk34::<LS>, esdirk34_sens;
                LogisticDaeReset, bdf::<LS>, bdf_sens;
                LogisticDaeReset, tr_bdf2::<LS>, tr_bdf2_sens;
                LogisticDaeReset, esdirk34::<LS>, esdirk34_sens;
            }
        }

        #[test]
        fn stops_match_sensitivities() {
            macro_rules! stops {
                ($($d:ty, $solver:ident $(::<$ls:ty>)?, $sens:ident;)+) => {$(
                    // the stop is at t = 0.7: also with the stop column as the first or the second
                    for (t_eval, ncols) in [
                        (&STOP_T_EVAL[..], 3),
                        (&[0.2, 1.0, 1.5, 2.0], 2),
                        (&[1.0, 2.0], 1),
                        (&[0.0, 2.0], 2),
                    ] {
                        let tape = check!(
                            $d, problem::<$d>(&P), $solver$(::<$ls>)?, $sens, t_eval, weight
                        );
                        assert!(tape.stop().is_some());
                        assert_eq!(tape.t_eval().len(), ncols);
                    }
                    // no loss at the stop column
                    let w = |c, r| if c == 2 { 0.0 } else { weight(c, r) };
                    check!($d, problem::<$d>(&P), $solver$(::<$ls>)?, $sens, &STOP_T_EVAL, w);
                )+};
            }
            stops! {
                LogisticRoot, bdf::<LS>, bdf_sens;
                LogisticRoot, esdirk34::<LS>, esdirk34_sens;
                LogisticRoot, tsit45, tsit45_sens;
                LogisticDaeRoot, bdf::<LS>, bdf_sens;
                LogisticDaeRoot, tr_bdf2::<LS>, tr_bdf2_sens;
                LogisticDaeRoot, esdirk34::<LS>, esdirk34_sens;
            }
        }

        /// The staged solve and the pull back with a new solver for each segment give the solution
        /// and the gradient of one solver for all the segments.
        #[test]
        fn staged_matches_one_solver() {
            use crate::OdeSolverMethod;
            macro_rules! staged {
                ($($d:ty, $solver:ident $(::<$ls:ty>)?, $from_state:ident, $t_eval:expr;)+) => {$(
                  for new_solver in [true, false] {
                    let what = concat!(stringify!($d), " ", stringify!($solver));
                    let problem = problem::<$d>(&P);
                    let mut full = problem.$solver$(::<$ls>)?().unwrap();
                    let (ys, full_tape) = full.solve_dense_vjp_fwd(&$t_eval).unwrap();

                    let mut soln = Solution::new_dense($t_eval.to_vec()).unwrap();
                    let mut solver = problem.$solver$(::<$ls>)?().unwrap();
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
                            solver = problem.$from_state$(::<$ls>)?(solver.into_state()).unwrap();
                        }
                    }
                    assert_eq!(soln.ts, full_tape.t_eval(), "{what}");
                    assert_eq!(tape.t_eval(), full_tape.t_eval(), "{what}");
                    assert_eq!(tape.stop(), full_tape.stop(), "{what}");
                    assert_eq!(tape.events.len(), full_tape.events.len(), "{what}");
                    assert_eq!(soln.ys.ncols(), ys.ncols(), "{what}");
                    for c in 0..ys.ncols() {
                        let (a, b) = (soln.ys.column(c), ys.column(c));
                        assert_close(
                            &a.into_owned().clone_as_vec(),
                            &b.into_owned().clone_as_vec(),
                            1e-6,
                            what,
                        );
                    }

                    let dgdu = weights(ys.nrows(), ys.ncols(), weight);
                    let expected = full.solve_dense_vjp_bkwd(&full_tape, &dgdu).unwrap();
                    for (tape, rtol) in [(&full_tape, 1e-7), (&tape, 1e-5)] {
                        let mut pass = VjpPass::new(&problem, tape, &dgdu).unwrap();
                        while let Some(segment) = pass.next_segment() {
                            assert_eq!(tape.reset_root_idx(segment).is_some(), segment > 0);
                            let end = tape.segment_end(segment).clone();
                            let mut solver = problem.$from_state$(::<$ls>)?(end).unwrap();
                            solver.solve_dense_vjp_bkwd_segment(&mut pass).unwrap();
                        }
                        let grad = pass.into_gradient().unwrap();
                        assert_close(&grad.clone_as_vec(), &expected.clone_as_vec(), rtol, what);
                    }
                  }
                )+};
            }
            staged! {
                LogisticReset, bdf::<LS>, bdf_solver, RESET_T_EVAL;
                LogisticReset, tsit45, tsit45_solver, RESET_T_EVAL;
                LogisticResetMass, bdf::<LS>, bdf_solver, RESET_T_EVAL;
                LogisticDaeReset, bdf::<LS>, bdf_solver, RESET_T_EVAL;
                LogisticDaeReset, esdirk34::<LS>, esdirk34_solver, RESET_T_EVAL;
                LogisticRoot, tsit45, tsit45_solver, STOP_T_EVAL;
                LogisticDaeRoot, bdf::<LS>, bdf_solver, STOP_T_EVAL;
                LogisticDaeRoot, tr_bdf2::<LS>, tr_bdf2_solver, STOP_T_EVAL;
            }
        }

        #[test]
        fn staged_misuse_is_an_error() {
            use crate::OdeSolverMethod;
            let reset = problem::<LogisticReset>(&P);
            let mut solver = reset.tsit45().unwrap();
            let (ys, tape) = solver.solve_dense_vjp_fwd(&RESET_T_EVAL).unwrap();
            let dgdu = weights(ys.nrows(), ys.ncols(), weight);
            let mut pass = VjpPass::new(&reset, &tape, &dgdu).unwrap();
            solver.solve_dense_vjp_bkwd_segment(&mut pass).unwrap();
            check_err(pass.into_gradient(), "not pulled back");
            let mut pass = VjpPass::new(&reset, &tape, &dgdu).unwrap();
            while pass.next_segment().is_some() {
                solver.solve_dense_vjp_bkwd_segment(&mut pass).unwrap();
            }
            check_err(solver.solve_dense_vjp_bkwd_segment(&mut pass), "no segment");

            // no stage after a reset, and a stage from another state
            let mut soln = Solution::new_dense(RESET_T_EVAL.to_vec()).unwrap();
            let solver = reset.tsit45().unwrap();
            let mut tape = DenseVjpTape::new(&solver);
            solver.solve_soln_vjp(&mut soln, &mut tape).unwrap();
            let dgdu = weights(1, tape.t_eval().len(), weight);
            check_err(VjpPass::new(&reset, &tape, &dgdu), "did not continue");
            let mut other = Solution::new_dense(RESET_T_EVAL.to_vec()).unwrap();
            let solver = reset.tsit45().unwrap();
            check_err(
                solver.solve_soln_vjp(&mut other, &mut tape),
                "end of the tape",
            );

            // a reset applied by the caller
            let mut soln = Solution::new_dense(RESET_T_EVAL.to_vec()).unwrap();
            let solver = reset.tsit45().unwrap();
            let mut tape = DenseVjpTape::new(&solver);
            let mut solver = solver.solve_soln_vjp(&mut soln, &mut tape).unwrap();
            solver.apply_reset().unwrap();
            check_err(
                solver.solve_soln_vjp(&mut soln, &mut tape),
                "do not apply it",
            );

            // a stage after a stop
            let stop = problem::<LogisticRoot>(&P);
            let mut soln = Solution::new_dense(STOP_T_EVAL.to_vec()).unwrap();
            let solver = stop.tsit45().unwrap();
            let mut tape = DenseVjpTape::new(&solver);
            let solver = solver.solve_soln_vjp(&mut soln, &mut tape).unwrap();
            check_err(
                solver.solve_soln_vjp(&mut soln, &mut tape),
                "cannot continue",
            );

            let mut soln = Solution::new(1.0);
            let solver = stop.tsit45().unwrap();
            check_err(solver.solve_soln_vjp(&mut soln, &mut tape), "new_dense");
        }

        /// After a root, a caller that does not change the state can continue to the stop time.
        #[test]
        fn stop_time_after_root() {
            use crate::OdeSolverMethod;
            macro_rules! stop_time {
                ($($solver:ident $(::<$ls:ty>)?;)+) => {$(
                    // the root is at t = 0.7
                    let stop = problem::<LogisticRoot>(&P);
                    for tstop in [0.71, 0.75, 0.8, 0.9, 1.0, 1.2, 1.5] {
                        let what = format!("{} to {tstop}", stringify!($solver));
                        let mut solver = stop.$solver$(::<$ls>)?().unwrap();
                        solver.set_stop_time(tstop).unwrap();
                        let mut nroots = 0;
                        loop {
                            match solver.step().unwrap_or_else(|e| panic!("{what}: {e}")) {
                                OdeSolverStopReason::RootFound(..) => nroots += 1,
                                OdeSolverStopReason::TstopReached => break,
                                OdeSolverStopReason::InternalTimestep => {}
                            }
                        }
                        assert_eq!((nroots, solver.state().t), (1, tstop), "{what}");
                    }
                )+};
            }
            stop_time! {
                bdf::<LS>;
                esdirk34::<LS>;
                tsit45;
            }
        }

        /// Times at a root, between a root and the end of its step, and a root at the last time.
        #[test]
        fn times_near_roots() {
            macro_rules! near_roots {
                ($($reset:ty, $stop:ty, $solver:ident $(::<$ls:ty>)?, $sens:ident;)+) => {$(
                    // the interior times do not change the steps, so the root is at the same time
                    let reset = problem::<$reset>(&P);
                    let tape = check!(
                        $reset, reset, $solver$(::<$ls>)?, $sens, &RESET_T_EVAL, weight
                    );
                    let event = &tape.events[0];
                    let tau = event.minus.as_ref().t;
                    let step_end = tape.checkpoints[event.nsteps - 1].as_ref().t;
                    assert!(step_end > tau);
                    let between = 0.5 * (tau + step_end);
                    let t_eval = [0.3, tau, between, 2.1];
                    let near = check!($reset, reset, $solver$(::<$ls>)?, $sens, &t_eval, weight);
                    assert_eq!(near.events[0].minus.as_ref().t, tau);
                    // the time at the reset is before it, and the next one is after it
                    assert_eq!(near.records[1].nsteps, event.nsteps);
                    assert!(near.records[2].nsteps > event.nsteps);

                    let stop = problem::<$stop>(&P);
                    for (t_eval, ncols) in
                        [([0.2, tau, between, 2.1], 2), ([0.2, between, step_end, 2.1], 2)]
                    {
                        let tape = check!($stop, stop, $solver$(::<$ls>)?, $sens, &t_eval, weight);
                        assert_eq!(tape.t_eval().len(), ncols);
                    }

                    for last in [tau * (1.0 - 1e-9), tau, tau * (1.0 + 1e-9)] {
                        let t_eval = [0.3, last];
                        check!($reset, reset, $solver$(::<$ls>)?, $sens, &t_eval, weight);
                        check!($stop, stop, $solver$(::<$ls>)?, $sens, &t_eval, weight);
                    }
                )+};
            }
            near_roots! {
                LogisticReset, LogisticRoot, bdf::<LS>, bdf_sens;
                LogisticReset, LogisticRoot, tsit45, tsit45_sens;
                LogisticDaeReset, LogisticDaeRoot, tr_bdf2::<LS>, tr_bdf2_sens;
            }
        }

        /// Last times that are at the first root within the roundoff. The last time changes the steps
        /// and so the root: bisect with `end`, whether a solve ends before, at or after the root, and
        /// then try the times a few ulps around the result.
        fn last_times_at_root(end: impl Fn(f64) -> Ordering) -> Vec<f64> {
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
                .filter(|last| end(*last) == Ordering::Equal)
                .collect()
        }

        /// A reset before the last time by no more than the roundoff is at the last time, whose
        /// column is the state before the reset.
        #[test]
        fn reset_within_roundoff_of_last_time() {
            use crate::{AdjointOdeSolverMethod, OdeSolverMethod};
            macro_rules! within_roundoff {
                ($($d:ty, $solver:ident $(::<$ls:ty>)?, $sens:ident, $adjoint:ident $(::<$als:ty, $any:tt>)?;)+) => {$({
                    let what = concat!(stringify!($d), " ", stringify!($solver));
                    let problem = problem::<$d>(&P);
                    // where the last step ends, relative to the root
                    let end = |last: f64| {
                        let mut solver = problem.$solver$(::<$ls>)?().unwrap();
                        solver.set_stop_time(last).unwrap();
                        loop {
                            match solver.step().unwrap() {
                                OdeSolverStopReason::RootFound(t, _) if t == last => {
                                    break Ordering::Equal
                                }
                                OdeSolverStopReason::RootFound(..) => break Ordering::Greater,
                                OdeSolverStopReason::TstopReached => break Ordering::Less,
                                OdeSolverStopReason::InternalTimestep => {}
                            }
                        }
                    };
                    let mut tested = 0;
                    for last in last_times_at_root(end) {
                            tested += 1;
                            let t_eval = [0.3, last];
                            let tape = check!($d, problem, $solver$(::<$ls>)?, $sens, &t_eval, weight);
                            assert!(tape.events.is_empty(), "{what}");
                            assert_eq!(tape.t_eval(), t_eval, "{what}");

                            // the column is before the reset, as for a time a little earlier
                            let dense = |last: f64| {
                                let mut solver = problem.$solver$(::<$ls>)?().unwrap();
                                let (ys, reason) = solver.solve_dense(&[0.3, last]).unwrap();
                                assert_eq!(reason, OdeSolverStopReason::TstopReached, "{what}");
                                assert_eq!(solver.state().t, last, "{what}");
                                ys.column(1).into_owned().clone_as_vec()
                            };
                            let before = dense(last - 1e-5);
                            assert_close(&dense(last), &before, 1e-4, what);

                            // the continuous adjoint, whose last segment has no length
                            let mut solver = problem.$solver$(::<$ls>)?().unwrap();
                            let (path, ys, _) =
                                solver.solve_dense_with_checkpointing(&t_eval, None).unwrap();
                            let dgdu = weights(ys.nrows(), ys.ncols(), weight);
                            let adjoint =
                                problem.$adjoint$(::<$als, $any>)?(path, Some(solver), Some(1)).unwrap();
                            let (state, _) =
                                adjoint.solve_adjoint_backwards_pass(&t_eval, &[&dgdu]).unwrap();
                            let mut solver = problem.$solver$(::<$ls>)?().unwrap();
                            let grad = solver.solve_dense_vjp_bkwd(&tape, &dgdu).unwrap();
                            let adjoint_grad = state.as_ref().sg.clone_as_vec();
                            assert_close(&adjoint_grad, &grad.clone_as_vec(), 1e-4, what);

                            let mut solver = problem.$solver$(::<$ls>)?().unwrap();
                            let (_, _, reason) = solver.solve(last).unwrap();
                            assert_eq!(reason, OdeSolverStopReason::TstopReached, "{what}");

                            // a loop over the steps, with or without the stop time set again
                            for set_again in [true, false] {
                                let mut solver = problem.$solver$(::<$ls>)?().unwrap();
                                solver.set_stop_time(last).unwrap();
                                let mut nresets = 0;
                                loop {
                                    match solver.step().unwrap() {
                                        OdeSolverStopReason::RootFound(t, _) => {
                                            solver.state_mut_back(t).unwrap();
                                            solver.apply_reset().unwrap();
                                            nresets += 1;
                                            if set_again && t < last {
                                                solver.set_stop_time(last).unwrap();
                                            }
                                        }
                                        OdeSolverStopReason::TstopReached => break,
                                        OdeSolverStopReason::InternalTimestep => {}
                                    }
                                }
                                assert_eq!((nresets, solver.state().t), (1, last), "{what}");
                            }
                    }
                    assert!(tested > 0, "{what}");
                })+};
            }
            within_roundoff! {
                LogisticReset, bdf::<LS>, bdf_sens, bdf_solver_adjoint::<LS, _>;
                LogisticReset, esdirk34::<LS>, esdirk34_sens, esdirk34_solver_adjoint::<LS, _>;
                LogisticReset, tsit45, tsit45_sens, tsit45_solver_adjoint;
                LogisticDaeReset, bdf::<LS>, bdf_sens, bdf_solver_adjoint::<LS, _>;
            }
        }

        /// As [reset_within_roundoff_of_last_time], for a problem with no reset: the solve stops at the
        /// root, and the gradient is that for a later last time.
        #[test]
        fn stop_within_roundoff_of_last_time() {
            use crate::OdeSolverMethod;
            macro_rules! within_roundoff {
                ($($d:ty, $solver:ident $(::<$ls:ty>)?, $sens:ident;)+) => {$({
                    let what = concat!(stringify!($d), " ", stringify!($solver));
                    let problem = problem::<$d>(&P);
                    let solve = |last: f64| {
                        let mut solver = problem.$solver$(::<$ls>)?().unwrap();
                        solver.solve_dense(&[0.3, last]).unwrap()
                    };
                    let lasts = last_times_at_root(|last| match solve(last).1 {
                        OdeSolverStopReason::RootFound(t, _) if t == last => Ordering::Equal,
                        OdeSolverStopReason::RootFound(..) => Ordering::Greater,
                        _ => Ordering::Less,
                    });
                    assert!(!lasts.is_empty(), "{what}");
                    let gradient = |last: f64| {
                        let t_eval = [0.3, last];
                        let tape = check!($d, problem, $solver$(::<$ls>)?, $sens, &t_eval, weight);
                        assert_eq!(tape.t_eval().len(), 2, "{what}");
                        let dgdu = weights(solve(last).0.nrows(), 2, weight);
                        let mut solver = problem.$solver$(::<$ls>)?().unwrap();
                        let grad = solver.solve_dense_vjp_bkwd(&tape, &dgdu).unwrap();
                        (tape.stop().unwrap().0, grad.clone_as_vec())
                    };
                    let (_, expected) = gradient(2.1);
                    for last in lasts {
                        let (t_stop, grad) = gradient(last);
                        assert_eq!(t_stop, last, "{what}");
                        assert_close(&grad, &expected, 1e-4, what);
                    }
                })+};
            }
            within_roundoff! {
                LogisticRoot, bdf::<LS>, bdf_sens;
                LogisticRoot, esdirk34::<LS>, esdirk34_sens;
                LogisticRoot, tsit45, tsit45_sens;
                LogisticDaeRoot, bdf::<LS>, bdf_sens;
                LogisticDaeRoot, esdirk34::<LS>, esdirk34_sens;
            }
        }

        /// As [reset_within_roundoff_of_last_time], for the continuous adjoint of a staged solve, and
        /// for the replay of its steps, the last of which can end before the last time by the roundoff.
        #[test]
        fn staged_reset_within_roundoff_of_last_time() {
            use crate::{AdjointOdeSolverMethod, Checkpointing, OdeSolverMethod};
            macro_rules! within_roundoff {
                ($($d:ty, $solver:ident, $adjoint:ident;)+) => {$({
                    let what = concat!(stringify!($d), " ", stringify!($solver));
                    let problem = problem::<$d>(&P);
                    // the solution, its checkpoints, and whether it ended at the root
                    let solve = |last: f64| {
                        let mut soln = Solution::new_dense(vec![0.3, last]).unwrap();
                        let mut path = Vec::new();
                        let solver = problem.$solver::<LS>().unwrap();
                        solver
                            .solve_soln_with_checkpointing(&mut soln, &mut path, None)
                            .unwrap();
                        let root =
                            matches!(soln.stop_reason, Some(OdeSolverStopReason::RootFound(..)));
                        (soln, path.remove(0), root)
                    };
                    let end = |last: f64| match solve(last) {
                        (soln, _, true) if soln.is_complete() => Ordering::Equal,
                        (_, _, true) => Ordering::Greater,
                        _ => Ordering::Less,
                    };
                    let mut tested = 0;
                    for last in last_times_at_root(end) {
                        let (soln, path, _) = solve(last);
                        tested += 1;
                        let checkpoints = vec![
                            path.first_checkpoint().clone(),
                            path.last_checkpoint().clone(),
                        ];
                        let mut solver = problem.$solver::<LS>().unwrap();
                        let replay = Checkpointing::new(Some(&mut solver), 0, checkpoints, None);
                        assert!((replay.last_t() - last).abs() < 1e-14, "{what}");

                        // the last time is fixed: the gradient is that a little before the reset
                        let dgdu = weights(soln.ys.nrows(), 2, weight);
                        let mut solver = problem.$solver::<LS>().unwrap();
                        let (_, tape) = solver.solve_dense_vjp_fwd(&[0.3, last - 1e-5]).unwrap();
                        let expected = solver.solve_dense_vjp_bkwd(&tape, &dgdu).unwrap();
                        let adjoint = problem
                            .$adjoint::<LS, _>(vec![path], Some(solver), Some(1))
                            .unwrap();
                        let (state, _) =
                            adjoint.solve_adjoint_backwards_pass(&soln.ts, &[&dgdu]).unwrap();
                        let grad = state.as_ref().sg.clone_as_vec();
                        assert_close(&grad, &expected.clone_as_vec(), 1e-4, what);
                    }
                    assert!(tested > 0, "{what}");
                })+};
            }
            within_roundoff! {
                LogisticReset, bdf, bdf_solver_adjoint;
                LogisticReset, esdirk34, esdirk34_solver_adjoint;
                LogisticDaeReset, bdf, bdf_solver_adjoint;
            }
        }

        fn finite_differences<D: HessModel>(t_eval: &[f64]) {
            let expected = fd(|p| vec![data_loss::<D>(p, t_eval)]);
            let problem = model_problem::<D, M>(&P, 1e-11, 1e-11);
            let mut solver = problem.esdirk34::<LS>().unwrap();
            let (ys, tape) = solver.solve_dense_vjp_fwd(t_eval).unwrap();
            assert!(!tape.events.is_empty());
            let dgdu = dgdu(ys.nrows(), ys.ncols());
            let grad = solver.solve_dense_vjp_bkwd(&tape, &dgdu).unwrap();
            assert_close(
                &grad.clone_as_vec(),
                &expected[0],
                1e-5,
                "finite differences",
            );
        }

        #[test]
        fn resets_match_finite_differences() {
            finite_differences::<LogisticDaeReset>(&RESET_T_EVAL);
        }

        #[test]
        fn stops_match_finite_differences() {
            finite_differences::<LogisticDaeRoot>(&STOP_T_EVAL);
        }

        /// Two batches and two losses, each different, against a solve for each. The closures are
        /// called for the columns of the solution, with the stop time for the stop column.
        #[test]
        fn lanes() {
            fn check_lanes<D: HessModel>(t_eval: &[f64], ncols: usize) {
                let solve = |nbatch: usize, ndirections: usize, first_lane: usize| {
                    let problem = model_problem_batched::<D, M>(&P, 1e-8, 1e-10, nbatch);
                    let mut times = Vec::new();
                    let (loss, grad) = problem
                        .bdf::<LS>()
                        .unwrap()
                        .solve_dense_vjp(
                            t_eval,
                            ndirections,
                            |_, t, u, g| {
                                times.push(t);
                                g.for_each_batch_host([u], |g, [u], _| g[0] += u[0]);
                            },
                            |i, _, _, d| {
                                d.for_each_batch_host([], |d, [], lane| {
                                    let lane = (first_lane + lane) as f64;
                                    for (r, d) in d.iter_mut().enumerate() {
                                        *d = weight(i, r) + (lane * (1.0 + i as f64)).sin();
                                    }
                                })
                            },
                        )
                        .unwrap();
                    assert_eq!(times.len(), ncols);
                    assert!(times.last().unwrap() <= t_eval.last().unwrap());
                    assert_eq!(loss.context().nbatch(), nbatch * ndirections);
                    grad
                };
                let grad = solve(2, 2, 0);
                for lane in 0..4 {
                    let single = solve(1, 1, lane);
                    let actual = grad.get_batch(lane).into_owned();
                    assert_close(&actual.clone_as_vec(), &single.clone_as_vec(), 1e-7, "lane");
                }
            }
            check_lanes::<LogisticReset>(&RESET_T_EVAL, 4);
            check_lanes::<LogisticDaeReset>(&RESET_T_EVAL, 4);
            check_lanes::<LogisticRoot>(&[0.2, 1.0, 2.0], 2);
            check_lanes::<LogisticDaeRoot>(&[0.2, 1.0, 2.0], 2);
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
            let after =
                reset_vjp_plus::<LS, _, _>(&reset, &minus, plus, &mut cot, &mut p_bar).unwrap();
            let stop = problem::<LogisticRoot>(&P);
            for result in [
                reset_vjp_minus::<LS, _, _>(&reset, 0, &minus, after, &mut p_bar).map(|_| ()),
                stop_vjp::<LS, _, _>(&stop, 0, &minus, &one, &mut one.clone(), &mut p_bar),
            ] {
                let err = result.err().unwrap().to_string();
                assert!(err.contains("along flow is zero"), "{err}");
            }
        }

        /// A reset of a first-order tape does not change the sensitivities, also if the solver has
        /// them.
        #[test]
        fn second_order_rejects_first_order_tape() {
            let problem = problem::<LogisticDaeReset>(&P);
            let mut solver = problem.bdf_sens::<LS>().unwrap();
            let (ys, tape) = solver.solve_dense_vjp_fwd(&RESET_T_EVAL).unwrap();
            let dgdu = weights(ys.nrows(), ys.ncols(), weight);
            let ctx = dgdu.context().clone_with_nbatch(P.len()).unwrap();
            let d2gdu = ctx.dense_mat_zeros::<V>(ys.nrows(), ys.ncols());
            let err = solver
                .solve_dense_vjp2_bkwd(&tape, &dgdu, &d2gdu)
                .err()
                .unwrap();
            assert!(err.to_string().contains("solve_dense_vjp2_fwd"), "{err}");
        }
    }
}
