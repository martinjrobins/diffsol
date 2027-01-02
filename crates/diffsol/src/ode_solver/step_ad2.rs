//! Second-order reverse-mode derivatives of single accepted solver steps.
//!
//! These differentiate the steps of a solver with forward sensitivities, in reverse, as
//! [crate::ode_solver::step_ad] does the steps of the state alone: "discretise-then-optimise",
//! with the step sizes and orders fixed. For `I` losses and the `K` directions `v_k` of the
//! forward sensitivities `s_k = dy/dp v_k` (see [crate::OdeBuilder::sens_seed]), one reverse pass
//! gives the gradient of each loss and all its Hessian-vector products `H_i v_k`.
//!
//! The pass carries two cotangent states, for a state of `B` lanes:
//! - `lambda`, the cotangent of the sensitivities, with one lane for each loss: lane `b * I + i`.
//!   The sensitivities are linearised steps, so this is also the first-order cotangent of
//!   [StepVjp::step_vjp], and its parameter cotangent `p_bar` is the gradient;
//! - `mu`, the cotangent of the state, with one lane for each (loss, direction): lane
//!   `b * I * K + i * K + k`. Its parameter cotangent `p_bar2` is the Hessian-vector product.
//!
//! These are the lanes of [crate::Adjoint2Equations]. Allocate the states with
//! [crate::OdeSolverState::zeros_like_with_directions], for `I` and `I * K` directions.
//!
//! A solve with resets, or that stops at a root, is differentiated as in [crate::ode_solver::step_ad]:
//! the change of the root time with the parameters uses the formula of the continuous problem. The
//! Hessian-vector products are then those of the jumps of the second-order forward sensitivities
//! ([crate::Sensitivities2OdeSolverMethod]).
//!
//! If the equations change at a reset, each segment of the solve between two resets needs its own
//! solver. Solve forwards with [StepVjp2::solve_soln_vjp2], which returns at each root and applies the
//! reset to the state and to its sensitivities at the start of the next stage:
//! ```ignore
//! let mut solver = problem.bdf_sens::<LS>()?;
//! let mut tape = DenseVjpTape::new(&solver);
//! while !soln.is_complete() {
//!     solver = solver.solve_soln_vjp2(&mut soln, &mut tape)?;
//!     let Some((_, root_idx)) = tape.stop() else { break };
//!     let state = solver.into_state();
//!     problem.eqn_mut().set_model_index(root_idx);
//!     solver = problem.bdf_solver_sens::<LS>(state)?;
//! }
//! drop(solver); // it borrows the problem
//! ```
//! Then solve backwards with a [VjpPass2]:
//! ```ignore
//! let mut pass = VjpPass2::new(&problem, &tape, &dgdu_eval, &d2gdu_eval)?;
//! while let Some(segment) = pass.next_segment() {
//!     // the equations of this segment: those after the reset at `tape.reset_root_idx(segment)`
//!     problem.eqn_mut().set_model_index(tape.reset_root_idx(segment).unwrap_or(0));
//!     let mut solver = problem.bdf_solver::<LS>(tape.segment_end(segment).clone())?;
//!     solver.solve_dense_vjp2_bkwd_segment(&mut pass)?;
//! }
//! let (gradient, hessian_vector_products) = pass.into_derivatives()?;
//! ```
//!
//! The checkpoints must be from a solver with forward sensitivities. The solver of the reverse
//! pass need not have them.
//!
//! The interpolation within a step is linear in the state at its end, with constant weights. It
//! has no second-order terms, so there is no second-order version of [StepVjp::interpolate_vjp]:
//! call it for `lambda` and for `mu`.

use super::step_ad::{
    check_dense_cotangent, check_initial_time, dense_forward_pass, forward_stage, pull_op,
    ConsistentStateVjp, DenseVjpTape, StepVjp, TapeRecord,
};
use super::{
    adjoint::scatter_channels,
    adjoint2::output_derivative,
    adjoint2_reset::Adjoint2ResetPlus,
    adjoint2_stop::stop_data_jump,
    adjoint_stop::terminal_root_correction,
    method::write_output,
    root_event::{root_time_shift, transpose_derivative, RootEvent2},
    sensitivities::write_channels,
    solution::{Solution, SolutionMode},
};
use crate::ode_equations::adjoint2_equations::Adjoint2Lanes;
use crate::ode_equations::sens2_equations::{
    hess_with_time_transpose_mul, sens_hess_with_time_transpose_mul,
};
use crate::{
    error::{DiffsolError, OdeSolverError},
    ode_solver_error, scale, ConstantOpSensHessianAdjoint, Context, DefaultDenseMatrix,
    DenseMatrix, LinearSolver, Matrix, MatrixCommon, NonLinearOpHessianAdjoint,
    NonLinearOpSensHessianAdjoint, OdeEquations, OdeEquationsImplicitSecondOrderAdjoint,
    OdeSolverProblem, OdeSolverState, Op, StateRef, Vector, VectorView, VectorViewMut,
};
use num_traits::{One, Zero};
use std::ops::{AddAssign, SubAssign};

/// Second-order reverse-mode derivative of a checkpointed step with forward sensitivities. See the
/// [module docs](self) for the cotangents and their lanes.
pub trait StepVjp2<'a, Eqn: OdeEquationsImplicitSecondOrderAdjoint + 'a>: StepVjp<'a, Eqn> {
    /// Whether the solver's steps solve augmented equations, such as the forward sensitivities. If
    /// not, the sensitivities in its state are not up to date.
    fn solves_augmented(&self) -> bool;

    /// Pull `lambda` and `mu`, cotangent states at `end` of the sensitivities and of the state,
    /// back through the step that ended there. `end` is a state that a solver with forward
    /// sensitivities had straight after a step. On return they are the cotangent states at the
    /// start of the step, and the parameter cotangents have been added to `p_bar` (with the lanes
    /// of `lambda`) and `p_bar2` (with the lanes of `mu`), both of length `nparams`.
    ///
    /// `lambda` and `p_bar` change as with [StepVjp::step_vjp].
    ///
    /// Fails as [StepVjp::step_vjp] does for either cotangent, with
    /// `StepDifferentiationBatchMismatch` if `mu` does not have one lane for each lane of `lambda`
    /// and direction, and with `NoStepSensitivities` if the step did not solve the sensitivities of
    /// this problem. On any other error, the cotangents are left partly transformed and must not
    /// be reused. The mass matrix must not depend on the parameters.
    fn step_vjp2(
        &mut self,
        end: &Self::State,
        lambda: &mut Self::State,
        mu: &mut Self::State,
        p_bar: &mut Eqn::V,
        p_bar2: &mut Eqn::V,
    ) -> Result<(), DiffsolError>;

    /// The second-order version of [StepVjp::initial_state_vjp]: pull `lambda` and `mu`, cotangent
    /// states at the problem's initial state `start` (with its forward sensitivities), back to the
    /// parameters, adding the results to `p_bar` and `p_bar2`. On return the cotangents are
    /// partly transformed and must not be reused.
    fn initial_state_vjp2(
        &self,
        start: &Self::State,
        lambda: &mut Self::State,
        mu: &mut Self::State,
        p_bar: &mut Eqn::V,
        p_bar2: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        let problem = self.problem();
        check_initial_time(problem, start)?;
        let init = ConsistentStateVjp::<_, Self::LS>::new(problem, start);
        let (lambda_y, mu_y) = (lambda.as_ref().y, mu.as_ref().y);
        check_step_vjp2_inputs(problem, start.as_ref().s, true, lambda_y, mu_y)?;
        let rhs = problem.eqn.rhs();
        let mut work = Vjp2Work::new(problem, nlosses(problem, lambda_y))?;
        let (cotangents, p_bars) = ((&mut *lambda, &mut *mu), (&mut *p_bar, &mut *p_bar2));
        pull_consistent2(&init, start, &mut work, cotangents, p_bars)?;

        init.pull_init(lambda, p_bar);
        init.pull_init(mu, p_bar2);
        let lambda_y = work.lanes.lambda_lanes(lambda.as_ref().y);
        let mut tmp_p = work.lanes.zeros(rhs.nparams());
        problem.eqn.init().sens_hess_transpose_mul_inplace(
            init.t0,
            &lambda_y,
            work.lanes.directions(),
            &mut tmp_p,
        );
        p_bar2.sub_assign(&tmp_p);
        Ok(())
    }

    /// Solve forwards to the times `t_eval`, and return the losses `G_i`, their gradients
    /// `dG_i/dp`, and their Hessian-vector products `H_i v_k` with the directions of the forward
    /// sensitivities.
    ///
    /// The losses and their derivatives are given as for [StepVjp::solve_dense_vjp] (with
    /// `ndirections` the number of losses, `nlosses`): `g` adds to the losses, and `dgdu` writes
    /// their gradients with respect to the model output `u_j` at the time `t_j`. `d2gdu` gives the
    /// second derivatives, as `(j, t_j, u_j, du_j, out)`. In each lane of `out` (one for each loss
    /// `i` and direction `k`, see the [module docs](self)), it writes the Hessian of the loss with
    /// respect to `u_j` times `du_j`, with `du_j = du/dp v_k` given in the same lane.
    ///
    /// If the solve stops at a root, the sum ends with the stop column, as for
    /// [StepVjp::solve_dense_vjp]. There, `du_j` includes the change of the stop time.
    ///
    /// The solver must have forward sensitivities. This is [Self::solve_dense_vjp2_fwd] followed
    /// by [Self::solve_dense_vjp2_bkwd]; see them for the details.
    #[allow(clippy::type_complexity)]
    fn solve_dense_vjp2<G, Dg, D2g>(
        &mut self,
        t_eval: &[Eqn::T],
        nlosses: usize,
        mut g: G,
        mut dgdu: Dg,
        mut d2gdu: D2g,
    ) -> Result<(Eqn::V, Eqn::V, Eqn::V), DiffsolError>
    where
        G: FnMut(usize, Eqn::T, &Eqn::V, &mut Eqn::V),
        Dg: FnMut(usize, Eqn::T, &Eqn::V, &mut Eqn::V),
        D2g: FnMut(usize, Eqn::T, &Eqn::V, &Eqn::V, &mut Eqn::V),
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        if nlosses == 0 {
            return Err(ode_solver_error!(Other, "nlosses must be at least 1"));
        }
        let (ys, dys, tape) = self.solve_dense_vjp2_fwd(t_eval)?;
        let state_ctx = ys.context().clone();
        let lanes = Adjoint2Lanes::new(self.problem(), nlosses, false)?;
        let ctx = state_ctx.clone_with_nbatch(state_ctx.nbatch() * nlosses)?;
        let (nout, nt) = (ys.nrows(), tape.t_eval.len());
        let mut loss = Eqn::V::zeros(1, ctx.clone());
        let mut dgdu_eval = ctx.dense_mat_zeros::<Eqn::V>(nout, nt);
        let mut d2gdu_eval = lanes.context().dense_mat_zeros::<Eqn::V>(nout, nt);
        let mut u = Eqn::V::zeros(nout, state_ctx);
        let mut du = Eqn::V::zeros(nout, dys.context().clone());
        let mut dgdu_j = Eqn::V::zeros(nout, ctx);
        let (mut du_lanes, mut d2gdu_j) = (lanes.zeros(nout), lanes.zeros(nout));
        for (j, &t) in tape.t_eval.iter().enumerate() {
            u.copy_from_view(&ys.column(j));
            du.copy_from_view(&dys.column(j));
            lanes.gather_sens(&du, &mut du_lanes);
            g(j, t, &u, &mut loss);
            dgdu_j.fill(Eqn::T::zero());
            dgdu(j, t, &u, &mut dgdu_j);
            dgdu_eval.column_mut(j).copy_from(&dgdu_j);
            d2gdu_j.fill(Eqn::T::zero());
            d2gdu(j, t, &u, &du_lanes, &mut d2gdu_j);
            d2gdu_eval.column_mut(j).copy_from(&d2gdu_j);
        }
        let (grad, hvp) = self.solve_dense_vjp2_bkwd(&tape, &dgdu_eval, &d2gdu_eval)?;
        Ok((loss, grad, hvp))
    }

    /// The forward half of [Self::solve_dense_vjp2]: as [StepVjp::solve_dense_vjp_fwd], for a
    /// solver with forward sensitivities. Returns the dense solution `u`, its directional
    /// derivatives `du/dp v_k`, and the tape.
    ///
    /// Both are `[nout, nt]` matrices: the solution has the lanes of the state, and the
    /// derivatives have lane `b * K + k` for direction `k` of batch `b`. The tape can also be used
    /// for [StepVjp::solve_dense_vjp_bkwd].
    ///
    /// At a reset, the sensitivities change with the state. If the solve stops at a root, the last
    /// column holds the output there, and its derivatives include the change of the stop time, as in
    /// [crate::SensitivitiesOdeSolverMethod::solve_dense_sensitivities].
    #[allow(clippy::type_complexity)]
    fn solve_dense_vjp2_fwd(
        &mut self,
        t_eval: &[Eqn::T],
    ) -> Result<
        (
            <Eqn::V as DefaultDenseMatrix>::M,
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
        check_solves_sens(self)?;
        let nout = eqn.nout();
        let nt = t_eval.len();
        // with one loss, these are the lanes of the sensitivities
        let lanes = Adjoint2Lanes::new(problem, 1, false)?;
        let ctx = self.state().y.context().clone();
        let mut ys = ctx.dense_mat_zeros::<Eqn::V>(nout, nt);
        let mut dys = lanes.context().dense_mat_zeros::<Eqn::V>(nout, nt);
        let mut u = Eqn::V::zeros(nout, ctx);
        let on_time = |j, t, y: &Eqn::V, s: Option<&Eqn::V>| {
            write_output(eqn, y, t, &mut ys, j, &mut u);
            let du = output_derivative(eqn, &lanes, t, y, s.unwrap(), None);
            dys.column_mut(j).copy_from(&du);
        };
        let tape = dense_forward_pass(self, t_eval, true, on_time, |s, root_idx| {
            s.apply_reset_with_sens(root_idx)
        })?;
        let ncols = tape.t_eval.len();
        if let Some(event) = tape.events.last().filter(|event| event.plus.is_none()) {
            // the stop time changes with the parameters
            let StateRef { t, y, dy, s, .. } = event.minus.as_ref();
            let what = "stop-time sensitivity correction";
            let (_, tau) = root_time_shift(problem, event.root_idx, t, (y, dy, s), what)?;
            let mut xi = s.clone();
            xi.batched_axpy(&tau, dy, Eqn::T::one());
            let du = output_derivative(eqn, &lanes, t, y, &xi, Some(&tau));
            dys.column_mut(ncols - 1).copy_from(&du);
        }
        if ncols < nt {
            ys.resize_cols(ncols);
            dys.resize_cols(ncols);
        }
        Ok((ys, dys, tape))
    }

    /// One stage of the forward half of [Self::solve_dense_vjp2], for equations that change at a
    /// reset: as [StepVjp::solve_soln_vjp], for a solver with forward sensitivities.
    ///
    /// `soln` also gets the derivatives of the output `du/dp v_k`, one matrix for each direction in
    /// [Solution::y_sens]. If the problem has no reset and the solve stops at a root, write the stop
    /// column with [Solution::truncate_sens]. For one loss, [loss_hessian_products] then gives the
    /// `d2gdu_eval` of the backward pass.
    ///
    /// The reset at the start of the next stage also changes the sensitivities. It uses the root
    /// function of the equations before the reset, and the reset function of those after it.
    ///
    /// After an error, `tape` must not be reused.
    fn solve_soln_vjp2(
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
                "solve_soln_vjp2 requires Solution::new_dense"
            ));
        };
        check_solves_sens(&self)?;
        if soln.is_complete() {
            return Ok(self);
        }
        let problem = self.problem();
        let eqn = &problem.eqn;
        let ctx = problem.context();
        let nout = eqn.nout();
        // with one loss, these are the lanes of the sensitivities
        let lanes = Adjoint2Lanes::new(problem, 1, false)?;
        // as in solve_soln_sensitivities
        let nout_op = eqn.out().map_or(0, |out| out.nout());
        let nstates = eqn.rhs().nstates();
        soln.ensure_sens_allocation(ctx, lanes.context(), nout, nout_op, nstates)?;
        let (ys, y_sens) = (&mut soln.ys, &mut soln.y_sens);
        let mut u = Eqn::V::zeros(nout, ctx.clone());
        let on_time = |j, t, y: &Eqn::V, s: Option<&Eqn::V>| {
            write_output(eqn, y, t, ys, j, &mut u);
            let du = output_derivative(eqn, &lanes, t, y, s.unwrap(), None);
            write_channels(&du, j, y_sens, &mut u);
        };
        let pending = tape.pending_reset.take();
        let reset = |s: &mut Self, _| {
            let event = pending.ok_or_else(|| {
                ode_solver_error!(Other, "a forward solve cannot continue after an error")
            })?;
            let mut state = s.state_clone();
            state
                .as_mut()
                .apply_reset_event_with_sens_mass::<Self::LS, _>(problem, event)?;
            s.set_state(state);
            Ok(())
        };
        let (stop_reason, col) =
            forward_stage(&mut self, &soln.ts, start_col, tape, true, on_time, reset)?;
        if let (Some((_, root_idx)), true) = (tape.stop(), eqn.reset().is_some()) {
            // these values are for the equations before the reset
            let mut state = self.state_clone();
            tape.pending_reset = Some(state.as_mut().reset_event_sens(problem, root_idx)?);
        }
        soln.stop_reason = Some(stop_reason);
        soln.mode = SolutionMode::Tevals(col);
        Ok(self)
    }

    /// The backward half of [Self::solve_dense_vjp2]: return the gradients `dG_i/dp` and the
    /// Hessian-vector products `H_i v_k` of the losses of the solution of
    /// [Self::solve_dense_vjp2_fwd].
    ///
    /// Column `j` of the `[nout, nt]` matrix `dgdu_eval` is the gradient of the losses with respect
    /// to `u(t_j)`, with lane `b * I + i` for loss `i` of batch `b`, as for
    /// [StepVjp::solve_dense_vjp_bkwd]. Column `j` of `d2gdu_eval` is the change of this gradient
    /// along direction `k`, the Hessian of loss `i` with respect to `u(t_j)` times
    /// `du(t_j)/dp v_k`, in lane `b * I * K + i * K + k`. The losses must be sums over the times.
    /// The gradients and the products (of length `nparams`) have the same lanes.
    ///
    /// `nt` is the number of columns of the solution, fewer than the times given to the forward solve
    /// if it stopped at a root.
    ///
    /// The derivative is that of [StepVjp::solve_dense_vjp_bkwd], with the same requirements on
    /// the solver, which does not need forward sensitivities. `tape` must be from
    /// [Self::solve_dense_vjp2_fwd] or [Self::solve_soln_vjp2].
    fn solve_dense_vjp2_bkwd(
        &mut self,
        tape: &DenseVjpTape<Eqn::V, Self::State>,
        dgdu_eval: &<Eqn::V as DefaultDenseMatrix>::M,
        d2gdu_eval: &<Eqn::V as DefaultDenseMatrix>::M,
    ) -> Result<(Eqn::V, Eqn::V), DiffsolError>
    where
        Eqn::V: DefaultDenseMatrix,
    {
        let mut pass = VjpPass2::new(self.problem(), tape, dgdu_eval, d2gdu_eval)?;
        while pass.next_segment().is_some() {
            self.solve_dense_vjp2_bkwd_segment(&mut pass)?;
        }
        pass.into_derivatives()
    }

    /// One segment of [Self::solve_dense_vjp2_bkwd]: pull `pass` back through the part of the forward
    /// solve between two resets that [VjpPass2::next_segment] gives.
    ///
    /// The equations of the solver must be those of this segment, as for
    /// [StepVjp::solve_dense_vjp_bkwd_segment]. See the [module docs](self) for the loop over the
    /// segments.
    ///
    /// Fails if no segment remains. After any other error, `pass` must not be reused.
    fn solve_dense_vjp2_bkwd_segment(
        &mut self,
        pass: &mut VjpPass2<'_, Eqn::V, Self::State>,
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
        let nlosses = pass.lanes.nchannels();
        let end = tape.segment_end(segment);
        let mut lambda = end.zeros_like_with_directions(nlosses)?;
        let mut mu = end.zeros_like_with_directions(nlosses * pass.lanes.ndirections())?;

        if let Some(event) = tape.events.get(segment) {
            let (root_idx, minus) = (event.root_idx, &event.minus);
            let (y_bar, y_bar2) = if event.plus.is_some() {
                let plus = pass.plus.take().ok_or_else(|| {
                    ode_solver_error!(Other, "a backward pass cannot continue after an error")
                })?;
                let p_bars = (&mut pass.p_bar, &mut pass.p_bar2);
                reset_vjp2_minus::<Self::LS, _, _>(
                    problem,
                    &pass.lanes,
                    root_idx,
                    minus,
                    plus,
                    p_bars,
                )?
            } else {
                let (_, dgdu, d2gdu) = pass.pop_column();
                let p_bars = (&mut pass.p_bar, &mut pass.p_bar2);
                stop_vjp2::<Self::LS, _, _>(
                    problem,
                    &pass.lanes,
                    root_idx,
                    minus,
                    (&dgdu, &d2gdu),
                    p_bars,
                )?
            };
            let t = minus.as_ref().t;
            self.interpolate_vjp(end, t, &y_bar, &mut lambda)?;
            self.interpolate_vjp(end, t, &y_bar2, &mut mu)?;
        }
        for k in tape.segment_steps(segment).rev() {
            let checkpoint = &tape.checkpoints[k];
            while pass.has_column(k + 1) {
                let (t, y_bar, y_bar2) = pass.pull_column(eqn);
                self.interpolate_vjp(checkpoint, t, &y_bar, &mut lambda)?;
                self.interpolate_vjp(checkpoint, t, &y_bar2, &mut mu)?;
            }
            let (p_bar, p_bar2) = (&mut pass.p_bar, &mut pass.p_bar2);
            self.step_vjp2(checkpoint, &mut lambda, &mut mu, p_bar, p_bar2)?;
        }
        while pass.has_start_column(segment) {
            let (_, y_bar, y_bar2) = pass.pull_column(eqn);
            lambda.as_mut().y.add_assign(&y_bar);
            mu.as_mut().y.add_assign(&y_bar2);
        }
        if let Some(event) = tape.reset_before(segment) {
            let after = event.plus.as_ref().expect("a segment follows a reset");
            let cotangents = (&mut lambda, &mut mu);
            let p_bars = (&mut pass.p_bar, &mut pass.p_bar2);
            let plus = reset_vjp2_plus::<Self::LS, _, _>(
                problem,
                &pass.lanes,
                &event.minus,
                after,
                cotangents,
                p_bars,
            )?;
            pass.plus = Some(plus);
        } else if tape.starts_at_t0 {
            let (p_bar, p_bar2) = (&mut pass.p_bar, &mut pass.p_bar2);
            self.initial_state_vjp2(&tape.start, &mut lambda, &mut mu, p_bar, p_bar2)?;
        }
        pass.nsegments = segment;
        Ok(())
    }
}

/// The argument `d2gdu_eval` of [VjpPass2::new] for one loss, from the Hessians of the loss and the
/// derivatives of the output.
///
/// `d2gdu2_eval` is a `[nout, nout * nt]` matrix, with one lane for each batch: columns `j * nout` to
/// `(j + 1) * nout` are the Hessian of the loss with respect to `u(t_j)`. `y_sens` has one
/// `[nout, nt]` matrix for each direction, with the same lanes, as [Solution::y_sens] after
/// [StepVjp2::solve_soln_vjp2].
pub fn loss_hessian_products<M: DenseMatrix>(
    d2gdu2_eval: &M,
    y_sens: &[M],
) -> Result<M, DiffsolError> {
    let Some(first) = y_sens.first() else {
        return Err(ode_solver_error!(
            Other,
            "y_sens should have one matrix for each direction, got none"
        ));
    };
    let (nout, nt, ndirections) = (first.nrows(), first.ncols(), y_sens.len());
    let ctx = first.context();
    let base_lanes = ctx.nbatch();
    let same_lanes = |m: &M| m.context().nbatch() == base_lanes;
    if !y_sens
        .iter()
        .all(|s| s.nrows() == nout && s.ncols() == nt && same_lanes(s))
    {
        return Err(ode_solver_error!(
            Other,
            "the matrices of y_sens should have the same size and lanes"
        ));
    }
    if d2gdu2_eval.nrows() != nout || d2gdu2_eval.ncols() != nout * nt || !same_lanes(d2gdu2_eval) {
        return Err(ode_solver_error!(
            Other,
            format!(
                "d2gdu2_eval should have {nout} rows, {} columns and {base_lanes} lanes, got {} rows, {} columns and {} lanes",
                nout * nt,
                d2gdu2_eval.nrows(),
                d2gdu2_eval.ncols(),
                d2gdu2_eval.context().nbatch()
            )
        ));
    }
    let ctx2 = ctx.clone_with_nbatch(base_lanes * ndirections)?;
    let mut ret = M::zeros(nout, nt, ctx2.clone());
    let mut du = M::V::zeros(nout, ctx2.clone());
    let mut hessian_col = M::V::zeros(nout, ctx.clone());
    let mut product = du.clone();
    let mut du_c = M::V::zeros(1, ctx2);
    for j in 0..nt {
        scatter_channels(y_sens.iter().map(|s| s.column(j)), ndirections, &mut du);
        product.fill(M::T::zero());
        for c in 0..nout {
            hessian_col.copy_from_view(&d2gdu2_eval.column(j * nout + c));
            du_c.for_each_batch([&du], move |du_c, [du], _| du_c[0] = du[c]);
            // the column is broadcast over the directions
            product.batched_axpy(&du_c, &hessian_col, M::T::one());
        }
        ret.column_mut(j).copy_from(&product);
    }
    Ok(ret)
}

/// The state of a second-order backward pass over a [DenseVjpTape], one segment between two resets
/// at a time, with [StepVjp2::solve_dense_vjp2_bkwd_segment]. The second-order version of
/// [crate::VjpPass]: the segments are pulled back from the last to the first, and the equations can
/// change between two segments.
pub struct VjpPass2<'t, V: DefaultDenseMatrix, S> {
    tape: &'t DenseVjpTape<V, S>,
    dgdu_eval: &'t <V as DefaultDenseMatrix>::M,
    d2gdu_eval: &'t <V as DefaultDenseMatrix>::M,
    lanes: Adjoint2Lanes<V>,
    p_bar: V,
    p_bar2: V,
    /// the values after the reset between the last segment that was pulled back and the next one
    plus: Option<Adjoint2ResetPlus<V>>,
    /// the number of segments to pull back
    nsegments: usize,
    /// the number of columns of `dgdu_eval` and `d2gdu_eval` to pull back
    ncols: usize,
}

impl<'t, V: DefaultDenseMatrix, S: OdeSolverState<V>> VjpPass2<'t, V, S> {
    /// A new pass, for the arguments of [StepVjp2::solve_dense_vjp2_bkwd]. `problem` gives only the
    /// sizes and the directions of the sensitivities.
    pub fn new<Eqn>(
        problem: &OdeSolverProblem<Eqn>,
        tape: &'t DenseVjpTape<V, S>,
        dgdu_eval: &'t <V as DefaultDenseMatrix>::M,
        d2gdu_eval: &'t <V as DefaultDenseMatrix>::M,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
    {
        let eqn = &problem.eqn;
        let nparams = eqn.rhs().nparams();
        let nout = eqn.nout();
        let nt = tape.t_eval.len();
        if !tape.with_sens {
            return Err(ode_solver_error!(
                Other,
                "the tape has no forward sensitivities: make it with solve_dense_vjp2_fwd or solve_soln_vjp2"
            ));
        }
        let nsegments = tape.nsegments(eqn)?;
        let state_lanes = tape.start.as_ref().y.context().nbatch();
        check_sens(problem, tape.start.as_ref().s)?;
        let nlosses = check_dense_cotangent("dgdu_eval", dgdu_eval, nout, nt, state_lanes)?;
        let (ctx, ctx2) = (dgdu_eval.context().clone(), d2gdu_eval.context().clone());
        let nchannels = nlosses * problem.nsens_directions();
        let found = check_dense_cotangent("d2gdu_eval", d2gdu_eval, nout, nt, state_lanes)?;
        if found != nchannels {
            return Err(ode_solver_error!(
                Other,
                format!(
                    "d2gdu_eval should have {} lanes (one for each lane of dgdu_eval and direction), got {}",
                    nchannels * state_lanes,
                    ctx2.nbatch()
                )
            ));
        }

        Ok(Self {
            tape,
            dgdu_eval,
            d2gdu_eval,
            lanes: Adjoint2Lanes::new(problem, nlosses, false)?,
            p_bar: V::zeros(nparams, ctx),
            p_bar2: V::zeros(nparams, ctx2),
            plus: None,
            nsegments,
            ncols: nt,
        })
    }

    /// The segment that the next call of [StepVjp2::solve_dense_vjp2_bkwd_segment] pulls back, or
    /// `None` if the pass is complete.
    pub fn next_segment(&self) -> Option<usize> {
        self.nsegments.checked_sub(1)
    }

    /// The gradients and the Hessian-vector products of [StepVjp2::solve_dense_vjp2_bkwd]. Fails if
    /// the pass is not complete.
    pub fn into_derivatives(self) -> Result<(V, V), DiffsolError> {
        if self.nsegments > 0 {
            return Err(ode_solver_error!(
                Other,
                "the backward pass has segments that were not pulled back"
            ));
        }
        Ok((self.p_bar, self.p_bar2))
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

    /// Remove the last column that remains, and return its record and its values in `dgdu_eval` and
    /// `d2gdu_eval`.
    fn pop_column(&mut self) -> (&'t TapeRecord<V>, V, V) {
        self.ncols -= 1;
        let j = self.ncols;
        (
            &self.tape.records[j],
            self.dgdu_eval.column(j).into_owned(),
            self.d2gdu_eval.column(j).into_owned(),
        )
    }

    /// Pull the last column that remains back to the parameters, and to the sensitivities and the
    /// state at its time. Returns the time and these two cotangents.
    fn pull_column<Eqn>(&mut self, eqn: &Eqn) -> (V::T, V, V)
    where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = V::T, V = V, C = V::C>,
    {
        let (record, dgdu, d2gdu) = self.pop_column();
        let t = record.t;
        let Some(out) = eqn.out() else {
            return (t, dgdu, d2gdu);
        };
        let (Some(y), Some(s)) = (record.y.as_ref(), record.s.as_ref()) else {
            unreachable!("a tape with sensitivities has them at each time");
        };
        let mut y_bar = V::zeros(y.len(), dgdu.context().clone());
        pull_op(&out, y, t, &dgdu, &mut y_bar, &mut self.p_bar);
        let lanes = &self.lanes;
        let (y_bar2, dq) = transpose_derivative(
            &out,
            (t, y),
            (&lanes.sens_lanes(s), lanes.directions(), None),
            (&lanes.lambda_lanes(&dgdu), &d2gdu),
        );
        self.p_bar2.add_assign(&dq);
        (t, y_bar, y_bar2)
    }
}

/// The second-order version of [ConsistentStateVjp::pull_consistent] at `state` (that of `init`,
/// with its forward sensitivities): pull `lambda` and `mu` back to the state before the consistent
/// initialisation, and to the parameters. `work` must fit the lanes of `lambda`.
fn pull_consistent2<LS, Eqn, S>(
    init: &ConsistentStateVjp<'_, Eqn, LS>,
    state: &S,
    work: &mut Vjp2Work<Eqn::V>,
    (lambda, mu): (&mut S, &mut S),
    (p_bar, p_bar2): (&mut Eqn::V, &mut Eqn::V),
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    LS: LinearSolver<Eqn::M>,
    S: OdeSolverState<Eqn::V>,
{
    let state = state.as_ref();
    let rhs = init.eqn.rhs();
    let (y0, t0, one) = (init.y0, init.t0, Eqn::T::one());
    work.sens_mut().copy_from(state.s);

    // Each second-order term is the derivative along (s, ds, v) of the first-order pull back of
    // lambda. It goes into mu before the part of mu that depends on it is solved for.
    if let Some(adj) = init.derivative_adjoint(lambda)? {
        let (adj_d, adj_a) = &adj;
        // the algebraic rows of A are f_a,y
        work.update(&rhs, y0, t0, adj_a);
        mu.as_mut().dy.add_assign(work.y_term());
        init.pull_derivative(&adj, lambda, p_bar);

        let adj_mu = init.derivative_adjoint(mu)?.unwrap();
        init.pull_derivative(&adj_mu, mu, p_bar2);
        work.update(&rhs, y0, t0, adj_d);
        mu.as_mut().y.sub_assign(work.y_term());
        p_bar2.sub_assign(work.p_term());
        let adj_a = work.lanes.lambda_lanes(adj_a);
        let s0 = work.lanes.sens_lanes(state.s);
        let ds0 = work.lanes.sens_lanes(state.ds);
        let v = work.lanes.directions();
        let mut s = s0.clone();
        init.add_time_derivative(mu.as_mut().y, |y, e, t, out| {
            s.copy_from(&s0);
            s.axpy(e, &ds0, one);
            rhs.hess_transpose_mul_inplace(y, t, &adj_a, &s, v, out);
        });
        init.add_time_derivative(p_bar2, |y, e, t, out| {
            s.copy_from(&s0);
            s.axpy(e, &ds0, one);
            rhs.sens_hess_transpose_mul_inplace(y, t, &adj_a, &s, v, out);
        });
    }

    let adj = init.residual_adjoint(lambda)?;
    init.pull_residual(&adj, lambda.as_mut().y, p_bar);
    work.update(&rhs, y0, t0, &adj);
    mu.as_mut().y.sub_assign(work.y_term());
    p_bar2.sub_assign(work.p_term());
    let adj_mu = init.residual_adjoint(mu)?;
    init.pull_residual(&adj_mu, mu.as_mut().y, p_bar2);
    Ok(())
}

/// The cotangents of the parameters `(p_bar, p_bar2)`.
type ParamCotangents<'b, V> = (&'b mut V, &'b mut V);

/// The time derivatives `Mᵀλ̇ = -f_y^T λ` (with its algebraic rows set to 0) and `q̇ = -f_p^T λ` of
/// the first-order adjoint equations at `state` (that of `init`), for `x = Mᵀλ` with zero algebraic
/// rows: the negative pull back of `x` through the consistent time derivative of the state.
fn adjoint_rates<LS, Eqn, S>(
    init: &ConsistentStateVjp<'_, Eqn, LS>,
    state: &S,
    x: &Eqn::V,
) -> Result<(Eqn::V, Eqn::V), DiffsolError>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    LS: LinearSolver<Eqn::M>,
    S: OdeSolverState<Eqn::V>,
{
    let lanes = x.context().nbatch() / init.y0.context().nbatch();
    let mut c = state.zeros_like_with_directions(lanes)?;
    c.as_mut().dy.copy_from(x);
    let mut qdot = Eqn::V::zeros(init.eqn.rhs().nparams(), x.context().clone());
    init.pull_consistent(&mut c, &mut qdot)?;
    let mut ldot = c.as_ref().y.clone();
    ldot *= scale(-Eqn::T::one());
    qdot *= scale(-Eqn::T::one());
    Ok((ldot, qdot))
}

/// The part of the pull back through a reset that uses the equations after it: `lambda` and `mu`,
/// the cotangent states at the start of the first step after the reset, are pulled back through the
/// consistent initialisation at `plus`, then to the values for [reset_vjp2_minus]. They must not be
/// reused.
fn reset_vjp2_plus<LS, Eqn, S>(
    problem: &OdeSolverProblem<Eqn>,
    lanes: &Adjoint2Lanes<Eqn::V>,
    minus: &S,
    plus: &S,
    (lambda, mu): (&mut S, &mut S),
    p_bars: ParamCotangents<'_, Eqn::V>,
) -> Result<Adjoint2ResetPlus<Eqn::V>, DiffsolError>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    LS: LinearSolver<Eqn::M>,
    S: OdeSolverState<Eqn::V>,
{
    let init = ConsistentStateVjp::<_, LS>::new(problem, plus);
    let mut work = Vjp2Work::new(problem, lanes.nchannels())?;
    pull_consistent2(&init, plus, &mut work, (lambda, mu), p_bars)?;
    // the cotangents pair with the sensitivities themselves, so they are `Mᵀλ` and `Mᵀμ`
    let (lambda, mu) = (lambda.as_ref().y, mu.as_ref().y);
    let (ldot, qdot) = adjoint_rates(&init, plus, lambda)?;
    Adjoint2ResetPlus::new::<LS, _>(
        problem,
        &minus.as_ref(),
        &plus.as_ref(),
        lanes,
        (lambda, mu),
        (&ldot, &qdot),
    )
}

/// The part of the pull back through a reset that uses the equations before it. Returns the
/// cotangents of the sensitivities and of the state interpolated at the root.
fn reset_vjp2_minus<LS, Eqn, S>(
    problem: &OdeSolverProblem<Eqn>,
    lanes: &Adjoint2Lanes<Eqn::V>,
    root_idx: usize,
    minus: &S,
    plus: Adjoint2ResetPlus<Eqn::V>,
    (p_bar, p_bar2): ParamCotangents<'_, Eqn::V>,
) -> Result<(Eqn::V, Eqn::V), DiffsolError>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    LS: LinearSolver<Eqn::M>,
    S: OdeSolverState<Eqn::V>,
{
    let state = minus.as_ref();
    let what = "second-order reset adjoint correction";
    let event = RootEvent2::new::<LS, _>(problem, lanes, root_idx, &state, what)?;
    let (first, second) = plus.into_jump(problem, lanes, &event, (state.t, state.y));
    let first = first.into_jump(&problem.eqn, root_idx, state, false, p_bar)?;
    finish_event_vjp2::<LS, _, _>(
        problem,
        lanes,
        minus,
        &event,
        first,
        second,
        (p_bar, p_bar2),
    )
}

/// Pull `dgdu` and `d2gdu`, the cotangents of the output and of its derivatives at a stop, back to
/// the sensitivities and the state interpolated at the root, with the change of the stop time.
fn stop_vjp2<LS, Eqn, S>(
    problem: &OdeSolverProblem<Eqn>,
    lanes: &Adjoint2Lanes<Eqn::V>,
    root_idx: usize,
    minus: &S,
    (dgdu, d2gdu): (&Eqn::V, &Eqn::V),
    (p_bar, p_bar2): ParamCotangents<'_, Eqn::V>,
) -> Result<(Eqn::V, Eqn::V), DiffsolError>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    LS: LinearSolver<Eqn::M>,
    S: OdeSolverState<Eqn::V>,
{
    let eqn = &problem.eqn;
    let state = minus.as_ref();
    let (t, y, f) = (state.t, state.y, state.dy);
    let what = "second-order stop-time adjoint correction";
    let event = RootEvent2::new::<LS, _>(problem, lanes, root_idx, &state, what)?;
    let mut w = match eqn.out() {
        Some(out) => {
            let mut w = Eqn::V::zeros(y.len(), dgdu.context().clone());
            pull_op(&out, y, t, dgdu, &mut w, p_bar);
            w
        }
        None => dgdu.clone(),
    };
    let corr = terminal_root_correction(eqn, root_idx, state, false, Some(dgdu), dgdu.context())?
        .expect("there is a root operator and data at the stop");
    w += &corr.lambda;
    p_bar.add_assign(&corr.q);
    let data = (&lanes.lambda_lanes(dgdu), d2gdu);
    let second = stop_data_jump(eqn, lanes, &event, (t, y, f), data);
    let first = (w, corr.alpha);
    finish_event_vjp2::<LS, _, _>(
        problem,
        lanes,
        minus,
        &event,
        first,
        second,
        (p_bar, p_bar2),
    )
}

/// The shared end of [reset_vjp2_minus] and [stop_vjp2] (see
/// [crate::StateRefMut::finish_adjoint2_jump] for the continuous adjoint).
///
/// `w` and `alpha` are the jump of `Mᵀλ` and the root basis vector of the first-order pull back, and
/// `(da, w2, dq)` are from [Adjoint2ResetPlus::into_jump] or [stop_data_jump]. Returns the cotangents
/// of the sensitivities and of the state interpolated at the root, whose algebraic parts are solved
/// again at the root.
fn finish_event_vjp2<LS, Eqn, S>(
    problem: &OdeSolverProblem<Eqn>,
    lanes: &Adjoint2Lanes<Eqn::V>,
    minus: &S,
    event: &RootEvent2<Eqn::V>,
    (mut w, alpha): (Eqn::V, Eqn::V),
    (da, mut w2, mut dq): (Eqn::V, Eqn::V, Eqn::V),
    (p_bar, p_bar2): ParamCotangents<'_, Eqn::V>,
) -> Result<(Eqn::V, Eqn::V), DiffsolError>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    LS: LinearSolver<Eqn::M>,
    S: OdeSolverState<Eqn::V>,
{
    let init = ConsistentStateVjp::<_, LS>::new(problem, minus);
    let (t, y) = (init.t0, init.y0);
    let nu = init.algebraic_adjoint(&w)?;
    if let Some(nu) = nu.as_ref() {
        init.pull_residual(nu, &mut w, p_bar);
    }
    let (ldot, qdot) = adjoint_rates(&init, minus, &w)?;
    let second = (&da, &mut w2, &mut dq);
    event.finish_jump(&problem.eqn, lanes, (t, y), &alpha, (&ldot, &qdot), second);
    p_bar2.add_assign(&dq);
    if let Some(nu) = nu {
        // the derivative of the projection: its point moves with the root, so the direction has a
        // time part
        let rhs = problem.eqn.rhs();
        let nu = lanes.lambda_lanes(&nu);
        let xi = (&event.xi, lanes.directions(), Some(&event.tau));
        let (mut h, mut hp) = (lanes.zeros(y.len()), lanes.zeros(dq.len()));
        hess_with_time_transpose_mul(&rhs, y, t, &nu, xi, &mut h);
        sens_hess_with_time_transpose_mul(&rhs, y, t, &nu, xi, &mut hp);
        w2.sub_assign(&h);
        p_bar2.sub_assign(&hp);
        init.pull_algebraic(&mut w2, p_bar2)?;
    }
    Ok((w, w2))
}

/// The second-order terms of the right-hand side `f(y, p)` for one evaluation point, with the work vectors
/// for them: the derivative of its adjoint products `-f_y^T w` and `-f_p^T w` along the forward
/// sensitivities `(s_k, v_k)`, in the lanes of `mu`.
pub(crate) struct Vjp2Work<V: Vector> {
    lanes: Adjoint2Lanes<V>,
    /// `s_k`, one lane per (batch, direction)
    s_dir: V,
    /// `s_k` and `w_i` of each lane of `mu`
    s: V,
    w: V,
    /// `-(f_yy[s_k] + f_yp[v_k])^T w_i` and `-(f_py[s_k] + f_pp[v_k])^T w_i`
    y_term: V,
    p_term: V,
}

impl<V: Vector> Vjp2Work<V> {
    /// For the right-hand side operator and `nlosses` losses.
    fn new<Eqn>(problem: &OdeSolverProblem<Eqn>, nlosses: usize) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<V = V, T = V::T, C = V::C>,
    {
        let lanes = Adjoint2Lanes::new(problem, nlosses, false)?;
        let (nstates, nparams) = (problem.eqn.rhs().nstates(), problem.eqn.rhs().nparams());
        Ok(Self {
            s_dir: V::zeros(nstates, lanes.sens_directions().context().clone()),
            s: lanes.zeros(nstates),
            w: lanes.zeros(nstates),
            y_term: lanes.zeros(nstates),
            p_term: lanes.zeros(nparams),
            lanes,
        })
    }

    /// The work vectors for the right-hand side operator and the cotangent `lambda_y`: those in
    /// `cache`, which is left empty, if they fit.
    pub(crate) fn take<Eqn>(
        cache: &mut Option<Self>,
        problem: &OdeSolverProblem<Eqn>,
        lambda_y: &V,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<V = V, T = V::T, C = V::C>,
    {
        let nlosses = nlosses(problem, lambda_y);
        match cache.take() {
            Some(work) if work.lanes.nchannels() == nlosses => Ok(work),
            _ => Self::new(problem, nlosses),
        }
    }

    /// The forward sensitivities at the evaluation point (one lane per (batch, direction)), to set
    /// before [Self::update].
    pub(crate) fn sens_mut(&mut self) -> &mut V {
        &mut self.s_dir
    }

    /// Calculate the terms of `op` at `(y, t)`, for `w` with the lanes of `lambda`.
    pub(crate) fn update<O>(&mut self, op: &O, y: &V, t: V::T, w: &V)
    where
        O: NonLinearOpHessianAdjoint<V = V, T = V::T> + NonLinearOpSensHessianAdjoint,
    {
        self.lanes.gather_sens(&self.s_dir, &mut self.s);
        self.lanes.gather_lambda(w, &mut self.w);
        let v = self.lanes.directions();
        op.hess_transpose_mul_inplace(y, t, &self.w, &self.s, v, &mut self.y_term);
        op.sens_hess_transpose_mul_inplace(y, t, &self.w, &self.s, v, &mut self.p_term);
    }

    /// `-(f_yy[s_k] + f_yp[v_k])^T w_i`
    pub(crate) fn y_term(&self) -> &V {
        &self.y_term
    }

    /// As [Self::y_term], free to overwrite until the next [Self::update].
    pub(crate) fn y_term_mut(&mut self) -> &mut V {
        &mut self.y_term
    }

    /// `-(f_py[s_k] + f_pp[v_k])^T w_i`
    pub(crate) fn p_term(&self) -> &V {
        &self.p_term
    }
}

/// The number of losses of a cotangent `lambda_y`.
fn nlosses<Eqn: OdeEquations>(problem: &OdeSolverProblem<Eqn>, lambda_y: &Eqn::V) -> usize {
    lambda_y.context().nbatch() / problem.context().nbatch()
}

/// Check that the steps of `solver` solve the forward sensitivities of its problem.
fn check_solves_sens<'a, Eqn, S>(solver: &S) -> Result<(), DiffsolError>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint + 'a,
    S: StepVjp2<'a, Eqn>,
{
    if !solver.solves_augmented() {
        return Err(ode_solver_error!(NoStepSensitivities));
    }
    check_sens(solver.problem(), solver.state().s)
}

/// Check that `s` has the shape of the forward sensitivities of `problem`.
fn check_sens<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    s: &Eqn::V,
) -> Result<(), DiffsolError> {
    if !problem.is_sens_shape(s) {
        return Err(ode_solver_error!(NoStepSensitivities));
    }
    Ok(())
}

/// The checks of [StepVjp2::step_vjp2] on top of those of [StepVjp::step_vjp] for each cotangent:
/// that `s` was solved with the state (`with_aug`), [check_sens], and that `mu_y` has a lane for each lane of `lambda_y` and direction.
pub(crate) fn check_step_vjp2_inputs<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    s: &Eqn::V,
    with_aug: bool,
    lambda_y: &Eqn::V,
    mu_y: &Eqn::V,
) -> Result<(), DiffsolError> {
    if !with_aug {
        return Err(ode_solver_error!(NoStepSensitivities));
    }
    check_sens(problem, s)?;
    let expected = lambda_y.context().nbatch() * problem.nsens_directions();
    let found = mu_y.context().nbatch();
    if found != expected {
        return Err(DiffsolError::from(
            OdeSolverError::StepDifferentiationBatchMismatch {
                what: "y of the second-order cotangent",
                found,
                expected: expected.to_string(),
                state_lanes: problem.context().nbatch(),
            },
        ));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    //! Tests of the pull back through one event, and of private functions. The tests of the steps
    //! and of the solves are in `tests/step_vjp2.rs`.

    use super::{loss_hessian_products, reset_vjp2_minus, reset_vjp2_plus, stop_vjp2};
    use crate::{
        ode_equations::adjoint2_equations::Adjoint2Lanes,
        ode_equations::test_models::hessian_models::{
            model_problem, HessModel, LogisticDaeReset, LogisticReset, LogisticResetMass,
            LogisticRoot, ModelEqn,
        },
        scale, Context, DenseMatrix, Matrix, MatrixCommon, NalgebraContext, NalgebraLU,
        NalgebraMat, NalgebraVec, OdeSolverState, OdeSolverStopReason,
        Sensitivities2OdeSolverMethod, StepVjp2, Vector, VectorView, VectorViewMut,
    };

    type M = NalgebraMat<f64>;
    type V = NalgebraVec<f64>;
    type LS = NalgebraLU<f64>;

    pub(crate) const EVENT_P: [f64; 3] = [2.0, 2.0, 1.0];

    fn lane<V: Vector>(v: &V, k: usize) -> V {
        v.get_batch(k).into_owned()
    }

    #[track_caller]
    pub(crate) fn assert_close(actual: &[f64], expected: &[f64], rtol: f64, what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}");
        let scale = expected.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(scale > 0.0, "{what}: the reference is zero");
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a - e).abs() <= rtol * scale,
                "{what}: {actual:?} != {expected:?}"
            );
        }
    }

    /// A vector of `n` elements and `nlanes` lanes, with different values everywhere.
    fn values<V: Vector<T = f64>>(n: usize, nlanes: usize, seed: f64) -> V {
        V::rand(n, seed, V::C::default().clone_with_nbatch(nlanes).unwrap())
    }

    /// Zeros like `end`, with `y` and `dy` set.
    pub(crate) fn cotangent<V: Vector<T = f64>, S: OdeSolverState<V>>(end: &S, y: &V, dy: &V) -> S {
        let mut c = end
            .zeros_like_with_directions(y.context().nbatch())
            .unwrap();
        c.as_mut().y.copy_from(y);
        c.as_mut().dy.copy_from(dy);
        c
    }

    /// For the pairs `(k, l)`, the derivative of `<lambda, w_kl> + <mu_k, s_l> + <p_bar2_k, v_l>`
    /// of cotangents at `state`, with unit directions.
    fn pair_products<V: Vector<T = f64>, S: OdeSolverState<V>>(
        state: &S,
        lambda: &S,
        mu: &S,
        p_bar2: &V,
        pairs: &[(usize, usize)],
    ) -> Vec<f64> {
        let (x, lambda, mu) = (state.as_ref(), lambda.as_ref(), mu.as_ref());
        pairs
            .iter()
            .enumerate()
            .map(|(p, &(k, l))| {
                lambda.y.dot(&lane(x.s2, p))
                    + lambda.dy.dot(&lane(x.ds2, p))
                    + lane(mu.y, k).dot(&lane(x.s, l))
                    + lane(mu.dy, k).dot(&lane(x.ds, l))
                    + lane(p_bar2, k).get_index(l)
            })
            .collect()
    }

    /// One reset, with no steps: `lambda` and `mu` at the state after it, pulled back to the state
    /// interpolated at the root, against the jump of the second-order forward sensitivities.
    fn check_one_reset<'a, D, S>(mut solver: S, what: &str)
    where
        D: HessModel,
        S: Sensitivities2OdeSolverMethod<'a, ModelEqn<D, M>>,
    {
        let (t, root_idx) = loop {
            if let OdeSolverStopReason::RootFound(t, i) = solver.step().unwrap() {
                break (t, i);
            }
        };
        solver.state_mut_back(t).unwrap();
        let minus = solver.state_clone();
        solver.apply_reset_with_sens2(root_idx).unwrap();
        let plus = solver.state_clone();
        let problem = solver.problem();
        let pairs = problem.sens2_pairs();
        let lanes = Adjoint2Lanes::new(problem, 1, false).unwrap();
        // each part of the cotangents on its own
        for i in 0..4 {
            let part = |j: usize, nlanes: usize| {
                let mut v: V = values(D::N, nlanes, 0.3 + 0.2 * j as f64);
                v *= scale(if i == j { 1.0 } else { 0.0 });
                v
            };
            let mut lambda = cotangent(&plus, &part(0, 1), &part(1, 1));
            let mut mu = cotangent(&plus, &part(2, D::NP), &part(3, D::NP));
            let mut p_bar = V::zeros(D::NP, Default::default());
            let mut p_bar2 = lanes.zeros(D::NP);
            let expected = pair_products(&plus, &lambda, &mu, &p_bar2, &pairs);
            let cotangents = (&mut lambda, &mut mu);
            let p_bars = (&mut p_bar, &mut p_bar2);
            let after =
                reset_vjp2_plus::<LS, _, _>(problem, &lanes, &minus, &plus, cotangents, p_bars)
                    .unwrap();
            let p_bars = (&mut p_bar, &mut p_bar2);
            let (y_bar, y_bar2) =
                reset_vjp2_minus::<LS, _, _>(problem, &lanes, root_idx, &minus, after, p_bars)
                    .unwrap();
            let zero = |v: &V| V::zeros(D::N, *v.context());
            let lambda = cotangent(&minus, &y_bar, &zero(&y_bar));
            let mu = cotangent(&minus, &y_bar2, &zero(&y_bar2));
            let actual = pair_products(&minus, &lambda, &mu, &p_bar2, &pairs);
            assert_close(&actual, &expected, 1e-5, &format!("{what}, part {i}"));
        }
    }

    #[test]
    fn one_reset() {
        macro_rules! check {
            ($($d:ty),+) => {$(
                let problem = model_problem::<$d, M>(&EVENT_P, 1e-8, 1e-10);
                check_one_reset(problem.bdf_sens2::<LS>().unwrap(), stringify!($d));
            )+};
        }
        check!(LogisticReset, LogisticResetMass, LogisticDaeReset);
    }

    /// A root function that does not change along the flow at the root is an error.
    #[test]
    fn grazing_root() {
        let reset = model_problem::<LogisticReset, M>(&EVENT_P, 1e-6, 1e-8);
        let mut solver = reset.bdf_sens::<LS>().unwrap();
        let (_, _, tape) = solver.solve_dense_vjp2_fwd(&[2.0]).unwrap();
        let event = &tape.events[0];
        let plus = event.plus.as_ref().unwrap();
        let lanes = Adjoint2Lanes::new(&reset, 1, false).unwrap();
        let mut p_bar = V::zeros(3, Default::default());
        let mut p_bar2 = lanes.zeros(3);
        let (mut lambda, mut mu) = (
            plus.zeros_like(),
            plus.zeros_like_with_directions(3).unwrap(),
        );
        let cotangents = (&mut lambda, &mut mu);
        let p_bars = (&mut p_bar, &mut p_bar2);
        let after =
            reset_vjp2_plus::<LS, _, _>(&reset, &lanes, &event.minus, plus, cotangents, p_bars)
                .unwrap();
        // at y = 0: f = 0 and r_t = -r y / 10 = 0
        let mut minus = event.minus.clone();
        minus.as_mut().y.fill(0.0);
        minus.as_mut().dy.fill(0.0);
        let stop = model_problem::<LogisticRoot, M>(&EVENT_P, 1e-6, 1e-8);
        let (one, one2) = (V::from_element(1, 1.0, Default::default()), lanes.zeros(1));
        for result in [
            reset_vjp2_minus::<LS, _, _>(
                &reset,
                &lanes,
                0,
                &minus,
                after,
                (&mut p_bar, &mut p_bar2),
            ),
            stop_vjp2::<LS, _, _>(
                &stop,
                &lanes,
                0,
                &minus,
                (&one, &one2),
                (&mut p_bar, &mut p_bar2),
            ),
        ] {
            let err = result.err().unwrap().to_string();
            assert!(err.contains("along flow is zero"), "{err}");
        }
    }

    #[test]
    fn loss_hessian_products_match_a_direct_sum() {
        const NT: usize = 2;
        const NBATCH: usize = 2;
        const NDIR: usize = 3;
        let ctx = NalgebraContext::new().clone_with_nbatch(NBATCH).unwrap();
        let hess = |b: usize, j: usize, r: usize, c: usize| {
            1.0 + (r + c) as f64 + 0.5 * (r * c) as f64 - 0.3 * j as f64 + 0.7 * b as f64
        };
        let du = |b: usize, k: usize, r: usize, j: usize| {
            (1 + r + 2 * j) as f64 * 0.2 - 0.4 * k as f64 + 0.1 * (b * (r + 1)) as f64
        };
        let matrix = |ncols: usize, f: &dyn Fn(usize, usize, usize) -> f64| {
            let mut m = M::zeros(2, ncols, ctx);
            for j in 0..ncols {
                let lanes = (0..NBATCH).flat_map(|b| (0..2).map(move |r| (b, r)));
                let values = lanes.map(|(b, r)| f(b, r, j)).collect();
                m.column_mut(j).copy_from(&V::from_vec(values, ctx));
            }
            m
        };
        let d2gdu2 = matrix(2 * NT, &|b, r, j| hess(b, j / 2, r, j % 2));
        let y_sens: Vec<M> = (0..NDIR)
            .map(|k| matrix(NT, &|b, r, j| du(b, k, r, j)))
            .collect();
        let products = loss_hessian_products(&d2gdu2, &y_sens).unwrap();
        assert_eq!((products.nrows(), products.ncols()), (2, NT));
        assert_eq!(products.context().nbatch(), NBATCH * NDIR);
        for j in 0..NT {
            let column = products.column(j).into_owned();
            for b in 0..NBATCH {
                for k in 0..NDIR {
                    let expected: Vec<f64> = (0..2)
                        .map(|r| (0..2).map(|c| hess(b, j, r, c) * du(b, k, c, j)).sum())
                        .collect();
                    let actual = lane(&column, b * NDIR + k).clone_as_vec();
                    assert_close(&actual, &expected, 1e-14, "product");
                }
            }
        }

        let one_lane = M::zeros(2, 2 * NT, NalgebraContext::new());
        for d2gdu2 in [&y_sens[0], &one_lane] {
            let err = loss_hessian_products(d2gdu2, &y_sens).unwrap_err();
            assert!(err.to_string().contains("d2gdu2_eval should"), "{err}");
        }
        let err = loss_hessian_products(&d2gdu2, &[]).unwrap_err();
        assert!(err.to_string().contains("got none"), "{err}");
        let err = loss_hessian_products(&d2gdu2, &[y_sens[0].clone(), d2gdu2.clone()]);
        assert!(err.unwrap_err().to_string().contains("the same size"));
    }
}
