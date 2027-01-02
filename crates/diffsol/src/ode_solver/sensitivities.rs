use crate::{
    error::DiffsolError,
    ode_equations::{augmented_channel, sens_equations::ParamTerm},
    ode_solver::method::{
        allocate_return, check_t_eval, dense_allocate_return, end_search, resume_dense,
        search_after_last, solve, solve_dense, solve_soln_checkpointed, start_dense,
        step_or_search, write_columns, write_state_out, CheckpointMode,
        DEFAULT_MAX_STEPS_BETWEEN_CHECKPOINTS,
    },
    ode_solver::sensitivities_stop::write_stop_sens_out,
    ode_solver::solution::{Solution, SolutionMode},
    ode_solver_error, AugmentedOdeEquations, AugmentedOdeSolverMethod, CheckpointingPath, Context,
    DefaultDenseMatrix, DenseMatrix, MatrixCommon, NonLinearOp, NonLinearOpJacobian, OdeEquations,
    OdeEquationsImplicitSens, OdeSolverMethod, OdeSolverStopReason, Op, SensEquations, Vector,
    VectorViewMut,
};

pub trait SensitivitiesOdeSolverMethod<'a, Eqn>:
    AugmentedOdeSolverMethod<'a, Eqn, SensEquations<'a, Eqn>>
where
    Eqn: OdeEquationsImplicitSens + 'a,
{
    /// Continue solving ODE and forward sensitivities into an existing dense [`Solution`].
    ///
    /// This method requires a [`Solution`] created with [`Solution::new_dense`]. It reuses the
    /// solution's storage so staged integrations can stop on roots, apply resets or parameter
    /// changes, and resume without reallocating the dense output buffers.
    fn solve_soln_sensitivities(mut self, soln: &mut Solution<Eqn::V>) -> Result<Self, DiffsolError>
    where
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        if self.problem().integrate_out {
            return Err(ode_solver_error!(
                Other,
                "Cannot integrate out when solving for sensitivities"
            ));
        }

        let start_col = match soln.mode {
            SolutionMode::Tevals(start_col) => start_col,
            SolutionMode::Tfinal(_) => {
                return Err(ode_solver_error!(
                    Other,
                    "solve_soln_sensitivities requires Solution::new_dense"
                ));
            }
        };

        let at_root = soln.stopped_at(self.state().t);
        let ctx = self.problem().context().clone();
        let nrows = self
            .problem()
            .eqn
            .out()
            .map(|out| out.nout())
            .unwrap_or_else(|| self.problem().eqn.rhs().nout());
        let nstates = self.problem().eqn.rhs().nstates();
        let nout = self.problem().eqn.out().map(|out| out.nout()).unwrap_or(0);
        let aug_ctx = self.augmented_eqn().unwrap().aug_context();
        soln.ensure_sens_allocation(&ctx, aug_ctx, nrows, nout, nstates)?;

        // the output operator's parameter term; `Solution` cannot name the equations' matrix
        // type, so it is owned here
        let mut out_sens = ParamTerm::for_out(self.problem());

        let (stop_reason, col) = solve_dense_sensitivities(
            &mut soln.ys,
            &mut soln.y_sens,
            &soln.ts,
            &mut soln.tmp_nout,
            &mut soln.tmp_nstates,
            &mut soln.tmp_nsens,
            &mut soln.tmp_nsens_out,
            &mut out_sens,
            &mut self,
            start_col,
            at_root,
            false,
        )?;
        soln.stop_reason = Some(stop_reason);
        soln.mode = SolutionMode::Tevals(col);
        Ok(self)
    }

    /// Solve the ODE and the forward sensitivity equations from the current time to `t_eval[t_eval.len()-1]`,
    /// evaluating at specified times.
    ///
    /// This method integrates the system and returns the solution interpolated at the specified times.
    /// The solver uses its own internal timesteps for accuracy, but the output is interpolated to the
    /// requested evaluation times. This is useful when you need the solution at specific timepoints
    /// and want the solver's adaptive stepping for accuracy.
    ///
    /// If a root function is provided, the solver will stop if any of the root function elements change sign.
    /// The internal state of the solver is set to the time that the zero-crossing occured.
    /// If both a root function and a sensitivity-aware reset operator are configured, roots are
    /// handled internally by applying the reset and continuing the integration until
    /// `t_eval[t_eval.len()-1]`.
    ///
    /// # Arguments
    /// - `t_eval`: A slice of times at which to evaluate the solution. Times should be in increasing order.
    ///
    /// # Returns
    /// A tuple of `(ode_solution, sensitivities, stop_reason)` at the specified evaluation times.
    ///
    /// The ODE solution is a dense matrix with one column per evaluation time (in the same order as `t_eval`) and one row per state variable,
    /// plus one final column at the root time if a root fires before `t_eval` is exhausted and no reset operator is configured.
    ///
    /// The sensitivities are returned as a Vec of dense matrices of identical shape as the ODE solution,
    /// where the ith element of the Vec corresponds to the sensitivities with respect to the ith parameter,
    /// or in the ith direction of [`crate::OdeSolverProblem::sens_seed`] if the problem has a seed.
    /// `stop_reason` indicates whether the solve reached `t_eval[t_eval.len()-1]` or stopped on a root.
    ///
    /// # Post-condition
    /// In the case that no roots are found that stop the solve early, the internal state is at time `t_eval[t_eval.len()-1]`.
    /// If a root is found and no reset operator is configured, the solver stops early. The internal
    /// state is moved to the root time, and the last column corresponds to the root time (which may
    /// not be in `t_eval`).
    /// If a reset operator is configured, any `t_eval` values at the root time (see
    /// [OdeSolverMethod::solve_dense]) receive the state and the sensitivities after the reset, and
    /// the solve continues through the remaining evaluation times.
    #[allow(clippy::type_complexity)]
    fn solve_dense_sensitivities(
        &mut self,
        t_eval: &[Eqn::T],
    ) -> Result<
        (
            <Eqn::V as DefaultDenseMatrix>::M,
            Vec<<Eqn::V as DefaultDenseMatrix>::M>,
            OdeSolverStopReason<Eqn::T>,
        ),
        DiffsolError,
    >
    where
        Eqn: OdeEquationsImplicitSens,
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        if self.problem().integrate_out {
            return Err(ode_solver_error!(
                Other,
                "Cannot integrate out when solving for sensitivities"
            ));
        }
        let nrows = if let Some(out) = self.problem().eqn.out() {
            out.nout()
        } else {
            self.problem().eqn.rhs().nout()
        };
        let nstates = self.problem().eqn.rhs().nstates();
        let ctx = self.problem().context().clone();
        let augmented_eqn = self.augmented_eqn().unwrap();
        let ndirections = augmented_eqn.max_index();
        let aug_ctx = augmented_eqn.aug_context().clone();

        let mut ret = ctx.dense_mat_zeros::<Eqn::V>(nrows, t_eval.len());
        let mut ret_sens = vec![ctx.dense_mat_zeros::<Eqn::V>(nrows, t_eval.len()); ndirections];
        let mut tmp_nout = Eqn::V::zeros(
            self.problem().eqn.out().map(|out| out.nout()).unwrap_or(0),
            ctx.clone(),
        );
        let mut tmp_nstates = Eqn::V::zeros(nstates, ctx.clone());
        let mut tmp_nsens = Eqn::V::zeros(nstates, aug_ctx.clone());
        let mut tmp_nsens_out = Eqn::V::zeros(
            self.problem().eqn.out().map(|out| out.nout()).unwrap_or(0),
            aug_ctx.clone(),
        );
        // the output operator's parameter term
        let mut tmp_out_sens = ParamTerm::for_out(self.problem());

        check_t_eval(self, t_eval)?;

        let has_reset = self.problem().eqn.reset().is_some();
        let (stop_reason, col) = solve_dense_sensitivities(
            &mut ret,
            &mut ret_sens,
            t_eval,
            &mut tmp_nout,
            &mut tmp_nstates,
            &mut tmp_nsens,
            &mut tmp_nsens_out,
            &mut tmp_out_sens,
            self,
            0,
            false,
            has_reset,
        )?;

        if let OdeSolverStopReason::RootFound(_, root_idx) = stop_reason {
            if col < t_eval.len() {
                write_state_out(self.problem(), &self.state(), &mut ret, col, &mut tmp_nout);
                write_stop_sens_out(
                    self.problem(),
                    &self.state(),
                    root_idx,
                    &mut ret_sens,
                    col,
                    &mut tmp_nsens_out,
                    &mut tmp_out_sens,
                )?;
                if col + 1 < ret.ncols() {
                    ret.resize_cols(col + 1);
                    for rs in &mut ret_sens {
                        rs.resize_cols(col + 1);
                    }
                }
            }
        }
        Ok((ret, ret_sens, stop_reason))
    }

    /// As [OdeSolverMethod::solve_soln_with_checkpointing], but the checkpoints also hold the
    /// forward sensitivities. `soln` gets only the solution (or the output), not the
    /// sensitivities.
    ///
    /// This is the staged form of [Self::solve_with_sens_checkpointing]: it stops at each root
    /// and does not apply the reset. Use it for the second-order adjoint if the equations change
    /// at a reset: apply the reset with [crate::StateRefMut::reset_event_sens] and
    /// [crate::StateRefMut::apply_reset_event_with_sens_mass], then continue on the same path
    /// with a new solver.
    fn solve_soln_with_sens_checkpointing(
        mut self,
        soln: &mut Solution<Eqn::V>,
        checkpointing: &mut CheckpointingPath<Eqn, Self::State>,
        max_steps_between_checkpoints: Option<usize>,
    ) -> Result<Self, DiffsolError>
    where
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        solve_soln_checkpointed(
            &mut self,
            soln,
            checkpointing,
            CheckpointMode::StatesAndSens,
            max_steps_between_checkpoints,
        )?;
        Ok(self)
    }

    /// As [OdeSolverMethod::solve_with_checkpointing], but the checkpoints also hold the forward
    /// sensitivities (see [crate::Checkpointing::interpolate_sens]). Use the returned path and
    /// this solver (as the replay solver) for the second-order adjoint
    /// ([crate::Adjoint2OdeSolverMethod]).
    ///
    /// If the problem has a reset operator, the reset is applied at each root with
    /// [OdeSolverMethod::apply_reset_with_sens] and the solve continues. The path then has one
    /// segment for each part of the solve between the resets.
    #[allow(clippy::type_complexity)]
    fn solve_with_sens_checkpointing(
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
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        let mut ret_t = Vec::new();
        let (mut ret_y, mut tmp_nout) = allocate_return(self)?;
        let (stop_reason, checkpointers) = solve(
            &mut ret_y,
            &mut ret_t,
            &mut tmp_nout,
            self,
            final_time,
            true,
            reset_with_sens,
            CheckpointMode::StatesAndSens,
            max_steps_between_checkpoints.unwrap_or(DEFAULT_MAX_STEPS_BETWEEN_CHECKPOINTS),
        )?;
        ret_y.resize_cols(ret_t.len());
        Ok((checkpointers.unwrap(), ret_y, ret_t, stop_reason))
    }

    /// As [OdeSolverMethod::solve_dense_with_checkpointing], but the checkpoints also hold the
    /// forward sensitivities. See [Self::solve_with_sens_checkpointing].
    #[allow(clippy::type_complexity)]
    fn solve_dense_with_sens_checkpointing(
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
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        let (mut ret, mut tmp_nout, mut tmp_nstates) = dense_allocate_return(self, t_eval)?;
        let (stop_reason, _, checkpointers) = solve_dense(
            &mut ret,
            t_eval,
            &mut tmp_nout,
            &mut tmp_nstates,
            self,
            0,
            false,
            true,
            reset_with_sens,
            CheckpointMode::StatesAndSens,
            max_steps_between_checkpoints.unwrap_or(DEFAULT_MAX_STEPS_BETWEEN_CHECKPOINTS),
        )?;
        Ok((checkpointers.unwrap(), ret, stop_reason))
    }
}

/// The reset of the solvers of the forward sensitivities, for the internal solve functions.
fn reset_with_sens<'a, Eqn, S>(s: &mut S, root_idx: usize) -> Result<(), DiffsolError>
where
    Eqn: OdeEquationsImplicitSens + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    s.apply_reset_with_sens(root_idx)
}

/// The step loop of the dense solvers: step the solver to `t_eval[t_eval.len()-1]`, and call
/// `write` for each time in `t_eval` from column `start_col`, when the solver has passed it.
/// `on_step` is called straight after each step, before the columns are written and before a root
/// moves the solver back. It is also called for the steps of a search that finds no root: these are
/// after the time of the solver on return.
///
/// The solve also finds a root just after the last time (see [search_after_last]), and then ends there.
///
/// At a root, the columns before it (see [write_columns]) are written and the solver is
/// moved back to the root time. With `reset`, the reset is then applied, the columns at the root
/// are written with the state after it, and the solve continues (or stops with
/// [OdeSolverStopReason::TstopReached] if the root is at the last time or just after it). Without
/// `reset`, the solve stops with [OdeSolverStopReason::RootFound]. If the problem has no reset operator, the
/// stop is the end of the solve, and the first column that was not written is the stop column,
/// which the caller writes with the state at the root. If it has one, the next stage writes the
/// columns at the root: `at_root` is true if this stage starts at the root of the last one.
///
/// A root in the window of a column that is already written changes that column: it is then written
/// again.
///
/// Returns the stop reason and the first column that was not written.
pub(crate) fn dense_loop<'a, Eqn, S>(
    s: &mut S,
    t_eval: &[Eqn::T],
    start_col: usize,
    mut at_root: bool,
    mut on_step: impl FnMut(&S, &OdeSolverStopReason<Eqn::T>),
    mut write: impl FnMut(&S, Eqn::T, usize) -> Result<(), DiffsolError>,
    mut reset: Option<impl FnMut(&mut S, usize) -> Result<(), DiffsolError>>,
) -> Result<(OdeSolverStopReason<Eqn::T>, usize), DiffsolError>
where
    Eqn: OdeEquations + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    let t_last = t_eval[t_eval.len() - 1];
    let mut col = start_col;
    if !at_root {
        start_dense(s, t_eval, &mut col, &mut write)?;
    }
    let mut end = None;
    loop {
        if at_root {
            at_root = false;
            end = resume_dense(s, t_eval, &mut col, &mut write)?;
            if end.is_none() && col == t_eval.len() {
                return Ok((OdeSolverStopReason::TstopReached, col));
            }
        }
        let reason = step_or_search(s, end.is_some())?;
        if let Some(reason) = &reason {
            on_step(s, reason);
        }
        let reason = reason.unwrap_or(OdeSolverStopReason::TstopReached);
        write_columns(s, t_eval, &mut col, reason, &mut write)?;
        match reason {
            OdeSolverStopReason::InternalTimestep => {}
            OdeSolverStopReason::TstopReached => {
                if let Some(end) = end {
                    end_search(s, end);
                    return Ok((OdeSolverStopReason::TstopReached, col));
                }
                end = search_after_last(s, t_last, false)?;
                if end.is_none() {
                    return Ok((OdeSolverStopReason::TstopReached, col));
                }
            }
            OdeSolverStopReason::RootFound(t_root, root_idx) => {
                end = None;
                s.state_mut_back(t_root)?;
                let Some(reset) = reset.as_mut() else {
                    return Ok((OdeSolverStopReason::RootFound(t_root, root_idx), col));
                };
                reset(s, root_idx)?;
                at_root = true;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_dense_sensitivities<'a, Eqn, S>(
    ret: &mut <Eqn::V as DefaultDenseMatrix>::M,
    ret_sens: &mut [<Eqn::V as DefaultDenseMatrix>::M],
    t_eval: &[Eqn::T],
    tmp_nout: &mut Eqn::V,
    tmp_nstates: &mut Eqn::V,
    tmp_nsens: &mut Eqn::V,
    tmp_nsens_out: &mut Eqn::V,
    // `tmp_out_sens` holds the output operator's parameter term `g_p`
    tmp_out_sens: &mut ParamTerm<'_, <Eqn as Op>::M>,
    s: &mut S,
    start_col: usize,
    at_root: bool,
    apply_resets: bool,
) -> Result<(OdeSolverStopReason<Eqn::T>, usize), DiffsolError>
where
    Eqn: OdeEquationsImplicitSens + 'a,
    Eqn::V: DefaultDenseMatrix,
    S: SensitivitiesOdeSolverMethod<'a, Eqn>,
{
    let write = |s: &S, t, col| {
        dense_write_out_sensitivities(
            s,
            ret,
            ret_sens,
            t,
            col,
            tmp_nout,
            tmp_nstates,
            tmp_nsens,
            tmp_nsens_out,
            tmp_out_sens,
        )
    };
    let reset = apply_resets.then_some(|s: &mut S, root_idx| s.apply_reset_with_sens(root_idx));
    dense_loop(s, t_eval, start_col, at_root, |_, _| (), write, reset)
}

#[allow(clippy::too_many_arguments)]
fn dense_write_out_sensitivities<'a, Eqn, S>(
    s: &S,
    ret: &mut <Eqn::V as DefaultDenseMatrix>::M,
    ret_sens: &mut [<Eqn::V as DefaultDenseMatrix>::M],
    t: Eqn::T,
    col: usize,
    tmp_nout: &mut Eqn::V,
    tmp_nstates: &mut Eqn::V,
    tmp_nsens: &mut Eqn::V,
    tmp_nsens_out: &mut Eqn::V,
    tmp_out_sens: &mut ParamTerm<'_, <Eqn as Op>::M>,
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquationsImplicitSens + 'a,
    Eqn::V: DefaultDenseMatrix,
    S: SensitivitiesOdeSolverMethod<'a, Eqn>,
{
    s.interpolate_inplace(t, tmp_nstates)?;
    s.interpolate_sens_inplace(t, tmp_nsens)?;
    if let Some(out) = s.problem().eqn.out() {
        out.call_inplace(tmp_nstates, t, tmp_nout);
        ret.column_mut(col).copy_from(tmp_nout);
        // dg/dp = g_y * S + g_p (or g_p times the seed), for every channel at once
        out.jac_mul_inplace(tmp_nstates, t, tmp_nsens, tmp_nsens_out);
        tmp_out_sens.update(&out, tmp_nstates, t);
        tmp_out_sens.add_to(tmp_nsens_out);
        write_channels(tmp_nsens_out, col, ret_sens, tmp_nout);
    } else {
        ret.column_mut(col).copy_from(tmp_nstates);
        write_channels(tmp_nsens, col, ret_sens, tmp_nstates);
    }
    Ok(())
}

/// Write each channel of `src` (one lane per (batch, channel)) into column `col` of its matrix in
/// `ret`. `tmp` holds one channel.
pub(crate) fn write_channels<V: Vector + DefaultDenseMatrix>(
    src: &V,
    col: usize,
    ret: &mut [<V as DefaultDenseMatrix>::M],
    tmp: &mut V,
) {
    let nchannels = ret.len();
    for (j, m) in ret.iter_mut().enumerate() {
        augmented_channel(src, nchannels, j, tmp);
        m.column_mut(col).copy_from(&*tmp);
    }
}
