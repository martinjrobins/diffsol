use crate::{
    error::DiffsolError,
    ode_equations::{augmented_channel, sens_equations::ParamTerm},
    ode_solver::method::{
        allocate_return, dense_allocate_return, solve, solve_dense, write_state_out,
        CheckpointMode, DEFAULT_MAX_STEPS_BETWEEN_CHECKPOINTS,
    },
    ode_solver::solution::{Solution, SolutionMode},
    ode_solver::state::root_flow_denominator,
    ode_solver_error, AugmentedOdeEquations, AugmentedOdeSolverMethod, CheckpointingPath, Context,
    DefaultDenseMatrix, DefaultSolver, DenseMatrix, MatrixCommon, NonLinearOp, NonLinearOpJacobian,
    OdeEquations, OdeEquationsImplicitSens, OdeSolverMethod, OdeSolverProblem, OdeSolverStopReason,
    Op, SensEquations, StateRef, Vector, VectorViewMut,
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
    /// or in the ith direction of [`OdeSolverProblem::sens_seed`] if the problem has a seed.
    /// `stop_reason` indicates whether the solve reached `t_eval[t_eval.len()-1]` or stopped on a root.
    ///
    /// # Post-condition
    /// In the case that no roots are found that stop the solve early, the internal state is at time `t_eval[t_eval.len()-1]`.
    /// If a root is found and no reset operator is configured, the solver stops early. The internal
    /// state is moved to the root time, and the last column corresponds to the root time (which may
    /// not be in `t_eval`).
    /// If a reset operator is configured, any `t_eval` values exactly at the root time receive the
    /// pre-reset state and sensitivities, and the solve continues through the remaining evaluation times.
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
        Eqn::M: DefaultSolver,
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

        // check t_eval is increasing and all values are >= the current time
        let t0 = self.state().t;
        if t_eval.windows(2).any(|w| w[0] > w[1] || w[0] < t0) {
            return Err(ode_solver_error!(InvalidTEval));
        }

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
            has_reset,
        )?;

        if let OdeSolverStopReason::RootFound(_, root_idx) = stop_reason {
            if col < t_eval.len() {
                write_state_out(self.problem(), &self.state(), &mut ret, col, &mut tmp_nout);
                write_state_sens_out(
                    self.problem(),
                    &self.state(),
                    &mut ret_sens,
                    col,
                    &mut tmp_nout,
                    &mut tmp_nsens_out,
                    &mut tmp_out_sens,
                );
                add_stop_time_sens_correction(
                    self.problem(),
                    &self.state(),
                    root_idx,
                    &mut ret_sens,
                    col,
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
///
/// At a root, the columns up to the root time are written and the solver is moved back to the
/// root time. With `reset`, the reset is then applied and the solve continues (or stops with
/// [OdeSolverStopReason::TstopReached] if the root is at the last time); without `reset`, the
/// solve stops with [OdeSolverStopReason::RootFound].
///
/// Returns the stop reason and the first column that was not written.
pub(crate) fn dense_loop<'a, Eqn, S>(
    s: &mut S,
    t_eval: &[Eqn::T],
    start_col: usize,
    mut write: impl FnMut(&S, Eqn::T, usize) -> Result<(), DiffsolError>,
    mut reset: Option<impl FnMut(&mut S, usize) -> Result<(), DiffsolError>>,
) -> Result<(OdeSolverStopReason<Eqn::T>, usize), DiffsolError>
where
    Eqn: OdeEquations + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    let t_final = t_eval[t_eval.len() - 1];
    s.set_stop_time(t_final)?;
    let mut col = start_col;
    loop {
        let stop_reason = s.step()?;
        let t_current = match stop_reason {
            OdeSolverStopReason::RootFound(t, _) => t,
            _ => s.state().t,
        };
        while col < t_eval.len() && t_eval[col] <= t_current {
            write(s, t_eval[col], col)?;
            col += 1;
        }
        match stop_reason {
            OdeSolverStopReason::InternalTimestep => {}
            OdeSolverStopReason::TstopReached => {
                assert!(
                    col == t_eval.len(),
                    "Solver reached stop time before consuming all t_eval points, this should not happen"
                );
                return Ok((stop_reason, col));
            }
            OdeSolverStopReason::RootFound(t_root, root_idx) => {
                s.state_mut_back(t_root)?;
                let Some(reset) = reset.as_mut() else {
                    return Ok((stop_reason, col));
                };
                reset(s, root_idx)?;
                if s.state().t < t_final {
                    s.set_stop_time(t_final)?;
                } else {
                    return Ok((OdeSolverStopReason::TstopReached, col));
                }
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
    dense_loop(s, t_eval, start_col, write, reset)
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
    let nchannels = ret_sens.len();
    if let Some(out) = s.problem().eqn.out() {
        out.call_inplace(tmp_nstates, t, tmp_nout);
        ret.column_mut(col).copy_from(tmp_nout);
        // dg/dp = g_y * S + g_p (or g_p times the seed), for every channel at once
        out.jac_mul_inplace(tmp_nstates, t, tmp_nsens, tmp_nsens_out);
        tmp_out_sens.update(&out, tmp_nstates, t);
        tmp_out_sens.add_to(tmp_nsens_out);
        for (j, sens) in ret_sens.iter_mut().enumerate() {
            augmented_channel(tmp_nsens_out, nchannels, j, tmp_nout);
            sens.column_mut(col).copy_from(&*tmp_nout);
        }
    } else {
        ret.column_mut(col).copy_from(tmp_nstates);
        for (j, sens) in ret_sens.iter_mut().enumerate() {
            augmented_channel(tmp_nsens, nchannels, j, tmp_nstates);
            sens.column_mut(col).copy_from(&*tmp_nstates);
        }
    }
    Ok(())
}

pub(crate) fn write_state_sens_out<Eqn>(
    problem: &OdeSolverProblem<Eqn>,
    state: &StateRef<'_, Eqn::V>,
    ret_sens: &mut [<Eqn::V as DefaultDenseMatrix>::M],
    col: usize,
    tmp_nout: &mut Eqn::V,
    tmp_nsens_out: &mut Eqn::V,
    tmp_out_sens: &mut ParamTerm<'_, <Eqn as Op>::M>,
) where
    Eqn: OdeEquationsImplicitSens,
    Eqn::V: DefaultDenseMatrix,
{
    let nchannels = ret_sens.len();
    if let Some(out) = problem.eqn.out() {
        // dg/dp = g_y * S + g_p, see `dense_write_out_sensitivities`
        out.jac_mul_inplace(state.y, state.t, state.s, tmp_nsens_out);
        tmp_out_sens.update(&out, state.y, state.t);
        tmp_out_sens.add_to(tmp_nsens_out);
        for (j, sens) in ret_sens.iter_mut().enumerate() {
            augmented_channel(tmp_nsens_out, nchannels, j, tmp_nout);
            sens.column_mut(col).copy_from(&*tmp_nout);
        }
    } else {
        let mut tmp = Eqn::V::zeros(state.s.len(), problem.context().clone());
        for (j, sens) in ret_sens.iter_mut().enumerate() {
            augmented_channel(state.s, nchannels, j, &mut tmp);
            sens.column_mut(col).copy_from(&tmp);
        }
    }
}

/// Add the change of the stop time to the forward sensitivities in column `col` of `ret_sens`,
/// after [write_state_sens_out] wrote the sensitivities at fixed time for a solve that stopped at
/// root `root_idx` (with no reset) at the time `τ` of `state`.
///
/// The stop time changes with the parameters: for each sensitivity channel `j`,
/// `τ_j = -[r_y s_j + r_p e_j]_k / d`, with `d = [r_y f]_k + [r_t]_k` (`k = root_idx`, `e_j`
/// the direction of the channel, a seed direction if the problem has a seed). The output at the
/// stop then changes by `τ_j u̇`, with `u̇ = u_y f + u_t` (`u̇ = f` with no output function).
///
/// # Errors
/// Returns an error if the problem has no root function, if `root_idx` is out of bounds or if
/// `d` is zero.
pub(crate) fn add_stop_time_sens_correction<Eqn>(
    problem: &OdeSolverProblem<Eqn>,
    state: &StateRef<'_, Eqn::V>,
    root_idx: usize,
    ret_sens: &mut [<Eqn::V as DefaultDenseMatrix>::M],
    col: usize,
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquationsImplicitSens,
    Eqn::V: DefaultDenseMatrix,
{
    let root = problem
        .eqn
        .root()
        .ok_or_else(|| ode_solver_error!(Other, "No root operator configured for this problem"))?;
    let nchannels = ret_sens.len();
    let aug_ctx = state.s.context().clone();
    let ctx = problem.context().clone();

    // [r_y s_j + r_p e_j] for each channel
    let mut rdot = Eqn::V::zeros(root.nout(), aug_ctx.clone());
    root.jac_mul_inplace(state.y, state.t, state.s, &mut rdot);
    let mut root_sens = ParamTerm::new(&root, problem.sens_seed.as_ref());
    root_sens.update(&root, state.y, state.t);
    root_sens.add_to(&mut rdot);
    let d = root_flow_denominator(
        &root,
        root_idx,
        state.t,
        state.y,
        state.dy,
        "stop-time sensitivity correction",
    )?;

    // the time derivative of the output at the stop
    let udot = match problem.eqn.out() {
        Some(out) => {
            let mut udot = out.time_partial(state.y, state.t);
            let mut uy_f = Eqn::V::zeros(out.nout(), ctx.clone());
            out.jac_mul_inplace(state.y, state.t, state.dy, &mut uy_f);
            udot += &uy_f;
            udot
        }
        None => state.dy.clone(),
    };

    let mut corr = Eqn::V::zeros(udot.len(), aug_ctx);
    corr.for_each_batch([&rdot, &d, &udot], |corr, [rdot, d, udot], _| {
        let tau_p = -rdot[root_idx] / d[0];
        for (c, u) in corr.iter_mut().zip(udot.iter()) {
            *c = tau_p * *u;
        }
    });
    let mut tmp = Eqn::V::zeros(udot.len(), ctx);
    for (j, sens) in ret_sens.iter_mut().enumerate() {
        augmented_channel(&corr, nchannels, j, &mut tmp);
        let mut column = sens.column_mut(col);
        column += &tmp;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{
        error::{DiffsolError, OdeSolverError},
        matrix::dense_nalgebra_serial::NalgebraMat,
        ode_equations::test_models::{
            exponential_decay::{
                exponential_decay_problem_batched_sens, exponential_decay_problem_sens,
                exponential_decay_problem_sens_with_out,
            },
            exponential_decay_with_algebraic::exponential_decay_with_algebraic_problem_sens,
            robertson::robertson_sens,
        },
        scale, Context, DefaultDenseMatrix, DefaultSolver, DenseMatrix, FaerSparseMat,
        MatrixCommon, OdeBuilder, OdeEquationsImplicitSens, OdeSolverMethod, OdeSolverProblem,
        OdeSolverState, OdeSolverStopReason, SensitivitiesOdeSolverMethod, Solution, Vector,
        VectorView,
    };

    type M = NalgebraMat<f64>;
    type LS = <M as DefaultSolver>::LS;
    type V = <M as MatrixCommon>::V;

    /// The sensitivities of each solver: `[channel][time][batch * nrows + row]`
    type Sens = Vec<Vec<Vec<f64>>>;

    fn flatten<D: DenseMatrix<T = f64>>(sens: &[D]) -> Sens {
        sens.iter()
            .map(|m| {
                (0..m.ncols())
                    .map(|i| m.column(i).into_owned().clone_as_vec())
                    .collect()
            })
            .collect()
    }

    /// The dense sensitivities of every solver (the explicit one only with no mass matrix).
    fn solve_all<Eqn>(problem: &OdeSolverProblem<Eqn>, t_eval: &[f64]) -> Vec<(&'static str, Sens)>
    where
        Eqn: OdeEquationsImplicitSens<T = f64>,
        Eqn::M: DefaultSolver,
        Eqn::V: DefaultDenseMatrix<T = f64>,
        for<'b> &'b Eqn::V: crate::VectorRef<Eqn::V>,
        for<'b> &'b Eqn::M: crate::MatrixRef<Eqn::M>,
    {
        let mut ret = Vec::new();
        macro_rules! solve {
            ($name:literal, $solver:expr) => {
                let (_, sens, _) = $solver.unwrap().solve_dense_sensitivities(t_eval).unwrap();
                ret.push(($name, flatten(&sens)));
            };
        }
        solve!("bdf", problem.bdf_sens::<<Eqn::M as DefaultSolver>::LS>());
        solve!(
            "tr_bdf2",
            problem.tr_bdf2_sens::<<Eqn::M as DefaultSolver>::LS>()
        );
        solve!(
            "esdirk34",
            problem.esdirk34_sens::<<Eqn::M as DefaultSolver>::LS>()
        );
        if problem.eqn.mass().is_none() {
            solve!("tsit45", problem.tsit45_sens());
        }
        ret
    }

    fn set_seed<Eqn>(problem: &mut OdeSolverProblem<Eqn>, seed: &[f64], ndirections: usize)
    where
        Eqn: OdeEquationsImplicitSens<T = f64>,
    {
        let ctx = problem.context();
        let ctx = ctx.clone_with_nbatch(ctx.nbatch() * ndirections).unwrap();
        problem.sens_seed = Some(Eqn::V::from_vec(seed.to_vec(), ctx));
    }

    /// Each channel `k` of `seeded` is the sum over the parameters `p` of
    /// `identity[p] * seed[b][k][p]`.
    fn assert_is_combination(
        name: &str,
        identity: &Sens,
        seeded: &Sens,
        seed: &[f64],
        nbatch: usize,
        rtol: f64,
    ) {
        let np = identity.len();
        let ndir = seed.len() / (np * nbatch);
        assert_eq!(seeded.len(), ndir, "{name}");
        for (k, direction) in seeded.iter().enumerate() {
            assert_eq!(direction.len(), identity[0].len());
            for (i, values) in direction.iter().enumerate() {
                let nrows = values.len() / nbatch;
                for (j, value) in values.iter().enumerate() {
                    let b = j / nrows;
                    let terms = (0..np).map(|p| identity[p][i][j] * seed[(b * ndir + k) * np + p]);
                    let size: f64 = terms.clone().map(f64::abs).sum();
                    let expected: f64 = terms.sum();
                    assert!(
                        (value - expected).abs() <= rtol * size + 1e-12,
                        "{name}: direction {k}, time {i}, row {j}: {value} != {expected}"
                    );
                }
            }
        }
    }

    /// Compare the seeded sensitivities of every solver with the same combination of the
    /// sensitivities wrt each parameter. The sensitivities are not in error control, so that both
    /// take the same steps.
    fn check_seed<Eqn>(
        mut problem: OdeSolverProblem<Eqn>,
        seed: &[f64],
        ndirections: usize,
        t_eval: &[f64],
        rtol: f64,
    ) where
        Eqn: OdeEquationsImplicitSens<T = f64>,
        Eqn::M: DefaultSolver,
        Eqn::V: DefaultDenseMatrix<T = f64>,
        for<'b> &'b Eqn::V: crate::VectorRef<Eqn::V>,
        for<'b> &'b Eqn::M: crate::MatrixRef<Eqn::M>,
    {
        problem.sens_rtol = None;
        problem.sens_atol = None;
        problem.ode_options.derivative_solve_tolerance = 1e-10;
        problem.ode_options.derivative_solve_max_iter = 50;
        let nbatch = problem.context().nbatch();
        let identity = solve_all(&problem, t_eval);
        set_seed(&mut problem, seed, ndirections);
        assert_eq!(problem.nsens_directions(), ndirections);
        let seeded = solve_all(&problem, t_eval);
        for ((name, identity), (_, seeded)) in identity.iter().zip(&seeded) {
            assert_is_combination(name, identity, seeded, seed, nbatch, rtol);
        }
    }

    const T_EVAL: [f64; 4] = [0.0, 1.0, 3.5, 8.0];

    #[test]
    fn seed_sparse() {
        check_seed(
            exponential_decay_problem_sens::<FaerSparseMat<f64>>(true).0,
            &[0.3, -2.0],
            1,
            &T_EVAL,
            1e-6,
        );
    }

    #[test]
    fn seed_more_directions_than_parameters() {
        let seed = [1.0, 0.0, 0.3, -2.0, 0.0, 0.0];
        check_seed(
            exponential_decay_problem_sens::<M>(false).0,
            &seed,
            3,
            &T_EVAL,
            1e-6,
        );
    }

    #[test]
    fn seed_batched() {
        // 2 batches of 3 directions, all different
        let seed = [1.0, 0.0, 0.3, -2.0, 0.5, 0.5, 0.0, 1.0, 4.0, 0.1, -1.0, 2.0];
        check_seed(
            exponential_decay_problem_batched_sens::<M>(2).0,
            &seed,
            3,
            &T_EVAL,
            1e-6,
        );
    }

    #[test]
    fn seed_with_out() {
        check_seed(
            exponential_decay_problem_sens_with_out::<M>(false).0,
            &[0.3, -2.0, 1.0, 1.0, 0.0, 1.0],
            3,
            &T_EVAL,
            1e-6,
        );
    }

    #[test]
    fn seed_algebraic() {
        check_seed(
            exponential_decay_with_algebraic_problem_sens::<M>().0,
            &[2.0, -0.5],
            2,
            &T_EVAL,
            1e-6,
        );
    }

    /// The sensitivity solve of a stiff problem can change when the Jacobian is updated, so the
    /// two solves do not take the same steps: they only agree to the error of the solver.
    #[test]
    fn seed_robertson() {
        let mut problem = robertson_sens::<M>().0;
        problem.rtol = 1e-7;
        problem.atol *= scale(1e-3);
        check_seed(
            problem,
            &[0.04, 1e4, -3e7],
            1,
            &[0.4, 4.0, 40.0, 400.0, 4000.0],
            1e-4,
        );
    }

    /// An identity seed takes the same steps as no seed, and gives the same sensitivities.
    #[test]
    fn seed_identity() {
        let t_eval = [0.4, 4.0, 40.0, 400.0, 4000.0];
        let mut problem = robertson_sens::<M>().0;
        let expected = solve_all(&problem, &t_eval);
        set_seed(
            &mut problem,
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            3,
        );
        assert_eq!(solve_all(&problem, &t_eval), expected);
    }

    #[test]
    fn seed_with_reset() {
        check_seed(
            event_problem(),
            &[0.3, -2.0, 0.5, 0.0, 0.0, 1.0],
            2,
            &[0.0, 1.0, 6.0, 8.0],
            1e-6,
        );
    }

    /// `x' = -k x`, `x(0) = y0`, output `x^2 + k r x`, with a root at `x = r` and the
    /// reset `x -> x + 2 r + k`: every operator depends on `p = [k, y0, r]`.
    fn event_problem() -> OdeSolverProblem<
        impl OdeEquationsImplicitSens<M = M, V = V, T = f64, C = <M as MatrixCommon>::C>,
    > {
        OdeBuilder::<M>::new()
            .p([0.1, 1.0, 0.6])
            .rtol(1e-8)
            .atol([1e-8])
            .rhs_sens_implicit(
                |x, p, _t, y| y[0] = -p[0] * x[0],
                |_x, p, _t, v, y| y[0] = -p[0] * v[0],
                |x, _p, _t, v, y| y[0] = -v[0] * x[0],
            )
            .init_sens(|p, _t, y| y[0] = p[1], |_p, _t, v, y| y[0] = v[1], 1)
            .root_sens_implicit(
                |x, p, _t, y| y[0] = x[0] - p[2],
                |_x, _p, _t, v, y| y[0] = v[0],
                |_x, _p, _t, v, y| y[0] = -v[2],
                1,
            )
            .reset_sens_implicit(
                |x, p, _t, y| y[0] = x[0] + 2.0 * p[2] + p[0],
                |_x, _p, _t, v, y| y[0] = v[0],
                |_x, _p, _t, v, y| y[0] = 2.0 * v[2] + v[0],
            )
            .out_sens_implicit(
                |x, p, _t, y| y[0] = x[0] * x[0] + p[0] * p[2] * x[0],
                |x, p, _t, v, y| y[0] = (2.0 * x[0] + p[0] * p[2]) * v[0],
                |x, p, _t, v, y| y[0] = (p[0] * v[2] + p[2] * v[0]) * x[0],
                1,
            )
            .build()
            .unwrap()
    }

    /// The solve with the sensitivity checkpoints applies the reset with the sensitivities and
    /// continues, as `solve_dense_sensitivities` does, and the path has one segment for each
    /// side of the reset.
    #[test]
    fn sens_checkpointing_continues_through_reset() {
        let problem = event_problem();
        let t_eval = [0.0, 1.0, 6.0, 8.0];
        let mut solver = problem.bdf_sens::<LS>().unwrap();
        let (ys, _, stop_reason) = solver.solve_dense_sensitivities(&t_eval).unwrap();
        assert!(matches!(stop_reason, OdeSolverStopReason::TstopReached));
        let (y_end, s_end) = (solver.state().y.clone(), solver.state().s.clone());

        let mut solver = problem.bdf_sens::<LS>().unwrap();
        let (path, ys_ckpt, stop_reason) = solver
            .solve_dense_with_sens_checkpointing(&t_eval, None)
            .unwrap();
        assert!(matches!(stop_reason, OdeSolverStopReason::TstopReached));
        assert_eq!(flatten(&[ys_ckpt]), flatten(&[ys]));
        assert_eq!(path.len(), 2);
        assert_eq!(path[0].terminal_reset_root_idx(), Some(0));
        assert_eq!(path[1].terminal_reset_root_idx(), None);
        assert_eq!(solver.state().y.clone_as_vec(), y_end.clone_as_vec());
        assert_eq!(solver.state().s.clone_as_vec(), s_end.clone_as_vec());
        // the new segment starts from the state after the reset, with its sensitivities
        let after = path[1].first_checkpoint().as_ref();
        let before = path[0].last_checkpoint().as_ref();
        assert_eq!(after.t, before.t);
        let mut expected = before.s.clone();
        let mut state = solver.state_clone();
        {
            let mut state = state.as_mut();
            state.y.copy_from(before.y);
            state.dy.copy_from(before.dy);
            state.s.copy_from(before.s);
            *state.t = before.t;
            state.apply_reset_with_sens(&problem, 0).unwrap();
            expected.copy_from(state.s);
        }
        assert_eq!(after.s.clone_as_vec(), expected.clone_as_vec());
    }

    /// `solve_soln_sensitivities` stops at the root, and `truncate_sens` writes the seeded
    /// sensitivity of the output there.
    #[test]
    fn seed_truncate_at_root() {
        let mut problem = event_problem();
        let seed = [0.3, -2.0, 0.5, 0.0, 0.0, 1.0];
        problem.ode_options.derivative_solve_tolerance = 1e-10;
        problem.ode_options.derivative_solve_max_iter = 50;
        let solve = |problem: &OdeSolverProblem<_>| {
            let mut soln = Solution::new_dense(vec![0.0, 1.0, 10.0]).unwrap();
            let solver = problem
                .bdf_sens::<LS>()
                .unwrap()
                .solve_soln_sensitivities(&mut soln)
                .unwrap();
            assert!(matches!(
                soln.stop_reason,
                Some(OdeSolverStopReason::RootFound(..))
            ));
            soln.truncate_sens(problem, solver.state()).unwrap();
            assert_eq!(soln.ts.len(), 3);
            flatten(&soln.y_sens)
        };
        let identity = solve(&problem);
        set_seed(&mut problem, &seed, 2);
        let seeded = solve(&problem);
        assert_is_combination("bdf", &identity, &seeded, &seed, 1, 1e-6);
    }

    #[test]
    fn seed_error_control() {
        // the analytic derivative in the direction (0.3, -2): y = y0 exp(-k t)
        let mut problem = exponential_decay_problem_sens::<M>(false).0;
        // the tolerances from the builder are for two parameters
        set_seed(&mut problem, &[0.3, -2.0], 1);
        assert!(problem.bdf_sens::<LS>().is_err());
        let ctx = *problem.context();
        problem.sens_atol = Some(V::from_element(2, 1e-6, ctx));
        for (name, sens) in solve_all(&problem, &T_EVAL) {
            for (values, t) in sens[0].iter().zip(T_EVAL) {
                let expected = (-0.1 * t).exp() * (-0.3 * t - 2.0);
                for value in values {
                    assert!(
                        (value - expected).abs() < 1e-4,
                        "{name}: {value} != {expected}"
                    );
                }
            }
        }
    }

    /// A state made before the seed has a lane for each parameter, not for each direction.
    #[test]
    fn reset_with_seed_that_does_not_match_state() {
        let mut problem = event_problem();
        let mut state = problem.bdf_state_sens::<LS>().unwrap();
        set_seed(&mut problem, &[0.3, -2.0, 0.5], 1);
        let (y, s) = (state.as_ref().y.clone(), state.as_ref().s.clone());
        assert!(matches!(
            state.as_mut().apply_reset_with_sens(&problem, 0),
            Err(DiffsolError::OdeSolverError(
                OdeSolverError::StateProblemMismatch
            ))
        ));
        assert_eq!(state.as_ref().y.clone_as_vec(), y.clone_as_vec());
        assert_eq!(state.as_ref().s.clone_as_vec(), s.clone_as_vec());
    }

    /// One lane of tolerances is the same as that lane for every batch and parameter.
    #[test]
    fn single_lane_sens_atol() {
        let mut problem = exponential_decay_problem_batched_sens::<M>(2).0;
        problem.sens_rtol = Some(1e-6);
        let ctx = problem.context().clone_with_nbatch(4).unwrap();
        problem.sens_atol = Some(V::from_element(2, 1e-6, ctx));
        let expected = solve_all(&problem, &T_EVAL);
        let ctx = problem.context().clone_with_nbatch(1).unwrap();
        problem.sens_atol = Some(V::from_element(2, 1e-6, ctx));
        assert_eq!(solve_all(&problem, &T_EVAL), expected);
    }

    #[test]
    fn invalid_seed_on_problem() {
        let mut problem = exponential_decay_problem_batched_sens::<M>(2).0;
        problem.sens_atol = None;
        // one parameter too many
        set_seed(&mut problem, &[0.0; 6], 1);
        assert!(problem.bdf_sens::<LS>().is_err());
        // 3 lanes for 2 batches
        let ctx = problem.context().clone_with_nbatch(3).unwrap();
        problem.sens_seed = Some(V::zeros(2, ctx));
        assert!(problem.bdf_sens::<LS>().is_err());
        set_seed(&mut problem, &[0.0; 4], 1);
        assert!(problem.bdf_sens::<LS>().is_ok());
    }
}
