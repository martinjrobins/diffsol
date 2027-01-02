//! The correction of the first-order adjoint at a stop (a root with no reset).

use crate::{
    error::DiffsolError,
    ode_solver::adjoint::{scatter_channels, AdjointJump, AdjointMassProjection},
    ode_solver::method::columns_before_event,
    ode_solver::root_event::{channel_output, dot, root_flow_denominator, running_cost},
    ode_solver_error, AdjointOdeSolverMethod, AugmentedOdeEquationsImplicit, Context,
    DefaultDenseMatrix, DenseMatrix, LinearSolver, NonLinearOp, NonLinearOpAdjoint,
    NonLinearOpJacobian, NonLinearOpSensAdjoint, OdeEquations, OdeEquationsAdjoint,
    OdeEquationsImplicitAdjoint, OdeSolverMethod, OdeSolverProblem, OdeSolverState, Op, SegmentEnd,
    StateRef, StateRefMut, Vector,
};

/// The root and the stop column (see [stop_column]) of the adjoint solver's path, if its last
/// segment ends where the forward solve stopped at a root ([crate::SegmentEnd::Stop]). Both are
/// `None` if it does not. An error if it ends at a reset at the last time, which the forward solve has
/// still to apply.
pub(crate) fn adjoint_stop<'a, Eqn, Solver, S>(
    solver: &S,
    t_eval: &[Eqn::T],
) -> Result<(Option<usize>, Option<usize>), DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    Eqn::V: DefaultDenseMatrix,
    Solver: OdeSolverMethod<'a, Eqn>,
    S: AdjointOdeSolverMethod<'a, Eqn, Solver>,
{
    let aug_eqn = solver.augmented_eqn().unwrap();
    let last = aug_eqn.checkpointing_len() - 1;
    let SegmentEnd::Stop { root_idx, tstop } = aug_eqn.checkpointing_end(last) else {
        return Ok((None, None));
    };
    if aug_eqn.checkpointing_reset_pending(last) {
        return Err(ode_solver_error!(
            Other,
            "the forward solve stopped at a reset at the last time: apply the reset and continue the solve"
        ));
    }
    let (_, t_stop) = aug_eqn.checkpointing_bounds(last);
    // a staged solve with no evaluation times that reached its last time at a reset: the end time is
    // fixed
    if t_stop == tstop && solver.problem().eqn.reset().is_some() {
        return Ok((None, None));
    }
    Ok((
        Some(root_idx),
        stop_column(solver.problem(), t_eval, t_stop),
    ))
}

/// If the last segment of the adjoint solver's path ends where the forward solve stopped at a
/// root ([crate::SegmentEnd::Stop]), add the change of the stop time to the adjoint state, then
/// make `ds` and `dsg` consistent (see [crate::StateRefMut::state_mut_adjoint_terminal_root_mass],
/// which also supports a problem with no mass matrix).
/// The loss changes with the stop time if the problem integrates its output, or if there is data
/// in a stop column (see [stop_column]).
pub(crate) fn apply_stop_time_correction<'a, Eqn, Solver, S>(
    solver: &mut S,
    root_idx: usize,
    stop_col: Option<usize>,
    dgdu_eval: &[&<Eqn::V as DefaultDenseMatrix>::M],
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    Eqn::V: DefaultDenseMatrix,
    Solver: OdeSolverMethod<'a, Eqn>,
    S: AdjointOdeSolverMethod<'a, Eqn, Solver>,
{
    let aug_eqn = solver.augmented_eqn().unwrap();
    let fwd_state = aug_eqn.checkpointing_last_state(aug_eqn.checkpointing_len() - 1);
    let fwd_state = fwd_state.as_ref();
    // the data term of the stop column. If all the data is before the stop time, there is only
    // the integral term (or no correction, if the problem does not integrate its output)
    let dgdu_at_root = stop_col
        .filter(|_| !dgdu_eval.is_empty())
        .map(|col| dgdu_eval.iter().map(move |dgdu| dgdu.column(col)));
    let problem = solver.problem();
    let (mut state, adj_eqn) = solver
        .state_and_augmented_eqn_mut()
        .ok_or_else(|| ode_solver_error!(Other, "No augmented equations"))?;
    state.state_mut_adjoint_terminal_root_mass::<S::LS, _, _>(
        problem,
        adj_eqn,
        root_idx,
        fwd_state,
        dgdu_at_root,
    )
}

/// The stop column of `t_eval` for a forward solve that stopped at `t_stop`: the column that the
/// forward dense solve writes with the state there (see [columns_before_event]). `None` if all the times are before the stop.
fn stop_column<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    t_eval: &[Eqn::T],
    t_stop: Eqn::T,
) -> Option<usize> {
    let col = columns_before_event(problem, t_eval, t_stop);
    (col < t_eval.len()).then_some(col)
}

/// The stop-time correction of the adjoint before the projection (see
/// [StateRefMut::state_mut_adjoint_terminal_root]).
pub(crate) struct TerminalRootCorrection<V> {
    /// the change of `Mᵀλ`
    pub(crate) lambda: V,
    /// the change of the parameter gradient
    pub(crate) q: V,
    /// the root basis vector, with `α = C / d` at the entry of the root
    pub(crate) alpha: V,
}

/// The stop-time corrections `r_{y,k}ᵀ α`, `r_{p,k}ᵀ α` (with the sign of
/// [NonLinearOpAdjoint::jac_transpose_mul_inplace]) in the lanes of `aug_ctx`, or `None` if there is
/// no correction. `dgdu` is the gradient of the losses at the stop with respect to the output, with
/// channel `i` of batch `b` in lane `b * nchannels + i`.
pub(crate) fn terminal_root_correction<V, Eqn>(
    eqn: &Eqn,
    root_idx: usize,
    forward: StateRef<'_, V>,
    integrate_out: bool,
    dgdu: Option<&V>,
    aug_ctx: &V::C,
) -> Result<Option<TerminalRootCorrection<V>>, DiffsolError>
where
    V: Vector,
    Eqn: OdeEquationsAdjoint<
        T = V::T,
        V = V,
        C = V::C,
        Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                  + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                  + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
    >,
{
    if dgdu.is_none() && !integrate_out {
        return Ok(None);
    }
    let Some(root_op) = eqn.root() else {
        return Ok(None);
    };

    let nchannels = aug_ctx.nbatch() / eqn.context().nbatch();
    let nroots = root_op.nout();
    let d = root_flow_denominator(
        &root_op,
        root_idx,
        forward.t,
        forward.y,
        forward.dy,
        "terminal root adjoint correction",
    )?;
    let mut root_basis = V::zeros(nroots, aug_ctx.clone());
    if let Some(dgdu) = dgdu {
        let f = forward.dy;
        // with no output function the output is the state
        match eqn.out() {
            Some(out_op) => {
                // -u_y^T dgdu
                let mut neg_uy_dgdu = V::zeros(eqn.rhs().nstates(), aug_ctx.clone());
                out_op.jac_transpose_mul_inplace(forward.y, forward.t, dgdu, &mut neg_uy_dgdu);
                let u_t = out_op.time_partial(forward.y, forward.t);
                root_basis.for_each_batch(
                    [dgdu, &neg_uy_dgdu, f, &u_t, &d],
                    |basis, [dgdu, neg_uy_dgdu, f, u_t, d], _| {
                        basis[root_idx] = (dot(dgdu, u_t) - dot(neg_uy_dgdu, f)) / d[0];
                    },
                );
            }
            None => {
                root_basis.for_each_batch([dgdu, f, &d], |basis, [dgdu, f, d], _| {
                    basis[root_idx] = dot(dgdu, f) / d[0];
                });
            }
        }
    }
    if integrate_out {
        // with no output function the integrated output is the identity on the state
        let out = running_cost(eqn, forward.t, forward.y);
        // output `i` for channel `i`, as in the adjoint equations
        root_basis.for_each_batch([&out, &d], |basis, [out, d], lane| {
            basis[root_idx] += channel_output(out, lane % nchannels) / d[0];
        });
    }

    let nstates = eqn.rhs().nstates();
    let nparams = eqn.rhs().nparams();
    let mut lambda_corr = V::zeros(nstates, aug_ctx.clone());
    let mut q_corr = V::zeros(nparams, aug_ctx.clone());
    root_op.jac_transpose_mul_inplace(forward.y, forward.t, &root_basis, &mut lambda_corr);
    root_op.sens_transpose_mul_inplace(forward.y, forward.t, &root_basis, &mut q_corr);
    Ok(Some(TerminalRootCorrection {
        lambda: lambda_corr,
        q: q_corr,
        alpha: root_basis,
    }))
}

impl<V: Vector> StateRefMut<'_, V> {
    /// Add the stop-time correction to the adjoint state at the end of a forward solve that
    /// stopped at root `root_idx` of the root function `r(y, t, p)` (with no reset).
    ///
    /// The stop time `τ(p)` changes with the parameters, so the loss terms at `τ` give the extra
    /// gradient `C τ_p`, with `τ_p = -(r_y s(τ) + r_p) / d` and `d = [r_y f]_k + [r_t]_k`
    /// (`f` the time derivative of the forward state, `k = root_idx`). For each adjoint channel,
    /// with `α = C / d` at entry `k` of the root basis vector, this method adds
    /// `lambda += r_{y,k}^T α` and `q += r_{p,k}^T α` (with the sign of
    /// [NonLinearOpAdjoint::jac_transpose_mul_inplace], which gives `-J^T v`).
    ///
    /// The loss term `C` of each channel is the sum of these terms:
    /// - with `dgdu_at_root`, the data term `C = dgdu · u̇`, with `u̇ = u_y f + u_t`
    ///   (`u̇ = f` with no output function). `dgdu_at_root` holds one vector for each adjoint
    ///   channel: the gradient of the loss at `τ` with respect to the output.
    /// - with `integrate_out`, the integral term `C = u_i(τ)` (output `i` for channel `i`).
    ///
    /// With neither of them there is no correction.
    ///
    /// This function does not change `ds` and `dsg`: call [Self::set_consistent_augmented]
    /// after it. [crate::AdjointOdeSolverMethod::solve_adjoint_backwards_pass] does both, if the
    /// last segment of its path ends at a stop ([crate::SegmentEnd::Stop]).
    ///
    /// # Errors
    /// Returns an error if the equations have a mass matrix (use
    /// [Self::state_mut_adjoint_terminal_root_mass] for them), if `root_idx` is out of bounds or
    /// if `d` is zero.
    ///
    /// # Panics
    /// Panics if the number of adjoint channels does not agree with `dgdu_at_root`, or if it is
    /// larger than the number of outputs for the integral term.
    pub fn state_mut_adjoint_terminal_root<'b, Eqn>(
        &mut self,
        eqn: &Eqn,
        root_idx: usize,
        forward: StateRef<'_, V>,
        integrate_out: bool,
        dgdu_at_root: Option<impl Iterator<Item = V::View<'b>>>,
    ) -> Result<(), DiffsolError>
    where
        V: 'b,
        Eqn: OdeEquationsAdjoint<
            T = V::T,
            V = V,
            C = V::C,
            Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
            Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        >,
    {
        if eqn.mass().is_some() {
            return Err(ode_solver_error!(MassMatrixNotSupported));
        }
        if let Some(corr) =
            self.terminal_root_correction(eqn, root_idx, forward, integrate_out, dgdu_at_root)?
        {
            *self.s += &corr.lambda;
            *self.sg += &corr.q;
        }
        Ok(())
    }

    /// [Self::state_mut_adjoint_terminal_root] for equations with or without a mass matrix,
    /// and with or without algebraic states, followed by [Self::set_consistent_augmented] with
    /// `adjoint_eqn` (the adjoint equations of the last segment, at the stop time).
    ///
    /// The correction `r_{y,k}ᵀ α` is a change of `μ = Mᵀλ`, the part of the adjoint that pairs
    /// with the forward sensitivities. Thus `λ` changes by the solution of `Mᵀ Δλ = r_{y,k}ᵀ α`
    /// on the differential states, with the algebraic part of `r_{y,k}ᵀ α` moved onto the
    /// differential states by the algebraic constraint (this also adds a term to `q`). With no
    /// mass matrix, this is [Self::state_mut_adjoint_terminal_root].
    ///
    /// # Errors
    /// As [Self::state_mut_adjoint_terminal_root], but a mass matrix is supported.
    ///
    /// # Panics
    /// As [Self::state_mut_adjoint_terminal_root].
    pub fn state_mut_adjoint_terminal_root_mass<'b, LS, Eqn, AugEqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AugEqn,
        root_idx: usize,
        forward: StateRef<'_, V>,
        dgdu_at_root: Option<impl Iterator<Item = V::View<'b>>>,
    ) -> Result<(), DiffsolError>
    where
        V: 'b,
        Eqn: OdeEquationsImplicitAdjoint<
            T = V::T,
            V = V,
            C = V::C,
            Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
            Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        >,
        AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        self.state_mut_adjoint_terminal_root_mass_nu::<LS, _, _>(
            problem,
            adjoint_eqn,
            root_idx,
            forward,
            dgdu_at_root,
        )?;
        self.set_consistent_augmented::<LS, _, _>(problem, adjoint_eqn)
    }

    /// [Self::state_mut_adjoint_terminal_root_mass] for the second-order adjoint: it returns the
    /// values of the correction, or `None` if there is no correction, and it does not make the
    /// state consistent (the caller also adds the data jump at the stop first).
    pub(crate) fn state_mut_adjoint_terminal_root_mass_nu<'b, LS, Eqn, AugEqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AugEqn,
        root_idx: usize,
        forward: StateRef<'_, V>,
        dgdu_at_root: Option<impl Iterator<Item = V::View<'b>>>,
    ) -> Result<Option<AdjointJump<Eqn::M, LS>>, DiffsolError>
    where
        V: 'b,
        Eqn: OdeEquationsImplicitAdjoint<
            T = V::T,
            V = V,
            C = V::C,
            Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
            Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        >,
        AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        let eqn = &problem.eqn;
        let (t, y) = (forward.t, forward.y);
        let Some(corr) = self.terminal_root_correction(
            eqn,
            root_idx,
            forward,
            problem.integrate_out,
            dgdu_at_root,
        )?
        else {
            return Ok(None);
        };
        *self.sg += &corr.q;
        let nparams = eqn.rhs().nparams();
        let projection =
            AdjointMassProjection::<_, LS>::at::<Eqn, _>(adjoint_eqn, self.s, t, nparams)?;
        let jump = (corr.lambda, corr.alpha);
        AdjointJump::new(projection, eqn, (t, y), jump, self.s, self.sg).map(Some)
    }

    /// The shared part of [Self::state_mut_adjoint_terminal_root] and
    /// [Self::state_mut_adjoint_terminal_root_mass]: the corrections `r_{y,k}ᵀ α`, `r_{p,k}ᵀ α`
    /// (with the sign of [NonLinearOpAdjoint::jac_transpose_mul_inplace]), or `None` if there is
    /// no correction.
    fn terminal_root_correction<'b, Eqn>(
        &self,
        eqn: &Eqn,
        root_idx: usize,
        forward: StateRef<'_, V>,
        integrate_out: bool,
        dgdu_at_root: Option<impl Iterator<Item = V::View<'b>>>,
    ) -> Result<Option<TerminalRootCorrection<V>>, DiffsolError>
    where
        V: 'b,
        Eqn: OdeEquationsAdjoint<
            T = V::T,
            V = V,
            C = V::C,
            Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
            Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        >,
    {
        let nbatch = eqn.context().nbatch();
        let aug_ctx = self.s.context();
        let nlanes = aug_ctx.nbatch();
        assert!(
            nlanes.is_multiple_of(nbatch)
                && self.sg.context().nbatch() == nlanes
                && self.dsg.context().nbatch() == nlanes,
            "adjoint state lanes do not agree with the problem batch count"
        );
        let nchannels = nlanes / nbatch;
        let dgdu = dgdu_at_root.map(|dgdu_at_root| {
            let dgdu_at_root: Vec<_> = dgdu_at_root.collect();
            assert_eq!(
                dgdu_at_root.len(),
                nchannels,
                "one dgdu vector is necessary for each adjoint channel"
            );
            let mut dgdu = V::zeros(eqn.nout(), aug_ctx.clone());
            scatter_channels(dgdu_at_root.into_iter(), nchannels, &mut dgdu);
            dgdu
        });
        terminal_root_correction(
            eqn,
            root_idx,
            forward,
            integrate_out,
            dgdu.as_ref(),
            aug_ctx,
        )
    }
}
