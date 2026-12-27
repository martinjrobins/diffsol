//! The backwards pass of the second-order adjoint (Hessian-vector products). See
//! [`Adjoint2OdeSolverMethod`].

use num_traits::{One, Zero};
use std::ops::{AddAssign, MulAssign, SubAssign};

use crate::{
    error::DiffsolError,
    matrix::MatrixRef,
    ode_equations::adjoint2_equations::Adjoint2Lanes,
    ode_equations::sens2_equations::{
        hess_with_time_transpose_mul, sens_hess_with_time_transpose_mul,
    },
    ode_solver::adjoint::{
        cost_gradient_scale, scale_atol, scatter_channels, solve_adjoint_backwards_segment,
        validate_adjoint_backwards_inputs, AdjointJump, IntegrateDeltaG, ProjectionScratch,
    },
    ode_solver::adjoint2_stop::apply_stop2_with_adjoint,
    ode_solver::adjoint_stop::adjoint_stop,
    ode_solver::root_event::RootEvent2,
    ode_solver_error, scale, Adjoint2Equations, AdjointEquations, AdjointOdeSolverMethod,
    AugmentedOdeEquations, Bdf, CheckpointingPath, Context, DefaultDenseMatrix, DefaultSolver,
    DenseMatrix, ExplicitRk, LinearSolver, Matrix, MatrixCommon, NonLinearOp, NonLinearOpAdjoint,
    NonLinearOpJacobian, NonLinearOpSens, NonLinearOpSensAdjoint,
    OdeEquationsImplicitSecondOrderAdjoint, OdeSolverMethod, OdeSolverProblem, OdeSolverState, Op,
    Sdirk, StateRefMut, Vector, VectorIndex, VectorRef,
};

/// The linear solver of the reset jumps of the backward pass.
pub(crate) type JumpLs<Eqn> = <<Eqn as Op>::M as DefaultSolver>::LS;

/// The data jumps of the backward pass.
pub(crate) type Jumps2<Eqn> = IntegrateDeltaG2<<Eqn as Op>::M, JumpLs<Eqn>>;

/// A solver of the first-order adjoint equations ([`AdjointEquations`]) and the second-order
/// adjoint equations ([`Adjoint2Equations`]) backwards in time, for Hessian-vector products of a
/// loss.
///
/// Make the solver with the checkpoints of a forward solve with the sensitivities
/// ([crate::SensitivitiesOdeSolverMethod::solve_with_sens_checkpointing]), for example with
/// [crate::OdeSolverProblem::bdf_solver_adjoint2].
pub trait Adjoint2OdeSolverMethod<'a, Eqn, Solver>:
    AdjointOdeSolverMethod<'a, Eqn, Solver>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint + 'a,
    Solver: OdeSolverMethod<'a, Eqn>,
{
    /// The second-order adjoint equations of the solver.
    fn adjoint2_eqn(&self) -> &Adjoint2Equations<'a, Eqn, Solver>;

    /// The state, the second-order adjoint equations, and the first-order adjoint equations,
    /// to change the state with the equations.
    #[doc(hidden)]
    #[allow(clippy::type_complexity)]
    fn state_and_adjoint_eqns_mut(
        &mut self,
    ) -> (
        StateRefMut<'_, Eqn::V>,
        &mut AdjointEquations<'a, Eqn, Solver>,
        &mut Adjoint2Equations<'a, Eqn, Solver>,
    );

    /// Backwards pass for the gradient and the Hessian-vector products of a loss.
    ///
    /// The loss `L_i` of each output `i` is as for
    /// [AdjointOdeSolverMethod::solve_adjoint_backwards_pass]: the sum of `h_ij(g(t_j))` over the
    /// times `t_j` in `t_eval` (`dgdu_eval[i]` holds the gradients `dh_ij/dg`), or (with an empty
    /// `dgdu_eval`) the integral of the output if the problem integrates its output.
    ///
    /// `d2gdu2_eval[i]` holds the Hessians `D2_ij` of `h_ij` with respect to the outputs: it is a
    /// dense matrix of size `nout x (nout * n)` (`n` is the number of times in `t_eval`), and
    /// block `j` (columns `j * nout .. (j + 1) * nout`) is `D2_ij`. It must have one matrix for
    /// each matrix of `dgdu_eval`.
    ///
    /// # Returns
    /// The final state of the solver and the checkpoints. In the state, `sg` holds the gradients
    /// `∇L_i` (lane `b * nout + i`, as the first-order pass), and `sg2` holds the
    /// Hessian-vector products `H_i v_k` (lane `b * nout * K + i * K + k`, see
    /// [`Adjoint2Equations`]).
    ///
    /// If the forward solve applied resets, the checkpoints have one segment for each part of
    /// the solve between the resets, and the pass applies the jumps of the first- and
    /// second-order adjoints at each reset (see [crate::StateRefMut::apply_adjoint2_reset]). If
    /// the equations change at a reset (for example the model index), use one pass for each
    /// segment, with the two stages of the jumps between them (see
    /// [crate::StateRefMut::adjoint2_reset_plus]). Data exactly at the first time of a path that
    /// starts after a reset is not used, as for the first-order pass.
    ///
    /// If the forward solve stopped at a root (with no reset), the stop time `τ` changes with the
    /// parameters, and `sg` and `sg2` include this change, for the integral of the output and for
    /// the data of the stop column. The stop column is as for the first-order pass
    /// ([AdjointOdeSolverMethod::solve_adjoint_backwards_pass]): the first time of `t_eval` at or
    /// after `τ`. Its blocks of `dgdu_eval` and `d2gdu2_eval` are the derivatives of the loss
    /// with respect to the output at `τ`, and the data after it is not used.
    ///
    /// The problem can have a mass matrix, also with algebraic states (a DAE), for the data
    /// jumps, the resets and the stop, as the first-order pass. The mass matrix must be constant: it must
    /// not depend on the parameters or on time.
    ///
    /// # Errors
    /// As [AdjointOdeSolverMethod::solve_adjoint_backwards_pass], and also if the shapes of
    /// `d2gdu2_eval` are not correct.
    #[allow(clippy::type_complexity)]
    fn solve_adjoint2_backwards_pass(
        mut self,
        t_eval: &[Eqn::T],
        dgdu_eval: &[&<Eqn::V as DefaultDenseMatrix>::M],
        d2gdu2_eval: &[&<Eqn::V as DefaultDenseMatrix>::M],
    ) -> Result<(Self::State, CheckpointingPath<Eqn, Solver::State>), DiffsolError>
    where
        Eqn::V: DefaultDenseMatrix,
        Eqn::M: DefaultSolver,
    {
        let have_neqn = validate_adjoint_backwards_inputs(&self, t_eval, dgdu_eval)?;
        validate_adjoint2_inputs(&self, t_eval, dgdu_eval, d2gdu2_eval)?;

        let aug_eqn = self.augmented_eqn().unwrap();
        let checkpointing_len = aug_eqn.checkpointing_len();
        let (first_checkpoint_t, _) = aug_eqn.checkpointing_bounds(0);
        let (_, last_checkpoint_t) = aug_eqn.checkpointing_bounds(checkpointing_len - 1);
        if self.state().t != last_checkpoint_t {
            return Err(ode_solver_error!(
                Other,
                "Adjoint solver current time does not match the last checkpointing segment end time"
            ));
        }

        let problem_t0 = self.problem().t0;
        let path_starts_at_problem_t0 = problem_t0 == first_checkpoint_t;

        let (stop_root, stop_col) = adjoint_stop(&self, t_eval);
        let aug_eqn = self.augmented_eqn().unwrap();
        let mut jumps = if have_neqn > 0 && !dgdu_eval.is_empty() {
            let aug_ctx = aug_eqn.aug_context().clone();
            let problem = self.problem();
            if problem.adjoint_atol.is_none() {
                let scale = cost_gradient_scale(&aug_ctx, dgdu_eval, stop_col);
                self.set_adjoint_atol(scale_atol(&problem.atol, &scale));
            }
            Some(IntegrateDeltaG2::<_, <Eqn::M as DefaultSolver>::LS>::new(
                &self, aug_ctx,
            )?)
        } else {
            None
        };

        // the forward solve stopped at a root: add the change of the stop time, with the data of
        // the stop column. The segments then use only the data before the stop
        if let Some(root_idx) = stop_root {
            let data = jumps.as_mut().zip(stop_col);
            apply_stop2_with_adjoint(&mut self, root_idx, data, dgdu_eval, d2gdu2_eval)?;
        }
        let t_eval = &t_eval[..stop_col.unwrap_or(t_eval.len())];

        for segment_index in (0..checkpointing_len).rev() {
            let aug_eqn = self.augmented_eqn().unwrap();
            let (segment_t0, segment_t1) = aug_eqn.checkpointing_bounds(segment_index);
            let exclude_t0 = aug_eqn.checkpointing_starts_after_reset(segment_index);
            solve_adjoint_backwards_segment(
                &mut self,
                segment_t0,
                segment_t1,
                exclude_t0,
                t_eval,
                |solver, i| match jumps.as_mut() {
                    Some(jumps) => {
                        jumps.apply(solver, i, dgdu_eval, d2gdu2_eval)?;
                        // the jumps change λ and μ, so calculate their derivatives again (as the
                        // first-order pass). The derivatives of μ depend on λ, so they come
                        // second.
                        let problem = solver.problem();
                        let (mut state, adjoint_eqn, adjoint2_eqn) =
                            solver.state_and_adjoint_eqns_mut();
                        state.set_consistent_augmented::<<Eqn::M as DefaultSolver>::LS, _, _>(
                            problem,
                            adjoint_eqn,
                        )?;
                        state.set_consistent_augmented2::<<Eqn::M as DefaultSolver>::LS, _, _>(
                            problem,
                            adjoint2_eqn,
                        )
                    }
                    None => Ok(()),
                },
            )?;

            if segment_index > 0 {
                let checkpointing = self.augmented_eqn_mut().unwrap().pop_last_checkpointing()?;
                self.adjoint2_eqn().forward_segment_changed();
                let fwd_state_plus = checkpointing.first_checkpoint();
                let aug_eqn = self.augmented_eqn().unwrap();
                let fwd_state_minus = aug_eqn.checkpointing_last_state(segment_index - 1);
                let root_idx = aug_eqn
                    .checkpointing_root_idx(segment_index - 1)
                    .ok_or_else(|| {
                        ode_solver_error!(
                            Other,
                            "Missing reset root metadata between checkpointing segments"
                        )
                    })?;
                let problem = self.problem();
                let (mut state, adjoint_eqn, adjoint2_eqn) = self.state_and_adjoint_eqns_mut();
                let plus = state.adjoint2_reset_plus::<JumpLs<Eqn>, _>(
                    problem,
                    &fwd_state_minus.as_ref(),
                    &fwd_state_plus.as_ref(),
                )?;
                state.apply_adjoint2_reset::<JumpLs<Eqn>, _, _>(
                    problem,
                    adjoint_eqn,
                    adjoint2_eqn,
                    root_idx,
                    fwd_state_minus.as_ref(),
                    plus,
                )?;
            }
        }

        if path_starts_at_problem_t0 {
            let (state, _, adjoint2_eqn) = self.state_and_adjoint_eqns_mut();
            adjoint2_eqn.correct_sg2_for_init(problem_t0, state.s, state.s2, state.sg2);
        }
        let (mut state, aug_eqn) = self.into_state_and_eqn();
        let aug_eqn = aug_eqn.unwrap();
        if path_starts_at_problem_t0 {
            let state_mut = state.as_mut();
            aug_eqn.correct_sg_for_init(problem_t0, state_mut.s, state_mut.sg);
        }
        Ok((state, aug_eqn.into_checkpointing()))
    }
}

/// Check the inputs of the second-order pass that the first-order pass does not check.
fn validate_adjoint2_inputs<'a, Eqn, Solver, AdjointSolver>(
    solver: &AdjointSolver,
    t_eval: &[Eqn::T],
    dgdu_eval: &[&<Eqn::V as DefaultDenseMatrix>::M],
    d2gdu2_eval: &[&<Eqn::V as DefaultDenseMatrix>::M],
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint + 'a,
    Eqn::V: DefaultDenseMatrix,
    Solver: OdeSolverMethod<'a, Eqn>,
    AdjointSolver: Adjoint2OdeSolverMethod<'a, Eqn, Solver>,
{
    if d2gdu2_eval.len() != dgdu_eval.len() {
        return Err(ode_solver_error!(
            Other,
            format!(
                "d2gdu2_eval must have one matrix for each matrix of dgdu_eval: {} != {}",
                d2gdu2_eval.len(),
                dgdu_eval.len()
            )
        ));
    }
    let eqn = &solver.problem().eqn;
    let nout = eqn.nout();
    if d2gdu2_eval
        .iter()
        .any(|d2| d2.nrows() != nout || d2.ncols() != nout * t_eval.len())
    {
        return Err(ode_solver_error!(
            Other,
            format!(
                "Each matrix of d2gdu2_eval must have {nout} rows and {} columns (one {nout} x {nout} block for each time)",
                nout * t_eval.len()
            )
        ));
    }
    // (the builders already refuse checkpoints without the forward sensitivities)
    Ok(())
}

/// The jumps of the first- and second-order adjoints at the times of the data.
///
/// The first-order jump is [IntegrateDeltaG]. With `D2_ij` the Hessian of the loss at `t_j` and
/// `dgdu_ij` its gradient, the second-order jump is:
///
/// ```text
/// dg_jk  = g_y s_k + g_p v_k
/// μ_ik  += M^{-1} (g_y^T (D2_ij dg_jk) + (g_yy[s_k] + g_yp[v_k])^T dgdu_ij)
/// dq_ik += g_p^T (D2_ij dg_jk) + (g_py[s_k] + g_pp[v_k])^T dgdu_ij
/// ```
///
/// With no output function, `g = y`: `dg_jk = s_k`, `μ_ik += M^{-1} D2_ij s_k`, and `dq_ik` does
/// not change.
///
/// For a DAE with algebraic states, the jump `v2` of `Mᵀμ` above is moved onto the differential
/// states as for the first-order jump (see [crate::ode_solver::adjoint::AdjointMassProjection]),
/// and this jump is the derivative of the first-order jump along `(s_k, v_k)`. With `A = -f_yᵀ`
/// and `ν = A_aa⁻¹ v_a` the impulse of the first-order jump on `λ_a`, `D_k A ν = H_k ν =
/// -(f_yy[s_k] + f_yp[v_k])ᵀ ν`, so:
///
/// ```text
/// v2'    = v2 - H_k ν
/// μ_d   += M_dd⁻ᵀ (v2'_d - A_da A_aa⁻¹ v2'_a)
/// dq_ik += F_{p,a}ᵀ A_aa⁻¹ v2'_a + (f_py[s_k] + f_pp[v_k])ᵀ ν
/// ```
///
/// (`M` must not depend on `p` or `t`.) The algebraic part of `μ` is then solved again.
pub(crate) struct IntegrateDeltaG2<M: Matrix, LS: LinearSolver<M>> {
    pub(crate) first: IntegrateDeltaG<M, LS>,
    /// the scratch buffers of the projection, and `ν`, in the lanes of `μ`
    scratch_mu: ProjectionScratch<M::V>,
    nu_mu: M::V,
    /// the direction `v_k` of each lane of `μ` (a copy, so that the state can change while it
    /// is used)
    v_mu: M::V,
    /// the forward sensitivities, one lane per (batch, direction)
    s_dir: M::V,
    /// `dg`, and a temporary, one lane per (batch, direction)
    dg_dir: M::V,
    tmp_dir: M::V,
    /// one lane per (batch, output `i`) of the loss: `dgdu_ij`, or one column of `D2_ij`
    chan: M::V,
    /// in the lanes of `μ`: `s_k`, `dg_jk`, `dgdu_ij`, `D2_ij dg_jk`, one column of `D2_ij`, and
    /// one entry of `dg_jk`
    pub(crate) s_mu: M::V,
    pub(crate) dg_mu: M::V,
    pub(crate) dgdu_mu: M::V,
    pub(crate) w_mu: M::V,
    col_mu: M::V,
    a_mu: M::V,
    /// the jumps of `μ` and `dq` (and temporaries), in the lanes of `μ`
    pub(crate) inc_mu: M::V,
    tmp_mu: M::V,
    pub(crate) inc_p: M::V,
    tmp_p: M::V,
}

impl<M, LS> IntegrateDeltaG2<M, LS>
where
    M: Matrix,
    LS: LinearSolver<M>,
{
    fn new<'a, Eqn, Solver, AdjointSolver>(
        solver: &AdjointSolver,
        aug_ctx: M::C,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, V = M::V, T = M::T, C = M::C> + 'a,
        Solver: OdeSolverMethod<'a, Eqn>,
        AdjointSolver: Adjoint2OdeSolverMethod<'a, Eqn, Solver>,
    {
        let first = IntegrateDeltaG::new(solver, aug_ctx.clone())?;
        let problem = solver.problem();
        let eqn = &problem.eqn;
        let (nstates, nparams) = (eqn.rhs().nstates(), eqn.rhs().nparams());
        let nout = eqn.nout();
        let lanes = solver.adjoint2_eqn().lanes();
        let dir_ctx = lanes.sens_directions().context().clone();
        let mu = |n| lanes.zeros(n);
        let scratch_mu = first.projection().scratch(lanes.context().clone());
        // ν is only there with algebraic states
        let nu_len = if first.algebraic_multiplier().is_some() {
            nstates
        } else {
            0
        };
        Ok(Self {
            first,
            scratch_mu,
            nu_mu: mu(nu_len),
            v_mu: lanes.directions().clone(),
            s_dir: M::V::zeros(nstates, dir_ctx.clone()),
            dg_dir: M::V::zeros(nout, dir_ctx.clone()),
            tmp_dir: M::V::zeros(nout, dir_ctx),
            chan: M::V::zeros(nout, aug_ctx),
            s_mu: mu(nstates),
            dg_mu: mu(nout),
            dgdu_mu: mu(nout),
            w_mu: mu(nout),
            col_mu: mu(nout),
            a_mu: mu(1),
            inc_mu: mu(nstates),
            tmp_mu: mu(nstates),
            inc_p: mu(nparams),
            tmp_p: mu(nparams),
        })
    }

    /// Set `dgdu_mu = dgdu_ij` and `w_mu = D2_ij dg_jk`, in the lanes of `μ`, from the change of
    /// the output `dg_mu = dg_jk`.
    pub(crate) fn loss_derivatives(
        &mut self,
        lanes: &Adjoint2Lanes<M::V>,
        j: usize,
        dgdu_eval: &[&<M::V as DefaultDenseMatrix>::M],
        d2gdu2_eval: &[&<M::V as DefaultDenseMatrix>::M],
    ) where
        M::V: DefaultDenseMatrix,
    {
        let nchannels = lanes.nchannels();
        let dgdus = dgdu_eval.iter().map(|dgdu| dgdu.column(j));
        scatter_channels(dgdus, nchannels, &mut self.chan);
        lanes.gather_lambda(&self.chan, &mut self.dgdu_mu);

        // one column of D2_ij at a time
        let nout = self.dg_mu.len();
        self.w_mu.fill(M::T::zero());
        for c in 0..nout {
            let cols = d2gdu2_eval.iter().map(|d2| d2.column(j * nout + c));
            scatter_channels(cols, nchannels, &mut self.chan);
            lanes.gather_lambda(&self.chan, &mut self.col_mu);
            self.a_mu
                .for_each_batch([&self.dg_mu], move |a, [dg], _| a[0] = dg[c]);
            self.w_mu
                .batched_axpy(&self.a_mu, &self.col_mu, M::T::one());
        }
    }

    /// Set the jump of `Mᵀμ` in `inc_mu`, and the negative jump of `dq` in `inc_p`, for the
    /// direction `(u, v_k)` with `u` in `s_mu`, and also `a` in time if the data is at a time that
    /// changes with `p` (`None` if it does not):
    ///
    /// ```text
    /// inc_mu = g_y^T w + (g_yy[u] + g_yp[v_k] + a g_yt)^T dgdu
    /// inc_p  = -(g_p^T w + (g_py[u] + g_pp[v_k] + a g_pt)^T dgdu)
    /// ```
    ///
    /// with `dgdu` and `w` from [Self::loss_derivatives], at the forward state of the first-order
    /// jump. With no output function `inc_mu = w`, and `inc_p` stays 0.
    pub(crate) fn data_jump<Eqn>(
        &mut self,
        eqn: &Eqn,
        lanes: &Adjoint2Lanes<M::V>,
        t: M::T,
        a: Option<&M::V>,
    ) where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, V = M::V, T = M::T, C = M::C>,
    {
        let Some(out) = eqn.out() else {
            self.inc_mu.copy_from(&self.w_mu);
            return;
        };
        let x = self.first.forward_state();
        let (dgdu, u, v) = (&self.dgdu_mu, &self.s_mu, lanes.directions());
        let (h, hp) = (&mut self.tmp_mu, &mut self.tmp_p);
        hess_with_time_transpose_mul(&out, x, t, dgdu, (u, v, a), h);
        sens_hess_with_time_transpose_mul(&out, x, t, dgdu, (u, v, a), hp);
        // the sign rule: the adjoint methods return the negative transpose
        out.jac_transpose_mul_inplace(x, t, &self.w_mu, &mut self.inc_mu);
        self.inc_mu.add_assign(&*h);
        self.inc_mu.mul_assign(scale(-M::T::one()));
        out.sens_transpose_mul_inplace(x, t, &self.w_mu, &mut self.inc_p);
        self.inc_p.add_assign(&*hp);
    }

    /// Apply the jumps for the time `t_eval[j]` (the time of the solver).
    fn apply<'a, Eqn, Solver, AdjointSolver>(
        &mut self,
        solver: &mut AdjointSolver,
        j: usize,
        dgdu_eval: &[&<M::V as DefaultDenseMatrix>::M],
        d2gdu2_eval: &[&<M::V as DefaultDenseMatrix>::M],
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, V = M::V, T = M::T, C = M::C> + 'a,
        M::V: DefaultDenseMatrix,
        Solver: OdeSolverMethod<'a, Eqn>,
        AdjointSolver: Adjoint2OdeSolverMethod<'a, Eqn, Solver>,
    {
        // the first-order jump; this also interpolates the forward state
        let dgdus = dgdu_eval.iter().map(|dgdu| dgdu.column(j));
        self.first.integrate_delta_g(solver, dgdus)?;

        let t = solver.state().t;
        let eqn = &solver.problem().eqn;
        // `true` if there is an impulse ν (then it is in `nu_mu`)
        let has_nu = {
            let aug_eqn = solver.augmented_eqn().unwrap();
            aug_eqn.interpolate_forward_sens(t, &mut self.s_dir)?;
            let out = eqn.out();
            let lanes = solver.adjoint2_eqn().lanes();
            let x = self.first.forward_state();

            // dg_jk = g_y s_k + g_p v_k
            match out.as_ref() {
                Some(out) => {
                    out.jac_mul_inplace(x, t, &self.s_dir, &mut self.dg_dir);
                    out.sens_mul_inplace(x, t, lanes.sens_directions(), &mut self.tmp_dir);
                    self.dg_dir.add_assign(&self.tmp_dir);
                }
                None => self.dg_dir.copy_from(&self.s_dir),
            }
            lanes.gather_sens(&self.dg_dir, &mut self.dg_mu);
            lanes.gather_sens(&self.s_dir, &mut self.s_mu);

            self.loss_derivatives(lanes, j, dgdu_eval, d2gdu2_eval);
            self.data_jump(eqn, lanes, t, None);

            // the impulse ν of the first-order jump on λ_a, in the lanes of μ
            match self.first.algebraic_multiplier() {
                Some(nu) => {
                    lanes.gather_lambda(nu, &mut self.nu_mu);
                    true
                }
                None => false,
            }
        };
        let has_out = eqn.out().is_some();
        // move the jump of Mᵀμ onto μ (a data time does not depend on p: no time term), with
        // the factorisation of the first-order jump
        let state = solver.state_mut();
        if has_out {
            state.sg2.sub_assign(&self.inc_p);
        }
        self.first.projection().project_add2(
            &mut self.scratch_mu,
            &mut self.inc_mu,
            has_nu.then_some(&self.nu_mu),
            (&self.s_mu, &self.v_mu, None),
            state.s2,
            state.sg2,
            &eqn.rhs(),
            self.first.forward_state(),
            t,
        )
    }
}

/// The algebraic states of the adjoint mass matrix `mass_t`, or `None` if there are none.
pub(crate) fn algebraic_states<M: Matrix>(mass_t: Option<&M>) -> Option<<M::V as Vector>::Index> {
    mass_t
        .map(|m| m.partition_indices_by_zero_diagonal().0)
        .filter(|a| a.len() > 0)
}

/// The rhs `Mᵀλ̇ = -f_y^T λ - g_y^T e_i` (with its algebraic rows set to 0) and the output
/// `q̇ = -f_p^T λ - g_p^T e_i` of the first-order adjoint equations at the forward state `y`, one
/// lane per (batch, output `i`). The terms of the output `g` are only there if `integrate_out`.
/// `algebraic` holds the algebraic states (from [algebraic_states]).
pub(crate) fn first_order_adjoint_rhs<Eqn>(
    eqn: &Eqn,
    algebraic: Option<&<Eqn::V as Vector>::Index>,
    t: Eqn::T,
    y: &Eqn::V,
    lambda: &Eqn::V,
    integrate_out: bool,
) -> (Eqn::V, Eqn::V)
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
{
    let rhs = eqn.rhs();
    let (nstates, nparams) = (rhs.nstates(), rhs.nparams());
    let aug_ctx = lambda.context().clone();
    let nchannels = aug_ctx.nbatch() / eqn.context().nbatch();
    let mut ldot = Eqn::V::zeros(nstates, aug_ctx.clone());
    let mut qdot = Eqn::V::zeros(nparams, aug_ctx.clone());
    rhs.jac_transpose_mul_inplace(y, t, lambda, &mut ldot);
    rhs.sens_transpose_mul_inplace(y, t, lambda, &mut qdot);
    if integrate_out {
        let mut e = Eqn::V::zeros(eqn.nout(), aug_ctx.clone());
        // a channel with no output has no integral term (see [channel_output])
        e.for_each_batch([], |e, [], lane| {
            if let Some(e) = e.get_mut(lane % nchannels) {
                *e = Eqn::T::one();
            }
        });
        match eqn.out() {
            Some(out) => {
                let mut tmp = Eqn::V::zeros(nstates, aug_ctx.clone());
                out.jac_transpose_mul_inplace(y, t, &e, &mut tmp);
                ldot += &tmp;
                let mut tmp = Eqn::V::zeros(nparams, aug_ctx);
                out.sens_transpose_mul_inplace(y, t, &e, &mut tmp);
                qdot += &tmp;
            }
            // with no output function the output is the state: -g_y^T e_i = -e_i
            None => ldot -= &e,
        }
    }
    if let Some(algebraic) = algebraic {
        ldot.assign_at_indices(algebraic, Eqn::T::zero());
    }
    (ldot, qdot)
}

/// The derivative with time of the output `g` along the direction `(u, v_k, τ_k)`, in the lanes
/// of `μ`: `g_y u + g_p v_k + g_t τ_k`, or `u` with no output function. `tau` is `None` for a
/// direction with no time part.
pub(crate) fn output_derivative<Eqn>(
    eqn: &Eqn,
    lanes: &Adjoint2Lanes<Eqn::V>,
    t: Eqn::T,
    y: &Eqn::V,
    u: &Eqn::V,
    tau: Option<&Eqn::V>,
) -> Eqn::V
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
{
    match eqn.out() {
        Some(out) => {
            let mut dg = lanes.zeros(out.nout());
            let mut tmp = lanes.zeros(out.nout());
            out.jac_mul_inplace(y, t, u, &mut dg);
            out.sens_mul_inplace(y, t, lanes.directions(), &mut tmp);
            dg += &tmp;
            if let Some(tau) = tau {
                dg.batched_axpy(tau, &out.time_partial(y, t), Eqn::T::one());
            }
            dg
        }
        None => u.clone(),
    }
}

impl<V: Vector> StateRefMut<'_, V> {
    /// The shared end of the second-order jumps at a reset and at a stop, for the root `event` at
    /// the forward state `y` and time `t`. The state holds `λ` after the first-order jump `jump`.
    ///
    /// `da` is `D_k (α d)` without the derivative of `d`, and `w` and `ddq` are the jumps of `Mᵀμ`
    /// and of `sg2` without the terms of the root and of the time shift. This function adds these
    /// terms, moves `w` onto `μ` with the derivative of the projection along `ξ_k` (its point
    /// `(y(τ(p)), p, τ(p))` moves with `p`), and makes the derivatives of `μ` and of its output
    /// consistent.
    pub(crate) fn finish_adjoint2_jump<'a, LS, Eqn, Solver>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint2_eqn: &mut Adjoint2Equations<'a, Eqn, Solver>,
        event: &RootEvent2<V>,
        (t, y): (V::T, &V),
        jump: AdjointJump<Eqn::M, LS>,
        (da, mut w, mut ddq): (V, V, V),
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = V::T, V = V, C = V::C> + 'a,
        Solver: OdeSolverMethod<'a, Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        let eqn = &problem.eqn;
        let AdjointJump {
            projection,
            nu,
            alpha,
        } = jump;
        let algebraic = projection.algebraic_indices();
        let (ldot, qdot) =
            first_order_adjoint_rhs(eqn, algebraic, t, y, self.s, problem.integrate_out);

        // all the values in the lanes of μ
        let lanes = adjoint2_eqn.lanes();
        let v = lanes.directions();
        let (ldot, qdot) = (lanes.lambda_lanes(&ldot), lanes.lambda_lanes(&qdot));
        let alpha = lanes.lambda_lanes(&alpha);
        let nu = nu.map(|nu| lanes.lambda_lanes(&nu));

        // RootEvent2::new has checked that there is a root function
        let root = eqn.root().expect("a root operator");
        let dalpha = event.alpha_derivative(&root, (t, y, v), &da, &alpha);
        event.add_root_terms(
            &root,
            (t, y, v),
            (&alpha, &dalpha),
            (&ldot, &qdot),
            (&mut w, &mut ddq),
        );

        let mut scratch = projection.scratch(lanes.context().clone());
        self.sg2.add_assign(&ddq);
        projection.project_add2(
            &mut scratch,
            &mut w,
            nu.as_ref(),
            (&event.xi, v, Some(&event.tau)),
            self.s2,
            self.sg2,
            &eqn.rhs(),
            y,
            t,
        )?;
        self.set_consistent_augmented2::<LS, _, _>(problem, adjoint2_eqn)
    }
}

impl<'a, M, Eqn, LS, Solver> Adjoint2OdeSolverMethod<'a, Eqn, Solver>
    for Bdf<'a, Eqn, LS, M, AdjointEquations<'a, Eqn, Solver>, Adjoint2Equations<'a, Eqn, Solver>>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint + 'a,
    Solver: OdeSolverMethod<'a, Eqn>,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
    LS: LinearSolver<Eqn::M>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T>,
{
    fn adjoint2_eqn(&self) -> &Adjoint2Equations<'a, Eqn, Solver> {
        self.augmented2_eqn().unwrap()
    }
    fn state_and_adjoint_eqns_mut(
        &mut self,
    ) -> (
        StateRefMut<'_, Eqn::V>,
        &mut AdjointEquations<'a, Eqn, Solver>,
        &mut Adjoint2Equations<'a, Eqn, Solver>,
    ) {
        self.state_and_augmented_eqns_mut().unwrap()
    }
}

impl<'a, M, Eqn, LS, Solver> Adjoint2OdeSolverMethod<'a, Eqn, Solver>
    for Sdirk<'a, Eqn, LS, M, AdjointEquations<'a, Eqn, Solver>, Adjoint2Equations<'a, Eqn, Solver>>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint + 'a,
    Solver: OdeSolverMethod<'a, Eqn>,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    fn adjoint2_eqn(&self) -> &Adjoint2Equations<'a, Eqn, Solver> {
        self.augmented2_eqn().unwrap()
    }
    fn state_and_adjoint_eqns_mut(
        &mut self,
    ) -> (
        StateRefMut<'_, Eqn::V>,
        &mut AdjointEquations<'a, Eqn, Solver>,
        &mut Adjoint2Equations<'a, Eqn, Solver>,
    ) {
        self.state_and_augmented_eqns_mut().unwrap()
    }
}

impl<'a, M, Eqn, Solver> Adjoint2OdeSolverMethod<'a, Eqn, Solver>
    for ExplicitRk<
        'a,
        Eqn,
        M,
        AdjointEquations<'a, Eqn, Solver>,
        Adjoint2Equations<'a, Eqn, Solver>,
    >
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint + 'a,
    Solver: OdeSolverMethod<'a, Eqn>,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
{
    fn adjoint2_eqn(&self) -> &Adjoint2Equations<'a, Eqn, Solver> {
        self.augmented2_eqn().unwrap()
    }
    fn state_and_adjoint_eqns_mut(
        &mut self,
    ) -> (
        StateRefMut<'_, Eqn::V>,
        &mut AdjointEquations<'a, Eqn, Solver>,
        &mut Adjoint2Equations<'a, Eqn, Solver>,
    ) {
        self.state_and_augmented_eqns_mut().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        matrix::MatrixRef,
        ode_equations::test_models::{
            ad_test_model::ad_test_problem,
            hessian_models::{
                model_problem, HessModel, Logistic, LogisticDaeReset, LogisticDaeRoot,
                LogisticReset, LogisticResetFd, LogisticResetMass, LogisticResetQuad, LogisticRoot,
                ModelEqn, NoReset, Robertson,
            },
        },
        Adjoint2OdeSolverMethod, AdjointOdeSolverMethod, Context, DefaultDenseMatrix,
        DefaultSolver, DenseMatrix, Matrix, NalgebraMat, OdeEquations,
        OdeEquationsImplicitSecondOrderAdjoint, OdeSolverMethod, OdeSolverProblem, OdeSolverState,
        Sensitivities2OdeSolverMethod, SensitivitiesOdeSolverMethod, Vector, VectorRef, VectorView,
    };

    type M = NalgebraMat<f64>;
    type LogisticEqn = crate::ode_equations::test_models::hessian_models::ModelEqn<Logistic, M>;
    type DenseM = <<M as crate::MatrixCommon>::V as DefaultDenseMatrix>::M;
    type Dense<Eqn> = <<Eqn as crate::Op>::V as DefaultDenseMatrix>::M;
    type Ls<Eqn> = <<Eqn as crate::Op>::M as DefaultSolver>::LS;

    /// The losses of the tests: `L_i = sum_j (w_ij . g_j + 0.5 g_j^T C_i g_j)`, with
    /// `w_ij = 1 + 0.1 (i + j + r)` (row `r`) and `C_i = (1 + i) (I + 0.2 (1 - I))`.
    struct Loss {
        nloss: usize,
        nout: usize,
        /// the scale of `C_i` (0 for a linear loss)
        curvature: f64,
    }

    impl Loss {
        fn w(&self, i: usize, j: usize, r: usize) -> f64 {
            1.0 + 0.1 * (i + j + r) as f64
        }
        fn c(&self, i: usize, r: usize, c: usize) -> f64 {
            self.curvature * (1.0 + i as f64) * if r == c { 1.0 } else { 0.2 }
        }
        /// `dL_i/dg_j`, with `g[j][r]` the outputs
        fn dgdu(&self, i: usize, j: usize, g: &[Vec<f64>]) -> Vec<f64> {
            (0..self.nout)
                .map(|r| {
                    self.w(i, j, r)
                        + (0..self.nout)
                            .map(|c| self.c(i, r, c) * g[j][c])
                            .sum::<f64>()
                })
                .collect()
        }
        fn dgdu_eval<Eqn: OdeEquations<T = f64>>(
            &self,
            g: &[Vec<f64>],
            ctx: &Eqn::C,
        ) -> Vec<Dense<Eqn>>
        where
            Eqn::V: DefaultDenseMatrix<T = f64, C = Eqn::C>,
        {
            (0..self.nloss)
                .map(|i| {
                    let mut m = Dense::<Eqn>::zeros(self.nout, g.len(), ctx.clone());
                    for j in 0..g.len() {
                        for (r, v) in self.dgdu(i, j, g).into_iter().enumerate() {
                            m.set_index(r, j, v);
                        }
                    }
                    m
                })
                .collect()
        }
        fn d2gdu2_eval<Eqn: OdeEquations<T = f64>>(
            &self,
            nt: usize,
            ctx: &Eqn::C,
        ) -> Vec<Dense<Eqn>>
        where
            Eqn::V: DefaultDenseMatrix<T = f64, C = Eqn::C>,
        {
            let n = self.nout;
            (0..self.nloss)
                .map(|i| {
                    let mut m = Dense::<Eqn>::zeros(n, n * nt, ctx.clone());
                    for j in 0..nt {
                        for r in 0..n {
                            for c in 0..n {
                                m.set_index(r, j * n + c, self.c(i, r, c));
                            }
                        }
                    }
                    m
                })
                .collect()
        }
    }

    /// The columns of a dense matrix: `[time][row]`
    fn cols<D: DenseMatrix<T = f64>>(m: &D) -> Vec<Vec<f64>> {
        (0..m.ncols())
            .map(|i| m.column(i).into_owned().clone_as_vec())
            .collect()
    }

    fn lanes<V: Vector<T = f64>>(v: &V) -> Vec<Vec<f64>> {
        (0..v.context().nbatch())
            .map(|b| v.get_batch(b).into_owned().clone_as_vec())
            .collect()
    }

    /// The gradients `[i][l]` and the Hessians `[i][k][l]` of the losses, from the second-order
    /// forward sensitivities (BDF) of all the pairs of directions.
    fn reference<Eqn>(
        problem: &mut OdeSolverProblem<Eqn>,
        t_eval: &[f64],
        loss: &Loss,
    ) -> (Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>)
    where
        Eqn: crate::OdeEquationsImplicitHessian<T = f64>,
        Eqn::M: DefaultSolver,
        Eqn::V: DefaultDenseMatrix<T = f64, C = Eqn::C>,
        for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
        for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
    {
        let k = problem.nsens_directions();
        problem.sens_pairs = Some((0..k).flat_map(|a| (0..k).map(move |b| (a, b))).collect());
        let mut solver = problem.bdf_sens2::<Ls<Eqn>>().unwrap();
        let (ys, sens, sens2, _) = solver
            .solve_dense_second_order_sensitivities(t_eval)
            .unwrap();
        drop(solver);
        problem.sens_pairs = None;
        let (g, sens) = (cols(&ys), sens.iter().map(cols).collect::<Vec<_>>());
        let sens2 = sens2.iter().map(cols).collect::<Vec<_>>();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let grad = (0..loss.nloss)
            .map(|i| {
                (0..k)
                    .map(|l| {
                        (0..t_eval.len())
                            .map(|j| dot(&loss.dgdu(i, j, &g), &sens[l][j]))
                            .sum()
                    })
                    .collect()
            })
            .collect();
        let hess = (0..loss.nloss)
            .map(|i| {
                (0..k)
                    .map(|a| {
                        (0..k)
                            .map(|b| {
                                (0..t_eval.len())
                                    .map(|j| {
                                        let cs: Vec<f64> = (0..loss.nout)
                                            .map(|r| {
                                                (0..loss.nout)
                                                    .map(|c| loss.c(i, r, c) * sens[a][j][c])
                                                    .sum()
                                            })
                                            .collect();
                                        dot(&loss.dgdu(i, j, &g), &sens2[a * k + b][j])
                                            + dot(&sens[b][j], &cs)
                                    })
                                    .sum()
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        (grad, hess)
    }

    /// The result of a backward pass: the gradients `[i][l]`, and `H_i v_k` as `[i][k][l]`.
    struct Pass {
        grad: Vec<Vec<f64>>,
        hess: Vec<Vec<Vec<f64>>>,
    }

    fn backward<'a, Eqn, F, B>(
        name: &str,
        solver: B,
        t_eval: &[f64],
        dgdu: &[Dense<Eqn>],
        d2: &[Dense<Eqn>],
        k: usize,
    ) -> Pass
    where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64> + 'a,
        Eqn::M: DefaultSolver,
        Eqn::V: DefaultDenseMatrix<T = f64>,
        F: OdeSolverMethod<'a, Eqn>,
        B: Adjoint2OdeSolverMethod<'a, Eqn, F>,
    {
        let dgdu: Vec<_> = dgdu.iter().collect();
        let d2: Vec<_> = d2.iter().collect();
        let (state, _) = solver
            .solve_adjoint2_backwards_pass(t_eval, &dgdu, &d2)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let (sg, sg2) = (lanes(state.as_ref().sg), lanes(state.as_ref().sg2));
        Pass {
            hess: sg2.chunks(k).map(<[Vec<f64>]>::to_vec).collect(),
            grad: sg,
        }
    }

    /// Run the backward pass of each solver (the explicit one only with no mass matrix), after a
    /// forward BDF solve with the sensitivities.
    fn passes<Eqn>(
        problem: &OdeSolverProblem<Eqn>,
        t_eval: &[f64],
        loss: Option<&Loss>,
        max_steps: Option<usize>,
        explicit: bool,
    ) -> Vec<(&'static str, Pass)>
    where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64>,
        Eqn::M: DefaultSolver,
        Eqn::V: DefaultDenseMatrix<T = f64, C = Eqn::C>,
        for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
        for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
    {
        let k = problem.nsens_directions();
        let ctx = problem.context().clone();
        let forward = || {
            let mut solver = problem.bdf_sens::<Ls<Eqn>>().unwrap();
            let (path, ys, _) = solver
                .solve_dense_with_sens_checkpointing(t_eval, max_steps)
                .unwrap();
            (path, cols(&ys), solver)
        };
        let (_, g, _) = forward();
        // with no loss, the loss is the integral of the output
        let (dgdu, d2, nloss) = match loss {
            Some(loss) => (
                loss.dgdu_eval::<Eqn>(&g, &ctx),
                loss.d2gdu2_eval::<Eqn>(t_eval.len(), &ctx),
                Some(loss.nloss),
            ),
            None => (vec![], vec![], None),
        };
        // the builders give different solver types, so a macro runs each one
        let mut ret = Vec::new();
        macro_rules! run {
            ($name:literal, $builder:ident $(::<$($ty:ty),*>)?) => {{
                let (path, _, solver) = forward();
                let adjoint = problem
                    .$builder $(::<$($ty),*>)? (path, Some(solver), nloss)
                    .unwrap();
                ret.push(($name, backward($name, adjoint, t_eval, &dgdu, &d2, k)));
            }};
        }
        run!("bdf", bdf_solver_adjoint2::<Ls<Eqn>, _>);
        run!("esdirk34", esdirk34_solver_adjoint2::<Ls<Eqn>, _>);
        run!("tr_bdf2", tr_bdf2_solver_adjoint2::<Ls<Eqn>, _>);
        if explicit && problem.eqn.mass().is_none() {
            run!("tsit45", tsit45_solver_adjoint2);
        }
        ret
    }

    /// The directions `v_k` of the problem: the seed, or the unit vectors.
    fn directions<Eqn>(problem: &OdeSolverProblem<Eqn>) -> Vec<Vec<f64>>
    where
        Eqn: OdeEquations<T = f64>,
    {
        let np = problem.eqn.nparams();
        match problem.sens_seed.as_ref() {
            Some(seed) => lanes(seed),
            None => (0..np)
                .map(|k| (0..np).map(|l| if l == k { 1.0 } else { 0.0 }).collect())
                .collect(),
        }
    }

    fn assert_close(name: &str, actual: &[f64], expected: &[f64], rtol: f64) {
        let size = expected.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert_eq!(actual.len(), expected.len(), "{name}");
        for (l, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= rtol * size + 1e-12,
                "{name}: entry {l}: {a} != {e} (size {size})"
            );
        }
    }

    fn assert_pass_close(name: &str, actual: &Pass, expected: &Pass, rtol: f64) {
        for i in 0..expected.grad.len() {
            let n = format!("{name}: gradient {i}");
            assert_close(&n, &actual.grad[i], &expected.grad[i], rtol);
            for k in 0..expected.hess[i].len() {
                let n = format!("{name}: H_{i} v_{k}");
                assert_close(&n, &actual.hess[i][k], &expected.hess[i][k], rtol);
            }
        }
    }

    fn check<Eqn>(
        name: &str,
        mut problem: OdeSolverProblem<Eqn>,
        t_eval: &[f64],
        nloss: usize,
        max_steps: Option<usize>,
        explicit: bool,
        rtol: f64,
    ) where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64> + crate::OdeEquationsImplicitHessian,
        Eqn::M: DefaultSolver,
        Eqn::V: DefaultDenseMatrix<T = f64, C = Eqn::C>,
        for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
        for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
    {
        let loss = Loss {
            nloss,
            nout: problem.eqn.nout(),
            curvature: 1.0,
        };
        let (grad, hess) = reference(&mut problem, t_eval, &loss);
        // the reference is in the space of the directions: v_l . ∇L_i and v_l . H_i v_k
        let directions = directions(&problem);
        let project = |x: &[f64]| -> Vec<f64> {
            directions
                .iter()
                .map(|v| v.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        };
        for (solver, mut pass) in passes(&problem, t_eval, Some(&loss), max_steps, explicit) {
            pass.grad = pass.grad.iter().map(|g| project(g)).collect();
            pass.hess = pass
                .hess
                .iter()
                .map(|h| h.iter().map(|h| project(h)).collect())
                .collect();
            assert_eq!(pass.grad.len(), nloss, "{name} {solver}");
            for i in 0..nloss {
                let n = format!("{name} {solver}: gradient {i}");
                assert_close(&n, &pass.grad[i], &grad[i], rtol);
                for (k, h) in pass.hess[i].iter().enumerate() {
                    let n = format!("{name} {solver}: H_{i} v_{k}");
                    assert_close(&n, h, &hess[i][k], rtol);
                }
            }
        }
    }

    #[test]
    fn logistic_matches_forward_second_order() {
        let p = [1.0, 2.0, 0.3];
        let problem = model_problem::<Logistic, M>(&p, 1e-10, 1e-10);
        // the gradient of the first-order pass has the same error (from the interpolation of the
        // forward solution), so this tolerance is the accuracy of the adjoint, not of `H v`
        check(
            "logistic",
            problem,
            &[0.5, 1.0, 3.0, 6.0],
            1,
            None,
            true,
            5e-5,
        );
    }

    /// Checkpoints at each step: the backward pass replays the forward solve with the
    /// sensitivities to interpolate inside a segment.
    #[test]
    fn logistic_with_replay() {
        let p = [1.0, 2.0, 0.3];
        let problem = model_problem::<Logistic, M>(&p, 1e-10, 1e-10);
        check(
            "logistic replay",
            problem,
            &[0.5, 1.0, 3.0, 6.0],
            1,
            Some(2),
            true,
            2e-5,
        );
    }

    /// Two directions from a seed, which are not unit vectors.
    #[test]
    fn logistic_with_seed() {
        let p = [1.0, 2.0, 0.3];
        let mut problem = model_problem::<Logistic, M>(&p, 1e-10, 1e-10);
        let ctx = problem.context().clone_with_nbatch(2).unwrap();
        let seed = vec![1.0, -0.5, 0.2, 0.3, 0.7, -1.1];
        problem.sens_seed = Some(<M as crate::MatrixCommon>::V::from_vec(seed, ctx));
        check(
            "logistic seed",
            problem,
            &[0.5, 1.0, 3.0, 6.0],
            1,
            None,
            true,
            2e-5,
        );
    }

    /// The output is the state (`nout > 1`), and there are two losses.
    #[test]
    fn ad_test_model_two_losses() {
        let problem = ad_test_problem::<M>([0.04, 3e2, 1.1], false, 1e-10);
        check("ad test", problem, &[0.5, 2.0, 5.0], 2, None, true, 1e-4);
    }

    /// A stiff problem with no output function, with the implicit solvers.
    #[test]
    fn robertson() {
        let p = [0.04, 1e4, 3e7];
        // (the first-order pass also takes too many steps at rtol 1e-10, atol 1e-14)
        let mut problem = model_problem::<Robertson<false>, M>(&p, 1e-8, 1e-12);
        // relative directions, so that each entry of the Hessian has the same size
        let ctx = problem.context().clone_with_nbatch(3).unwrap();
        let seed = (0..3)
            .flat_map(|k| (0..3).map(move |i| if i == k { p[k] } else { 0.0 }))
            .collect();
        problem.sens_seed = Some(<M as crate::MatrixCommon>::V::from_vec(seed, ctx));
        check(
            "robertson",
            problem,
            &[0.4, 4.0, 40.0, 400.0],
            1,
            None,
            false,
            1e-3,
        );
    }

    /// The parameters of the reset model: the resets are at t ≈ 0.605, 1.222, 1.827 and 2.438.
    const RESET_P: [f64; 3] = [2.0, 2.0, 1.0];
    /// Times between the resets, far enough from them for the central differences in `p`.
    const RESET_T_EVAL: [f64; 4] = [0.3, 0.9, 1.5, 2.1];

    /// Resets in the forward solve: compare with the forward second-order sensitivities, which
    /// apply the second-order jump at each reset.
    #[test]
    fn logistic_reset_matches_forward_second_order() {
        let problem = model_problem::<LogisticReset, M>(&RESET_P, 1e-10, 1e-10);
        check(
            "logistic reset",
            problem,
            &RESET_T_EVAL,
            1,
            None,
            true,
            5e-5,
        );
    }

    /// Resets, with checkpoints at each step: the backward pass replays the forward solve
    /// with the sensitivities inside each segment.
    #[test]
    fn logistic_reset_with_replay() {
        let problem = model_problem::<LogisticReset, M>(&RESET_P, 1e-10, 1e-10);
        check(
            "logistic reset replay",
            problem,
            &RESET_T_EVAL,
            1,
            Some(2),
            true,
            5e-5,
        );
    }

    /// Resets with two directions from a seed, and two losses.
    #[test]
    fn logistic_reset_with_seed_and_two_losses() {
        let mut problem = model_problem::<LogisticReset, M>(&RESET_P, 1e-10, 1e-10);
        let ctx = problem.context().clone_with_nbatch(2).unwrap();
        let seed = vec![1.0, -0.5, 0.2, 0.3, 0.7, -1.1];
        problem.sens_seed = Some(<M as crate::MatrixCommon>::V::from_vec(seed, ctx));
        check(
            "logistic reset seed",
            problem,
            &RESET_T_EVAL,
            2,
            None,
            true,
            5e-5,
        );
    }

    /// Resets, with the finite-difference time-mixed second derivatives of the root and the
    /// reset.
    #[test]
    fn logistic_reset_fd_time_derivatives() {
        let problem = model_problem::<LogisticResetFd, M>(&RESET_P, 1e-10, 1e-10);
        check(
            "logistic reset fd",
            problem,
            &RESET_T_EVAL,
            1,
            None,
            false,
            1e-4,
        );
    }

    /// The gradients `[i][l]` of the first-order pass for the model `D` at `p`, with the loss
    /// (or with no loss, the integral of the output).
    fn model_gradient<D: HessModel>(
        p: &[f64],
        t_eval: &[f64],
        loss: Option<&Loss>,
        integrate_out: bool,
    ) -> Vec<Vec<f64>> {
        first_order_gradient::<D>(p, t_eval, loss, integrate_out, Some(1), false)
    }

    /// As [model_gradient], with checkpoints after `max_steps` steps, and the backward pass of
    /// BDF or (if `explicit`) of tsit45.
    fn first_order_gradient<D: HessModel>(
        p: &[f64],
        t_eval: &[f64],
        loss: Option<&Loss>,
        integrate_out: bool,
        max_steps: Option<usize>,
        explicit: bool,
    ) -> Vec<Vec<f64>> {
        use crate::AdjointOdeSolverMethod;
        type E<D> = ModelEqn<D, M>;
        let mut problem = model_problem::<D, M>(p, 1e-10, 1e-10);
        problem.integrate_out = integrate_out;
        let mut solver = problem.bdf::<Ls<E<D>>>().unwrap();
        let (path, ys, _) = solver
            .solve_dense_with_checkpointing(t_eval, max_steps)
            .unwrap();
        let ctx = *problem.context();
        let dgdu = loss.map_or(vec![], |loss| loss.dgdu_eval::<E<D>>(&cols(&ys), &ctx));
        let nloss = loss.map(|loss| loss.nloss);
        let dgdu: Vec<_> = dgdu.iter().collect();
        if explicit {
            let adjoint = problem
                .tsit45_solver_adjoint(path, Some(solver), nloss)
                .unwrap();
            let state = adjoint
                .solve_adjoint_backwards_pass(t_eval, &dgdu)
                .unwrap()
                .0;
            lanes(state.as_ref().sg)
        } else {
            let adjoint = problem
                .bdf_solver_adjoint::<Ls<E<D>>, _>(path, Some(solver), nloss)
                .unwrap();
            let state = adjoint
                .solve_adjoint_backwards_pass(t_eval, &dgdu)
                .unwrap()
                .0;
            lanes(state.as_ref().sg)
        }
    }

    /// The first-order pass with resets: the replay of the forward solve inside a segment
    /// starts from the first checkpoint after a reset, so that checkpoint must hold the BDF
    /// differences of the state after the reset (not those of the state before it). With the
    /// replay, the gradients must agree with those with no replay.
    #[test]
    fn first_order_reset_replay_matches_no_replay() {
        let loss = Loss {
            nloss: 1,
            nout: 1,
            curvature: 1.0,
        };
        for (loss, integrate_out, t_eval) in [
            (Some(&loss), false, &RESET_T_EVAL[..]),
            (None, true, &[2.1][..]),
        ] {
            let expected = first_order_gradient::<LogisticReset>(
                &RESET_P,
                t_eval,
                loss,
                integrate_out,
                None,
                false,
            );
            for max_steps in [Some(2), Some(5), Some(20)] {
                for explicit in [false, true] {
                    let grad = first_order_gradient::<LogisticReset>(
                        &RESET_P,
                        t_eval,
                        loss,
                        integrate_out,
                        max_steps,
                        explicit,
                    );
                    let n =
                        format!("integrate_out {integrate_out} {max_steps:?} explicit {explicit}");
                    assert_close(&n, &grad[0], &expected[0], 1e-5);
                }
            }
        }
    }

    /// `H v` of the integral of the output of the model `D` at `p`, against central differences
    /// of the gradient of the first-order pass.
    fn check_integrate_out_fd<D: HessModel>(name: &str, p: &[f64], t: &[f64], rtol: f64) {
        let mut problem = model_problem::<D, M>(p, 1e-10, 1e-10);
        problem.integrate_out = true;
        let pass = passes(&problem, t, None, Some(1), true);
        for k in 0..p.len() {
            let h = 1e-4 * p[k];
            let shift = |s: f64| {
                let mut q = p.to_vec();
                q[k] += s * h;
                model_gradient::<D>(&q, t, None, true)
            };
            let (gp, gm) = (shift(1.0), shift(-1.0));
            let fd: Vec<f64> = (0..p.len())
                .map(|l| (gp[0][l] - gm[0][l]) / (2.0 * h))
                .collect();
            for (solver, pass) in &pass {
                let n = format!("{name} {solver}: H v_{k}");
                assert_close(&n, &pass.hess[0][k], &fd, rtol);
            }
        }
    }

    /// The integral of the output: `H v` against central differences of the gradient of the
    /// first-order pass.
    #[test]
    fn logistic_integrate_out_matches_finite_differences() {
        check_integrate_out_fd::<Logistic>("integrate_out", &[1.0, 2.0, 0.3], &[6.0], 1e-4);
    }

    /// The integral of the output with resets (the running-cost terms of the jump), against
    /// the forward second-order sensitivities of [LogisticResetQuad], which has the integral as
    /// a state. (Central differences of the first-order gradient are not accurate enough here.)
    #[test]
    fn logistic_reset_integrate_out_matches_quadrature_state() {
        let t = [2.1];
        let loss = Loss {
            nloss: 1,
            nout: 1,
            curvature: 0.0,
        };
        // with `curvature = 0` and one time, the loss is the output `z(t)`
        let mut quad = model_problem::<LogisticResetQuad, M>(&RESET_P, 1e-10, 1e-10);
        let (grad, hess) = reference(&mut quad, &t, &loss);
        let expected = Pass { grad, hess };
        let mut problem = model_problem::<LogisticReset, M>(&RESET_P, 1e-10, 1e-10);
        problem.integrate_out = true;
        for max_steps in [None, Some(2)] {
            for (solver, pass) in passes(&problem, &t, None, max_steps, true) {
                let n = format!("reset integrate_out {solver} {max_steps:?}");
                assert_pass_close(&n, &pass, &expected, 1e-5);
            }
        }
    }

    /// Resets in a model with two states, one of them not changed by the reset.
    #[test]
    fn logistic_reset_quad_matches_forward_second_order() {
        let problem = model_problem::<LogisticResetQuad, M>(&RESET_P, 1e-10, 1e-10);
        check(
            "logistic reset quad",
            problem,
            &RESET_T_EVAL,
            2,
            None,
            true,
            5e-5,
        );
    }

    /// The integral of the output and data: the loss is the sum of the two, so `H v` is the sum
    /// of `H v` of each part (with the same linear data term: with the integral, the outputs of
    /// the forward solve are the integrals, so a data term that depends on them is not a function
    /// of the outputs at the times).
    #[test]
    fn logistic_integrate_out_with_data_is_the_sum() {
        check_integral_with_data::<Logistic>(
            "integrate_out with data",
            &[1.0, 2.0, 0.3],
            &[0.5, 1.0, 3.0, 6.0],
            Some(1),
        );
    }

    /// There is one loss more than the outputs: it has no integral, so it is only its data.
    fn check_integral_with_data<D: HessModel>(
        name: &str,
        p: &[f64],
        t_eval: &[f64],
        max_steps: Option<usize>,
    ) {
        let mut problem = model_problem::<D, M>(p, 1e-10, 1e-10);
        let nout = crate::Op::nout(&problem.eqn);
        let loss = Loss {
            nloss: nout + 1,
            nout,
            curvature: 0.0,
        };
        let data = passes(&problem, t_eval, Some(&loss), max_steps, true);
        problem.integrate_out = true;
        let integral = passes(&problem, &t_eval[t_eval.len() - 1..], None, max_steps, true);
        let both = passes(&problem, t_eval, Some(&loss), max_steps, true);
        let add = |a: &mut Vec<f64>, b: &Vec<f64>| a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        for (((solver, both), (_, mut sum)), (_, integral)) in both.iter().zip(data).zip(&integral)
        {
            assert_eq!((sum.grad.len(), integral.grad.len()), (nout + 1, nout));
            for (a, b) in sum.grad.iter_mut().zip(&integral.grad) {
                add(a, b);
            }
            for (a, b) in sum.hess.iter_mut().zip(&integral.hess) {
                a.iter_mut().zip(b).for_each(|(a, b)| add(a, b));
            }
            assert_pass_close(&format!("{name} {solver}"), both, &sum, 1e-5);
        }
    }

    /// Two batches with different seeds and two losses: each lane `(b, i, k)` of the batched
    /// pass is the pass of batch `b` alone.
    fn check_batched_with_seed_and_two_losses<D: HessModel>(p: &[f64], t_eval: &[f64]) {
        use crate::VectorViewMut;
        // two directions for each of two batches: `[batch][direction][param]`
        let seed = [
            [[1.0, -0.5, 0.2], [0.3, 0.7, -1.1]],
            [[0.2, 0.1, 0.0], [-1.0, 0.0, 1.0]],
        ];
        let loss = Loss {
            nloss: 2,
            nout: 1,
            curvature: 1.0,
        };
        let (nb, nk, nt) = (2, 2, t_eval.len());
        type V = <M as crate::MatrixCommon>::V;

        let mut problem = crate::ode_equations::test_models::hessian_models::model_problem_batched::<
            D,
            M,
        >(p, 1e-10, 1e-10, nb);
        let ctx = *problem.context();
        let seed_ctx = ctx.clone_with_nbatch(nb * nk).unwrap();
        problem.sens_seed = Some(V::from_vec(
            seed.as_flattened().as_flattened().to_vec(),
            seed_ctx,
        ));
        let mut solver = problem.bdf_sens::<Ls<ModelEqn<D, M>>>().unwrap();
        let (path, ys, _) = solver
            .solve_dense_with_sens_checkpointing(t_eval, None)
            .unwrap();
        // the batches have the same parameters, so the same outputs: take those of batch 0
        let g: Vec<Vec<f64>> = cols(&ys).iter().map(|c| vec![c[0]]).collect();
        // one value for each batch in each column
        let batched = |f: &dyn Fn(usize) -> f64| {
            let mut m = DenseM::zeros(1, nt, ctx);
            for j in 0..nt {
                m.column_mut(j).copy_from(&V::from_vec(vec![f(j); nb], ctx));
            }
            m
        };
        let dgdu: Vec<_> = (0..2)
            .map(|i| batched(&|j| loss.dgdu(i, j, &g)[0]))
            .collect();
        let d2: Vec<_> = (0..2).map(|i| batched(&|_| loss.c(i, 0, 0))).collect();
        let adjoint = problem
            .bdf_solver_adjoint2::<Ls<ModelEqn<D, M>>, _>(path, Some(solver), Some(2))
            .unwrap();
        let pass = backward("bdf", adjoint, t_eval, &dgdu, &d2, nk);
        // lane `b * 2 + i` of the gradients, and lane `(b * 2 + i) * K + k` of `H v`
        assert_eq!(pass.grad.len(), nb * 2);
        for (b, seed) in seed.iter().enumerate() {
            let mut single = model_problem::<D, M>(p, 1e-10, 1e-10);
            let seed_ctx = single.context().clone_with_nbatch(nk).unwrap();
            single.sens_seed = Some(V::from_vec(seed.as_flattened().to_vec(), seed_ctx));
            let (_, one) = passes(&single, t_eval, Some(&loss), None, false).remove(0);
            for i in 0..2 {
                let n = format!("batch {b}: gradient {i}");
                assert_close(&n, &pass.grad[b * 2 + i], &one.grad[i], 1e-6);
                for k in 0..nk {
                    let n = format!("batch {b}: H_{i} v_{k}");
                    assert_close(&n, &pass.hess[b * 2 + i][k], &one.hess[i][k], 1e-6);
                }
            }
        }
    }

    #[test]
    fn batched_with_seed_and_two_losses() {
        check_batched_with_seed_and_two_losses::<Logistic>(&[1.0, 2.0, 0.3], &[0.5, 1.0, 3.0, 6.0]);
    }

    /// As [batched_with_seed_and_two_losses], with resets.
    #[test]
    fn batched_reset_with_seed_and_two_losses() {
        check_batched_with_seed_and_two_losses::<LogisticReset>(&RESET_P, &RESET_T_EVAL);
    }

    /// A stiff DAE with an algebraic state and no output function: the data jumps move the
    /// jumps of `Mᵀλ` and `Mᵀμ` onto the differential states (with the impulse `ν` on `λ_a`).
    #[test]
    fn robertson_dae() {
        let p = [0.04, 1e4, 3e7];
        // (at rtol 1e-8, atol 1e-12 the first-order pass of the DAE also takes too many steps)
        let mut problem = model_problem::<Robertson<true>, M>(&p, 1e-6, 1e-10);
        let ctx = problem.context().clone_with_nbatch(3).unwrap();
        let seed = (0..3)
            .flat_map(|k| (0..3).map(move |i| if i == k { p[k] } else { 0.0 }))
            .collect();
        problem.sens_seed = Some(<M as crate::MatrixCommon>::V::from_vec(seed, ctx));
        check(
            "robertson dae",
            problem,
            &[0.4, 4.0, 40.0, 400.0],
            1,
            None,
            false,
            1e-3,
        );
    }

    /// Resets with a mass matrix (and no algebraic states).
    #[test]
    fn logistic_reset_mass_matches_forward_second_order() {
        let problem = model_problem::<LogisticResetMass, M>(&RESET_P, 1e-10, 1e-10);
        check(
            "logistic reset mass",
            problem,
            &RESET_T_EVAL,
            1,
            None,
            false,
            5e-5,
        );
    }

    /// Resets in a DAE whose root and reset depend on the algebraic state, with a loss on both
    /// states (so `ν` is not zero at the data and at the resets), and two losses.
    #[test]
    fn logistic_dae_reset_matches_forward_second_order() {
        let problem = model_problem::<LogisticDaeReset, M>(&RESET_P, 1e-10, 1e-10);
        check(
            "logistic dae reset",
            problem,
            &RESET_T_EVAL,
            2,
            None,
            false,
            1e-4,
        );
    }

    /// As [logistic_dae_reset_matches_forward_second_order], with checkpoints at each step.
    #[test]
    fn logistic_dae_reset_with_replay() {
        let problem = model_problem::<LogisticDaeReset, M>(&RESET_P, 1e-10, 1e-10);
        check(
            "logistic dae reset replay",
            problem,
            &RESET_T_EVAL,
            1,
            Some(2),
            false,
            1e-4,
        );
    }

    /// The integral of the output with resets and a mass matrix: [LogisticResetMass] has the
    /// solution and the output of [LogisticReset], so the gradients and `H v` must be the same.
    #[test]
    fn logistic_reset_mass_integrate_out_matches_no_mass() {
        let t = [2.1];
        let mut expected = model_problem::<LogisticReset, M>(&RESET_P, 1e-10, 1e-10);
        expected.integrate_out = true;
        let expected = passes(&expected, &t, None, None, false).remove(0).1;
        let mut problem = model_problem::<LogisticResetMass, M>(&RESET_P, 1e-10, 1e-10);
        problem.integrate_out = true;
        for max_steps in [None, Some(2)] {
            for (solver, pass) in passes(&problem, &t, None, max_steps, false) {
                let n = format!("reset mass integrate_out {solver} {max_steps:?}");
                assert_pass_close(&n, &pass, &expected, 1e-5);
            }
        }
    }

    /// The integral of the states of a DAE with resets: `H v` against central differences of
    /// the gradient of the first-order pass.
    #[test]
    fn logistic_dae_reset_integrate_out_matches_finite_differences() {
        check_integrate_out_fd::<LogisticDaeReset>(
            "dae reset integrate_out",
            &RESET_P,
            &[2.1],
            1e-3,
        );
    }

    /// Times for a solve that stops at the root (`τ ≈ 0.605` with [RESET_P]): the last time is
    /// after the root, so it is the stop column.
    const STOP_T_EVAL: [f64; 3] = [0.2, 0.4, 2.0];

    /// A solve that stops at a root, with data at the stop: compare with the forward second-order
    /// sensitivities, whose stop column includes the change of the stop time.
    fn check_stop<D: HessModel>(name: &str, nloss: usize, max_steps: Option<usize>, rtol: f64) {
        let problem = model_problem::<NoReset<D>, M>(&RESET_P, 1e-10, 1e-10);
        check(name, problem, &STOP_T_EVAL, nloss, max_steps, true, rtol);
    }

    #[test]
    fn stop_matches_forward_second_order() {
        check_stop::<LogisticReset>("stop", 1, None, 5e-5);
        check_stop::<LogisticReset>("stop replay", 1, Some(2), 5e-5);
        check_stop::<LogisticResetFd>("stop fd", 1, None, 1e-4);
        check_stop::<LogisticResetQuad>("stop quad", 2, None, 5e-5);
    }

    #[test]
    fn stop_with_mass_matches_forward_second_order() {
        check_stop::<LogisticResetMass>("stop mass", 1, None, 5e-5);
        check_stop::<LogisticDaeReset>("stop dae", 2, None, 1e-4);
        check_stop::<LogisticDaeReset>("stop dae replay", 1, Some(2), 1e-4);
    }

    #[test]
    fn stop_with_seed_and_two_losses() {
        let mut problem = model_problem::<LogisticRoot, M>(&RESET_P, 1e-10, 1e-10);
        let ctx = problem.context().clone_with_nbatch(2).unwrap();
        let seed = vec![1.0, -0.5, 0.2, 0.3, 0.7, -1.1];
        problem.sens_seed = Some(<M as crate::MatrixCommon>::V::from_vec(seed, ctx));
        check("stop seed", problem, &STOP_T_EVAL, 2, None, true, 5e-5);
    }

    #[test]
    fn batched_stop_with_seed_and_two_losses() {
        check_batched_with_seed_and_two_losses::<LogisticRoot>(&RESET_P, &STOP_T_EVAL);
    }

    /// The integral of the output up to the stop, against the model with the integral as a state.
    #[test]
    fn stop_integrate_out_matches_quadrature_state() {
        let t = [2.0];
        let loss = Loss {
            nloss: 1,
            nout: 1,
            curvature: 0.0,
        };
        let mut quad = model_problem::<NoReset<LogisticResetQuad>, M>(&RESET_P, 1e-10, 1e-10);
        let (grad, hess) = reference(&mut quad, &t, &loss);
        let expected = Pass { grad, hess };
        let mut problem = model_problem::<LogisticRoot, M>(&RESET_P, 1e-10, 1e-10);
        problem.integrate_out = true;
        for (solver, pass) in passes(&problem, &t, None, None, true) {
            assert_pass_close(&format!("stop integral {solver}"), &pass, &expected, 1e-5);
        }
        let mut problem = model_problem::<NoReset<LogisticResetMass>, M>(&RESET_P, 1e-10, 1e-10);
        problem.integrate_out = true;
        for (solver, pass) in passes(&problem, &t, None, None, false) {
            let n = format!("stop mass integral {solver}");
            assert_pass_close(&n, &pass, &expected, 1e-5);
        }
    }

    #[test]
    fn stop_dae_integrate_out_matches_finite_differences() {
        check_integrate_out_fd::<LogisticDaeRoot>("stop dae integral", &RESET_P, &[2.0], 1e-3);
    }

    /// As [logistic_integrate_out_with_data_is_the_sum], for a solve with resets.
    #[test]
    fn reset_integrate_out_with_data_is_the_sum() {
        check_integral_with_data::<LogisticReset>("reset", &RESET_P, &RESET_T_EVAL, None);
        check_integral_with_data::<LogisticDaeReset>("reset dae", &RESET_P, &RESET_T_EVAL, None);
    }

    /// As [logistic_integrate_out_with_data_is_the_sum], for a solve that stops at a root.
    #[test]
    fn stop_integrate_out_with_data_is_the_sum() {
        check_integral_with_data::<LogisticRoot>("stop", &RESET_P, &STOP_T_EVAL, None);
        check_integral_with_data::<LogisticDaeRoot>("stop dae", &RESET_P, &STOP_T_EVAL, None);
    }

    /// The backward pass of BDF for a forward solve to the times `forward_t_eval`, with data at
    /// `t_eval` (which can have more or fewer times).
    fn stop_pass(forward_t_eval: &[f64], t_eval: &[f64], loss: &Loss, g: &[Vec<f64>]) -> Pass {
        type E = ModelEqn<LogisticRoot, M>;
        let problem = model_problem::<LogisticRoot, M>(&RESET_P, 1e-10, 1e-10);
        let ctx = *problem.context();
        let mut solver = problem.bdf_sens::<Ls<E>>().unwrap();
        let (path, _, _) = solver
            .solve_dense_with_sens_checkpointing(forward_t_eval, None)
            .unwrap();
        let dgdu = loss.dgdu_eval::<E>(g, &ctx);
        let d2 = loss.d2gdu2_eval::<E>(t_eval.len(), &ctx);
        let adjoint = problem
            .bdf_solver_adjoint2::<Ls<E>, _>(path, Some(solver), Some(1))
            .unwrap();
        backward("bdf", adjoint, t_eval, &dgdu, &d2, 3)
    }

    /// With all the data before the stop, there is no correction: the result is that of a solve
    /// which ends at the last data time.
    #[test]
    fn stop_with_data_before_it() {
        let loss = Loss {
            nloss: 1,
            nout: 1,
            curvature: 1.0,
        };
        let g = [vec![1.1], vec![1.3]];
        let before = &STOP_T_EVAL[..2];
        let pass = stop_pass(&STOP_T_EVAL, before, &loss, &g);
        let expected = stop_pass(before, before, &loss, &g);
        // the steps of the two forward solves are different, so this is the accuracy of the
        // interpolation of the forward solution
        assert_pass_close("data before the stop", &pass, &expected, 1e-4);
    }

    /// The data after the stop column is not used, also not for the scale of the adjoint `atol`.
    #[test]
    fn stop_with_data_after_stop_column() {
        let loss = Loss {
            nloss: 1,
            nout: 1,
            curvature: 1.0,
        };
        let g = [vec![1.1], vec![1.3], vec![1.6], vec![1e6]];
        let expected = stop_pass(&STOP_T_EVAL, &STOP_T_EVAL, &loss, &g[..3]);
        let pass = stop_pass(&STOP_T_EVAL, &[0.2, 0.4, 2.0, 3.0], &loss, &g);
        assert_pass_close("data after the stop column", &pass, &expected, 1e-12);
    }

    /// The dense solve with the checkpoints of the sensitivities writes the stop column, and
    /// removes the columns after it, as the dense solve with no checkpoints.
    #[test]
    fn dense_with_sens_checkpointing_writes_stop_column() {
        type E = ModelEqn<LogisticRoot, M>;
        let problem = model_problem::<LogisticRoot, M>(&RESET_P, 1e-8, 1e-8);
        let t_eval = [0.2, 0.4, 2.0, 3.0];
        let mut solver = problem.bdf_sens::<Ls<E>>().unwrap();
        let (expected, _) = solver.solve_dense(&t_eval).unwrap();
        let mut solver = problem.bdf_sens::<Ls<E>>().unwrap();
        let (_, ys, _) = solver
            .solve_dense_with_sens_checkpointing(&t_eval, None)
            .unwrap();
        assert_eq!(cols(&ys).len(), 3);
        assert_eq!(cols(&ys), cols(&expected));
    }

    /// A grazing root (`r_y f + r_t = 0`) is an error, as for the first-order correction.
    #[test]
    fn grazing_stop_is_an_error() {
        type E = ModelEqn<LogisticRoot, M>;
        let problem = model_problem::<LogisticRoot, M>(&RESET_P, 1e-8, 1e-8);
        let mut solver = problem.bdf_sens::<Ls<E>>().unwrap();
        let (path, _, _) = solver
            .solve_dense_with_sens_checkpointing(&STOP_T_EVAL, None)
            .unwrap();
        let mut fwd = solver.state_clone();
        // at y = 0: f = 0 and r_t = -r y / 10 = 0
        fwd.as_mut().y.fill(0.0);
        fwd.as_mut().dy.fill(0.0);
        let adjoint = problem
            .bdf_solver_adjoint2::<Ls<E>, _>(path, Some(solver), Some(1))
            .unwrap();
        let err = crate::ode_solver::root_event::RootEvent2::new::<Ls<E>, _>(
            &problem,
            adjoint.adjoint2_eqn().lanes(),
            0,
            &fwd.as_ref(),
            "test",
        )
        .err()
        .expect("a grazing root must fail");
        assert!(err.to_string().contains("zero"), "{err}");
    }

    /// A path that starts after the `t0` of the problem, with no reset at its start: the passes
    /// use the data exactly at the start.
    #[test]
    fn data_at_a_start_with_no_reset_is_used() {
        let problem = model_problem::<Logistic, M>(&[1.0, 2.0, 0.3], 1e-8, 1e-8);
        let mut solver = problem.tsit45_sens().unwrap();
        solver.set_stop_time(0.5).unwrap();
        while solver.step().unwrap() != crate::OdeSolverStopReason::TstopReached {}
        let start = solver.into_state();
        let y = start.as_ref().y.get_index(0);
        let t_eval = [0.5, 1.0];
        let (path, _, _) = problem
            .tsit45_solver_sens(start)
            .unwrap()
            .solve_dense_with_sens_checkpointing(&t_eval, None)
            .unwrap();
        let ctx = Default::default();
        let d2 = DenseM::zeros(1, 2, ctx);
        // λ at the start, for the weight `w` of the data at the start
        let lambda = |w: f64| {
            let dgdu = DenseM::from_vec(1, 2, vec![w, 1.0], ctx);
            let (first, _) = problem
                .tsit45_solver_adjoint(path.clone(), Some(problem.tsit45().unwrap()), None)
                .unwrap()
                .solve_adjoint_backwards_pass(&t_eval, &[&dgdu])
                .unwrap();
            let (second, _) = problem
                .tsit45_solver_adjoint2(path.clone(), Some(problem.tsit45_sens().unwrap()), None)
                .unwrap()
                .solve_adjoint2_backwards_pass(&t_eval, &[&dgdu], &[&d2])
                .unwrap();
            [
                first.as_ref().s.get_index(0),
                second.as_ref().s.get_index(0),
            ]
        };
        let (with, without) = (lambda(1.0), lambda(0.0));
        for (with, without) in with.iter().zip(&without) {
            // the output is y²
            let jump = with - without;
            assert!((jump - 2.0 * y).abs() < 1e-6, "{jump} != {}", 2.0 * y);
        }
    }

    #[test]
    fn errors() {
        type L = Ls<LogisticEqn>;
        let p = [1.0, 2.0, 0.3];
        let t_eval = [1.0, 2.0];
        let problem = model_problem::<Logistic, M>(&p, 1e-8, 1e-8);
        let ctx = *problem.context();
        let loss = Loss {
            nloss: 1,
            nout: 1,
            curvature: 1.0,
        };
        let run = |sens: bool, d2: Vec<DenseM>| {
            let mut solver = problem.bdf_sens::<L>().unwrap();
            let (path, ys, _) = if sens {
                solver
                    .solve_dense_with_sens_checkpointing(&t_eval, None)
                    .unwrap()
            } else {
                solver
                    .solve_dense_with_checkpointing(&t_eval, None)
                    .unwrap()
            };
            let dgdu = loss.dgdu_eval::<LogisticEqn>(&cols(&ys), &ctx);
            let adjoint = match problem.bdf_solver_adjoint2::<L, _>(path, Some(solver), Some(1)) {
                Ok(adjoint) => adjoint,
                Err(e) => return e.to_string(),
            };
            let (dgdu, d2): (Vec<_>, Vec<_>) = (dgdu.iter().collect(), d2.iter().collect());
            adjoint
                .solve_adjoint2_backwards_pass(&t_eval, &dgdu, &d2)
                .err()
                .expect("the pass must fail")
                .to_string()
        };
        let good = || loss.d2gdu2_eval::<LogisticEqn>(t_eval.len(), &ctx);
        let err = run(false, good());
        assert!(err.contains("forward sensitivities"), "{err}");
        let err = run(true, vec![]);
        assert!(err.contains("one matrix for each matrix"), "{err}");
        let err = run(true, loss.d2gdu2_eval::<LogisticEqn>(1, &ctx));
        assert!(err.contains("columns"), "{err}");

        // a replay solver that does not solve the sensitivities
        let mut solver = problem.bdf_sens::<L>().unwrap();
        let (path, _, _) = solver
            .solve_dense_with_sens_checkpointing(&t_eval, Some(2))
            .unwrap();
        let err = problem
            .bdf_solver_adjoint2::<L, _>(path, Some(problem.bdf::<L>().unwrap()), Some(1))
            .err()
            .expect("a replay solver without the sensitivities must fail")
            .to_string();
        assert!(err.contains("replay solver"), "{err}");
    }
}
