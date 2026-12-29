//! The backwards pass of the second-order adjoint (Hessian-vector products). See
//! [`Adjoint2OdeSolverMethod`].

use num_traits::{One, Zero};
use std::ops::{AddAssign, MulAssign, SubAssign};

use crate::{
    error::DiffsolError,
    matrix::MatrixRef,
    ode_equations::adjoint2_equations::Adjoint2Lanes,
    ode_solver::adjoint::{
        cost_gradient_scale, scale_atol, scatter_channels, solve_adjoint_backwards_segment,
        validate_adjoint_backwards_inputs, AdjointJump, IntegrateDeltaG, ProjectionScratch,
    },
    ode_solver::adjoint2_stop::apply_stop2_with_adjoint,
    ode_solver::adjoint_stop::adjoint_stop,
    ode_solver::root_event::RootEvent2,
    ode_solver_error, scale, Adjoint2Equations, AdjointEquations, AdjointOdeSolverMethod,
    AugmentedOdeEquations, Bdf, CheckpointingPath, Context, DefaultDenseMatrix, DenseMatrix,
    ExplicitRk, LinearSolver, Matrix, MatrixCommon, NonLinearOp, NonLinearOpAdjoint,
    NonLinearOpHessianAdjoint, NonLinearOpJacobian, NonLinearOpSens, NonLinearOpSensAdjoint,
    NonLinearOpSensHessianAdjoint, OdeEquationsImplicitSecondOrderAdjoint, OdeSolverMethod,
    OdeSolverProblem, OdeSolverState, Op, Sdirk, StateRefMut, Vector, VectorIndex, VectorRef,
};

/// The data jumps of the backward pass.
pub(crate) type Jumps2<Eqn, LS> = IntegrateDeltaG2<<Eqn as Op>::M, LS>;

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
            Some(IntegrateDeltaG2::<_, Self::LS>::new(&self, aug_ctx)?)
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
                        state.set_consistent_augmented::<Self::LS, _, _>(problem, adjoint_eqn)?;
                        state.set_consistent_augmented2::<Self::LS, _, _>(problem, adjoint2_eqn)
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
                let plus = state.adjoint2_reset_plus::<Self::LS, _>(
                    problem,
                    &fwd_state_minus.as_ref(),
                    &fwd_state_plus.as_ref(),
                )?;
                state.apply_adjoint2_reset::<Self::LS, _, _>(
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
    s_mu: M::V,
    pub(crate) dg_mu: M::V,
    pub(crate) dgdu_mu: M::V,
    pub(crate) w_mu: M::V,
    col_mu: M::V,
    a_mu: M::V,
    /// the jumps of `μ` and `dq` (and temporaries), in the lanes of `μ`
    inc_mu: M::V,
    tmp_mu: M::V,
    inc_p: M::V,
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
    /// direction `(u, v_k)` with `u` in `s_mu`:
    ///
    /// ```text
    /// inc_mu = g_y^T w + (g_yy[u] + g_yp[v_k])^T dgdu
    /// inc_p  = -(g_p^T w + (g_py[u] + g_pp[v_k])^T dgdu)
    /// ```
    ///
    /// with `dgdu` and `w` from [Self::loss_derivatives], at the forward state of the first-order
    /// jump. With no output function `inc_mu = w`, and `inc_p` stays 0.
    fn data_jump<Eqn>(&mut self, eqn: &Eqn, lanes: &Adjoint2Lanes<M::V>, t: M::T)
    where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, V = M::V, T = M::T, C = M::C>,
    {
        let Some(out) = eqn.out() else {
            self.inc_mu.copy_from(&self.w_mu);
            return;
        };
        let x = self.first.forward_state();
        let (dgdu, u, v) = (&self.dgdu_mu, &self.s_mu, lanes.directions());
        let (h, hp) = (&mut self.tmp_mu, &mut self.tmp_p);
        out.hess_transpose_mul_inplace(x, t, dgdu, u, v, h);
        out.sens_hess_transpose_mul_inplace(x, t, dgdu, u, v, hp);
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
            self.data_jump(eqn, lanes, t);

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

        let lanes = adjoint2_eqn.lanes();
        let v = lanes.directions();
        let nu = nu.map(|nu| lanes.lambda_lanes(&nu));

        event.finish_jump(
            eqn,
            lanes,
            (t, y),
            &alpha,
            (&ldot, &qdot),
            (&da, &mut w, &mut ddq),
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
        ode_equations::test_models::hessian_models::{model_problem, LogisticRoot},
        Adjoint2OdeSolverMethod, NalgebraLU, NalgebraMat, OdeSolverMethod, OdeSolverState,
        SensitivitiesOdeSolverMethod, Vector,
    };

    /// A grazing root (`r_y f + r_t = 0`) is an error, as for the first-order correction.
    #[test]
    fn grazing_stop_is_an_error() {
        type M = NalgebraMat<f64>;
        type LS = NalgebraLU<f64>;
        let problem = model_problem::<LogisticRoot, M>(&[2.0, 2.0, 1.0], 1e-8, 1e-8);
        let mut solver = problem.bdf_sens::<LS>().unwrap();
        let (path, _, _) = solver
            .solve_dense_with_sens_checkpointing(&[0.2, 0.4, 2.0], None)
            .unwrap();
        let mut fwd = solver.state_clone();
        // at y = 0: f = 0 and r_t = -r y / 10 = 0
        fwd.as_mut().y.fill(0.0);
        fwd.as_mut().dy.fill(0.0);
        let adjoint = problem
            .bdf_solver_adjoint2::<LS, _>(path, Some(solver), Some(1))
            .unwrap();
        let err = crate::ode_solver::root_event::RootEvent2::new::<LS, _>(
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
}
