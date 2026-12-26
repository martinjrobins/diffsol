//! The backwards pass of the second-order adjoint (Hessian-vector products). See
//! [`Adjoint2OdeSolverMethod`].

use num_traits::{One, Zero};
use std::ops::{AddAssign, MulAssign, SubAssign};

use crate::{
    error::DiffsolError,
    matrix::MatrixRef,
    ode_equations::sens2_equations::sens_directions,
    ode_solver::adjoint::{
        cost_gradient_scale, scale_atol, scatter_channels, solve_adjoint_backwards_segment,
        validate_adjoint_backwards_inputs, IntegrateDeltaG,
    },
    ode_solver_error, scale, Adjoint2Equations, AdjointEquations, AdjointOdeSolverMethod,
    AugmentedOdeEquations, Bdf, CheckpointingPath, DefaultDenseMatrix, DefaultSolver, DenseMatrix,
    ExplicitRk, LinearSolver, Matrix, MatrixCommon, NonLinearOpAdjoint, NonLinearOpHessianAdjoint,
    NonLinearOpJacobian, NonLinearOpSens, NonLinearOpSensAdjoint, NonLinearOpSensHessianAdjoint,
    OdeEquationsImplicitSecondOrderAdjoint, OdeSolverMethod, OdeSolverState, Op, Sdirk,
    StateRefMut, Vector, VectorIndex, VectorRef,
};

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
    /// # Errors
    /// As [AdjointOdeSolverMethod::solve_adjoint_backwards_pass], and also if the shapes of
    /// `d2gdu2_eval` are not correct, if the forward solve stopped at a root or applied a reset, or if the problem is a DAE with
    /// algebraic states.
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
        let (segment_t0, segment_t1) = aug_eqn.checkpointing_bounds(0);
        if self.state().t != segment_t1 {
            return Err(ode_solver_error!(
                Other,
                "Adjoint solver current time does not match the last checkpointing segment end time"
            ));
        }

        let mut jumps = if have_neqn > 0 && !dgdu_eval.is_empty() {
            let aug_ctx = aug_eqn.aug_context().clone();
            let problem = self.problem();
            if problem.adjoint_atol.is_none() {
                let scale = cost_gradient_scale(&aug_ctx, dgdu_eval);
                self.set_adjoint_atol(scale_atol(&problem.atol, &scale));
            }
            Some(IntegrateDeltaG2::<_, <Eqn::M as DefaultSolver>::LS>::new(
                &self, aug_ctx,
            )?)
        } else {
            None
        };

        solve_adjoint_backwards_segment(
            &mut self,
            segment_t0,
            segment_t1,
            false,
            t_eval,
            |solver, i| match jumps.as_mut() {
                Some(jumps) => {
                    jumps.apply(solver, i, dgdu_eval, d2gdu2_eval)?;
                    // the jumps change λ and μ, so calculate their derivatives again (as the
                    // first-order pass). The derivatives of μ depend on λ, so they come second.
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

        let problem_t0 = self.problem().t0;
        let path_starts_at_problem_t0 = problem_t0 == segment_t0;
        if path_starts_at_problem_t0 {
            let state = self.state();
            let (lambda, mu, mut sg2) = (state.s.clone(), state.s2.clone(), state.sg2.clone());
            self.adjoint2_eqn()
                .correct_sg2_for_init(problem_t0, &lambda, &mu, &mut sg2);
            self.state_mut().sg2.copy_from(&sg2);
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

/// Check the inputs of the second-order pass that the first-order pass does not check, and the
/// scope limits of the second-order pass.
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
    let aug_eqn = solver.augmented_eqn().unwrap();
    if aug_eqn.checkpointing_len() != 1 {
        return Err(ode_solver_error!(
            Other,
            "The second-order adjoint does not support resets in the forward solve"
        ));
    }
    if aug_eqn.checkpointing_terminal_reset_root_idx(0).is_some() {
        return Err(ode_solver_error!(
            Other,
            "The second-order adjoint does not support a forward solve that stops at a root"
        ));
    }
    if eqn.mass().is_some() {
        let mass = solver.mass().unwrap();
        let (algebraic, _) = mass.partition_indices_by_zero_diagonal();
        if algebraic.len() > 0 {
            return Err(ode_solver_error!(
                Other,
                "The second-order adjoint does not support DAEs with algebraic states"
            ));
        }
    }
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
struct IntegrateDeltaG2<M: Matrix, LS: LinearSolver<M>> {
    first: IntegrateDeltaG<M, LS>,
    /// the sensitivity directions, one lane per (batch, direction)
    v_dir: M::V,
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
    dg_mu: M::V,
    dgdu_mu: M::V,
    w_mu: M::V,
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
        let v_dir = sens_directions(problem)?;
        let dir_ctx = v_dir.context().clone();
        let lanes = solver.adjoint2_eqn().lanes();
        let mu = |n| lanes.zeros(n);
        Ok(Self {
            first,
            s_dir: M::V::zeros(nstates, dir_ctx.clone()),
            dg_dir: M::V::zeros(nout, dir_ctx.clone()),
            tmp_dir: M::V::zeros(nout, dir_ctx),
            v_dir,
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
        let one = M::T::one();
        let has_out = {
            let aug_eqn = solver.augmented_eqn().unwrap();
            aug_eqn.interpolate_forward_sens(t, &mut self.s_dir)?;
            let eqn = aug_eqn.eqn();
            let out = eqn.out();
            let lanes = solver.adjoint2_eqn().lanes();
            let nchannels = lanes.nchannels();
            let x = self.first.forward_state();
            let v = lanes.directions();

            // dg_jk = g_y s_k + g_p v_k
            match out.as_ref() {
                Some(out) => {
                    out.jac_mul_inplace(x, t, &self.s_dir, &mut self.dg_dir);
                    out.sens_mul_inplace(x, t, &self.v_dir, &mut self.tmp_dir);
                    self.dg_dir.add_assign(&self.tmp_dir);
                }
                None => self.dg_dir.copy_from(&self.s_dir),
            }
            lanes.gather_sens(&self.dg_dir, &mut self.dg_mu);
            lanes.gather_sens(&self.s_dir, &mut self.s_mu);

            // dgdu_ij in the lanes of μ
            let dgdus = dgdu_eval.iter().map(|dgdu| dgdu.column(j));
            scatter_channels(dgdus, nchannels, &mut self.chan);
            lanes.gather_lambda(&self.chan, &mut self.dgdu_mu);

            // w = D2_ij dg_jk, one column of D2_ij at a time
            let nout = self.dg_mu.len();
            self.w_mu.fill(M::T::zero());
            for c in 0..nout {
                let cols = d2gdu2_eval.iter().map(|d2| d2.column(j * nout + c));
                scatter_channels(cols, nchannels, &mut self.chan);
                lanes.gather_lambda(&self.chan, &mut self.col_mu);
                self.a_mu
                    .for_each_batch([&self.dg_mu], move |a, [dg], _| a[0] = dg[c]);
                self.w_mu.batched_axpy(&self.a_mu, &self.col_mu, one);
            }

            match out.as_ref() {
                Some(out) => {
                    // the sign rule: the adjoint methods return the negative transpose, so
                    // inc_mu = -(jump of μ before the mass solve) and inc_p = -(jump of dq)
                    out.jac_transpose_mul_inplace(x, t, &self.w_mu, &mut self.inc_mu);
                    out.hess_transpose_mul_inplace(
                        x,
                        t,
                        &self.dgdu_mu,
                        &self.s_mu,
                        v,
                        &mut self.tmp_mu,
                    );
                    self.inc_mu.add_assign(&self.tmp_mu);
                    self.inc_mu.mul_assign(scale(-one));
                    out.sens_transpose_mul_inplace(x, t, &self.w_mu, &mut self.inc_p);
                    out.sens_hess_transpose_mul_inplace(
                        x,
                        t,
                        &self.dgdu_mu,
                        &self.s_mu,
                        v,
                        &mut self.tmp_p,
                    );
                    self.inc_p.add_assign(&self.tmp_p);
                    true
                }
                None => {
                    self.inc_mu.copy_from(&self.w_mu);
                    false
                }
            }
        };
        // with a mass matrix (no algebraic states), the jump of μ is M^{-T} times the jump of
        // M^T μ, with the factorisation of the first-order jump
        self.first.mass_solve_in_place(&mut self.inc_mu)?;
        let state = solver.state_mut();
        state.s2.add_assign(&self.inc_mu);
        if has_out {
            state.sg2.sub_assign(&self.inc_p);
        }
        Ok(())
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
            hessian_models::{model_problem, Logistic, Robertson},
        },
        Adjoint2OdeSolverMethod, Context, DefaultDenseMatrix, DefaultSolver, DenseMatrix, Matrix,
        NalgebraMat, OdeEquations, OdeEquationsImplicitSecondOrderAdjoint, OdeSolverMethod,
        OdeSolverProblem, OdeSolverState, Sensitivities2OdeSolverMethod,
        SensitivitiesOdeSolverMethod, Vector, VectorRef, VectorView,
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

    /// The gradients `[i][l]` of the first-order pass for the logistic model at `p`, with the
    /// loss (or with no loss, the integral of the output).
    fn logistic_gradient(
        p: &[f64],
        t_eval: &[f64],
        loss: Option<&Loss>,
        integrate_out: bool,
    ) -> Vec<Vec<f64>> {
        use crate::AdjointOdeSolverMethod;
        let mut problem = model_problem::<Logistic, M>(p, 1e-10, 1e-10);
        problem.integrate_out = integrate_out;
        let mut solver = problem.bdf::<Ls<LogisticEqn>>().unwrap();
        let (path, ys, _) = solver
            .solve_dense_with_checkpointing(t_eval, Some(1))
            .unwrap();
        let ctx = *problem.context();
        let dgdu = loss.map_or(vec![], |loss| {
            loss.dgdu_eval::<LogisticEqn>(&cols(&ys), &ctx)
        });
        let nloss = loss.map(|loss| loss.nloss);
        let adjoint = problem
            .bdf_solver_adjoint::<Ls<LogisticEqn>, _>(path, Some(solver), nloss)
            .unwrap();
        let dgdu: Vec<_> = dgdu.iter().collect();
        let (state, _) = adjoint.solve_adjoint_backwards_pass(t_eval, &dgdu).unwrap();
        lanes(state.as_ref().sg)
    }

    /// The integral of the output: `H v` against central differences of the gradient of the
    /// first-order pass.
    #[test]
    fn logistic_integrate_out_matches_finite_differences() {
        let p = [1.0, 2.0, 0.3];
        let t = [6.0];
        let mut problem = model_problem::<Logistic, M>(&p, 1e-10, 1e-10);
        problem.integrate_out = true;
        let pass = passes(&problem, &t, None, Some(1), true);
        for k in 0..3 {
            let h = 1e-4 * p[k];
            let shift = |s: f64| {
                let mut q = p.to_vec();
                q[k] += s * h;
                logistic_gradient(&q, &t, None, true)
            };
            let (gp, gm) = (shift(1.0), shift(-1.0));
            let fd: Vec<f64> = (0..3).map(|l| (gp[0][l] - gm[0][l]) / (2.0 * h)).collect();
            for (solver, pass) in &pass {
                let n = format!("integrate_out {solver}: H v_{k}");
                assert_close(&n, &pass.hess[0][k], &fd, 1e-4);
            }
        }
    }

    /// The integral of the output and data: the loss is the sum of the two, so `H v` is the sum
    /// of `H v` of each part (with the same linear data term: with the integral, the outputs of
    /// the forward solve are the integrals, so a data term that depends on them is not a function
    /// of the outputs at the times).
    #[test]
    fn logistic_integrate_out_with_data_is_the_sum() {
        let p = [1.0, 2.0, 0.3];
        let t_eval = [0.5, 1.0, 3.0, 6.0];
        let loss = Loss {
            nloss: 1,
            nout: 1,
            curvature: 0.0,
        };
        let mut problem = model_problem::<Logistic, M>(&p, 1e-10, 1e-10);
        let data = passes(&problem, &t_eval, Some(&loss), Some(1), true);
        problem.integrate_out = true;
        let integral = passes(&problem, &t_eval[3..], None, Some(1), true);
        let both = passes(&problem, &t_eval, Some(&loss), Some(1), true);
        for ((solver, both), ((_, data), (_, integral))) in
            both.iter().zip(data.iter().zip(&integral))
        {
            for k in 0..3 {
                let sum: Vec<f64> = (0..3)
                    .map(|l| data.hess[0][k][l] + integral.hess[0][k][l])
                    .collect();
                let n = format!("integrate_out with data {solver}: H v_{k}");
                assert_close(&n, &both.hess[0][k], &sum, 1e-5);
            }
            let sum: Vec<f64> = (0..3)
                .map(|l| data.grad[0][l] + integral.grad[0][l])
                .collect();
            assert_close(&format!("{solver}: gradient"), &both.grad[0], &sum, 1e-5);
        }
    }

    /// Two batches with different seeds and two losses: each lane `(b, i, k)` of the batched
    /// pass is the pass of batch `b` alone.
    #[test]
    fn batched_with_seed_and_two_losses() {
        use crate::VectorViewMut;
        let p = [1.0, 2.0, 0.3];
        let t_eval = [0.5, 1.0, 3.0, 6.0];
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
            Logistic,
            M,
        >(&p, 1e-10, 1e-10, nb);
        let ctx = *problem.context();
        let seed_ctx = ctx.clone_with_nbatch(nb * nk).unwrap();
        problem.sens_seed = Some(V::from_vec(
            seed.as_flattened().as_flattened().to_vec(),
            seed_ctx,
        ));
        let mut solver = problem.bdf_sens::<Ls<LogisticEqn>>().unwrap();
        let (path, ys, _) = solver
            .solve_dense_with_sens_checkpointing(&t_eval, None)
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
            .bdf_solver_adjoint2::<Ls<LogisticEqn>, _>(path, Some(solver), Some(2))
            .unwrap();
        let pass = backward("bdf", adjoint, &t_eval, &dgdu, &d2, nk);
        // lane `b * 2 + i` of the gradients, and lane `(b * 2 + i) * K + k` of `H v`
        assert_eq!(pass.grad.len(), nb * 2);
        for (b, seed) in seed.iter().enumerate() {
            let mut single = model_problem::<Logistic, M>(&p, 1e-10, 1e-10);
            let seed_ctx = single.context().clone_with_nbatch(nk).unwrap();
            single.sens_seed = Some(V::from_vec(seed.as_flattened().to_vec(), seed_ctx));
            let (_, one) = passes(&single, &t_eval, Some(&loss), None, false).remove(0);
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

        // a reset: the forward solve stops at the root, so the path ends at a root
        type LReset = crate::ode_equations::test_models::hessian_models::ModelEqn<
            crate::ode_equations::test_models::hessian_models::LogisticReset,
            M,
        >;
        let problem = model_problem::<
            crate::ode_equations::test_models::hessian_models::LogisticReset,
            M,
        >(&[2.0, 2.0, 1.0], 1e-8, 1e-8);
        let mut solver = problem.bdf_sens::<Ls<LReset>>().unwrap();
        let (path, _, _, _) = solver.solve_with_sens_checkpointing(2.1, None).unwrap();
        let dgdu = loss.dgdu_eval::<LReset>(&[vec![0.0], vec![0.0]], &ctx);
        let d2 = loss.d2gdu2_eval::<LReset>(2, &ctx);
        let adjoint = problem
            .bdf_solver_adjoint2::<Ls<LReset>, _>(path, Some(solver), Some(1))
            .unwrap();
        let t = adjoint.state().t;
        let err = adjoint
            .solve_adjoint2_backwards_pass(&[0.5 * t, t], &[&dgdu[0]], &[&d2[0]])
            .err()
            .expect("a root must fail")
            .to_string();
        assert!(err.contains("root"), "{err}");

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

        // a DAE with algebraic states
        let problem = model_problem::<Robertson<true>, M>(&[0.04, 1e4, 3e7], 1e-8, 1e-8);
        type LR =
            Ls<crate::ode_equations::test_models::hessian_models::ModelEqn<Robertson<true>, M>>;
        let mut solver = problem.bdf_sens::<LR>().unwrap();
        let (path, ys, _) = solver
            .solve_dense_with_sens_checkpointing(&t_eval, None)
            .unwrap();
        let loss = Loss {
            nloss: 1,
            nout: 3,
            curvature: 1.0,
        };
        let ctx = *problem.context();
        let dgdu = loss.dgdu_eval::<LogisticEqn>(&cols(&ys), &ctx);
        let d2 = loss.d2gdu2_eval::<LogisticEqn>(t_eval.len(), &ctx);
        let adjoint = problem
            .bdf_solver_adjoint2::<LR, _>(path, Some(solver), Some(1))
            .unwrap();
        let err = adjoint
            .solve_adjoint2_backwards_pass(&t_eval, &[&dgdu[0]], &[&d2[0]])
            .err()
            .expect("a DAE must fail")
            .to_string();
        assert!(err.contains("algebraic"), "{err}");
    }
}
