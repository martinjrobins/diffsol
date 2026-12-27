//! The jump of the first-order adjoint at a reset.

use crate::{
    error::DiffsolError,
    ode_solver::adjoint::AdjointMassProjection,
    ode_solver::root_event::{adjoint_projection, channel_output, dot, root_flow_denominator},
    ode_solver::sensitivities_reset::reset_correction,
    ode_solver_error, scale, AugmentedOdeEquations, AugmentedOdeEquationsImplicit, Context,
    LinearOp, LinearOpTranspose, LinearSolver, Matrix, NonLinearOp, NonLinearOpAdjoint,
    NonLinearOpSensAdjoint, OdeEquations, OdeEquationsImplicitAdjoint, OdeSolverProblem, Op,
    StateRef, StateRefMut, Vector,
};
use num_traits::{One, Zero};

/// The values after a reset that the jump of the first-order adjoint uses, from
/// [StateRefMut::adjoint_reset_plus], one lane per adjoint channel.
///
/// It owns its values, so you can change the equations (for example the model index, with
/// [crate::OdeEquations::set_model_index]) before you apply the jump with
/// [StateRefMut::apply_adjoint_reset_mass].
pub struct AdjointResetPlus<V: Vector> {
    /// the part `μ⁺ · c - l⁺` of `α d` (`l⁺` is only there if the problem integrates its output)
    alpha_d: V,
    /// `G_xᵀ μ⁺`
    reset_x: V,
    /// `G_pᵀ μ⁺`
    reset_p: V,
}

impl<V: Vector> AdjointResetPlus<V> {
    /// The values for `mu = μ⁺` (`λ⁺`, or `Mᵀλ⁺` with a mass matrix), and also
    /// `c = G_x f⁻ + G_t - f⁺`. `eqn` are the equations after the reset.
    pub(crate) fn new<Eqn>(
        eqn: &Eqn,
        fwd_minus: &StateRef<'_, V>,
        fwd_plus: &StateRef<'_, V>,
        integrate_out: bool,
        mu: &V,
    ) -> Result<(Self, V), DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint<T = V::T, V = V, C = V::C>,
    {
        let reset_op = eqn.reset().ok_or_else(|| {
            ode_solver_error!(Other, "No reset operator configured for this problem")
        })?;
        let (t, y) = (fwd_minus.t, fwd_minus.y);
        let aug_ctx = mu.context().clone();
        let c = reset_correction(&reset_op, t, y, fwd_minus.dy, fwd_plus.dy);
        let mut alpha_d = V::zeros(1, aug_ctx.clone());
        alpha_d.for_each_batch([mu, &c], |a, [mu, c], _| a[0] = dot(mu, c));
        if integrate_out {
            let nchannels = aug_ctx.nbatch() / eqn.context().nbatch();
            let l_plus = running_cost(eqn, t, fwd_plus.y);
            alpha_d.for_each_batch([&l_plus], |a, [l], lane| {
                a[0] -= channel_output(l, lane % nchannels);
            });
        }
        // the adjoint methods give the negative transpose
        let mut reset_x = V::zeros(y.len(), aug_ctx.clone());
        let mut reset_p = V::zeros(eqn.rhs().nparams(), aug_ctx);
        reset_op.jac_transpose_mul_inplace(y, t, mu, &mut reset_x);
        reset_op.sens_transpose_mul_inplace(y, t, mu, &mut reset_p);
        reset_x *= scale(-V::T::one());
        reset_p *= scale(-V::T::one());
        let plus = Self {
            alpha_d,
            reset_x,
            reset_p,
        };
        Ok((plus, c))
    }

    /// `G_xᵀ μ⁺`, one lane per adjoint channel.
    pub(crate) fn reset_x(&self) -> &V {
        &self.reset_x
    }
}

/// The output `l` of `eqn` that the problem integrates (with no output function, the state).
fn running_cost<Eqn: OdeEquations>(eqn: &Eqn, t: Eqn::T, y: &Eqn::V) -> Eqn::V {
    match eqn.out() {
        Some(out) => out.call(y, t),
        None => y.clone(),
    }
}

/// `Mᵀ x` with the mass matrix `M` of `eqn` at time `t`, or `x` with no mass matrix.
pub(crate) fn mass_transpose_mul<Eqn>(eqn: &Eqn, t: Eqn::T, x: &Eqn::V) -> Eqn::V
where
    Eqn: OdeEquationsImplicitAdjoint,
{
    match eqn.mass() {
        Some(mass) => {
            let mut y = Eqn::V::zeros(x.len(), x.context().clone());
            mass.call_transpose_inplace(x, t, &mut y);
            y
        }
        None => x.clone(),
    }
}

/// The first-order adjoint jump at a reset, for the second-order jump (see
/// [StateRefMut::apply_adjoint_reset_mass_nu]).
pub(crate) struct AdjointResetJump<M: Matrix, LS: LinearSolver<M>> {
    /// the projection, factorised at the reset
    pub(crate) projection: AdjointMassProjection<M, LS>,
    /// the impulse `ν` on the algebraic part of `λ⁻`, or `None` with no algebraic states
    pub(crate) nu: Option<M::V>,
    /// the root basis vector: entry `root_idx` is `α`, and the other entries are 0
    pub(crate) alpha: M::V,
}

impl<V: Vector> StateRefMut<'_, V> {
    /// Propagate adjoint variables through a time-dependent root-triggered reset.
    ///
    /// This helper pulls the reset and root operators from `eqn`, checks that both are
    /// configured, then applies the adjoint event correction.
    ///
    /// This method assumes `self` stores the post-event adjoint state `(lambda^+, q^+)`,
    /// while `fwd_state_minus` and `fwd_state_plus` provide the forward state derivatives
    /// immediately before and after the reset. The terminal-root contribution for a root-defined
    /// segment end must already have been applied with
    /// [`Self::state_mut_adjoint_terminal_root`].
    ///
    /// If the pre-event forward state is `x^-`, the post-event state is `x^+ = g(x^-, t, p)`,
    /// and the active root is `r_k(x^-, t, p) = 0`, define
    /// `f^- = dx^-/dt`,
    /// `f^+ = dx^+/dt`,
    /// `c = g_x f^- + g_t - f^+`,
    /// `d = [r_x f^-]_k + [r_t]_k`,
    /// and, when continuous outputs are being integrated, `l^- = out(x^-, t)` and
    /// `l^+ = out(x^+, t)`.
    ///
    /// For each adjoint channel with post-event adjoint `lambda^+` and post-event parameter
    /// gradient `q^+`, the pre-event values are
    /// `alpha = (lambda^+ · c + l^- - l^+) / d`,
    /// `lambda^- = g_x^T lambda^+ - r_{x,k}^T alpha`,
    /// and
    /// `q^- = q^+ + g_p^T lambda^+ - r_{p,k}^T alpha`.
    ///
    /// Here `g_x = ∂g/∂x`, `g_t = ∂g/∂t`, `g_p = ∂g/∂p`, `r_x = ∂r/∂x`,
    /// `r_t = ∂r/∂t`, and `r_p = ∂r/∂p`, all evaluated at `(x^-, t, p)`.
    /// The `l^- - l^+` term is the running-cost jump contribution at the interior event.
    /// The forward state vectors in `self` are left untouched; `self.s` and `self.sg`
    /// are updated to the pre-event values.
    ///
    /// This function uses `eqn` for both sides of the event. If the equations change at the reset
    /// (for example the model index), use the two stages [Self::adjoint_reset_plus] and
    /// [Self::apply_adjoint_reset].
    ///
    /// This function does not change `ds` and `dsg`. To make the state consistent, call
    /// [Self::set_consistent_augmented] with the adjoint equations of the earlier segment after
    /// this function.
    /// [crate::AdjointOdeSolverMethod::apply_reset_with_adjoint] does this for you.
    ///
    /// # Errors
    /// Returns an error if the equations have a mass matrix: use
    /// [Self::apply_reset_with_adjoint_mass] for them.
    pub fn apply_reset_with_adjoint<Eqn>(
        &mut self,
        eqn: &Eqn,
        root_idx: usize,
        fwd_state_minus: StateRef<'_, V>,
        fwd_state_plus: StateRef<'_, V>,
        integrate_out: bool,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint<T = V::T, V = V, C = V::C>,
    {
        if eqn.mass().is_some() {
            return Err(ode_solver_error!(MassMatrixNotSupported));
        }
        let (plus, _) = AdjointResetPlus::new(
            eqn,
            &fwd_state_minus,
            &fwd_state_plus,
            integrate_out,
            self.s,
        )?;
        let (w, _) = Self::adjoint_reset_minus(
            eqn,
            root_idx,
            fwd_state_minus,
            integrate_out,
            plus,
            self.sg,
        )?;
        self.s.copy_from(&w);
        Ok(())
    }

    /// [Self::apply_reset_with_adjoint] for equations with or without a mass matrix, and with
    /// or without algebraic states. `adjoint_eqn` are the adjoint equations of the segment before
    /// the reset: they must give the forward state `y⁻` at the reset time (as the adjoint
    /// equations of the backward pass do after the segment after the reset is removed).
    ///
    /// The adjoint pairs with the forward sensitivities only through `μ = Mᵀλ`, and the
    /// sensitivities of the algebraic states follow from the differential ones (the forward
    /// reset solves the algebraic states again). Thus, with the values of
    /// [Self::apply_reset_with_adjoint]:
    ///
    /// ```text
    /// μ⁺ = Mᵀ λ⁺
    /// α  = (μ⁺ · c + l⁻ - l⁺) / d
    /// w  = G_xᵀ μ⁺ - r_{x,k}ᵀ α
    /// q⁻ = q⁺ + G_pᵀ μ⁺ - r_{p,k}ᵀ α
    /// ```
    ///
    /// and `λ⁻` is the solution of `Mᵀ λ⁻ = w` on the differential states, with the algebraic
    /// part of `w` moved onto the differential states by the algebraic constraint (this also
    /// adds a term to `q⁻`). Then [Self::set_consistent_augmented] gives the algebraic part of
    /// `λ⁻`, `ds` and `dsg`. With no mass matrix, `μ = λ` and this is
    /// [Self::apply_reset_with_adjoint], followed by [Self::set_consistent_augmented].
    pub fn apply_reset_with_adjoint_mass<LS, Eqn, AugEqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AugEqn,
        root_idx: usize,
        fwd_state_minus: StateRef<'_, V>,
        fwd_state_plus: StateRef<'_, V>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint<T = V::T, V = V, C = V::C>,
        AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        let plus = self.adjoint_reset_plus(problem, &fwd_state_minus, &fwd_state_plus)?;
        self.apply_adjoint_reset_mass::<LS, _, _>(
            problem,
            adjoint_eqn,
            root_idx,
            fwd_state_minus,
            plus,
        )
    }

    /// The first stage of the adjoint jump at a reset: the values that use the equations after
    /// the reset, for equations with or without a mass matrix. The state must hold the adjoint
    /// `λ⁺` after the reset, and does not change.
    ///
    /// Use the two stages, and not [Self::apply_reset_with_adjoint_mass], if the equations change
    /// at the reset (for example the model index `N` of a DiffSL model). The reset function, the
    /// mass matrix of `Mᵀλ⁺` and the output `l⁺` are for the equations after the reset, and the
    /// root function, `l⁻` and the projection of `λ⁻` are for the equations before it. The
    /// backward pass goes from the new equations to the old equations:
    ///
    /// 1. call this function with the equations after the reset,
    /// 2. change the equations (`problem.eqn_mut().set_model_index(..)`) to those before the
    ///    reset, and make the adjoint equations of the earlier segment,
    /// 3. call [Self::apply_adjoint_reset_mass] with them.
    ///
    /// # Errors
    /// Returns an error if the problem has no reset function.
    pub fn adjoint_reset_plus<Eqn>(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        fwd_state_minus: &StateRef<'_, V>,
        fwd_state_plus: &StateRef<'_, V>,
    ) -> Result<AdjointResetPlus<V>, DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint<T = V::T, V = V, C = V::C>,
    {
        let mu = mass_transpose_mul(&problem.eqn, fwd_state_minus.t, self.s);
        let (plus, _) = AdjointResetPlus::new(
            &problem.eqn,
            fwd_state_minus,
            fwd_state_plus,
            problem.integrate_out,
            &mu,
        )?;
        Ok(plus)
    }

    /// The second stage of the adjoint jump at a reset, for equations with no mass matrix (see
    /// [Self::apply_adjoint_reset_mass]).
    ///
    /// # Errors
    /// As [Self::apply_adjoint_reset_mass], and also if the equations have a mass matrix.
    pub fn apply_adjoint_reset<Eqn, AugEqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AugEqn,
        root_idx: usize,
        fwd_state_minus: StateRef<'_, V>,
        plus: AdjointResetPlus<V>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint<T = V::T, V = V, C = V::C>,
        AugEqn: AugmentedOdeEquations<Eqn>,
    {
        if problem.eqn.mass().is_some() {
            return Err(ode_solver_error!(MassMatrixNotSupported));
        }
        let (w, _) = Self::adjoint_reset_minus(
            &problem.eqn,
            root_idx,
            fwd_state_minus,
            problem.integrate_out,
            plus,
            self.sg,
        )?;
        self.s.copy_from(&w);
        self.set_consistent_augmented_without_mass(adjoint_eqn);
        Ok(())
    }

    /// The second stage of the adjoint jump at a reset, for equations with or without a mass
    /// matrix: `problem` and `adjoint_eqn` are the equations before the reset, and `plus` is from
    /// [Self::adjoint_reset_plus]. This calculates `λ⁻` and `q⁻` of
    /// [Self::apply_reset_with_adjoint_mass], and then `ds` and `dsg` with `adjoint_eqn`.
    ///
    /// # Errors
    /// Returns an error if the problem has no root function, if `root_idx` is out of bounds, or
    /// if the root does not change along the flow.
    pub fn apply_adjoint_reset_mass<LS, Eqn, AugEqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AugEqn,
        root_idx: usize,
        fwd_state_minus: StateRef<'_, V>,
        plus: AdjointResetPlus<V>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint<T = V::T, V = V, C = V::C>,
        AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        self.apply_adjoint_reset_mass_nu::<LS, _, _>(
            problem,
            adjoint_eqn,
            root_idx,
            fwd_state_minus,
            plus,
        )?;
        Ok(())
    }

    /// [Self::apply_adjoint_reset_mass], which also returns the values of the jump that the
    /// second-order jump uses again: the projection, factorised at the reset, the impulse `ν` on
    /// the algebraic part of `λ⁻` (see [AdjointMassProjection::project_add]), and `α`.
    pub(crate) fn apply_adjoint_reset_mass_nu<LS, Eqn, AugEqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AugEqn,
        root_idx: usize,
        fwd_state_minus: StateRef<'_, V>,
        plus: AdjointResetPlus<V>,
    ) -> Result<AdjointResetJump<Eqn::M, LS>, DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint<T = V::T, V = V, C = V::C>,
        AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        let eqn = &problem.eqn;
        let (t, y_minus) = (fwd_state_minus.t, fwd_state_minus.y);
        let mass = adjoint_eqn.mass().map(|m| m.matrix(t));
        let projection = adjoint_projection::<LS, _, _>(
            mass.as_ref(),
            adjoint_eqn,
            self.s,
            t,
            eqn.rhs().nparams(),
        )?;
        let (mut w, alpha) = Self::adjoint_reset_minus(
            eqn,
            root_idx,
            fwd_state_minus,
            problem.integrate_out,
            plus,
            self.sg,
        )?;
        self.s.fill(V::T::zero());
        let mut scratch = projection.scratch(self.s.context().clone());
        projection.project_add(
            &mut scratch,
            &mut w,
            self.s,
            self.sg,
            &eqn.rhs(),
            y_minus,
            t,
        )?;
        self.set_consistent_augmented::<LS, _, _>(problem, adjoint_eqn)?;
        let nu = projection.has_algebraic().then_some(w);
        Ok(AdjointResetJump {
            projection,
            nu,
            alpha,
        })
    }

    /// The part of the adjoint jump that uses the equations `eqn` before the reset, with `plus`
    /// from the equations after it: add `G_pᵀ μ⁺ - r_{p,k}ᵀ α` to `sg`, and return
    /// `w = G_xᵀ μ⁺ - r_{x,k}ᵀ α` and the root basis vector of `α` (one lane per adjoint channel;
    /// entry `k = root_idx` is `α = (μ⁺ · c - l⁺ + l⁻) / d`, and the other entries are 0).
    fn adjoint_reset_minus<Eqn>(
        eqn: &Eqn,
        root_idx: usize,
        fwd_state_minus: StateRef<'_, V>,
        integrate_out: bool,
        plus: AdjointResetPlus<V>,
        sg: &mut V,
    ) -> Result<(V, V), DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint<T = V::T, V = V, C = V::C>,
    {
        let root_op = eqn.root().ok_or_else(|| {
            ode_solver_error!(Other, "No root operator configured for this problem")
        })?;
        let (t, y) = (fwd_state_minus.t, fwd_state_minus.y);
        let what = "reset adjoint correction";
        let d = root_flow_denominator(&root_op, root_idx, t, y, fwd_state_minus.dy, what)?;
        let AdjointResetPlus {
            mut alpha_d,
            reset_x: mut w,
            reset_p,
        } = plus;
        let aug_ctx = w.context().clone();
        assert_eq!(
            aug_ctx.nbatch(),
            sg.context().nbatch(),
            "the values after the reset must have the adjoint channels of the state"
        );
        if integrate_out {
            let nchannels = aug_ctx.nbatch() / eqn.context().nbatch();
            let l_minus = running_cost(eqn, t, y);
            alpha_d.for_each_batch([&l_minus], |a, [l], lane| {
                a[0] += channel_output(l, lane % nchannels);
            });
        }
        let mut alpha = V::zeros(root_op.nout(), aug_ctx.clone());
        alpha.for_each_batch([&alpha_d, &d], |alpha, [a, d], _| {
            alpha[root_idx] = a[0] / d[0];
        });

        // the adjoint methods give the negative transpose
        let mut root_x = V::zeros(y.len(), aug_ctx.clone());
        let mut root_p = V::zeros(eqn.rhs().nparams(), aug_ctx);
        root_op.jac_transpose_mul_inplace(y, t, &alpha, &mut root_x);
        root_op.sens_transpose_mul_inplace(y, t, &alpha, &mut root_p);
        w += &root_x;
        *sg += &reset_p;
        *sg += &root_p;
        Ok((w, alpha))
    }
}
