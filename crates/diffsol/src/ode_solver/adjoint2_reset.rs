//! The jump of the second-order adjoint at a reset.

use crate::{
    error::DiffsolError,
    ode_equations::adjoint2_equations::Adjoint2Lanes,
    ode_equations::sens2_equations::hess_with_time_mul,
    ode_solver::adjoint2::{algebraic_states, first_order_adjoint_rhs, output_derivative},
    ode_solver::adjoint_reset::{mass_transpose_mul, AdjointResetPlus},
    ode_solver::root_event::{
        broadcast, channel_output, consistent_sens_rates, dot, flow_derivative,
        transpose_derivative, RootEvent2,
    },
    ode_solver_error, scale, Adjoint2Equations, AdjointEquations, Context, LinearOp, LinearSolver,
    OdeEquations, OdeEquationsImplicitSecondOrderAdjoint, OdeSolverMethod, OdeSolverProblem, Op,
    StateRef, StateRefMut, Vector,
};
use num_traits::{One, Zero};

/// The values after a reset that the jumps of the first- and the second-order adjoints use, from
/// [StateRefMut::adjoint2_reset_plus].
///
/// The jump of the second-order adjoint is linear in the time shift `τ_k` of the root and in
/// `D_k f⁻ = ṡ⁻_k + ÿ⁻ τ_k`, which are for the equations before the reset. Thus this holds the
/// coefficients, and the second stage puts in these values. With `φ = (f⁻, 0, 1)` and `λ⁺`, `μ⁺`
/// and `λ̇⁺` for `Mᵀλ⁺`, `Mᵀμ⁺` and `Mᵀλ̇⁺`:
///
/// ```text
/// w0  = G_yᵀ μ⁺ + Ĥ_G[(s⁻_k, v_k, 0)]ᵀ λ⁺            w1  = G_yᵀ λ̇⁺ + Ĥ_G[φ]ᵀ λ⁺
/// dq0 = G_pᵀ μ⁺ + Ĥᵖ_G[(s⁻_k, v_k, 0)]ᵀ λ⁺           dq1 = G_pᵀ λ̇⁺ + Ĥᵖ_G[φ]ᵀ λ⁺ + q̇⁺
/// a0  = μ⁺·c + λ⁺·(D̃²G[(s⁻_k, v_k, 0), φ] - ṡ⁺_k) - D̃l⁺[(s⁺_k, v_k, 0)]
/// a1  = λ̇⁺·c + λ⁺·(D̃²G[φ, φ] - ÿ⁺) - D̃l⁺[(f⁺, 0, 1)]
/// ```
///
/// It owns its values, so you can change the equations (for example the model index) before you
/// apply the jumps with [StateRefMut::apply_adjoint2_reset].
pub struct Adjoint2ResetPlus<V: Vector> {
    first: AdjointResetPlus<V>,
    /// (all from here in the lanes of `μ`)
    a0: V,
    a1: V,
    w0: V,
    w1: V,
    dq0: V,
    dq1: V,
}

/// Check that the forward state `fwd` holds the sensitivities in the directions of `problem`.
fn check_forward_sens<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    fwd: &StateRef<'_, Eqn::V>,
) -> Result<(), DiffsolError> {
    if !problem.is_sens_shape(fwd.s) {
        return Err(ode_solver_error!(
            Other,
            "The checkpoints do not hold the forward sensitivities at the reset"
        ));
    }
    Ok(())
}

impl<V: Vector> Adjoint2ResetPlus<V> {
    /// The values for `(lambda, mu) = (Mᵀλ⁺, Mᵀμ⁺)` and `(ldot, qdot) = (Mᵀλ̇⁺, q̇⁺)` (see
    /// [first_order_adjoint_rhs]). `problem` has the equations after the reset.
    pub(crate) fn new<LS, Eqn>(
        problem: &OdeSolverProblem<Eqn>,
        fwd_minus: &StateRef<'_, V>,
        fwd_plus: &StateRef<'_, V>,
        lanes: &Adjoint2Lanes<V>,
        (lambda, mu): (&V, &V),
        (ldot, qdot): (&V, &V),
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        check_forward_sens(problem, fwd_minus)?;
        check_forward_sens(problem, fwd_plus)?;
        let eqn = &problem.eqn;
        let integrate_out = problem.integrate_out;
        let ctx = problem.context();
        let one = V::T::one();
        let nparams = eqn.rhs().nparams();
        let (nk, nchannels) = (lanes.ndirections(), lanes.nchannels());
        let t = fwd_minus.t;
        let (y_m, y_p, f_m, f_p) = (fwd_minus.y, fwd_plus.y, fwd_minus.dy, fwd_plus.dy);

        let (first, c) = AdjointResetPlus::new(eqn, fwd_minus, fwd_plus, integrate_out, lambda)?;
        let reset = eqn.reset().expect("a reset operator");
        let (sdot_p, ydd_p) = consistent_sens_rates::<LS, _>(problem, fwd_plus)?;

        // the direction φ = (f⁻, 0, 1) in the lanes of a context
        let phi = |ctx: &V::C| {
            (
                broadcast(f_m, ctx),
                V::zeros(nparams, ctx.clone()),
                V::from_element(1, one, ctx.clone()),
            )
        };

        // the terms with φ do not depend on the direction k: in the lanes of λ
        let (phi_f, phi_p, phi_t) = phi(lambda.context());
        // the sign rule: the adjoint methods return the negative transpose
        let (mut w1, mut dq1) = transpose_derivative(
            &reset,
            (t, y_m),
            (&phi_f, &phi_p, Some(&phi_t)),
            (lambda, ldot),
        );
        w1 *= scale(-one);
        dq1 *= scale(-one);
        dq1 += qdot;
        let (phi_f, phi_p, phi_t) = phi(ctx);
        let phi_dir = (&phi_f, &phi_p, &phi_t);
        let mut dc = V::zeros(y_m.len(), ctx.clone());
        hess_with_time_mul(&reset, y_m, t, phi_dir, phi_dir, &mut dc);
        dc -= &ydd_p;
        let mut a1 = V::zeros(1, lambda.context().clone());
        a1.for_each_batch([ldot, &c, lambda, &dc], |a, [ldot, c, lambda, dc], _| {
            a[0] = dot(ldot, c) + dot(lambda, dc);
        });
        if integrate_out {
            let dl = match eqn.out() {
                Some(out) => flow_derivative(&out, t, y_p, f_p),
                None => f_p.clone(),
            };
            a1.for_each_batch([&dl], |a, [dl], lane| {
                a[0] -= channel_output(dl, lane % nchannels);
            });
        }

        // the terms with (s⁻_k, v_k, 0): the derivative of c in the lanes of the directions, and
        // the others in the lanes of μ
        let dir_ctx = lanes.sens_directions().context();
        let (phi_f, phi_p, phi_t) = phi(dir_ctx);
        let mut dc = V::zeros(y_m.len(), dir_ctx.clone());
        hess_with_time_mul(
            &reset,
            y_m,
            t,
            (
                fwd_minus.s,
                lanes.sens_directions(),
                &V::zeros(1, dir_ctx.clone()),
            ),
            (&phi_f, &phi_p, &phi_t),
            &mut dc,
        );
        dc -= &sdot_p;
        let dc = lanes.sens_lanes(&dc);
        let lambda = lanes.lambda_lanes(lambda);
        let mut a0 = lanes.zeros(1);
        a0.for_each_batch([mu, &c, &lambda, &dc], |a, [mu, c, lambda, dc], _| {
            a[0] = dot(mu, c) + dot(lambda, dc);
        });
        if integrate_out {
            let s_p = lanes.sens_lanes(fwd_plus.s);
            let dl = output_derivative(eqn, lanes, t, y_p, &s_p, None);
            a0.for_each_batch([&dl], |a, [dl], lane| {
                a[0] -= channel_output(dl, (lane / nk) % nchannels);
            });
        }
        let (mut w0, mut dq0) = transpose_derivative(
            &reset,
            (t, y_m),
            (&lanes.sens_lanes(fwd_minus.s), lanes.directions(), None),
            (&lambda, mu),
        );
        w0 *= scale(-one);
        dq0 *= scale(-one);

        Ok(Self {
            a0,
            a1: lanes.lambda_lanes(&a1),
            w0,
            w1: lanes.lambda_lanes(&w1),
            dq0,
            dq1: lanes.lambda_lanes(&dq1),
            first,
        })
    }

    /// The values of the first-order jump, and `(D_k (α d), w, dq)`: the first without the
    /// derivative of `d`, and the jumps of `Mᵀμ` and `sg2` without the terms of the root (see
    /// [RootEvent2::finish_jump]). `problem` has the equations before the reset, and `(t, y)` is
    /// the time and the state of `event`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn into_jump<Eqn>(
        self,
        problem: &OdeSolverProblem<Eqn>,
        lanes: &Adjoint2Lanes<V>,
        event: &RootEvent2<V>,
        (t, y): (V::T, &V),
    ) -> (AdjointResetPlus<V>, (V, V, V))
    where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = V::T, V = V, C = V::C>,
    {
        let one = V::T::one();
        let Self {
            first,
            a0: mut da,
            a1,
            w0: mut w,
            w1,
            dq0: mut ddq,
            dq1,
        } = self;
        // `G_yᵀ λ⁺`, the coefficient of `D_k f⁻` in `d D_k α`
        let a_df = lanes.lambda_lanes(first.reset_x());
        // D_k (α d), without the derivative of d (all the values are in the lanes of μ)
        let tau = &event.tau;
        da.batched_axpy(tau, &a1, one);
        da.for_each_batch([&a_df, &event.df], |da, [g, df], _| da[0] += dot(g, df));
        if problem.integrate_out {
            let (nk, nchannels) = (lanes.ndirections(), lanes.nchannels());
            let dl = output_derivative(&problem.eqn, lanes, t, y, &event.xi, Some(tau));
            da.for_each_batch([&dl], |da, [dl], lane| {
                da[0] += channel_output(dl, (lane / nk) % nchannels);
            });
        }
        // the jump W of Mᵀμ, and the jump of sg2, without the terms of the root
        w.batched_axpy(tau, &w1, one);
        ddq.batched_axpy(tau, &dq1, one);
        (first, (da, w, ddq))
    }
}

impl<V: Vector> StateRefMut<'_, V> {
    /// The first stage of the jumps of the first- and the second-order adjoints at a reset: the
    /// values that use the equations `problem` after the reset. `fwd_minus` and `fwd_plus` are the
    /// forward states before and after the reset, with their sensitivities. The state must hold
    /// `λ⁺` and `μ⁺`, and does not change.
    ///
    /// The order of the calls is as for [Self::adjoint_reset_plus]: after this function, change
    /// the equations to those before the reset, make the adjoint equations of the earlier segment
    /// ([OdeSolverProblem::adjoint2_equations]), and call [Self::apply_adjoint2_reset].
    ///
    /// # Errors
    /// Returns an error if the problem has no reset function, or if the forward states do not
    /// hold the sensitivities.
    pub fn adjoint2_reset_plus<LS, Eqn>(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        fwd_minus: &StateRef<'_, V>,
        fwd_plus: &StateRef<'_, V>,
    ) -> Result<Adjoint2ResetPlus<V>, DiffsolError>
    where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        let eqn = &problem.eqn;
        let nchannels = self.s.context().nbatch() / problem.context().nbatch();
        let lanes = Adjoint2Lanes::new(problem, nchannels, false)?;
        if self.s2.context().nbatch() != lanes.context().nbatch() {
            return Err(ode_solver_error!(StateProblemMismatch));
        }
        let t = fwd_minus.t;
        // Mᵀλ⁺ and Mᵀμ⁺ pair with the sensitivities
        let lambda = mass_transpose_mul(eqn, t, self.s);
        let mu = mass_transpose_mul(eqn, t, self.s2);
        let mass = eqn.mass().map(|m| m.matrix(t));
        let algebraic = algebraic_states(mass.as_ref());
        let (ldot, qdot) = first_order_adjoint_rhs(
            eqn,
            algebraic.as_ref(),
            t,
            fwd_plus.y,
            self.s,
            problem.integrate_out,
        );
        Adjoint2ResetPlus::new::<LS, _>(
            problem,
            fwd_minus,
            fwd_plus,
            &lanes,
            (&lambda, &mu),
            (&ldot, &qdot),
        )
    }

    /// The second stage of the jumps of the first- and the second-order adjoints at a reset, with the
    /// forward state `fwd_minus` before the reset (with `y⁻`, `f⁻` and `s⁻`). `problem` and the adjoint
    /// equations are the equations before the reset, and `plus` is from [Self::adjoint2_reset_plus].
    /// The state must hold `λ⁺` and `μ⁺`, and gets `λ⁻` and `μ⁻`.
    ///
    /// The first-order jump is [crate::AdjointOdeSolverMethod::apply_reset_with_adjoint]:
    /// `λ⁻ = G_y^T λ⁺ - r_y^T e α`, with `α = (λ⁺ · c + l⁻ - l⁺) / d` (see
    /// [Self::apply_reset_with_adjoint]). The second-order adjoint `μ_ik` is the
    /// derivative of `λ_i` along `v_k` at a fixed time. The time `τ` of the reset changes with the
    /// parameters, so the jump of `μ` is the derivative of the first-order jump at `τ(p)`, with the
    /// time shift back to the fixed time `τ` (as for the forward jump, see
    /// [Self::apply_reset_with_sens2_mass]). For each lane `(i, k)`:
    ///
    /// ```text
    /// ξ_k   = (s⁻_k + f⁻ τ_k, v_k, τ_k),   ζ_k = (s⁺_k + f⁺ τ_k, v_k, τ_k),   φ = (f⁻, 0, 1)
    /// D_k c = D̃²G[ξ_k, φ] + G_y (ṡ⁻_k + ÿ⁻ τ_k) - (ṡ⁺_k + ÿ⁺ τ_k)
    /// D_k d = D̃²r[ξ_k, φ] + r_y (ṡ⁻_k + ÿ⁻ τ_k)
    /// D_k α = ((μ⁺ + λ̇⁺ τ_k) · c + λ⁺ · D_k c + D̃l⁻[ξ_k] - D̃l⁺[ζ_k] - α D_k d) / d
    /// μ⁻    = G_y^T (μ⁺ + λ̇⁺ τ_k) + Ĥ_G[ξ_k]^T λ⁺ - Ĥ_r[ξ_k]^T e α - r_y^T e D_k α - λ̇⁻ τ_k
    /// Δdq   = G_p^T (μ⁺ + λ̇⁺ τ_k) + Ĥᵖ_G[ξ_k]^T λ⁺ - Ĥᵖ_r[ξ_k]^T e α - r_p^T e D_k α
    ///         + τ_k (q̇⁺ - q̇⁻)
    /// ```
    ///
    /// where `τ_k = -(r_y s⁻_k + r_p v_k) / d` is the time shift of the root, `ṡ = f_y s + f_p v`,
    /// `ÿ = f_y f + f_t`, `λ̇` and `q̇` are the rhs and the output of the first-order adjoint
    /// equations on each side, `D̃` and `D̃²` are the first and second derivatives with time, and
    /// `Ĥ_F[(u, v, a)]^T w = (F_yy[u] + F_yp[v] + a F_yt)^T w` (`Ĥᵖ` is its parameter part). The
    /// running-cost terms `l` are only there if the problem integrates its output. Then `ds`, `ds2`
    /// and the derivatives of the outputs are calculated again.
    ///
    /// With a mass matrix `M` (constant, and not a function of `p`), the adjoint pairs with the
    /// sensitivities through `Mᵀλ`. Thus `λ⁺`, `μ⁺` and `λ̇±` above are `Mᵀλ⁺`, `Mᵀμ⁺` and `Mᵀλ̇±`
    /// (the adjoint rhs, with the algebraic rows 0), `ṡ±` and `ÿ±` are the consistent derivatives,
    /// and the result `W` of the formula for `μ⁻` is the jump of `Mᵀμ⁻`. The first-order jump moves
    /// `w` onto the differential states at `y⁻`, with the impulse `ν = A_aa⁻¹ w_a` on `λ_a` (see
    /// [Self::apply_reset_with_adjoint_mass]). The second-order jump is the derivative
    /// of this along `ξ_k` (the point `(y⁻(τ(p)), p, τ(p))` of the projection moves with `p`):
    ///
    /// ```text
    /// W'   = W - H̃_k ν,          H̃_k ν = -(f_yy[ξ_k] + f_yp[v_k] + τ_k f_yt)ᵀ ν
    /// μ⁻_d = M_dd⁻ᵀ (W'_d - A_da A_aa⁻¹ W'_a)
    /// Δdq += F_{p,a}ᵀ A_aa⁻¹ W'_a + (f_py[ξ_k] + f_pp[v_k] + τ_k f_pt)ᵀ ν
    /// ```
    ///
    /// and the algebraic part of `μ⁻` is solved again.
    ///
    /// The first stage calculates the terms after the reset for `τ_k = 0` and their coefficients of
    /// `τ_k` (see [Adjoint2ResetPlus]), because `τ_k`, `ṡ⁻` and `ÿ⁻` are for the equations before
    /// the reset.
    ///
    /// `adjoint_eqn` and `adjoint2_eqn` must give the forward state before the reset at the reset
    /// time.
    ///
    /// # Errors
    /// Returns an error if the problem has no root function, if `root_idx` is out of bounds, if
    /// the root does not change along the flow, or if `fwd_minus` does not hold the sensitivities.
    pub fn apply_adjoint2_reset<'a, LS, Eqn, Solver>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AdjointEquations<'a, Eqn, Solver>,
        adjoint2_eqn: &mut Adjoint2Equations<'a, Eqn, Solver>,
        root_idx: usize,
        fwd_minus: StateRef<'_, V>,
        plus: Adjoint2ResetPlus<V>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = V::T, V = V, C = V::C> + 'a,
        Solver: OdeSolverMethod<'a, Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        check_forward_sens(problem, &fwd_minus)?;
        let (t, y) = (fwd_minus.t, fwd_minus.y);
        let event = RootEvent2::new::<LS, _>(
            problem,
            adjoint2_eqn.lanes(),
            root_idx,
            &fwd_minus,
            "second-order reset adjoint correction",
        )?;
        let (first, second) = plus.into_jump(problem, adjoint2_eqn.lanes(), &event, (t, y));

        // the first-order jump, with the impulse ν on λ_a and the projection at y⁻
        let jump = self.apply_adjoint_reset_mass_nu::<LS, _, _>(
            problem,
            adjoint_eqn,
            root_idx,
            fwd_minus,
            first,
        )?;

        // μ⁻ is only from the jump of Mᵀμ⁻
        self.s2.fill(V::T::zero());
        self.finish_adjoint2_jump(problem, adjoint2_eqn, &event, (t, y), jump, second)
    }
}
