//! The jump of the second-order forward sensitivities at a reset.

use crate::{
    error::DiffsolError,
    ode_equations::sens2_equations::{hess_with_time_mul, Sens2Lanes},
    ode_solver::root_event::Sens2Event,
    ode_solver::sensitivities_reset::ResetEvent,
    ode_solver_error, scale, Context, LinearSolver, NonLinearOpJacobian,
    OdeEquationsImplicitHessian, OdeSolverProblem, Sens2Equations, SensEquations, StateRefMut,
    Vector,
};
use num_traits::One;

/// The error message of a second-order reset with an event that has no second-order values.
const EVENT_NEEDS_SENS2: &str =
    "the reset event has no second-order values; make it with reset_event_sens2 or reset_event_sens2_mass";

impl<V: Vector> StateRefMut<'_, V> {
    /// Apply a reset operator to the current state and propagate the first- and the
    /// second-order forward sensitivities through a time-dependent root-triggered event
    /// correction (no mass matrix).
    ///
    /// The state must hold the second-order sensitivities of [Sens2Equations] in `s2`. After the
    /// reset, `dy`, `ds` and `ds2` are calculated again for the new `y`, `s` and `s2`. See
    /// [Self::apply_reset_with_sens2_mass] for the jump of `s2`.
    ///
    /// If a mass matrix is present use [`Self::apply_reset_with_sens2_mass`] instead.
    pub fn apply_reset_with_sens2<Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        root_idx: usize,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
    {
        if problem.eqn.mass().is_some() {
            return Err(ode_solver_error!(
                Other,
                "apply_reset_with_sens2 cannot be used with a mass matrix; use apply_reset_with_sens2_mass instead"
            ));
        }
        let event = self.reset_event_sens2(problem, root_idx)?;
        self.apply_reset_event_with_sens2(problem, event)
    }

    /// Apply a reset operator to the current state and propagate the first- and the
    /// second-order forward sensitivities through a time-dependent root-triggered event
    /// correction, with mass-matrix support (semi-explicit DAEs, as
    /// [Self::apply_reset_with_sens_mass]).
    ///
    /// The first-order jump is the one of [Self::apply_reset_with_sens_mass]. The
    /// second-order jump differentiates the event condition `r(y(τ(p)), p, τ(p)) = 0` and the
    /// reset `y⁺(τ(p)) = G(y⁻(τ(p)), p, τ(p))` one more time. For each pair `(k, l)`, with the
    /// directions with time `ξ_k = (s⁻_k + f⁻ τ_k, v_k, τ_k)` and the second derivative with
    /// time `D̃²` (see [Sens2Equations]):
    ///
    /// ```text
    /// X_kl  = w⁻_kl + ṡ⁻_k τ_l + ṡ⁻_l τ_k + ÿ⁻ τ_k τ_l
    /// τ_kl  = -(r_y X_kl + D̃²r[ξ_k, ξ_l]) / d
    /// w⁺_kl = G_y X_kl + D̃²G[ξ_k, ξ_l] - ṡ⁺_k τ_l - ṡ⁺_l τ_k - ÿ⁺ τ_k τ_l + c τ_kl
    /// ```
    ///
    /// where `d = r_y f⁻ + r_t`, `c = G_y f⁻ + G_t - f⁺` and `τ_k` are the values of the
    /// first-order jump, `ṡ = ds` and `ÿ` is the second time derivative of the state. After the
    /// jump, [Self::set_consistent_augmented2] gives `ds2` (and the algebraic part of `s2`).
    pub fn apply_reset_with_sens2_mass<LS, Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        root_idx: usize,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        let event = self.reset_event_sens2_mass::<LS, _>(problem, root_idx)?;
        self.apply_reset_event_with_sens2_mass::<LS, _>(problem, event)
    }

    /// The first stage of a reset with first- and second-order forward sensitivities, for
    /// equations with no mass matrix (see [Self::reset_event_sens2_mass]).
    pub fn reset_event_sens2<Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        root_idx: usize,
    ) -> Result<ResetEvent<V>, DiffsolError>
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
    {
        if problem.eqn.mass().is_some() {
            return Err(ode_solver_error!(
                Other,
                "reset_event_sens2 cannot be used with a mass matrix; use reset_event_sens2_mass instead"
            ));
        }
        self.sens2_event(problem, root_idx, |state, sens| {
            Ok(state.sens_rates_without_mass(problem, sens))
        })
    }

    /// The first stage of a reset with first- and second-order forward sensitivities: the values
    /// before the reset at root `root_idx`, with the equations before the reset. These are `y⁻`,
    /// `f⁻`, `s⁻`, `τ_k`, and `X_kl` and `τ_kl` of [Self::apply_reset_with_sens2_mass]. The
    /// first-order sensitivities are made consistent; the other values of the state do not
    /// change.
    ///
    /// The order of the calls is as for [Self::reset_event_sens]: change the equations after
    /// this function, then call [Self::apply_reset_event_with_sens2_mass].
    ///
    /// # Errors
    /// As [Self::reset_event_sens].
    pub fn reset_event_sens2_mass<LS, Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        root_idx: usize,
    ) -> Result<ResetEvent<V>, DiffsolError>
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        self.sens2_event(problem, root_idx, |state, sens| {
            state.sens_rates::<LS, _>(problem, sens)
        })
    }

    /// The second stage of a reset with first- and second-order forward sensitivities, for
    /// equations with no mass matrix (see [Self::apply_reset_event_with_sens2_mass]).
    pub fn apply_reset_event_with_sens2<Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        event: ResetEvent<V>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
    {
        self.apply_sens2_event(
            problem,
            event,
            |state, sens| Ok(state.sens_rates_without_mass(problem, sens)),
            |state| state.apply_reset::<Eqn>(problem),
            |state, sens2| {
                state.set_consistent_augmented2_without_mass(sens2);
                Ok(())
            },
        )
    }

    /// The second stage of a reset with first- and second-order forward sensitivities: apply the
    /// reset of `problem` (the equations after the reset) to the state and its sensitivities,
    /// with the `event` from [Self::reset_event_sens2_mass]. This calculates the terms with
    /// `G`, `c`, `ṡ⁺` and `ÿ⁺` of [Self::apply_reset_with_sens2_mass], and then `ds` and `ds2`.
    ///
    /// # Errors
    /// Returns an error if the problem has no reset function, or if `event` has no second-order
    /// values (it is from [Self::reset_event_sens]).
    pub fn apply_reset_event_with_sens2_mass<LS, Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        event: ResetEvent<V>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        self.apply_sens2_event(
            problem,
            event,
            |state, sens| state.sens_rates::<LS, _>(problem, sens),
            |state| state.apply_reset_with_mass::<LS, Eqn>(problem),
            |state, sens2| state.set_consistent_augmented2::<LS, _, _>(problem, sens2),
        )
    }

    /// Make the first-order sensitivities consistent, and return `ÿ`.
    fn sens_rates<LS, Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        sens_eqn: &mut SensEquations<'_, Eqn>,
    ) -> Result<V, DiffsolError>
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        self.set_consistent_augmented::<LS, _, _>(problem, sens_eqn)?;
        let mut ydd = V::zeros(self.y.len(), problem.context().clone());
        self.second_time_derivative::<LS, _>(problem, &mut ydd)?;
        Ok(ydd)
    }

    /// [Self::sens_rates] for equations with no mass matrix.
    fn sens_rates_without_mass<Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        sens_eqn: &mut SensEquations<'_, Eqn>,
    ) -> V
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
    {
        self.set_consistent_augmented_without_mass(sens_eqn);
        let mut ydd = V::zeros(self.y.len(), problem.context().clone());
        self.second_time_derivative_without_mass(problem, &mut ydd);
        ydd
    }

    /// The shared part of [Self::reset_event_sens2] and [Self::reset_event_sens2_mass]. `sens_rates`
    /// is [Self::sens_rates] or [Self::sens_rates_without_mass].
    fn sens2_event<'p, Eqn>(
        &mut self,
        problem: &'p OdeSolverProblem<Eqn>,
        root_idx: usize,
        sens_rates: impl FnOnce(&mut Self, &mut SensEquations<'p, Eqn>) -> Result<V, DiffsolError>,
    ) -> Result<ResetEvent<V>, DiffsolError>
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
        V: 'p,
    {
        // these check the seed and the pairs, so make them before the state changes
        let mut sens_eqn = SensEquations::new(problem)?;
        let sens2_eqn = Sens2Equations::new(problem)?;
        let lanes = sens2_eqn.lanes();
        let nbatch = problem.context().nbatch();
        if self.s2.context().nbatch() != nbatch * lanes.npairs() {
            return Err(ode_solver_error!(StateProblemMismatch));
        }

        // ṡ⁻ from the equations at (y⁻, s⁻), not the interpolated ds, and ÿ⁻. `X_kl` uses all of
        // ṡ⁻ and ÿ⁻, with their algebraic parts
        let ydd = sens_rates(self, &mut sens_eqn)?;

        // (after `sens_rates`, which can change the algebraic part of s⁻)
        let (mut event, d) = self.sens_event(problem, root_idx)?;
        let root_op = problem.eqn.root().expect("a root operator");
        event.sens2 = Some(Sens2Event::new(
            &root_op,
            lanes,
            root_idx,
            *self.t,
            (&event.y_minus, &event.f_minus, &ydd),
            (&event.s_minus, self.ds, self.s2),
            (&event.tau, &d),
        ));
        Ok(event)
    }

    /// The shared part of [Self::apply_reset_event_with_sens2] and
    /// [Self::apply_reset_event_with_sens2_mass]. `sens_rates` is
    /// [Self::sens_rates] or [Self::sens_rates_without_mass], and the other closures reset `y` and
    /// `dy`, and make the second-order sensitivities consistent.
    fn apply_sens2_event<'p, Eqn>(
        &mut self,
        problem: &'p OdeSolverProblem<Eqn>,
        mut event: ResetEvent<V>,
        sens_rates: impl FnOnce(&mut Self, &mut SensEquations<'p, Eqn>) -> Result<V, DiffsolError>,
        reset_state: impl FnOnce(&mut Self) -> Result<(), DiffsolError>,
        consistent_sens2: impl FnOnce(
            &mut Self,
            &mut Sens2Equations<'p, Eqn>,
        ) -> Result<(), DiffsolError>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
        V: 'p,
    {
        let sens2 = event
            .sens2
            .take()
            .ok_or_else(|| ode_solver_error!(Other, EVENT_NEEDS_SENS2))?;
        // these check the seed and the pairs, so make them before the state changes
        let mut sens_eqn = SensEquations::new(problem)?;
        let mut sens2_eqn = Sens2Equations::new(problem)?;

        let c = self.apply_sens_event(problem, &event, reset_state)?;
        // s⁺ and ṡ⁺, and ÿ⁺
        let ydd_plus = sens_rates(self, &mut sens_eqn)?;

        self.sens2_jump(
            problem,
            sens2_eqn.lanes(),
            &event.y_minus,
            sens2,
            (&c, &ydd_plus),
        );
        consistent_sens2(self, &mut sens2_eqn)
    }

    /// The second-order jump of [Self::apply_reset_with_sens2_mass], for all pairs at once on
    /// the pair lanes: `s2` holds `w⁺` on exit. `ds` must hold `ṡ⁺`, and `y` is `y⁻`.
    ///
    /// The derivation: `Y_kl = X_kl + f⁻ τ_kl` is the second derivative of `y⁻(τ(p))`, and
    /// `Z_kl = G_y Y_kl + G_t τ_kl + D̃²G[ξ_k, ξ_l]` is the second derivative of `y⁺(τ(p))`. The
    /// time shift back to the fixed time `τ` gives
    /// `w⁺_kl = Z_kl - ṡ⁺_k τ_l - ṡ⁺_l τ_k - ÿ⁺ τ_k τ_l - f⁺ τ_kl`, and the `τ_kl` terms then
    /// give `c τ_kl`. `τ_kl` is from the second derivative of the event condition,
    /// `r_y Y_kl + r_t τ_kl + D̃²r[ξ_k, ξ_l] = 0`.
    fn sens2_jump<Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        lanes: &Sens2Lanes<V>,
        y: &V,
        event: Sens2Event<V>,
        (c, ydd_plus): (&V, &V),
    ) where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
    {
        // apply_sens_event has checked that it is there
        let reset_op = problem.eqn.reset().expect("a reset operator");
        let nstates = y.len();
        let one = V::T::one();
        let t = *self.t;

        let Sens2Event {
            y1,
            y2,
            mut tau1,
            mut tau2,
            mut tau12,
            x,
            tau_kl,
        } = event;
        let (mut ds_plus1, mut ds_plus2) = (lanes.zeros(nstates), lanes.zeros(nstates));
        lanes.gather_sens(self.ds, &mut ds_plus1, &mut ds_plus2);
        let (v1, v2) = lanes.directions();

        // w⁺ = G_y X + D̃²G[ξ_k, ξ_l] - ṡ⁺_k τ_l - ṡ⁺_l τ_k - ÿ⁺ τ_k τ_l + c τ_kl
        let mut d2 = lanes.zeros(nstates);
        hess_with_time_mul(&reset_op, y, t, (&y1, v1, &tau1), (&y2, v2, &tau2), &mut d2);
        let w = &mut *self.s2;
        reset_op.jac_mul_inplace(y, t, &x, w);
        *w += &d2;
        for tau in [&mut tau1, &mut tau2, &mut tau12] {
            *tau *= scale(-one);
        }
        w.batched_axpy(&tau2, &ds_plus1, one);
        w.batched_axpy(&tau1, &ds_plus2, one);
        w.batched_axpy(&tau12, ydd_plus, one);
        w.batched_axpy(&tau_kl, c, one);
    }
}
