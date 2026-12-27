//! The jump of the first-order forward sensitivities at a reset.

use crate::{
    error::DiffsolError,
    ode_equations::sens_equations::{check_sens_seed_and_atol, ParamTerm},
    ode_solver::root_event::{flow_derivative, root_flow_denominator, root_time_sens, Sens2Event},
    ode_solver_error, Context, LinearSolver, NonLinearOpJacobian, OdeEquationsImplicitSens,
    OdeSolverProblem, SensEquations, StateRefMut, Vector,
};
use num_traits::One;

/// The error message of a first-order reset on a solver of the second-order sensitivities.
pub(crate) const RESET_NEEDS_SENS2: &str =
    "apply_reset_with_sens does not change the second-order sensitivities; use apply_reset_with_sens2 instead";

/// The values before a reset that the jump of the forward sensitivities uses, from
/// [StateRefMut::reset_event_sens] or [StateRefMut::reset_event_sens2_mass].
///
/// The event owns its values, so you can change the equations (for example the model index, with
/// [crate::OdeEquations::set_model_index]) before you apply the reset with
/// [StateRefMut::apply_reset_event_with_sens_mass] or
/// [StateRefMut::apply_reset_event_with_sens2_mass].
pub struct ResetEvent<V: Vector> {
    /// the state `y⁻` before the reset
    pub(crate) y_minus: V,
    /// `f⁻ = dy⁻`
    pub(crate) f_minus: V,
    /// the sensitivities `s⁻` before the reset (one lane per (batch, direction))
    pub(crate) s_minus: V,
    /// the time shift `τ_k` of the root, one value per (batch, direction)
    pub(crate) tau: V,
    /// the values of the second-order jump, if the event has them
    pub(crate) sens2: Option<Sens2Event<V>>,
}

/// The change of the flow at a reset `y⁺ = G(y⁻, t)`: `c = G_y f⁻ + G_t - f⁺`, with `f⁻` and
/// `f⁺` the time derivatives of the state before and after the reset. The forward and the
/// adjoint corrections at a reset both use it.
pub(crate) fn reset_correction<V, G>(
    reset_op: &G,
    t: V::T,
    y_minus: &V,
    f_minus: &V,
    f_plus: &V,
) -> V
where
    V: Vector,
    G: NonLinearOpJacobian<V = V, T = V::T, C = V::C>,
{
    let mut c = flow_derivative(reset_op, t, y_minus, f_minus);
    c -= f_plus;
    c
}

impl<V: Vector> StateRefMut<'_, V> {
    /// Apply a reset operator to the current state and propagate sensitivities through a
    /// time-dependent root-triggered event correction (no mass matrix).
    ///
    /// After the reset, `dy`, `ds` and the output derivatives `dg` and `dsg` are calculated again
    /// for the new `y` and `s`.
    ///
    /// This function uses `problem` for both sides of the event. If the equations change at the
    /// reset (for example the model index), use the two stages [Self::reset_event_sens] and
    /// [Self::apply_reset_event_with_sens].
    ///
    /// If a mass matrix is present use [`Self::apply_reset_with_sens_mass`] instead.
    pub fn apply_reset_with_sens<Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        root_idx: usize,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens<T = V::T, V = V, C = V::C>,
    {
        if problem.eqn.mass().is_some() {
            return Err(ode_solver_error!(
                Other,
                "apply_reset_with_sens cannot be used with a mass matrix; use apply_reset_with_sens_mass instead"
            ));
        }
        let event = self.reset_event_sens(problem, root_idx)?;
        self.apply_reset_event_with_sens(problem, event)
    }

    /// Apply a reset operator to the current state and propagate sensitivities through a
    /// time-dependent root-triggered event correction, with mass-matrix support.
    ///
    /// Like [`Self::apply_reset_with_sens`] but also handles DAE problems with a mass matrix:
    /// after the reset it calls [`Self::set_consistent`] and
    /// [`Self::set_consistent_augmented`].
    pub fn apply_reset_with_sens_mass<LS, Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        root_idx: usize,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        let event = self.reset_event_sens(problem, root_idx)?;
        self.apply_reset_event_with_sens_mass::<LS, _>(problem, event)
    }

    /// The first stage of a reset with forward sensitivities: the values before the reset at root
    /// `root_idx`, for equations with or without a mass matrix. The state does not change.
    ///
    /// Use the two stages, and not [Self::apply_reset_with_sens_mass], if the equations change at
    /// the reset (for example the model index `N` of a DiffSL model). The derivatives of the
    /// root function and `f⁻` are for the equations before the reset, and the reset function and
    /// all values after the reset are for the equations after it:
    ///
    /// 1. call this function with the old equations,
    /// 2. change the equations (`problem.eqn_mut().set_model_index(..)`),
    /// 3. call [Self::apply_reset_event_with_sens_mass] with the new equations.
    ///
    /// # Errors
    /// Returns an error if the problem has no root function, if `root_idx` is out of bounds, if
    /// the root does not change along the flow, or if the sensitivities of the state do not
    /// agree with the problem.
    pub fn reset_event_sens<Eqn>(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        root_idx: usize,
    ) -> Result<ResetEvent<V>, DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens<T = V::T, V = V, C = V::C>,
    {
        Ok(self.sens_event(problem, root_idx)?.0)
    }

    /// The second stage of a reset with forward sensitivities, for equations with no mass matrix:
    /// apply the reset of `problem` (the equations after the reset) to the state and its
    /// sensitivities, with the `event` from [Self::reset_event_sens]. Then `dy`, `ds`, `dg` and
    /// `dsg` are calculated again.
    ///
    /// # Errors
    /// Returns an error if the problem has a mass matrix or no reset function, or if `event` is
    /// for the second-order sensitivities.
    pub fn apply_reset_event_with_sens<Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        event: ResetEvent<V>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens<T = V::T, V = V, C = V::C>,
    {
        if event.sens2.is_some() {
            return Err(ode_solver_error!(Other, RESET_NEEDS_SENS2));
        }
        // checks the seed, so make it before the state changes
        let mut augmented_eqn = SensEquations::new(problem)?;
        self.apply_sens_event(problem, &event, |state| state.apply_reset::<Eqn>(problem))?;
        // the reset changes s, so ds = f_y s + f_p and dsg are calculated again
        self.set_consistent_augmented_without_mass(&mut augmented_eqn);
        Ok(())
    }

    /// [Self::apply_reset_event_with_sens] for equations with or without a mass matrix: after
    /// the reset it calls [`Self::set_consistent`] and [`Self::set_consistent_augmented`].
    pub fn apply_reset_event_with_sens_mass<LS, Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        event: ResetEvent<V>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        if event.sens2.is_some() {
            return Err(ode_solver_error!(Other, RESET_NEEDS_SENS2));
        }
        // checks the seed, so make it before the state changes
        let mut augmented_eqn = SensEquations::new(problem)?;
        self.apply_sens_event(problem, &event, |state| {
            state.apply_reset_with_mass::<LS, Eqn>(problem)
        })?;
        // the reset changes s, so ds and dsg are made consistent again
        self.set_consistent_augmented::<LS, _, _>(problem, &mut augmented_eqn)
    }

    /// The first-order values of [ResetEvent], and `d = r_y f⁻ + r_t` of the root.
    pub(crate) fn sens_event<Eqn>(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        root_idx: usize,
    ) -> Result<(ResetEvent<V>, V), DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens<T = V::T, V = V, C = V::C>,
    {
        check_sens_seed_and_atol(problem)?;
        let root_op = problem.eqn.root().ok_or_else(|| {
            ode_solver_error!(Other, "No root operator configured for this problem")
        })?;
        let nbatch = problem.context().nbatch();
        if self.s.context().nbatch() != nbatch * problem.nsens_directions() {
            return Err(ode_solver_error!(StateProblemMismatch));
        }
        let (t, y, f, s) = (*self.t, &*self.y, &*self.dy, &*self.s);
        let what = "reset sensitivity correction";
        let d = root_flow_denominator(&root_op, root_idx, t, y, f, what)?;
        let seed = problem.sens_seed.as_ref();
        let tau = root_time_sens(&root_op, root_idx, t, y, s, seed, &d);
        let event = ResetEvent {
            y_minus: y.clone(),
            f_minus: f.clone(),
            s_minus: s.clone(),
            tau,
            sens2: None,
        };
        Ok((event, d))
    }

    /// The shared part of [`Self::apply_reset_event_with_sens`] and
    /// [`Self::apply_reset_event_with_sens_mass`]: `reset_state` resets `y` and `dy`, and this
    /// function applies the event correction to all sensitivity channels. It returns
    /// `c = G_y f⁻ + G_t - f⁺`, for the second-order jump.
    pub(crate) fn apply_sens_event<Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        event: &ResetEvent<V>,
        reset_state: impl FnOnce(&mut Self) -> Result<(), DiffsolError>,
    ) -> Result<V, DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens<T = V::T, V = V, C = V::C>,
    {
        let reset_op = problem.eqn.reset().ok_or_else(|| {
            ode_solver_error!(Other, "No reset operator configured for this problem")
        })?;
        let (t, y, s) = (*self.t, &event.y_minus, &event.s_minus);

        reset_state(self)?;

        let c = reset_correction(&reset_op, t, y, &event.f_minus, &*self.dy);

        // apply the reset to all sensitivity channels (shared reset Jacobians and `c`)
        let mut reset_p = ParamTerm::<Eqn::M>::new(&reset_op, problem.sens_seed.as_ref());
        reset_op.jac_mul_inplace(y, t, s, self.s);
        reset_p.update(&reset_op, y, t);
        reset_p.add_to(self.s);
        self.s.batched_axpy(&event.tau, &c, V::T::one());
        Ok(c)
    }
}
