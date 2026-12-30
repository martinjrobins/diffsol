use super::adjoint::AdjointOdeSolverMethod;
use super::method::AugmentedOdeSolverMethod;
use super::runge_kutta::Rk;
use super::sensitivities::SensitivitiesOdeSolverMethod;
use super::step_ad::StepVjp;
use super::step_ad2::StepVjp2;
use crate::error::{DiffsolError, OdeSolverError};
use crate::ode_solver::OdeSolverStatistics;
use crate::vector::VectorRef;
use crate::NoAug;
use crate::OdeEquationsImplicitAdjoint;
use crate::OdeEquationsImplicitSecondOrderAdjoint;
use crate::OdeEquationsImplicitSens;
use crate::OdeSolverStopReason;
use crate::RkState;
use crate::SensEquations;
use crate::Tableau;
use crate::{
    ode_solver_error, AugmentedOdeEquations, AugmentedOdeEquations2, DefaultDenseMatrix,
    DenseMatrix, ExplicitRkConfig, OdeEquations, OdeSolverMethod, OdeSolverProblem, OdeSolverState,
    Op, StateRef, StateRefMut,
};
use log::debug;
use num_traits::{One, ToPrimitive};

impl<'a, Eqn, M, AugEqn, Aug2Eqn> AugmentedOdeSolverMethod<'a, Eqn, AugEqn>
    for ExplicitRk<'a, Eqn, M, AugEqn, Aug2Eqn>
where
    Eqn: OdeEquations,
    AugEqn: AugmentedOdeEquations<Eqn>,
    Aug2Eqn: AugmentedOdeEquations2<Eqn>,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
{
    fn into_state_and_eqn(self) -> (Self::State, Option<AugEqn>) {
        (self.rk.into_state(), self.augmented_eqn)
    }
    fn augmented_eqn(&self) -> Option<&AugEqn> {
        self.augmented_eqn.as_ref()
    }
    fn augmented_eqn_mut(&mut self) -> Option<&mut AugEqn> {
        self.augmented_eqn.as_mut()
    }
    fn state_and_augmented_eqn_mut(&mut self) -> Option<(StateRefMut<'_, Eqn::V>, &mut AugEqn)> {
        let state = self.rk.state_mut().as_mut();
        let augmented_eqn = self.augmented_eqn.as_mut()?;
        Some((state, augmented_eqn))
    }
}

impl<'a, Eqn, M> SensitivitiesOdeSolverMethod<'a, Eqn>
    for ExplicitRk<'a, Eqn, M, SensEquations<'a, Eqn>>
where
    Eqn: OdeEquationsImplicitSens + 'a,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
{
}

impl<'a, Eqn, M, Solver, Aug2Eqn> AdjointOdeSolverMethod<'a, Eqn, Solver>
    for ExplicitRk<'a, Eqn, M, crate::AdjointEquations<'a, Eqn, Solver>, Aug2Eqn>
where
    Eqn: crate::OdeEquationsImplicitAdjoint + 'a,
    Solver: OdeSolverMethod<'a, Eqn>,
    Aug2Eqn: AugmentedOdeEquations2<Eqn>,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
{
}

/// An explicit Runge-Kutta method.
///
/// The particular method is defined by the [Tableau] used to create the solver.
/// If the `beta` matrix of the [Tableau] is present this is used for interpolation, otherwise hermite interpolation is used.
///
/// Restrictions:
/// - The upper triangular and diagonal parts of the `a` matrix must be zero (i.e. explicit).
/// - The last row of the `a` matrix must be the same as the `b` vector, and the last element of the `c` vector must be 1 (i.e. a stiffly accurate method)
pub struct ExplicitRk<
    'a,
    Eqn,
    M = <<Eqn as Op>::V as DefaultDenseMatrix>::M,
    AugmentedEqn = NoAug<Eqn>,
    Aug2Eqn = NoAug<Eqn>,
> where
    Eqn: OdeEquations,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    AugmentedEqn: AugmentedOdeEquations<Eqn>,
    Aug2Eqn: AugmentedOdeEquations2<Eqn>,
{
    rk: Rk<'a, Eqn, M>,
    augmented_eqn: Option<AugmentedEqn>,
    /// The second augmented equations (see [AugmentedOdeEquations2]), solved after
    /// `augmented_eqn`
    aug2: Option<Aug2Eqn>,
    config: ExplicitRkConfig<Eqn::T>,
}

impl<Eqn, M, AugmentedEqn, Aug2Eqn> Clone for ExplicitRk<'_, Eqn, M, AugmentedEqn, Aug2Eqn>
where
    Eqn: OdeEquations,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T>,
    AugmentedEqn: AugmentedOdeEquations<Eqn>,
    Aug2Eqn: AugmentedOdeEquations2<Eqn>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
    fn clone(&self) -> Self {
        Self {
            rk: self.rk.clone(),
            augmented_eqn: self.augmented_eqn.clone(),
            aug2: self.aug2.clone(),
            config: self.config.clone(),
        }
    }
}

impl<'a, Eqn, M, AugmentedEqn> ExplicitRk<'a, Eqn, M, AugmentedEqn>
where
    Eqn: OdeEquations,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    AugmentedEqn: AugmentedOdeEquations<Eqn>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
    pub fn new(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<Eqn::V, M>,
        tableau: Tableau<Eqn::T>,
    ) -> Result<Self, DiffsolError> {
        Rk::<Eqn, M>::check_explicit_rk(problem, &tableau)?;
        Ok(Self {
            rk: Rk::new(problem, state, tableau)?,
            augmented_eqn: None,
            aug2: None,
            config: ExplicitRkConfig::new(&problem.ode_options),
        })
    }

    pub fn new_augmented(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<Eqn::V, M>,
        tableau: Tableau<Eqn::T>,
        augmented_eqn: AugmentedEqn,
    ) -> Result<Self, DiffsolError> {
        Self::_new_augmented(problem, state, tableau, augmented_eqn, None)
    }
}

impl<'a, Eqn, M, AugmentedEqn, Aug2Eqn> ExplicitRk<'a, Eqn, M, AugmentedEqn, Aug2Eqn>
where
    Eqn: OdeEquations,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    AugmentedEqn: AugmentedOdeEquations<Eqn>,
    Aug2Eqn: AugmentedOdeEquations2<Eqn>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
    /// The second augmented equations (see [AugmentedOdeEquations2]), if any.
    pub fn augmented2_eqn(&self) -> Option<&Aug2Eqn> {
        self.aug2.as_ref()
    }

    /// The state, the augmented equations and the second augmented equations, to change the
    /// state with the equations (for example to make it consistent after a change), if the
    /// solver has both augmented equations.
    pub(crate) fn state_and_augmented_eqns_mut(
        &mut self,
    ) -> Option<(StateRefMut<'_, Eqn::V>, &mut AugmentedEqn, &mut Aug2Eqn)> {
        let augmented_eqn = self.augmented_eqn.as_mut()?;
        let aug2 = self.aug2.as_mut()?;
        Some((self.rk.state_mut().as_mut(), augmented_eqn, aug2))
    }

    /// A solver for the main equations, the augmented equations `augmented_eqn`, and the second
    /// augmented equations `aug2` (see [AugmentedOdeEquations2]), which the solver solves after
    /// `augmented_eqn` at each stage.
    ///
    /// # Errors
    /// Returns an error if `augmented_eqn` or `aug2` does not integrate the main equations, if
    /// `aug2` has an output or error control, or if the state does not hold the state of `aug2`.
    pub fn new_augmented2(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<Eqn::V, M>,
        tableau: Tableau<Eqn::T>,
        augmented_eqn: AugmentedEqn,
        aug2: Aug2Eqn,
    ) -> Result<Self, DiffsolError> {
        Self::_new_augmented(problem, state, tableau, augmented_eqn, Some(aug2))
    }

    fn _new_augmented(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<Eqn::V, M>,
        tableau: Tableau<Eqn::T>,
        augmented_eqn: AugmentedEqn,
        aug2: Option<Aug2Eqn>,
    ) -> Result<Self, DiffsolError> {
        Rk::<Eqn, M>::check_explicit_rk(problem, &tableau)?;
        let mut rk = Rk::new_augmented(problem, state, tableau, &augmented_eqn)?;
        if let Some(aug2) = aug2.as_ref() {
            rk.set_augmented2(&augmented_eqn, aug2)?;
        }
        Ok(Self {
            rk,
            augmented_eqn: Some(augmented_eqn),
            aug2,
            config: ExplicitRkConfig::new(&problem.ode_options),
        })
    }
}

impl<'a, Eqn, M, AugmentedEqn, Aug2Eqn> OdeSolverMethod<'a, Eqn>
    for ExplicitRk<'a, Eqn, M, AugmentedEqn, Aug2Eqn>
where
    Eqn: OdeEquations,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    AugmentedEqn: AugmentedOdeEquations<Eqn>,
    Aug2Eqn: AugmentedOdeEquations2<Eqn>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
    type State = RkState<Eqn::V, M>;
    type Config = ExplicitRkConfig<Eqn::T>;
    type LS = crate::NoLinearSolver;

    fn config(&self) -> &ExplicitRkConfig<Eqn::T> {
        &self.config
    }

    fn config_mut(&mut self) -> &mut ExplicitRkConfig<Eqn::T> {
        &mut self.config
    }

    fn get_statistics(&self) -> &OdeSolverStatistics {
        self.rk.get_statistics()
    }

    fn problem(&self) -> &'a OdeSolverProblem<Eqn> {
        self.rk.problem()
    }

    fn jacobian(&self) -> Option<std::cell::Ref<'_, <Eqn>::M>> {
        None
    }

    fn mass(&self) -> Option<std::cell::Ref<'_, <Eqn>::M>> {
        None
    }

    fn order(&self) -> usize {
        self.rk.order()
    }

    fn set_state(&mut self, state: Self::State) {
        self.rk.set_state(state);
    }

    fn into_state(self) -> RkState<Eqn::V, M> {
        self.rk.into_state()
    }

    fn checkpoint(&mut self) -> Self::State {
        self.rk.checkpoint()
    }

    fn state_clone(&self) -> Self::State {
        self.rk.state().clone()
    }

    fn step(&mut self) -> Result<OdeSolverStopReason<Eqn::T>, DiffsolError> {
        if self.rk.get_statistics().number_of_steps >= self.config.maximum_number_timesteps {
            return Err(OdeSolverError::TooManyTimesteps {
                time: self.rk.state().t.to_f64().unwrap(),
                num_steps: self.rk.get_statistics().number_of_steps,
            }
            .into());
        }
        if let Some(reason) = self.rk.check_tstop()? {
            return Ok(reason);
        }
        let mut h = self.rk.start_step()?;
        debug!(
            "Starting Explicit RK step at t = {:?} with h = {:?}",
            self.state().t,
            h
        );
        let fixed_step = self.problem().ode_options.fixed_step;

        // loop until step is accepted
        let mut nattempts = 0;
        let (factor, error_norm) = loop {
            // start a step attempt
            self.rk.start_step_attempt(h, self.augmented_eqn.as_mut());
            for i in 1..self.rk.tableau().s() {
                self.rk
                    .do_stage(i, h, self.augmented_eqn.as_mut(), self.aug2.as_mut());
            }
            if fixed_step {
                // no error control: accept the step
                break (Eqn::T::one(), <Eqn::T as num_traits::Zero>::zero());
            }
            let error_norm =
                self.rk
                    .error_norm(h, self.augmented_eqn.as_ref(), |_err: &mut Eqn::V| Ok(()))?;
            let factor = self.rk.factor(
                error_norm,
                1.0,
                self.config.minimum_timestep_shrink,
                self.config.maximum_timestep_shrink,
                self.config.minimum_timestep_growth,
                self.config.maximum_timestep_growth,
            );
            if error_norm < Eqn::T::one() {
                debug!("Step accepted with error norm = {:?}", error_norm);
                break (factor, error_norm);
            }
            h = super::config::limit_timestep(h, factor, self.config.maximum_timestep)?;
            nattempts += 1;
            debug!(
                "Step rejected with error norm = {:?}, reducing h to {:?}",
                error_norm, h
            );
            self.rk.reset_prev_error();
            self.rk.error_test_fail(
                h,
                nattempts,
                self.config.maximum_error_test_failures,
                self.config.minimum_timestep,
            )?;
        };
        let new_h = if fixed_step {
            h
        } else {
            super::config::limit_timestep(h, factor, self.config.maximum_timestep)?
        };
        self.rk.set_prev_error(error_norm);
        self.rk.step_accepted(h, new_h, false)
    }

    fn set_stop_time(&mut self, tstop: <Eqn as Op>::T) -> Result<(), DiffsolError> {
        self.rk.set_stop_time(tstop)
    }

    fn interpolate_sens_inplace(
        &self,
        t: <Eqn as Op>::T,
        sens: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        self.rk.interpolate_sens_inplace(t, sens)
    }

    fn interpolate_sens2_inplace(
        &self,
        t: <Eqn as Op>::T,
        sens2: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        self.rk.interpolate_sens2_inplace(t, sens2)
    }

    fn interpolate_inplace(&self, t: <Eqn>::T, y: &mut Eqn::V) -> Result<(), DiffsolError> {
        self.rk.interpolate_inplace(t, y)
    }

    fn interpolate_dy_inplace(&self, t: <Eqn>::T, dy: &mut Eqn::V) -> Result<(), DiffsolError> {
        self.rk.interpolate_dy_inplace(t, dy)
    }

    fn interpolate_out_inplace(&self, t: <Eqn>::T, g: &mut Eqn::V) -> Result<(), DiffsolError> {
        self.rk.interpolate_out_inplace(t, g)
    }

    fn state(&self) -> StateRef<'_, Eqn::V> {
        self.rk.state().as_ref()
    }

    fn state_mut(&mut self) -> StateRefMut<'_, Eqn::V> {
        self.rk.state_mut().as_mut()
    }

    fn state_mut_back(&mut self, t: Eqn::T) -> Result<(), DiffsolError> {
        self.rk.state_mut_back(t)?;
        // make the interpolated derivatives consistent, as for BDF (the explicit solver has no
        // mass matrix, so this needs no linear solve)
        let integrate_main_eqn = self
            .augmented_eqn
            .as_ref()
            .is_none_or(|aug| aug.integrate_main_eqn());
        if integrate_main_eqn {
            let problem = self.rk.problem();
            let mut state = self.rk.state_mut().as_mut();
            state.set_consistent_without_mass(problem);
            if let Some(aug) = self.augmented_eqn.as_mut() {
                state.set_consistent_augmented_without_mass(aug);
            }
            if let Some(aug2) = self.aug2.as_mut() {
                state.set_consistent_augmented2_without_mass(aug2);
            }
        }
        Ok(())
    }
}

impl<'a, Eqn, M, AugmentedEqn> StepVjp<'a, Eqn> for ExplicitRk<'a, Eqn, M, AugmentedEqn>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    AugmentedEqn: AugmentedOdeEquations<Eqn>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
    /// The cotangent is an [RkState] whose `y`, `dy` and `diff` are read, as cotangents of the
    /// state, its derivative and the step's stage increments (which [Self::interpolate_vjp] adds
    /// to). On return `y` and `dy` hold the cotangents at the start of the step; its `diff` is
    /// zero. The stages are explicit, so there are no linear solves.
    fn step_vjp(
        &mut self,
        end: &Self::State,
        cotangent: &mut Self::State,
        p_bar: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        self.check_step_differentiable()?;
        let step = self.rk.vjp_check_inputs(end, cotangent, p_bar)?;
        self.rk.vjp_start(step, cotangent, p_bar);
        // the stages of step(), in reverse: each is explicit, so its transposed solve is
        // w = k_bar, as vjp_stage_rhs gives it
        for i in (1..self.rk.tableau().s()).rev() {
            self.rk.vjp_stage_rhs(i, cotangent);
            self.rk.vjp_stage_value(i, end);
            self.rk.vjp_stage_inputs(i, step, cotangent, p_bar);
        }
        self.rk.vjp_finish(step, cotangent);
        Ok(())
    }

    fn interpolate_vjp(
        &self,
        end: &Self::State,
        t: Eqn::T,
        y_bar: &Eqn::V,
        cotangent: &mut Self::State,
    ) -> Result<(), DiffsolError> {
        self.check_step_differentiable()?;
        self.rk.interpolate_vjp(end, t, y_bar, cotangent)
    }
}

impl<'a, Eqn, M, AugmentedEqn> StepVjp2<'a, Eqn> for ExplicitRk<'a, Eqn, M, AugmentedEqn>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint + 'a,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    AugmentedEqn: AugmentedOdeEquations<Eqn>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
    fn solves_augmented(&self) -> bool {
        self.augmented_eqn.is_some()
    }

    /// The cotangents are as for [StepVjp::step_vjp].
    fn step_vjp2(
        &mut self,
        end: &Self::State,
        lambda: &mut Self::State,
        mu: &mut Self::State,
        p_bar: &mut Eqn::V,
        p_bar2: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        self.check_step_differentiable()?;
        let (step, mut work) = self
            .rk
            .vjp2_check_inputs(end, (lambda, p_bar), (mu, p_bar2))?;
        self.rk.vjp_start(step, lambda, p_bar);
        self.rk.vjp_start(step, mu, p_bar2);
        for i in (1..self.rk.tableau().s()).rev() {
            self.rk.vjp_stage_value(i, end);
            self.rk.vjp_stage_rhs(i, lambda);
            self.rk.vjp_stage_inputs(i, step, lambda, p_bar);
            self.rk
                .vjp2_stage_forcing(i, step, end, lambda, (&mut *mu, &mut *p_bar2), &mut work);
            self.rk.vjp_stage_rhs(i, mu);
            self.rk.vjp_stage_inputs(i, step, mu, p_bar2);
        }
        self.rk.vjp_finish(step, lambda);
        self.rk.vjp_finish(step, mu);
        self.rk.vjp2_work = Some(work);
        Ok(())
    }
}

impl<'a, Eqn, M, AugmentedEqn> ExplicitRk<'a, Eqn, M, AugmentedEqn>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    AugmentedEqn: AugmentedOdeEquations<Eqn>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
    /// Fail with `StepDifferentiationNotSupported` if the steps do not integrate the main
    /// equations, which [StepVjp] differentiates.
    fn check_step_differentiable(&self) -> Result<(), DiffsolError> {
        if !self
            .augmented_eqn
            .as_ref()
            .map(|eqn| eqn.integrate_main_eqn())
            .unwrap_or(true)
        {
            return Err(ode_solver_error!(StepDifferentiationNotSupported));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        ode_equations::test_models::exponential_decay::exponential_decay_problem, NalgebraMat,
        OdeSolverMethod,
    };

    #[test]
    fn clone_takes_the_same_steps() {
        let (problem, _) = exponential_decay_problem::<NalgebraMat<f64>>(1);
        let mut solver = problem.tsit45().unwrap();
        solver.step().unwrap();
        let mut clone = solver.clone();
        solver.step().unwrap();
        clone.step().unwrap();
        assert_eq!(clone.state().t, solver.state().t);
        assert_eq!(clone.state().y, solver.state().y);
    }
}
