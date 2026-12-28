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
    ode_solver_error, AugmentedOdeEquations, AugmentedOdeEquations2, Context, DefaultDenseMatrix,
    DenseMatrix, ExplicitRkConfig, OdeEquations, OdeSolverMethod, OdeSolverProblem, OdeSolverState,
    Op, StateRef, StateRefMut, Vector,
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

    fn apply_reset_with_sens(&mut self, root_idx: usize) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens,
    {
        if self.aug2.is_some() {
            return Err(ode_solver_error!(
                Other,
                crate::ode_solver::sensitivities_reset::RESET_NEEDS_SENS2
            ));
        }
        let problem = self.problem();
        self.state_mut().apply_reset_with_sens(problem, root_idx)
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
                    .error_norm(h, self.augmented_eqn.as_mut(), |_err: &mut Eqn::V| Ok(()))?;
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
        self.rk.vjp_start(step, end, cotangent, p_bar);
        // the stages of step(), in reverse: each is explicit, so its transposed solve is
        // w = k_bar, as vjp_stage_rhs gives it
        for i in (1..self.rk.tableau().s()).rev() {
            self.rk.vjp_stage_rhs(i, cotangent);
            self.rk
                .vjp_stage_value(i, end, cotangent.y.context().nbatch());
            self.rk.vjp_stage_inputs(i, step, cotangent, p_bar, None);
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
        self.rk.vjp_start(step, end, lambda, p_bar);
        self.rk.vjp_start(step, end, mu, p_bar2);
        let (lanes, lanes2) = (lambda.y.context().nbatch(), mu.y.context().nbatch());
        for i in (1..self.rk.tableau().s()).rev() {
            self.rk.vjp_stage_rhs(i, lambda);
            self.rk.vjp_stage_value(i, end, lanes);
            self.rk.vjp_stage_inputs(i, step, lambda, p_bar, None);
            self.rk
                .vjp2_stage_forcing(i, step, end, lambda, mu, &mut work);
            self.rk.vjp_stage_rhs(i, mu);
            self.rk.vjp_stage_value(i, end, lanes2);
            self.rk.vjp_stage_inputs(i, step, mu, p_bar2, Some(&work));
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
mod test {
    #[cfg(feature = "cuda")]
    use crate::ode_equations::test_models::exponential_decay::exponential_decay_problem_batched;
    use crate::{
        matrix::dense_nalgebra_serial::NalgebraMat,
        ode_equations::test_models::{
            exponential_decay::{
                exponential_decay_problem, exponential_decay_problem_adjoint,
                exponential_decay_problem_sens, exponential_decay_problem_with_root,
                negative_exponential_decay_problem,
            },
            logistic::logistic_problem_adjoint_no_out,
            robertson_ode::robertson_ode,
        },
        ode_solver::tests::{
            setup_test_adjoint, setup_test_adjoint_sum_squares, test_adjoint,
            test_adjoint_sum_squares, test_checkpointing, test_config, test_interpolate,
            test_interpolate_dy, test_ode_solver, test_problem, test_state_mut,
            test_state_mut_on_problem,
        },
        scale, ConstantOp, Context, DenseMatrix, MatrixCommon, NalgebraLU, NalgebraVec,
        OdeEquations, OdeSolverMethod, OdeSolverStopReason, Op, Vector, VectorView,
    };

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;

    #[test]
    fn explicit_rk_state_mut() {
        test_state_mut(test_problem::<M>(false).tsit45().unwrap());
    }
    #[test]
    fn explicit_rk_config() {
        test_config(robertson_ode::<M>(1).0.tsit45().unwrap());
    }
    #[test]
    fn explicit_rk_test_interpolate() {
        test_interpolate(test_problem::<M>(false).tsit45().unwrap());
    }

    #[test]
    fn explicit_rk_test_interpolate_out() {
        test_interpolate(test_problem::<M>(true).tsit45().unwrap());
    }

    #[test]
    fn explicit_rk_test_interpolate_sens() {
        test_interpolate(test_problem::<M>(false).tsit45_sens().unwrap());
    }

    #[test]
    fn explicit_rk_test_interpolate_dy() {
        test_interpolate_dy(test_problem::<M>(false).tsit45().unwrap());
    }

    #[test]
    fn explicit_rk_test_checkpointing() {
        let (problem, soln) = exponential_decay_problem::<M>(false);
        let s1 = problem.tsit45().unwrap();
        let s2 = problem.tsit45().unwrap();
        test_checkpointing(soln, s1, s2);
    }

    #[test]
    fn explicit_rk_test_state_mut_exponential_decay() {
        let (p, soln) = exponential_decay_problem::<M>(false);
        let s = p.tsit45().unwrap();
        test_state_mut_on_problem(s, soln);
    }

    #[test]
    fn explicit_rk_test_nalgebra_negative_exponential_decay() {
        let (problem, soln) = negative_exponential_decay_problem::<M>(false);
        let mut s = problem.tsit45().unwrap();
        test_ode_solver(&mut s, soln, None, false, false);
    }

    #[test]
    fn test_tsit45_nalgebra_exponential_decay() {
        let (problem, soln) = exponential_decay_problem::<M>(false);
        let mut s = problem.tsit45().unwrap();
        test_ode_solver(&mut s, soln, None, false, false);
        insta::assert_yaml_snapshot!(s.get_statistics(), @r###"
        number_of_linear_solver_setups: 0
        number_of_steps: 9
        number_of_error_test_failures: 0
        number_of_nonlinear_solver_iterations: 0
        number_of_nonlinear_solver_fails: 0
        number_of_linear_solver_setups_from_checkpoint: 0
        number_of_linear_solver_setups_from_first_convergence_fail: 0
        number_of_linear_solver_setups_from_second_convergence_fail: 0
        number_of_linear_solver_setups_from_error_test_fail: 0
        number_of_linear_solver_setups_from_step_success: 0
        "###);
        insta::assert_yaml_snapshot!(problem.eqn.rhs().statistics(), @r###"
        number_of_calls: 56
        number_of_jac_muls: 0
        number_of_matrix_evals: 0
        number_of_jac_adj_muls: 0
        "###);
    }

    #[test]
    fn test_tsit45_nalgebra_f32_exponential_decay() {
        let (problem, soln) = exponential_decay_problem::<NalgebraMat<f32>>(false);
        let mut s = problem.tsit45().unwrap();
        test_ode_solver(&mut s, soln, None, false, false);
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn test_tsit45_nalgebra_heat1d_diffsl() {
        use crate::ode_equations::test_models::heat1d::heat1d_diffsl_problem;

        let (problem, soln) = heat1d_diffsl_problem::<M, diffsl::LlvmModule, 10>();
        let mut s = problem.tsit45().unwrap();
        test_ode_solver(&mut s, soln, None, false, false);
        insta::assert_yaml_snapshot!(s.get_statistics(), @"
        number_of_linear_solver_setups: 0
        number_of_steps: 93
        number_of_error_test_failures: 11
        number_of_nonlinear_solver_iterations: 0
        number_of_nonlinear_solver_fails: 0
        number_of_linear_solver_setups_from_checkpoint: 0
        number_of_linear_solver_setups_from_first_convergence_fail: 0
        number_of_linear_solver_setups_from_second_convergence_fail: 0
        number_of_linear_solver_setups_from_error_test_fail: 0
        number_of_linear_solver_setups_from_step_success: 0
        ");
        insta::assert_yaml_snapshot!(problem.eqn.rhs().statistics(), @r###"
        number_of_calls: 0
        number_of_jac_muls: 0
        number_of_matrix_evals: 0
        number_of_jac_adj_muls: 0
        "###);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_tsit45_cuda_exponential_decay() {
        let (problem, soln) = exponential_decay_problem::<crate::CudaMat<f64>>(false);
        let mut s = problem.tsit45().unwrap();
        test_ode_solver(&mut s, soln, None, false, false);
        insta::assert_yaml_snapshot!(s.get_statistics(), @"
        number_of_linear_solver_setups: 0
        number_of_steps: 9
        number_of_error_test_failures: 0
        number_of_nonlinear_solver_iterations: 0
        number_of_nonlinear_solver_fails: 0
        number_of_linear_solver_setups_from_checkpoint: 0
        number_of_linear_solver_setups_from_first_convergence_fail: 0
        number_of_linear_solver_setups_from_second_convergence_fail: 0
        number_of_linear_solver_setups_from_error_test_fail: 0
        number_of_linear_solver_setups_from_step_success: 0
        ");
        insta::assert_yaml_snapshot!(problem.eqn.rhs().statistics(), @r###"
        number_of_calls: 56
        number_of_jac_muls: 0
        number_of_matrix_evals: 0
        number_of_jac_adj_muls: 0
        "###);
    }

    #[test]
    fn test_tsit45_nalgebra_exponential_decay_sens() {
        let (problem, soln) = exponential_decay_problem_sens::<M>(false);
        let mut s = problem.tsit45_sens().unwrap();
        test_ode_solver(&mut s, soln, None, false, true);
        insta::assert_yaml_snapshot!(s.get_statistics(), @r###"
        number_of_linear_solver_setups: 0
        number_of_steps: 10
        number_of_error_test_failures: 0
        number_of_nonlinear_solver_iterations: 0
        number_of_nonlinear_solver_fails: 0
        number_of_linear_solver_setups_from_checkpoint: 0
        number_of_linear_solver_setups_from_first_convergence_fail: 0
        number_of_linear_solver_setups_from_second_convergence_fail: 0
        number_of_linear_solver_setups_from_error_test_fail: 0
        number_of_linear_solver_setups_from_step_success: 0
        "###);
        insta::assert_yaml_snapshot!(problem.eqn.rhs().statistics(), @r###"
        number_of_calls: 62
        number_of_jac_muls: 61
        number_of_matrix_evals: 0
        number_of_jac_adj_muls: 0
        "###);
    }

    #[test]
    fn explicit_rk_test_tsit45_exponential_decay_adjoint() {
        let (mut problem, soln) = exponential_decay_problem_adjoint::<M>(true, true);
        let final_time = soln.solution_points.last().unwrap().t;
        let dgdu = setup_test_adjoint::<LS, _>(&mut problem, soln);
        let mut s = problem.tsit45().unwrap();
        let (checkpointer, _y, _t, stop_reason) =
            s.solve_with_checkpointing(final_time, None).unwrap();
        assert_eq!(stop_reason, OdeSolverStopReason::TstopReached);
        let adjoint_solver = problem
            .tsit45_solver_adjoint(checkpointer, Some(s), None)
            .unwrap();
        test_adjoint(adjoint_solver, dgdu, 40.0);
        insta::assert_yaml_snapshot!(problem.eqn.rhs().statistics(), @r###"
        number_of_calls: 335
        number_of_jac_muls: 8
        number_of_matrix_evals: 4
        number_of_jac_adj_muls: 73
        "###);
    }

    #[test]
    fn explicit_rk_test_nalgebra_exponential_decay_adjoint_sum_squares() {
        let (mut problem, soln) = exponential_decay_problem_adjoint::<M>(true, false);
        let times = soln.solution_points.iter().map(|p| p.t).collect::<Vec<_>>();
        let (dgdp, data) = setup_test_adjoint_sum_squares::<LS, _>(&mut problem, times.as_slice());
        let (problem, _soln) = exponential_decay_problem_adjoint::<M>(true, false);
        let mut s = problem.tsit45().unwrap();
        let (checkpointer, soln, _stop_reason) = s
            .solve_dense_with_checkpointing(times.as_slice(), None)
            .unwrap();
        let adjoint_solver = problem
            .tsit45_solver_adjoint(checkpointer, Some(s), Some(dgdp.ncols()))
            .unwrap();
        test_adjoint_sum_squares(adjoint_solver, dgdp, soln, data, times.as_slice());
        insta::assert_yaml_snapshot!(problem.eqn.rhs().statistics(), @r###"
        number_of_calls: 189
        number_of_jac_muls: 0
        number_of_matrix_evals: 0
        number_of_jac_adj_muls: 167
        "###);
    }

    #[test]
    fn explicit_rk_test_nalgebra_logistic_without_out() {
        let (problem, soln) = logistic_problem_adjoint_no_out::<M>();
        let mut s = problem.tsit45().unwrap();
        test_ode_solver(&mut s, soln, None, false, false);
    }

    #[test]
    fn explicit_rk_test_nalgebra_logistic_without_out_adjoint_sum_squares() {
        let (mut problem, soln) = logistic_problem_adjoint_no_out::<M>();
        let times = soln.solution_points.iter().map(|p| p.t).collect::<Vec<_>>();
        let (dgdp, data) = setup_test_adjoint_sum_squares::<LS, _>(&mut problem, times.as_slice());
        let (problem, _soln) = logistic_problem_adjoint_no_out::<M>();
        let mut s = problem.tsit45().unwrap();
        let (checkpointer, soln, _stop_reason) = s
            .solve_dense_with_checkpointing(times.as_slice(), None)
            .unwrap();
        let adjoint_solver = problem
            .tsit45_solver_adjoint(checkpointer, Some(s), Some(dgdp.ncols()))
            .unwrap();
        test_adjoint_sum_squares(adjoint_solver, dgdp, soln, data, times.as_slice());
    }

    #[test]
    fn test_tstop_tsit45() {
        let (problem, soln) = exponential_decay_problem::<M>(false);
        let mut s = problem.tsit45().unwrap();
        test_ode_solver(&mut s, soln, None, true, false);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_tsit45_cuda_exponential_decay_batched() {
        use crate::CudaMat;
        let (problem, soln) = exponential_decay_problem_batched::<CudaMat<f64>>(2);
        let mut s = problem.tsit45().unwrap();
        test_ode_solver(&mut s, soln, None, false, false);
    }

    #[test]
    fn test_root_finder_tsit45() {
        let (problem, soln) = exponential_decay_problem_with_root::<M>(false, true);
        let mut s = problem.tsit45().unwrap();
        let y = test_ode_solver(&mut s, soln, None, false, false);

        let y0 = problem.eqn.init().call(0.0);
        let mut p = problem.context().vector_zeros(2);
        problem.eqn.get_params(&mut p);
        let k = p.get_index(0);
        let target = 0.6_f64;
        let t_root = -((target / y0.get_index(0)).ln()) / k;
        let expected = y0.clone() * scale(f64::exp(-k * t_root));
        y.assert_eq_norm(&expected, &problem.atol, problem.rtol, 15.0);

        let g = s.interpolate_out(t_root).unwrap();
        let integral = (1.0 - f64::exp(-k * t_root)) / k;
        let expected_g = y0 * scale(integral);
        g.assert_eq_norm(&expected_g, &problem.atol, problem.rtol, 15.0);
    }

    #[test]
    fn test_param_sweep_tsit45() {
        let (mut problem, _soln) = exponential_decay_problem::<M>(false);
        let mut ps = Vec::new();
        for y0 in (1..10).map(f64::from) {
            ps.push(problem.context().vector_from_vec(vec![0.1, y0]));
        }

        let mut old_soln: Option<NalgebraVec<f64>> = None;
        for p in ps {
            problem.eqn_mut().set_params(&p);
            let mut s = problem.tsit45().unwrap();
            let (ys, _ts, _stop_reason) = s.solve(10.0).unwrap();
            // check that the new solution is different from the old one
            if let Some(old_soln) = &mut old_soln {
                let new_soln = ys.column(ys.ncols() - 1).into_owned();
                let error = new_soln - &*old_soln;
                let diff = error
                    .squared_norm(old_soln, &problem.atol, problem.rtol)
                    .sqrt();
                assert!(diff > 1.0e-6, "diff: {diff}");
            }
            old_soln = Some(ys.column(ys.ncols() - 1).into_owned());
        }
    }

    #[cfg(feature = "diffsl-cranelift")]
    #[test]
    fn test_ball_bounce_tsit45() {
        type M = crate::NalgebraMat<f64>;
        let (x, v, t) = crate::ode_solver::tests::test_ball_bounce(
            crate::ode_solver::tests::test_ball_bounce_problem::<M>()
                .tsit45()
                .unwrap(),
        );
        let expected_x = [6.375884661615263];
        let expected_v = [0.6878538646461059];
        let expected_t = [2.5];
        for (i, ((x, v), t)) in x.iter().zip(v.iter()).zip(t.iter()).enumerate() {
            assert!((x - expected_x[i]).abs() < 1e-4);
            assert!((v - expected_v[i]).abs() < 1e-4);
            assert!((t - expected_t[i]).abs() < 1e-4);
        }
    }

    /// Test that `step()` includes the root index in `RootFound(t, index)`.
    #[test]
    fn test_root_found_index_tsit45() {
        use crate::ode_equations::test_models::exponential_decay::exponential_decay_with_two_roots_problem;
        use crate::ode_solver::tests::test_root_found_index;
        let (problem, soln) = exponential_decay_with_two_roots_problem::<M>();
        let solver = problem.tsit45().unwrap();
        test_root_found_index(solver, &soln, 0, 1e-4);
    }

    /// Test that `solve()` applies resets and continues to the final time.
    #[test]
    fn test_solve_with_reset_tsit45() {
        use crate::ode_equations::test_models::exponential_decay::exponential_decay_with_reset_problem;
        use crate::ode_solver::tests::test_solve_with_reset;
        let (problem, soln) = exponential_decay_with_reset_problem::<M>();
        let solver = problem.tsit45().unwrap();
        test_solve_with_reset(solver, &soln, 100.0);
    }

    /// Test that `solve_dense()` applies resets and continues to the final evaluation time.
    #[test]
    fn test_solve_dense_with_reset_tsit45() {
        use crate::ode_equations::test_models::exponential_decay::exponential_decay_with_reset_problem;
        use crate::ode_solver::tests::test_solve_dense_with_reset;
        let (problem, soln) = exponential_decay_with_reset_problem::<M>();
        let solver = problem.tsit45().unwrap();
        test_solve_dense_with_reset(solver, &soln);
    }

    /// Test that `solve_dense_sensitivities()` applies resets and continues for Tsit45.
    #[test]
    fn test_solve_dense_sensitivities_with_reset_tsit45() {
        use crate::ode_equations::test_models::exponential_decay::exponential_decay_with_reset_problem_sens;
        use crate::ode_solver::tests::test_solve_dense_sensitivities_with_reset;
        let (problem, soln) = exponential_decay_with_reset_problem_sens::<M>();
        let solver = problem.tsit45_sens().unwrap();
        test_solve_dense_sensitivities_with_reset(solver, &soln);
    }

    #[test]
    fn test_solve_adjoint_with_single_reset_root_tsit45() {
        use crate::ode_equations::test_models::exponential_decay::exponential_decay_with_single_reset_root_problem_adjoint;
        use crate::ode_solver::tests::test_solve_adjoint_with_single_reset_root;
        let (problem, soln) = exponential_decay_with_single_reset_root_problem_adjoint::<M>(true);
        test_solve_adjoint_with_single_reset_root(
            |state| match state {
                Some(state) => problem.tsit45_solver(state),
                None => problem.tsit45(),
            },
            &soln,
            |adjoint_eqn| problem.tsit45_state_adjoint(adjoint_eqn),
            |state, adjoint_eqn| problem.tsit45_solver_adjoint_from_state(state, adjoint_eqn),
            true,
        );
    }

    #[test]
    fn test_solve_adjoint_sum_squares_with_single_reset_root_tsit45() {
        use crate::ode_equations::test_models::exponential_decay::exponential_decay_with_single_reset_root_problem_adjoint;
        use crate::ode_solver::tests::{
            setup_test_adjoint_sum_squares_with_single_reset_root,
            single_reset_root_discrete_times,
            test_solve_adjoint_sum_squares_with_single_reset_root,
        };
        let (mut problem, soln) =
            exponential_decay_with_single_reset_root_problem_adjoint::<M>(false);
        let times = single_reset_root_discrete_times(soln.solution_points[0].t);
        let (dgdp, data) = setup_test_adjoint_sum_squares_with_single_reset_root::<LS, _>(
            &mut problem,
            times.as_slice(),
        );
        let (problem, soln) = exponential_decay_with_single_reset_root_problem_adjoint::<M>(false);
        test_solve_adjoint_sum_squares_with_single_reset_root(
            |state| match state {
                Some(state) => problem.tsit45_solver(state),
                None => problem.tsit45(),
            },
            &soln,
            |adjoint_eqn| problem.tsit45_state_adjoint(adjoint_eqn),
            |state, adjoint_eqn| problem.tsit45_solver_adjoint_from_state(state, adjoint_eqn),
            true,
            dgdp,
            data,
            times.as_slice(),
        );
    }
}
