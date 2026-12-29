use crate::{
    error::{DiffsolError, OdeSolverError},
    Adjoint2Equations, AdjointEquations, DefaultDenseMatrix, ExplicitRk, NoLinearSolver,
    OdeEquations, OdeEquationsImplicitAdjoint, OdeEquationsImplicitHessian,
    OdeEquationsImplicitSecondOrderAdjoint, OdeEquationsImplicitSens, OdeSolverMethod,
    OdeSolverProblem, OdeSolverState, RkState, Scalar, Sens2Equations, SensEquations, Tableau,
    VectorRef,
};

use super::{
    adjoint_state::{state_adjoint, state_adjoint2},
    OdeMethod, OdeMethodAdjoint, OdeMethodAdjoint2, OdeMethodSens, OdeMethodSens2, OdeMethodVjp,
    OdeMethodVjp2,
};

/// An [ExplicitRk] method.
pub struct ExplicitRkMethod<T: Scalar> {
    tableau: Tableau<T>,
}

impl<T: Scalar> ExplicitRkMethod<T> {
    pub fn new(tableau: Tableau<T>) -> Self {
        Self { tableau }
    }

    pub fn tsit45() -> Self {
        Self::new(Tableau::tsit45())
    }
}

fn check_no_mass<Eqn: OdeEquations>(problem: &OdeSolverProblem<Eqn>) -> Result<(), DiffsolError> {
    if problem.eqn.mass().is_some() {
        return Err(OdeSolverError::MassMatrixNotSupported.into());
    }
    Ok(())
}

impl<Eqn> OdeMethod<Eqn> for ExplicitRkMethod<Eqn::T>
where
    Eqn: OdeEquations,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
{
    type State = RkState<Eqn::V>;
    type Solver<'a>
        = ExplicitRk<'a, Eqn>
    where
        Eqn: 'a;

    fn state(&self, problem: &OdeSolverProblem<Eqn>) -> Result<Self::State, DiffsolError> {
        RkState::new(problem, self.tableau.order())
    }

    fn solver_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::Solver<'a>, DiffsolError> {
        ExplicitRk::new(problem, state, self.tableau)
    }

    fn set_consistent(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        state: &mut Self::State,
    ) -> Result<(), DiffsolError> {
        check_no_mass(problem)?;
        state.as_mut().set_consistent_without_mass(problem);
        Ok(())
    }
}

impl<Eqn> OdeMethodSens<Eqn> for ExplicitRkMethod<Eqn::T>
where
    Eqn: OdeEquationsImplicitSens,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
{
    type SensSolver<'a>
        = ExplicitRk<'a, Eqn, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'a, Eqn>>
    where
        Eqn: 'a;

    fn state_sens(&self, problem: &OdeSolverProblem<Eqn>) -> Result<Self::State, DiffsolError> {
        RkState::new_with_sensitivities(problem, self.tableau.order())
    }

    fn solver_sens_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::SensSolver<'a>, DiffsolError> {
        ExplicitRk::new_augmented(problem, state, self.tableau, SensEquations::new(problem)?)
    }

    fn set_consistent_sens(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        state: &mut Self::State,
    ) -> Result<(), DiffsolError> {
        self.set_consistent(problem, state)?;
        state
            .as_mut()
            .set_consistent_augmented_without_mass(&mut SensEquations::new(problem)?);
        Ok(())
    }
}

impl<Eqn> OdeMethodSens2<Eqn> for ExplicitRkMethod<Eqn::T>
where
    Eqn: OdeEquationsImplicitHessian,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
{
    type Sens2Solver<'a>
        = ExplicitRk<
        'a,
        Eqn,
        <Eqn::V as DefaultDenseMatrix>::M,
        SensEquations<'a, Eqn>,
        Sens2Equations<'a, Eqn>,
    >
    where
        Eqn: 'a;

    fn state_sens2(&self, problem: &OdeSolverProblem<Eqn>) -> Result<Self::State, DiffsolError> {
        let mut sens = SensEquations::new(problem)?;
        let mut sens2 = Sens2Equations::new(problem)?;
        RkState::new_with_augmented2(problem, &mut sens, &mut sens2, self.tableau.order())
    }

    fn solver_sens2_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::Sens2Solver<'a>, DiffsolError> {
        ExplicitRk::new_augmented2(
            problem,
            state,
            self.tableau,
            SensEquations::new(problem)?,
            Sens2Equations::new(problem)?,
        )
    }

    fn set_consistent_sens2(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        state: &mut Self::State,
    ) -> Result<(), DiffsolError> {
        self.set_consistent_sens(problem, state)?;
        state
            .as_mut()
            .set_consistent_augmented2_without_mass(&mut Sens2Equations::new(problem)?);
        Ok(())
    }
}

impl<Eqn> OdeMethodAdjoint<Eqn> for ExplicitRkMethod<Eqn::T>
where
    Eqn: OdeEquationsImplicitAdjoint,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
{
    type AdjointSolver<'a, S: OdeSolverMethod<'a, Eqn>>
        = ExplicitRk<'a, Eqn, <Eqn::V as DefaultDenseMatrix>::M, AdjointEquations<'a, Eqn, S>>
    where
        Eqn: 'a;

    fn state_adjoint<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AdjointEquations<'a, Eqn, S>,
    ) -> Result<Self::State, DiffsolError> {
        check_no_mass(problem)?;
        state_adjoint::<NoLinearSolver, _, _, _>(problem, adjoint_eqn, self.tableau.order())
    }

    fn solver_adjoint_from_state<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
    ) -> Result<Self::AdjointSolver<'a, S>, DiffsolError> {
        ExplicitRk::new_augmented(problem, state, self.tableau, adjoint_eqn)
    }
}

impl<Eqn> OdeMethodAdjoint2<Eqn> for ExplicitRkMethod<Eqn::T>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
{
    type Adjoint2Solver<'a, S: OdeSolverMethod<'a, Eqn>>
        = ExplicitRk<
        'a,
        Eqn,
        <Eqn::V as DefaultDenseMatrix>::M,
        AdjointEquations<'a, Eqn, S>,
        Adjoint2Equations<'a, Eqn, S>,
    >
    where
        Eqn: 'a;

    fn state_adjoint2<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AdjointEquations<'a, Eqn, S>,
        adjoint2_eqn: &mut Adjoint2Equations<'a, Eqn, S>,
    ) -> Result<Self::State, DiffsolError> {
        check_no_mass(problem)?;
        state_adjoint2::<NoLinearSolver, _, _, _>(
            problem,
            adjoint_eqn,
            adjoint2_eqn,
            self.tableau.order(),
        )
    }

    fn solver_adjoint2_from_state<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
        adjoint2_eqn: Adjoint2Equations<'a, Eqn, S>,
    ) -> Result<Self::Adjoint2Solver<'a, S>, DiffsolError> {
        ExplicitRk::new_augmented2(problem, state, self.tableau, adjoint_eqn, adjoint2_eqn)
    }
}

impl<Eqn> OdeMethodVjp<Eqn> for ExplicitRkMethod<Eqn::T>
where
    Eqn: OdeEquationsImplicitAdjoint,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
{
    type VjpSolver<'a>
        = ExplicitRk<'a, Eqn>
    where
        Eqn: 'a;

    fn solver_vjp_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::VjpSolver<'a>, DiffsolError> {
        self.solver_from_state(problem, state)
    }
}

impl<Eqn> OdeMethodVjp2<Eqn> for ExplicitRkMethod<Eqn::T>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
{
    type Vjp2Solver<'a>
        = ExplicitRk<'a, Eqn, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'a, Eqn>>
    where
        Eqn: 'a;

    fn solver_vjp2_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::Vjp2Solver<'a>, DiffsolError> {
        self.solver_sens_from_state(problem, state)
    }
}
