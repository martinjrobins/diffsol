use std::marker::PhantomData;

use crate::{
    error::DiffsolError, Adjoint2Equations, AdjointEquations, Bdf, BdfState, DefaultDenseMatrix,
    LinearSolver, MatrixRef, OdeEquationsImplicit, OdeEquationsImplicitAdjoint,
    OdeEquationsImplicitHessian, OdeEquationsImplicitSecondOrderAdjoint, OdeEquationsImplicitSens,
    OdeSolverMethod, OdeSolverProblem, OdeSolverState, Sens2Equations, SensEquations, VectorRef,
};

use super::{
    adjoint_state::{state_adjoint, state_adjoint2},
    OdeMethod, OdeMethodAdjoint, OdeMethodAdjoint2, OdeMethodSens, OdeMethodSens2, OdeMethodVjp,
    OdeMethodVjp2,
};

/// The [Bdf] method, with the linear solver `LS`.
pub struct BdfMethod<LS>(PhantomData<LS>);

impl<LS> BdfMethod<LS> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<LS> Default for BdfMethod<LS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Eqn, LS> OdeMethod<Eqn> for BdfMethod<LS>
where
    Eqn: OdeEquationsImplicit,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type State = BdfState<Eqn::V>;
    type Solver<'a>
        = Bdf<'a, Eqn, LS>
    where
        Eqn: 'a;

    fn state(&self, problem: &OdeSolverProblem<Eqn>) -> Result<Self::State, DiffsolError> {
        BdfState::new_and_consistent::<LS, _>(problem, 1)
    }

    fn solver_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::Solver<'a>, DiffsolError> {
        Bdf::new(problem, state, LS::default())
    }

    fn set_consistent(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        state: &mut Self::State,
    ) -> Result<(), DiffsolError> {
        state.as_mut().set_consistent::<LS, _>(problem)
    }
}

impl<Eqn, LS> OdeMethodSens<Eqn> for BdfMethod<LS>
where
    Eqn: OdeEquationsImplicitSens,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type SensSolver<'a>
        = Bdf<'a, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'a, Eqn>>
    where
        Eqn: 'a;

    fn state_sens(&self, problem: &OdeSolverProblem<Eqn>) -> Result<Self::State, DiffsolError> {
        BdfState::new_with_sensitivities_and_consistent::<LS, _>(problem, 1)
    }

    fn solver_sens_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::SensSolver<'a>, DiffsolError> {
        Bdf::new_augmented(state, problem, SensEquations::new(problem)?, LS::default())
    }

    fn set_consistent_sens(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        state: &mut Self::State,
    ) -> Result<(), DiffsolError> {
        self.set_consistent(problem, state)?;
        state
            .as_mut()
            .set_consistent_augmented::<LS, _, _>(problem, &mut SensEquations::new(problem)?)
    }
}

impl<Eqn, LS> OdeMethodSens2<Eqn> for BdfMethod<LS>
where
    Eqn: OdeEquationsImplicitHessian,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type Sens2Solver<'a>
        = Bdf<
        'a,
        Eqn,
        LS,
        <Eqn::V as DefaultDenseMatrix>::M,
        SensEquations<'a, Eqn>,
        Sens2Equations<'a, Eqn>,
    >
    where
        Eqn: 'a;

    fn state_sens2(&self, problem: &OdeSolverProblem<Eqn>) -> Result<Self::State, DiffsolError> {
        let mut sens = SensEquations::new(problem)?;
        let mut sens2 = Sens2Equations::new(problem)?;
        BdfState::new_with_augmented2_and_consistent::<LS, _, _, _>(
            problem, &mut sens, &mut sens2, 1,
        )
    }

    fn solver_sens2_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::Sens2Solver<'a>, DiffsolError> {
        Bdf::new_augmented2(
            state,
            problem,
            SensEquations::new(problem)?,
            Sens2Equations::new(problem)?,
            LS::default(),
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
            .set_consistent_augmented2::<LS, _, _>(problem, &mut Sens2Equations::new(problem)?)
    }
}

impl<Eqn, LS> OdeMethodAdjoint<Eqn> for BdfMethod<LS>
where
    Eqn: OdeEquationsImplicitAdjoint,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type AdjointSolver<'a, S: OdeSolverMethod<'a, Eqn>>
        = Bdf<'a, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, AdjointEquations<'a, Eqn, S>>
    where
        Eqn: 'a;

    fn state_adjoint<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AdjointEquations<'a, Eqn, S>,
    ) -> Result<Self::State, DiffsolError> {
        state_adjoint::<LS, _, _, _>(problem, adjoint_eqn, 1)
    }

    fn solver_adjoint_from_state<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
    ) -> Result<Self::AdjointSolver<'a, S>, DiffsolError> {
        Bdf::new_augmented(state, problem, adjoint_eqn, LS::default())
    }
}

impl<Eqn, LS> OdeMethodAdjoint2<Eqn> for BdfMethod<LS>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type Adjoint2Solver<'a, S: OdeSolverMethod<'a, Eqn>>
        = Bdf<
        'a,
        Eqn,
        LS,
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
        state_adjoint2::<LS, _, _, _>(problem, adjoint_eqn, adjoint2_eqn, 1)
    }

    fn solver_adjoint2_from_state<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
        adjoint2_eqn: Adjoint2Equations<'a, Eqn, S>,
    ) -> Result<Self::Adjoint2Solver<'a, S>, DiffsolError> {
        Bdf::new_augmented2(state, problem, adjoint_eqn, adjoint2_eqn, LS::default())
    }
}

impl<Eqn, LS> OdeMethodVjp<Eqn> for BdfMethod<LS>
where
    Eqn: OdeEquationsImplicitAdjoint,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type VjpSolver<'a>
        = Bdf<'a, Eqn, LS>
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

impl<Eqn, LS> OdeMethodVjp2<Eqn> for BdfMethod<LS>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type Vjp2Solver<'a>
        = Bdf<'a, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'a, Eqn>>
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
