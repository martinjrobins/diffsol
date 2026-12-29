use std::marker::PhantomData;

use crate::{
    error::DiffsolError, Adjoint2Equations, AdjointEquations, DefaultDenseMatrix, LinearSolver,
    MatrixRef, OdeEquationsImplicit, OdeEquationsImplicitAdjoint, OdeEquationsImplicitHessian,
    OdeEquationsImplicitSecondOrderAdjoint, OdeEquationsImplicitSens, OdeSolverMethod,
    OdeSolverProblem, OdeSolverState, RkState, Scalar, Sdirk, Sens2Equations, SensEquations,
    Tableau, VectorRef,
};

use super::{
    adjoint_state::{state_adjoint, state_adjoint2},
    OdeMethod, OdeMethodAdjoint, OdeMethodAdjoint2, OdeMethodSens, OdeMethodSens2, OdeMethodVjp,
    OdeMethodVjp2,
};

/// An [Sdirk] method, with the linear solver `LS`.
pub struct SdirkMethod<LS, T: Scalar> {
    tableau: Tableau<T>,
    linear_solver: PhantomData<LS>,
}

impl<LS, T: Scalar> SdirkMethod<LS, T> {
    pub fn new(tableau: Tableau<T>) -> Self {
        Self {
            tableau,
            linear_solver: PhantomData,
        }
    }

    pub fn tr_bdf2() -> Self {
        Self::new(Tableau::tr_bdf2())
    }

    pub fn esdirk34() -> Self {
        Self::new(Tableau::esdirk34())
    }
}

impl<Eqn, LS> OdeMethod<Eqn> for SdirkMethod<LS, Eqn::T>
where
    Eqn: OdeEquationsImplicit,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type State = RkState<Eqn::V>;
    type Solver<'a>
        = Sdirk<'a, Eqn, LS>
    where
        Eqn: 'a;

    fn state(&self, problem: &OdeSolverProblem<Eqn>) -> Result<Self::State, DiffsolError> {
        RkState::new_and_consistent::<LS, _>(problem, self.tableau.order())
    }

    fn solver_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::Solver<'a>, DiffsolError> {
        Sdirk::new(problem, state, self.tableau, LS::default())
    }

    fn set_consistent(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        state: &mut Self::State,
    ) -> Result<(), DiffsolError> {
        state.as_mut().set_consistent::<LS, _>(problem)
    }
}

impl<Eqn, LS> OdeMethodSens<Eqn> for SdirkMethod<LS, Eqn::T>
where
    Eqn: OdeEquationsImplicitSens,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type SensSolver<'a>
        = Sdirk<'a, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'a, Eqn>>
    where
        Eqn: 'a;

    fn state_sens(&self, problem: &OdeSolverProblem<Eqn>) -> Result<Self::State, DiffsolError> {
        RkState::new_with_sensitivities_and_consistent::<LS, _>(problem, self.tableau.order())
    }

    fn solver_sens_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::SensSolver<'a>, DiffsolError> {
        Sdirk::new_augmented(
            problem,
            state,
            self.tableau,
            LS::default(),
            SensEquations::new(problem)?,
        )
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

impl<Eqn, LS> OdeMethodSens2<Eqn> for SdirkMethod<LS, Eqn::T>
where
    Eqn: OdeEquationsImplicitHessian,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type Sens2Solver<'a>
        = Sdirk<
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
        RkState::new_with_augmented2_and_consistent::<LS, _, _, _>(
            problem,
            &mut sens,
            &mut sens2,
            self.tableau.order(),
        )
    }

    fn solver_sens2_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::Sens2Solver<'a>, DiffsolError> {
        Sdirk::new_augmented2(
            problem,
            state,
            self.tableau,
            LS::default(),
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
            .set_consistent_augmented2::<LS, _, _>(problem, &mut Sens2Equations::new(problem)?)
    }
}

impl<Eqn, LS> OdeMethodAdjoint<Eqn> for SdirkMethod<LS, Eqn::T>
where
    Eqn: OdeEquationsImplicitAdjoint,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type AdjointSolver<'a, S: OdeSolverMethod<'a, Eqn>>
        = Sdirk<'a, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, AdjointEquations<'a, Eqn, S>>
    where
        Eqn: 'a;

    fn state_adjoint<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AdjointEquations<'a, Eqn, S>,
    ) -> Result<Self::State, DiffsolError> {
        state_adjoint::<LS, _, _, _>(problem, adjoint_eqn, self.tableau.order())
    }

    fn solver_adjoint_from_state<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
    ) -> Result<Self::AdjointSolver<'a, S>, DiffsolError> {
        Sdirk::new_augmented(problem, state, self.tableau, LS::default(), adjoint_eqn)
    }
}

impl<Eqn, LS> OdeMethodAdjoint2<Eqn> for SdirkMethod<LS, Eqn::T>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type Adjoint2Solver<'a, S: OdeSolverMethod<'a, Eqn>>
        = Sdirk<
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
        state_adjoint2::<LS, _, _, _>(problem, adjoint_eqn, adjoint2_eqn, self.tableau.order())
    }

    fn solver_adjoint2_from_state<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
        adjoint2_eqn: Adjoint2Equations<'a, Eqn, S>,
    ) -> Result<Self::Adjoint2Solver<'a, S>, DiffsolError> {
        Sdirk::new_augmented2(
            problem,
            state,
            self.tableau,
            LS::default(),
            adjoint_eqn,
            adjoint2_eqn,
        )
    }
}

impl<Eqn, LS> OdeMethodVjp<Eqn> for SdirkMethod<LS, Eqn::T>
where
    Eqn: OdeEquationsImplicitAdjoint,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type VjpSolver<'a>
        = Sdirk<'a, Eqn, LS>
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

impl<Eqn, LS> OdeMethodVjp2<Eqn> for SdirkMethod<LS, Eqn::T>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type Vjp2Solver<'a>
        = Sdirk<'a, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'a, Eqn>>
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
