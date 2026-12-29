use diffsol::matrix::MatrixRef;
use diffsol::{
    Adjoint2Equations, Adjoint2OdeSolverMethod, AdjointEquations, AdjointOdeSolverMethod, Bdf,
    BdfState, CheckpointingPath, DefaultDenseMatrix, DefaultSolver, DiffsolError, ExplicitRk,
    LinearSolver, Matrix, OdeEquations, OdeEquationsImplicitAdjoint,
    OdeEquationsImplicitSecondOrderAdjoint, OdeEquationsImplicitSens, OdeSolverMethod,
    OdeSolverProblem, OdeSolverState, RkState, Sdirk, Sens2Equations, SensEquations,
    Sensitivities2OdeSolverMethod, SensitivitiesOdeSolverMethod, StepVjp, StepVjp2, VectorRef,
};

use crate::scalar_type::Scalar;

pub(crate) trait OdeSolverMethodTag<M, Eqn>
where
    M: Matrix<T: Scalar> + DefaultSolver,
    Eqn: OdeEquations<M = M, T = M::T, V = M::V, C = M::C>,
{
    type State: OdeSolverState<M::V>;

    type OdeSolverMethod<'a, LS>: OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    type SensOdeSolverMethod<'a, LS>: SensitivitiesOdeSolverMethod<'a, Eqn>
        + OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>;

    type AdjointOdeSolverMethod<'a, LS, S>: AdjointOdeSolverMethod<'a, Eqn, S>
        + OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;

    /// The solver of [Self::OdeSolverMethod], for a reverse-mode pass with [StepVjp]: the same
    /// type, but its equations must give the adjoint operators.
    type VjpOdeSolverMethod<'a, LS>: StepVjp<'a, Eqn>
        + OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;

    fn solver<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    fn solver_vjp<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::VjpOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;

    fn solver_vjp_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::VjpOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;

    fn solver_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    fn uninitialised_solver<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        let state = Self::State::new_without_initialise(problem)?;
        Self::solver_with_state::<LS>(problem, state)
    }

    fn solver_sens<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::SensOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>;

    fn solver_sens_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::SensOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>;

    fn solver_adjoint<'a, LS, S>(
        problem: &'a OdeSolverProblem<Eqn>,
        checkpointing: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<Self::AdjointOdeSolverMethod<'a, LS, S>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;

    fn solver_adjoint_from_state<'a, LS, S>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
    ) -> Result<Self::AdjointOdeSolverMethod<'a, LS, S>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;
}

pub(crate) struct BdfTag;
pub(crate) struct Esdirk34Tag;
pub(crate) struct TrBdf2Tag;
pub(crate) struct Tsit45Tag;

impl<M, Eqn> OdeSolverMethodTag<M, Eqn> for BdfTag
where
    M: Matrix<T: Scalar> + DefaultSolver,
    M::V: DefaultDenseMatrix<T = M::T, C = M::C>,
    Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    type State = BdfState<M::V>;

    type OdeSolverMethod<'a, LS>
        = Bdf<'a, Eqn, LS>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    type SensOdeSolverMethod<'a, LS>
        = Bdf<'a, Eqn, LS, <M::V as DefaultDenseMatrix>::M, SensEquations<'a, Eqn>>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    type VjpOdeSolverMethod<'a, LS>
        = Bdf<'a, Eqn, LS>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;

    type AdjointOdeSolverMethod<'a, LS, S>
        = Bdf<'a, Eqn, LS, <M::V as DefaultDenseMatrix>::M, AdjointEquations<'a, Eqn, S>>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;

    fn solver<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.bdf::<LS>()
    }

    fn solver_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: BdfState<M::V>,
    ) -> Result<Self::OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.bdf_solver::<LS>(state)
    }

    fn solver_sens<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::SensOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.bdf_sens::<LS>()
    }

    fn solver_sens_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: BdfState<M::V>,
    ) -> Result<Self::SensOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.bdf_solver_sens::<LS>(state)
    }

    fn solver_vjp<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::VjpOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.bdf::<LS>()
    }

    fn solver_vjp_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: BdfState<M::V>,
    ) -> Result<Self::VjpOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.bdf_solver::<LS>(state)
    }

    fn solver_adjoint<'a, LS, S>(
        problem: &'a OdeSolverProblem<Eqn>,
        checkpointing: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<Self::AdjointOdeSolverMethod<'a, LS, S>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.bdf_solver_adjoint::<LS, _>(checkpointing, solver, nout_override)
    }

    fn solver_adjoint_from_state<'a, LS, S>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: BdfState<M::V>,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
    ) -> Result<Self::AdjointOdeSolverMethod<'a, LS, S>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.bdf_solver_adjoint_from_state::<LS, _>(state, adjoint_eqn)
    }
}

impl<M, Eqn> OdeSolverMethodTag<M, Eqn> for Esdirk34Tag
where
    M: Matrix<T: Scalar> + DefaultSolver,
    M::V: DefaultDenseMatrix<T = M::T, C = M::C>,
    Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    type State = RkState<M::V>;

    type OdeSolverMethod<'a, LS>
        = Sdirk<'a, Eqn, LS, <M::V as DefaultDenseMatrix>::M>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    type SensOdeSolverMethod<'a, LS>
        = Sdirk<'a, Eqn, LS, <M::V as DefaultDenseMatrix>::M, SensEquations<'a, Eqn>>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    type VjpOdeSolverMethod<'a, LS>
        = Sdirk<'a, Eqn, LS, <M::V as DefaultDenseMatrix>::M>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;

    type AdjointOdeSolverMethod<'a, LS, S>
        = Sdirk<'a, Eqn, LS, <M::V as DefaultDenseMatrix>::M, AdjointEquations<'a, Eqn, S>>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;

    fn solver<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.esdirk34::<LS>()
    }

    fn solver_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<M::V>,
    ) -> Result<Self::OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.esdirk34_solver::<LS>(state)
    }

    fn solver_sens<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::SensOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.esdirk34_sens::<LS>()
    }

    fn solver_sens_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<M::V>,
    ) -> Result<Self::SensOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.esdirk34_solver_sens::<LS>(state)
    }

    fn solver_vjp<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::VjpOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.esdirk34::<LS>()
    }

    fn solver_vjp_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<M::V>,
    ) -> Result<Self::VjpOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.esdirk34_solver::<LS>(state)
    }

    fn solver_adjoint<'a, LS, S>(
        problem: &'a OdeSolverProblem<Eqn>,
        checkpointing: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<Self::AdjointOdeSolverMethod<'a, LS, S>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.esdirk34_solver_adjoint::<LS, _>(checkpointing, solver, nout_override)
    }

    fn solver_adjoint_from_state<'a, LS, S>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<M::V>,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
    ) -> Result<Self::AdjointOdeSolverMethod<'a, LS, S>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.esdirk34_solver_adjoint_from_state::<LS, _>(state, adjoint_eqn)
    }
}

impl<M, Eqn> OdeSolverMethodTag<M, Eqn> for TrBdf2Tag
where
    M: Matrix<T: Scalar> + DefaultSolver,
    M::V: DefaultDenseMatrix<T = M::T, C = M::C>,
    Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    type State = RkState<M::V>;

    type OdeSolverMethod<'a, LS>
        = Sdirk<'a, Eqn, LS, <M::V as DefaultDenseMatrix>::M>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    type SensOdeSolverMethod<'a, LS>
        = Sdirk<'a, Eqn, LS, <M::V as DefaultDenseMatrix>::M, SensEquations<'a, Eqn>>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    type VjpOdeSolverMethod<'a, LS>
        = Sdirk<'a, Eqn, LS, <M::V as DefaultDenseMatrix>::M>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;

    type AdjointOdeSolverMethod<'a, LS, S>
        = Sdirk<'a, Eqn, LS, <M::V as DefaultDenseMatrix>::M, AdjointEquations<'a, Eqn, S>>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;

    fn solver<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.tr_bdf2::<LS>()
    }

    fn solver_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<M::V>,
    ) -> Result<Self::OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.tr_bdf2_solver::<LS>(state)
    }

    fn solver_sens<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::SensOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.tr_bdf2_sens::<LS>()
    }

    fn solver_sens_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<M::V>,
    ) -> Result<Self::SensOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.tr_bdf2_solver_sens::<LS>(state)
    }

    fn solver_vjp<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::VjpOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.tr_bdf2::<LS>()
    }

    fn solver_vjp_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<M::V>,
    ) -> Result<Self::VjpOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.tr_bdf2_solver::<LS>(state)
    }

    fn solver_adjoint<'a, LS, S>(
        problem: &'a OdeSolverProblem<Eqn>,
        checkpointing: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<Self::AdjointOdeSolverMethod<'a, LS, S>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.tr_bdf2_solver_adjoint::<LS, _>(checkpointing, solver, nout_override)
    }

    fn solver_adjoint_from_state<'a, LS, S>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<M::V>,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
    ) -> Result<Self::AdjointOdeSolverMethod<'a, LS, S>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.tr_bdf2_solver_adjoint_from_state::<LS, _>(state, adjoint_eqn)
    }
}

impl<M, Eqn> OdeSolverMethodTag<M, Eqn> for Tsit45Tag
where
    M: Matrix<T: Scalar> + DefaultSolver,
    M::V: DefaultDenseMatrix<T = M::T, C = M::C>,
    Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    type State = RkState<M::V>;

    type OdeSolverMethod<'a, LS>
        = ExplicitRk<'a, Eqn, <M::V as DefaultDenseMatrix>::M>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    type SensOdeSolverMethod<'a, LS>
        = ExplicitRk<'a, Eqn, <M::V as DefaultDenseMatrix>::M, SensEquations<'a, Eqn>>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    type VjpOdeSolverMethod<'a, LS>
        = ExplicitRk<'a, Eqn, <M::V as DefaultDenseMatrix>::M>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;

    type AdjointOdeSolverMethod<'a, LS, S>
        = ExplicitRk<'a, Eqn, <M::V as DefaultDenseMatrix>::M, AdjointEquations<'a, Eqn, S>>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>;

    fn solver<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.tsit45()
    }

    fn solver_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<M::V>,
    ) -> Result<Self::OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.tsit45_solver(state)
    }

    fn solver_sens<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::SensOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.tsit45_sens()
    }

    fn solver_sens_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<M::V>,
    ) -> Result<Self::SensOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        problem.tsit45_solver_sens(state)
    }

    fn solver_vjp<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::VjpOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.tsit45()
    }

    fn solver_vjp_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<M::V>,
    ) -> Result<Self::VjpOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.tsit45_solver(state)
    }

    fn solver_adjoint<'a, LS, S>(
        problem: &'a OdeSolverProblem<Eqn>,
        checkpointing: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<Self::AdjointOdeSolverMethod<'a, LS, S>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.tsit45_solver_adjoint(checkpointing, solver, nout_override)
    }

    fn solver_adjoint_from_state<'a, LS, S>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<M::V>,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
    ) -> Result<Self::AdjointOdeSolverMethod<'a, LS, S>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>,
        Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    {
        problem.tsit45_solver_adjoint_from_state(state, adjoint_eqn)
    }
}

/// The solvers of the second-order sensitivities and adjoints of an [OdeSolverMethodTag].
pub(crate) trait OdeSolverMethodTag2<M, Eqn>: OdeSolverMethodTag<M, Eqn>
where
    M: Matrix<T: Scalar> + DefaultSolver,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
{
    type Sens2OdeSolverMethod<'a, LS>: Sensitivities2OdeSolverMethod<'a, Eqn>
        + OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    type Adjoint2OdeSolverMethod<'a, LS, S>: Adjoint2OdeSolverMethod<'a, Eqn, S>
        + OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>;

    /// The solver of [OdeSolverMethodTag::SensOdeSolverMethod], for the two passes of a
    /// second-order reverse-mode solve with [StepVjp2].
    type Vjp2OdeSolverMethod<'a, LS>: StepVjp2<'a, Eqn>
        + OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    fn solver_vjp2<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::Vjp2OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    fn solver_vjp2_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::Vjp2OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    /// A solver of the first-order sensitivities that gets its state later: the replay solver of
    /// the backward pass. There is no solve for the initial conditions, because the model index
    /// can be different from that of the first segment.
    fn uninitialised_solver_sens<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::SensOdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
    {
        let state = Self::State::new_without_initialise_sensitivities(problem)?;
        Self::solver_sens_with_state::<LS>(problem, state)
    }

    fn solver_sens2<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::Sens2OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    fn solver_sens2_with_state<'a, LS>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::Sens2OdeSolverMethod<'a, LS>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>;

    fn solver_adjoint2<'a, LS, S>(
        problem: &'a OdeSolverProblem<Eqn>,
        checkpointing: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<Self::Adjoint2OdeSolverMethod<'a, LS, S>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>;

    fn solver_adjoint2_from_state<'a, LS, S>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
        adjoint2_eqn: Adjoint2Equations<'a, Eqn, S>,
    ) -> Result<Self::Adjoint2OdeSolverMethod<'a, LS, S>, DiffsolError>
    where
        M: 'a,
        Eqn: 'a,
        LS: LinearSolver<M>,
        S: OdeSolverMethod<'a, Eqn>;
}

/// Implement [OdeSolverMethodTag2] for `$tag`. `$solver` is the solver type, with `LS` after
/// it if it has a linear solver, and the other arguments are the constructors of
/// [OdeSolverProblem].
macro_rules! impl_tag2 {
    ($tag:ty, [$solver:ident $($ls:ident)?], $sens2:expr, $sens2_state:expr, $adjoint2:expr, $adjoint2_state:expr) => {
        impl<M, Eqn> OdeSolverMethodTag2<M, Eqn> for $tag
        where
            M: Matrix<T: Scalar> + DefaultSolver,
            M::V: DefaultDenseMatrix<T = M::T, C = M::C>,
            Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
            for<'b> &'b M::V: VectorRef<M::V>,
            for<'b> &'b M: MatrixRef<M>,
        {
            type Sens2OdeSolverMethod<'a, LS>
                = $solver<
                'a,
                Eqn,
                $($ls,)?
                <M::V as DefaultDenseMatrix>::M,
                SensEquations<'a, Eqn>,
                Sens2Equations<'a, Eqn>,
            >
            where
                M: 'a,
                Eqn: 'a,
                LS: LinearSolver<M>;

            type Adjoint2OdeSolverMethod<'a, LS, S>
                = $solver<
                'a,
                Eqn,
                $($ls,)?
                <M::V as DefaultDenseMatrix>::M,
                AdjointEquations<'a, Eqn, S>,
                Adjoint2Equations<'a, Eqn, S>,
            >
            where
                M: 'a,
                Eqn: 'a,
                LS: LinearSolver<M>,
                S: OdeSolverMethod<'a, Eqn>;

            type Vjp2OdeSolverMethod<'a, LS>
                = <Self as OdeSolverMethodTag<M, Eqn>>::SensOdeSolverMethod<'a, LS>
            where
                M: 'a,
                Eqn: 'a,
                LS: LinearSolver<M>;

            fn solver_vjp2<'a, LS>(
                problem: &'a OdeSolverProblem<Eqn>,
            ) -> Result<Self::Vjp2OdeSolverMethod<'a, LS>, DiffsolError>
            where
                M: 'a,
                Eqn: 'a,
                LS: LinearSolver<M>,
            {
                <Self as OdeSolverMethodTag<M, Eqn>>::solver_sens::<LS>(problem)
            }

            fn solver_vjp2_with_state<'a, LS>(
                problem: &'a OdeSolverProblem<Eqn>,
                state: Self::State,
            ) -> Result<Self::Vjp2OdeSolverMethod<'a, LS>, DiffsolError>
            where
                M: 'a,
                Eqn: 'a,
                LS: LinearSolver<M>,
            {
                <Self as OdeSolverMethodTag<M, Eqn>>::solver_sens_with_state::<LS>(problem, state)
            }

            fn solver_sens2<'a, LS>(
                problem: &'a OdeSolverProblem<Eqn>,
            ) -> Result<Self::Sens2OdeSolverMethod<'a, LS>, DiffsolError>
            where
                M: 'a,
                Eqn: 'a,
                LS: LinearSolver<M>,
            {
                $sens2(problem)
            }

            fn solver_sens2_with_state<'a, LS>(
                problem: &'a OdeSolverProblem<Eqn>,
                state: Self::State,
            ) -> Result<Self::Sens2OdeSolverMethod<'a, LS>, DiffsolError>
            where
                M: 'a,
                Eqn: 'a,
                LS: LinearSolver<M>,
            {
                $sens2_state(problem, state)
            }

            fn solver_adjoint2<'a, LS, S>(
                problem: &'a OdeSolverProblem<Eqn>,
                checkpointing: CheckpointingPath<Eqn, S::State>,
                solver: Option<S>,
                nout_override: Option<usize>,
            ) -> Result<Self::Adjoint2OdeSolverMethod<'a, LS, S>, DiffsolError>
            where
                M: 'a,
                Eqn: 'a,
                LS: LinearSolver<M>,
                S: OdeSolverMethod<'a, Eqn>,
            {
                $adjoint2(problem, checkpointing, solver, nout_override)
            }

            fn solver_adjoint2_from_state<'a, LS, S>(
                problem: &'a OdeSolverProblem<Eqn>,
                state: Self::State,
                adjoint_eqn: AdjointEquations<'a, Eqn, S>,
                adjoint2_eqn: Adjoint2Equations<'a, Eqn, S>,
            ) -> Result<Self::Adjoint2OdeSolverMethod<'a, LS, S>, DiffsolError>
            where
                M: 'a,
                Eqn: 'a,
                LS: LinearSolver<M>,
                S: OdeSolverMethod<'a, Eqn>,
            {
                $adjoint2_state(problem, state, adjoint_eqn, adjoint2_eqn)
            }
        }
    };
}

impl_tag2!(
    BdfTag,
    [Bdf LS],
    OdeSolverProblem::bdf_sens2::<LS>,
    OdeSolverProblem::bdf_solver_sens2::<LS>,
    OdeSolverProblem::bdf_solver_adjoint2::<LS, S>,
    OdeSolverProblem::bdf_solver_adjoint2_from_state::<LS, S>
);
impl_tag2!(
    Esdirk34Tag,
    [Sdirk LS],
    OdeSolverProblem::esdirk34_sens2::<LS>,
    OdeSolverProblem::esdirk34_solver_sens2::<LS>,
    OdeSolverProblem::esdirk34_solver_adjoint2::<LS, S>,
    OdeSolverProblem::esdirk34_solver_adjoint2_from_state::<LS, S>
);
impl_tag2!(
    TrBdf2Tag,
    [Sdirk LS],
    OdeSolverProblem::tr_bdf2_sens2::<LS>,
    OdeSolverProblem::tr_bdf2_solver_sens2::<LS>,
    OdeSolverProblem::tr_bdf2_solver_adjoint2::<LS, S>,
    OdeSolverProblem::tr_bdf2_solver_adjoint2_from_state::<LS, S>
);
// (the explicit method has no linear solver)
impl_tag2!(
    Tsit45Tag,
    [ExplicitRk],
    OdeSolverProblem::tsit45_sens2,
    OdeSolverProblem::tsit45_solver_sens2,
    OdeSolverProblem::tsit45_solver_adjoint2::<S>,
    OdeSolverProblem::tsit45_solver_adjoint2_from_state::<S>
);
