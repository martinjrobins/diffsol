//! Generic construction of states and solvers, see [OdeMethod].

mod adjoint_state;
mod bdf;
mod explicit_rk;
mod sdirk;

pub use bdf::BdfMethod;
pub use explicit_rk::ExplicitRkMethod;
pub use sdirk::SdirkMethod;

use crate::{
    error::DiffsolError, Adjoint2Equations, Adjoint2OdeSolverMethod, AdjointEquations,
    AdjointOdeSolverMethod, CheckpointingPath, OdeEquations, OdeEquationsImplicitAdjoint,
    OdeEquationsImplicitHessian, OdeEquationsImplicitSecondOrderAdjoint, OdeEquationsImplicitSens,
    OdeSolverMethod, OdeSolverProblem, OdeSolverState, Sensitivities2OdeSolverMethod,
    SensitivitiesOdeSolverMethod, StepVjp, StepVjp2,
};

/// A description of a solver method, which constructs its states and solvers.
///
/// The description does not borrow a problem, so generic code can make a solver, change the
/// problem, and then make another solver from the state of the first. The other traits of this
/// module construct the solvers for the sensitivities and the adjoints.
///
/// ```
/// use diffsol::{
///     error::DiffsolError, DefaultDenseMatrix, OdeEquations, OdeMethod, OdeSolverMethod, OdeSolverProblem,
///     OdeSolverState,
/// };
///
/// /// Solve to `t1`, change the parameters, then solve to `t2`.
/// fn solve_two_stages<Eqn: OdeEquations, M: OdeMethod<Eqn>>(
///     method: &M,
///     problem: &mut OdeSolverProblem<Eqn>,
///     p: &Eqn::V,
///     t1: Eqn::T,
///     t2: Eqn::T,
/// ) -> Result<Eqn::V, DiffsolError>
/// where
///     Eqn::V: DefaultDenseMatrix,
/// {
///     let mut solver = method.solver(problem)?;
///     solver.solve(t1)?;
///     let mut state = solver.into_state();
///
///     problem.eqn_mut().set_params(p);
///     method.set_consistent(problem, &mut state)?;
///
///     let mut solver = method.solver_from_state(problem, state)?;
///     solver.solve(t2)?;
///     Ok(solver.into_state().as_ref().y.clone())
/// }
/// ```
pub trait OdeMethod<Eqn: OdeEquations> {
    type State: OdeSolverState<Eqn::V>;

    type Solver<'a>: OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        Eqn: 'a;

    /// An initial state for `problem`. The implicit methods make it consistent with the mass
    /// matrix, if there is one.
    fn state(&self, problem: &OdeSolverProblem<Eqn>) -> Result<Self::State, DiffsolError>;

    /// A solver for `problem` that starts from `state`.
    fn solver_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::Solver<'a>, DiffsolError>;

    /// A solver for `problem` that starts from [Self::state].
    fn solver<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::Solver<'a>, DiffsolError> {
        self.solver_from_state(problem, self.state(problem)?)
    }

    /// Make `state` consistent with `problem` after a change to either: calculate the time
    /// derivatives again, and solve for the algebraic states (see
    /// [crate::StateRefMut::set_consistent]). This does not change the sensitivities.
    ///
    /// # Errors
    /// Returns an error if a solve fails, or if there is a mass matrix and the method is
    /// explicit.
    fn set_consistent(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        state: &mut Self::State,
    ) -> Result<(), DiffsolError>;
}

/// An [OdeMethod] that can also solve for the forward sensitivities.
pub trait OdeMethodSens<Eqn: OdeEquationsImplicitSens>: OdeMethod<Eqn> {
    type SensSolver<'a>: SensitivitiesOdeSolverMethod<'a, Eqn>
        + OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        Eqn: 'a;

    /// As [OdeMethod::state], with the initial sensitivities.
    fn state_sens(&self, problem: &OdeSolverProblem<Eqn>) -> Result<Self::State, DiffsolError>;

    /// A solver for `problem` and its forward sensitivities that starts from `state`.
    fn solver_sens_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::SensSolver<'a>, DiffsolError>;

    /// A solver for `problem` and its forward sensitivities that starts from
    /// [Self::state_sens].
    fn solver_sens<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::SensSolver<'a>, DiffsolError> {
        self.solver_sens_from_state(problem, self.state_sens(problem)?)
    }

    /// As [OdeMethod::set_consistent], and then the same for the sensitivities.
    fn set_consistent_sens(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        state: &mut Self::State,
    ) -> Result<(), DiffsolError>;
}

/// An [OdeMethod] that can also solve for the first- and second-order forward sensitivities.
pub trait OdeMethodSens2<Eqn: OdeEquationsImplicitHessian>: OdeMethodSens<Eqn> {
    type Sens2Solver<'a>: Sensitivities2OdeSolverMethod<'a, Eqn>
        + OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        Eqn: 'a;

    /// As [OdeMethod::state], with the initial first- and second-order sensitivities.
    fn state_sens2(&self, problem: &OdeSolverProblem<Eqn>) -> Result<Self::State, DiffsolError>;

    /// A solver for `problem` and its first- and second-order sensitivities that starts from
    /// `state`.
    fn solver_sens2_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::Sens2Solver<'a>, DiffsolError>;

    /// A solver for `problem` and its first- and second-order sensitivities that starts from
    /// [Self::state_sens2].
    fn solver_sens2<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::Sens2Solver<'a>, DiffsolError> {
        self.solver_sens2_from_state(problem, self.state_sens2(problem)?)
    }

    /// As [OdeMethodSens::set_consistent_sens], and then the same for the second-order
    /// sensitivities.
    fn set_consistent_sens2(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        state: &mut Self::State,
    ) -> Result<(), DiffsolError>;
}

/// An [OdeMethod] that can also solve the adjoint equations backwards in time. The forward
/// solver `S` can be of a different method.
pub trait OdeMethodAdjoint<Eqn: OdeEquationsImplicitAdjoint>: OdeMethod<Eqn> {
    type AdjointSolver<'a, S: OdeSolverMethod<'a, Eqn>>: AdjointOdeSolverMethod<'a, Eqn, S>
        + OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        Eqn: 'a;

    /// A state for the start of the backward solve of `adjoint_eqn` (see
    /// [OdeSolverProblem::adjoint_equations]), at the last time of its checkpoints. The implicit
    /// methods make it consistent with the mass matrix, if there is one.
    fn state_adjoint<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AdjointEquations<'a, Eqn, S>,
    ) -> Result<Self::State, DiffsolError>;

    /// A solver for `adjoint_eqn` that starts from `state`, which must be consistent.
    fn solver_adjoint_from_state<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
    ) -> Result<Self::AdjointSolver<'a, S>, DiffsolError>;

    /// A solver for the adjoint equations of `problem` that starts from [Self::state_adjoint].
    ///
    /// # Arguments
    /// - `checkpointer`: the checkpoints of the forward solve
    /// - `solver`: a solver that replays the forward solve between checkpoints. It can be `None`
    ///   only if the checkpoints already cover all the times.
    /// - `nout_override`: the number of losses, if it is not the number of outputs of the
    ///   equations
    fn solver_adjoint<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        checkpointer: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<Self::AdjointSolver<'a, S>, DiffsolError> {
        let mut adjoint_eqn = problem.adjoint_equations(checkpointer, solver, nout_override)?;
        let state = self.state_adjoint(problem, &mut adjoint_eqn)?;
        self.solver_adjoint_from_state(problem, state, adjoint_eqn)
    }
}

/// An [OdeMethod] that can also solve the first- and second-order adjoint equations backwards in
/// time.
pub trait OdeMethodAdjoint2<Eqn: OdeEquationsImplicitSecondOrderAdjoint>:
    OdeMethodAdjoint<Eqn>
{
    type Adjoint2Solver<'a, S: OdeSolverMethod<'a, Eqn>>: Adjoint2OdeSolverMethod<'a, Eqn, S>
        + OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        Eqn: 'a;

    /// As [OdeMethodAdjoint::state_adjoint], for the equations of
    /// [OdeSolverProblem::adjoint2_equations].
    fn state_adjoint2<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AdjointEquations<'a, Eqn, S>,
        adjoint2_eqn: &mut Adjoint2Equations<'a, Eqn, S>,
    ) -> Result<Self::State, DiffsolError>;

    /// A solver for `adjoint_eqn` and `adjoint2_eqn` that starts from `state`, which must be
    /// consistent.
    fn solver_adjoint2_from_state<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
        adjoint2_eqn: Adjoint2Equations<'a, Eqn, S>,
    ) -> Result<Self::Adjoint2Solver<'a, S>, DiffsolError>;

    /// A solver for the first- and second-order adjoint equations of `problem` that starts from
    /// [Self::state_adjoint2]. The arguments are as for [OdeMethodAdjoint::solver_adjoint], but
    /// the checkpoints and `solver` must have the forward sensitivities.
    fn solver_adjoint2<'a, S: OdeSolverMethod<'a, Eqn>>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        checkpointer: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<Self::Adjoint2Solver<'a, S>, DiffsolError> {
        let (mut adjoint_eqn, mut adjoint2_eqn) =
            problem.adjoint2_equations(checkpointer, solver, nout_override)?;
        let state = self.state_adjoint2(problem, &mut adjoint_eqn, &mut adjoint2_eqn)?;
        self.solver_adjoint2_from_state(problem, state, adjoint_eqn, adjoint2_eqn)
    }
}

/// An [OdeMethod] whose steps have a reverse-mode derivative (see [StepVjp]).
pub trait OdeMethodVjp<Eqn: OdeEquationsImplicitAdjoint>: OdeMethod<Eqn> {
    /// The type of [OdeMethod::Solver], which has [StepVjp] for these equations.
    type VjpSolver<'a>: StepVjp<'a, Eqn> + OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        Eqn: 'a;

    /// As [OdeMethod::solver_from_state].
    fn solver_vjp_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::VjpSolver<'a>, DiffsolError>;

    /// As [OdeMethod::solver].
    fn solver_vjp<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::VjpSolver<'a>, DiffsolError> {
        self.solver_vjp_from_state(problem, self.state(problem)?)
    }
}

/// An [OdeMethod] whose steps with forward sensitivities have a second-order reverse-mode
/// derivative (see [StepVjp2]).
pub trait OdeMethodVjp2<Eqn: OdeEquationsImplicitSecondOrderAdjoint>: OdeMethodSens<Eqn> {
    /// The type of [OdeMethodSens::SensSolver], which has [StepVjp2] for these equations.
    type Vjp2Solver<'a>: StepVjp2<'a, Eqn> + OdeSolverMethod<'a, Eqn, State = Self::State>
    where
        Eqn: 'a;

    /// As [OdeMethodSens::solver_sens_from_state].
    fn solver_vjp2_from_state<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
        state: Self::State,
    ) -> Result<Self::Vjp2Solver<'a>, DiffsolError>;

    /// As [OdeMethodSens::solver_sens].
    fn solver_vjp2<'a>(
        &self,
        problem: &'a OdeSolverProblem<Eqn>,
    ) -> Result<Self::Vjp2Solver<'a>, DiffsolError> {
        self.solver_vjp2_from_state(problem, self.state_sens(problem)?)
    }
}

#[cfg(test)]
mod tests;
