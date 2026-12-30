//! Hooks for each equation type that [`GenericSolve`](crate::solve::GenericSolve) uses.
//!
//! With these hooks, the same runtime API can solve DiffSL equations and other equation types,
//! for example [`OdeCallbacks`](crate::ode_callbacks::OdeCallbacks).

use crate::{
    error::{unsupported, DiffsolRtError},
    ode_solver_type::OdeSolverType,
};

/// What a solve needs from the equations. See [`SolveEqn::check_requirement`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EqnRequirement {
    /// A plain forward solve with the given method.
    Solve(OdeSolverType),
    /// A forward sensitivity solve.
    FwdSens,
    /// A forward pass followed by an adjoint backward pass, both with the given method.
    Adjoint(OdeSolverType),
    /// A forward pass followed by a reverse-mode pass back through its steps, with the given
    /// method (see [`diffsol::StepVjp`]).
    Vjp(OdeSolverType),
    /// A solve of the first- and second-order forward sensitivities.
    FwdSens2,
    /// A forward pass with the first-order sensitivities, followed by a second-order adjoint
    /// backward pass, both with the given method.
    Adjoint2 {
        method: OdeSolverType,
        /// The outputs are the integrals of `out` (the continuous adjoint), and not the values of
        /// `out` at some times.
        integrate_out: bool,
    },
    /// A forward pass with the first-order sensitivities, followed by a second-order reverse-mode
    /// pass back through its steps, with the given method (see [`diffsol::StepVjp2`]).
    Vjp2(OdeSolverType),
}

/// The hooks for one equation type.
pub(crate) trait SolveEqn {
    /// Serialize the equations, so that the solver can be made again later.
    fn serialized(&self) -> Result<Vec<u8>, DiffsolRtError> {
        unsupported("ODE serialization is only supported for JIT-backed solvers")
    }

    /// Before a solve, check that the equations give all that `requirement` needs.
    fn check_requirement(&self, _requirement: EqnRequirement) -> Result<(), DiffsolRtError> {
        Ok(())
    }

    /// Check that the current parameters are valid for the solver.
    fn check_params(&self) -> Result<(), DiffsolRtError> {
        Ok(())
    }

    /// Take and clear the message of the error that the equations recorded during evaluation,
    /// if any.
    fn take_error(&self) -> Option<String> {
        None
    }
}
