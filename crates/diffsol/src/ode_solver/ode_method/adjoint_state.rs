//! The initial states of the backward solves, for all the methods.

use crate::{
    error::DiffsolError, Adjoint2Equations, AdjointEquations, LinearSolver, OdeEquations,
    OdeEquationsAdjoint, OdeEquationsImplicitAdjoint, OdeEquationsImplicitSecondOrderAdjoint,
    OdeSolverMethod, OdeSolverProblem, OdeSolverState,
};

/// Set the initial step size of a new adjoint state from `h`, which is negative, for a solver of
/// order `order`.
fn set_step_size<Eqn, State>(
    problem: &OdeSolverProblem<Eqn>,
    state: &mut State,
    h: Eqn::T,
    order: usize,
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquations,
    State: OdeSolverState<Eqn::V>,
{
    state
        .as_mut()
        // the heuristic works on the main state and the main tolerances, so it is the main
        // equations that are evaluated (the augmented rhs writes one channel per batch lane)
        .set_step_size(h, &problem.atol, problem.rtol, &problem.eqn, order);
    state.as_mut().cap_initial_step_size(&problem.ode_options)
}

/// The first step size of the backward solve: the size of the last forward step or, if there is
/// none, the initial step size of the problem.
fn backward_step_size<Eqn: OdeEquations>(
    problem: &OdeSolverProblem<Eqn>,
    last_h: Option<Eqn::T>,
) -> Eqn::T {
    -last_h.unwrap_or(problem.h0)
}

/// The state for the adjoint equations of a problem with no mass matrix.
pub(super) fn state_adjoint_without_mass<'a, Eqn, S, State>(
    problem: &'a OdeSolverProblem<Eqn>,
    adjoint_eqn: &mut AdjointEquations<'a, Eqn, S>,
    order: usize,
) -> Result<State, DiffsolError>
where
    Eqn: OdeEquationsAdjoint,
    S: OdeSolverMethod<'a, Eqn>,
    State: OdeSolverState<Eqn::V>,
{
    let (t, h) = (adjoint_eqn.last_t(), adjoint_eqn.last_h());
    let mut state = State::new_without_initialise_augmented_at(problem, adjoint_eqn, t)?;
    set_step_size(problem, &mut state, backward_step_size(problem, h), order)?;
    Ok(state)
}

/// The consistent state for the adjoint equations.
pub(super) fn state_adjoint<'a, LS, Eqn, S, State>(
    problem: &'a OdeSolverProblem<Eqn>,
    adjoint_eqn: &mut AdjointEquations<'a, Eqn, S>,
    order: usize,
) -> Result<State, DiffsolError>
where
    LS: LinearSolver<Eqn::M>,
    Eqn: OdeEquationsImplicitAdjoint,
    S: OdeSolverMethod<'a, Eqn>,
    State: OdeSolverState<Eqn::V>,
{
    let (t, h) = (adjoint_eqn.last_t(), adjoint_eqn.last_h());
    let h = backward_step_size(problem, h);
    let mut state = State::new_without_initialise_augmented_at(problem, adjoint_eqn, t)?;
    // with no mass matrix the new state is already consistent
    if problem.eqn.mass().is_some() {
        let mut state = state.as_mut();
        // (the consistent derivative of the algebraic adjoint states uses the step size)
        *state.h = h;
        state.set_consistent::<LS, _>(problem)?;
        state.set_consistent_augmented::<LS, _, _>(problem, adjoint_eqn)?;
    }
    set_step_size(problem, &mut state, h, order)?;
    Ok(state)
}

/// The state for the first- and second-order adjoint equations of a problem with no mass matrix.
pub(super) fn state_adjoint2_without_mass<'a, Eqn, S, State>(
    problem: &'a OdeSolverProblem<Eqn>,
    adjoint_eqn: &mut AdjointEquations<'a, Eqn, S>,
    adjoint2_eqn: &mut Adjoint2Equations<'a, Eqn, S>,
    order: usize,
) -> Result<State, DiffsolError>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    S: OdeSolverMethod<'a, Eqn>,
    State: OdeSolverState<Eqn::V>,
{
    let (t, h) = (adjoint_eqn.last_t(), adjoint_eqn.last_h());
    let mut state =
        State::new_without_initialise_augmented2_at(problem, adjoint_eqn, adjoint2_eqn, t)?;
    set_step_size(problem, &mut state, backward_step_size(problem, h), order)?;
    Ok(state)
}

/// The consistent state for the first- and second-order adjoint equations.
pub(super) fn state_adjoint2<'a, LS, Eqn, S, State>(
    problem: &'a OdeSolverProblem<Eqn>,
    adjoint_eqn: &mut AdjointEquations<'a, Eqn, S>,
    adjoint2_eqn: &mut Adjoint2Equations<'a, Eqn, S>,
    order: usize,
) -> Result<State, DiffsolError>
where
    LS: LinearSolver<Eqn::M>,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    S: OdeSolverMethod<'a, Eqn>,
    State: OdeSolverState<Eqn::V>,
{
    let (t, h) = (adjoint_eqn.last_t(), adjoint_eqn.last_h());
    let mut state =
        State::new_without_initialise_augmented2_at(problem, adjoint_eqn, adjoint2_eqn, t)?;
    if problem.eqn.mass().is_some() {
        let mut state = state.as_mut();
        state.set_consistent::<LS, _>(problem)?;
        state.set_consistent_augmented::<LS, _, _>(problem, adjoint_eqn)?;
        state.set_consistent_augmented2::<LS, _, _>(problem, adjoint2_eqn)?;
    }
    set_step_size(problem, &mut state, backward_step_size(problem, h), order)?;
    Ok(state)
}
