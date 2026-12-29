//! The initial states of the backward solves, for all the methods.

use crate::{
    error::DiffsolError, Adjoint2Equations, AdjointEquations, LinearSolver, OdeEquations,
    OdeEquationsImplicitAdjoint, OdeEquationsImplicitSecondOrderAdjoint, OdeSolverMethod,
    OdeSolverProblem, OdeSolverState,
};

/// Set the initial step size of a new adjoint state, for a solver of order `order`. The state must
/// have the negative of the last forward step size: a fixed step size keeps it, and the heuristic
/// uses its sign.
fn set_step_size<Eqn, State>(
    problem: &OdeSolverProblem<Eqn>,
    state: &mut State,
    order: usize,
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquations,
    State: OdeSolverState<Eqn::V>,
{
    if problem.ode_options.fixed_step {
        return Ok(());
    }
    let mut state = state.as_mut();
    // the heuristic works on the main state and the main tolerances, so it is the main
    // equations that are evaluated (the augmented rhs writes one channel per batch lane)
    state.set_step_size(*state.h, &problem.atol, problem.rtol, &problem.eqn, order);
    state.cap_initial_step_size(&problem.ode_options)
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
    let t = adjoint_eqn.last_t();
    let mut state = State::new_without_initialise_augmented_at(problem, adjoint_eqn, t)?;
    *state.as_mut().h = -adjoint_eqn.last_state_h();
    // with no mass matrix the new state is already consistent
    if problem.eqn.mass().is_some() {
        let mut state = state.as_mut();
        state.set_consistent::<LS, _>(problem)?;
        state.set_consistent_augmented::<LS, _, _>(problem, adjoint_eqn)?;
    }
    set_step_size(problem, &mut state, order)?;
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
    let t = adjoint_eqn.last_t();
    let mut state =
        State::new_without_initialise_augmented2_at(problem, adjoint_eqn, adjoint2_eqn, t)?;
    *state.as_mut().h = -adjoint_eqn.last_state_h();
    if problem.eqn.mass().is_some() {
        let mut state = state.as_mut();
        state.set_consistent::<LS, _>(problem)?;
        state.set_consistent_augmented::<LS, _, _>(problem, adjoint_eqn)?;
        state.set_consistent_augmented2::<LS, _, _>(problem, adjoint2_eqn)?;
    }
    set_step_size(problem, &mut state, order)?;
    Ok(state)
}
