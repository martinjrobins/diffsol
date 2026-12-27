//! The correction of the first-order forward sensitivities at a stop (a root with no reset).

use crate::{
    error::DiffsolError,
    ode_equations::sens_equations::ParamTerm,
    ode_solver::root_event::{flow_derivative, root_flow_denominator, root_time_sens},
    ode_solver::sensitivities::write_channels,
    ode_solver_error, DefaultDenseMatrix, NonLinearOpJacobian, OdeEquationsImplicitSens,
    OdeSolverProblem, Op, StateRef, Vector,
};

/// The values of the stop-time correction of [write_stop_sens_out].
pub(crate) struct StopSens<V> {
    /// `d = r_y f + r_t` of the root, one value per batch
    pub(crate) d: V,
    /// the derivative `τ_j` of the stop time, one value per (batch, direction)
    pub(crate) tau: V,
    /// the time derivative `u̇` of the output (`f` with no output function)
    pub(crate) udot: V,
}

/// Write the sensitivities of the output into column `col` of `ret_sens`, for a solve that
/// stopped at root `root_idx` (with no reset) at the time `τ` of `state`.
///
/// The stop time changes with the parameters: for each sensitivity channel `j`,
/// `τ_j = -[r_y s_j + r_p e_j]_k / d` (see [root_time_sens]). The output at the stop then has the
/// sensitivity `u_y s_j + u_p e_j + τ_j u̇`, with `u̇ = u_y f + u_t` (with no output function, the
/// output is the state and the sensitivity is `s_j + τ_j f`).
///
/// Returns the values of the correction, for the second-order sensitivities.
///
/// # Errors
/// Returns an error if the problem has no root function, if `root_idx` is out of bounds or if
/// `d` is zero.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_stop_sens_out<Eqn>(
    problem: &OdeSolverProblem<Eqn>,
    state: &StateRef<'_, Eqn::V>,
    root_idx: usize,
    ret_sens: &mut [<Eqn::V as DefaultDenseMatrix>::M],
    col: usize,
    tmp_nsens_out: &mut Eqn::V,
    tmp_out_sens: &mut ParamTerm<'_, <Eqn as Op>::M>,
) -> Result<StopSens<Eqn::V>, DiffsolError>
where
    Eqn: OdeEquationsImplicitSens,
    Eqn::V: DefaultDenseMatrix,
{
    let root = problem
        .eqn
        .root()
        .ok_or_else(|| ode_solver_error!(Other, "No root operator configured for this problem"))?;
    let d = root_flow_denominator(
        &root,
        root_idx,
        state.t,
        state.y,
        state.dy,
        "stop-time sensitivity correction",
    )?;
    let tau_p = root_time_sens(
        &root,
        root_idx,
        state.t,
        state.y,
        state.s,
        problem.sens_seed.as_ref(),
        &d,
    );

    // the sensitivities of the output at fixed time, and the time derivative of the output
    let mut state_sens;
    let (sens_out, udot) = match problem.eqn.out() {
        Some(out) => {
            // dg/dp = g_y * S + g_p, see `dense_write_out_sensitivities`
            out.jac_mul_inplace(state.y, state.t, state.s, tmp_nsens_out);
            tmp_out_sens.update(&out, state.y, state.t);
            tmp_out_sens.add_to(tmp_nsens_out);
            let udot = flow_derivative(&out, state.t, state.y, state.dy);
            (tmp_nsens_out, udot)
        }
        None => {
            state_sens = state.s.clone();
            (&mut state_sens, state.dy.clone())
        }
    };
    // add the change of the stop time, τ_j u̇, in each channel
    sens_out.for_each_batch([&tau_p, &udot], |sens, [tau, udot], _| {
        for (s, u) in sens.iter_mut().zip(udot.iter()) {
            *s += tau[0] * *u;
        }
    });

    let mut tmp = Eqn::V::zeros(udot.len(), problem.context().clone());
    write_channels(sens_out, col, ret_sens, &mut tmp);
    Ok(StopSens {
        d,
        tau: tau_p,
        udot,
    })
}
