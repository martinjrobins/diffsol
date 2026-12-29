//! The correction of the second-order adjoint at a stop (a root with no reset).

use crate::{
    error::DiffsolError,
    ode_equations::adjoint2_equations::Adjoint2Lanes,
    ode_solver::adjoint2::{output_derivative, JumpLs, Jumps2},
    ode_solver::root_event::{
        channel_output, dot, flow_derivative, transpose_derivative, RootEvent2,
    },
    scale, Adjoint2OdeSolverMethod, DefaultDenseMatrix, DefaultSolver, DenseMatrix,
    OdeEquationsImplicitSecondOrderAdjoint, OdeSolverMethod, OdeSolverState, Op, Vector,
};
use num_traits::One;

/// Apply the first- and the second-order corrections for a forward solve that stopped at root
/// `root_idx` (with no reset), at the time `τ` of the solver, together with the jumps of the data
/// of the stop column. `data` holds the jumps and the index of the stop column (`None` if there is
/// no data at the stop).
///
/// The stop time `τ(p)` changes with the parameters. With `h_i` the loss of the stop column (with
/// gradient `dgdu_i` and Hessian `D2_i`) and `ġ = g_y f + g_t`, the first-order values are
/// `α = C / d`, `C = dgdu_i · ġ + g_i` (the second term only if the problem integrates its output),
/// and `Mᵀλ = g_y^T dgdu_i - r_y^T e α`. The second-order values are the derivative of these at
/// `(y(τ(p)), p, τ(p))`, with the time shift back to the fixed time `τ`. For each lane `(i, k)`,
/// with the directions `ξ_k` and `φ` of [RootEvent2]:
///
/// ```text
/// Dg_k  = g_y (s_k + f τ_k) + g_p v_k + g_t τ_k
/// D_k ġ = D̃²g[ξ_k, φ] + g_y (ṡ_k + ÿ τ_k)
/// D_k C = (D2_i Dg_k) · ġ + dgdu_i · D_k ġ + (Dg_k)_i
/// D_k α = (D_k C - α D_k d) / d
/// Mᵀμ   = g_y^T D2_i Dg_k + Ĥ_g[ξ_k]^T dgdu_i - Ĥ_r[ξ_k]^T e α - r_y^T e D_k α - Mᵀλ̇ τ_k
/// Δdq   = g_p^T D2_i Dg_k + Ĥᵖ_g[ξ_k]^T dgdu_i - Ĥᵖ_r[ξ_k]^T e α - r_p^T e D_k α - q̇ τ_k
/// ```
///
/// `λ̇` and `q̇` are for the `λ` after both first-order changes, so the data and the stop-time
/// correction are one step. The projection onto the differential states is as for the reset (see
/// [crate::StateRefMut::apply_adjoint2_reset]).
pub(crate) fn apply_stop2_with_adjoint<'a, Eqn, Solver, AdjointSolver>(
    solver: &mut AdjointSolver,
    root_idx: usize,
    mut data: Option<(&mut Jumps2<Eqn>, usize)>,
    dgdu_eval: &[&<Eqn::V as DefaultDenseMatrix>::M],
    d2gdu2_eval: &[&<Eqn::V as DefaultDenseMatrix>::M],
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint + 'a,
    Eqn::V: DefaultDenseMatrix,
    Eqn::M: DefaultSolver,
    Solver: OdeSolverMethod<'a, Eqn>,
    AdjointSolver: Adjoint2OdeSolverMethod<'a, Eqn, Solver>,
{
    let problem = solver.problem();
    let eqn = &problem.eqn;
    let integrate_out = problem.integrate_out;
    let aug_eqn = solver.augmented_eqn().unwrap();
    let last = aug_eqn.checkpointing_last_state(aug_eqn.checkpointing_len() - 1);
    let fwd = last.as_ref();
    let (t, y, f) = (fwd.t, fwd.y, fwd.dy);

    // the first-order correction, then the first-order data jump. The projection is at the same
    // point, so the impulses ν of the two are added
    let dgdu_at_root = data
        .as_ref()
        .map(|&(_, col)| dgdu_eval.iter().map(move |dgdu| dgdu.column(col)));
    let jump = {
        let (mut state, adjoint_eqn, _) = solver.state_and_adjoint_eqns_mut();
        state.state_mut_adjoint_terminal_root_mass_nu::<JumpLs<Eqn>, _, _>(
            problem,
            adjoint_eqn,
            root_idx,
            last.as_ref(),
            dgdu_at_root,
        )?
    };
    let Some(mut jump) = jump else {
        // all the data is before the stop time: the loss does not change with it
        return Ok(());
    };
    if let Some((jumps, col)) = data.as_mut() {
        let col = *col;
        let dgdus = dgdu_eval.iter().map(|dgdu| dgdu.column(col));
        jumps.first.integrate_delta_g(solver, dgdus)?;
        if let (Some(nu), Some(nu_data)) = (jump.nu.as_mut(), jumps.first.algebraic_multiplier()) {
            *nu += nu_data;
        }
    }
    {
        let (mut state, adjoint_eqn, _) = solver.state_and_adjoint_eqns_mut();
        state.set_consistent_augmented::<JumpLs<Eqn>, _, _>(problem, adjoint_eqn)?;
    }

    // all the values in the lanes of μ
    let lanes = solver.adjoint2_eqn().lanes();
    let event = RootEvent2::new::<JumpLs<Eqn>, _>(
        problem,
        lanes,
        root_idx,
        &fwd,
        "second-order stop-time adjoint correction",
    )?;
    let dg = output_derivative(eqn, lanes, t, y, &event.xi, Some(&event.tau));
    // (D_k C, w, dq)
    let mut second = match data {
        Some((jumps, col)) => {
            jumps.dg_mu.copy_from(&dg);
            jumps.loss_derivatives(lanes, col, dgdu_eval, d2gdu2_eval);
            stop_data_jump(eqn, lanes, &event, (t, y, f), (&jumps.dgdu_mu, &jumps.w_mu))
        }
        None => (
            lanes.zeros(1),
            lanes.zeros(eqn.rhs().nstates()),
            lanes.zeros(eqn.rhs().nparams()),
        ),
    };
    if integrate_out {
        let (nk, nchannels) = (lanes.ndirections(), lanes.nchannels());
        second.0.for_each_batch([&dg], |dc, [dg], lane| {
            dc[0] += channel_output(dg, (lane / nk) % nchannels);
        });
    }
    let (mut state, _, adjoint2_eqn) = solver.state_and_adjoint_eqns_mut();
    state.finish_adjoint2_jump(problem, adjoint2_eqn, &event, (t, y), jump, second)
}

/// The data terms of the second-order jump at a stop (see [apply_stop2_with_adjoint]), without the
/// terms of the root: `D_k C`, and the jumps `w` of `Mᵀμ` and `dq` of `sg2`,
///
/// ```text
/// w  = g_y^T D2_i Dg_k + Ĥ_g[ξ_k]^T dgdu_i
/// dq = g_p^T D2_i Dg_k + Ĥᵖ_g[ξ_k]^T dgdu_i
/// ```
///
/// `y` and `f` are the state at the stop and its time derivative, and `dgdu` and `d2_dg` are
/// `dgdu_i` and `D2_i Dg_k` in the lanes of `μ`.
pub(crate) fn stop_data_jump<Eqn>(
    eqn: &Eqn,
    lanes: &Adjoint2Lanes<Eqn::V>,
    event: &RootEvent2<Eqn::V>,
    (t, y, f): (Eqn::T, &Eqn::V, &Eqn::V),
    (dgdu, d2_dg): (&Eqn::V, &Eqn::V),
) -> (Eqn::V, Eqn::V, Eqn::V)
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
{
    let v = lanes.directions();
    // ġ (one lane per batch), D_k ġ and the jumps
    let (gdot, dgdot, w, dq) = match eqn.out() {
        Some(out) => {
            let xi = (&event.xi, v, Some(&event.tau));
            let (mut w, mut dq) = transpose_derivative(&out, (t, y), xi, (dgdu, d2_dg));
            // the sign rule: the adjoint methods return the negative transpose
            w *= scale(-Eqn::T::one());
            dq *= scale(-Eqn::T::one());
            let gdot = flow_derivative(&out, t, y, f);
            (gdot, event.flow_derivative(&out, (t, y, v)), w, dq)
        }
        // with no output function the output is the state
        None => {
            let dq = lanes.zeros(eqn.rhs().nparams());
            (f.clone(), event.df.clone(), d2_dg.clone(), dq)
        }
    };
    let mut dc = lanes.zeros(1);
    dc.for_each_batch(
        [d2_dg, &gdot, dgdu, &dgdot],
        |dc, [d2_dg, gdot, dgdu, dgdot], _| dc[0] = dot(d2_dg, gdot) + dot(dgdu, dgdot),
    );
    (dc, w, dq)
}
