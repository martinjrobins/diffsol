//! The correction of the second-order adjoint at a stop (a root with no reset).

use crate::{
    error::DiffsolError,
    ode_solver::adjoint2::{
        algebraic_states, first_order_adjoint_rhs, output_derivative, JumpLs, Jumps2,
    },
    ode_solver::adjoint_stop::AdjointStopJump,
    ode_solver::root_event::{channel_output, dot, flow_derivative, RootEvent2},
    Adjoint2OdeSolverMethod, DefaultDenseMatrix, DefaultSolver, DenseMatrix, LinearOp,
    OdeEquations, OdeEquationsImplicitSecondOrderAdjoint, OdeSolverMethod, OdeSolverState, Op,
    SensEquations, Vector,
};
use std::ops::AddAssign;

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
/// [StateRefMut::apply_adjoint2_reset]).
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
    let Some(AdjointStopJump {
        projection,
        mut nu,
        alpha,
    }) = jump
    else {
        // all the data is before the stop time: the loss does not change with it
        return Ok(());
    };
    if let Some((jumps, col)) = data.as_mut() {
        let col = *col;
        let dgdus = dgdu_eval.iter().map(|dgdu| dgdu.column(col));
        jumps.first.integrate_delta_g(solver, dgdus)?;
        if let (Some(nu), Some(nu_data)) = (nu.as_mut(), jumps.first.algebraic_multiplier()) {
            *nu += nu_data;
        }
    }
    {
        let (mut state, adjoint_eqn, _) = solver.state_and_adjoint_eqns_mut();
        state.set_consistent_augmented::<JumpLs<Eqn>, _, _>(problem, adjoint_eqn)?;
    }
    let mass_t = solver.augmented_eqn().unwrap().mass().map(|m| m.matrix(t));
    let algebraic = algebraic_states(mass_t.as_ref());
    let lambda = solver.state().s;
    let (ldot, qdot) =
        first_order_adjoint_rhs(eqn, algebraic.as_ref(), t, y, lambda, integrate_out);

    // all the values in the lanes of μ
    let lanes = solver.adjoint2_eqn().lanes();
    let mu_ctx = lanes.context().clone();
    let v = lanes.directions().clone();
    let event = RootEvent2::new::<JumpLs<Eqn>, _>(
        problem,
        &mut SensEquations::new(problem)?,
        lanes,
        root_idx,
        &fwd,
        "second-order stop-time adjoint correction",
    )?;
    let (ldot, qdot, alpha) = (
        lanes.lambda_lanes(&ldot),
        lanes.lambda_lanes(&qdot),
        lanes.lambda_lanes(&alpha),
    );
    let nu = nu.map(|nu| lanes.lambda_lanes(&nu));
    let (nstates, nparams) = (eqn.rhs().nstates(), eqn.rhs().nparams());
    let mut w = lanes.zeros(nstates);
    let mut ddq = lanes.zeros(nparams);
    // D_k C
    let mut dc = lanes.zeros(1);
    let dg = output_derivative(eqn, lanes, t, y, &event.xi, &event.tau);
    if integrate_out {
        let (nk, nchannels) = (lanes.ndirections(), lanes.nchannels());
        dc.for_each_batch([&dg], |dc, [dg], lane| {
            dc[0] = channel_output(dg, (lane / nk) % nchannels);
        });
    }
    if let Some((jumps, col)) = data {
        jumps.dg_mu.copy_from(&dg);
        jumps.s_mu.copy_from(&event.xi);
        jumps.loss_derivatives(lanes, col, dgdu_eval, d2gdu2_eval);
        jumps.data_jump(eqn, lanes, t, Some(&event.tau));
        w += &jumps.inc_mu;
        ddq -= &jumps.inc_p;
        // D2_i Dg_k and dgdu_i
        let (d2_dg, dgdu) = (&jumps.w_mu, &jumps.dgdu_mu);
        // ġ (one lane per batch) and D_k ġ
        let (gdot, dgdot) = match eqn.out() {
            Some(out) => (
                flow_derivative(&out, t, y, f),
                event.flow_derivative(&out, (t, y, &v)),
            ),
            // with no output function the output is the state
            None => (f.clone(), event.df.clone()),
        };
        dc.for_each_batch(
            [d2_dg, &gdot, dgdu, &dgdot],
            |dc, [d2_dg, gdot, dgdu, dgdot], _| dc[0] += dot(d2_dg, gdot) + dot(dgdu, dgdot),
        );
    }
    let root = eqn.root().expect("a root operator");
    let dd = event.flow_derivative(&root, (t, y, &v));
    let mut dalpha = lanes.zeros(alpha.len());
    dalpha.for_each_batch([&dc, &alpha, &dd, &event.d], |da, [dc, alpha, dd, d], _| {
        da[root_idx] = (dc[0] - alpha[root_idx] * dd[root_idx]) / d[0];
    });
    event.add_root_terms(
        &root,
        (t, y, &v),
        (&alpha, &dalpha),
        (&ldot, &qdot),
        (&mut w, &mut ddq),
    );

    // move the jump of Mᵀμ onto μ, with the derivative of the projection along ξ
    let mut scratch = projection.scratch(mu_ctx);
    let (mut state, _, adjoint2_eqn) = solver.state_and_adjoint_eqns_mut();
    state.sg2.add_assign(&ddq);
    projection.project_add2(
        &mut scratch,
        &mut w,
        nu.as_ref(),
        (&event.xi, &v, Some(&event.tau)),
        state.s2,
        state.sg2,
        &eqn.rhs(),
        y,
        t,
    )?;
    state.set_consistent_augmented2::<JumpLs<Eqn>, _, _>(problem, adjoint2_eqn)
}
