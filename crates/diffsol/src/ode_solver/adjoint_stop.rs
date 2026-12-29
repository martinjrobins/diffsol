//! The correction of the first-order adjoint at a stop (a root with no reset).

use crate::{
    error::DiffsolError,
    ode_solver::adjoint::{scatter_channels, AdjointJump, AdjointMassProjection},
    ode_solver::root_event::{channel_output, dot, root_flow_denominator, running_cost},
    ode_solver_error, AdjointOdeSolverMethod, AugmentedOdeEquationsImplicit, Context,
    DefaultDenseMatrix, DefaultSolver, DenseMatrix, LinearSolver, NonLinearOp, NonLinearOpAdjoint,
    NonLinearOpJacobian, NonLinearOpSensAdjoint, OdeEquationsAdjoint, OdeEquationsImplicitAdjoint,
    OdeSolverMethod, OdeSolverProblem, OdeSolverState, Op, Scalar, SegmentEnd, StateRef,
    StateRefMut, Vector,
};

/// The root and the stop column (see [stop_column]) of the adjoint solver's path, if its last
/// segment ends where the forward solve stopped at a root ([crate::SegmentEnd::Stop]). Both are
/// `None` if it does not.
pub(crate) fn adjoint_stop<'a, Eqn, Solver, S>(
    solver: &S,
    t_eval: &[Eqn::T],
) -> (Option<usize>, Option<usize>)
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    Eqn::V: DefaultDenseMatrix,
    Solver: OdeSolverMethod<'a, Eqn>,
    S: AdjointOdeSolverMethod<'a, Eqn, Solver>,
{
    let aug_eqn = solver.augmented_eqn().unwrap();
    let last = aug_eqn.checkpointing_len() - 1;
    let SegmentEnd::Stop { root_idx, tstop } = aug_eqn.checkpointing_end(last) else {
        return (None, None);
    };
    let (_, t_stop) = aug_eqn.checkpointing_bounds(last);
    // a staged solve that reached the last time at a reset: the end time is fixed
    if t_stop == tstop && solver.problem().eqn.reset().is_some() {
        return (None, None);
    }
    // the rounding tolerance within which a time is at the stop time (see
    // [crate::Checkpointing::roundoff])
    let tol = aug_eqn.checkpointing_roundoff(last, t_stop);
    (Some(root_idx), stop_column(t_eval, t_stop, tol))
}

/// If the last segment of the adjoint solver's path ends where the forward solve stopped at a
/// root ([crate::SegmentEnd::Stop]), add the change of the stop time to the adjoint state, then
/// make `ds` and `dsg` consistent (see [crate::StateRefMut::state_mut_adjoint_terminal_root_mass],
/// which also supports a problem with no mass matrix).
/// The loss changes with the stop time if the problem integrates its output, or if there is data
/// in a stop column (see [stop_column]).
pub(crate) fn apply_stop_time_correction<'a, Eqn, Solver, S>(
    solver: &mut S,
    root_idx: usize,
    stop_col: Option<usize>,
    dgdu_eval: &[&<Eqn::V as DefaultDenseMatrix>::M],
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    Eqn::V: DefaultDenseMatrix,
    Eqn::M: DefaultSolver,
    Solver: OdeSolverMethod<'a, Eqn>,
    S: AdjointOdeSolverMethod<'a, Eqn, Solver>,
{
    let aug_eqn = solver.augmented_eqn().unwrap();
    let fwd_state = aug_eqn.checkpointing_last_state(aug_eqn.checkpointing_len() - 1);
    let fwd_state = fwd_state.as_ref();
    // the data term of the stop column. If all the data is before the stop time, there is only
    // the integral term (or no correction, if the problem does not integrate its output)
    let dgdu_at_root = stop_col
        .filter(|_| !dgdu_eval.is_empty())
        .map(|col| dgdu_eval.iter().map(move |dgdu| dgdu.column(col)));
    let problem = solver.problem();
    let (mut state, adj_eqn) = solver
        .state_and_augmented_eqn_mut()
        .ok_or_else(|| ode_solver_error!(Other, "No augmented equations"))?;
    state.state_mut_adjoint_terminal_root_mass::<<Eqn::M as DefaultSolver>::LS, _, _>(
        problem,
        adj_eqn,
        root_idx,
        fwd_state,
        dgdu_at_root,
    )
}

/// The stop column of `t_eval` for a forward solve that stopped at `t_stop`: the first time at or
/// after `t_stop` (the column that the forward dense solve writes with the state at the stop), or
/// the last time if it is before `t_stop` by no more than the rounding tolerance `tol`. `None` if
/// all the times are before the stop.
fn stop_column<T: Scalar>(t_eval: &[T], t_stop: T, tol: T) -> Option<usize> {
    let col = t_eval.partition_point(|&t| t < t_stop);
    if col < t_eval.len() {
        Some(col)
    } else {
        t_eval
            .last()
            .filter(|&&t| t_stop - t <= tol)
            .map(|_| col - 1)
    }
}

/// The stop-time correction of the adjoint before the projection (see
/// [StateRefMut::state_mut_adjoint_terminal_root]).
pub(crate) struct TerminalRootCorrection<V> {
    /// the change of `Mᵀλ`
    pub(crate) lambda: V,
    /// the change of the parameter gradient
    pub(crate) q: V,
    /// the root basis vector, with `α = C / d` at the entry of the root
    pub(crate) alpha: V,
}

/// The stop-time corrections `r_{y,k}ᵀ α`, `r_{p,k}ᵀ α` (with the sign of
/// [NonLinearOpAdjoint::jac_transpose_mul_inplace]) in the lanes of `aug_ctx`, or `None` if there is
/// no correction. `dgdu` is the gradient of the losses at the stop with respect to the output, with
/// channel `i` of batch `b` in lane `b * nchannels + i`.
pub(crate) fn terminal_root_correction<V, Eqn>(
    eqn: &Eqn,
    root_idx: usize,
    forward: StateRef<'_, V>,
    integrate_out: bool,
    dgdu: Option<&V>,
    aug_ctx: &V::C,
) -> Result<Option<TerminalRootCorrection<V>>, DiffsolError>
where
    V: Vector,
    Eqn: OdeEquationsAdjoint<
        T = V::T,
        V = V,
        C = V::C,
        Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                  + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                  + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
    >,
{
    if dgdu.is_none() && !integrate_out {
        return Ok(None);
    }
    let Some(root_op) = eqn.root() else {
        return Ok(None);
    };

    let nchannels = aug_ctx.nbatch() / eqn.context().nbatch();
    let nroots = root_op.nout();
    let d = root_flow_denominator(
        &root_op,
        root_idx,
        forward.t,
        forward.y,
        forward.dy,
        "terminal root adjoint correction",
    )?;
    let mut root_basis = V::zeros(nroots, aug_ctx.clone());
    if let Some(dgdu) = dgdu {
        let f = forward.dy;
        // with no output function the output is the state
        match eqn.out() {
            Some(out_op) => {
                // -u_y^T dgdu
                let mut neg_uy_dgdu = V::zeros(eqn.rhs().nstates(), aug_ctx.clone());
                out_op.jac_transpose_mul_inplace(forward.y, forward.t, dgdu, &mut neg_uy_dgdu);
                let u_t = out_op.time_partial(forward.y, forward.t);
                root_basis.for_each_batch(
                    [dgdu, &neg_uy_dgdu, f, &u_t, &d],
                    |basis, [dgdu, neg_uy_dgdu, f, u_t, d], _| {
                        basis[root_idx] = (dot(dgdu, u_t) - dot(neg_uy_dgdu, f)) / d[0];
                    },
                );
            }
            None => {
                root_basis.for_each_batch([dgdu, f, &d], |basis, [dgdu, f, d], _| {
                    basis[root_idx] = dot(dgdu, f) / d[0];
                });
            }
        }
    }
    if integrate_out {
        // with no output function the integrated output is the identity on the state
        let out = running_cost(eqn, forward.t, forward.y);
        // output `i` for channel `i`, as in the adjoint equations
        root_basis.for_each_batch([&out, &d], |basis, [out, d], lane| {
            basis[root_idx] += channel_output(out, lane % nchannels) / d[0];
        });
    }

    let nstates = eqn.rhs().nstates();
    let nparams = eqn.rhs().nparams();
    let mut lambda_corr = V::zeros(nstates, aug_ctx.clone());
    let mut q_corr = V::zeros(nparams, aug_ctx.clone());
    root_op.jac_transpose_mul_inplace(forward.y, forward.t, &root_basis, &mut lambda_corr);
    root_op.sens_transpose_mul_inplace(forward.y, forward.t, &root_basis, &mut q_corr);
    Ok(Some(TerminalRootCorrection {
        lambda: lambda_corr,
        q: q_corr,
        alpha: root_basis,
    }))
}

impl<V: Vector> StateRefMut<'_, V> {
    /// Add the stop-time correction to the adjoint state at the end of a forward solve that
    /// stopped at root `root_idx` of the root function `r(y, t, p)` (with no reset).
    ///
    /// The stop time `τ(p)` changes with the parameters, so the loss terms at `τ` give the extra
    /// gradient `C τ_p`, with `τ_p = -(r_y s(τ) + r_p) / d` and `d = [r_y f]_k + [r_t]_k`
    /// (`f` the time derivative of the forward state, `k = root_idx`). For each adjoint channel,
    /// with `α = C / d` at entry `k` of the root basis vector, this method adds
    /// `lambda += r_{y,k}^T α` and `q += r_{p,k}^T α` (with the sign of
    /// [NonLinearOpAdjoint::jac_transpose_mul_inplace], which gives `-J^T v`).
    ///
    /// The loss term `C` of each channel is the sum of these terms:
    /// - with `dgdu_at_root`, the data term `C = dgdu · u̇`, with `u̇ = u_y f + u_t`
    ///   (`u̇ = f` with no output function). `dgdu_at_root` holds one vector for each adjoint
    ///   channel: the gradient of the loss at `τ` with respect to the output.
    /// - with `integrate_out`, the integral term `C = u_i(τ)` (output `i` for channel `i`).
    ///
    /// With neither of them there is no correction.
    ///
    /// This function does not change `ds` and `dsg`: call [Self::set_consistent_augmented]
    /// after it. [crate::AdjointOdeSolverMethod::solve_adjoint_backwards_pass] does both, if the
    /// last segment of its path ends at a stop ([crate::SegmentEnd::Stop]).
    ///
    /// # Errors
    /// Returns an error if the equations have a mass matrix (use
    /// [Self::state_mut_adjoint_terminal_root_mass] for them), if `root_idx` is out of bounds or
    /// if `d` is zero.
    ///
    /// # Panics
    /// Panics if the number of adjoint channels does not agree with `dgdu_at_root`, or if it is
    /// larger than the number of outputs for the integral term.
    pub fn state_mut_adjoint_terminal_root<'b, Eqn>(
        &mut self,
        eqn: &Eqn,
        root_idx: usize,
        forward: StateRef<'_, V>,
        integrate_out: bool,
        dgdu_at_root: Option<impl Iterator<Item = V::View<'b>>>,
    ) -> Result<(), DiffsolError>
    where
        V: 'b,
        Eqn: OdeEquationsAdjoint<
            T = V::T,
            V = V,
            C = V::C,
            Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
            Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        >,
    {
        if eqn.mass().is_some() {
            return Err(ode_solver_error!(MassMatrixNotSupported));
        }
        if let Some(corr) =
            self.terminal_root_correction(eqn, root_idx, forward, integrate_out, dgdu_at_root)?
        {
            *self.s += &corr.lambda;
            *self.sg += &corr.q;
        }
        Ok(())
    }

    /// [Self::state_mut_adjoint_terminal_root] for equations with or without a mass matrix,
    /// and with or without algebraic states, followed by [Self::set_consistent_augmented] with
    /// `adjoint_eqn` (the adjoint equations of the last segment, at the stop time).
    ///
    /// The correction `r_{y,k}ᵀ α` is a change of `μ = Mᵀλ`, the part of the adjoint that pairs
    /// with the forward sensitivities. Thus `λ` changes by the solution of `Mᵀ Δλ = r_{y,k}ᵀ α`
    /// on the differential states, with the algebraic part of `r_{y,k}ᵀ α` moved onto the
    /// differential states by the algebraic constraint (this also adds a term to `q`). With no
    /// mass matrix, this is [Self::state_mut_adjoint_terminal_root].
    ///
    /// # Errors
    /// As [Self::state_mut_adjoint_terminal_root], but a mass matrix is supported.
    ///
    /// # Panics
    /// As [Self::state_mut_adjoint_terminal_root].
    pub fn state_mut_adjoint_terminal_root_mass<'b, LS, Eqn, AugEqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AugEqn,
        root_idx: usize,
        forward: StateRef<'_, V>,
        dgdu_at_root: Option<impl Iterator<Item = V::View<'b>>>,
    ) -> Result<(), DiffsolError>
    where
        V: 'b,
        Eqn: OdeEquationsImplicitAdjoint<
            T = V::T,
            V = V,
            C = V::C,
            Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
            Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        >,
        AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        self.state_mut_adjoint_terminal_root_mass_nu::<LS, _, _>(
            problem,
            adjoint_eqn,
            root_idx,
            forward,
            dgdu_at_root,
        )?;
        self.set_consistent_augmented::<LS, _, _>(problem, adjoint_eqn)
    }

    /// [Self::state_mut_adjoint_terminal_root_mass] for the second-order adjoint: it returns the
    /// values of the correction, or `None` if there is no correction, and it does not make the
    /// state consistent (the caller also adds the data jump at the stop first).
    pub(crate) fn state_mut_adjoint_terminal_root_mass_nu<'b, LS, Eqn, AugEqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AugEqn,
        root_idx: usize,
        forward: StateRef<'_, V>,
        dgdu_at_root: Option<impl Iterator<Item = V::View<'b>>>,
    ) -> Result<Option<AdjointJump<Eqn::M, LS>>, DiffsolError>
    where
        V: 'b,
        Eqn: OdeEquationsImplicitAdjoint<
            T = V::T,
            V = V,
            C = V::C,
            Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
            Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        >,
        AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        let eqn = &problem.eqn;
        let (t, y) = (forward.t, forward.y);
        let Some(corr) = self.terminal_root_correction(
            eqn,
            root_idx,
            forward,
            problem.integrate_out,
            dgdu_at_root,
        )?
        else {
            return Ok(None);
        };
        *self.sg += &corr.q;
        let nparams = eqn.rhs().nparams();
        let projection =
            AdjointMassProjection::<_, LS>::at::<Eqn, _>(adjoint_eqn, self.s, t, nparams)?;
        let jump = (corr.lambda, corr.alpha);
        AdjointJump::new(projection, eqn, (t, y), jump, self.s, self.sg).map(Some)
    }

    /// The shared part of [Self::state_mut_adjoint_terminal_root] and
    /// [Self::state_mut_adjoint_terminal_root_mass]: the corrections `r_{y,k}ᵀ α`, `r_{p,k}ᵀ α`
    /// (with the sign of [NonLinearOpAdjoint::jac_transpose_mul_inplace]), or `None` if there is
    /// no correction.
    fn terminal_root_correction<'b, Eqn>(
        &self,
        eqn: &Eqn,
        root_idx: usize,
        forward: StateRef<'_, V>,
        integrate_out: bool,
        dgdu_at_root: Option<impl Iterator<Item = V::View<'b>>>,
    ) -> Result<Option<TerminalRootCorrection<V>>, DiffsolError>
    where
        V: 'b,
        Eqn: OdeEquationsAdjoint<
            T = V::T,
            V = V,
            C = V::C,
            Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
            Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        >,
    {
        let nbatch = eqn.context().nbatch();
        let aug_ctx = self.s.context();
        let nlanes = aug_ctx.nbatch();
        assert!(
            nlanes.is_multiple_of(nbatch)
                && self.sg.context().nbatch() == nlanes
                && self.dsg.context().nbatch() == nlanes,
            "adjoint state lanes do not agree with the problem batch count"
        );
        let nchannels = nlanes / nbatch;
        let dgdu = dgdu_at_root.map(|dgdu_at_root| {
            let dgdu_at_root: Vec<_> = dgdu_at_root.collect();
            assert_eq!(
                dgdu_at_root.len(),
                nchannels,
                "one dgdu vector is necessary for each adjoint channel"
            );
            let mut dgdu = V::zeros(eqn.nout(), aug_ctx.clone());
            scatter_channels(dgdu_at_root.into_iter(), nchannels, &mut dgdu);
            dgdu
        });
        terminal_root_correction(
            eqn,
            root_idx,
            forward,
            integrate_out,
            dgdu.as_ref(),
            aug_ctx,
        )
    }
}

/// Tests of the stop-time correction for a solve that stops at a root (with no reset): the
/// adjoint gradient and the forward sensitivities at the stop against finite differences.
#[cfg(test)]
pub(crate) mod terminal_root_tests {
    use crate::{
        ode_equations::test_models::hessian_models::{model_problem, LogisticRoot, ModelEqn},
        AdjointOdeSolverMethod, Context, DefaultDenseMatrix, DefaultSolver, DenseMatrix,
        MatrixCommon, NalgebraMat, OdeSolverMethod, OdeSolverProblem, OdeSolverState,
        OdeSolverStopReason, SegmentEnd, SensitivitiesOdeSolverMethod, Vector,
    };

    type M = NalgebraMat<f64>;
    type V = <M as MatrixCommon>::V;
    type Eqn = ModelEqn<LogisticRoot, M>;
    type Dense = <V as DefaultDenseMatrix>::M;
    type Ls = <M as DefaultSolver>::LS;

    /// `p = (r, k, y0)`. The root is at `τ ≈ 0.7`, before the last time of [T_EVAL].
    const P: [f64; 3] = [2.0, 2.0, 1.0];
    /// The last time is after the root: its column holds the output at the stop time.
    const T_EVAL: [f64; 3] = [0.2, 0.4, 2.0];
    /// The loss is `L = Σ_c W_c g(t_c)`, so `dgdu` is `W`.
    const W: [f64; 3] = [0.3, -0.5, 1.0];
    const TOL: f64 = 1e-11;

    fn problem(p: &[f64]) -> OdeSolverProblem<Eqn> {
        model_problem::<LogisticRoot, M>(p, TOL, TOL)
    }

    /// Central finite differences of `f` with respect to each parameter at [P].
    fn fd(f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
        (0..P.len())
            .map(|j| {
                let h = 1e-5;
                let mut p = P;
                p[j] += h;
                let fp = f(&p);
                p[j] -= 2.0 * h;
                (fp - f(&p)) / (2.0 * h)
            })
            .collect()
    }

    pub(crate) fn assert_close(what: &str, actual: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(actual.len(), expected.len(), "{what}: length");
        for (j, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tol * (1.0 + e.abs()),
                "{what}: entry {j}: {a} != {e} (actual {actual:?}, expected {expected:?})"
            );
        }
    }

    fn dgdu(w: &[f64]) -> Dense {
        Dense::from_vec(1, w.len(), w.to_vec(), Default::default())
    }

    // The finite differences always use ESDIRK34 solves: the step and order sequence of a BDF
    // solve changes with the parameters, so the BDF loss is not smooth enough for them.

    /// The loss `L(p)` from a dense solve.
    fn data_loss(p: &[f64]) -> f64 {
        let ys = dense_solve(p);
        (0..T_EVAL.len()).map(|c| W[c] * ys.get_index(0, c)).sum()
    }

    /// The output at the stop time, `g(τ(p))`.
    fn stop_output(p: &[f64]) -> f64 {
        dense_solve(p).get_index(0, T_EVAL.len() - 1)
    }

    fn dense_solve(p: &[f64]) -> Dense {
        let problem = problem(p);
        let mut solver = problem.esdirk34::<Ls>().unwrap();
        let (ys, stop) = solver.solve_dense(&T_EVAL).unwrap();
        assert!(matches!(stop, OdeSolverStopReason::RootFound(_, _)));
        assert_eq!(ys.ncols(), T_EVAL.len());
        ys
    }

    /// The integral of the output `∫₀^τ g dt` from a solve that stops at the root.
    fn integral_loss(p: &[f64]) -> f64 {
        let mut problem = problem(p);
        problem.integrate_out = true;
        let mut solver = problem.esdirk34::<Ls>().unwrap();
        let (path, _, _, stop) = solver.solve_with_checkpointing(2.0, None).unwrap();
        assert!(matches!(stop, OdeSolverStopReason::RootFound(_, _)));
        path.last()
            .unwrap()
            .last_checkpoint()
            .as_ref()
            .g
            .get_index(0)
    }

    /// The stop column (the last column) of the forward sensitivities `[channel][column]`.
    fn at_stop(sens: &[Vec<f64>]) -> Vec<f64> {
        sens.iter().map(|s| s[T_EVAL.len() - 1]).collect()
    }

    /// The adjoint gradient of the loss `L` (with data) or of the integral (with no data).
    macro_rules! adjoint_grad {
        ($fwd:ident, $adj:ident, $with_data:expr) => {
            adjoint_grad!($fwd, $adj, $with_data, |_| T_EVAL.to_vec(), &W)
        };
        // the data has the times `$t_eval(τ)` and the weights `$w`
        ($fwd:ident, $adj:ident, $with_data:expr, $t_eval:expr, $w:expr) => {{
            let with_data: bool = $with_data;
            let mut problem = problem(&P);
            problem.integrate_out = !with_data;
            let mut solver = problem.$fwd::<Ls>().unwrap();
            let (path, _, _, stop) = solver.solve_with_checkpointing(2.0, None).unwrap();
            let OdeSolverStopReason::RootFound(_, root_idx) = stop else {
                panic!("the solve must stop at the root, got {stop:?}");
            };
            let segment = path.last().unwrap();
            assert!(matches!(segment.end(), SegmentEnd::Stop { root_idx: i, .. } if i == root_idx));
            let tau = segment.last_checkpoint().as_ref().t;
            let dgdu = dgdu($w);
            let t_eval: Vec<f64> = ($t_eval)(tau);
            let nout = with_data.then_some(1);
            let adjoint = problem.$adj::<Ls, _>(path, Some(solver), nout).unwrap();
            // the pass adds the change of the stop time
            let (state, _) = if with_data {
                adjoint
                    .solve_adjoint_backwards_pass(&t_eval, &[&dgdu])
                    .unwrap()
            } else {
                adjoint.solve_adjoint_backwards_pass(&[], &[]).unwrap()
            };
            state.as_ref().sg.clone_as_vec()
        }};
    }

    /// The stop time of the forward solve.
    macro_rules! adjoint_tau {
        ($fwd:ident) => {{
            let problem = problem(&P);
            let mut solver = problem.$fwd::<Ls>().unwrap();
            let (path, _, _, _) = solver.solve_with_checkpointing(2.0, None).unwrap();
            path.last().unwrap().last_checkpoint().as_ref().t
        }};
    }

    /// The forward sensitivities of the dense solve: `[channel][column]`.
    macro_rules! forward_sens {
        ($sens:ident, $seed:expr) => {{
            let mut problem = problem(&P);
            let seed: Option<Vec<f64>> = $seed;
            if let Some(seed) = seed {
                let ndir = seed.len() / P.len();
                let ctx = problem.context().clone_with_nbatch(ndir).unwrap();
                problem.sens_seed = Some(V::from_vec(seed, ctx));
            }
            let mut solver = problem.$sens::<Ls>().unwrap();
            let (ys, sens, stop) = solver.solve_dense_sensitivities(&T_EVAL).unwrap();
            assert!(matches!(stop, OdeSolverStopReason::RootFound(_, _)));
            assert_eq!(ys.ncols(), T_EVAL.len());
            sens.iter()
                .map(|s| {
                    (0..s.ncols())
                        .map(|c| s.get_index(0, c))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        }};
    }

    macro_rules! terminal_root_tests {
        ($name:ident, $fwd:ident, $sens:ident, $adj:ident) => {
            mod $name {
                use super::*;

                #[test]
                fn data_adjoint_matches_fd() {
                    let expected = fd(data_loss);
                    let grad = adjoint_grad!($fwd, $adj, true);
                    assert_close("data adjoint", &grad, &expected, 1e-5);
                }

                #[test]
                fn integral_adjoint_matches_fd() {
                    let expected = fd(integral_loss);
                    let grad = adjoint_grad!($fwd, $adj, false);
                    assert_close("integral adjoint", &grad, &expected, 1e-5);
                }

                #[test]
                fn forward_sens_at_stop_matches_fd() {
                    let expected = fd(stop_output);
                    let sens = forward_sens!($sens, None);
                    assert_close("forward stop column", &at_stop(&sens), &expected, 1e-5);
                }

                #[test]
                fn forward_sens_with_seed_matches_fd() {
                    let seed = vec![1.0, -0.5, 0.2, 0.3, 0.7, -1.1];
                    let fd_grad = fd(stop_output);
                    let expected: Vec<f64> = seed
                        .chunks(P.len())
                        .map(|dir| dir.iter().zip(&fd_grad).map(|(a, b)| a * b).sum())
                        .collect();
                    let sens = forward_sens!($sens, Some(seed));
                    assert_close(
                        "seeded forward stop column",
                        &at_stop(&sens),
                        &expected,
                        1e-5,
                    );
                }

                #[test]
                fn stop_column_by_position() {
                    // the last time of T_EVAL is after the stop: it is the stop column, the
                    // same as with the stop time itself, also with a rounding error
                    let grad = adjoint_grad!($fwd, $adj, true);
                    for t_last in [
                        |tau: f64| tau,
                        |tau: f64| tau * (1.0 - 8.0 * f64::EPSILON),
                        |tau: f64| tau * (1.0 + 8.0 * f64::EPSILON),
                    ] {
                        let expected = adjoint_grad!(
                            $fwd,
                            $adj,
                            true,
                            |tau| vec![T_EVAL[0], T_EVAL[1], t_last(tau)],
                            &W
                        );
                        assert_close("stop column", &grad, &expected, 1e-12);
                    }
                }

                #[test]
                fn data_after_stop_column_is_not_used() {
                    // the times after the stop column are not used, also not for the scale of the
                    // adjoint atol, so the two passes have the same steps
                    let grad = adjoint_grad!($fwd, $adj, true);
                    let w = [W[0], W[1], W[2], 1e6];
                    let expected = adjoint_grad!(
                        $fwd,
                        $adj,
                        true,
                        |_| vec![T_EVAL[0], T_EVAL[1], T_EVAL[2], 3.0],
                        &w
                    );
                    assert_close("data after the stop column", &grad, &expected, 1e-12);
                }

                #[test]
                fn data_before_stop_has_no_correction() {
                    // all the data is before the stop: there is no stop column, and the
                    // gradient is that of the data at fixed times; a wrong stop-time correction
                    // would be much larger than the solver tolerance
                    let w = [W[0], W[1]];
                    let grad = adjoint_grad!($fwd, $adj, true, |_| vec![T_EVAL[0], T_EVAL[1]], &w);
                    let sens = forward_sens!($sens, None);
                    let expected: Vec<f64> = sens
                        .iter()
                        .map(|s| s.iter().zip(&w).map(|(s, w)| s * w).sum())
                        .collect();
                    assert_close("data before the stop", &grad, &expected, 1e-5);
                }

                #[test]
                fn integral_and_data_adjoint_matches_fd() {
                    // the loss is the integral of the output and the data; with two times, all
                    // the data is before the stop
                    for n in [3, 2] {
                        let expected = fd(|p| {
                            let ys = dense_solve(p);
                            let data: f64 = (0..n).map(|c| W[c] * ys.get_index(0, c)).sum();
                            data + integral_loss(p)
                        });
                        let mut problem = problem(&P);
                        problem.integrate_out = true;
                        let mut solver = problem.$fwd::<Ls>().unwrap();
                        let (path, _, _, _) = solver.solve_with_checkpointing(2.0, None).unwrap();
                        // the second loss has no output, so it is only the data
                        let adjoint = problem.$adj::<Ls, _>(path, Some(solver), Some(2)).unwrap();
                        let dgdu = dgdu(&W[..n]);
                        let (state, _) = adjoint
                            .solve_adjoint_backwards_pass(&T_EVAL[..n], &[&dgdu, &dgdu])
                            .unwrap();
                        let grad = state.as_ref().sg.clone_as_vec();
                        let (grad, grad_data) = grad.split_at(P.len());
                        assert_close("integral and data", grad, &expected, 1e-5);
                        let expected = fd(|p| {
                            let ys = dense_solve(p);
                            (0..n).map(|c| W[c] * ys.get_index(0, c)).sum()
                        });
                        assert_close("only data", grad_data, &expected, 1e-5);
                    }
                }

                #[test]
                fn dense_with_checkpointing_writes_stop_column() {
                    let problem = problem(&P);
                    let mut solver = problem.$fwd::<Ls>().unwrap();
                    let (ys, _) = solver.solve_dense(&T_EVAL).unwrap();
                    let mut solver = problem.$fwd::<Ls>().unwrap();
                    let (_, ys_cp, _) = solver
                        .solve_dense_with_checkpointing(&T_EVAL, None)
                        .unwrap();
                    assert_eq!(ys_cp.ncols(), T_EVAL.len());
                    assert_eq!(ys_cp.ncols(), ys.ncols());
                    for col in 0..ys.ncols() {
                        for row in 0..ys.nrows() {
                            assert_eq!(ys_cp.get_index(row, col), ys.get_index(row, col));
                        }
                    }
                }

                #[test]
                fn forward_time_at_stop_is_stop_column() {
                    // a time at the stop time is the stop column of the forward solve
                    let tau = adjoint_tau!($fwd);
                    let problem = problem(&P);
                    let mut solver = problem.$sens::<Ls>().unwrap();
                    let t_eval = [T_EVAL[0], T_EVAL[1], tau, T_EVAL[2]];
                    let (ys, sens, _) = solver.solve_dense_sensitivities(&t_eval).unwrap();
                    assert_eq!(ys.ncols(), 3);
                    let at_tau: Vec<f64> = sens.iter().map(|s| s.get_index(0, 2)).collect();
                    let expected = at_stop(&forward_sens!($sens, None));
                    assert_close("forward time at the stop", &at_tau, &expected, 1e-6);
                }

                #[test]
                fn forward_and_adjoint_agree() {
                    let sens = forward_sens!($sens, None);
                    let forward: Vec<f64> = sens
                        .iter()
                        .map(|s| s.iter().zip(&W).map(|(s, w)| s * w).sum())
                        .collect();
                    let grad = adjoint_grad!($fwd, $adj, true);
                    assert_close("forward against adjoint", &grad, &forward, 1e-6);
                }
            }
        };
    }

    terminal_root_tests!(bdf, bdf, bdf_sens, bdf_solver_adjoint);
    terminal_root_tests!(esdirk34, esdirk34, esdirk34_sens, esdirk34_solver_adjoint);
}
