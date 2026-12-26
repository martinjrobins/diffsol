use crate::{
    error::{DiffsolError, OdeSolverError},
    ode_solver_error, AdjointEquations, AugmentedOdeEquations, AugmentedOdeSolverMethod,
    CheckpointingPath, Context, DefaultDenseMatrix, DefaultSolver, DenseMatrix, LinearSolver,
    Matrix, MatrixCommon, NonLinearOpAdjoint, NonLinearOpSensAdjoint, OdeEquations,
    OdeEquationsImplicitAdjoint, OdeSolverMethod, OdeSolverState, OdeSolverStopReason, Op, Scalar,
    SegmentEnd, StateRef, Vector, VectorIndex, VectorView, VectorViewMut,
};

use diffsol_la::{LinearSolver as LaLinearSolver, MatrixLinearOp};
use num_traits::{One, Zero};
use std::ops::{AddAssign, SubAssign};

pub trait AdjointOdeSolverMethod<'a, Eqn, Solver>:
    AugmentedOdeSolverMethod<'a, Eqn, AdjointEquations<'a, Eqn, Solver>>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    Solver: OdeSolverMethod<'a, Eqn>,
{
    /// Apply the problem reset correction to the adjoint state at a checkpoint
    /// path boundary (see [crate::StateRefMut::apply_reset_with_adjoint]), then make `ds` and
    /// `dsg` consistent with the solver's adjoint equations at the new `s`.
    fn apply_reset_with_adjoint(
        &mut self,
        root_idx: usize,
        fwd_state_minus: StateRef<'_, Eqn::V>,
        fwd_state_plus: StateRef<'_, Eqn::V>,
    ) -> Result<(), DiffsolError> {
        let integrate_out = self.problem().integrate_out;
        let (mut state, adj_eqn) = self
            .state_and_augmented_eqn_mut()
            .ok_or_else(|| ode_solver_error!(Other, "No augmented equations"))?;
        state.apply_reset_with_adjoint(
            adj_eqn.eqn(),
            root_idx,
            fwd_state_minus,
            fwd_state_plus,
            integrate_out,
        )?;
        // the reset changes s; with no mass matrix (a mass matrix is not supported for the
        // reset) the consistent ds is the adjoint rhs at the new s
        state.set_consistent_augmented_without_mass(adj_eqn);
        Ok(())
    }

    /// Set the absolute tolerance of the adjoint state, for its error control and nonlinear
    /// solves, batched like the adjoint state (or narrower, broadcasting over the channels).
    fn set_adjoint_atol(&mut self, atol: Eqn::V) {
        self.augmented_eqn_mut().unwrap().set_atol(atol);
    }

    /// Backwards pass for adjoint sensitivity analysis
    ///
    /// The overall goal is to compute the gradient of an output function `G` with respect to the model parameters `p`
    ///
    /// If `dgdu_eval` is empty, then `G` is the integral of the model output function `u` over time
    ///
    /// $$
    /// G = \int_{t_0}^{t_{\text{final}}} u(y(t)) dt
    /// $$
    ///
    /// where `y(t)` is the solution of the model at time `t`. This form requires a problem that
    /// integrates its output ([crate::OdeSolverProblem::integrate_out]). If the problem does not
    /// integrate its output, an empty `dgdu_eval` gives an error.
    ///
    /// If `dgdu_eval` is non empty, then the output function `G` made from the sum of a sequence of `n` functions `g_i`
    /// operating on the model output function u at timepoints `t_i`
    ///
    /// $$
    /// G = \int_{t_0}^{t_{\text{final}}} \sum_{i=0}^{n-1} g_i(u(y(t_i)))) \delta(t - t_i) dt
    /// $$
    ///
    /// For example, if `G` is the standard sum of squared errors, then `g_i = (u(y(t_i)) - d_i)^2`,
    /// where `d_i` is the measured value of the output at time `t_i`
    ///
    /// The user passes in the gradient of `g_i` with respect to `u_i` for each timepoint `i` in `dgdu_eval`.
    /// For example, if `g_i = (u(y(t_i)) - d_i)^2`, then `dgdu_i = 2(u(y(t_i)) - d_i)`, where `u(y(t_i))`
    /// can be obtained from the forward pass.
    ///
    /// The input `dgdu_eval` is a vector so users can supply multiple sets of `g_i` functions, and each
    /// element of the vector is a dense matrix of size `n_o x n`, where `n_o`` is the number of outputs in the model
    /// and `n` is the number of timepoints. The i-th column of `dgdu_eval` is the gradient of `g_i` with respect to `u_i`.
    /// The input `t_eval` is a vector of length `n`, where the i-th element is the timepoint `t_i`.
    ///
    /// The adjoint state has the units of the cost over those of the state, so unless the problem
    /// sets [crate::OdeSolverProblem::adjoint_atol], its absolute tolerance for this pass is the
    /// state's `atol` multiplied by the largest magnitude of each channel's `dgdu_eval`. Its error
    /// control is then independent of the scale of the cost.
    ///
    /// If the last checkpointing segment ends where the forward solve stopped at a root (with no
    /// reset, [crate::SegmentEnd::Stop]), the stop time `τ` changes with the parameters. This pass
    /// then adds that change to the gradient before the backward solve (see
    /// [crate::StateRefMut::state_mut_adjoint_terminal_root]): for the integral of the output if
    /// `dgdu_eval` is empty, or else for the data of the stop column. This correction does not
    /// support a mass matrix.
    ///
    /// The stop column is the column that the forward dense solve writes with the state at `τ`
    /// ([crate::OdeSolverMethod::solve_dense_with_checkpointing]): the first time of `t_eval` at
    /// or after `τ`. You do not need data at `τ`. The stop column holds your data at the first
    /// measured time after the stop, and the forward solution holds `u(τ)` there, because the
    /// output does not change after the stop. Match the data to the columns by index, not by
    /// time. The pass applies the data of the stop column at `τ`, and does not use the times
    /// after it. Give `t_eval` as far as the stop column (or the times of
    /// [crate::Solution::ts], which end at `τ`), and calculate `dgdu_eval` from the forward
    /// solution. If no time is at or after `τ`, the last time is the stop column if it is `τ`
    /// within the rounding tolerance of the last segment ([crate::Checkpointing::roundoff]);
    /// otherwise all the data is before the stop and does not change with `τ`.
    ///
    /// For data after the stop, you can choose the loss. For example, with the sum of squares
    /// `g_k = (u_k - d_k)²` and the stop column `c`:
    /// - Hold the output: compare each data point at or after `t_c` with `u(τ)`, and add their
    ///   gradients in the stop column, `dgdu_c = Σ_{k ≥ c} 2 (u(τ) - d_k)`. The loss uses all the
    ///   data, and it is continuous when `τ` passes a data time. This is the usual choice in an
    ///   optimisation.
    /// - Use only the first data point after the stop: `dgdu_c = 2 (u(τ) - d_c)`.
    /// - Do not use the data after the stop: `dgdu_c = 0`. Then the loss has fewer terms when the
    ///   solve stops earlier, and an optimisation can make the loss smaller only by an earlier
    ///   stop. If you use this choice, normalise the loss by the number of terms, or add a
    ///   penalty.
    ///
    #[allow(clippy::type_complexity)]
    fn solve_adjoint_backwards_pass(
        mut self,
        t_eval: &[Eqn::T],
        dgdu_eval: &[&<Eqn::V as DefaultDenseMatrix>::M],
    ) -> Result<(Self::State, CheckpointingPath<Eqn, Solver::State>), DiffsolError>
    where
        Eqn::V: DefaultDenseMatrix,
        Eqn::M: DefaultSolver,
    {
        let have_neqn = validate_adjoint_backwards_inputs(&self, t_eval, dgdu_eval)?;
        let checkpointing_len = self.augmented_eqn().unwrap().checkpointing_len();
        // the adjoint reset does not support a mass matrix (see
        // [crate::StateRefMut::apply_reset_with_adjoint]): fail before the backward solve, not at the
        // first reset
        if checkpointing_len > 1 && self.problem().eqn.mass().is_some() {
            return Err(ode_solver_error!(MassMatrixNotSupported));
        }

        let mut integrate_delta_g = if have_neqn > 0 && !dgdu_eval.is_empty() {
            let aug_ctx = self.augmented_eqn().unwrap().aug_context().clone();
            let problem = self.problem();
            if problem.adjoint_atol.is_none() {
                let scale = cost_gradient_scale(&aug_ctx, dgdu_eval);
                self.set_adjoint_atol(scale_atol(&problem.atol, &scale));
            }
            let integrate_delta_g =
                IntegrateDeltaG::<_, <Eqn::M as DefaultSolver>::LS>::new(&self, aug_ctx)?;
            Some(integrate_delta_g)
        } else {
            None
        };
        let problem_t0 = self.problem().t0;
        let solve_t1 = self.state().t;
        let (first_checkpoint_t, _) = self.augmented_eqn().unwrap().checkpointing_bounds(0);
        let (_, last_checkpoint_t) = self
            .augmented_eqn()
            .unwrap()
            .checkpointing_bounds(checkpointing_len - 1);
        let path_starts_at_problem_t0 = problem_t0 == first_checkpoint_t;
        if solve_t1 != last_checkpoint_t {
            return Err(ode_solver_error!(
                Other,
                "Adjoint solver current time does not match the last checkpointing segment end time"
            ));
        }

        // if the last segment ends at a stop: its root, and the rounding tolerance within which a
        // time is at the stop time (see [crate::Checkpointing::roundoff])
        let stop = match self
            .augmented_eqn()
            .unwrap()
            .checkpointing_end(checkpointing_len - 1)
        {
            SegmentEnd::Stop(root_idx) => {
                let tol = self
                    .augmented_eqn()
                    .unwrap()
                    .checkpointing_roundoff(checkpointing_len - 1, last_checkpoint_t);
                Some((root_idx, tol))
            }
            _ => None,
        };
        let stop_col = stop.and_then(|(_, tol)| stop_column(t_eval, last_checkpoint_t, tol));
        if let Some((root_idx, _)) = stop {
            apply_stop_time_correction(&mut self, root_idx, stop_col, dgdu_eval)?;
        }
        // the data of the stop column is at the stop time, and the times after it are not used
        let t_eval_to_stop: Vec<Eqn::T>;
        let t_eval = match stop_col {
            Some(col) => {
                t_eval_to_stop = t_eval[..col]
                    .iter()
                    .copied()
                    .chain(std::iter::once(last_checkpoint_t))
                    .collect();
                t_eval_to_stop.as_slice()
            }
            None => t_eval,
        };

        for segment_index in (0..checkpointing_len).rev() {
            let (segment_first_t, segment_end_t) = self
                .augmented_eqn()
                .unwrap()
                .checkpointing_bounds(segment_index);

            solve_adjoint_backwards_segment(
                &mut self,
                segment_first_t,
                segment_end_t,
                segment_index > 0,
                t_eval,
                |solver, i| match integrate_delta_g.as_mut() {
                    Some(integrate_delta_g) => {
                        let dgdu_i = dgdu_eval.iter().map(|dgdu| dgdu.column(i));
                        integrate_delta_g.integrate_delta_g(solver, dgdu_i)?;
                        // the jump changes s, so calculate ds and dsg again: the first step
                        // after the jump uses them (BDF, and Runge-Kutta methods with an
                        // explicit first stage). The consistent ds_v of a DAE costs a Jacobian
                        // and a factorisation at each data point, which can double the cost of
                        // the backward pass, and it is only the start of the next step: ds_v is
                        // set to 0
                        let problem = solver.problem();
                        let (mut state, adjoint_eqn) =
                            solver.state_and_augmented_eqn_mut().unwrap();
                        state.set_consistent_augmented_with::<<Eqn::M as DefaultSolver>::LS, _, _>(
                            problem,
                            adjoint_eqn,
                            false,
                        )
                    }
                    None => Ok(()),
                },
            )?;

            if segment_index > 0 {
                let checkpointing = self
                    .augmented_eqn_mut()
                    .unwrap()
                    .pop_last_checkpointing()
                    .unwrap();
                let fwd_state_plus = checkpointing.first_checkpoint();
                let fwd_state_minus = self
                    .augmented_eqn()
                    .unwrap()
                    .checkpointing_last_state(segment_index - 1);
                let root_idx = self
                    .augmented_eqn()
                    .unwrap()
                    .checkpointing_root_idx(segment_index - 1)
                    .ok_or_else(|| {
                        ode_solver_error!(
                            Other,
                            "Missing reset root metadata between checkpointing segments"
                        )
                    })?;
                self.apply_reset_with_adjoint(
                    root_idx,
                    fwd_state_minus.as_ref(),
                    fwd_state_plus.as_ref(),
                )?;
            }
        }

        let (mut state, aug_eqn) = self.into_state_and_eqn();
        let aug_eqn = aug_eqn.unwrap();
        if path_starts_at_problem_t0 {
            let state_mut = state.as_mut();
            aug_eqn.correct_sg_for_init(problem_t0, state_mut.s, state_mut.sg);
        }

        Ok((state, aug_eqn.into_checkpointing()))
    }
}

/// If the last segment of the adjoint solver's path ends where the forward solve stopped at a
/// root ([crate::SegmentEnd::Stop]), add the change of the stop time to the adjoint state (see
/// [crate::StateRefMut::state_mut_adjoint_terminal_root]), then make `ds` and `dsg` consistent.
/// With an empty `dgdu_eval` the loss is the integral of the output. Otherwise the loss changes
/// with the stop time only if there is a stop column (see [stop_column]).
fn apply_stop_time_correction<'a, Eqn, Solver, S>(
    solver: &mut S,
    root_idx: usize,
    stop_col: Option<usize>,
    dgdu_eval: &[&<Eqn::V as DefaultDenseMatrix>::M],
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    Eqn::V: DefaultDenseMatrix,
    Solver: OdeSolverMethod<'a, Eqn>,
    S: AdjointOdeSolverMethod<'a, Eqn, Solver>,
{
    let aug_eqn = solver.augmented_eqn().unwrap();
    let fwd_state = aug_eqn.checkpointing_last_state(aug_eqn.checkpointing_len() - 1);
    let fwd_state = fwd_state.as_ref();
    // the data term of the stop column, or the integral of the output if there is no data
    let dgdu_at_root = if dgdu_eval.is_empty() {
        None
    } else if let Some(col) = stop_col {
        Some(dgdu_eval.iter().map(move |dgdu| dgdu.column(col)))
    } else {
        // all the data is before the stop time: the loss does not change with it
        return Ok(());
    };
    let integrate_out = solver.problem().integrate_out;
    let (mut state, adj_eqn) = solver
        .state_and_augmented_eqn_mut()
        .ok_or_else(|| ode_solver_error!(Other, "No augmented equations"))?;
    state.state_mut_adjoint_terminal_root(
        adj_eqn.eqn(),
        root_idx,
        fwd_state,
        integrate_out,
        dgdu_at_root,
    )?;
    // the correction changes s; a mass matrix is not supported for it, so the consistent ds is
    // the adjoint rhs at the new s
    state.set_consistent_augmented_without_mass(adj_eqn);
    Ok(())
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

/// The largest magnitude of each lane's cost gradients in `dgdus` (one matrix per channel), as a
/// batched scalar on the adjoint context `aug_ctx`, or 1 where that is zero or not finite.
pub(crate) fn cost_gradient_scale<V>(aug_ctx: &V::C, dgdus: &[&<V as DefaultDenseMatrix>::M]) -> V
where
    V: Vector + DefaultDenseMatrix,
{
    let nchannels = dgdus.len();
    let mut scale = V::zeros(1, aug_ctx.clone());
    for (i, dgdu) in dgdus.iter().enumerate() {
        let ctx = dgdu.context().clone();
        let mut channel_max = V::zeros(1, ctx.clone());
        let mut column_max = V::zeros(1, ctx);
        for j in 0..dgdu.ncols() {
            let column = dgdu.column(j).into_owned();
            V::reduce_elem(
                &mut column_max,
                [&column],
                V::T::zero(),
                |[x], _lane, k| num_traits::abs(x[k]),
                |a, b| a.max(b),
            );
            channel_max.for_each_elem([&column_max], |m, [c], _lane, _i| *m = m.max(c[0]));
        }
        for b in 0..channel_max.context().nbatch() {
            scale
                .get_batch_mut(b * nchannels + i)
                .copy_from_view(&channel_max.get_batch(b));
        }
    }
    // a zero gradient gives no scale, and a NaN or infinite one must not loosen the tolerance
    // before the solve fails on it
    scale.for_each_elem([], |s, [], _lane, _i| {
        if !(*s > V::T::zero() && *s < V::T::INFINITY) {
            *s = V::T::one();
        }
    });
    scale
}

/// The tolerance `atol`, broadcast over the lanes of the batched scalar `scale` and multiplied in
/// each by its value.
pub(crate) fn scale_atol<V: Vector>(atol: &V, scale: &V) -> V {
    let aug_ctx = scale.context();
    let nlanes = aug_ctx.nbatch();
    let lanes_per_atol_batch = nlanes / atol.context().nbatch();
    let mut scaled = V::zeros(atol.len(), aug_ctx.clone());
    for lane in 0..nlanes {
        scaled
            .get_batch_mut(lane)
            .copy_from_view(&atol.get_batch(lane / lanes_per_atol_batch));
    }
    scaled.for_each_elem([scale], |x, [s], _lane, _i| *x *= s[0]);
    scaled
}

pub(crate) fn validate_adjoint_backwards_inputs<'a, Eqn, Solver, AdjointSolver>(
    solver: &AdjointSolver,
    t_eval: &[Eqn::T],
    dgdu_eval: &[&<Eqn::V as DefaultDenseMatrix>::M],
) -> Result<usize, DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    Eqn::V: DefaultDenseMatrix,
    Solver: OdeSolverMethod<'a, Eqn>,
    AdjointSolver: AdjointOdeSolverMethod<'a, Eqn, Solver>,
{
    if solver.augmented_eqn().is_none() {
        return Err(ode_solver_error!(Other, "No augmented equations"));
    }

    if t_eval.windows(2).any(|w| w[0] >= w[1]) {
        return Err(ode_solver_error!(
            Other,
            "t_eval should be in increasing order"
        ));
    }

    let have_neqn = solver.augmented_eqn().unwrap().max_index();
    if dgdu_eval.is_empty() {
        // the integral cost is the only source term of the adjoint, without it the gradient is zero
        if !solver.problem().integrate_out {
            return Err(ode_solver_error!(
                Other,
                "An empty dgdu_eval requests the gradient of the integrated output, but the problem does not integrate its output (set integrate_out to true, or give dgdu_eval)"
            ));
        }
        // with no output function the output is the identity on the state
        let expected_neqn = solver.problem().eqn.nout();
        if have_neqn != expected_neqn {
            return Err(ode_solver_error!(
                Other,
                format!("Number of augmented equations does not match number of model outputs: {} != {}", have_neqn, expected_neqn)
            ));
        }
    } else {
        let expected_neqn = dgdu_eval.len();
        if have_neqn != expected_neqn {
            return Err(ode_solver_error!(
                Other,
                format!("Number of outputs in augmented equations does not match number of outputs in dgdu_eval: {} != {}", have_neqn, expected_neqn)
            ));
        }
    }

    let nout = solver.problem().eqn.nout();
    if dgdu_eval.iter().any(|dgdu| dgdu.nrows() != nout) {
        return Err(ode_solver_error!(
            Other,
            "Number of outputs does not match number of rows in gradient"
        ));
    }
    if dgdu_eval.iter().any(|dgdu| dgdu.ncols() != t_eval.len()) {
        return Err(ode_solver_error!(
            Other,
            "Number of solution timepoints does not match number of columns in gradient"
        ));
    }

    Ok(have_neqn)
}

/// Solve the adjoint backwards from `solve_t1` to `solve_t0`, and stop at each time of `t_eval`
/// in that interval (except `solve_t0` if `exclude_t0`) to call `jump(solver, i)` with the index
/// `i` of the time.
///
/// A segment that starts at a reset uses `exclude_t0`: the dense forward solve writes the output
/// at a reset time before it applies the reset, so the data at that time is applied in the
/// earlier segment, after the adjoint reset.
pub(crate) fn solve_adjoint_backwards_segment<'a, Eqn, Solver, AdjointSolver>(
    solver: &mut AdjointSolver,
    solve_t0: Eqn::T,
    solve_t1: Eqn::T,
    exclude_t0: bool,
    t_eval: &[Eqn::T],
    mut jump: impl FnMut(&mut AdjointSolver, usize) -> Result<(), DiffsolError>,
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    Solver: OdeSolverMethod<'a, Eqn>,
    AdjointSolver: AdjointOdeSolverMethod<'a, Eqn, Solver>,
{
    for (i, t) in t_eval
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, t)| **t <= solve_t1 && **t >= solve_t0)
        .filter(|(_, t)| !(exclude_t0 && **t == solve_t0))
    {
        match solver.set_stop_time(*t) {
            Ok(_) => while solver.step()? != OdeSolverStopReason::TstopReached {},
            Err(DiffsolError::OdeSolverError(OdeSolverError::StopTimeAtCurrentTime)) => {}
            e => e?,
        }
        jump(solver, i)?;
    }

    match solver.set_stop_time(solve_t0) {
        Ok(_) => while solver.step()? != OdeSolverStopReason::TstopReached {},
        Err(DiffsolError::OdeSolverError(OdeSolverError::StopTimeAtCurrentTime)) => {}
        e => e?,
    }

    Ok(())
}

struct BlockInfoSol<M: Matrix, LS: LinearSolver<M>> {
    pub block: M,
    pub src_indices: <M::V as Vector>::Index,
    pub solver: LS,
}

struct BlockInfo<M: Matrix> {
    pub block: M,
    pub src_indices: <M::V as Vector>::Index,
}

struct PartitionInfo<I> {
    pub algebraic_indices: I,
    pub differential_indices: I,
}

/// Holds mutable borrows of the scratch buffers in [`IntegrateDeltaG`],
/// for passing them into the discrete delta helper functions.
struct DeltaGBuf<'a, M: Matrix> {
    tmp_nstates: &'a M::V,
    tmp_nstates2: &'a mut M::V,
    tmp_differential: &'a mut M::V,
    tmp_algebraic: &'a mut M::V,
    tmp_differential2: &'a mut M::V,
    tmp_nparams: &'a mut M::V,
    tmp_nout: &'a mut M::V,
}

/// Discrete delta: output operator `g(y)`, mass matrix `M = diag(M_dd, 0)`,
/// and algebraic indices.
///
/// Let `G_y = ∂g/∂y`, `G_p = ∂g/∂p`, and let `A = -F_y^T` be the adjoint
/// Jacobian, partitioned by differential (`d`) and algebraic (`a`) indices:
///
/// ```text
///     A = [A_dd  A_da]
///         [A_ad  A_aa]
/// ```
///
/// Given the discrete cost gradient `dgdu` at this evaluation time:
///
/// ```text
/// v   = G_y^T · dgdu
/// v_d, v_a = partition of v
///
/// λ_d^+ = λ_d^- + M_dd^{-1} · (v_d - A_da · A_aa^{-1} · v_a)
/// sg^+  = sg^-  + G_p^T · dgdu + F_{p,a}^T · A_aa^{-1} · v_a
/// ```
#[allow(clippy::too_many_arguments)]
fn apply_delta_g_out_mass_alg<M: Matrix, OutOp, RhsOp>(
    buf: &mut DeltaGBuf<'_, M>,
    s_i: &mut M::V,
    sg_i: &mut M::V,
    out: &OutOp,
    fwd_rhs: &RhsOp,
    p: &PartitionInfo<<M::V as Vector>::Index>,
    rhs_jac_ad: &M,
    sol_mdd: &impl LinearSolver<M>,
    sol_jaa: &impl LinearSolver<M>,
    t: M::T,
) -> Result<(), DiffsolError>
where
    OutOp: NonLinearOpAdjoint<V = M::V, T = M::T, M = M>
        + NonLinearOpSensAdjoint<V = M::V, T = M::T, M = M>,
    RhsOp: NonLinearOpSensAdjoint<V = M::V, T = M::T, M = M>,
{
    // g_p contribution: sg -= -g_p^T * dgdu  =>  sg += g_p^T * dgdu
    out.sens_transpose_mul_inplace(buf.tmp_nstates, t, buf.tmp_nout, buf.tmp_nparams);
    sg_i.sub_assign(&*buf.tmp_nparams);

    // -g_y^T * dgdu
    out.jac_transpose_mul_inplace(buf.tmp_nstates, t, buf.tmp_nout, buf.tmp_nstates2);

    // gather v_d and v_a from -g_y^T * dgdu
    buf.tmp_differential
        .gather(buf.tmp_nstates2, &p.differential_indices);
    buf.tmp_algebraic
        .gather(buf.tmp_nstates2, &p.algebraic_indices);

    // accumulate (v_d - A_da * A_aa^{-1} * v_a) in tmp_differential
    sol_jaa.solve_in_place(buf.tmp_algebraic)?;
    rhs_jac_ad.gemv(
        M::T::one(),
        buf.tmp_algebraic,
        -M::T::one(),
        buf.tmp_differential,
    );

    // differential update: λ_d += M_dd^{-1} * (v_d - A_da * A_aa^{-1} * v_a)
    sol_mdd.solve_in_place(buf.tmp_differential)?;
    buf.tmp_differential2.gather(s_i, &p.differential_indices);
    buf.tmp_differential2.add_assign(&*buf.tmp_differential);
    buf.tmp_differential2.scatter(&p.differential_indices, s_i);

    // parameter contribution from the algebraic constraint:
    // sg += -F_{p,a}^T * A_aa^{-1} * (-g_{y,a}^T * dgdu)
    buf.tmp_nstates2.fill(M::T::zero());
    buf.tmp_algebraic
        .scatter(&p.algebraic_indices, buf.tmp_nstates2);
    fwd_rhs.sens_transpose_mul_inplace(buf.tmp_nstates, t, buf.tmp_nstates2, buf.tmp_nparams);
    sg_i.add_assign(&*buf.tmp_nparams);
    Ok(())
}

/// Discrete delta: output operator `g(y)` and mass matrix, no algebraic indices.
///
/// ```text
/// v = G_y^T · dgdu
///
/// λ^+ = λ^- + M^{-1} · v
/// sg^+ = sg^- + G_p^T · dgdu
/// ```
fn apply_delta_g_out_mass<M: Matrix, OutOp>(
    buf: &mut DeltaGBuf<'_, M>,
    s_i: &mut M::V,
    sg_i: &mut M::V,
    out: &OutOp,
    sol_mdd: &impl LinearSolver<M>,
    t: M::T,
) -> Result<(), DiffsolError>
where
    OutOp: NonLinearOpAdjoint<V = M::V, T = M::T, M = M>
        + NonLinearOpSensAdjoint<V = M::V, T = M::T, M = M>,
{
    out.sens_transpose_mul_inplace(buf.tmp_nstates, t, buf.tmp_nout, buf.tmp_nparams);
    sg_i.sub_assign(&*buf.tmp_nparams);

    out.jac_transpose_mul_inplace(buf.tmp_nstates, t, buf.tmp_nout, buf.tmp_nstates2);
    sol_mdd.solve_in_place(buf.tmp_nstates2)?;
    s_i.sub_assign(&*buf.tmp_nstates2);
    Ok(())
}

/// Discrete delta: output operator `g(y)`, no mass matrix.
///
/// ```text
/// v = G_y^T · dgdu
///
/// λ^+ = λ^- + v
/// sg^+ = sg^- + G_p^T · dgdu
/// ```
fn apply_delta_g_out<M: Matrix, OutOp>(
    buf: &mut DeltaGBuf<'_, M>,
    s_i: &mut M::V,
    sg_i: &mut M::V,
    out: &OutOp,
    t: M::T,
) where
    OutOp: NonLinearOpAdjoint<V = M::V, T = M::T, M = M>
        + NonLinearOpSensAdjoint<V = M::V, T = M::T, M = M>,
{
    out.sens_transpose_mul_inplace(buf.tmp_nstates, t, buf.tmp_nout, buf.tmp_nparams);
    sg_i.sub_assign(&*buf.tmp_nparams);

    out.jac_transpose_mul_inplace(buf.tmp_nstates, t, buf.tmp_nout, buf.tmp_nstates2);
    s_i.sub_assign(&*buf.tmp_nstates2);
}

/// Discrete delta: no output operator, mass matrix and algebraic indices.
///
/// Without an output function, `dgdu` is applied directly to the adjoint state.
/// Let `A = -F_y^T` be the adjoint Jacobian, partitioned `A_dd, A_da, A_ad, A_aa`.
///
/// ```text
/// λ_d^+ = λ_d^- + M_dd^{-1} · (dgdu_d - A_da · A_aa^{-1} · dgdu_a)
/// sg^+  = sg^-  + F_{p,a}^T · A_aa^{-1} · dgdu_a
/// ```
#[allow(clippy::too_many_arguments)]
fn apply_delta_g_no_out_mass_alg<M: Matrix, RhsOp>(
    buf: &mut DeltaGBuf<'_, M>,
    s_i: &mut M::V,
    sg_i: &mut M::V,
    p: &PartitionInfo<<M::V as Vector>::Index>,
    rhs_jac_ad: &M,
    fwd_rhs: &RhsOp,
    sol_mdd: &impl LinearSolver<M>,
    sol_jaa: &impl LinearSolver<M>,
    t: M::T,
) -> Result<(), DiffsolError>
where
    RhsOp: NonLinearOpSensAdjoint<V = M::V, T = M::T, M = M>,
{
    buf.tmp_differential
        .gather(buf.tmp_nout, &p.differential_indices);
    buf.tmp_algebraic.gather(buf.tmp_nout, &p.algebraic_indices);

    // accumulate (dgdu_d - A_da * A_aa^{-1} * dgdu_a) in tmp_differential
    sol_jaa.solve_in_place(buf.tmp_algebraic)?;
    rhs_jac_ad.gemv(
        -M::T::one(),
        buf.tmp_algebraic,
        M::T::one(),
        buf.tmp_differential,
    );

    // differential update: λ_d += M_dd^{-1} * (dgdu_d - A_da * A_aa^{-1} * dgdu_a)
    sol_mdd.solve_in_place(buf.tmp_differential)?;
    buf.tmp_differential2.gather(s_i, &p.differential_indices);
    buf.tmp_differential2.add_assign(&*buf.tmp_differential);
    buf.tmp_differential2.scatter(&p.differential_indices, s_i);

    // parameter contribution from the algebraic constraint:
    // sg += F_{p,a}^T * A_aa^{-1} * dgdu_a = sg - (-F_{p,a}^T * A_aa^{-1} * dgdu_a)
    buf.tmp_nstates2.fill(M::T::zero());
    buf.tmp_algebraic
        .scatter(&p.algebraic_indices, buf.tmp_nstates2);
    fwd_rhs.sens_transpose_mul_inplace(buf.tmp_nstates, t, buf.tmp_nstates2, buf.tmp_nparams);
    sg_i.sub_assign(&*buf.tmp_nparams);
    Ok(())
}

/// Discrete delta: no output operator, mass matrix, no algebraic indices.
///
/// ```text
/// λ^+ = λ^- + M^{-1} · dgdu
/// ```
fn apply_delta_g_no_out_mass<M: Matrix>(
    buf: &mut DeltaGBuf<'_, M>,
    s_i: &mut M::V,
    sol_mdd: &impl LinearSolver<M>,
) -> Result<(), DiffsolError> {
    sol_mdd.solve_in_place(buf.tmp_nout)?;
    s_i.add_assign(&*buf.tmp_nout);
    Ok(())
}

/// Discrete delta: no output operator, no mass matrix.
///
/// ```text
/// λ^+ = λ^- + dgdu
/// ```
fn apply_delta_g_no_out<M: Matrix>(buf: &DeltaGBuf<'_, M>, s_i: &mut M::V) {
    s_i.add_assign(&*buf.tmp_nout);
}

/// Copy each vector of `channels` (one lane per problem batch `b`) into the lanes
/// `b * nchannels + i` of `dst`, where `i` is the index of the vector.
pub(crate) fn scatter_channels<'b, V: Vector + 'b>(
    channels: impl Iterator<Item = V::View<'b>>,
    nchannels: usize,
    dst: &mut V,
) {
    let nbatch = dst.context().nbatch() / nchannels;
    for (i, channel) in channels.enumerate() {
        let channel = channel.into_owned();
        for b in 0..nbatch {
            dst.get_batch_mut(b * nchannels + i)
                .copy_from_view(&channel.get_batch(b));
        }
    }
}

pub(crate) struct IntegrateDeltaG<M: Matrix, LS: LinearSolver<M>> {
    rhs_jac_aa: Option<BlockInfoSol<M, LS>>,
    rhs_jac_ad: Option<BlockInfo<M>>,
    mass_dd: Option<BlockInfoSol<M, LS>>,
    partition: Option<PartitionInfo<<M::V as Vector>::Index>>,
    tmp_algebraic: M::V,
    tmp_differential: M::V,
    tmp_differential2: M::V,
    tmp_nparams: M::V,
    tmp_nstates: M::V,
    tmp_nstates2: M::V,
    tmp_nout: M::V,
}

impl<M, LS> IntegrateDeltaG<M, LS>
where
    M: Matrix,
    LS: LinearSolver<M>,
{
    /// `aug_ctx` is the augmented context: one batch lane per adjoint channel, used for every
    /// scratch buffer that holds per-channel data (all of them except the interpolated forward
    /// state). The block solvers stay at the problem's batch count and their factorisations are
    /// broadcast over the channels.
    pub(crate) fn new<'a, Eqn, Solver>(solver: &Solver, aug_ctx: M::C) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<M = M, V = M::V, T = M::T, C = M::C> + 'a,
        Solver: OdeSolverMethod<'a, Eqn>,
    {
        let eqn = &solver.problem().eqn;
        let ctx = solver.problem().eqn.context();
        let (partition, mass_dd, rhs_jac_aa, rhs_jac_ad) = if let Some(_mass) = eqn.mass() {
            let mass_matrix = solver.mass().unwrap();
            let (algebraic_indices, differential_indices) =
                mass_matrix.partition_indices_by_zero_diagonal();

            // setup mass solver
            let [(dd, dd_idx), _, _, _] = mass_matrix.split(&algebraic_indices);
            let mut mass_dd = BlockInfoSol {
                block: dd,
                src_indices: dd_idx,
                solver: LS::default(),
            };
            mass_dd.solver.set_sparsity(&MatrixLinearOp(&mass_dd.block));

            // setup jacobian solver if there are algebraic indices
            let (rhs_jac_aa, rhs_jac_ad) = if algebraic_indices.len() > 0 {
                let jacobian = solver
                    .jacobian()
                    .ok_or(DiffsolError::from(OdeSolverError::JacobianNotAvailable))?;
                let [_, (ad, ad_idx), _, (aa, aa_idx)] = jacobian.split(&algebraic_indices);
                let mut rhs_jac_aa = BlockInfoSol {
                    block: aa,
                    src_indices: aa_idx,
                    solver: LS::default(),
                };
                rhs_jac_aa
                    .solver
                    .set_sparsity(&MatrixLinearOp(&rhs_jac_aa.block));
                let rhs_jac_ad = BlockInfo {
                    block: ad,
                    src_indices: ad_idx,
                };
                (Some(rhs_jac_aa), Some(rhs_jac_ad))
            } else {
                (None, None)
            };
            let partition = PartitionInfo {
                algebraic_indices,
                differential_indices,
            };
            (Some(partition), Some(mass_dd), rhs_jac_aa, rhs_jac_ad)
        } else {
            (None, None, None, None)
        };
        let nparams = eqn.rhs().nparams();
        let nstates = eqn.rhs().nstates();
        let nout = eqn.out().map(|o| o.nout()).unwrap_or(nstates);
        let tmp_nstates = M::V::zeros(nstates, ctx.clone());
        let tmp_nstates2 = M::V::zeros(nstates, aug_ctx.clone());
        let tmp_nparams = M::V::zeros(nparams, aug_ctx.clone());
        let tmp_nout = M::V::zeros(nout, aug_ctx.clone());
        let nalgebraic = partition
            .as_ref()
            .map(|p| p.algebraic_indices.len())
            .unwrap_or(0);
        let ndifferential = nstates - nalgebraic;
        let tmp_algebraic = M::V::zeros(nalgebraic, aug_ctx.clone());
        let tmp_differential = M::V::zeros(ndifferential, aug_ctx.clone());
        let tmp_differential2 = M::V::zeros(ndifferential, aug_ctx);
        Ok(Self {
            rhs_jac_aa,
            rhs_jac_ad,
            mass_dd,
            tmp_nparams,
            tmp_algebraic,
            partition,
            tmp_nstates,
            tmp_nout,
            tmp_differential,
            tmp_differential2,
            tmp_nstates2,
        })
    }
    /// The forward state at the time of the last [Self::integrate_delta_g].
    pub(crate) fn forward_state(&self) -> &M::V {
        &self.tmp_nstates
    }

    /// Apply `M_dd^{-1}` (the differential block of the mass matrix, factorised by the last
    /// [Self::integrate_delta_g]) to `x` in place. Does nothing if there is no mass matrix.
    pub(crate) fn mass_solve_in_place(&self, x: &mut M::V) -> Result<(), DiffsolError> {
        match self.mass_dd.as_ref() {
            Some(mass_dd) => Ok(mass_dd.solver.solve_in_place(x)?),
            None => Ok(()),
        }
    }

    pub(crate) fn integrate_delta_g<'a, 'b, Eqn, S1, Solver>(
        &mut self,
        solver: &mut Solver,
        dgdus: impl Iterator<Item = <M::V as Vector>::View<'b>>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint<M = M, V = M::V, T = M::T> + 'a,
        Solver: AdjointOdeSolverMethod<'a, Eqn, S1>,
        S1: OdeSolverMethod<'a, Eqn>,
    {
        // interpolate forward state y
        let t = solver.state().t;
        solver
            .augmented_eqn()
            .unwrap()
            .interpolate_forward_state(t, &mut self.tmp_nstates)?;

        // if there are algebraic indices, setup the solver for (f*_y^a)^{-1} and M_dd*^-1
        if let Some(rhs_jac_aa) = self.rhs_jac_aa.as_mut() {
            let jacobian = solver.jacobian().unwrap();
            let rhs_jac_ad = self.rhs_jac_ad.as_mut().unwrap();
            rhs_jac_ad.block.gather(&jacobian, &rhs_jac_ad.src_indices);
            rhs_jac_aa.block.gather(&jacobian, &rhs_jac_aa.src_indices);
            LaLinearSolver::set_linearisation(
                &mut rhs_jac_aa.solver,
                &MatrixLinearOp(&rhs_jac_aa.block),
            )?;
        };

        // if there is a mass matrix, setup the solver for M_dd*^-1
        if let Some(mass_dd) = self.mass_dd.as_mut() {
            let mass = solver.mass().unwrap();
            mass_dd.block.gather(&mass, &mass_dd.src_indices);
            LaLinearSolver::set_linearisation(
                &mut mass_dd.solver,
                &MatrixLinearOp(&mass_dd.block),
            )?;
        }

        // tmp_nout = all
        // tmp_nstates = all
        // tmp_nstates = out
        // tmp_differential = algebraic or mass
        // tmp_algebraic = algebraic
        // tmp_differential2 = algebraic
        // tmp_nparams = out

        let out = solver.augmented_eqn().unwrap().eqn().out();
        let fwd_rhs = solver.augmented_eqn().unwrap().eqn().rhs();
        let nchannels = solver.augmented_eqn().unwrap().max_index();
        let state_mut = solver.state_mut();
        // gather the per-channel cost gradients into the channel lanes, then apply the jump to
        // every channel in one pass
        scatter_channels(dgdus, nchannels, &mut self.tmp_nout);
        {
            let s_i = &mut *state_mut.s;
            let sg_i = &mut *state_mut.sg;

            let mut buf = DeltaGBuf {
                tmp_nstates: &self.tmp_nstates,
                tmp_nstates2: &mut self.tmp_nstates2,
                tmp_differential: &mut self.tmp_differential,
                tmp_algebraic: &mut self.tmp_algebraic,
                tmp_differential2: &mut self.tmp_differential2,
                tmp_nparams: &mut self.tmp_nparams,
                tmp_nout: &mut self.tmp_nout,
            };
            let sol_mdd_opt = self.mass_dd.as_ref().map(|m| &m.solver);
            let sol_jaa_opt = self.rhs_jac_aa.as_ref().map(|m| &m.solver);

            if let (Some(out), Some(sol_mdd), Some(sol_jaa)) =
                (out.as_ref(), sol_mdd_opt, sol_jaa_opt)
            {
                let p = self.partition.as_ref().unwrap();
                let rhs_jac_ad = &self.rhs_jac_ad.as_ref().unwrap().block;
                apply_delta_g_out_mass_alg(
                    &mut buf, s_i, sg_i, out, &fwd_rhs, p, rhs_jac_ad, sol_mdd, sol_jaa, t,
                )?;
            } else if let (Some(out), Some(sol_mdd)) = (out.as_ref(), sol_mdd_opt) {
                apply_delta_g_out_mass(&mut buf, s_i, sg_i, out, sol_mdd, t)?;
            } else if let Some(out) = out.as_ref() {
                apply_delta_g_out(&mut buf, s_i, sg_i, out, t);
            } else if let (Some(sol_mdd), Some(sol_jaa)) = (sol_mdd_opt, sol_jaa_opt) {
                let p = self.partition.as_ref().unwrap();
                let rhs_jac_ad = &self.rhs_jac_ad.as_ref().unwrap().block;
                apply_delta_g_no_out_mass_alg(
                    &mut buf, s_i, sg_i, p, rhs_jac_ad, &fwd_rhs, sol_mdd, sol_jaa, t,
                )?;
            } else if let Some(sol_mdd) = sol_mdd_opt {
                apply_delta_g_no_out_mass(&mut buf, s_i, sol_mdd)?;
            } else {
                apply_delta_g_no_out(&buf, s_i);
            }
        }

        Ok(())
    }
}

/// Tests of the stop-time correction for a solve that stops at a root (with no reset): the
/// adjoint gradient and the forward sensitivities at the stop against finite differences.
#[cfg(test)]
mod terminal_root_tests {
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

    fn assert_close(what: &str, actual: &[f64], expected: &[f64], tol: f64) {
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
            assert_eq!(segment.end(), SegmentEnd::Stop(root_idx));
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
                    // the times after the stop column are not used. The weights are not the
                    // same, so the adjoint atol (scaled by the largest weight) is not the same:
                    // compare to the solver tolerance
                    let grad = adjoint_grad!($fwd, $adj, true);
                    let w = [W[0], W[1], W[2], 5.0];
                    let expected = adjoint_grad!(
                        $fwd,
                        $adj,
                        true,
                        |_| vec![T_EVAL[0], T_EVAL[1], T_EVAL[2], 3.0],
                        &w
                    );
                    assert_close("data after the stop column", &grad, &expected, 1e-7);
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
