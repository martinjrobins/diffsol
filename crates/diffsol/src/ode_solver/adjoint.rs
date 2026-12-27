use crate::{
    error::{DiffsolError, OdeSolverError},
    ode_solver_error, scale, AdjointEquations, AugmentedOdeEquations, AugmentedOdeSolverMethod,
    CheckpointingPath, Context, DefaultDenseMatrix, DefaultSolver, DenseMatrix, LinearOp,
    LinearSolver, Matrix, MatrixCommon, NonLinearOpAdjoint, NonLinearOpHessianAdjoint,
    NonLinearOpSensAdjoint, NonLinearOpSensHessianAdjoint, OdeEquations,
    OdeEquationsImplicitAdjoint, OdeSolverMethod, OdeSolverState, OdeSolverStopReason, Op, Scalar,
    SegmentEnd, StateRef, Vector, VectorIndex, VectorView, VectorViewMut,
};

use crate::ode_equations::sens2_equations::{
    hess_with_time_transpose_mul, sens_hess_with_time_transpose_mul,
};
use diffsol_la::{LinearSolver as LaLinearSolver, MatrixLinearOp};
use num_traits::{One, Zero};
use std::ops::{AddAssign, Deref, MulAssign, SubAssign};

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
        // the reset changes s; with no mass matrix the consistent ds is the adjoint rhs at the
        // new s
        state.set_consistent_augmented_without_mass(adj_eqn);
        Ok(())
    }

    /// [Self::apply_reset_with_adjoint] for a problem with or without a mass matrix, and with
    /// or without algebraic states (see [crate::StateRefMut::apply_reset_with_adjoint_mass]).
    /// The linear solver `LS` factorises the blocks of the mass matrix and of the adjoint
    /// Jacobian, and makes the state consistent.
    fn apply_reset_with_adjoint_mass<LS>(
        &mut self,
        root_idx: usize,
        fwd_state_minus: StateRef<'_, Eqn::V>,
        fwd_state_plus: StateRef<'_, Eqn::V>,
    ) -> Result<(), DiffsolError>
    where
        LS: LinearSolver<Eqn::M>,
    {
        let problem = self.problem();
        let (mut state, adj_eqn) = self
            .state_and_augmented_eqn_mut()
            .ok_or_else(|| ode_solver_error!(Other, "No augmented equations"))?;
        state.apply_reset_with_adjoint_mass::<LS, _, _>(
            problem,
            adj_eqn,
            root_idx,
            fwd_state_minus,
            fwd_state_plus,
        )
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
    /// state's `atol` multiplied by the largest magnitude of each channel's `dgdu_eval` (up to the
    /// stop column, see below, if there is one). Its error
    /// control is then independent of the scale of the cost.
    ///
    /// If the last checkpointing segment ends where the forward solve stopped at a root (with no
    /// reset, [crate::SegmentEnd::Stop]), the stop time `τ` changes with the parameters. This pass
    /// then adds that change to the gradient before the backward solve (see
    /// [crate::StateRefMut::state_mut_adjoint_terminal_root]): for the integral of the output if
    /// the problem integrates its output, and for the data of the stop column.
    ///
    /// If the problem integrates its output and there is also data, channel `i` of the gradient is
    /// that of the data loss `i` plus the integral of output `i`. If there are more losses than
    /// outputs, the other channels have only their data loss.
    ///
    /// The problem can have a mass matrix, also with algebraic states (a DAE), for the data
    /// jumps, the resets and the stop-time correction. The adjoint pairs with the forward
    /// sensitivities only through the differential states, so each of these jumps is moved onto
    /// the differential states, and the algebraic part of the adjoint is then solved again.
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

        let (stop_root, stop_col) = adjoint_stop(&self, t_eval);
        let mut integrate_delta_g = if have_neqn > 0 && !dgdu_eval.is_empty() {
            let aug_ctx = self.augmented_eqn().unwrap().aug_context().clone();
            let problem = self.problem();
            if problem.adjoint_atol.is_none() {
                let scale = cost_gradient_scale(&aug_ctx, dgdu_eval, stop_col);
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

        if let Some(root_idx) = stop_root {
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
                        // the jump changes s, so calculate ds and dsg again
                        let problem = solver.problem();
                        let (mut state, adjoint_eqn) =
                            solver.state_and_augmented_eqn_mut().unwrap();
                        state.set_consistent_augmented::<<Eqn::M as DefaultSolver>::LS, _, _>(
                            problem,
                            adjoint_eqn,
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
                // with no mass matrix this is the same as [Self::apply_reset_with_adjoint]
                self.apply_reset_with_adjoint_mass::<<Eqn::M as DefaultSolver>::LS>(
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
    let SegmentEnd::Stop(root_idx) = aug_eqn.checkpointing_end(last) else {
        return (None, None);
    };
    let (_, t_stop) = aug_eqn.checkpointing_bounds(last);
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
fn apply_stop_time_correction<'a, Eqn, Solver, S>(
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

/// The largest magnitude of each lane's cost gradients in `dgdus` (one matrix per channel), as a
/// batched scalar on the adjoint context `aug_ctx`, or 1 where that is zero or not finite. The
/// columns after `stop_col` (see [stop_column]) are not used.
pub(crate) fn cost_gradient_scale<V>(
    aug_ctx: &V::C,
    dgdus: &[&<V as DefaultDenseMatrix>::M],
    stop_col: Option<usize>,
) -> V
where
    V: Vector + DefaultDenseMatrix,
{
    let nchannels = dgdus.len();
    let mut scale = V::zeros(1, aug_ctx.clone());
    for (i, dgdu) in dgdus.iter().enumerate() {
        let ctx = dgdu.context().clone();
        let mut channel_max = V::zeros(1, ctx.clone());
        let mut column_max = V::zeros(1, ctx);
        for j in 0..stop_col.map_or(dgdu.ncols(), |col| col + 1) {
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

    // the adjoint equations are `Mᵀλ' = ...`, with no `Ṁᵀλ` term, and the jumps take `M` as
    // constant: refuse a mass matrix that depends on time. `Ṁ x` is exactly 0 for a constant
    // operator (also with the finite-difference default of `time_partial_inplace`). A mass
    // matrix that depends on the parameters cannot be found here; it is not supported either.
    if let Some(mass) = solver.problem().eqn.mass() {
        let (t0, _) = solver.augmented_eqn().unwrap().checkpointing_bounds(0);
        let t1 = solver.state().t;
        let ctx = solver.problem().eqn.context().clone();
        let x = Eqn::V::from_element(mass.nstates(), Eqn::T::one(), ctx.clone());
        let mut mdot = Eqn::V::zeros(mass.nout(), ctx);
        for t in [t0, t1] {
            mass.time_partial_inplace(&x, t, &mut mdot);
            if mdot.norm(1) != Eqn::T::zero() {
                return Err(ode_solver_error!(
                    Other,
                    "The adjoint does not support a mass matrix that depends on time"
                ));
            }
        }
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

/// The blocks of the adjoint Jacobian `A` for a DAE with algebraic states: `A_aa` (factorised)
/// and `A_da`, with the partition of the states.
struct AlgebraicBlocks<M: Matrix, LS: LinearSolver<M>> {
    jac_aa: BlockInfoSol<M, LS>,
    jac_ad: BlockInfo<M>,
    partition: PartitionInfo<<M::V as Vector>::Index>,
}

/// The scratch buffers of [AdjointMassProjection::project_add] and
/// [AdjointMassProjection::project_add2], for the lanes of one context (for example one lane per
/// adjoint channel). They are empty with no algebraic states.
pub(crate) struct ProjectionScratch<V: Vector> {
    tmp_algebraic: V,
    tmp_differential: V,
    tmp_differential2: V,
    tmp_nstates: V,
    tmp_nparams: V,
}

/// The change of the adjoint state `λ` (and of the parameter gradient `sg`) for a change `v` of
/// `Mᵀλ`, with the adjoint mass matrix `Mᵀ = diag(M_ddᵀ, 0)`.
///
/// The adjoint pairs with the forward sensitivities only through `Mᵀλ`, that is through the
/// differential states `d`. The sensitivities of the algebraic states `a` follow from the
/// differential ones by the algebraic constraint. Thus a vector `v` that pairs with all of `s`
/// is first moved onto the differential states. With `A` the adjoint Jacobian (`-F_yᵀ`),
/// partitioned by the differential and the algebraic states:
///
/// ```text
/// λ_d += M_dd⁻ᵀ (v_d − A_da A_aa⁻¹ v_a)
/// sg  += F_{p,a}ᵀ A_aa⁻¹ v_a
/// ```
///
/// With a mass matrix and no algebraic states, `λ += M⁻ᵀ v`. With no mass matrix, `λ += v`.
/// [Self::project_add] does not change the algebraic part of `λ`: make the state consistent
/// after it (see [crate::StateRefMut::set_consistent_augmented]).
///
/// The algebraic part of the change acts as an impulse `ν = A_aa⁻¹ v_a` on `λ_a`. The
/// second-order adjoint uses `ν` (see [crate::Adjoint2OdeSolverMethod]): with algebraic states,
/// `v` holds `ν` after [Self::project_add].
///
/// The data jumps of the adjoint backward pass ([IntegrateDeltaG]), the reset jump
/// ([crate::StateRefMut::apply_reset_with_adjoint_mass]) and the stop-time correction
/// ([crate::StateRefMut::state_mut_adjoint_terminal_root_mass]) use it.
pub(crate) struct AdjointMassProjection<M: Matrix, LS: LinearSolver<M>> {
    mass_dd: Option<BlockInfoSol<M, LS>>,
    algebraic: Option<AlgebraicBlocks<M, LS>>,
    nparams: usize,
}

impl<M, LS> AdjointMassProjection<M, LS>
where
    M: Matrix,
    LS: LinearSolver<M>,
{
    /// Set up the block solvers from the structure of the adjoint mass matrix `mass` (`None`
    /// for no mass matrix) and, if it has algebraic states, of the adjoint Jacobian that
    /// `jacobian` gives (it is not called otherwise). `nparams` is the number of parameters of
    /// the forward equations. The block solvers stay at the problem's batch count and their factorisations are
    /// broadcast over the lanes of the vectors: [Self::scratch] gives the scratch buffers for
    /// the lanes of a context. Call [Self::update] before the first [Self::project_add].
    pub(crate) fn new<J>(
        mass: Option<&M>,
        jacobian: impl FnOnce() -> Result<J, DiffsolError>,
        nparams: usize,
    ) -> Result<Self, DiffsolError>
    where
        J: Deref<Target = M>,
    {
        let Some(mass) = mass else {
            return Ok(Self {
                mass_dd: None,
                algebraic: None,
                nparams,
            });
        };
        let (algebraic_indices, differential_indices) = mass.partition_indices_by_zero_diagonal();
        let [(dd, dd_idx), _, _, _] = mass.split(&algebraic_indices);
        let mut mass_dd = BlockInfoSol {
            block: dd,
            src_indices: dd_idx,
            solver: LS::default(),
        };
        mass_dd.solver.set_sparsity(&MatrixLinearOp(&mass_dd.block));
        let algebraic = if algebraic_indices.len() > 0 {
            let jacobian = jacobian()?;
            let [_, (ad, ad_idx), _, (aa, aa_idx)] = jacobian.split(&algebraic_indices);
            let mut jac_aa = BlockInfoSol {
                block: aa,
                src_indices: aa_idx,
                solver: LS::default(),
            };
            jac_aa.solver.set_sparsity(&MatrixLinearOp(&jac_aa.block));
            Some(AlgebraicBlocks {
                jac_aa,
                jac_ad: BlockInfo {
                    block: ad,
                    src_indices: ad_idx,
                },
                partition: PartitionInfo {
                    algebraic_indices,
                    differential_indices,
                },
            })
        } else {
            None
        };
        Ok(Self {
            mass_dd: Some(mass_dd),
            algebraic,
            nparams,
        })
    }

    /// The scratch buffers of [Self::project_add] for vectors with the lanes of `ctx`.
    pub(crate) fn scratch(&self, ctx: M::C) -> ProjectionScratch<M::V> {
        match self.algebraic.as_ref() {
            Some(alg) => {
                let p = &alg.partition;
                let (na, nd) = (p.algebraic_indices.len(), p.differential_indices.len());
                ProjectionScratch {
                    tmp_algebraic: M::V::zeros(na, ctx.clone()),
                    tmp_differential: M::V::zeros(nd, ctx.clone()),
                    tmp_differential2: M::V::zeros(nd, ctx.clone()),
                    tmp_nstates: M::V::zeros(na + nd, ctx.clone()),
                    tmp_nparams: M::V::zeros(self.nparams, ctx),
                }
            }
            None => ProjectionScratch::empty(ctx),
        }
    }

    /// `true` if the adjoint mass matrix has algebraic states (then `ν` can be non-zero).
    pub(crate) fn has_algebraic(&self) -> bool {
        self.algebraic.is_some()
    }

    /// [Self::new], then [Self::update]: the solvers factorise `mass` and the Jacobian that
    /// `jacobian` gives (called at most once).
    pub(crate) fn new_updated(
        mass: Option<&M>,
        jacobian: impl FnOnce() -> Result<M, DiffsolError>,
        nparams: usize,
    ) -> Result<Self, DiffsolError> {
        // the Jacobian that sets up the blocks is also the one to factorise
        let mut jac = None;
        let mut projection = Self::new(
            mass,
            || -> Result<&M, DiffsolError> { Ok(jac.insert(jacobian()?)) },
            nparams,
        )?;
        if let Some(mass) = mass {
            projection.factorise(mass, jac.as_ref())?;
        }
        Ok(projection)
    }

    /// Factorise the blocks of the adjoint mass matrix that `mass` gives and, if there are
    /// algebraic states, of the adjoint Jacobian that `jacobian` gives. Does nothing (and calls
    /// neither) if there is no mass matrix.
    pub(crate) fn update<MRef, J>(
        &mut self,
        mass: impl FnOnce() -> MRef,
        jacobian: impl FnOnce() -> Result<J, DiffsolError>,
    ) -> Result<(), DiffsolError>
    where
        MRef: Deref<Target = M>,
        J: Deref<Target = M>,
    {
        if self.mass_dd.is_none() {
            return Ok(());
        }
        let jacobian = match self.algebraic {
            Some(_) => Some(jacobian()?),
            None => None,
        };
        self.factorise(&mass(), jacobian.as_deref())
    }

    /// Gather and factorise the blocks of `mass` and, with algebraic states, of `jacobian`
    /// (`Some` exactly if there are algebraic states).
    fn factorise(&mut self, mass: &M, jacobian: Option<&M>) -> Result<(), DiffsolError> {
        debug_assert_eq!(self.algebraic.is_some(), jacobian.is_some());
        if let (Some(alg), Some(jacobian)) = (self.algebraic.as_mut(), jacobian) {
            alg.jac_ad.block.gather(jacobian, &alg.jac_ad.src_indices);
            alg.jac_aa.block.gather(jacobian, &alg.jac_aa.src_indices);
            LaLinearSolver::set_linearisation(
                &mut alg.jac_aa.solver,
                &MatrixLinearOp(&alg.jac_aa.block),
            )?;
        }
        if let Some(mass_dd) = self.mass_dd.as_mut() {
            mass_dd.block.gather(mass, &mass_dd.src_indices);
            LaLinearSolver::set_linearisation(
                &mut mass_dd.solver,
                &MatrixLinearOp(&mass_dd.block),
            )?;
        }
        Ok(())
    }

    /// Add to `s` (the adjoint state) and `sg` (the parameter gradient) the change for the
    /// change `v` of `Mᵀλ` (see [AdjointMassProjection]). `v`, `s` and `sg` have the lanes of
    /// the context of `scratch` (see [Self::scratch]). `fwd_rhs` is the rhs of the forward
    /// equations, and `y` and `t` the forward state and time of the factorisation. With
    /// algebraic states, `v` holds `ν = A_aa⁻¹ v_a` in the algebraic entries and 0 in all the
    /// others after the call; with no algebraic states its value after the call is not
    /// specified.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_add<RhsOp>(
        &self,
        scratch: &mut ProjectionScratch<M::V>,
        v: &mut M::V,
        s: &mut M::V,
        sg: &mut M::V,
        fwd_rhs: &RhsOp,
        y: &M::V,
        t: M::T,
    ) -> Result<(), DiffsolError>
    where
        RhsOp: NonLinearOpSensAdjoint<V = M::V, T = M::T, M = M>,
    {
        let sc = scratch;
        match (self.mass_dd.as_ref(), self.algebraic.as_ref()) {
            (Some(mass_dd), Some(alg)) => {
                let p = &alg.partition;
                sc.tmp_differential.gather(v, &p.differential_indices);
                sc.tmp_algebraic.gather(v, &p.algebraic_indices);

                // v_d - A_da A_aa⁻¹ v_a
                alg.jac_aa.solver.solve_in_place(&mut sc.tmp_algebraic)?;
                alg.jac_ad.block.gemv(
                    -M::T::one(),
                    &sc.tmp_algebraic,
                    M::T::one(),
                    &mut sc.tmp_differential,
                );

                // λ_d += M_dd⁻ᵀ (v_d - A_da A_aa⁻¹ v_a)
                mass_dd.solver.solve_in_place(&mut sc.tmp_differential)?;
                sc.tmp_differential2.gather(s, &p.differential_indices);
                sc.tmp_differential2.add_assign(&sc.tmp_differential);
                sc.tmp_differential2.scatter(&p.differential_indices, s);

                // ν = A_aa⁻¹ v_a in the algebraic states, and the parameter term of the
                // algebraic constraint: sg += F_{p,a}ᵀ ν = sg - (-F_pᵀ ν)
                v.fill(M::T::zero());
                sc.tmp_algebraic.scatter(&p.algebraic_indices, v);
                fwd_rhs.sens_transpose_mul_inplace(y, t, v, &mut sc.tmp_nparams);
                sg.sub_assign(&sc.tmp_nparams);
            }
            (Some(mass_dd), None) => {
                mass_dd.solver.solve_in_place(v)?;
                s.add_assign(&*v);
            }
            _ => s.add_assign(&*v),
        }
        Ok(())
    }
}

impl<M, LS> AdjointMassProjection<M, LS>
where
    M: Matrix,
    LS: LinearSolver<M>,
{
    /// The second-order jump: the derivative of [Self::project_add] along the direction
    /// `(u, v)` in `(y, p)`, and `a` in time if the point of the projection moves with `p`
    /// (`None` if it does not, as at a data time).
    ///
    /// `v2` is the jump of `Mᵀμ`, and `nu` is the impulse `ν` of the first-order jump on `λ_a`
    /// (`None` with no algebraic states), in the lanes of `μ`. With `A = -f_yᵀ`, the derivative
    /// of `A` along the direction gives `H ν = -(f_yy[u] + f_yp[v] + a f_yt)ᵀ ν`, and the
    /// derivative of the parameter term `F_{p,a}ᵀ ν` gives `-Hᵖ ν = (f_py[u] + f_pp[v] +
    /// a f_pt)ᵀ ν`. Thus:
    ///
    /// ```text
    /// v2' = v2 - H ν
    /// μ_d += M_dd⁻ᵀ (v2'_d - A_da A_aa⁻¹ v2'_a)
    /// sg2 += F_{p,a}ᵀ A_aa⁻¹ v2'_a - Hᵖ ν
    /// ```
    ///
    /// (`M` must not depend on `p` or `t`.) The other arguments are as for [Self::project_add].
    /// The algebraic part of `μ` does not change: make the state consistent after this.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_add2<RhsOp>(
        &self,
        scratch: &mut ProjectionScratch<M::V>,
        v2: &mut M::V,
        nu: Option<&M::V>,
        (u, v, a): (&M::V, &M::V, Option<&M::V>),
        s2: &mut M::V,
        sg2: &mut M::V,
        rhs: &RhsOp,
        y: &M::V,
        t: M::T,
    ) -> Result<(), DiffsolError>
    where
        RhsOp: NonLinearOpSensAdjoint<V = M::V, T = M::T, M = M>
            + NonLinearOpHessianAdjoint<V = M::V, T = M::T, M = M>
            + NonLinearOpSensHessianAdjoint<V = M::V, T = M::T, M = M>,
    {
        if let Some(nu) = nu {
            debug_assert!(self.has_algebraic(), "ν needs algebraic states");
            let (h, hp) = (&mut scratch.tmp_nstates, &mut scratch.tmp_nparams);
            match a {
                Some(a) => {
                    hess_with_time_transpose_mul(rhs, y, t, nu, (u, v, a), h);
                    sens_hess_with_time_transpose_mul(rhs, y, t, nu, (u, v, a), hp);
                }
                None => {
                    rhs.hess_transpose_mul_inplace(y, t, nu, u, v, h);
                    rhs.sens_hess_transpose_mul_inplace(y, t, nu, u, v, hp);
                }
            }
            v2.sub_assign(&*h);
            sg2.sub_assign(&*hp);
        }
        self.project_add(scratch, v2, s2, sg2, rhs, y, t)
    }
}

impl<V: Vector> ProjectionScratch<V> {
    fn empty(ctx: V::C) -> Self {
        Self {
            tmp_algebraic: V::zeros(0, ctx.clone()),
            tmp_differential: V::zeros(0, ctx.clone()),
            tmp_differential2: V::zeros(0, ctx.clone()),
            tmp_nstates: V::zeros(0, ctx.clone()),
            tmp_nparams: V::zeros(0, ctx),
        }
    }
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

/// The jumps of the adjoint at the times of the data. With the cost gradient `dgdu` at the time
/// and the output `g(y)`, the jump of `Mᵀλ` is `v = g_yᵀ dgdu` (`v = dgdu` with no output
/// function), and `sg += g_pᵀ dgdu`. [AdjointMassProjection] then gives the jump of `λ`.
pub(crate) struct IntegrateDeltaG<M: Matrix, LS: LinearSolver<M>> {
    projection: AdjointMassProjection<M, LS>,
    scratch: ProjectionScratch<M::V>,
    /// `true` if the problem has an output function: then `v` (and after the jump `ν`) is in
    /// `tmp_nstates2`, else in `tmp_nout`
    has_out: bool,
    /// the interpolated forward state, at the problem's batch count
    tmp_nstates: M::V,
    /// the jump `v` with an output function, one lane per adjoint channel
    tmp_nstates2: M::V,
    tmp_nparams: M::V,
    tmp_nout: M::V,
}

impl<M, LS> IntegrateDeltaG<M, LS>
where
    M: Matrix,
    LS: LinearSolver<M>,
{
    /// `aug_ctx` is the augmented context: one batch lane per adjoint channel, used for every
    /// scratch buffer that holds per-channel data (all of them except the interpolated forward
    /// state).
    pub(crate) fn new<'a, Eqn, Solver>(solver: &Solver, aug_ctx: M::C) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<M = M, V = M::V, T = M::T, C = M::C> + 'a,
        Solver: OdeSolverMethod<'a, Eqn>,
    {
        let eqn = &solver.problem().eqn;
        let ctx = eqn.context();
        let nparams = eqn.rhs().nparams();
        let nstates = eqn.rhs().nstates();
        let nout = eqn.out().map(|o| o.nout()).unwrap_or(nstates);
        let mass = eqn.mass().map(|_| solver.mass().unwrap());
        let projection = AdjointMassProjection::new(
            mass.as_deref(),
            || {
                solver
                    .jacobian()
                    .ok_or(DiffsolError::from(OdeSolverError::JacobianNotAvailable))
            },
            nparams,
        )?;
        Ok(Self {
            scratch: projection.scratch(aug_ctx.clone()),
            projection,
            has_out: eqn.out().is_some(),
            tmp_nstates: M::V::zeros(nstates, ctx.clone()),
            tmp_nstates2: M::V::zeros(nstates, aug_ctx.clone()),
            tmp_nparams: M::V::zeros(nparams, aug_ctx.clone()),
            tmp_nout: M::V::zeros(nout, aug_ctx),
        })
    }

    /// The forward state at the time of the last [Self::integrate_delta_g].
    pub(crate) fn forward_state(&self) -> &M::V {
        &self.tmp_nstates
    }

    /// The projection of the jumps, factorised at the time of the last
    /// [Self::integrate_delta_g].
    pub(crate) fn projection(&self) -> &AdjointMassProjection<M, LS> {
        &self.projection
    }

    /// The impulse `ν` on the algebraic part of `λ` of the last [Self::integrate_delta_g]
    /// (see [AdjointMassProjection::project_add]), one lane per adjoint channel, or `None`
    /// with no algebraic states.
    pub(crate) fn algebraic_multiplier(&self) -> Option<&M::V> {
        if !self.projection.has_algebraic() {
            return None;
        }
        Some(if self.has_out {
            &self.tmp_nstates2
        } else {
            &self.tmp_nout
        })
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

        // factorise M_dd and, with algebraic states, A_aa at this time
        self.projection.update(
            || {
                solver
                    .mass()
                    .expect("the solver has the mass matrix of the problem")
            },
            || {
                solver
                    .jacobian()
                    .ok_or(DiffsolError::from(OdeSolverError::JacobianNotAvailable))
            },
        )?;

        let out = solver.augmented_eqn().unwrap().eqn().out();
        let fwd_rhs = solver.augmented_eqn().unwrap().eqn().rhs();
        let nchannels = solver.augmented_eqn().unwrap().max_index();
        let state_mut = solver.state_mut();
        // gather the per-channel cost gradients into the channel lanes, then apply the jump to
        // every channel in one pass
        scatter_channels(dgdus, nchannels, &mut self.tmp_nout);
        let x = &self.tmp_nstates;
        let v = match out.as_ref() {
            Some(out) => {
                // the adjoint methods give the negative transpose: sg -= -g_pᵀ dgdu, and
                // v = -(-g_yᵀ dgdu)
                out.sens_transpose_mul_inplace(x, t, &self.tmp_nout, &mut self.tmp_nparams);
                state_mut.sg.sub_assign(&self.tmp_nparams);
                out.jac_transpose_mul_inplace(x, t, &self.tmp_nout, &mut self.tmp_nstates2);
                self.tmp_nstates2.mul_assign(scale(-M::T::one()));
                &mut self.tmp_nstates2
            }
            // with no output function the output is the state: v = dgdu
            None => &mut self.tmp_nout,
        };
        self.projection.project_add(
            &mut self.scratch,
            v,
            state_mut.s,
            state_mut.sg,
            &fwd_rhs,
            x,
            t,
        )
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

    pub(super) fn assert_close(what: &str, actual: &[f64], expected: &[f64], tol: f64) {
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

/// The adjoint does not support a mass matrix that depends on time: the backward pass must
/// return an error before it solves the adjoint equations. (The second-order pass calls the
/// same check first.)
#[cfg(test)]
mod time_dependent_mass_tests {
    use crate::{
        ode_equations::test_models::exponential_decay::exponential_decay_problem_adjoint_with_time_dependent_mass,
        AdjointOdeSolverMethod, DefaultDenseMatrix, DefaultSolver, Matrix, MatrixCommon,
        NalgebraMat, OdeSolverMethod,
    };

    type M = NalgebraMat<f64>;
    type Dense = <<M as MatrixCommon>::V as DefaultDenseMatrix>::M;
    type Ls = <M as DefaultSolver>::LS;

    #[test]
    fn adjoint_refuses_time_dependent_mass() {
        let problem = exponential_decay_problem_adjoint_with_time_dependent_mass::<M>();
        let t_eval = [1.0, 2.0];
        let mut solver = problem.bdf::<Ls>().unwrap();
        let (path, ys, _) = solver
            .solve_dense_with_checkpointing(&t_eval, None)
            .unwrap();
        let adjoint = problem
            .bdf_solver_adjoint::<Ls, _>(path, Some(solver), Some(1))
            .unwrap();
        let dgdu = Dense::zeros(ys.nrows(), t_eval.len(), Default::default());
        let Err(err) = adjoint.solve_adjoint_backwards_pass(&t_eval, &[&dgdu]) else {
            panic!("the backward pass must fail");
        };
        assert!(err.to_string().contains("depends on time"), "{err}");
    }
}

/// Tests of the adjoint resets and the stop-time correction with a mass matrix: with no
/// algebraic states ([LogisticResetMass]), and for a DAE whose root and reset depend on the
/// algebraic state ([LogisticDaeReset], [LogisticDaeRoot]). The adjoint gradients are compared
/// with the forward sensitivities and with central finite differences.
#[cfg(test)]
mod mass_event_tests {
    use crate::{
        ode_equations::test_models::hessian_models::{
            model_problem, HessModel, LogisticDaeReset, LogisticDaeRoot, LogisticResetMass,
            ModelEqn,
        },
        AdjointOdeSolverMethod, DefaultDenseMatrix, DefaultSolver, DenseMatrix, MatrixCommon,
        NalgebraMat, OdeSolverMethod, OdeSolverProblem, OdeSolverState, OdeSolverStopReason, Op,
        SegmentEnd, SensitivitiesOdeSolverMethod, Vector,
    };

    use super::terminal_root_tests::assert_close;

    type M = NalgebraMat<f64>;
    type V = <M as MatrixCommon>::V;
    type Dense = <V as DefaultDenseMatrix>::M;
    type Ls = <M as DefaultSolver>::LS;

    const P: [f64; 3] = [2.0, 2.0, 1.0];
    /// For the models with a reset: times between the resets, far enough from them for the
    /// central differences in `p`. The solves end at the last time.
    const RESET_T_EVAL: [f64; 4] = [0.3, 0.9, 1.5, 2.1];
    /// For [LogisticDaeRoot]: the root is at `τ ≈ 0.7`. The last time is after it, so its column
    /// is the stop column. The solves end at the root.
    const ROOT_T_EVAL: [f64; 3] = [0.2, 0.4, 2.0];
    const TOL: f64 = 1e-11;

    fn problem<D: HessModel>(p: &[f64]) -> OdeSolverProblem<ModelEqn<D, M>> {
        model_problem::<D, M>(p, TOL, TOL)
    }

    /// The weights `W` (`nout x ncols`, column-major) of the data loss `L = Σ W ∘ g(t_c)`, so
    /// `dgdu = W`.
    fn weights(nout: usize, ncols: usize) -> Vec<f64> {
        (0..nout * ncols)
            .map(|k| 0.3 + 0.2 * (k % 3) as f64 - 0.5 * (k % 2) as f64)
            .collect()
    }

    fn dgdu(nout: usize, ncols: usize) -> Dense {
        Dense::from_vec(nout, ncols, weights(nout, ncols), Default::default())
    }

    /// Central finite differences of each entry of `f` with respect to each parameter at [P]:
    /// `[entry][param]`.
    fn fd(f: impl Fn(&[f64]) -> Vec<f64>) -> Vec<Vec<f64>> {
        let cols: Vec<Vec<f64>> = (0..P.len())
            .map(|j| {
                let h = 1e-5;
                let mut p = P;
                p[j] += h;
                let fp = f(&p);
                p[j] -= 2.0 * h;
                let fm = f(&p);
                fp.iter()
                    .zip(&fm)
                    .map(|(a, b)| (a - b) / (2.0 * h))
                    .collect()
            })
            .collect();
        (0..cols[0].len())
            .map(|i| cols.iter().map(|c| c[i]).collect())
            .collect()
    }

    // The finite differences use ESDIRK34 solves: the step and order sequence of a BDF solve
    // changes with the parameters, so the BDF loss is not smooth enough for them.

    /// The data loss `L(p)` from a dense solve.
    fn data_loss<D: HessModel>(p: &[f64], t_eval: &[f64]) -> f64 {
        let problem = problem::<D>(p);
        let mut solver = problem.esdirk34::<Ls>().unwrap();
        let (ys, _) = solver.solve_dense(t_eval).unwrap();
        assert_eq!(ys.ncols(), t_eval.len());
        let w = weights(ys.nrows(), ys.ncols());
        (0..ys.ncols())
            .flat_map(|c| (0..ys.nrows()).map(move |i| (i, c)))
            .map(|(i, c)| w[c * ys.nrows() + i] * ys.get_index(i, c))
            .sum()
    }

    /// The integral of each output from `0` to the end of a solve to `t_end` (or to the root).
    fn integral<D: HessModel>(p: &[f64], t_end: f64) -> Vec<f64> {
        let mut problem = problem::<D>(p);
        problem.integrate_out = true;
        let mut solver = problem.esdirk34::<Ls>().unwrap();
        let (path, _, _, _) = solver.solve_with_checkpointing(t_end, None).unwrap();
        path.last()
            .unwrap()
            .last_checkpoint()
            .as_ref()
            .g
            .clone_as_vec()
    }

    /// The gradient of the data loss from the forward sensitivities of a BDF dense solve.
    fn forward_grad<D: HessModel>(t_eval: &[f64]) -> Vec<f64> {
        let problem = problem::<D>(&P);
        let mut solver = problem.bdf_sens::<Ls>().unwrap();
        let (ys, sens, _) = solver.solve_dense_sensitivities(t_eval).unwrap();
        let w = weights(ys.nrows(), ys.ncols());
        sens.iter()
            .map(|s| {
                (0..s.ncols())
                    .flat_map(|c| (0..s.nrows()).map(move |i| (i, c)))
                    .map(|(i, c)| w[c * s.nrows() + i] * s.get_index(i, c))
                    .sum()
            })
            .collect()
    }

    /// The adjoint gradient of the data loss (with data, as one channel), or of the integral of
    /// each output (with no data, one channel per output): `[channel][param]`.
    macro_rules! adjoint_grad {
        ($d:ty, $fwd:ident, $adj:ident, $t_eval:expr, $with_data:expr) => {{
            let t_eval: &[f64] = $t_eval;
            let with_data: bool = $with_data;
            let mut problem = problem::<$d>(&P);
            problem.integrate_out = !with_data;
            let mut solver = problem.$fwd::<Ls>().unwrap();
            let (path, _, _, _) = solver
                .solve_with_checkpointing(*t_eval.last().unwrap(), None)
                .unwrap();
            let nchannels = with_data.then_some(1);
            let adjoint = problem
                .$adj::<Ls, _>(path, Some(solver), nchannels)
                .unwrap();
            let (state, _) = if with_data {
                let dgdu = dgdu(problem.eqn.nout(), t_eval.len());
                adjoint
                    .solve_adjoint_backwards_pass(t_eval, &[&dgdu])
                    .unwrap()
            } else {
                adjoint.solve_adjoint_backwards_pass(&[], &[]).unwrap()
            };
            state
                .as_ref()
                .sg
                .clone_as_vec()
                .chunks(P.len())
                .map(|c| c.to_vec())
                .collect::<Vec<_>>()
        }};
    }

    /// The forward solve applies resets (or stops at the root), so the tests use the corrections.
    fn check_events<D: HessModel>(t_eval: &[f64], stop: bool) {
        let problem = problem::<D>(&P);
        let mut solver = problem.bdf::<Ls>().unwrap();
        let (path, _, _, reason) = solver
            .solve_with_checkpointing(*t_eval.last().unwrap(), None)
            .unwrap();
        if stop {
            assert!(matches!(reason, OdeSolverStopReason::RootFound(_, _)));
            assert!(matches!(path.last().unwrap().end(), SegmentEnd::Stop(_)));
        } else {
            assert_eq!(reason, OdeSolverStopReason::TstopReached);
            assert!(path.len() > 2, "the forward solve must apply two resets");
        }
    }

    /// The tests of model `$d` for BDF and ESDIRK34, in modules `$name::bdf` and
    /// `$name::esdirk34`.
    macro_rules! mass_event_tests {
        ($name:ident, $d:ty, $t_eval:expr, $stop:expr) => {
            mod $name {
                use super::*;
                mass_event_tests!(@solver bdf, $d, $t_eval, $stop, bdf, bdf_solver_adjoint);
                mass_event_tests!(
                    @solver esdirk34,
                    $d,
                    $t_eval,
                    $stop,
                    esdirk34,
                    esdirk34_solver_adjoint
                );
            }
        };
        (@solver $name:ident, $d:ty, $t_eval:expr, $stop:expr, $fwd:ident, $adj:ident) => {
            mod $name {
                use super::*;

                #[test]
                fn forward_solve_has_events() {
                    check_events::<$d>(&$t_eval, $stop);
                }

                #[test]
                fn data_adjoint_matches_forward_sens_and_fd() {
                    let grad = adjoint_grad!($d, $fwd, $adj, &$t_eval, true);
                    let expected = forward_grad::<$d>(&$t_eval);
                    // the BDF adjoint of the same model with no mass matrix (LogisticReset)
                    // is also within about 3e-6 of the forward sensitivities: this is the
                    // accuracy of the solves
                    assert_close("data adjoint vs forward", &grad[0], &expected, 1e-5);
                    let fd = fd(|p| vec![data_loss::<$d>(p, &$t_eval)]);
                    assert_close("data adjoint vs fd", &grad[0], &fd[0], 1e-4);
                }

                #[test]
                fn integral_adjoint_matches_fd() {
                    let t_end = *$t_eval.last().unwrap();
                    let grad = adjoint_grad!($d, $fwd, $adj, &$t_eval, false);
                    let fd = fd(|p| integral::<$d>(p, t_end));
                    assert_eq!(grad.len(), fd.len());
                    for (i, (g, e)) in grad.iter().zip(&fd).enumerate() {
                        assert_close(&format!("integral adjoint {i} vs fd"), g, e, 1e-4);
                    }
                }
            }
        };
    }

    /// After each data jump of a DAE, the adjoint state must be fully consistent, also the
    /// algebraic part of `ds`. With an incorrect algebraic part (it was 0), each rejected step is
    /// tried again from the same start, and the backward pass of this problem took 2059
    /// (ESDIRK34) and 7006 (BDF) steps, in place of 973 and 4748. The step limits catch this.
    macro_rules! many_data_points_test {
        ($name:ident, $fwd:ident, $adj:ident, $max_steps:expr) => {
            #[test]
            fn $name() {
                use crate::OdeSolverConfig;
                let t_eval: Vec<f64> = (1..=42).map(|i| 0.05 * i as f64).collect();
                let problem = problem::<LogisticDaeReset>(&P);
                let mut solver = problem.$fwd::<Ls>().unwrap();
                let (path, _, _, _) = solver
                    .solve_with_checkpointing(*t_eval.last().unwrap(), None)
                    .unwrap();
                let mut adjoint = problem.$adj::<Ls, _>(path, Some(solver), Some(1)).unwrap();
                *adjoint.config_mut().as_base_mut().maximum_number_timesteps = $max_steps;
                let dgdu = dgdu(problem.eqn.nout(), t_eval.len());
                let (state, _) = adjoint
                    .solve_adjoint_backwards_pass(&t_eval, &[&dgdu])
                    .unwrap();
                // the ESDIRK34 adjoint is about 1.2e-5 (relative) from the forward
                // sensitivities here, also with the old algebraic part of ds
                let expected = forward_grad::<LogisticDaeReset>(&t_eval);
                assert_close(
                    "many data points",
                    &state.as_ref().sg.clone_as_vec(),
                    &expected,
                    2e-5,
                );
            }
        };
    }
    many_data_points_test!(
        many_data_points_esdirk34,
        esdirk34,
        esdirk34_solver_adjoint,
        1500
    );
    many_data_points_test!(many_data_points_bdf, bdf, bdf_solver_adjoint, 6000);

    mass_event_tests!(mass_reset, LogisticResetMass, RESET_T_EVAL, false);
    mass_event_tests!(dae_reset, LogisticDaeReset, RESET_T_EVAL, false);
    mass_event_tests!(dae_stop, LogisticDaeRoot, ROOT_T_EVAL, true);
}
