//! The second-order solves: the forward sensitivities, and the adjoints (Hessian-vector products).
//!
//! The solves go through one segment between two resets at a time, as the first-order solves in
//! [crate::ode_solver_type], because the model index changes at each reset. The jumps have two
//! stages, with the change of the model index between them.

use diffsol::{
    error::DiffsolError, loss_hessian_products, matrix::MatrixRef, ode_solver_error,
    Adjoint2OdeSolverMethod, CheckpointingPath, DefaultDenseMatrix, DefaultSolver, DenseVjpTape,
    LinearSolver, Matrix, OdeEquationsImplicitSecondOrderAdjoint, OdeSolverMethod,
    OdeSolverProblem, OdeSolverState, Sensitivities2OdeSolverMethod, SensitivitiesOdeSolverMethod,
    Solution, StepVjp2, VectorRef, VjpPass2,
};

use crate::{
    adjoint2_checkpoint::Adjoint2Payload,
    checkpoint::Checkpoint,
    linear_solver_type::LinearSolverType,
    ode_solver_tag::{BdfTag, Esdirk34Tag, OdeSolverMethodTag2, TrBdf2Tag, Tsit45Tag},
    ode_solver_type::{
        current_params, dispatch, integral_from_soln, next_model_index, pending_root, OdeSolverType,
    },
    scalar_type::Scalar,
    valid_linear_solver::{KluValidator, LuValidator},
    vjp2_checkpoint::Vjp2Payload,
};

/// The dense matrix type of the outputs of the matrix type `M`.
type Dense<M> = <<M as diffsol::MatrixCommon>::V as DefaultDenseMatrix>::M;

fn fwd_sens2_with_tag<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    t_eval: &[M::T],
) -> Result<Solution<M::V>, DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Tag: OdeSolverMethodTag2<M, Eqn>,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
{
    let mut soln = Solution::new_dense(t_eval.to_vec())?;
    let mut solver = Tag::solver_sens2::<LS>(problem)?;
    while !soln.is_complete() {
        solver = solver.solve_soln_second_order_sensitivities(&mut soln)?;
        let Some(root_idx) = pending_root(&soln) else {
            continue;
        };
        if problem.eqn.reset().is_none() {
            soln.truncate_sens2::<LS, _, _>(&solver)?;
            return Ok(soln);
        }
        let mut state = solver.into_state();
        // the root and the values before the reset are for the model before the reset
        let event = state
            .as_mut()
            .reset_event_sens2_mass::<LS, _>(problem, root_idx)?;
        problem.eqn.set_model_index(root_idx);
        state
            .as_mut()
            .apply_reset_event_with_sens2_mass::<LS, _>(problem, event)?;
        solver = Tag::solver_sens2_with_state::<LS>(problem, state)?;
    }
    Ok(soln)
}

/// Apply the reset at the root `root_idx` to `state` and its first-order sensitivities, and change
/// the model of `problem` to the one after the reset.
fn apply_reset_with_sens<M, Eqn, LS, S>(
    problem: &mut OdeSolverProblem<Eqn>,
    state: &mut S,
    root_idx: usize,
) -> Result<(), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    S: OdeSolverState<M::V>,
{
    let event = state.as_mut().reset_event_sens(problem, root_idx)?;
    problem.eqn.set_model_index(root_idx);
    state
        .as_mut()
        .apply_reset_event_with_sens_mass::<LS, _>(problem, event)
}

/// The forward pass of the adjoint: solve with the first-order sensitivities, and keep
/// checkpoints of the solution and the sensitivities. `soln` gets only the solution.
#[allow(clippy::type_complexity)]
fn fwd_checkpointed<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    mut soln: Solution<M::V>,
) -> Result<(Solution<M::V>, CheckpointingPath<Eqn, Tag::State>), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Tag: OdeSolverMethodTag2<M, Eqn>,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
{
    let mut solver = Tag::solver_sens::<LS>(problem)?;
    let mut path = Vec::new();
    while !soln.is_complete() {
        solver = solver.solve_soln_with_sens_checkpointing(&mut soln, &mut path, None)?;
        let Some(root_idx) = pending_root(&soln) else {
            continue;
        };
        if problem.eqn.reset().is_none() {
            soln.truncate(problem, solver.state())?;
            break;
        }
        let mut state = solver.into_state();
        apply_reset_with_sens::<M, Eqn, LS, _>(problem, &mut state, root_idx)?;
        solver = Tag::solver_sens_with_state::<LS>(problem, state)?;
    }
    Ok((soln, path))
}

/// The backward pass over the segments of `path`, with one solver for each segment. Returns the
/// gradients and the Hessian-vector products of the losses (see
/// [Adjoint2OdeSolverMethod::solve_adjoint2_backwards_pass]).
fn bkwd_checkpointed<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    mut path: CheckpointingPath<Eqn, Tag::State>,
    t_eval: &[M::T],
    dgdu_eval: &[&Dense<M>],
    d2gdu2_eval: &[&Dense<M>],
    nout_override: Option<usize>,
) -> Result<(M::V, M::V), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Tag: OdeSolverMethodTag2<M, Eqn>,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    let segment = path.pop().ok_or_else(|| {
        ode_solver_error!(
            Other,
            "Adjoint backward pass requires at least one checkpointing segment"
        )
    })?;
    problem.eqn_mut().set_model_index(next_model_index(&path));
    let replay = segment
        .needs_solver()
        .then(|| Tag::uninitialised_solver_sens::<LS>(&*problem))
        .transpose()?;
    let mut adjoint =
        Tag::solver_adjoint2::<LS, _>(&*problem, vec![segment], replay, nout_override)?;
    loop {
        let (mut state, later) =
            adjoint.solve_adjoint2_backwards_pass(t_eval, dgdu_eval, d2gdu2_eval)?;
        let Some(segment) = path.pop() else {
            let state = state.into_common();
            return Ok((state.sg, state.sg2));
        };
        let root_idx = segment
            .terminal_reset_root_idx()
            .expect("Missing reset root index");
        let fwd_minus = segment.last_checkpoint().clone();
        let fwd_plus = later
            .first()
            .ok_or_else(|| {
                ode_solver_error!(Other, "Adjoint backward pass returned no checkpointing")
            })?
            .first_checkpoint();
        // the values after the reset, with the model of the later segment
        let plus = state.as_mut().adjoint2_reset_plus::<LS, _>(
            &*problem,
            &fwd_minus.as_ref(),
            &fwd_plus.as_ref(),
        )?;
        // the rest of the jump, with the model of the earlier segment
        problem.eqn_mut().set_model_index(next_model_index(&path));
        let replay = segment
            .needs_solver()
            .then(|| Tag::uninitialised_solver_sens::<LS>(&*problem))
            .transpose()?;
        let (mut adjoint_eqn, mut adjoint2_eqn) =
            problem.adjoint2_equations(vec![segment], replay, nout_override)?;
        state.as_mut().apply_adjoint2_reset::<LS, _, _>(
            &*problem,
            &mut adjoint_eqn,
            &mut adjoint2_eqn,
            root_idx,
            fwd_minus.as_ref(),
            plus,
        )?;
        adjoint =
            Tag::solver_adjoint2_from_state::<LS, _>(&*problem, state, adjoint_eqn, adjoint2_eqn)?;
    }
}

#[allow(clippy::type_complexity)]
fn adjoint2_fwd_with_tag<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    t_eval: &[M::T],
    method: OdeSolverType,
    linear_solver: LinearSolverType,
) -> Result<(Solution<M::V>, Checkpoint), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + 'static,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Tag: OdeSolverMethodTag2<M, Eqn> + 'static,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C> + 'static,
{
    let params = current_params(problem);
    let soln = Solution::new_dense(t_eval.to_vec())?;
    let (soln, path) = fwd_checkpointed::<M, Eqn, LS, Tag>(problem, soln)?;
    let payload = Adjoint2Payload {
        path,
        seed: problem.sens_seed.clone(),
        t_eval: soln.ts.clone(),
    };
    let nt = soln.ts.len();
    let checkpoint = Checkpoint::new::<Eqn, Tag, _>(params, payload, nt, method, linear_solver);
    Ok((soln, checkpoint))
}

fn adjoint2_bkwd_with_tag<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    checkpoint: &Checkpoint,
    dgdu_eval: &Dense<M>,
    d2gdu2_eval: &Dense<M>,
) -> Result<(M::V, M::V), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + 'static,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Tag: OdeSolverMethodTag2<M, Eqn> + 'static,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C> + 'static,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    let data = checkpoint.data::<Eqn, Tag, Adjoint2Payload<Eqn, Tag::State>>()?;
    // use the parameters and the directions of the forward pass
    problem.eqn.set_params(&data.params);
    problem.sens_seed = data.payload.seed.clone();
    // there is one loss, so nout_override is 1
    let result = bkwd_checkpointed::<M, Eqn, LS, Tag>(
        problem,
        data.payload.path.clone(),
        &data.payload.t_eval,
        &[dgdu_eval],
        &[d2gdu2_eval],
        Some(1),
    );
    problem.sens_seed = None;
    result
}

#[allow(clippy::type_complexity)]
fn vjp2_fwd_with_tag<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    t_eval: &[M::T],
    method: OdeSolverType,
    linear_solver: LinearSolverType,
) -> Result<(Solution<M::V>, Checkpoint), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + 'static,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Tag: OdeSolverMethodTag2<M, Eqn> + 'static,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C> + 'static,
{
    let params = current_params(problem);
    let mut soln = Solution::new_dense(t_eval.to_vec())?;
    let mut solver = Tag::solver_vjp2::<LS>(problem)?;
    let mut tape = DenseVjpTape::new(&solver);
    while !soln.is_complete() {
        solver = solver.solve_soln_vjp2(&mut soln, &mut tape)?;
        let Some(root_idx) = pending_root(&soln) else {
            continue;
        };
        if problem.eqn.reset().is_none() {
            soln.truncate_sens(problem, solver.state())?;
            break;
        }
        let mut state = solver.into_state();
        apply_reset_with_sens::<M, Eqn, LS, _>(problem, &mut state, root_idx)?;
        solver = Tag::solver_vjp2_with_state::<LS>(problem, state)?;
    }
    let payload = Vjp2Payload {
        tape,
        seed: problem.sens_seed.clone(),
        y_sens: std::mem::take(&mut soln.y_sens),
    };
    let nt = soln.ts.len();
    let checkpoint = Checkpoint::new::<Eqn, Tag, _>(params, payload, nt, method, linear_solver);
    Ok((soln, checkpoint))
}

/// The backward pass over the segments of `payload`, with one solver for each segment.
fn bkwd_vjp2<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    payload: &Vjp2Payload<M::V, Tag::State>,
    dgdu_eval: &Dense<M>,
    d2gdu2_eval: &Dense<M>,
) -> Result<(M::V, M::V), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Tag: OdeSolverMethodTag2<M, Eqn>,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
{
    let tape = &payload.tape;
    let d2gdu_eval = loss_hessian_products(d2gdu2_eval, &payload.y_sens)?;
    let mut pass = VjpPass2::new(problem, tape, dgdu_eval, &d2gdu_eval)?;
    while let Some(segment) = pass.next_segment() {
        // the model index is 0 before the first reset
        let model_index = tape.reset_root_idx(segment).unwrap_or(0);
        problem.eqn.set_model_index(model_index);
        let state = tape.segment_end(segment).clone();
        let mut solver = Tag::solver_vjp2_with_state::<LS>(problem, state)?;
        solver.solve_dense_vjp2_bkwd_segment(&mut pass)?;
    }
    pass.into_derivatives()
}

fn vjp2_bkwd_with_tag<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    checkpoint: &Checkpoint,
    dgdu_eval: &Dense<M>,
    d2gdu2_eval: &Dense<M>,
) -> Result<(M::V, M::V), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + 'static,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Tag: OdeSolverMethodTag2<M, Eqn> + 'static,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C> + 'static,
{
    let data = checkpoint.data::<Eqn, Tag, Vjp2Payload<M::V, Tag::State>>()?;
    // use the parameters and the directions of the forward pass
    problem.eqn.set_params(&data.params);
    problem.sens_seed = data.payload.seed.clone();
    let result = bkwd_vjp2::<M, Eqn, LS, Tag>(problem, &data.payload, dgdu_eval, d2gdu2_eval);
    problem.sens_seed = None;
    result
}

#[allow(clippy::type_complexity)]
fn continuous_adjoint2_with_tag<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    final_time: M::T,
) -> Result<(M::V, M::V, M::V), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Tag: OdeSolverMethodTag2<M, Eqn>,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    let (soln, path) = fwd_checkpointed::<M, Eqn, LS, Tag>(problem, Solution::new(final_time))?;
    let integral = integral_from_soln(&soln)?;
    let (gradient, products) =
        bkwd_checkpointed::<M, Eqn, LS, Tag>(problem, path, &[], &[], &[], None)?;
    Ok((integral, gradient, products))
}

/// Solve the first- and second-order forward sensitivities, for the seed and the pairs of
/// `problem`.
pub(crate) fn solve_fwd_sens2<M, Eqn>(
    problem: &mut OdeSolverProblem<Eqn>,
    method: OdeSolverType,
    linear_solver: LinearSolverType,
    t_eval: &[M::T],
) -> Result<Solution<M::V>, DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + LuValidator<M> + KluValidator<M>,
    M::V: DefaultDenseMatrix,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    dispatch!(method, linear_solver, fwd_sens2_with_tag(problem, t_eval))
}

/// The forward pass of the second-order adjoint, for the seed of `problem`.
#[allow(clippy::type_complexity)]
pub(crate) fn solve_adjoint2_fwd<M, Eqn>(
    problem: &mut OdeSolverProblem<Eqn>,
    method: OdeSolverType,
    linear_solver: LinearSolverType,
    t_eval: &[M::T],
) -> Result<(Solution<M::V>, Checkpoint), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + LuValidator<M> + KluValidator<M> + 'static,
    M::V: DefaultDenseMatrix,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C> + 'static,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    dispatch!(
        method,
        linear_solver,
        adjoint2_fwd_with_tag(problem, t_eval, method, linear_solver)
    )
}

/// The backward pass of the second-order adjoint: the gradient and the Hessian-vector products.
/// It uses the method, the linear solver and the seed of the forward pass that made `checkpoint`.
pub(crate) fn solve_adjoint2_bkwd<M, Eqn>(
    problem: &mut OdeSolverProblem<Eqn>,
    checkpoint: &Checkpoint,
    dgdu_eval: &Dense<M>,
    d2gdu2_eval: &Dense<M>,
) -> Result<(M::V, M::V), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + LuValidator<M> + KluValidator<M> + 'static,
    M::V: DefaultDenseMatrix,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C> + 'static,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    dispatch!(
        checkpoint.method(),
        checkpoint.linear_solver(),
        adjoint2_bkwd_with_tag(problem, checkpoint, dgdu_eval, d2gdu2_eval)
    )
}

/// The forward pass of the second-order reverse-mode solve, for the seed of `problem`.
#[allow(clippy::type_complexity)]
pub(crate) fn solve_vjp2_fwd<M, Eqn>(
    problem: &mut OdeSolverProblem<Eqn>,
    method: OdeSolverType,
    linear_solver: LinearSolverType,
    t_eval: &[M::T],
) -> Result<(Solution<M::V>, Checkpoint), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + LuValidator<M> + KluValidator<M> + 'static,
    M::V: DefaultDenseMatrix,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C> + 'static,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    dispatch!(
        method,
        linear_solver,
        vjp2_fwd_with_tag(problem, t_eval, method, linear_solver)
    )
}

/// The backward pass of the second-order reverse-mode solve: the gradient and the Hessian-vector products.
/// It uses the method, the linear solver and the seed of the forward pass that made `checkpoint`.
pub(crate) fn solve_vjp2_bkwd<M, Eqn>(
    problem: &mut OdeSolverProblem<Eqn>,
    checkpoint: &Checkpoint,
    dgdu_eval: &Dense<M>,
    d2gdu2_eval: &Dense<M>,
) -> Result<(M::V, M::V), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + LuValidator<M> + KluValidator<M> + 'static,
    M::V: DefaultDenseMatrix,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C> + 'static,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    dispatch!(
        checkpoint.method(),
        checkpoint.linear_solver(),
        vjp2_bkwd_with_tag(problem, checkpoint, dgdu_eval, d2gdu2_eval)
    )
}

/// The integral of the output to `final_time`, its gradient and its Hessian-vector products, for
/// the seed of `problem`, which must integrate its output.
#[allow(clippy::type_complexity)]
pub(crate) fn solve_continuous_adjoint2<M, Eqn>(
    problem: &mut OdeSolverProblem<Eqn>,
    method: OdeSolverType,
    linear_solver: LinearSolverType,
    final_time: M::T,
) -> Result<(M::V, M::V, M::V), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + LuValidator<M> + KluValidator<M>,
    M::V: DefaultDenseMatrix,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    dispatch!(
        method,
        linear_solver,
        continuous_adjoint2_with_tag(problem, final_time)
    )
}
