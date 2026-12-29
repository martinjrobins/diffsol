// Solver method Python enum. This is used to select the overarching solver
// stragegy like bdf or esdirk34 in diffsol.

use diffsol::error::DiffsolError;
use diffsol::ode_equations::{
    OdeEquations, OdeEquationsImplicit, OdeEquationsImplicitAdjoint, OdeEquationsImplicitSens,
};
use diffsol::{
    matrix::MatrixRef, DefaultDenseMatrix, DenseMatrix, LinearSolver, Matrix, OdeSolverProblem,
    OdeSolverState, VectorRef, VectorView,
};
use diffsol::{
    ode_solver_error, AdjointOdeSolverMethod, Checkpointing, CheckpointingPath, DefaultSolver,
    DenseVjpTape, OdeSolverMethod, OdeSolverStopReason, SensitivitiesOdeSolverMethod, Solution,
    StepVjp, VjpPass,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::checkpoint::{Checkpoint, CheckpointData};
use crate::ode_solver_tag::{BdfTag, Esdirk34Tag, OdeSolverMethodTag, TrBdf2Tag, Tsit45Tag};
use crate::scalar_type::Scalar;
use crate::{
    linear_solver_type::LinearSolverType,
    valid_linear_solver::{KluValidator, LuValidator},
};
use diffsol::Vector;

/// Enumerates the possible ODE solver methods for diffsol. See the solver descriptions in the diffsol documentation (<https://github.com/martinjrobins/diffsol>) for more details.
///
/// :attr bdf: Backward Differentiation Formula (BDF) method for stiff ODEs and singular mass matrices
/// :attr esdirk34: Explicit Singly Diagonally Implicit Runge-Kutta (ESDIRK) method for moderately stiff ODEs and singular mass matrices.
/// :attr tr_bdf2: Trapezoidal Backward Differentiation Formula of order 2 (TR-BDF2) method for moderately stiff ODEs and singular mass matrices.
/// :attr tsit45: Tsitouras 4/5th order Explicit Runge-Kutta (TSIT45) method for non-stiff ODEs. This is an explicit method, it cannot handle singular mass matrices and does not require a linear solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OdeSolverType {
    Bdf,
    Esdirk34,
    TrBdf2,
    Tsit45,
}

/// Call `$f::<M, Eqn, LS, Tag>` with the linear solver and the tag for the runtime values
/// `$linear_solver` and `$method`.
macro_rules! dispatch {
    ($method:expr, $linear_solver:expr, $f:ident $args:tt) => {
        match $method {
            OdeSolverType::Bdf => dispatch!(@ls BdfTag, $linear_solver, $f $args),
            OdeSolverType::Esdirk34 => dispatch!(@ls Esdirk34Tag, $linear_solver, $f $args),
            OdeSolverType::TrBdf2 => dispatch!(@ls TrBdf2Tag, $linear_solver, $f $args),
            // the explicit solver does not use a linear solver
            OdeSolverType::Tsit45 => $f::<M, Eqn, <M as DefaultSolver>::LS, Tsit45Tag> $args,
        }
    };
    (@ls $tag:ty, $linear_solver:expr, $f:ident $args:tt) => {
        match $linear_solver {
            LinearSolverType::Default => $f::<M, Eqn, <M as DefaultSolver>::LS, $tag> $args,
            LinearSolverType::Lu => $f::<M, Eqn, <M as LuValidator<M>>::LS, $tag> $args,
            LinearSolverType::Klu => $f::<M, Eqn, <M as KluValidator<M>>::LS, $tag> $args,
        }
    };
}
pub(crate) use dispatch;

/// The index of the root that stopped the solver before the end of the solve, if any.
pub(crate) fn pending_root<V: DefaultDenseMatrix>(soln: &Solution<V>) -> Option<usize> {
    match soln.stop_reason {
        Some(OdeSolverStopReason::RootFound(_, root_idx)) if !soln.is_complete() => Some(root_idx),
        _ => None,
    }
}

/// Handle the root at which a forward solve returned: change `problem` to the model after the reset,
/// or `truncate` the solution if the problem has none. Returns whether to continue the solve.
pub(crate) fn change_model<Eqn>(
    problem: &mut OdeSolverProblem<Eqn>,
    soln: &mut Solution<Eqn::V>,
    truncate: impl FnOnce(&OdeSolverProblem<Eqn>, &mut Solution<Eqn::V>) -> Result<(), DiffsolError>,
) -> Result<bool, DiffsolError>
where
    Eqn: OdeEquations<V: DefaultDenseMatrix>,
{
    let Some(root_idx) = pending_root(soln) else {
        return Ok(false);
    };
    if problem.eqn.reset().is_none() {
        truncate(problem, soln)?;
        return Ok(false);
    }
    problem.eqn.set_model_index(root_idx);
    Ok(true)
}

/// Handle the root at which a forward solve returned `state`: apply the reset, or truncate `soln`
/// if the problem has none. Returns whether to continue the solve from `state`.
fn continue_after_root<M, LS, Eqn, S>(
    problem: &mut OdeSolverProblem<Eqn>,
    soln: &mut Solution<M::V>,
    state: &mut S,
) -> Result<bool, DiffsolError>
where
    M: Matrix<T: Scalar>,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Eqn: OdeEquationsImplicit<M = M, T = M::T, V = M::V, C = M::C>,
    S: OdeSolverState<M::V>,
{
    if !change_model(problem, soln, |p, soln| soln.truncate(p, state.as_ref()))? {
        return Ok(false);
    }
    // the reset is for the new model
    state.as_mut().apply_reset_with_mass::<LS, _>(problem)?;
    Ok(true)
}

/// The parameters of all the lanes, which a forward pass keeps for its backward pass.
pub(crate) fn current_params<Eqn: OdeEquations>(problem: &OdeSolverProblem<Eqn>) -> Eqn::V {
    let mut params = Eqn::V::zeros(problem.eqn.nparams(), problem.context().clone());
    problem.eqn.get_params(&mut params);
    params
}

fn solve_with_tag<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    mut soln: Solution<M::V>,
) -> Result<Solution<M::V>, DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Tag: OdeSolverMethodTag<M, Eqn>,
    Eqn: OdeEquationsImplicit<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    let mut solver = Tag::solver::<LS>(problem)?;
    while !soln.is_complete() {
        let mut state = solver.solve_soln(&mut soln)?.into_state();
        if !continue_after_root::<_, LS, _, _>(problem, &mut soln, &mut state)? {
            break;
        }
        solver = Tag::solver_with_state::<LS>(problem, state)?;
    }
    Ok(soln)
}

fn solve_fwd_sens_with_tag<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    t_eval: &[M::T],
) -> Result<Solution<M::V>, DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Tag: OdeSolverMethodTag<M, Eqn>,
    Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    let mut soln = Solution::new_dense(t_eval.to_vec())?;
    let mut solver = Tag::solver_sens::<LS>(problem)?;
    while !soln.is_complete() {
        solver = solver.solve_soln_sensitivities(&mut soln)?;
        let Some(root_idx) = pending_root(&soln) else {
            continue;
        };
        if problem.eqn.reset().is_none() {
            soln.truncate_sens(problem, solver.state())?;
            return Ok(soln);
        }
        let mut state = solver.into_state();
        // the root and f⁻ are for the model before the reset, and the reset is for the new model
        let event = state.as_mut().reset_event_sens(problem, root_idx)?;
        problem.eqn.set_model_index(root_idx);
        state
            .as_mut()
            .apply_reset_event_with_sens_mass::<LS, _>(problem, event)?;
        solver = Tag::solver_sens_with_state::<LS>(problem, state)?;
    }
    Ok(soln)
}

#[allow(clippy::type_complexity)]
fn solve_with_checkpointing_with_tag<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    mut soln: Solution<M::V>,
) -> Result<(Solution<M::V>, CheckpointingPath<Eqn, Tag::State>), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Tag: OdeSolverMethodTag<M, Eqn>,
    Eqn: OdeEquationsImplicit<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    let mut solver = Tag::solver::<LS>(problem)?;
    let mut checkpointing = Vec::new();
    while !soln.is_complete() {
        let mut state = solver
            .solve_soln_with_checkpointing(&mut soln, &mut checkpointing, None)?
            .into_state();
        if !continue_after_root::<_, LS, _, _>(problem, &mut soln, &mut state)? {
            break;
        }
        solver = Tag::solver_with_state::<LS>(problem, state)?;
    }
    Ok((soln, checkpointing))
}

pub(crate) fn integral_from_soln<V>(soln: &Solution<V>) -> Result<V, DiffsolError>
where
    V: DefaultDenseMatrix,
{
    if soln.ts.is_empty() {
        return Err(ode_solver_error!(
            Other,
            "Continuous adjoint solve returned no integral samples"
        ));
    }
    Ok(soln.ys.column(soln.ts.len() - 1).into_owned())
}

#[allow(clippy::type_complexity)]
fn solve_adjoint_fwd_with_tag<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    t_eval: &[M::T],
    method: OdeSolverType,
    linear_solver: LinearSolverType,
) -> Result<(Solution<M::V>, Checkpoint), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + 'static,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Eqn: OdeEquationsImplicit<M = M, T = M::T, V = M::V, C = M::C> + 'static,
    Tag: OdeSolverMethodTag<M, Eqn> + 'static,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    let params = current_params(problem);
    let soln = Solution::new_dense(t_eval.to_vec())?;
    let (soln, checkpointing) =
        solve_with_checkpointing_with_tag::<M, Eqn, LS, Tag>(problem, soln)?;
    let checkpoint =
        Checkpoint::new::<Eqn, Tag, _>(params, checkpointing, soln.ts.len(), method, linear_solver);
    Ok((soln, checkpoint))
}

fn solve_continuous_adjoint_with_tag<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    final_time: M::T,
    method: OdeSolverType,
) -> Result<(M::V, M::V), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + 'static,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Tag: OdeSolverMethodTag<M, Eqn> + 'static,
    Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>
        + 'static
        + diffsol::OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    let soln = Solution::new(final_time);
    let (soln, checkpointing) =
        solve_with_checkpointing_with_tag::<M, Eqn, LS, Tag>(problem, soln)?;
    let integral = integral_from_soln(&soln)?;
    let sg = match method {
        OdeSolverType::Bdf => solve_adjoint_bkwds_with_fwd_bkwd_tag::<M, Eqn, LS, LS, Tag, BdfTag>(
            problem,
            &soln,
            checkpointing,
            &[],
            None,
        ),
        OdeSolverType::Esdirk34 => solve_adjoint_bkwds_with_fwd_bkwd_tag::<
            M,
            Eqn,
            LS,
            LS,
            Tag,
            Esdirk34Tag,
        >(problem, &soln, checkpointing, &[], None),
        OdeSolverType::TrBdf2 => solve_adjoint_bkwds_with_fwd_bkwd_tag::<
            M,
            Eqn,
            LS,
            LS,
            Tag,
            TrBdf2Tag,
        >(problem, &soln, checkpointing, &[], None),
        OdeSolverType::Tsit45 => solve_adjoint_bkwds_with_fwd_bkwd_tag::<
            M,
            Eqn,
            LS,
            LS,
            Tag,
            Tsit45Tag,
        >(problem, &soln, checkpointing, &[], None),
    }?;
    Ok((integral, sg))
}

fn solve_adjoint_bkwds_with_fwd_tag<M, Eqn, FwdLS, BwdLS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    checkpoint: &CheckpointData<Eqn, Tag, CheckpointingPath<Eqn, Tag::State>>,
    backwards_method: OdeSolverType,
    dgdu_eval: &<M::V as DefaultDenseMatrix>::M,
    t_eval: &[M::T],
) -> Result<M::V, DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + 'static,
    M::V: DefaultDenseMatrix,
    FwdLS: LinearSolver<M>,
    BwdLS: LinearSolver<M>,
    Tag: OdeSolverMethodTag<M, Eqn> + 'static,
    Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>
        + 'static
        + diffsol::OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    // use the parameters of the forward pass
    problem.eqn.set_params(&checkpoint.params);
    // TODO: can we avoid cloning here? Adjoint equations require ownership of the checkpointing segments so maybe not
    // unless we can change the adjoint equations to take references to the checkpointing segments instead
    let checkpointing = checkpoint.payload.clone();
    let soln = Solution::new_dense(t_eval.to_vec())?;

    // we will only consider a single output g for now, so nout_override is 1
    let dgdu_eval = [dgdu_eval];
    match backwards_method {
        OdeSolverType::Bdf => solve_adjoint_bkwds_with_fwd_bkwd_tag::<
            M,
            Eqn,
            FwdLS,
            BwdLS,
            Tag,
            BdfTag,
        >(problem, &soln, checkpointing, &dgdu_eval, Some(1)),
        OdeSolverType::Esdirk34 => solve_adjoint_bkwds_with_fwd_bkwd_tag::<
            M,
            Eqn,
            FwdLS,
            BwdLS,
            Tag,
            Esdirk34Tag,
        >(problem, &soln, checkpointing, &dgdu_eval, Some(1)),
        OdeSolverType::TrBdf2 => solve_adjoint_bkwds_with_fwd_bkwd_tag::<
            M,
            Eqn,
            FwdLS,
            BwdLS,
            Tag,
            TrBdf2Tag,
        >(problem, &soln, checkpointing, &dgdu_eval, Some(1)),
        OdeSolverType::Tsit45 => solve_adjoint_bkwds_with_fwd_bkwd_tag::<
            M,
            Eqn,
            FwdLS,
            BwdLS,
            Tag,
            Tsit45Tag,
        >(problem, &soln, checkpointing, &dgdu_eval, Some(1)),
    }
}

/// The model index of the segment that comes after the segments `earlier`: the root index of the
/// reset at the end of the last one, or 0 for the first segment.
pub(crate) fn next_model_index<Eqn, State>(earlier: &[Checkpointing<Eqn, State>]) -> usize
where
    Eqn: diffsol::OdeEquations,
    State: OdeSolverState<Eqn::V>,
{
    earlier.last().map_or(0, |segment| {
        segment
            .terminal_reset_root_idx()
            .expect("Missing reset root index")
    })
}

fn solve_adjoint_bkwds_with_fwd_bkwd_tag<'solver, M, Eqn, FwdLS, BwdLS, FwdTag, BwdTag>(
    problem: &'solver mut OdeSolverProblem<Eqn>,
    soln: &Solution<M::V>,
    mut checkpointing: CheckpointingPath<Eqn, FwdTag::State>,
    dgdu_eval: &[&<M::V as DefaultDenseMatrix>::M],
    nout_override: Option<usize>,
) -> Result<M::V, DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + 'solver,
    M::V: DefaultDenseMatrix,
    FwdLS: LinearSolver<M>,
    BwdLS: LinearSolver<M>,
    FwdTag: OdeSolverMethodTag<M, Eqn>,
    BwdTag: OdeSolverMethodTag<M, Eqn>,
    Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>
        + 'solver
        + diffsol::OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C>,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    let checkpointing_len = checkpointing.len();
    if checkpointing_len == 0 {
        return Err(ode_solver_error!(
            Other,
            "Adjoint backward pass requires at least one checkpointing segment"
        ));
    }

    let t_eval = if dgdu_eval.is_empty() {
        &[]
    } else {
        soln.ts.as_slice()
    };

    let current_checkpointing = checkpointing
        .pop()
        .ok_or_else(|| ode_solver_error!(Other, "Adjoint backward pass returned no state"))?;
    problem
        .eqn_mut()
        .set_model_index(next_model_index(&checkpointing));
    let fwd_solver = current_checkpointing
        .needs_solver()
        .then(|| FwdTag::uninitialised_solver::<FwdLS>(&*problem))
        .transpose()?;
    let mut adjoint = BwdTag::solver_adjoint::<BwdLS, _>(
        &*problem,
        vec![current_checkpointing],
        fwd_solver,
        nout_override,
    )?;
    loop {
        let (mut state, adjoint_checkpointing) =
            adjoint.solve_adjoint_backwards_pass(t_eval, dgdu_eval)?;
        let Some(previous_checkpointing) = checkpointing.pop() else {
            // the gradient has one lane for each (batch lane, output channel) pair
            return Ok(state.into_common().sg);
        };
        let model_index = next_model_index(&checkpointing);
        let fwd_state_minus = previous_checkpointing.last_checkpoint();
        let fwd_state_plus = adjoint_checkpointing
            .first()
            .ok_or_else(|| {
                ode_solver_error!(Other, "Adjoint backward pass returned no checkpointing")
            })?
            .first_checkpoint();
        let root_idx = previous_checkpointing.terminal_reset_root_idx().unwrap();
        // the values after the reset, with the model of the later segment
        let plus = state.as_mut().adjoint_reset_plus(
            &*problem,
            &fwd_state_minus.as_ref(),
            &fwd_state_plus.as_ref(),
        )?;
        let fwd_state_minus = fwd_state_minus.clone();
        problem.eqn_mut().set_model_index(model_index);
        let fwd_solver = previous_checkpointing
            .needs_solver()
            .then(|| FwdTag::uninitialised_solver::<FwdLS>(&*problem))
            .transpose()?;
        // TODO: remove clone here
        let mut adjoint_eqn =
            problem.adjoint_equations(vec![previous_checkpointing], fwd_solver, nout_override)?;
        // the rest of the jump, with the model of the previous segment. This also makes the adjoint
        // state consistent with the new adjoint equations
        state.as_mut().set_consistent::<BwdLS, _>(&*problem)?;
        state.as_mut().apply_adjoint_reset_mass::<BwdLS, _, _>(
            &*problem,
            &mut adjoint_eqn,
            root_idx,
            fwd_state_minus.as_ref(),
            plus,
        )?;

        adjoint = BwdTag::solver_adjoint_from_state::<BwdLS, _>(&*problem, state, adjoint_eqn)?;
    }
}

#[allow(clippy::type_complexity)]
fn solve_vjp_fwd_with_tag<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    t_eval: &[M::T],
    method: OdeSolverType,
    linear_solver: LinearSolverType,
) -> Result<(Solution<M::V>, Checkpoint), DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + 'static,
    M::V: DefaultDenseMatrix + Send,
    LS: LinearSolver<M>,
    Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C> + 'static,
    Tag: OdeSolverMethodTag<M, Eqn> + 'static,
    Tag::State: Send,
{
    let params = current_params(problem);
    let mut soln = Solution::new_dense(t_eval.to_vec())?;
    let mut solver = Tag::solver_vjp::<LS>(problem)?;
    let mut tape = DenseVjpTape::new(&solver);
    while !soln.is_complete() {
        let state = solver.solve_soln_vjp(&mut soln, &mut tape)?.into_state();
        if !change_model(problem, &mut soln, |p, soln| {
            soln.truncate(p, state.as_ref())
        })? {
            break;
        }
        solver = Tag::solver_vjp_with_state::<LS>(problem, state)?;
    }
    let checkpoint =
        Checkpoint::new::<Eqn, Tag, _>(params, tape, soln.ts.len(), method, linear_solver);
    Ok((soln, checkpoint))
}

fn solve_vjp_bkwd_with_tag<M, Eqn, LS, Tag>(
    problem: &mut OdeSolverProblem<Eqn>,
    checkpoint: &Checkpoint,
    dgdu_eval: &<M::V as DefaultDenseMatrix>::M,
) -> Result<M::V, DiffsolError>
where
    M: Matrix<T: Scalar> + DefaultSolver + 'static,
    M::V: DefaultDenseMatrix,
    LS: LinearSolver<M>,
    Eqn: OdeEquationsImplicitAdjoint<M = M, T = M::T, V = M::V, C = M::C> + 'static,
    Tag: OdeSolverMethodTag<M, Eqn> + 'static,
{
    let data = checkpoint.data::<Eqn, Tag, DenseVjpTape<M::V, Tag::State>>()?;
    // use the parameters of the forward pass
    problem.eqn.set_params(&data.params);
    let tape = &data.payload;
    let mut pass = VjpPass::new(problem, tape, dgdu_eval)?;
    while let Some(segment) = pass.next_segment() {
        // the model index is 0 before the first reset
        let model_index = tape.reset_root_idx(segment).unwrap_or(0);
        problem.eqn.set_model_index(model_index);
        // a solver at the end of the segment, where its backward pass starts, so that its Newton
        // matrix is a good preconditioner for the first transposed solves
        let state = tape.segment_end(segment).clone();
        let mut solver = Tag::solver_vjp_with_state::<LS>(problem, state)?;
        solver.solve_dense_vjp_bkwd_segment(&mut pass)?;
    }
    pass.into_gradient()
}

impl OdeSolverType {
    pub(crate) fn solve<M, Eqn, LS>(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        final_time: M::T,
    ) -> Result<Solution<M::V>, DiffsolError>
    where
        M: Matrix<T: Scalar> + DefaultSolver,
        M::V: DefaultDenseMatrix,
        LS: LinearSolver<M>,
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
        Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>,
    {
        match self {
            OdeSolverType::Bdf => {
                solve_with_tag::<M, Eqn, LS, BdfTag>(problem, Solution::new(final_time))
            }
            OdeSolverType::Esdirk34 => {
                solve_with_tag::<M, Eqn, LS, Esdirk34Tag>(problem, Solution::new(final_time))
            }
            OdeSolverType::TrBdf2 => {
                solve_with_tag::<M, Eqn, LS, TrBdf2Tag>(problem, Solution::new(final_time))
            }
            OdeSolverType::Tsit45 => {
                solve_with_tag::<M, Eqn, LS, Tsit45Tag>(problem, Solution::new(final_time))
            }
        }
    }

    pub(crate) fn solve_dense<M, Eqn, LS>(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        t_eval: &[M::T],
    ) -> Result<Solution<M::V>, DiffsolError>
    where
        M: Matrix<T: Scalar> + DefaultSolver,
        M::V: DefaultDenseMatrix,
        LS: LinearSolver<M>,
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
        Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>,
    {
        match self {
            OdeSolverType::Bdf => {
                solve_with_tag::<M, Eqn, LS, BdfTag>(problem, Solution::new_dense(t_eval.to_vec())?)
            }
            OdeSolverType::Esdirk34 => solve_with_tag::<M, Eqn, LS, Esdirk34Tag>(
                problem,
                Solution::new_dense(t_eval.to_vec())?,
            ),
            OdeSolverType::TrBdf2 => solve_with_tag::<M, Eqn, LS, TrBdf2Tag>(
                problem,
                Solution::new_dense(t_eval.to_vec())?,
            ),
            OdeSolverType::Tsit45 => solve_with_tag::<M, Eqn, LS, Tsit45Tag>(
                problem,
                Solution::new_dense(t_eval.to_vec())?,
            ),
        }
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn solve_fwd_sens<M, Eqn, LS>(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        t_eval: &[M::T],
    ) -> Result<Solution<M::V>, DiffsolError>
    where
        M: Matrix<T: Scalar> + DefaultSolver,
        Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>,
        M::V: DefaultDenseMatrix,
        LS: LinearSolver<M>,
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        match self {
            OdeSolverType::Bdf => solve_fwd_sens_with_tag::<M, Eqn, LS, BdfTag>(problem, t_eval),
            OdeSolverType::Esdirk34 => {
                solve_fwd_sens_with_tag::<M, Eqn, LS, Esdirk34Tag>(problem, t_eval)
            }
            OdeSolverType::TrBdf2 => {
                solve_fwd_sens_with_tag::<M, Eqn, LS, TrBdf2Tag>(problem, t_eval)
            }
            OdeSolverType::Tsit45 => {
                solve_fwd_sens_with_tag::<M, Eqn, LS, Tsit45Tag>(problem, t_eval)
            }
        }
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn solve_adjoint_fwd<M, Eqn, LS>(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        t_eval: &[M::T],
        linear_solver: LinearSolverType,
    ) -> Result<(Solution<M::V>, Checkpoint), DiffsolError>
    where
        M: Matrix<T: Scalar> + DefaultSolver + 'static,
        M::V: DefaultDenseMatrix,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C> + 'static,
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        match self {
            OdeSolverType::Bdf => solve_adjoint_fwd_with_tag::<M, Eqn, LS, BdfTag>(
                problem,
                t_eval,
                *self,
                linear_solver,
            ),
            OdeSolverType::Esdirk34 => solve_adjoint_fwd_with_tag::<M, Eqn, LS, Esdirk34Tag>(
                problem,
                t_eval,
                *self,
                linear_solver,
            ),
            OdeSolverType::TrBdf2 => solve_adjoint_fwd_with_tag::<M, Eqn, LS, TrBdf2Tag>(
                problem,
                t_eval,
                *self,
                linear_solver,
            ),
            OdeSolverType::Tsit45 => solve_adjoint_fwd_with_tag::<M, Eqn, LS, Tsit45Tag>(
                problem,
                t_eval,
                *self,
                linear_solver,
            ),
        }
    }

    pub(crate) fn solve_continuous_adjoint<M, Eqn, LS>(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        final_time: M::T,
    ) -> Result<(M::V, M::V), DiffsolError>
    where
        M: Matrix<T: Scalar> + DefaultSolver + 'static,
        M::V: DefaultDenseMatrix,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>
            + 'static
            + diffsol::OdeEquationsImplicitAdjoint,
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        match self {
            OdeSolverType::Bdf => {
                solve_continuous_adjoint_with_tag::<M, Eqn, LS, BdfTag>(problem, final_time, *self)
            }
            OdeSolverType::Esdirk34 => {
                solve_continuous_adjoint_with_tag::<M, Eqn, LS, Esdirk34Tag>(
                    problem, final_time, *self,
                )
            }
            OdeSolverType::TrBdf2 => solve_continuous_adjoint_with_tag::<M, Eqn, LS, TrBdf2Tag>(
                problem, final_time, *self,
            ),
            OdeSolverType::Tsit45 => solve_continuous_adjoint_with_tag::<M, Eqn, LS, Tsit45Tag>(
                problem, final_time, *self,
            ),
        }
    }

    pub(crate) fn solve_adjoint_bkwd<M, Eqn, BwdLS>(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        checkpoint: &Checkpoint,
        dgdu_eval: &<M::V as DefaultDenseMatrix>::M,
        t_eval: &[M::T],
    ) -> Result<M::V, DiffsolError>
    where
        M: Matrix<T: Scalar> + DefaultSolver + LuValidator<M> + KluValidator<M> + 'static,
        M::V: DefaultDenseMatrix,
        BwdLS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>
            + 'static
            + diffsol::OdeEquationsImplicitAdjoint,
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        match checkpoint.method() {
            OdeSolverType::Bdf => {
                let data = checkpoint.data::<Eqn, BdfTag, _>()?;
                match checkpoint.linear_solver() {
                    LinearSolverType::Default => {
                        solve_adjoint_bkwds_with_fwd_tag::<
                            M,
                            Eqn,
                            <M as DefaultSolver>::LS,
                            BwdLS,
                            BdfTag,
                        >(problem, data, *self, dgdu_eval, t_eval)
                    }
                    LinearSolverType::Lu => {
                        solve_adjoint_bkwds_with_fwd_tag::<
                            M,
                            Eqn,
                            <M as LuValidator<M>>::LS,
                            BwdLS,
                            BdfTag,
                        >(problem, data, *self, dgdu_eval, t_eval)
                    }
                    LinearSolverType::Klu => {
                        solve_adjoint_bkwds_with_fwd_tag::<
                            M,
                            Eqn,
                            <M as KluValidator<M>>::LS,
                            BwdLS,
                            BdfTag,
                        >(problem, data, *self, dgdu_eval, t_eval)
                    }
                }
            }
            OdeSolverType::Esdirk34 => {
                let data = checkpoint.data::<Eqn, Esdirk34Tag, _>()?;
                match checkpoint.linear_solver() {
                    LinearSolverType::Default => {
                        solve_adjoint_bkwds_with_fwd_tag::<
                            M,
                            Eqn,
                            <M as DefaultSolver>::LS,
                            BwdLS,
                            Esdirk34Tag,
                        >(problem, data, *self, dgdu_eval, t_eval)
                    }
                    LinearSolverType::Lu => {
                        solve_adjoint_bkwds_with_fwd_tag::<
                            M,
                            Eqn,
                            <M as LuValidator<M>>::LS,
                            BwdLS,
                            Esdirk34Tag,
                        >(problem, data, *self, dgdu_eval, t_eval)
                    }
                    LinearSolverType::Klu => {
                        solve_adjoint_bkwds_with_fwd_tag::<
                            M,
                            Eqn,
                            <M as KluValidator<M>>::LS,
                            BwdLS,
                            Esdirk34Tag,
                        >(problem, data, *self, dgdu_eval, t_eval)
                    }
                }
            }
            OdeSolverType::TrBdf2 => {
                let data = checkpoint.data::<Eqn, TrBdf2Tag, _>()?;
                match checkpoint.linear_solver() {
                    LinearSolverType::Default => {
                        solve_adjoint_bkwds_with_fwd_tag::<
                            M,
                            Eqn,
                            <M as DefaultSolver>::LS,
                            BwdLS,
                            TrBdf2Tag,
                        >(problem, data, *self, dgdu_eval, t_eval)
                    }
                    LinearSolverType::Lu => {
                        solve_adjoint_bkwds_with_fwd_tag::<
                            M,
                            Eqn,
                            <M as LuValidator<M>>::LS,
                            BwdLS,
                            TrBdf2Tag,
                        >(problem, data, *self, dgdu_eval, t_eval)
                    }
                    LinearSolverType::Klu => {
                        solve_adjoint_bkwds_with_fwd_tag::<
                            M,
                            Eqn,
                            <M as KluValidator<M>>::LS,
                            BwdLS,
                            TrBdf2Tag,
                        >(problem, data, *self, dgdu_eval, t_eval)
                    }
                }
            }
            OdeSolverType::Tsit45 => {
                let data = checkpoint.data::<Eqn, Tsit45Tag, _>()?;
                match checkpoint.linear_solver() {
                    LinearSolverType::Default => {
                        solve_adjoint_bkwds_with_fwd_tag::<
                            M,
                            Eqn,
                            <M as DefaultSolver>::LS,
                            BwdLS,
                            Tsit45Tag,
                        >(problem, data, *self, dgdu_eval, t_eval)
                    }
                    LinearSolverType::Lu => {
                        solve_adjoint_bkwds_with_fwd_tag::<
                            M,
                            Eqn,
                            <M as LuValidator<M>>::LS,
                            BwdLS,
                            Tsit45Tag,
                        >(problem, data, *self, dgdu_eval, t_eval)
                    }
                    LinearSolverType::Klu => {
                        solve_adjoint_bkwds_with_fwd_tag::<
                            M,
                            Eqn,
                            <M as KluValidator<M>>::LS,
                            BwdLS,
                            Tsit45Tag,
                        >(problem, data, *self, dgdu_eval, t_eval)
                    }
                }
            }
        }
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn solve_vjp_fwd<M, Eqn, LS>(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        t_eval: &[M::T],
        linear_solver: LinearSolverType,
    ) -> Result<(Solution<M::V>, Checkpoint), DiffsolError>
    where
        M: Matrix<T: Scalar> + DefaultSolver + 'static,
        M::V: DefaultDenseMatrix + Send,
        <M::V as DefaultDenseMatrix>::M: Send,
        LS: LinearSolver<M>,
        Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>
            + OdeEquationsImplicitAdjoint
            + 'static,
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        match self {
            OdeSolverType::Bdf => {
                solve_vjp_fwd_with_tag::<M, Eqn, LS, BdfTag>(problem, t_eval, *self, linear_solver)
            }
            OdeSolverType::Esdirk34 => solve_vjp_fwd_with_tag::<M, Eqn, LS, Esdirk34Tag>(
                problem,
                t_eval,
                *self,
                linear_solver,
            ),
            OdeSolverType::TrBdf2 => solve_vjp_fwd_with_tag::<M, Eqn, LS, TrBdf2Tag>(
                problem,
                t_eval,
                *self,
                linear_solver,
            ),
            OdeSolverType::Tsit45 => solve_vjp_fwd_with_tag::<M, Eqn, LS, Tsit45Tag>(
                problem,
                t_eval,
                *self,
                linear_solver,
            ),
        }
    }

    /// The backward pass of a VJP. It uses the method and the linear solver of the forward
    /// pass that made `checkpoint`, because the tape holds states of that solver.
    pub(crate) fn solve_vjp_bkwd<M, Eqn>(
        problem: &mut OdeSolverProblem<Eqn>,
        checkpoint: &Checkpoint,
        dgdu_eval: &<M::V as DefaultDenseMatrix>::M,
    ) -> Result<M::V, DiffsolError>
    where
        M: Matrix<T: Scalar> + DefaultSolver + LuValidator<M> + KluValidator<M> + 'static,
        M::V: DefaultDenseMatrix,
        Eqn: OdeEquationsImplicitSens<M = M, T = M::T, V = M::V, C = M::C>
            + OdeEquationsImplicitAdjoint
            + 'static,
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        dispatch!(
            checkpoint.method(),
            checkpoint.linear_solver(),
            solve_vjp_bkwd_with_tag(problem, checkpoint, dgdu_eval)
        )
    }
}

#[cfg(all(test, any(feature = "diffsl-cranelift", feature = "diffsl-llvm")))]
mod tests {
    use diffsol::{
        CodegenModuleCompile, CodegenModuleJit, DefaultSolver, DenseMatrix, OdeBuilder,
        OdeSolverProblem,
    };
    #[cfg(feature = "diffsl-llvm")]
    use diffsol::{DefaultDenseMatrix, Matrix, MatrixCommon, Op, Vector};

    #[cfg(feature = "diffsl-llvm")]
    use crate::linear_solver_type::LinearSolverType;
    use crate::test_support::{
        assert_close, hybrid_logistic_diffsl_code, hybrid_logistic_state, logistic_diffsl_code,
        logistic_state, LOGISTIC_X0,
    };
    #[cfg(feature = "diffsl-llvm")]
    use crate::test_support::{hybrid_logistic_state_dr, logistic_state_dr};
    use crate::valid_linear_solver::LuValidator;

    use super::OdeSolverType;

    type M = diffsol::NalgebraMat<f64>;

    fn build_problem<CG>(code: &str) -> OdeSolverProblem<diffsol::DiffSl<M, CG>>
    where
        CG: diffsol::CodegenModule + CodegenModuleJit + CodegenModuleCompile,
    {
        OdeBuilder::<M>::new()
            .p([2.0])
            .rtol(1e-6)
            .atol([1e-6])
            .sens_rtol(1e-6)
            .sens_atol([1e-6])
            .build_from_diffsl::<CG>(code)
            .unwrap()
    }

    fn assert_dense_solution_matches_expected(
        soln: &diffsol::Solution<diffsol::NalgebraVec<f64>>,
        t_eval: &[f64],
        expected: impl Fn(f64) -> f64,
    ) {
        assert_eq!(soln.ts, t_eval);
        for (i, &t) in t_eval.iter().enumerate() {
            assert_close(
                soln.ys.get_index(0, i),
                expected(t),
                5e-4,
                &format!("solution[{i}]"),
            );
        }
    }

    fn test_all_solver_variants<CG>()
    where
        CG: diffsol::CodegenModule + CodegenModuleJit + CodegenModuleCompile,
    {
        let t_eval = [0.25, 0.5, 1.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<CG>(logistic_diffsl_code());
            let soln = method
                .solve::<M, diffsol::DiffSl<M, CG>, <M as DefaultSolver>::LS>(&mut problem, 1.0)
                .unwrap();
            assert_close(*soln.ts.last().unwrap(), 1.0, 5e-4, "solve final time");
            assert_close(
                soln.ys.get_index(0, soln.ts.len() - 1),
                logistic_state(LOGISTIC_X0, 2.0, 1.0),
                5e-4,
                "solve final value",
            );

            let mut problem = build_problem::<CG>(logistic_diffsl_code());
            let soln = method
                .solve_dense::<M, diffsol::DiffSl<M, CG>, <M as DefaultSolver>::LS>(
                    &mut problem,
                    &t_eval,
                )
                .unwrap();
            assert_dense_solution_matches_expected(&soln, &t_eval, |t| {
                logistic_state(LOGISTIC_X0, 2.0, t)
            });
        }
    }

    fn test_all_hybrid_solver_variants<CG>()
    where
        CG: diffsol::CodegenModule + CodegenModuleJit + CodegenModuleCompile,
    {
        let t_eval = [0.5, 1.0, 1.25, 1.5, 2.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<CG>(hybrid_logistic_diffsl_code());
            let soln = method
                .solve::<M, diffsol::DiffSl<M, CG>, <M as DefaultSolver>::LS>(&mut problem, 2.0)
                .unwrap();
            assert_close(*soln.ts.last().unwrap(), 2.0, 5e-4, "hybrid final time");
            assert_close(
                soln.ys.get_index(0, soln.ts.len() - 1),
                hybrid_logistic_state(2.0, 2.0),
                5e-4,
                "hybrid final value",
            );

            let mut problem = build_problem::<CG>(hybrid_logistic_diffsl_code());
            let soln = method
                .solve_dense::<M, diffsol::DiffSl<M, CG>, <M as DefaultSolver>::LS>(
                    &mut problem,
                    &t_eval,
                )
                .unwrap();
            assert_dense_solution_matches_expected(&soln, &t_eval, |t| {
                hybrid_logistic_state(2.0, t)
            });
        }
    }

    fn test_all_solver_variants_with_lu<CG>()
    where
        CG: diffsol::CodegenModule + CodegenModuleJit + CodegenModuleCompile,
    {
        let t_eval = [0.25, 0.5, 1.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<CG>(logistic_diffsl_code());
            let soln = method
                .solve::<M, diffsol::DiffSl<M, CG>, <M as LuValidator<M>>::LS>(&mut problem, 1.0)
                .unwrap();
            assert_close(*soln.ts.last().unwrap(), 1.0, 5e-4, "lu solve final time");

            let mut problem = build_problem::<CG>(logistic_diffsl_code());
            let soln = method
                .solve_dense::<M, diffsol::DiffSl<M, CG>, <M as LuValidator<M>>::LS>(
                    &mut problem,
                    &t_eval,
                )
                .unwrap();
            assert_dense_solution_matches_expected(&soln, &t_eval, |t| {
                logistic_state(LOGISTIC_X0, 2.0, t)
            });
        }
    }

    fn test_all_hybrid_solver_variants_with_lu<CG>()
    where
        CG: diffsol::CodegenModule + CodegenModuleJit + CodegenModuleCompile,
    {
        let t_eval = [0.5, 1.0, 1.25, 1.5, 2.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<CG>(hybrid_logistic_diffsl_code());
            let soln = method
                .solve::<M, diffsol::DiffSl<M, CG>, <M as LuValidator<M>>::LS>(&mut problem, 2.0)
                .unwrap();
            assert_close(*soln.ts.last().unwrap(), 2.0, 5e-4, "lu hybrid final time");

            let mut problem = build_problem::<CG>(hybrid_logistic_diffsl_code());
            let soln = method
                .solve_dense::<M, diffsol::DiffSl<M, CG>, <M as LuValidator<M>>::LS>(
                    &mut problem,
                    &t_eval,
                )
                .unwrap();
            assert_dense_solution_matches_expected(&soln, &t_eval, |t| {
                hybrid_logistic_state(2.0, t)
            });
        }
    }

    fn assert_direct_hybrid_restart_path_for_method<CG>(method: OdeSolverType)
    where
        CG: diffsol::CodegenModule + CodegenModuleJit + CodegenModuleCompile,
    {
        let t_eval = [0.5, 1.0, 1.25, 1.5, 2.0];

        let mut problem = build_problem::<CG>(hybrid_logistic_diffsl_code());
        let soln = method
            .solve::<M, diffsol::DiffSl<M, CG>, <M as DefaultSolver>::LS>(&mut problem, 2.0)
            .unwrap();
        assert_close(
            *soln.ts.last().unwrap(),
            2.0,
            5e-4,
            "direct hybrid restart final time",
        );
        assert_close(
            soln.ys.get_index(0, soln.ts.len() - 1),
            hybrid_logistic_state(2.0, 2.0),
            5e-4,
            "direct hybrid restart final value",
        );

        let mut problem = build_problem::<CG>(hybrid_logistic_diffsl_code());
        let soln = method
            .solve_dense::<M, diffsol::DiffSl<M, CG>, <M as DefaultSolver>::LS>(
                &mut problem,
                &t_eval,
            )
            .unwrap();
        assert_dense_solution_matches_expected(&soln, &t_eval, |t| hybrid_logistic_state(2.0, t));
    }

    #[cfg(feature = "diffsl-llvm")]
    fn test_all_sensitivity_solver_variants() {
        let t_eval = [0.25, 0.5, 1.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
            let soln = method
                .solve_fwd_sens::<M, diffsol::DiffSl<M, diffsol::LlvmModule>, <M as DefaultSolver>::LS>(
                    &mut problem,
                    &t_eval,
                )
                .unwrap();
            for (i, &t) in t_eval.iter().enumerate() {
                assert_close(
                    soln.y_sens[0].get_index(0, i),
                    logistic_state_dr(LOGISTIC_X0, 2.0, t),
                    5e-4,
                    &format!("fwd_sens[{i}]"),
                );
            }

            let mut problem = build_problem::<diffsol::LlvmModule>(hybrid_logistic_diffsl_code());
            let soln = method
                .solve_fwd_sens::<M, diffsol::DiffSl<M, diffsol::LlvmModule>, <M as DefaultSolver>::LS>(
                    &mut problem,
                    &t_eval,
                )
                .unwrap();
            for (i, &t) in t_eval.iter().enumerate() {
                assert_close(
                    soln.y_sens[0].get_index(0, i),
                    hybrid_logistic_state_dr(2.0, t),
                    5e-4,
                    &format!("hybrid_fwd_sens[{i}]"),
                );
            }
        }
    }

    #[cfg(feature = "diffsl-llvm")]
    fn test_lu_sensitivity_and_adjoint_solver_variants() {
        let t_eval = [0.25, 0.5, 1.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
            let soln = method
                .solve_fwd_sens::<M, diffsol::DiffSl<M, diffsol::LlvmModule>, <M as LuValidator<M>>::LS>(
                    &mut problem,
                    &t_eval,
                )
                .unwrap();
            for (i, &t) in t_eval.iter().enumerate() {
                assert_close(
                    soln.y_sens[0].get_index(0, i),
                    logistic_state_dr(LOGISTIC_X0, 2.0, t),
                    5e-4,
                    &format!("lu fwd_sens[{i}]"),
                );
            }
        }

        let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
        let adjoint_t_eval = [0.0, 0.25, 0.5, 1.0];
        let (soln, checkpoint) = OdeSolverType::Bdf
            .solve_adjoint_fwd::<M, diffsol::DiffSl<M, diffsol::LlvmModule>, <M as LuValidator<M>>::LS>(
                &mut problem,
                &adjoint_t_eval,
                LinearSolverType::Lu,
            )
            .unwrap();
        let dgdu = <<M as MatrixCommon>::V as DefaultDenseMatrix>::M::zeros(
            problem.eqn.nout(),
            soln.ts.len(),
            problem.context().to_owned(),
        );
        let gradient = OdeSolverType::TrBdf2
            .solve_adjoint_bkwd::<M, diffsol::DiffSl<M, diffsol::LlvmModule>, <M as LuValidator<M>>::LS>(
                &mut problem,
                &checkpoint,
                &dgdu,
                &soln.ts,
            )
            .unwrap();
        assert_eq!(gradient.len(), 1);
        assert!(gradient.get_index(0).is_finite());
    }

    #[cfg(feature = "diffsl-llvm")]
    fn test_direct_hybrid_sensitivity_restart_paths() {
        let t_eval = [0.5, 1.0, 2.5, 3.0, 4.5];
        for method in [
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<diffsol::LlvmModule>(hybrid_logistic_diffsl_code());
            let soln = method
                .solve_fwd_sens::<M, diffsol::DiffSl<M, diffsol::LlvmModule>, <M as DefaultSolver>::LS>(
                    &mut problem,
                    &t_eval,
                )
                .unwrap();
            for (i, &t) in t_eval.iter().enumerate() {
                assert_close(
                    soln.ys.get_index(0, i),
                    hybrid_logistic_state(2.0, t),
                    5e-4,
                    &format!("direct hybrid value[{i}]"),
                );
                assert_close(
                    soln.y_sens[0].get_index(0, i),
                    hybrid_logistic_state_dr(2.0, t),
                    5e-4,
                    &format!("direct hybrid fwd sens[{i}]"),
                );
            }
        }
    }

    #[cfg(feature = "diffsl-llvm")]
    fn test_adjoint_backwards_methods_and_klu_branch() {
        for backwards_method in [OdeSolverType::Esdirk34, OdeSolverType::TrBdf2] {
            let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
            let t_eval = [0.0, 0.25, 0.5, 1.0];
            let (soln, checkpoint) = OdeSolverType::Bdf
                .solve_adjoint_fwd::<M, diffsol::DiffSl<M, diffsol::LlvmModule>, <M as DefaultSolver>::LS>(
                    &mut problem,
                    &t_eval,
                        LinearSolverType::Default,
                )
                .unwrap();
            let dgdu = <<M as MatrixCommon>::V as DefaultDenseMatrix>::M::zeros(
                problem.eqn.nout(),
                soln.ts.len(),
                problem.context().to_owned(),
            );
            let gradient = backwards_method
                .solve_adjoint_bkwd::<M, diffsol::DiffSl<M, diffsol::LlvmModule>, <M as crate::valid_linear_solver::KluValidator<M>>::LS>(
                    &mut problem,
                    &checkpoint,
                    &dgdu,
                    &soln.ts,
                )
                .unwrap();
            assert_eq!(gradient.len(), 1);
            assert!(gradient.get_index(0).is_finite());
        }

        let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
        let t_eval = [0.0, 0.25, 0.5, 1.0];
        let (soln, checkpoint) = OdeSolverType::Tsit45
            .solve_adjoint_fwd::<M, diffsol::DiffSl<M, diffsol::LlvmModule>, <M as DefaultSolver>::LS>(
                &mut problem,
                &t_eval,
                LinearSolverType::Default,
            )
            .unwrap();
        let dgdu = <<M as MatrixCommon>::V as DefaultDenseMatrix>::M::zeros(
            problem.eqn.nout(),
            soln.ts.len(),
            problem.context().to_owned(),
        );
        let gradient = OdeSolverType::Bdf
            .solve_adjoint_bkwd::<M, diffsol::DiffSl<M, diffsol::LlvmModule>, <M as DefaultSolver>::LS>(
                &mut problem,
                &checkpoint,
                &dgdu,
                &soln.ts,
            )
            .unwrap();
        assert_eq!(gradient.len(), 1);
        assert!(gradient.get_index(0).is_finite());
    }

    /// A VJP with `dg/du = 1` at each time gives `sum_i dy/dr(t_i)`, for each method and
    /// linear solver.
    #[cfg(feature = "diffsl-llvm")]
    fn test_all_vjp_solver_variants() {
        type Eqn = diffsol::DiffSl<M, diffsol::LlvmModule>;
        let t_eval = [0.0, 0.25, 0.5, 1.0];
        let expected: f64 = t_eval
            .iter()
            .map(|&t| logistic_state_dr(LOGISTIC_X0, 2.0, t))
            .sum();
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            for linear_solver in [LinearSolverType::Default, LinearSolverType::Lu] {
                let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
                let (soln, checkpoint) = match linear_solver {
                    LinearSolverType::Lu => method
                        .solve_vjp_fwd::<M, Eqn, <M as LuValidator<M>>::LS>(
                            &mut problem,
                            &t_eval,
                            linear_solver,
                        ),
                    _ => method.solve_vjp_fwd::<M, Eqn, <M as DefaultSolver>::LS>(
                        &mut problem,
                        &t_eval,
                        linear_solver,
                    ),
                }
                .unwrap();
                for (i, &t) in t_eval.iter().enumerate() {
                    assert_close(
                        soln.ys.get_index(0, i),
                        logistic_state(LOGISTIC_X0, 2.0, t),
                        5e-4,
                        &format!("{method:?}/{linear_solver:?} y[{i}]"),
                    );
                }
                let nout = problem.eqn.nout();
                let dgdu = <<M as MatrixCommon>::V as DefaultDenseMatrix>::M::from_vec(
                    nout,
                    t_eval.len(),
                    vec![1.0; nout * t_eval.len()],
                    problem.context().to_owned(),
                );
                let gradient =
                    OdeSolverType::solve_vjp_bkwd::<M, Eqn>(&mut problem, &checkpoint, &dgdu)
                        .unwrap();
                assert_eq!(gradient.len(), 1);
                assert_close(
                    gradient.get_index(0),
                    expected,
                    5e-4,
                    &format!("{method:?}/{linear_solver:?} VJP gradient"),
                );
            }
        }
    }

    #[cfg(feature = "diffsl-llvm")]
    fn test_all_adjoint_solver_variants() {
        let t_eval = [0.0, 0.25, 0.5, 1.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
        ] {
            let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
            let (soln, checkpoint) = method
                .solve_adjoint_fwd::<M, diffsol::DiffSl<M, diffsol::LlvmModule>, <M as DefaultSolver>::LS>(
                    &mut problem,
                    &t_eval,
                        LinearSolverType::Default,
                )
                .unwrap();
            let dgdu = <<M as MatrixCommon>::V as DefaultDenseMatrix>::M::zeros(
                problem.eqn.nout(),
                soln.ts.len(),
                problem.context().to_owned(),
            );
            let gradient = OdeSolverType::Bdf
                .solve_adjoint_bkwd::<M, diffsol::DiffSl<M, diffsol::LlvmModule>, <M as DefaultSolver>::LS>(
                    &mut problem,
                    &checkpoint,
                    &dgdu,
                    &soln.ts,
                )
                .unwrap();
            assert_eq!(gradient.len(), 1);
            assert!(gradient.get_index(0).is_finite());
        }
    }

    #[cfg(feature = "diffsl-cranelift")]
    #[test]
    fn runtime_dispatch_solves_all_variants_for_cranelift() {
        test_all_solver_variants::<diffsol::CraneliftJitModule>();
        test_all_solver_variants_with_lu::<diffsol::CraneliftJitModule>();
    }

    #[cfg(feature = "diffsl-cranelift")]
    #[test]
    fn runtime_dispatch_solves_all_hybrid_variants_for_cranelift() {
        test_all_hybrid_solver_variants::<diffsol::CraneliftJitModule>();
        test_all_hybrid_solver_variants_with_lu::<diffsol::CraneliftJitModule>();
        assert_direct_hybrid_restart_path_for_method::<diffsol::CraneliftJitModule>(
            OdeSolverType::Esdirk34,
        );
        assert_direct_hybrid_restart_path_for_method::<diffsol::CraneliftJitModule>(
            OdeSolverType::TrBdf2,
        );
        assert_direct_hybrid_restart_path_for_method::<diffsol::CraneliftJitModule>(
            OdeSolverType::Tsit45,
        );
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn runtime_dispatch_solves_all_variants_for_llvm() {
        test_all_solver_variants::<diffsol::LlvmModule>();
        test_all_solver_variants_with_lu::<diffsol::LlvmModule>();
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn runtime_dispatch_solves_all_hybrid_variants_for_llvm() {
        test_all_hybrid_solver_variants::<diffsol::LlvmModule>();
        test_all_hybrid_solver_variants_with_lu::<diffsol::LlvmModule>();
        assert_direct_hybrid_restart_path_for_method::<diffsol::LlvmModule>(
            OdeSolverType::Esdirk34,
        );
        assert_direct_hybrid_restart_path_for_method::<diffsol::LlvmModule>(OdeSolverType::TrBdf2);
        assert_direct_hybrid_restart_path_for_method::<diffsol::LlvmModule>(OdeSolverType::Tsit45);
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn runtime_dispatch_solves_all_forward_sensitivity_variants_for_llvm() {
        test_all_sensitivity_solver_variants();
        test_lu_sensitivity_and_adjoint_solver_variants();
        test_direct_hybrid_sensitivity_restart_paths();
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn runtime_dispatch_solves_all_adjoint_variants_for_llvm() {
        test_all_adjoint_solver_variants();
        test_adjoint_backwards_methods_and_klu_branch();
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn runtime_dispatch_solves_all_vjp_variants_for_llvm() {
        test_all_vjp_solver_variants();
    }
}
